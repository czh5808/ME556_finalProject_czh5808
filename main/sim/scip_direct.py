"""
Direct SCIP solve of  min 0.5 z'Pz + q'z  over a ZonoOpt hybrid zonotope, through
PySCIPOpt (pip install pyscipopt; the wheel bundles SCIP, so nothing else is needed on
Linux, Windows or macOS). Open-source alternative to grb_direct.py, with the same
interface and result dict as GurobiDirect.solve, so proj_main_sim.py uses either one
the same way (MIP start from the shifted last plan, same stopping rule).

ZonoOpt's own SCIP backend is not used: it cannot take a MIP start or resume a search,
which made it ~7x slower than this module on the project's MPC problem.

Formulation (0-1 form of Z, as grb_direct):
    z = Gc xc + Gb xb + c,   Ac xc + Ab xb = b,   xc in [0,1],  xb in {0,1}
SCIP needs a linear objective, so it solves  min t  s.t.  t >= 0.5 z'Pz + q'z.

Stopping rule (Gurobi's 'hybrid' in grb_direct, in ONE search: an event handler stops
it, no restart):
    stop when proven within time_gap; after time_limit [s], stop at the first incumbent
    within gap; at total_time [s] stop and use the best solution found, whatever its gap.
"""
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

try:
    from pyscipopt import Model, Eventhdlr, SCIP_EVENTTYPE, SCIP_PARAMEMPHASIS, quicksum
except ImportError as e:                                  # only needed for --solver scip
    raise ImportError('--solver scip needs PySCIPOpt: pip install pyscipopt') from e

# Gurobi status codes, as in grb_direct (proj_main_sim compares against grb_direct.OPTIMAL)
OPTIMAL, INFEASIBLE, TIME_LIMIT, INTERRUPTED = 2, 3, 9, 11
_STATUS = {'optimal': OPTIMAL, 'gaplimit': OPTIMAL, 'infeasible': INFEASIBLE,
           'timelimit': TIME_LIMIT, 'userinterrupt': INTERRUPTED}


class _quiet_output:
    """Silence C-level stdout and stderr during a solve: SCIP prints numerics warnings
    (e.g. 'Cannot set feasibility tolerance ... without GMP') even with output hidden.
    The solve's outcome is still reported through its status."""

    def __enter__(self):
        sys.stdout.flush()
        sys.stderr.flush()
        self.null = os.open(os.devnull, os.O_WRONLY)
        self.saved = [(fd, os.dup(fd)) for fd in (1, 2)]
        for fd, _ in self.saved:
            os.dup2(self.null, fd)

    def __exit__(self, *exc):
        sys.stdout.flush()
        sys.stderr.flush()
        for fd, copy in self.saved:
            os.dup2(copy, fd)
            os.close(copy)
        os.close(self.null)


class _HybridStop(Eventhdlr):
    """Interrupt the search once past time_limit with an incumbent within gap."""

    EVENTS = SCIP_EVENTTYPE.NODESOLVED | SCIP_EVENTTYPE.BESTSOLFOUND

    def __init__(self, time_limit, gap):
        self.time_limit, self.gap = time_limit, gap

    def eventinit(self):
        self.model.catchEvent(self.EVENTS, self)

    def eventexit(self):
        self.model.dropEvent(self.EVENTS, self)

    def eventexec(self, event):
        m = self.model
        if m.getSolvingTime() >= self.time_limit and m.getNSols() > 0 and m.getGap() <= self.gap:
            m.interruptSolve()


class ScipDirect:
    """SCIP with Gurobi's 'hybrid' stopping rule (see module docstring).

    time_gap: gap that counts as optimal; time_limit [s]: after it, accept the first
    incumbent within gap; total_time [s]: hard cap (None = none). For the other
    GUROBI_STOP modes: 'time' = (time_gap, time_limit, inf, time_limit),
    'gap' = (gap, 0, gap, None). emphasis: a SCIP_PARAMEMPHASIS name, e.g.
    'FEASIBILITY' (like Gurobi's MIPFocus = 1). params: extra SCIP parameters by name.
    """

    def __init__(self, time_gap=1e-4, time_limit=5.0, gap=0.05, total_time=60.0,
                 emphasis='FEASIBILITY', params=None):
        self.time_gap, self.time_limit, self.gap = float(time_gap), float(time_limit), float(gap)
        self.total_time = None if total_time is None else float(total_time)
        self.emphasis, self.params = emphasis, dict(params or {})

    def _model(self, Z, P, q):
        """Build the SCIP model; returns (model, xb vars, z vars)."""
        if not Z.is_0_1_form():
            Z = Z.copy()
            Z.convert_form()
        n, nGc, nGb = Z.get_n(), Z.get_nGc(), Z.get_nGb()
        G = sp.hstack([sp.csc_matrix(Z.get_Gc()), sp.csc_matrix(Z.get_Gb())], format='csr')
        A = sp.hstack([sp.csc_matrix(Z.get_Ac()), sp.csc_matrix(Z.get_Ab())], format='csr')
        c = np.asarray(Z.get_c(), float).ravel()
        b = np.asarray(Z.get_b(), float).ravel()
        q = np.asarray(q, float).ravel()

        m = Model()
        m.hideOutput()
        x = ([m.addVar(lb=0, ub=1, vtype='C') for _ in range(nGc)]
             + [m.addVar(vtype='B') for _ in range(nGb)])
        z = [m.addVar(lb=None, ub=None, vtype='C') for _ in range(n)]
        for M, rhs, with_z in ((A, b, False), (G, -c, True)):     # A x = b,  G x - z = -c
            for r in range(M.shape[0]):
                s, e = M.indptr[r], M.indptr[r + 1]
                expr = quicksum(M.data[k] * x[M.indices[k]] for k in range(s, e))
                m.addCons((expr - z[r] if with_z else expr) == rhs[r])
        Pc = sp.coo_matrix(P)
        t = m.addVar(lb=None, ub=None, vtype='C')                   # epigraph of the cost
        m.addCons(t >= quicksum(0.5 * v * z[i] * z[j] for i, j, v in zip(Pc.row, Pc.col, Pc.data))
                  + quicksum(q[i] * z[i] for i in np.flatnonzero(q)))
        m.setObjective(t, 'minimize')
        return m, x[nGc:], z

    def solve(self, Z, P, q, start=None, start_xb=None):
        """Minimise 0.5 z'Pz + q'z over hybrid zonotope Z (as GurobiDirect.solve).

        start: optional MIP start for z; start_xb: optional start for the binary
        factors (0-1 form, NaN = undefined). SCIP completes the partial start.
        Returns dict with z (None if no feasible point found), xb, status (Gurobi
        codes), status_name, sol_count, obj, gap, runtime, extended, capped."""
        m, xb, z = self._model(Z, P, q)
        m.setParam('limits/gap', self.time_gap)
        if self.total_time is not None:
            m.setParam('limits/time', self.total_time)
        if self.emphasis:
            m.setEmphasis(getattr(SCIP_PARAMEMPHASIS, self.emphasis))
        for k, v in self.params.items():
            m.setParam(k, v)
        m.includeEventhdlr(_HybridStop(self.time_limit, self.gap), 'hybridstop',
                           'stop past the time limit at the first incumbent within the gap')

        if start is not None or start_xb is not None:                # partial MIP start
            sol = m.createPartialSol()
            if start is not None:
                for var, v in zip(z, np.asarray(start, float).ravel()):
                    m.setSolVal(sol, var, float(v))
            if start_xb is not None and np.size(start_xb) == len(xb):
                for var, v in zip(xb, np.asarray(start_xb, float).ravel()):
                    if not np.isnan(v):
                        m.setSolVal(sol, var, float(round(v)))
            m.addSol(sol)

        t0 = time.perf_counter()
        with _quiet_output():
            m.optimize()
        runtime = time.perf_counter() - t0
        name = m.getStatus()
        status = _STATUS.get(name, 0)
        out = dict(status=status, status_name=name.upper(), sol_count=m.getNSols(),
                   runtime=runtime, extended=runtime > self.time_limit,
                   capped=name == 'timelimit', z=None, xb=None, obj=np.inf, gap=np.inf)
        if m.getNSols() > 0:
            best = m.getBestSol()
            out.update(z=np.array([best[v] for v in z]), xb=np.array([best[v] for v in xb]),
                       obj=m.getSolObjVal(best), gap=float(m.getGap()) if xb else 0.0)
        m.freeProb()
        return out
