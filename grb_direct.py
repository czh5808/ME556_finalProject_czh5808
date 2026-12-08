"""
Direct Gurobi solve of  min 0.5 z'Pz + q'z  over a ZonoOpt hybrid zonotope.

ZonoOpt's own Gurobi path (HybZono.optimize_over with GurobiSettings) discards the
incumbent when TimeLimit is hit, returning z = 0 / converged = False. This module
builds the same MIQP and calls the Gurobi C library (gurobiXXX.dll) through ctypes,
so on a time limit the best solution found so far is returned -- the same behaviour
as MATLAB's supportFuncFast with params.TimeLimit. No gurobipy needed (PyPI has no
gurobipy build matching Gurobi 12 for Python 3.14), it uses the local install and
its license.

Formulation (0-1 form of Z):
    z = Gc xc + Gb xb + c,   Ac xc + Ab xb = b,   xc in [0,1],  xb in {0,1}
Variables are [xc; xb; z] with z free, so the quadratic stays on z only.
"""
import ctypes
import glob
import importlib.util
import os
import sys

import numpy as np
import scipy.sparse as sp

# Gurobi status codes (gurobi_c.h)
OPTIMAL, INFEASIBLE, INF_OR_UNBD, UNBOUNDED = 2, 3, 4, 5
TIME_LIMIT, INTERRUPTED, SUBOPTIMAL = 9, 11, 13
STATUS_NAMES = {1: 'LOADED', 2: 'OPTIMAL', 3: 'INFEASIBLE', 4: 'INF_OR_UNBD', 5: 'UNBOUNDED',
                6: 'CUTOFF', 7: 'ITERATION_LIMIT', 8: 'NODE_LIMIT', 9: 'TIME_LIMIT',
                10: 'SOLUTION_LIMIT', 11: 'INTERRUPTED', 12: 'NUMERIC', 13: 'SUBOPTIMAL',
                14: 'INPROGRESS', 15: 'USER_OBJ_LIMIT', 16: 'WORK_LIMIT', 17: 'MEM_LIMIT'}
GRB_INFINITY = 1e100

_c_double_p = ctypes.POINTER(ctypes.c_double)
_c_int_p = ctypes.POINTER(ctypes.c_int)


def _use_pip_gurobi():
    """Linux without a full Gurobi install: point GUROBI_HOME at the pip gurobipy library.

    ZonoOpt and _find_dll look in $GUROBI_HOME/lib, but the wheel keeps the library in
    gurobipy/.libs, so link one to the other inside the venv."""
    if not sys.platform.startswith('linux') or os.environ.get('GUROBI_HOME'):
        return
    spec = importlib.util.find_spec('gurobipy')
    if spec is None:
        return
    home = os.path.join(sys.prefix, 'gurobi_home')
    link = os.path.join(home, 'lib')
    if not os.path.exists(link):
        os.makedirs(home, exist_ok=True)
        if os.path.islink(link):          # stale link, e.g. after a Python upgrade
            os.remove(link)
        os.symlink(os.path.join(os.path.dirname(spec.origin), '.libs'), link)
    os.environ['GUROBI_HOME'] = home
    if os.path.isfile('/opt/gurobi/gurobi.lic'):
        os.environ.setdefault('GRB_LICENSE_FILE', '/opt/gurobi/gurobi.lic')


_use_pip_gurobi()   # on import, so it is set before ZonoOpt first loads Gurobi


def _find_dll():
    home = os.environ.get('GUROBI_HOME')
    cands = []
    if home:
        cands += glob.glob(os.path.join(home, 'bin', 'gurobi[0-9]*.dll'))
        cands += glob.glob(os.path.join(home, 'lib', 'libgurobi[0-9]*.so'))   # Linux
    cands +=glob.glob(r'C:\gurobi*\win64\bin\gurobi[0-9]*.dll')
    cands = [c for c in cands if '_light' not in os.path.basename(c)]
    if not cands:
        raise OSError('Gurobi C library not found; set GUROBI_HOME')
    return sorted(cands)[-1]


def _arr(a, ctype):
    a = np.ascontiguousarray(a, dtype=np.float64 if ctype is ctypes.c_double else np.int32)
    return a, a.ctypes.data_as(ctypes.POINTER(ctype))


class GurobiDirect:
    """One Gurobi environment (license checked once), reused for every solve."""

    def __init__(self, params=None, extend=None, total_time=None):
        """params: Gurobi parameters for every solve.
        extend: optional parameters for a second phase, run only if the first phase stops
        on TimeLimit without a solution within extend['MIPGap'] (None value = infinity),
        e.g. {'MIPGap': 0.05, 'TimeLimit': None}.
        total_time: optional cap [s] on both phases together. The second phase gets
        TimeLimit = total_time - (first-phase runtime), overriding extend['TimeLimit'];
        at the cap the best solution found is returned whatever its gap."""
        self.params = dict(params or {})
        self.extend = dict(extend or {})
        self.total_time = None if total_time is None else float(total_time)
        self.lib = ctypes.CDLL(_find_dll())
        L = self.lib
        L.GRBgeterrormsg.restype = ctypes.c_char_p
        L.GRBgetenv.restype = ctypes.c_void_p
        L.GRBgetenv.argtypes = [ctypes.c_void_p]
        self.env = ctypes.c_void_p()
        self._chk(L.GRBemptyenv(ctypes.byref(self.env)), env=True)
        self._chk(L.GRBsetintparam(self.env, b'OutputFlag', 0), env=True)
        self._chk(L.GRBstartenv(self.env), env=True)

    # -- helpers -------------------------------------------------------------
    def _chk(self, err, env=False, model=None):
        if err:
            msg = self.lib.GRBgeterrormsg(self.env if env or model is None
                                          else self.lib.GRBgetenv(model))
            raise RuntimeError(f'Gurobi error {err}: {msg.decode(errors="replace") if msg else ""}')

    def _set_param(self, menv, name, val):
        key = name.encode()
        if isinstance(val, str):
            err = self.lib.GRBsetstrparam(menv, key, val.encode())
        elif isinstance(val, (bool, int, np.integer)):
            err = self.lib.GRBsetintparam(menv, key, ctypes.c_int(int(val)))
            if err:                                          # e.g. TimeLimit given as int
                err = self.lib.GRBsetdblparam(menv, key, ctypes.c_double(float(val)))
        else:
            err = self.lib.GRBsetdblparam(menv, key, ctypes.c_double(float(val)))
        if err:
            raise RuntimeError(f'Gurobi: could not set parameter {name}={val!r} (error {err})')

    def _status(self, model, nGb):
        L = self.lib
        status, sol_count = ctypes.c_int(), ctypes.c_int()
        runtime, objv, gap = ctypes.c_double(), ctypes.c_double(np.inf), ctypes.c_double(np.inf)
        L.GRBgetintattr(model, b'Status', ctypes.byref(status))
        L.GRBgetintattr(model, b'SolCount', ctypes.byref(sol_count))
        L.GRBgetdblattr(model, b'Runtime', ctypes.byref(runtime))
        if sol_count.value > 0:
            L.GRBgetdblattr(model, b'ObjVal', ctypes.byref(objv))
            if not nGb or L.GRBgetdblattr(model, b'MIPGap', ctypes.byref(gap)) != 0:
                gap.value = 0.0
        return dict(status=status.value, sol_count=sol_count.value, runtime=runtime.value,
                    obj=objv.value, gap=gap.value)

    # -- solve ---------------------------------------------------------------
    def solve(self, Z, P, q, start=None, start_xb=None):
        """Minimise 0.5 z'Pz + q'z over hybrid zonotope Z.

        start: optional MIP start for z (length n). start_xb: optional start for the
        binary factors (length nGb, 0-1 form; NaN entries left undefined); the
        continuous factors stay undefined, so Gurobi completes the start with an LP.
        Returns dict with z (None if no feasible point found), xb (binary factors of
        that point, 0-1 form), status, status_name, sol_count, obj, gap, runtime.
        """
        if not Z.is_0_1_form():
            Z = Z.copy()
            Z.convert_form()
        n, nGc, nGb = Z.get_n(), Z.get_nGc(), Z.get_nGb()
        nx = nGc + nGb
        nv = nx + n
        G = sp.hstack([sp.csc_matrix(Z.get_Gc()), sp.csc_matrix(Z.get_Gb())], format='csr')
        A = sp.hstack([sp.csc_matrix(Z.get_Ac()), sp.csc_matrix(Z.get_Ab())], format='csr')
        c = np.asarray(Z.get_c(), float).ravel()
        b = np.asarray(Z.get_b(), float).ravel()
        nC = A.shape[0]

        # equality rows:  A x = b   and   G x - z = -c
        Aeq = sp.vstack([sp.hstack([A, sp.csr_matrix((nC, n))]),
                         sp.hstack([G, -sp.identity(n, format='csr')])], format='csr')
        Aeq.sum_duplicates()
        rhs = np.r_[b, -c]
        sense = (ctypes.c_char * len(rhs))(*([b'='] * len(rhs)))

        lb = np.r_[np.zeros(nx), np.full(n, -GRB_INFINITY)]
        ub = np.r_[np.ones(nx), np.full(n, GRB_INFINITY)]
        vtype = (ctypes.c_char * nv)(*([b'C'] * nGc + [b'B'] * nGb + [b'C'] * n))
        obj = np.r_[np.zeros(nx), np.asarray(q, float).ravel()]

        L = self.lib
        model = ctypes.c_void_p()
        obj_a, obj_p = _arr(obj, ctypes.c_double)
        lb_a, lb_p = _arr(lb, ctypes.c_double)
        ub_a, ub_p = _arr(ub, ctypes.c_double)
        self._chk(L.GRBnewmodel(self.env, ctypes.byref(model), b'hz_qp', nv,
                                obj_p, lb_p, ub_p, vtype, None), env=True)
        try:
            beg_a, beg_p = _arr(Aeq.indptr[:-1], ctypes.c_int)
            ind_a, ind_p = _arr(Aeq.indices, ctypes.c_int)
            val_a, val_p = _arr(Aeq.data, ctypes.c_double)
            rhs_a, rhs_p = _arr(rhs, ctypes.c_double)
            self._chk(L.GRBaddconstrs(model, len(rhs), Aeq.nnz, beg_p, ind_p, val_p,
                                      sense, rhs_p, None), model=model)

            # 0.5 z'Pz: Gurobi adds terms for (i,j) and (j,i), so pass 0.5*P entries
            Pc = sp.coo_matrix(P)
            if Pc.nnz:
                qr_a, qr_p = _arr(Pc.row + nx, ctypes.c_int)
                qc_a, qc_p = _arr(Pc.col + nx, ctypes.c_int)
                qv_a, qv_p = _arr(0.5 * Pc.data, ctypes.c_double)
                self._chk(L.GRBaddqpterms(model, Pc.nnz, qr_p, qc_p, qv_p), model=model)

            menv = ctypes.c_void_p(L.GRBgetenv(model))
            for k, v in self.params.items():
                if v is not None:
                    self._set_param(menv, k, v)

            if start is not None or start_xb is not None:
                st = np.full(nv, 1e101)                                         # 1e101 = GRB_UNDEFINED
                if start is not None:
                    st[nx:] = np.asarray(start, float).ravel()
                if start_xb is not None:
                    xb = np.asarray(start_xb, float).ravel()
                    if xb.size == nGb:
                        xb = np.where(np.isnan(xb), 1e101, np.round(xb))
                        st[nGc:nx] = xb
                st_a, st_p = _arr(st, ctypes.c_double)
                self._chk(L.GRBsetdblattrarray(model, b'Start', 0, nv, st_p), model=model)

            self._chk(L.GRBoptimize(model), model=model)
            st = self._status(model, nGb)
            runtime, extended = st['runtime'], False

            # Phase 2 (self.extend): limit hit without a solution within extend['MIPGap'] ->
            # resume the same search (tree and incumbents kept) with the extend params.
            if (self.extend and st['status'] == TIME_LIMIT
                    and (st['sol_count'] == 0 or st['gap'] > self.extend.get('MIPGap', 0.0))):
                for k, v in self.extend.items():
                    self._set_param(menv, k, GRB_INFINITY if v is None else v)
                if self.total_time is not None:                      # cap on both phases
                    self._set_param(menv, 'TimeLimit', max(self.total_time - runtime, 0.0))
                self._chk(L.GRBoptimize(model), model=model)
                st = self._status(model, nGb)
                runtime += st['runtime']
                extended = True

            # stopped by the total cap (phase 2 hit its TimeLimit): best found, any gap
            capped = extended and self.total_time is not None and st['status'] == TIME_LIMIT
            out = dict(status=st['status'], status_name=STATUS_NAMES.get(st['status'], '?'),
                       sol_count=st['sol_count'], runtime=runtime, extended=extended,
                       capped=capped, z=None, xb=None, obj=np.inf, gap=np.inf)
            if st['sol_count'] > 0:
                x = np.zeros(nv)
                xp = x.ctypes.data_as(_c_double_p)
                self._chk(L.GRBgetdblattrarray(model, b'X', 0, nv, xp), model=model)
                out.update(z=x[nx:].copy(), xb=x[nGc:nx].copy(), obj=st['obj'], gap=st['gap'])
            return out
        finally:
            L.GRBfreemodel(model)

    def close(self):
        if self.env:
            self.lib.GRBfreeenv(self.env)
            self.env = ctypes.c_void_p()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
