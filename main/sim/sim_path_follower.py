"""Simulate the SVEA low-level path follower on saved MPC runs (.txt from proj_main_sim.py).

Usage:
    python sim_path_follower.py RUN.txt [RUN2.txt ...] [--controller yu|hu|mpc|slmpc] [--v-min V]
                                [--v-max V] [--reverse | --no-reverse] [--tau-v S] [--tail S]
                                [--horizon N] [--mpc-dt S] [--save PREFIX] [--no-show]
    python sim_path_follower.py UNCON.txt mpc N5 CON.txt nonlinGains --no-reverse

Tracker per file: words right after a file name apply to that file only:
  mpc / useMPC      nonlinear MPC tracker
  slmpc / useSLMPC  successive-linearization MPC tracker
  nonlinGains / yu  energy-aware node's nonlinear-gain law (Yu et al.)
  hu                exp_val node's law (Hu, Zhang, Rakheja)
  N<int>            MPC horizon for that file, mpc and slmpc (selects mpc if no other
                    tracker word)
Several tracker words after one file give one trajectory each (e.g. 'A.txt mpc slmpc N5').
Words before the first file set the default for files without their own words (e.g.
'useMPC N5 A.txt B.txt' runs both with the MPC); otherwise --controller / --horizon do
(default: yu, N = 5). Words are case-insensitive; options may come anywhere.

Each file's planned positions/velocities become the time-stamped motion plan that the
path_follower_svea node receives. The node's Ackermann controller is run at its control
period dT on a kinematic bicycle model (rear-axle reference, wheelbase L = 0.324 m), and
the result is drawn over the same xy plot as plot_saved_results.py: planned path '-o',
simulated vehicle path as a solid line in the same color. The nodes are only a reference;
the control laws are re-implemented here.

Controllers (--controller):
  yu (default)  svea_energy_aware_ws/src/path_follower_svea: "Yu et al." law with
                reversing. If |theta_e| > 90 deg, theta_e is shifted by pi, the law is
                evaluated, and v_cmd and phi_cmd are negated (the vehicle backs up).
                th_ref and om_ref are taken DELTA_T = 0.1 s ahead. Config: k1 = 2,
                k2 = 15, k3 = 4; v in [-1.8, 1.8] m/s here (the node's config has
                [-0.75, 0.75], slower than the MPC plans; use --v-min/--v-max for that).
  hu            svea_exp_val_ws/src/path_follower_svea: Hu, Zhang, Rakheja (non-adaptive).
                Config: k1 = k2 = k3 = 1, v in [0, 1.8] m/s (forward only).
  mpc           not from either node: nonlinear MPC on the kinematic bicycle model, inputs
                (v, delta) held for dt_mpc (default: the plan's sample time, 0.25 s) over
                N steps (default 5), within the speed limits and |delta| <= 35 deg. Cost:
                sum_k (p_k - p_ref,k)' Q (p_k - p_ref,k), positions only, Q = I, with
                p_ref,k the plan at t + k dt_mpc. Re-solved every dT (L-BFGS-B, warm start
                + constant full-lock / straight guesses). v in [-1.8, 1.8] m/s.
  slmpc         not from either node: successive-linearization MPC with the same model,
                horizon, step and cost as mpc, but inputs (v, w = v tan(delta) / L). Each
                solve linearizes the exact step map along a nominal input sequence (the
                previous solution and the best constant guess per driving direction),
                solves the convex QP
                [linearized positions, v bounds with the step direction fixed from the
                nominal, |w| <= kappa_max |v| (35 deg), heading trust region SL_TRUST_TH],
                re-rolls out exactly, and repeats up to SL_ITERS times; the iterate with the
                lowest exact cost is used. QPs solved with scipy SLSQP.
All: dT = 0.02 s, |delta| <= 0.611 rad (35 deg), v_cmd and delta clipped as in the node.

Reference built from the plan, as in the node / racetrack_node:
  v_ref  = |(xiDot, etaDot)|
  th_ref = atan2(etaDot, xiDot) (samples at rest take the heading of the nearest moving one)
  om_ref = finite difference of th_ref (forward / central / backward, wrapped)
  a_ref  = np.gradient(v_ref, t)   (hu only)
x, y, v, om interpolated linearly in time, th with wrapping (heading_interp).

Plant: x' = v cos th, y' = v sin th, th' = v tan(delta) / L (v may be negative). The
commands are held over dT. Speed tracks the clipped speed command, ideally (--tau-v 0,
default) or through a first-order lag with time constant tau_v.

--v-min V      override the lower clip of the speed command (the node's v_min)
--v-max V      override the upper clip (the node's v_max). Default 1.8 m/s for both
               controllers. The energy-aware node's own +-0.75 m/s (--v-min -0.75
               --v-max 0.75) is below the MPC plans' speeds (up to 1.41 m/s), so the
               vehicle falls behind the time-indexed reference and loses it.
--reverse / --no-reverse
               allow (default, as in the node) or forbid driving backwards. --no-reverse
               clips the speed command at >= 0 and turns off the yu law's backing-up
               branch. (hu's config has v_min = 0, so it only reverses with --v-min < 0.)
--horizon N    MPC horizon for mpc / slmpc (default 5; alone, implies --controller mpc).
               Same as the word N<int>.
--mpc-dt S     MPC prediction step [s] (default: the plan's sample time)
--tau-v S      first-order speed lag time constant [s] (default 0: ideal)
--tail S       keep simulating S seconds past the end of the plan (default 0)
--save PREFIX  write PREFIX_xy_tracking.pdf
--no-show      do not open the figure window (use with --save)
"""
import argparse
import re

import numpy as np

from main.sim.plot_saved_results import load_run, check_files

# ----------------------------------------------------------------------------
# Controller parameters (from each workspace's config/svea_config.yaml)
# ----------------------------------------------------------------------------
CONFIGS = {
    # v limits: the node's config has +-0.75 m/s, below the MPC plans' speeds (up to
    # 1.41 m/s), so +-1.8 m/s (the SVEA low-gear max) is used here instead.
    'yu': dict(k1=2.0, k2=15.0, k3=4.0, v_min=-1.8, v_max=1.8,
               source='svea_energy_aware_ws (Yu et al.)'),
    'hu': dict(k1=1.0, k2=1.0, k3=1.0, v_min=0.0, v_max=1.8,
               source='svea_exp_val_ws (Hu, Zhang, Rakheja)'),
    'mpc': dict(v_min=-1.8, v_max=1.8, source='MPC tracker (position cost only)'),
    'slmpc': dict(v_min=-1.8, v_max=1.8,
                  source='successive-linearization MPC tracker (position cost only)'),
}
MPC_TRACKERS = ('mpc', 'slmpc')
MPC_N_DEFAULT = 5
DT_CTRL = 0.02                 # control period dT [s]
WHEELBASE = 0.324              # [m]
MAX_STEER = 0.611              # [rad] (35 deg)
YU_DELTA_T = 0.1               # yu: th_ref / om_ref look-ahead [s]
N_SUB = 10                     # RK4 substeps per control period

# Plot colors. Plans (solid '-o', opaque), matching plot_saved_results.py:
COLOR = {True: (1.0, 0.0, 1.0), False: (0.0, 0.0, 1.0)}   # constrained: magenta, unconstrained: blue
EXTRA_COLORS = [(0.0, 0.6, 0.0), (1.0, 0.5, 0.0), (0.0, 0.7, 0.7), (0.5, 0.0, 0.5)]  # 2nd+ plan of a kind
# Simulated vehicle paths (all dashed), one color per (constrained plan?, tracker).
# Change any entry to recolor that trajectory (any matplotlib color: name, hex, RGB tuple).
TRACK_COLORS = {
    (False, 'yu'):    "#D30808",   # unconstrained, nonlinear gains (Yu)      orange
    (False, 'hu'):    '#8c564b',   # unconstrained, nonlinear gains (Hu)      brown
    (False, 'mpc'):   '#17becf',   # unconstrained, nonlinear MPC             cyan
    (False, 'slmpc'): "#6BEB15",   # unconstrained, successive-lin. MPC       black
    (True, 'yu'):     "#000000",   # constrained, nonlinear gains (Yu)        olive
    (True, 'hu'):     '#e6ab02',   # constrained, nonlinear gains (Hu)        gold
    (True, 'mpc'):    '#9467bd',   # constrained, nonlinear MPC               purple
    (True, 'slmpc'):  '#8b0000',   # constrained, successive-lin. MPC         dark red
}
TRACK_EXTRA_COLORS = ['#7f7f7f', '#2ca02c', '#1f3f5f', '#d62728']  # used if a pair repeats
TRACK_LINESTYLE = '--'
TRACK_LINEWIDTH = 1.5


def wrap(a):
    """Angle(s) wrapped to [-pi, pi)."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


# ----------------------------------------------------------------------------
# Motion plan from a saved run
# ----------------------------------------------------------------------------
def build_plan(t, x):
    """Plan arrays (t, x, y, v, th, om, a) from the saved states x = [xi; eta; xiDot; etaDot]."""
    v = np.hypot(x[2], x[3])
    th = np.arctan2(x[3], x[2])
    moving = np.flatnonzero(v > 1e-6)
    if moving.size == 0:
        raise ValueError('the run never moves; nothing to follow')
    # samples at rest: heading of the nearest moving sample (atan2(0, 0) = 0 is meaningless)
    for i in np.flatnonzero(v <= 1e-6):
        th[i] = th[moving[np.argmin(np.abs(moving - i))]]
    # om: same finite differences as racetrack_node.car_traj_2_rigid_traj
    n = len(t)
    om = np.zeros(n)
    for k in range(n):
        a, b = (k, k + 1) if k == 0 else (k - 1, k) if k == n - 1 else (k - 1, k + 1)
        om[k] = wrap(th[b] - th[a]) / (t[b] - t[a])
    return dict(t=t, x=x[0].copy(), y=x[1].copy(), v=v, th=th, om=om,
                a=np.gradient(v, t))


def heading_interp(tq, t_vec, th_vec):
    """PathFollower.heading_interp: linear interpolation of a wrapped heading, clamped."""
    if tq <= t_vec[0]:
        return th_vec[0]
    if tq >= t_vec[-1]:
        return th_vec[-1]
    i = np.searchsorted(t_vec, tq, side='right') - 1
    d_th = wrap(th_vec[i + 1] - th_vec[i])
    return wrap(th_vec[i] + d_th / (t_vec[i + 1] - t_vec[i]) * (tq - t_vec[i]))


# ----------------------------------------------------------------------------
# Controllers: PathFollower.ackermann_controller of each node (before clipping)
# ----------------------------------------------------------------------------
def tracking_errors(state, x_ref, y_ref, th_ref):
    px, py, th = state[0], state[1], state[2]
    xe = np.cos(th_ref) * (x_ref - px) + np.sin(th_ref) * (y_ref - py)
    ye = -np.sin(th_ref) * (x_ref - px) + np.cos(th_ref) * (y_ref - py)
    return xe, ye, float(wrap(th_ref - th))


def controller_hu(state, ref, g, reverse=True):
    """svea_exp_val_ws: Hu, Zhang, Rakheja, non-adaptive. Returns (v_cmd, phi_cmd, xe, ye, theta_e).
    The law has no reversing logic of its own (reverse is handled by the speed clip)."""
    xe, ye, theta_e = tracking_errors(state, ref['x'], ref['y'], ref['th'])
    with np.errstate(divide='ignore', invalid='ignore'):
        v_ref, om_ref, a_ref = np.float64(ref['v']), ref['om'], ref['a']   # numpy division, as in the node
        u1_star = v_ref * np.cos(theta_e) + g['k1'] * xe
        y_tilde = ye + g['k2'] * np.sin(theta_e) / (v_ref + 1e-9)
        u2_star = ((g['k3'] * y_tilde + 2 * v_ref * np.sin(theta_e)
                    + g['k2'] * np.cos(theta_e) * om_ref / (v_ref + 1e-9)
                    - g['k2'] * np.sin(theta_e) * a_ref / (v_ref ** 2 + 1e-9))
                   / (xe + g['k2'] * np.cos(theta_e) / v_ref + 1e-9))
        v_cmd = u1_star
        phi_cmd = np.arctan(WHEELBASE * u2_star / v_cmd)
    return float(v_cmd), float(phi_cmd), xe, ye, theta_e


def controller_yu(state, ref, g, reverse=True):
    """svea_energy_aware_ws: Yu et al., with reversing when |theta_e| > pi/2.
    reverse=False skips the backing-up branch (theta_e is used unshifted, forward only)."""
    xe, ye, theta_e = tracking_errors(state, ref['x'], ref['y'], ref['th'])
    going_backwards = False
    if reverse and theta_e > np.pi / 2:
        theta_e -= np.pi
        going_backwards = True
    elif reverse and theta_e < -np.pi / 2:
        theta_e += np.pi
        going_backwards = True
    with np.errstate(divide='ignore', invalid='ignore'):
        v_ref = np.float64(ref['v'])                      # om_ref / v_ref: numpy division, as in the node
        v_cmd = v_ref * np.cos(theta_e) + g['k1'] * xe
        sigma = (ref['om'] / v_ref + g['k2'] * (ye * np.cos(theta_e / 2.) - xe * np.sin(theta_e / 2.))
                 + g['k3'] * np.sin(theta_e / 2.) / (v_ref + 1e-9))
        phi_cmd = np.arctan(WHEELBASE * sigma)
    if going_backwards:
        v_cmd, phi_cmd = -v_cmd, -phi_cmd
    return float(v_cmd), float(phi_cmd), xe, ye, theta_e


CONTROLLERS = {'yu': controller_yu, 'hu': controller_hu}


# ----------------------------------------------------------------------------
# MPC tracker (not from either node): nonlinear MPC on the kinematic bicycle
# ----------------------------------------------------------------------------
def bicycle_arc(px, py, th, v, delta, dt):
    """Exact kinematic-bicycle step for constant (v, delta) over dt (a straight line or an arc)."""
    w = v * np.tan(delta) / WHEELBASE
    if abs(w * dt) < 1e-9:
        return px + v * dt * np.cos(th), py + v * dt * np.sin(th), th
    th1 = th + w * dt
    r = v / w
    return px + r * (np.sin(th1) - np.sin(th)), py - r * (np.cos(th1) - np.cos(th)), th1


class MPCTracker:
    """Receding-horizon tracker of the time-indexed reference positions.

    Decision variables: (v_k, delta_k), k = 0..N-1, each held for dt_mpc, within
    v in [lo, hi] and |delta| <= MAX_STEER. Cost: sum_{k=1..N} (p_k - p_ref(t + k dt_mpc))'
    Q (p_k - p_ref(t + k dt_mpc)) on position only, Q = I (no velocity or input terms, so the
    scale of Q does not matter). Solved by L-BFGS-B (box bounds) from the previous solution
    and from the best constant full-lock / straight guess; the better result is applied.
    """

    def __init__(self, plan, N, dt_mpc, lo, hi, Q=None):
        self.plan, self.N, self.dt, self.lo, self.hi = plan, int(N), float(dt_mpc), lo, hi
        self.Q = np.eye(2) if Q is None else np.asarray(Q, dtype=float)
        self.bounds = [(lo, hi)] * self.N + [(-MAX_STEER, MAX_STEER)] * self.N
        self.prev = None
        self.solve_times = []
        vs = [hi] + ([lo] if lo < 0 else [])
        self.guesses = [np.r_[np.full(self.N, v), np.full(self.N, d)]
                        for v in vs for d in (-MAX_STEER, 0.0, MAX_STEER)]

    def cost(self, z, s0, ref):
        v, d = z[:self.N], z[self.N:]
        px, py, th = s0[0], s0[1], s0[2]
        J = 0.0
        for k in range(self.N):
            px, py, th = bicycle_arc(px, py, th, v[k], d[k], self.dt)
            e = np.array([px - ref[0, k], py - ref[1, k]])
            J += e @ self.Q @ e
        return J

    def __call__(self, t, s):
        import time
        from scipy.optimize import minimize
        tq = t + self.dt * np.arange(1, self.N + 1)
        ref = np.vstack([np.interp(tq, self.plan['t'], self.plan['x']),
                         np.interp(tq, self.plan['t'], self.plan['y'])])
        tic = time.perf_counter()
        # optimize from the warm start (last solution, DT_CTRL << dt_mpc ago, so no shift)
        # and from the best constant guess
        best_guess = min(self.guesses, key=lambda z: self.cost(z, s, ref))
        best = None
        for z0 in [z for z in (self.prev, best_guess) if z is not None]:
            res = minimize(self.cost, z0, args=(s, ref), method='L-BFGS-B', bounds=self.bounds)
            if best is None or res.fun < best.fun:
                best = res
        self.solve_times.append(time.perf_counter() - tic)
        self.prev = best.x
        return float(best.x[0]), float(best.x[self.N])


# ----------------------------------------------------------------------------
# Successive-linearization MPC tracker (not from either node)
# ----------------------------------------------------------------------------
SL_ITERS = 3            # linearize -> QP iterations per solve (from each nominal)
SL_TRUST_TH = 0.5       # trust region on the heading deviation from the nominal [rad]
SL_TOL = 1e-4           # stop iterating when the input change is below this (inf-norm)
KAPPA_MAX = np.tan(MAX_STEER) / WHEELBASE   # max curvature [1/m]


def _sinc(y):
    """sin(y) / y and its derivative, smooth through y = 0."""
    if abs(y) < 1e-6:
        return 1.0 - y * y / 6.0, -y / 3.0
    return np.sin(y) / y, (y * np.cos(y) - np.sin(y)) / (y * y)


def bicycle_step_vw(x, v, w, dt):
    """Exact kinematic-bicycle step for constant speed v and turn rate w = v tan(delta) / L
    over dt (same motion as bicycle_arc), plus its Jacobians A = d x+/d x, B = d x+/d (v, w).
    x = (px, py, th). The chord has length v dt sinc(w dt / 2) along th + w dt / 2."""
    px, py, th = x
    y = w * dt / 2
    sn, dsn = _sinc(y)
    a = th + y
    ca, sa = np.cos(a), np.sin(a)
    xn = np.array([px + v * dt * sn * ca, py + v * dt * sn * sa, th + w * dt])
    A = np.array([[1.0, 0.0, -v * dt * sn * sa],
                  [0.0, 1.0, v * dt * sn * ca],
                  [0.0, 0.0, 1.0]])
    h = dt / 2
    B = np.array([[dt * sn * ca, v * dt * h * (dsn * ca - sn * sa)],
                  [dt * sn * sa, v * dt * h * (dsn * sa + sn * ca)],
                  [0.0, dt]])
    return xn, A, B


class SLMPCTracker:
    """Successive-linearization MPC tracker of the time-indexed reference positions.

    Same horizon, step dt_mpc and cost as MPCTracker (sum_k (p_k - p_ref,k)' Q (p_k - p_ref,k),
    positions only, Q = I), but with inputs u_k = (v_k, w_k), speed and turn rate, and the
    nonlinear dynamics handled by linearization:

      1. Nominal: an input sequence u_bar (the previous solution, and the best constant
         full-lock / straight guess per driving direction: forward, and reverse when
         allowed), rolled out exactly from the measured state.
      2. Linearize the exact step map along the nominal: dx_{k+1} = A_k dx_k + B_k du_k
         (dx_0 = 0), condensed to positions p = p_bar + S (u - u_bar).
      3. Convex QP in u:  min |p_bar + S (u - u_bar) - p_ref|_Q^2  subject to
           direction of each step fixed from the nominal (sigma_k = sign(v_bar_k), + if 0):
             v_k in [0, v_max] (sigma = +1) or [v_min, 0] (sigma = -1)
           steering limit |tan delta| <= tan(35 deg), i.e. |w_k| <= kappa_max sigma_k v_k
             (linear once the direction is fixed)
           trust region |th_k - th_bar_k| <= SL_TRUST_TH, k = 1..N (th is linear in w)
      4. u_bar <- QP solution, re-roll out exactly, repeat (SL_ITERS times or until the
         input change is below SL_TOL), keeping the iterate with the lowest exact cost.
    The applied steering is delta_0 = atan(L w_0 / v_0) (0 at v_0 = 0). The QP is solved with
    scipy SLSQP (exact gradient and constraint Jacobians), since no QP solver is installed.
    """

    def __init__(self, plan, N, dt_mpc, lo, hi, Q=None):
        self.plan, self.N, self.dt, self.lo, self.hi = plan, int(N), float(dt_mpc), lo, hi
        self.Q = np.eye(2) if Q is None else np.asarray(Q, dtype=float)
        self.prev = None
        self.solve_times = []
        self.n_qp = []
        N = self.N
        # constant full-lock / straight guesses, grouped by driving direction: the QP keeps
        # each step's direction from its nominal, so reversing needs a reversing nominal
        dirs = [hi] + ([lo] if lo < 0 else [])
        self.guess_groups = [[np.r_[np.full(N, v), np.full(N, c * KAPPA_MAX * abs(v))]
                              for c in (-1.0, 0.0, 1.0)] for v in dirs]
        # th_k - th_0 = dt sum_{j<k} w_j  ->  rows k = 1..N of a lower-triangular sum
        self.Th = self.dt * np.tril(np.ones((N, N)))

    def rollout(self, x0, u):
        """Exact rollout: positions (N x 2), headings (N), and the condensed position
        sensitivity S (2N x 2N) to u = (v_0..v_{N-1}, w_0..w_{N-1})."""
        N = self.N
        x = np.asarray(x0, dtype=float)
        M = np.zeros((3, 2 * N))                           # d x_k / d u
        P, TH, S = np.zeros((N, 2)), np.zeros(N), np.zeros((2 * N, 2 * N))
        for k in range(N):
            x, A, B = bicycle_step_vw(x, u[k], u[N + k], self.dt)
            M = A @ M
            M[:, k] += B[:, 0]
            M[:, N + k] += B[:, 1]
            P[k], TH[k] = x[:2], x[2]
            S[2 * k:2 * k + 2] = M[:2]
        return P, TH, S

    def exact_cost(self, P, ref):
        E = P - ref.T
        return float(np.einsum('ki,ij,kj->', E, self.Q, E))

    def qp(self, u_bar, P, TH, S, ref):
        """One convexified subproblem around the nominal (u_bar, P, TH, S)."""
        from scipy.optimize import minimize
        N = self.N
        r = (ref.T - P).ravel()                            # p_ref - p_bar, stacked (x, y) per k
        Qb = np.kron(np.eye(N), self.Q)
        H = 2 * S.T @ Qb @ S
        g0 = -2 * S.T @ Qb @ r                             # gradient at du = 0

        def f(u):
            du = u - u_bar
            return 0.5 * du @ H @ du + g0 @ du

        def jac(u):
            return H @ (u - u_bar) + g0

        sig = np.where(u_bar[:N] >= 0, 1.0, -1.0)
        bounds = [(0.0, self.hi) if s > 0 else (self.lo, 0.0) for s in sig] + [(None, None)] * N
        I = np.eye(N)
        # A_ub u <= b_ub:  w - k s v <= 0,  -w - k s v <= 0,  +-(Th (w - w_bar)) <= trust
        A_ub = np.vstack([np.c_[-KAPPA_MAX * np.diag(sig), I],
                          np.c_[-KAPPA_MAX * np.diag(sig), -I],
                          np.c_[np.zeros((N, N)), self.Th],
                          np.c_[np.zeros((N, N)), -self.Th]])
        tw = self.Th @ u_bar[N:]
        b_ub = np.r_[np.zeros(2 * N), SL_TRUST_TH + tw, SL_TRUST_TH - tw]
        cons = {'type': 'ineq', 'fun': lambda u: b_ub - A_ub @ u, 'jac': lambda u: -A_ub}
        # start from the nominal, projected onto the speed bounds (the cone may then need
        # w scaled down; SLSQP handles an infeasible start)
        u0 = u_bar.copy()
        u0[:N] = np.clip(u0[:N], [b[0] for b in bounds[:N]], [b[1] for b in bounds[:N]])
        res = minimize(f, u0, jac=jac, bounds=bounds, constraints=[cons], method='SLSQP',
                       options={'maxiter': 100, 'ftol': 1e-10})
        return res.x

    def solve_from(self, x0, u_bar, ref):
        """SL iterations from one nominal; returns (best exact cost, best u, QPs solved)."""
        P, TH, S = self.rollout(x0, u_bar)
        best_J, best_u = self.exact_cost(P, ref), u_bar
        n = 0
        for _ in range(SL_ITERS):
            u_new = self.qp(u_bar, P, TH, S, ref)
            n += 1
            P, TH, S = self.rollout(x0, u_new)
            J = self.exact_cost(P, ref)
            if J < best_J:
                best_J, best_u = J, u_new
            if np.max(np.abs(u_new - u_bar)) < SL_TOL:
                break
            u_bar = u_new
        return best_J, best_u, n

    def __call__(self, t, s):
        import time
        tq = t + self.dt * np.arange(1, self.N + 1)
        ref = np.vstack([np.interp(tq, self.plan['t'], self.plan['x']),
                         np.interp(tq, self.plan['t'], self.plan['y'])])
        x0 = s[:3]
        tic = time.perf_counter()
        nominals = [] if self.prev is None else [self.prev]
        for group in self.guess_groups:             # best constant guess per direction
            nominals.append(min(group, key=lambda u: self.exact_cost(self.rollout(x0, u)[0], ref)))
        best, n_qp = None, 0
        for u_bar in nominals:
            J, u, n = self.solve_from(x0, u_bar, ref)
            n_qp += n
            if best is None or J < best[0]:
                best = (J, u)
        self.solve_times.append(time.perf_counter() - tic)
        self.n_qp.append(n_qp)
        self.prev = best[1]
        v0, w0 = float(best[1][0]), float(best[1][self.N])
        delta = float(np.arctan(WHEELBASE * w0 / v0)) if abs(v0) > 1e-9 else 0.0
        return v0, delta


# ----------------------------------------------------------------------------
# Plant: kinematic bicycle (rear axle), speed with optional first-order lag
# ----------------------------------------------------------------------------
def bicycle_rhs(s, v_cmd, delta, tau_v):
    px, py, th, v = s
    dv = 0.0 if tau_v <= 0 else (v_cmd - v) / tau_v
    return np.array([v * np.cos(th), v * np.sin(th), v * np.tan(delta) / WHEELBASE, dv])


def step_plant(s, v_cmd, delta, tau_v, dt):
    if tau_v <= 0:
        s = s.copy()
        s[3] = v_cmd                                       # ideal speed tracking
    h = dt / N_SUB
    for _ in range(N_SUB):
        k1 = bicycle_rhs(s, v_cmd, delta, tau_v)
        k2 = bicycle_rhs(s + h / 2 * k1, v_cmd, delta, tau_v)
        k3 = bicycle_rhs(s + h / 2 * k2, v_cmd, delta, tau_v)
        k4 = bicycle_rhs(s + h * k3, v_cmd, delta, tau_v)
        s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    s[2] = wrap(s[2])
    return s


def speed_limits(controller, v_min=None, v_max=None, reverse=True):
    """Speed command clip [lo, hi]: the config's, overridden by v_min / v_max; lo >= 0
    when reverse is False."""
    g = CONFIGS[controller]
    lo = g['v_min'] if v_min is None else v_min
    hi = g['v_max'] if v_max is None else v_max
    return (lo if reverse else max(lo, 0.0)), hi


def simulate(plan, controller='yu', tau_v=0.0, tail=0.0, v_min=None, v_max=None, reverse=True,
             mpc_N=MPC_N_DEFAULT, mpc_dt=None):
    """Closed loop from the plan's first pose at rest. Returns a dict of time histories.
    v_min / v_max override the controller config's speed clip. reverse=False keeps the
    vehicle from backing up (speed clip >= 0, and the yu law's backing-up branch is off).
    controller='mpc' / 'slmpc': MPCTracker / SLMPCTracker with horizon mpc_N and step mpc_dt
    (default: the plan's sample time)."""
    g = CONFIGS[controller]
    lo, hi = speed_limits(controller, v_min, v_max, reverse)
    mpc = None
    if controller in MPC_TRACKERS:
        dt_m = float(np.diff(plan['t']).min()) if mpc_dt is None else mpc_dt
        cls = MPCTracker if controller == 'mpc' else SLMPCTracker
        mpc = cls(plan, mpc_N, dt_m, lo, hi)
    else:
        law = CONTROLLERS[controller]
    look = YU_DELTA_T if controller == 'yu' else 0.0
    tp = plan['t']
    n = int(np.floor((tp[-1] + tail - tp[0]) / DT_CTRL)) + 1
    s = np.array([plan['x'][0], plan['y'][0], plan['th'][0], 0.0])
    T, S = np.zeros(n), np.zeros((n, 4))
    CMD = np.zeros((n, 2))                                 # clipped v_cmd, steering
    E = np.zeros((n, 3))                                   # xe, ye, theta_e (as the law uses it)
    n_nan = 0
    for i in range(n):
        t = tp[0] + i * DT_CTRL
        ref = dict(x=np.interp(t, tp, plan['x']), y=np.interp(t, tp, plan['y']),
                   v=np.interp(t, tp, plan['v']),
                   th=heading_interp(t + look, tp, plan['th']),
                   om=np.interp(t + look, tp, plan['om']),
                   a=np.interp(t, tp, plan['a']))
        if mpc is not None:
            v_cmd, phi_cmd = mpc(t, s)
            xe, ye, th_e = tracking_errors(s, ref['x'], ref['y'], ref['th'])
        else:
            v_cmd, phi_cmd, xe, ye, th_e = law(s, ref, g, reverse=reverse)
        if not np.isfinite(v_cmd):
            v_cmd, n_nan = 0.0, n_nan + 1
        if not np.isfinite(phi_cmd):                       # e.g. 0/0 at rest; the node would send nan
            phi_cmd, n_nan = 0.0, n_nan + 1
        v_cmd = float(np.clip(v_cmd, lo, hi))
        delta = float(np.clip(phi_cmd, -MAX_STEER, MAX_STEER))
        T[i], S[i], CMD[i], E[i] = t, s, (v_cmd, delta), (xe, ye, th_e)
        s = step_plant(s, v_cmd, delta, tau_v, DT_CTRL)
    out = dict(t=T, s=S, cmd=CMD, err=E, n_nan=n_nan)
    if mpc is not None:
        out['solve_times'] = np.array(mpc.solve_times)
        out['mpc_dt'] = mpc.dt
        if hasattr(mpc, 'n_qp'):
            out['n_qp'] = np.array(mpc.n_qp)
    return out


# ----------------------------------------------------------------------------
# File metadata and plotting
# ----------------------------------------------------------------------------
def is_constrained(path):
    """useTurningConstraint from the file's settings block (else guessed from the name)."""
    with open(path) as f:
        for line in f:
            m = re.match(r'#\s*useTurningConstraint\s*=\s*(\w+)', line)
            if m:
                return m.group(1) == 'True'
    name = path.lower()
    return 'constrained' in name and 'unconstrained' not in name


def report(path, sim, plan):
    t, (xe, ye, _) = sim['t'], sim['err'].T
    on = t <= plan['t'][-1]
    # errors to the time-indexed reference, independent of the law's theta_e shift
    xr, yr = np.interp(t, plan['t'], plan['x']), np.interp(t, plan['t'], plan['y'])
    dist = np.hypot(sim['s'][:, 0] - xr, sim['s'][:, 1] - yr)
    sat = np.abs(sim['cmd'][:, 1]) >= MAX_STEER - 1e-9
    rev = sim['s'][:, 3] < -1e-9
    print(f'{path}:')
    print(f'  along-track error  max {np.abs(xe[on]).max():.3f} m, RMS {np.sqrt(np.mean(xe[on] ** 2)):.3f} m')
    print(f'  cross-track error  max {np.abs(ye[on]).max():.3f} m, RMS {np.sqrt(np.mean(ye[on] ** 2)):.3f} m')
    print(f'  distance to reference point  max {dist[on].max():.3f} m, at the end of the plan '
          f'{dist[np.flatnonzero(on)[-1]]:.3f} m')
    print(f'  steering saturated on {sat[on].sum()} / {on.sum()} control steps '
          f'(|delta| = {np.degrees(MAX_STEER):.1f} deg); reversing on {rev[on].sum()} steps')
    if sim['n_nan']:
        print(f'  {sim["n_nan"]} non-finite command(s) replaced by 0 (the node would publish nan)')
    if 'solve_times' in sim:
        st = sim['solve_times']
        qp = (f', QPs per step mean {sim["n_qp"].mean():.1f}, max {sim["n_qp"].max()}'
              if 'n_qp' in sim else '')
        print(f'  MPC (dt_mpc = {sim["mpc_dt"]:g} s): solve time mean {st.mean() * 1e3:.1f} ms, '
              f'max {st.max() * 1e3:.1f} ms{qp}')


TRACKER_WORDS = {'mpc': 'mpc', 'usempc': 'mpc', 'slmpc': 'slmpc', 'useslmpc': 'slmpc',
                 'nonlingains': 'yu', 'yu': 'yu', 'hu': 'hu'}


def tracker_label(ctrl, N):
    return {'yu': 'NCL', 'hu': 'NCL', 'slmpc': f'MPC'}.get(ctrl, f'MPC N={N}')


AXIS_LABEL_SIZE = 13                                        # draw_map uses 16


def file_specs(tokens, default_ctrl, default_N):
    """Split the positional arguments into files and per-file tracker words.

    Words (case-insensitive) after a file name apply to that file: mpc / useMPC,
    nonlinGains (= yu), yu, hu, and N<int> (MPC horizon; selects mpc unless another tracker
    word is given). Several tracker words give one simulated trajectory each. Words before
    the first file set the default for files without their own; --controller / --horizon
    set it otherwise. Returns [{path, controllers (list), horizon}].
    """
    glob = {'controllers': [], 'horizon': None}
    specs, cur = [], glob
    for a in tokens:
        m = re.fullmatch(r'[Nn](\d+)', a)
        if a.lower() in TRACKER_WORDS:
            c = TRACKER_WORDS[a.lower()]
            if c not in cur['controllers']:
                cur['controllers'].append(c)
        elif m:
            if int(m.group(1)) < 1:
                raise ValueError(f'{a}: the MPC horizon must be >= 1')
            cur['horizon'] = int(m.group(1))
        else:
            cur = {'path': a, 'controllers': [], 'horizon': None}
            specs.append(cur)
    if not specs:
        raise ValueError('no result files given')
    # defaults: words before the first file, then --controller / --horizon; a horizon
    # without a tracker selects mpc, nothing at all selects yu
    d_N = glob['horizon'] or default_N
    d_ctrl = glob['controllers'] or [default_ctrl or ('mpc' if d_N is not None else 'yu')]
    d_N = d_N or MPC_N_DEFAULT
    for sp in specs:
        if not sp['controllers']:
            sp['controllers'] = ['mpc'] if sp['horizon'] is not None else list(d_ctrl)
        if sp['horizon'] is None:
            sp['horizon'] = d_N
    return specs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('files', nargs='+',
                    help='saved .txt run(s) from proj_main_sim.py, each optionally followed by '
                         'tracker words for that file: mpc (or useMPC), slmpc (or useSLMPC), '
                         'nonlinGains (= yu), yu, hu, N<int> (MPC horizon, implies mpc). Words '
                         'before the first file apply to every file without its own.')
    ap.add_argument('--controller', choices=sorted(CONFIGS), default=None,
                    help='tracker for files without their own word. yu: svea_energy_aware_ws '
                         '(default); hu: svea_exp_val_ws; mpc: nonlinear MPC tracker; slmpc: '
                         'successive-linearization MPC tracker (both position cost only)')
    ap.add_argument('--horizon', '-N', type=int, default=None,
                    help=f'MPC horizon for files without their own N<int> (default {MPC_N_DEFAULT}; '
                         'given alone, implies --controller mpc)')
    ap.add_argument('--mpc-dt', type=float, default=None,
                    help="MPC prediction step [s] (default: the plan's sample time)")
    ap.add_argument('--v-min', type=float, default=None,
                    help="override the lower clip of the speed command (the node's v_min) [m/s]")
    ap.add_argument('--v-max', type=float, default=None,
                    help="override the upper clip of the speed command (the node's v_max) [m/s]")
    ap.add_argument('--reverse', action=argparse.BooleanOptionalAction, default=True,
                    help='allow the vehicle to drive backwards (default: allowed, as in the node); '
                         '--no-reverse keeps it moving forward only')
    ap.add_argument('--tau-v', type=float, default=0.0, help='speed lag time constant [s] (0: ideal)')
    ap.add_argument('--tail', type=float, default=0.0,
                    help='seconds simulated past the end of the plan (the node then holds the last '
                         'reference point and speed)')
    ap.add_argument('--save', metavar='PREFIX', help='save the figure as PREFIX_xy_tracking.pdf')
    ap.add_argument('--no-show', action='store_true', help='do not show the figure')
    args = ap.parse_intermixed_args()           # files and options in any order
    if args.horizon is not None and args.horizon < 1:
        ap.error('the MPC horizon must be >= 1')
    try:
        specs = file_specs(args.files, args.controller, args.horizon)
    except ValueError as e:
        ap.error(str(e))
    check_files([sp['path'] for sp in specs])

    import matplotlib
    if args.no_show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import main.sim.proj_main_sim as pms                  # map, goal, final_step_of

    fig, ax = plt.subplots(figsize=(8, 5))
    with pms.solver_output():                    # the goal plot may solve
        handles, names = pms.draw_map(ax)
    n_map = len(handles)                         # map entries first, then Start
    ax.xaxis.label.set_size(AXIS_LABEL_SIZE)
    ax.yaxis.label.set_size(AXIS_LABEL_SIZE)
    used, extra = set(), iter(EXTRA_COLORS)
    used_track, extra_track = set(), iter(TRACK_EXTRA_COLORS)
    start = None
    paths = [sp['path'] for sp in specs]
    for sp in specs:
        path, N_mpc = sp['path'], sp['horizon']
        t, x, u = load_run(path)
        k = pms.final_step_of(x)                 # same part of the run as the standard plot
        plan = build_plan(t[:k + 1], x[:, :k + 1])

        con = is_constrained(path)
        c = COLOR[con] if COLOR[con] not in used else next(extra, None)
        used.add(c)
        lab = 'Constrained Plan' if con else 'Unconstrained Plan'
        if len(paths) > 1 and sum(is_constrained(p) == con for p in paths) > 1:
            lab += f' ({path})'
        h_plan, = ax.plot(x[0, 1:k + 1], x[1, 1:k + 1], '-o', color=c, mfc=c, ms=4, lw=2)
        handles.append(h_plan)
        names.append(lab)

        for ctrl in sp['controllers']:
            g = CONFIGS[ctrl]
            lo, hi = speed_limits(ctrl, args.v_min, args.v_max, args.reverse)
            if ctrl in MPC_TRACKERS:
                dt_txt = f'{args.mpc_dt:g} s' if args.mpc_dt else "plan's sample time"
                params = f'N = {N_mpc}, dt_mpc = {dt_txt}, Q = I'
                if ctrl == 'slmpc':
                    params += f', {SL_ITERS} SL iterations, heading trust region {SL_TRUST_TH} rad'
            else:
                params = f"k1 = {g['k1']}, k2 = {g['k2']}, k3 = {g['k3']}"
            print(f"{path}: tracker {g['source']}; {params}, v in [{lo}, {hi}] m/s, "
                  f"reverse {'allowed' if args.reverse and lo < 0 else 'off'}")
            sim = simulate(plan, controller=ctrl, tau_v=args.tau_v, tail=args.tail,
                           v_min=args.v_min, v_max=args.v_max, reverse=args.reverse,
                           mpc_N=N_mpc, mpc_dt=args.mpc_dt)
            report(path, sim, plan)
            ct = TRACK_COLORS[(con, ctrl)]
            if (con, ctrl) in used_track:            # same plan kind + tracker twice
                ct = next(extra_track, ct)
            used_track.add((con, ctrl))
            h_veh, = ax.plot(sim['s'][:, 0], sim['s'][:, 1], ls=TRACK_LINESTYLE, color=ct,
                             lw=TRACK_LINEWIDTH)
            handles.append(h_veh)
            names.append(f'{lab.replace(" Plan", "")}: {tracker_label(ctrl, N_mpc)}')
        start = ax.scatter(x[0, 0], x[1, 0], s=30, c='r', zorder=5)
    handles.insert(n_map, start)
    names.insert(n_map, 'Start')
    ax.legend(handles, names, ncol=min(len(names), 3), frameon=False, fontsize=12,
              loc='lower center', bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()

    if args.save:
        out = f'{args.save}_xy_tracking.pdf'
        fig.savefig(out, format='pdf', bbox_inches='tight')
        print('saved', out)
    if not args.no_show:
        plt.show()


if __name__ == '__main__':
    main()
