"""Simulate the SVEA low-level path follower on saved MPC runs (.txt from proj_main_sim.py,
or a *_plan.txt mission plan from hz_mpc_planner).

Usage:
    python sim_path_follower.py RUN.txt [RUN2.txt ...] [--controller yu|hu|mpc|slmpc] [--v-min V]
                                [--v-max V] [--reverse | --no-reverse] [--time-sync | --no-time-sync]
                                [--start-yaw DEG] [--tau-v S] [--max-time S] [--horizon N]
                                [--mpc-dt S] [--save PREFIX] [--no-show]
    python sim_path_follower.py UNCON.txt mpc N5 CON.txt nonlinGains

The defaults are the experimental runs' settings: svea_hz_mpc_ws, compute_full_plan_first,
path_follower_svea section of hz_mpc_planner/config/hz_mpc_params.yaml (see ROS_WS below).
The pre-experiment behaviour (clock-driven reference, +-1.8 m/s, reversing) is
    --no-time-sync --v-min -1.8 --v-max 1.8 --reverse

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

Each file's states and inputs become the time-stamped motion plan that the
path_follower_svea node receives, published as hz_mpc_planner does (see Motion plan below).
The node's controller is run at its control period dT on a kinematic bicycle model
(rear-axle reference, wheelbase L = 0.324 m), and the result is drawn over the same xy plot
as plot_saved_results.py: planned path '-o', simulated vehicle path dashed. The nodes are
only a reference; the control laws are re-implemented here.

Settings of the experimental runs (ROS_WS below), used as the defaults:
  controller_type yu, k1 = 2, k2 = 15, k3 = 4, dT = 0.02 s, v in [-0.75, 1.0] m/s,
  forward_only true (no reversing: v_cmd >= 0, no flip in the Yu law), max steering
  0.611 rad (35 deg), wheelbase 0.324 m, heading_lookahead 0.1 s (th_ref and om_ref, every
  law), plan_timeout 0.5 s, time_sync true with time_sync_stall_timeout 10 s; planner:
  plan_samples_per_step 10, heading_speed_eps 0.05 m/s, run ends at the final TL region.

Controllers (--controller):
  yu (default)  path_follower_svea "Yu et al." law. With reversing allowed (--reverse), if
                |theta_e| > 90 deg, theta_e is shifted by pi, the law is evaluated, and
                v_cmd and phi_cmd are negated (the vehicle backs up). The node's epsilon on
                om_ref / v_ref is used (no NaN at a zero-speed reference).
  hu            path_follower_svea Hu, Zhang, Rakheja (non-adaptive), with the node's
                epsilons. The ROS ws gives every law the same k1, k2, k3 (2, 15, 4); this
                law was never tuned for them (svea_exp_val_ws used k1 = k2 = k3 = 1).
  mpc           not from the node: nonlinear MPC on the kinematic bicycle model, inputs
                (v, delta) held for dt_mpc (default: the plan's MPC step, 0.25 s) over
                N steps (default 5), within the speed limits and |delta| <= 35 deg. Cost:
                sum_k (p_k - p_ref,k)' Q (p_k - p_ref,k), positions only, Q = I, with
                p_ref,k the plan at t_ref + k dt_mpc. Re-solved every dT (L-BFGS-B, warm
                start + constant full-lock / straight guesses).
  slmpc         not from the node: successive-linearization MPC with the same model,
                horizon, step and cost as mpc, but inputs (v, w = v tan(delta) / L). Each
                solve linearizes the exact step map along a nominal input sequence (the
                previous solution and the best constant guess per driving direction),
                solves the convex QP
                [linearized positions, v bounds with the step direction fixed from the
                nominal, |w| <= kappa_max |v| (35 deg), heading trust region SL_TRUST_TH],
                re-rolls out exactly, and repeats up to SL_ITERS times; the iterate with the
                lowest exact cost is used. QPs solved with scipy SLSQP.
All: v_cmd and delta clipped as in the node.

Motion plan, as hz_mpc_planner.publish_trajectory (compute_full_plan_first):
  the exact double-integrator path through the saved states under the saved inputs,
  PLAN_SAMPLES_PER_STEP samples per MPC step;
  v_ref  = |velocity|
  th_ref = atan2(velocity) while |velocity| > HEADING_SPEED_EPS, else held (the first
           samples hold the car's start heading)
  om_ref = (vx ay - vy ax) / |v|^2 while moving, else 0
  a_ref  = np.gradient(v_ref, t)   (hu only; the node passes 0, kept as before)
x, y, v, om interpolated linearly in time, th with wrapping (heading_interp).

Reference time t_ref (path_follower_node.reference_time):
  time_sync (default): the car's projection onto the plan's path: the first plan time at or
    after the current t_ref where the along-track error (reference heading direction) is
    >= 0, searched SYNC_WINDOW s ahead, advancing at most dT per tick. The reference waits
    while the car falls behind. At the first tick t_ref is the plan start + dT (the node
    takes the first odometry time, which is after the plan's stamp). If t_ref advances
    less than 10 % of the elapsed time over time_sync_stall_timeout, the follower stops.
  --no-time-sync: the plan runs on the clock (t_ref = t).
The run ends (car stopped) when, as in the planner / follower: the final TL region is
reached; t_ref is past the plan's end + plan_timeout (follower) or + 1 s (planner); the
follower stalled; or --max-time.

Plant: x' = v cos th, y' = v sin th, th' = v tan(delta) / L (v may be negative). The
commands are held over dT. Speed tracks the clipped speed command through a first-order
lag with time constant tau_v (TAU_V at the top, or --tau-v; 0: ideal). The car starts at the
plan's start position, at rest, with heading --start-yaw (default: the plan's first
moving heading).

--v-min V      override the lower clip of the speed command (the node's v_min, -0.75)
--v-max V      override the upper clip (the node's v_max, 1.0)
--reverse / --no-reverse
               allow or forbid (default, forward_only: true) driving backwards.
               --no-reverse clips the speed command at >= 0 and turns off the yu law's
               backing-up branch.
--time-sync / --no-time-sync
               reference = the car's projection onto the plan (default, as in the runs)
               or the plan at the current time
--start-yaw DEG  the car's heading at the start [deg] (default: the plan's first moving
               heading)
--horizon N    MPC horizon for mpc / slmpc (default 5; alone, implies --controller mpc).
               Same as the word N<int>.
--mpc-dt S     MPC prediction step [s] (default: the plan's MPC step)
--tau-v S      first-order speed lag time constant [s] (default TAU_V; 0: ideal)
--max-time S   stop the simulation after S seconds (default 120)
--save PREFIX  write PREFIX_xy_tracking.pdf
--no-show      do not open the figure window (use with --save)
"""
import argparse
import re

import numpy as np

from main.sim.plot_saved_results import load_run, check_files, COLORS, STYLE, START_STYLE, LEGEND_FONTSIZE

USE_STALL_TIMEOUT = False       # False: never stop on a stall (the run goes on to the goal or
                               # --max-time); True: stop as the node does after STALL_TIMEOUT
TAU_V = 0.45                   # [s] first-order speed lag: v' = (v_cmd - v) / TAU_V, so the car
                               # reaches ~63 % of a speed step after TAU_V (0: ideal, v = v_cmd).
                               # 0.45 s = fit of mocap speed to the commanded speed in the 4
                               # moving 2026-12-08 rosbags (0.40, 0.46, 0.42, 0.50 s). --tau-v overrides.
MPC_TIME_SYNC = False          # time_sync for the mpc / slmpc trackers. False: their reference
                               # runs on the clock, so they cut hairpins instead of stopping
                               # (with time_sync the reference waits for the car and a stopped
                               # car is their optimum). The yu / hu laws use --time-sync.
RUN_PAST_PLAN_END = True       # clock reference (time_sync off): True: keep going after the plan
                               # ends (reference held at its last point) until the final goal,
                               # a stop, or --max-time; False: end 0.5 s after the plan, as the node

# ----------------------------------------------------------------------------
# Parameters of the experimental runs: svea_hz_mpc_ws,
# src/hz_mpc_planner/config/hz_mpc_params.yaml (/path_follower_svea and /** sections)
# and hz_mpc_planner/planner_node.py defaults
# ----------------------------------------------------------------------------
ROS_WS = 'svea_hz_mpc_ws (hz_mpc_params.yaml)'
V_MIN, V_MAX = -0.75, 1.0      # v_min / v_max (v_max 1.0 so plans up to 1 m/s are not clipped)
FORWARD_ONLY = True            # forward_only
TIME_SYNC = True               # time_sync
STALL_TIMEOUT = 10.0           # time_sync_stall_timeout [s]
SYNC_WINDOW = 1.0              # PathFollower.SYNC_WINDOW [s]
PLAN_TIMEOUT = 0.5             # plan_timeout [s]: follower stops this long past the plan's end
PLANNER_END_MARGIN = 1.0       # planner ends the run at t_ref > plan end + this [s]
DT_CTRL = 0.02                 # dT, control period [s]
WHEELBASE = 0.324              # wheelbase [m]
MAX_STEER = 0.611              # max_steering_angle [rad] (35 deg)
HEADING_LOOKAHEAD = 0.1        # heading_lookahead: th_ref / om_ref look-ahead [s], every law
PLAN_SAMPLES_PER_STEP = 10     # planner: plan_samples_per_step
HEADING_SPEED_EPS = 0.05       # planner: heading_speed_eps [m/s]
GAINS = dict(k1=2.0, k2=15.0, k3=4.0)   # k1, k2, k3 (shared by every law in the ROS ws)

CONFIGS = {
    'yu': dict(**GAINS, v_min=V_MIN, v_max=V_MAX, source=f'{ROS_WS} yu (Yu et al.)'),
    'hu': dict(**GAINS, v_min=V_MIN, v_max=V_MAX, source=f'{ROS_WS} hu (Hu, Zhang, Rakheja)'),
    'mpc': dict(v_min=V_MIN, v_max=V_MAX, source='MPC tracker (position cost only)'),
    'slmpc': dict(v_min=V_MIN, v_max=V_MAX,
                  source='successive-linearization MPC tracker (position cost only)'),
}
MPC_TRACKERS = ('mpc', 'slmpc')
MPC_N_DEFAULT = 5
MAX_TIME_DEFAULT = 120.0       # [s] simulation cap
N_SUB = 10                     # RK4 substeps per control period

# Plot style: the plan and the simulated vehicle path use plot_saved_results.py's PLOT STYLE
# block (COLORS[run]['plan'] / ['actual'], STYLE['xy']['plan'] / ['actual'], START_STYLE,
# LEGEND_FONTSIZE), as a real run's plan and mocap trajectory there. Edit them there.
EXTRA_COLORS = [(0.0, 0.6, 0.0), (1.0, 0.5, 0.0), (0.0, 0.7, 0.7), (0.5, 0.0, 0.5)]  # 2nd+ plan of a kind
# Vehicle paths after the first one of a plan (several trackers on one file), one color per
# (constrained plan?, tracker). Any matplotlib color: name, hex, RGB tuple.
TRACK_COLORS = {
    (False, 'yu'):    "#D30808",   # unconstrained, nonlinear gains (Yu)
    (False, 'hu'):    '#8c564b',   # unconstrained, nonlinear gains (Hu)
    (False, 'mpc'):   '#17becf',   # unconstrained, nonlinear MPC
    (False, 'slmpc'): "#6BEB15",   # unconstrained, successive-lin. MPC
    (True, 'yu'):     "#000000",   # constrained, nonlinear gains (Yu)
    (True, 'hu'):     '#e6ab02',   # constrained, nonlinear gains (Hu)
    (True, 'mpc'):    '#9467bd',   # constrained, nonlinear MPC
    (True, 'slmpc'):  '#8b0000',   # constrained, successive-lin. MPC
}
TRACK_EXTRA_COLORS = ['#7f7f7f', '#2ca02c', '#1f3f5f', '#d62728']  # used if a pair repeats


def wrap(a):
    """Angle(s) wrapped to [-pi, pi)."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


# ----------------------------------------------------------------------------
# Motion plan from a saved run
# ----------------------------------------------------------------------------
def build_plan(t, x, u, start_yaw=None):
    """Motion plan as hz_mpc_planner.publish_trajectory publishes it, from the saved states
    x = [xi; eta; xiDot; etaDot] (n+1 columns, at times t) and inputs u (2 x n): the exact
    double-integrator path, PLAN_SAMPLES_PER_STEP samples per step. The heading is held
    below HEADING_SPEED_EPS, starting from start_yaw [rad] (the car's heading; default: the
    first moving heading). Returns dict(t, x, y, v, th, om, a, dt, th0)."""
    n = u.shape[1]
    if n < 1:
        raise ValueError('the run has no inputs; nothing to follow')
    dt = float(np.diff(t[:n + 1]).min())
    ns = PLAN_SAMPLES_PER_STEP
    taus, P, V, A = [], [], [], []
    for k in range(n):
        for j in range(ns + (1 if k == n - 1 else 0)):
            s = j * dt / ns
            P.append(x[:2, k] + x[2:, k] * s + 0.5 * u[:, k] * s ** 2)
            V.append(x[2:, k] + u[:, k] * s)
            A.append(u[:, k])
            taus.append(t[k] + s)
    taus, P, V, A = map(np.array, (taus, P, V, A))
    spd = np.hypot(V[:, 0], V[:, 1])
    moving = spd > HEADING_SPEED_EPS
    if not moving.any():
        raise ValueError('the run never moves; nothing to follow')
    th0 = (float(np.arctan2(V[moving, 1][0], V[moving, 0][0])) if start_yaw is None
           else float(start_yaw))
    th, om = np.zeros(len(taus)), np.zeros(len(taus))
    heading = th0
    for i in range(len(taus)):
        if moving[i]:
            heading = np.arctan2(V[i, 1], V[i, 0])
            om[i] = (V[i, 0] * A[i, 1] - V[i, 1] * A[i, 0]) / spd[i] ** 2
        th[i] = heading
    return dict(t=taus, x=P[:, 0], y=P[:, 1], v=spd, th=th, om=om,
                a=np.gradient(spd, taus), dt=dt, th0=th0)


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
    """path_follower_node.ctrl_hu: Hu, Zhang, Rakheja, non-adaptive, with the node's
    epsilons. Returns (v_cmd, phi_cmd, xe, ye, theta_e). The law has no reversing logic of
    its own (reverse is handled by the speed clip)."""
    xe, ye, theta_e = tracking_errors(state, ref['x'], ref['y'], ref['th'])
    with np.errstate(divide='ignore', invalid='ignore'):
        v_ref, om_ref, a_ref = np.float64(ref['v']), ref['om'], ref['a']
        u1_star = v_ref * np.cos(theta_e) + g['k1'] * xe
        y_tilde = ye + g['k2'] * np.sin(theta_e) / (v_ref + 1e-9)
        u2_star = ((g['k3'] * y_tilde + 2 * v_ref * np.sin(theta_e)
                    + g['k2'] * np.cos(theta_e) * om_ref / (v_ref + 1e-9)
                    - g['k2'] * np.sin(theta_e) * a_ref / (v_ref ** 2 + 1e-9))
                   / (xe + g['k2'] * np.cos(theta_e) / (v_ref + 1e-9) + 1e-9))
        v_cmd = u1_star
        phi_cmd = np.arctan(WHEELBASE * u2_star / (v_cmd + 1e-9))
    return float(v_cmd), float(phi_cmd), xe, ye, theta_e


def controller_yu(state, ref, g, reverse=True):
    """path_follower_node.ctrl_yu: Yu et al., with reversing when |theta_e| > pi/2.
    reverse=False (forward_only) skips the backing-up branch (theta_e is used unshifted)."""
    xe, ye, theta_e = tracking_errors(state, ref['x'], ref['y'], ref['th'])
    going_backwards = False
    if reverse and theta_e > np.pi / 2:
        theta_e -= np.pi
        going_backwards = True
    elif reverse and theta_e < -np.pi / 2:
        theta_e += np.pi
        going_backwards = True
    with np.errstate(divide='ignore', invalid='ignore'):
        v_ref = np.float64(ref['v'])
        v_cmd = v_ref * np.cos(theta_e) + g['k1'] * xe
        sigma = (ref['om'] / (v_ref + 1e-9)                # the node's epsilon
                 + g['k2'] * (ye * np.cos(theta_e / 2.) - xe * np.sin(theta_e / 2.))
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


def speed_limits(controller, v_min=None, v_max=None, reverse=not FORWARD_ONLY):
    """Speed command clip [lo, hi]: the config's, overridden by v_min / v_max; lo >= 0
    when reverse is False."""
    g = CONFIGS[controller]
    lo = g['v_min'] if v_min is None else v_min
    hi = g['v_max'] if v_max is None else v_max
    return (lo if reverse else max(lo, 0.0)), hi


class ReferenceClock:
    """path_follower_node.reference_time (time_sync) and its stall check, stepped once per
    control period. The node advances t_ref by at most the elapsed mocap time; here DT_CTRL."""

    def __init__(self, plan):
        self.tp, self.x, self.y = plan['t'], plan['x'], plan['y']
        self.th_unwrap = np.unwrap(plan['th'])
        # first tick: the node takes the first odometry time, after the plan's stamp
        self.t_ref = min(self.tp[0] + DT_CTRL, self.tp[-1])
        self.t = 0.0
        self.stall_check = (0.0, self.t_ref)
        self.stalled = False
        self.first = True

    def __call__(self, px, py):
        if self.first:
            self.first = False
            return self.t_ref
        self.t += DT_CTRL
        tp, t_end = self.tp, self.tp[-1]
        if self.t_ref < t_end:
            ts = np.linspace(self.t_ref, min(self.t_ref + SYNC_WINDOW, t_end), 101)
            th = np.interp(ts, tp, self.th_unwrap)
            xe = (np.cos(th) * (np.interp(ts, tp, self.x) - px)
                  + np.sin(th) * (np.interp(ts, tp, self.y) - py))
            ahead = np.nonzero(xe >= 0.0)[0]
            if not len(ahead):
                t_proj = ts[-1]
            elif ahead[0] == 0:
                t_proj = ts[0]
            else:
                k = ahead[0]                               # linear zero crossing in [k-1, k]
                t_proj = ts[k - 1] + (ts[k] - ts[k - 1]) * (-xe[k - 1]) / (xe[k] - xe[k - 1])
            self.t_ref = min(t_proj, self.t_ref + DT_CTRL)
        else:
            self.t_ref += DT_CTRL                          # past the end: the clock
        t_chk, tr_chk = self.stall_check
        if self.t - t_chk >= STALL_TIMEOUT - 1e-9:
            if self.t_ref < t_end and self.t_ref - tr_chk < 0.1 * (self.t - t_chk):
                self.stalled = True
            self.stall_check = (self.t, self.t_ref)
        return self.t_ref


def simulate(plan, controller='yu', tau_v=TAU_V, v_min=None, v_max=None, reverse=not FORWARD_ONLY,
             time_sync=TIME_SYNC, mpc_N=MPC_N_DEFAULT, mpc_dt=None, max_time=MAX_TIME_DEFAULT,
             regions=None):
    """Closed loop from the plan's first position at rest, heading plan['th0']. Returns a
    dict of time histories (t, reference time t_ref, state, commands, errors) and the end
    reason. v_min / v_max override the controller config's speed clip. reverse=False keeps
    the vehicle from backing up (speed clip >= 0, and the yu law's backing-up branch is off).
    time_sync: the reference is the car's projection onto the plan (ReferenceClock), else
    the plan at the current time. regions: the TL regions in visit order (boxes
    [[xmin, xmax], [ymin, ymax]]); the run ends in the last one. controller='mpc' / 'slmpc':
    MPCTracker / SLMPCTracker with horizon mpc_N and step mpc_dt (default: the plan's MPC
    step), predicting from the reference time."""
    g = CONFIGS[controller]
    lo, hi = speed_limits(controller, v_min, v_max, reverse)
    mpc = None
    if controller in MPC_TRACKERS:
        dt_m = plan['dt'] if mpc_dt is None else mpc_dt
        cls = MPCTracker if controller == 'mpc' else SLMPCTracker
        mpc = cls(plan, mpc_N, dt_m, lo, hi)
    else:
        law = CONTROLLERS[controller]
    look = HEADING_LOOKAHEAD
    tp = plan['t']
    clock = ReferenceClock(plan) if time_sync else None
    regions = [] if regions is None else [np.asarray(B, dtype=float) for B in regions]
    phase = 0
    entered = set()                                        # every region the car was in
    t_moving = tp[0]                                       # last time the car was moving
    s = np.array([plan['x'][0], plan['y'][0], plan['th0'], 0.0])
    T, TR, S, CMD, E = [], [], [], [], []                  # CMD: clipped v_cmd, steering
    n_nan = 0                                              # E: xe, ye, theta_e (as the law uses it)
    end = f'max_time = {max_time:g} s reached'
    for i in range(int(np.floor(max_time / DT_CTRL)) + 1):
        t = tp[0] + i * DT_CTRL
        inside = [j for j, B in enumerate(regions) if np.all((s[:2] >= B[:, 0]) & (s[:2] <= B[:, 1]))]
        entered.update(inside)
        while phase < len(regions) and phase in inside:
            phase += 1
        if regions and (phase >= len(regions) or len(regions) - 1 in inside):
            skipped = [j + 1 for j in range(len(regions) - 1) if j not in entered]
            end = 'final goal reached' + (f' (skipped g{", g".join(map(str, skipped))})'
                                          if skipped else '')
            break
        if abs(s[3]) > 0.02:
            t_moving = t
        tr = clock(s[0], s[1]) if time_sync else t
        if time_sync and USE_STALL_TIMEOUT and clock.stalled:
            end = f'stalled (t_ref did not advance for {STALL_TIMEOUT:g} s)'
            break
        if not time_sync and RUN_PAST_PLAN_END:
            if tr > tp[-1] + PLANNER_END_MARGIN and t - t_moving > 2.0:
                end = 'stopped after the end of the plan'
                break
        elif tr > tp[-1] + min(PLAN_TIMEOUT, PLANNER_END_MARGIN):
            end = 'end of the plan'
            break
        ref = dict(x=np.interp(tr, tp, plan['x']), y=np.interp(tr, tp, plan['y']),
                   v=np.interp(tr, tp, plan['v']),
                   th=heading_interp(tr + look, tp, plan['th']),
                   om=np.interp(tr + look, tp, plan['om']),
                   a=np.interp(tr, tp, plan['a']))
        if mpc is not None:
            v_cmd, phi_cmd = mpc(tr, s)
            xe, ye, th_e = tracking_errors(s, ref['x'], ref['y'], ref['th'])
        else:
            v_cmd, phi_cmd, xe, ye, th_e = law(s, ref, g, reverse=reverse)
        if not np.isfinite(v_cmd):
            v_cmd, n_nan = 0.0, n_nan + 1
        if not np.isfinite(phi_cmd):                       # the node would send nan
            phi_cmd, n_nan = 0.0, n_nan + 1
        v_cmd = float(np.clip(v_cmd, lo, hi))
        delta = float(np.clip(phi_cmd, -MAX_STEER, MAX_STEER))
        T.append(t); TR.append(tr); S.append(s); CMD.append((v_cmd, delta)); E.append((xe, ye, th_e))
        s = step_plant(s, v_cmd, delta, tau_v, DT_CTRL)
    S.append(s)                                            # the pose where the car stopped
    out = dict(t=np.array(T), t_ref=np.array(TR), s=np.array(S), cmd=np.array(CMD),
               err=np.array(E), n_nan=n_nan, end=end, phase=phase, n_regions=len(regions),
               n_entered=len(entered),
               time_sync=time_sync)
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
    """useTurningConstraint (proj_main_sim) / use_turning_constraint (hz_mpc_planner) from the
    file's settings block (else guessed from the name)."""
    with open(path) as f:
        for line in f:
            m = re.match(r'#\s*(?:useTurningConstraint|use_turning_constraint)\s*=\s*(\w+)', line)
            if m:
                return m.group(1) == 'True'
    name = path.lower()
    return 'constrained' in name and 'unconstrained' not in name


def report(path, sim, plan):
    t, tr, (xe, ye, _) = sim['t'], sim['t_ref'], sim['err'].T
    S = sim['s'][:-1]                                      # poses at the control steps
    # distance to the reference point (at the reference time), independent of the law's
    # theta_e shift
    xr, yr = np.interp(tr, plan['t'], plan['x']), np.interp(tr, plan['t'], plan['y'])
    dist = np.hypot(S[:, 0] - xr, S[:, 1] - yr)
    sat = np.abs(sim['cmd'][:, 1]) >= MAX_STEER - 1e-9
    rev = S[:, 3] < -1e-9
    n = len(t)
    print(f'{path}:')
    if n == 0:
        print(f"  ended at the start: {sim['end']}")
        return
    T_plan, T_run = plan['t'][-1] - plan['t'][0], n * DT_CTRL
    print(f"  reference: {'time_sync (projection onto the plan)' if sim['time_sync'] else 'plan on the clock'}; "
          f"ended: {sim['end']} after {T_run:.2f} s (plan {T_plan:.2f} s, reference reached "
          f"{tr[-1] - plan['t'][0]:.2f} s), TL regions reached in order {sim['phase']} of "
          f"{sim['n_regions']} (entered {sim['n_entered']})")
    print(f'  along-track error  max {np.abs(xe).max():.3f} m, RMS {np.sqrt(np.mean(xe ** 2)):.3f} m')
    print(f'  cross-track error  max {np.abs(ye).max():.3f} m, RMS {np.sqrt(np.mean(ye ** 2)):.3f} m')
    print(f'  distance to reference point  max {dist.max():.3f} m, at the end {dist[-1]:.3f} m')
    print(f'  steering saturated on {sat.sum()} / {n} control steps '
          f'(|delta| = {np.degrees(MAX_STEER):.1f} deg); reversing on {rev.sum()} steps')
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
                    help='tracker for files without their own word. yu: Yu et al. (default, '
                         'as in the runs); hu: Hu, Zhang, Rakheja; mpc: nonlinear MPC tracker; slmpc: '
                         'successive-linearization MPC tracker (both position cost only)')
    ap.add_argument('--horizon', '-N', type=int, default=None,
                    help=f'MPC horizon for files without their own N<int> (default {MPC_N_DEFAULT}; '
                         'given alone, implies --controller mpc)')
    ap.add_argument('--mpc-dt', type=float, default=None,
                    help="MPC prediction step [s] (default: the plan's MPC step)")
    ap.add_argument('--v-min', type=float, default=None,
                    help=f"override the lower clip of the speed command (the node's v_min, {V_MIN}) [m/s]")
    ap.add_argument('--v-max', type=float, default=None,
                    help=f"override the upper clip of the speed command (the node's v_max, {V_MAX}) [m/s]")
    ap.add_argument('--reverse', action=argparse.BooleanOptionalAction, default=not FORWARD_ONLY,
                    help='allow the vehicle to drive backwards (default: off, forward_only: true '
                         'as in the runs)')
    ap.add_argument('--time-sync', action=argparse.BooleanOptionalAction, default=TIME_SYNC,
                    help="reference = the car's projection onto the plan (default, time_sync: true "
                         "as in the runs); --no-time-sync: the plan at the current time")
    ap.add_argument('--start-yaw', type=float, default=None,
                    help="the car's start heading [deg] (default: the plan's first moving heading)")
    ap.add_argument('--tau-v', type=float, default=TAU_V,
                    help=f'speed lag time constant [s] (default {TAU_V:g}; 0: ideal)')
    ap.add_argument('--max-time', type=float, default=MAX_TIME_DEFAULT,
                    help=f'stop the simulation after this long [s] (default {MAX_TIME_DEFAULT:g})')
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
        t, x, u = load_run(path)[:3]
        k = pms.final_step_of(x)                 # same part of the run as the standard plot
        yaw0 = None if args.start_yaw is None else np.radians(args.start_yaw)
        plan = build_plan(t[:k + 1], x[:, :k + 1], u[:, :k], start_yaw=yaw0)
        regions = pms.tl_regions if pms.useTLproblem else []

        con = is_constrained(path)
        cc = COLORS[1 if con else 0]             # dict(plan, actual, sim)
        c = cc['plan'] if cc['plan'] not in used else next(extra, None)
        used.add(c)
        lab = 'Constrained Plan' if con else 'Unconstrained Plan'
        if len(paths) > 1 and sum(is_constrained(p) == con for p in paths) > 1:
            lab += f' ({path})'
        h_plan, = ax.plot(x[0, :k + 1], x[1, :k + 1], color=c, mfc=c, **STYLE['xy']['plan'])
        handles.append(h_plan)
        names.append(lab)

        for i_ctrl, ctrl in enumerate(sp['controllers']):
            g = CONFIGS[ctrl]
            lo, hi = speed_limits(ctrl, args.v_min, args.v_max, args.reverse)
            if ctrl in MPC_TRACKERS:
                dt_txt = f'{args.mpc_dt:g} s' if args.mpc_dt else "plan's sample time"
                params = f'N = {N_mpc}, dt_mpc = {dt_txt}, Q = I'
                if ctrl == 'slmpc':
                    params += f', {SL_ITERS} SL iterations, heading trust region {SL_TRUST_TH} rad'
            else:
                params = f"k1 = {g['k1']}, k2 = {g['k2']}, k3 = {g['k3']}"
            sync = MPC_TIME_SYNC if ctrl in MPC_TRACKERS else args.time_sync
            print(f"{path}: tracker {g['source']}; {params}, v in [{lo}, {hi}] m/s, "
                  f"reverse {'allowed' if args.reverse and lo < 0 else 'off'}, "
                  f"time_sync {'on' if sync else 'off'}, "
                  f"start heading {np.degrees(plan['th0']):.1f} deg, speed lag tau_v {args.tau_v:g} s")
            sim = simulate(plan, controller=ctrl, tau_v=args.tau_v, v_min=args.v_min,
                           v_max=args.v_max, reverse=args.reverse, time_sync=sync,
                           mpc_N=N_mpc, mpc_dt=args.mpc_dt, max_time=args.max_time,
                           regions=regions)
            report(path, sim, plan)
            # first vehicle path of a plan: the 'actual' color; more trackers: TRACK_COLORS
            ct = cc['actual'] if i_ctrl == 0 and cc['actual'] not in used_track \
                else TRACK_COLORS[(con, ctrl)]
            if ct in used_track:                     # color already taken
                ct = next(extra_track, ct)
            used_track.add(ct)
            h_veh, = ax.plot(sim['s'][:, 0], sim['s'][:, 1], color=ct, mfc=ct,
                             **STYLE['xy']['actual'])
            handles.append(h_veh)
            names.append(f'{lab.replace(" Plan", "")}: {tracker_label(ctrl, N_mpc)}')
        start = ax.scatter(x[0, 0], x[1, 0], **START_STYLE)
    handles.insert(n_map, start)
    names.insert(n_map, 'Start')
    ax.legend(handles, names, ncol=min(len(names), 3), frameon=False, fontsize=LEGEND_FONTSIZE,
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
