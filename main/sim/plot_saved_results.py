"""Plot an unconstrained and a constrained saved run (.txt from proj_main_sim.py or a real
SVEA run) together, or one run's map, plan and actual trajectory.

Usage:
    python plot_saved_results.py UNCONSTRAINED.txt CONSTRAINED.txt [--save PREFIX] [--no-show]
    python plot_saved_results.py RUN.txt [--save PREFIX] [--no-show]

A real run (file with t_meas / ref_* columns) is drawn as its plan (the matching *_plan*.txt,
same rosbag_path; dashed, faint) with the mocap trajectory on top. Turning-constraint
highlights are drawn on the plan only.
"""
import argparse
import glob
import os

import numpy as np

# ============================ PLOT STYLE: edit here ============================
# Colors as [R, G, B], each 0 to 1
add_constraint_hl = False      # draw the turning-constraint highlights on the plan (xy figure)
UNCONSTRAINED_PLAN_RGB = [0.0, 0.0, 0.3]      # blue: unconstrained plan (real run)
UNCONSTRAINED_ACTUAL_RGB = [0.0, 0.0, 1.0]    # blue: unconstrained mocap trajectory
UNCONSTRAINED_SIM_RGB = [0.0, 0.0, 1.0]       # blue: unconstrained sim trajectory
CONSTRAINED_PLAN_RGB = [0.6, 0.36, 0.0]        # magenta: constrained plan (real run)
CONSTRAINED_ACTUAL_RGB = [1.0, 0.647, 0.0]      # magenta: constrained mocap trajectory
CONSTRAINED_SIM_RGB = [1.0, 0.0, 1.0]         # magenta: constrained sim trajectory
VIOLATION_RGB = [1.0, 0.5, 0.0]         # orange: plan step over the turning limit
NEEDED_RGB = [0.0, 0.7, 0.0]            # green: plan step that needed the constrained solve

STYLE = {
    'xy': dict(                                     # xy path figure
        plan=dict(ls='--', lw=2.0, marker='none', alpha=1.0, zorder=3),
        actual=dict(ls='-', lw=1.5, marker='none', ms=3, alpha=0.9, zorder=4),
        sim=dict(ls='-', lw=1.5, marker='o', ms=3, alpha=0.5, zorder=4),
        highlight=dict(ls='none', marker='none', ms=5, mec='none', alpha=0.9, zorder=5),
    ),
    'states': dict(                                 # xi, eta, xiDot, etaDot over time
        plan=dict(ls='--', lw=2.0, marker='none', alpha=0.5, zorder=3),
        actual=dict(ls='-', lw=1.5, marker='none', alpha=0.5, zorder=5),
        sim=dict(ls='-', lw=1.5, marker='none', alpha=0.5, zorder=5),
        highlight=dict(ls='none', marker='o', ms=7, mec='none', alpha=0.3, zorder=4),
    ),
    'inputs': dict(                                 # xiDDot, etaDDot over time (planned only)
        plan=dict(ls='--', lw=2.0, marker='none', alpha=0.5, zorder=3),
        sim=dict(ls='-', lw=1.5, marker='none', alpha=0.5, zorder=5),
        highlight=dict(ls='none', marker='o', ms=7, mec='none', alpha=0.3, zorder=4),
    ),
    'phi': dict(                                    # steering angle over time
        plan=dict(ls='--', lw=2.0, marker='none', alpha=0.5, zorder=3),
        actual=dict(ls='-', lw=1.5, marker='o', ms=3, alpha=0.5, zorder=5),
        sim=dict(ls='-', lw=1.5, marker='o', ms=3, alpha=0.5, zorder=5),
        highlight=dict(ls='none', marker='o', ms=7, mec='none', alpha=0.3, zorder=4),
    ),
}
START_STYLE = dict(s=30, c='r', zorder=6)           # start point (xy figure, scatter)
BOUND_STYLE = dict(color='0.5', ls='--', lw=0.8)    # velocity / input / steering limit lines
GRID_ALPHA = 0.3
LEGEND_FONTSIZE = 11                                # xy figure legend
# ==============================================================================

LABELS = ['Unconstrained', 'Constrained']
COLORS = [dict(plan=tuple(UNCONSTRAINED_PLAN_RGB), actual=tuple(UNCONSTRAINED_ACTUAL_RGB),
               sim=tuple(UNCONSTRAINED_SIM_RGB)),
          dict(plan=tuple(CONSTRAINED_PLAN_RGB), actual=tuple(CONSTRAINED_ACTUAL_RGB),
               sim=tuple(CONSTRAINED_SIM_RGB))]
HL_LABELS = ['Turning constraint violated', 'Turning constraint needed']
HL_COLORS = [tuple(VIOLATION_RGB), tuple(NEEDED_RGB)]

PHI_PHYS_MAX_DEG = 35.0        # [deg] the car cannot steer further: larger mocap phi is clipped


def load_table(path):
    """Settings dict (from '# name = value' lines), column names and data of a saved run."""
    import ast
    settings, rows = {}, []
    with open(path) as f:
        for line in f:
            if line.startswith('#'):
                name, eq, val = line[1:].partition('=')
                if eq:
                    try:
                        settings[name.strip()] = ast.literal_eval(val.strip())
                    except (ValueError, SyntaxError):
                        settings[name.strip()] = val.strip()
            elif line.strip():
                rows.append(line)
    return settings, rows[0].split(), np.loadtxt(rows[1:], ndmin=2)


def find_plan_file(path, settings):
    """The *_plan*.txt next to a real run that shares its rosbag_path, or None."""
    bag = settings.get('rosbag_path')
    if not bag:
        return None
    for cand in sorted(glob.glob(os.path.join(os.path.dirname(path) or '.', '*_plan*.txt'))):
        if os.path.abspath(cand) != os.path.abspath(path) and \
                load_table(cand)[0].get('rosbag_path') == bag:
            return cand
    return None


def load_run(path):
    """Columns of a saved run: t, x (4 x n), u (2 x n-1, the last row has no input) and
    constrained_solve (length n-1 bool array, or None if the file has no such column)."""
    with open(path) as f:                       # skip '# ' settings lines
        rows = [line for line in f if line.strip() and not line.startswith('#')]
    names, rows = rows[0].split(), rows[1:]
    data = np.loadtxt(rows, ndmin=2)
    t, x, u = data[:, 1], data[:, 2:6].T, data[:, 6:8].T
    cs = None
    if 'constrained_solve' in names:
        cs = data[:-1, names.index('constrained_solve')] == 1   # nan (failed step) -> False
    return t, x, u[:, :-1], cs


def turning_violations(pms, x, u):
    """Steps k whose applied (v_k, u_k) break the exact turning constraint: lateral
    acceleration |v x a| / |v| - k |v|^2 above TURN_CHECK_TOL (same test as the sim)."""
    V, A = x[2:, :u.shape[1]].T, u.T
    s = np.hypot(V[:, 0], V[:, 1])
    cross = np.abs(V[:, 0] * A[:, 1] - V[:, 1] * A[:, 0])
    excess = np.full(len(s), -np.inf)
    moving = s > 1e-9
    excess[moving] = cross[moving] / s[moving] - pms.turn.k * s[moving] ** 2
    return np.where(excess > pms.TURN_CHECK_TOL)[0]


MOCAP_PHI_MIN_SPEED = 0.15     # [m/s] below this the heading (hence phi) is undefined: nan
MOCAP_PHI_WINDOW = 5           # Savitzky-Golay window [samples of dt] for the mocap derivatives


def mocap_steering(pms, t_meas, pos, dt, name=''):
    """Steering angle [deg] of a real run from the mocap positions alone: velocity and
    acceleration are Savitzky-Golay derivatives (quadratic fit) of the measured xy path,
    then tan(phi) = L (v x a) / |v|^3. The planned input is not used (it is what the car
    was told, not what it did). nan where t_meas is nan or the car is near standstill.
    The car cannot steer past PHI_PHYS_MAX_DEG, so larger values (derivative noise) are clipped."""
    from scipy.signal import savgol_filter
    phi = np.full(len(t_meas), np.nan)
    ok = np.isfinite(t_meas)
    t = t_meas[ok]
    if len(t) < MOCAP_PHI_WINDOW:
        return phi
    tu = np.arange(t[0], t[-1] + 1e-9, dt)       # ticks are not evenly spaced: resample
    P = np.array([np.interp(tu, t, p[ok]) for p in pos])
    d1 = savgol_filter(P, MOCAP_PHI_WINDOW, 2, deriv=1, delta=dt, axis=1)
    d2 = savgol_filter(P, MOCAP_PHI_WINDOW, 2, deriv=2, delta=dt, axis=1)
    s = np.hypot(*d1)
    with np.errstate(divide='ignore', invalid='ignore'):
        ph = np.degrees(np.arctan(pms.turn.L * (d1[0] * d2[1] - d1[1] * d2[0]) / s ** 3))
    ph[s < MOCAP_PHI_MIN_SPEED] = np.nan
    phi[ok] = np.interp(t, tu, ph)               # nan samples spread to their neighbours
    with np.errstate(invalid='ignore'):
        n_clip = int(np.sum(np.abs(phi) > PHI_PHYS_MAX_DEG))
    print(f'mocap phi{" of " + name if name else ""}: {n_clip} of {int(np.sum(np.isfinite(phi)))} '
          f'sample(s) above {PHI_PHYS_MAX_DEG:g} deg, clipped')
    return np.clip(phi, -PHI_PHYS_MAX_DEG, PHI_PHYS_MAX_DEG)   # nan stays nan


def load_for_compare(pms, path):
    """One saved run as dict(real, actual, plan, hl):
    plan = (t, x, u, phi) with phi from the model velocity and planned input;
    hl = [violated, needed] plan step indices;
    actual = (t, x, u, phi) of a real run (mocap x, mocap phi), None for a sim file (the sim
    trajectory is the plan). The plan of a real run is its *_plan file (same rosbag_path),
    else its ref_* columns (violations only, no "needed" highlights)."""
    settings, names, data = load_table(path)
    t, x, u, cs = load_run(path)
    none = np.array([], dtype=int)
    if 'ref_vx' not in names:                            # simulation (or a plan file)
        phi = pms.steering_angles(x[2:, :u.shape[1]].T, u.T)
        needed = np.where(cs)[0] if cs is not None else none
        return dict(real=False, actual=None, plan=(t, x, u, phi),
                    hl=[turning_violations(pms, x, u), needed])
    col = {n: data[:, i] for i, n in enumerate(names)}
    n = u.shape[1]
    dt = float(settings.get('dt', t[1] - t[0]))
    phi = mocap_steering(pms, col['t_meas'][:n], x[:2, :n], dt, os.path.basename(path))
    actual = (t, x, u, phi)
    plan_path = find_plan_file(path, settings)
    if plan_path is None:
        print(f'note: no plan file for {path}; plan from its ref_* columns, '
              'no "needed" highlights')
        px = np.vstack([col['ref_x'], col['ref_y'], col['ref_vx'], col['ref_vy']])
        pu = np.nan_to_num(u)
        pphi = pms.steering_angles(px[2:, :n].T, pu.T)
        return dict(real=True, actual=actual, plan=(t, px, pu, pphi),
                    hl=[turning_violations(pms, px, pu), none])
    print(f'plan file for {os.path.basename(path)}: {plan_path}')
    pt, px, pu, pcs = load_run(plan_path)
    pphi = pms.steering_angles(px[2:, :pu.shape[1]].T, pu.T)
    pneed = np.where(pcs)[0] if pcs is not None else none
    return dict(real=True, actual=actual, plan=(pt, px, pu, pphi),
                hl=[turning_violations(pms, px, pu), pneed])


def line_labels(r, base):
    """Legend names of a run's (plan, actual) lines."""
    return (f'{base} plan', f'{base} actual') if r['real'] else (f'{base} Sim', None)


def plan_kw(fig, r):
    """STYLE of a run's plan line in figure fig: 'plan' for a real run, 'sim' for a sim file."""
    return STYLE[fig]['plan' if r['real'] else 'sim']


def plan_color(c, r):
    """Color of a run's plan line: c['plan'] for a real run, c['sim'] for a sim file."""
    return c['plan' if r['real'] else 'sim']


def print_highlights(r, base):
    for hl, ks in zip(HL_LABELS, r['hl']):
        print(f'{base} - {hl}: {len(ks)} plan step(s)' + (f', k = {ks.tolist()}' if len(ks) else ''))


def draw_xy(ax, pms, rs, bases, colors):
    """Map, each run's plan (+ actual on top), the plan highlights and a legend."""
    with pms.solver_output():                    # the goal plot may solve
        handles, names = pms.draw_map(ax)
    n_map = len(handles)                         # map entries first, then Start
    start = None
    for r, base, c in zip(rs, bases, colors):
        lp, la = line_labels(r, base)
        pt, px, pu, _ = r['plan']
        k = pms.final_step_of(px)
        h, = ax.plot(px[0, :k + 1], px[1, :k + 1], color=plan_color(c, r), mfc=plan_color(c, r),
                     **plan_kw('xy', r))
        handles.append(h)
        names.append(lp)
        x0 = px[:, 0]
        if r['real']:
            t, x, u, _ = r['actual']
            h, = ax.plot(x[0], x[1], color=c['actual'], mfc=c['actual'], **STYLE['xy']['actual'])
            handles.append(h)
            names.append(la)
            x0 = x[:, 0]
        start = ax.scatter(x0[0], x0[1], **START_STYLE)
        if add_constraint_hl:
            for ks, lab, hc in zip(r['hl'], HL_LABELS, HL_COLORS):
                ks = ks[ks <= k]
                if len(ks):
                    #h, = ax.plot(px[0, ks], px[1, ks], color=hc, mfc=hc, **STYLE['xy']['highlight'])
                    if lab not in names:
                        handles.append(h)
                        names.append(lab)
    handles.insert(n_map, start)
    names.insert(n_map, 'Start')
    ax.legend(handles, names, ncol=3, frameon=False, fontsize=LEGEND_FONTSIZE,
              loc='lower center', bbox_to_anchor=(0.5, 1.0))


def plot_single(path, args):
    """Map, plan and actual trajectory of one saved run (xy figure only)."""
    import matplotlib
    if args.no_show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import main.sim.proj_main_sim as pms

    settings = load_table(path)[0]
    constrained = settings.get('use_turning_constraint', settings.get('useTurningConstraint'))
    base = LABELS[1] if constrained else LABELS[0]
    color = COLORS[1] if constrained else COLORS[0]
    r = load_for_compare(pms, path)
    print_highlights(r, base)

    fig, ax = plt.subplots(figsize=(8, 5))
    draw_xy(ax, pms, [r], [base], [color])
    fig.tight_layout()
    if args.save:
        out = f'{args.save}_xy.pdf'
        fig.savefig(out, format='pdf', bbox_inches='tight')
        print('saved', out)
    if not args.no_show:
        plt.show()


def check_files(files):
    """Exit with a short message (and close names) if any file does not exist."""
    import difflib
    missing = [p for p in files if not os.path.isfile(p)]
    if missing:
        lines = []
        for p in missing:
            here = [os.path.basename(f) for f in glob.glob(os.path.join(os.path.dirname(p) or '.', '*.txt'))]
            close = difflib.get_close_matches(os.path.basename(p), sorted(here), n=3, cutoff=0.6)
            lines.append(f'  {p}' + (f'   (did you mean: {", ".join(close)}?)' if close else ''))
        raise SystemExit('File(s) not found:\n' + '\n'.join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('unconstrained', help='saved .txt of the unconstrained run (blue)')
    ap.add_argument('constrained', nargs='?',
                    help='saved .txt of the constrained run (magenta); omit to plot one run')
    ap.add_argument('--save', metavar='PREFIX', help='save the figures as PREFIX_*.pdf')
    ap.add_argument('--no-show', action='store_true', help='do not show the figures')
    args = ap.parse_args()
    if args.constrained is None:
        check_files([args.unconstrained])
        return plot_single(args.unconstrained, args)
    files = [args.unconstrained, args.constrained]
    check_files(files)

    import matplotlib
    if args.no_show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import main.sim.proj_main_sim as pms                  # map, steering formula, delta_max_deg

    rs = [load_for_compare(pms, f) for f in files]
    bases, colors = LABELS, COLORS
    for r, base in zip(rs, bases):
        print_highlights(r, base)

    # 1) xy path
    fig_xy, ax = plt.subplots(figsize=(8, 5))
    draw_xy(ax, pms, rs, bases, colors)
    fig_xy.tight_layout()

    # 2) states over time (plan on its own time axis, actual on top)
    fig_x, axs = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
    ylab = [r'$\xi$ [m]', r'$\eta$ [m]', r'$\dot\xi$ [m/s]', r'$\dot\eta$ [m/s]']
    for i, a in enumerate(axs.ravel()):
        seen = set()
        for r, base, c in zip(rs, bases, colors):
            lp, la = line_labels(r, base)
            pt, px, pu, _ = r['plan']
            a.plot(pt, px[i], color=plan_color(c, r), mfc=plan_color(c, r), label=lp,
                   **plan_kw('states', r))
            if r['real']:
                t, x, u, _ = r['actual']
                a.plot(t, x[i], color=c['actual'], mfc=c['actual'], label=la,
                       **STYLE['states']['actual'])
            for ks, lab, hc in zip(r['hl'], HL_LABELS, HL_COLORS):
                if len(ks):
                    a.plot(pt[ks], px[i, ks], color=hc, mfc=hc,
                           label=None if lab in seen else lab, **STYLE['states']['highlight'])
                    seen.add(lab)
        if i >= 2:                               # velocity box
            for s in (-1, 1):
                a.axhline(s * pms.v_comp_max, **BOUND_STYLE)
        a.set_ylabel(ylab[i])
        a.grid(alpha=GRID_ALPHA)
    for a in axs[1]:
        a.set_xlabel('t [s]')
    fig_x.legend(*axs[0, 0].get_legend_handles_labels(), loc='upper center',
                 ncol=3, frameon=False)
    fig_x.tight_layout(rect=(0, 0, 1, 0.88))

    # 3) planned inputs and steering angle over time
    #    phi: plan / sim = from the model velocity and planned input; actual = from mocap
    fig_u, axs = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    ylab = [r'$\ddot\xi$ [m/s$^2$]', r'$\ddot\eta$ [m/s$^2$]', r'$\phi$ [deg]']
    seen = set()
    for r, base, c in zip(rs, bases, colors):
        lp, la = line_labels(r, base)
        pt, px, pu, pphi = r['plan']
        ukw, hkw, phkw = plan_kw('inputs', r), STYLE['inputs']['highlight'], STYLE['phi']['highlight']
        tu = pt[:pu.shape[1]]                    # input u_k is held over [t_k, t_k+1)
        pc = plan_color(c, r)
        axs[0].step(tu, pu[0], where='post', color=pc, mfc=pc, label=lp, **ukw)
        axs[1].step(tu, pu[1], where='post', color=pc, mfc=pc, **ukw)
        axs[2].plot(tu, pphi, color=pc, mfc=pc, **plan_kw('phi', r))
        if r['real']:
            t, x, u, phi = r['actual']
            axs[2].plot(t[:u.shape[1]], phi, color=c['actual'], mfc=c['actual'], label=la,
                        **STYLE['phi']['actual'])
        for ks, lab, hc in zip(r['hl'], HL_LABELS, HL_COLORS):
            if not len(ks):
                continue
            axs[0].plot(tu[ks], pu[0, ks], color=hc, mfc=hc,
                        label=None if lab in seen else lab, **hkw)
            seen.add(lab)
            axs[1].plot(tu[ks], pu[1, ks], color=hc, mfc=hc, **hkw)
            axs[2].plot(tu[ks], pphi[ks], color=hc, mfc=hc, **phkw)
    for a in axs[:2]:
        for s in (-1, 1):
            a.axhline(s * pms.u_comp_max, **BOUND_STYLE)
    for s in (-1, 1):
        axs[2].axhline(s * pms.delta_max_deg, **BOUND_STYLE)
    axs[2].set_ylim(-90, 90)
    for a, yl in zip(axs, ylab):
        a.set_ylabel(yl)
        a.grid(alpha=GRID_ALPHA)
    axs[2].set_xlabel('t [s]')
    h0, l0 = axs[0].get_legend_handles_labels()
    h2, l2 = axs[2].get_legend_handles_labels()
    fig_u.legend(h0 + h2, l0 + l2, loc='upper center', ncol=3, frameon=False)
    fig_u.tight_layout(rect=(0, 0, 1, 0.90))

    if args.save:
        for fig, suffix in ((fig_xy, 'xy'), (fig_x, 'states'), (fig_u, 'inputs')):
            path = f'{args.save}_{suffix}.pdf'
            fig.savefig(path, format='pdf', bbox_inches='tight')
            print('saved', path)
    if not args.no_show:
        plt.show()


if __name__ == '__main__':
    main()
