"""Plot an unconstrained and a constrained saved run (.txt from proj_main_sim.py) together.

Usage:
    python plot_saved_results.py UNCONSTRAINED.txt CONSTRAINED.txt [--save PREFIX] [--no-show]

The first file is drawn in blue as "Unconstrained Sim", the second in magenta as
"Constrained Sim" (whatever the file names say). Three figures:
  1) xy path over the map (the same map as the end-of-run plot)
  2) the four states xi, eta, xiDot, etaDot over time
  3) the inputs xiDDot, etaDDot and the estimated steering angle phi over time

The map, steering limit and wheelbase come from proj_main_sim.py's current settings, so
they match the saved runs only if LAYOUT / useTLproblem / delta_max_deg are unchanged.

--save PREFIX  writes PREFIX_xy.pdf, PREFIX_states.pdf and PREFIX_inputs.pdf.
--no-show      do not open the figure windows (use with --save).
"""
import argparse
import glob
import os

import numpy as np

# Plot colors as [R, G, B], each 0 to 1
UNCONSTRAINED_RGB = [0.0, 0.0, 1.0]     # blue
CONSTRAINED_RGB = [1.0, 0.0, 1.0]       # magenta

LABELS = ['Unconstrained Sim', 'Constrained Sim']
COLORS = [tuple(UNCONSTRAINED_RGB), tuple(CONSTRAINED_RGB)]


def load_run(path):
    """Columns of a saved run: t, x (4 x n) and u (2 x n-1, the last row has no input)."""
    with open(path) as f:                       # skip '# ' settings lines and the column names
        rows = [line for line in f if line.strip() and not line.startswith('#')][1:]
    data = np.loadtxt(rows, ndmin=2)
    t, x, u = data[:, 1], data[:, 2:6].T, data[:, 6:8].T
    return t, x, u[:, :-1]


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
    ap.add_argument('constrained', help='saved .txt of the constrained run (magenta)')
    ap.add_argument('--save', metavar='PREFIX', help='save the figures as PREFIX_*.pdf')
    ap.add_argument('--no-show', action='store_true', help='do not show the figures')
    args = ap.parse_args()
    files = [args.unconstrained, args.constrained]
    check_files(files)

    import matplotlib
    if args.no_show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import main.sim.proj_main_sim as pms                  # map, steering formula, delta_max_deg

    runs = [load_run(f) for f in files]
    labels, colors = LABELS, COLORS

    # 1) xy path
    fig_xy, ax = plt.subplots(figsize=(8, 5))
    with pms.solver_output():                    # the goal plot may solve
        handles, names = pms.draw_map(ax)
    n_map = len(handles)                         # map entries first, then Start
    start = None
    for (t, x, u), lab, c in zip(runs, labels, colors):
        k = pms.final_step_of(x)
        h, = ax.plot(x[0, 1:k + 1], x[1, 1:k + 1], '-o', color=c, mfc=c, ms=4, lw=2)
        handles.append(h)
        names.append(lab)
        start = ax.scatter(x[0, 0], x[1, 0], s=30, c='r', zorder=5)
    handles.insert(n_map, start)
    names.insert(n_map, 'Start')
    ax.legend(handles, names, ncol=min(len(names), 3), frameon=False, fontsize=10,
              loc='lower center', bbox_to_anchor=(0.5, 1.0))
    fig_xy.tight_layout()

    # 2) states over time
    fig_x, axs = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
    ylab = [r'$\xi$ [m]', r'$\eta$ [m]', r'$\dot\xi$ [m/s]', r'$\dot\eta$ [m/s]']
    for i, a in enumerate(axs.ravel()):
        for (t, x, u), lab, c in zip(runs, labels, colors):
            a.plot(t, x[i], '-', color=c, lw=1.5, label=lab)
        if i >= 2:                               # velocity box
            for s in (-1, 1):
                a.axhline(s * pms.v_comp_max, color='0.5', ls='--', lw=0.8)
        a.set_ylabel(ylab[i])
        a.grid(alpha=0.3)
    for a in axs[1]:
        a.set_xlabel('t [s]')
    fig_x.legend(*axs[0, 0].get_legend_handles_labels(), loc='upper center',
                 ncol=min(len(runs), 3), frameon=False)
    fig_x.tight_layout(rect=(0, 0, 1, 0.93))

    # 3) inputs and steering angle over time
    fig_u, axs = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    ylab = [r'$\ddot\xi$ [m/s$^2$]', r'$\ddot\eta$ [m/s$^2$]', r'$\phi$ [deg]']
    for (t, x, u), lab, c in zip(runs, labels, colors):
        tu = t[:u.shape[1]]                      # input u_k is held over [t_k, t_k+1)
        axs[0].step(tu, u[0], where='post', color=c, lw=1.5, label=lab)
        axs[1].step(tu, u[1], where='post', color=c, lw=1.5)
        phi = pms.steering_angles(x[2:, :u.shape[1]].T, u.T)
        axs[2].plot(tu, phi, '-o', color=c, ms=3, lw=1.5)
    for a in axs[:2]:
        for s in (-1, 1):
            a.axhline(s * pms.u_comp_max, color='0.5', ls='--', lw=0.8)
    for s in (-1, 1):
        axs[2].axhline(s * pms.delta_max_deg, color='0.5', ls='--', lw=0.8)
    axs[2].set_ylim(-90, 90)
    for a, yl in zip(axs, ylab):
        a.set_ylabel(yl)
        a.grid(alpha=0.3)
    axs[2].set_xlabel('t [s]')
    fig_u.legend(*axs[0].get_legend_handles_labels(), loc='upper center',
                 ncol=min(len(runs), 3), frameon=False)
    fig_u.tight_layout(rect=(0, 0, 1, 0.94))

    if args.save:
        for fig, suffix in ((fig_xy, 'xy'), (fig_x, 'states'), (fig_u, 'inputs')):
            path = f'{args.save}_{suffix}.pdf'
            fig.savefig(path, format='pdf', bbox_inches='tight')
            print('saved', path)
    if not args.no_show:
        plt.show()


if __name__ == '__main__':
    main()
