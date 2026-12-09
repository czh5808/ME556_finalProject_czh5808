"""Save the current figure as a PDF and the state/input data as a text file.

Python counterpart of figData_save.m (exportgraphics -> PDF, writematrix -> tab
delimited text). Like the MATLAB script it works on what is already in your
session: the current figure (plt.gcf()) and the variables x_sim, u_sim, dt left
by proj_main_sim.py. Run proj_main_sim.py in an interactive session (IPython /
VS Code Interactive Window / Jupyter), then in the same session:

    %run figData_save.py

It can also be imported (save_figure, save_state_input) with explicit arguments.
"""
import os
import numpy as np

BASENAME = 'result'                    # files: <BASENAME>.pdf and <BASENAME>.txt
try:
    OUT_DIR = os.path.dirname(os.path.abspath(__file__))   # folder of this file
except NameError:                                          # e.g. cell run without __file__
    OUT_DIR = os.getcwd()


def save_figure(fig=None, basename=BASENAME, out_dir=OUT_DIR):
    """Save fig (default: the current figure) as a vector PDF with a tight bounding box."""
    import matplotlib.pyplot as plt
    fig = plt.gcf() if fig is None else fig
    path = os.path.join(out_dir, f'{basename}.pdf')
    fig.savefig(path, format='pdf', bbox_inches='tight')
    return path


def save_state_input(x_sim, u_sim, dt, basename=BASENAME, out_dir=OUT_DIR,
                     extra_cols=None, meta=None):
    """Save the closed-loop data as a tab-delimited text file, one row per time step.

    Columns: k, t [s], xi, eta, xiDot, etaDot (state x_k) and xiDDot, etaDDot
    (input u_k applied at step k). x_sim is (4, N_sim+1) and u_sim is (2, N_sim),
    so the final row has no input (written as nan).
    extra_cols: optional {name: per-step values (length N_sim)}, added as columns after
    the input (nan in the final row).
    meta: optional list of text lines written first, each prefixed with '# '.
    """
    x_sim, u_sim = np.asarray(x_sim), np.asarray(u_sim)
    n = x_sim.shape[1]

    def pad(a):
        a = np.atleast_2d(np.asarray(a, dtype=float))
        out = np.full((a.shape[0], n), np.nan)
        out[:, :a.shape[1]] = a
        return out
    names = ['xiDDot', 'etaDDot'] + list(extra_cols or {})
    cols = [pad(u_sim)] + [pad(v) for v in (extra_cols or {}).values()]
    k = np.arange(n)
    data = np.column_stack([k, k * dt, x_sim.T] + [c.T for c in cols])
    path = os.path.join(out_dir, f'{basename}.txt')
    header = '\t'.join(['k', 't', 'xi', 'eta', 'xiDot', 'etaDot'] + names)
    if meta:
        header = '\n'.join('# ' + line for line in meta) + '\n' + header
    np.savetxt(path, data, delimiter='\t', header=header, comments='', fmt='%.10g')
    return path


def unique_basename(basename=BASENAME, out_dir=OUT_DIR, exts=('pdf', 'txt'), sep=''):
    """First of  basename, basename<sep>1, basename<sep>2, ...  for which none of the files exist.

    Checking all extensions together keeps the pair matched (result1.pdf goes with
    result1.txt) and nothing is ever overwritten.
    """
    n = 0
    while True:
        name = basename if n == 0 else f'{basename}{sep}{n}'
        if not any(os.path.exists(os.path.join(out_dir, f'{name}.{e}')) for e in exts):
            return name
        n += 1


def save_all(x_sim, u_sim, dt, fig=None, basename=BASENAME, out_dir=OUT_DIR, sep='',
             extra_cols=None, meta=None):
    """Save figure (if fig is not None) and data under the next free file name; returns the paths."""
    name = unique_basename(basename, out_dir, sep=sep)
    paths = [save_figure(fig, name, out_dir)] if fig is not None else []
    paths.append(save_state_input(x_sim, u_sim, dt, name, out_dir, extra_cols, meta))
    return paths


def _session_namespace():
    """Variables of the interactive session this file was run from ({} outside one)."""
    try:
        return get_ipython().user_ns                       # noqa: F821  (IPython / VS Code / Jupyter)
    except NameError:
        import __main__
        return vars(__main__)


if __name__ == '__main__':
    ns = _session_namespace()
    missing = [v for v in ('x_sim', 'u_sim', 'dt') if v not in ns]
    if missing:
        raise SystemExit(f'No {", ".join(missing)} in this session. Run proj_main_sim.py in an '
                         'interactive session first, then run this file in the same session.')
    import matplotlib.pyplot as plt
    if not plt.get_fignums():
        raise SystemExit('No open figure to save. Run the plot first (do not use --no-plot).')
    for p in save_all(ns['x_sim'], ns['u_sim'], ns['dt'], plt.gcf()):
        print('saved', p)
