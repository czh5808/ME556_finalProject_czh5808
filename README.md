# Control of an Ackermann-steering vehicle with MPC and a hybrid zonotope turning constraint

Model predictive control (MPC) for a car-like robot, written as a mixed-integer
quadratic program over hybrid zonotopes. The robot has to avoid obstacles and
respect a minimum turning radius, i.e. a steering limit. The turning constraint
is not linear, so it is approximated by a hybrid zonotope built from graphs of
functions (bilinear, ratio, power, atan, log) and added to the MPC problem.

This started as a course project for ME 556 (Robotic Concepts).

## Contents

| File | Purpose |
|---|---|
| `proj_main_sim.py` | Main closed-loop MPC simulation: map, obstacles, optional sequence of goals, plots. Saves each run with `figData_save.py`. |
| `approx_turningConstraint_HZ.py` | Builds the approximate turning-constraint hybrid zonotope that the MPC uses |
| `get_turningConstraint_HZ.py`, `get_turningConstraint_HZ_2D.py` | Earlier, exact-graph versions of the turning constraint |
| `zonoopt_gof.py` | Helpers that build graphs of functions with ZonoOpt |
| `grb_direct.py` | Solves the MIQP by calling the Gurobi C library through `ctypes`, so the best solution found so far is kept when the time limit is hit |
| `hertel_mehlhorn.py` | Splits free space into convex pieces |
| `sim_path_follower.py` | Runs a low-level path follower on a saved MPC run |
| `plot_saved_results.py` | Plots an unconstrained run and a constrained run on the same axes |
| `figData_save.py` | Saves figures and run data without overwriting earlier runs |
| `*.m` | The original MATLAB version (`proj_main_sim.m`, `make_*_GoF.m`, `sym2HZ.m`, …) |

## Setup (Python)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

You need a **Gurobi** license (free for academic use). `grb_direct.py` uses a
local Gurobi install if it finds one. Otherwise it uses the library that comes
with the `gurobipy` pip package.

## Usage

```bash
# 1. Run the MPC simulation. Change LAYOUT / useTLproblem at the top of the
#    file to pick a scenario. At the end it asks whether to save; answer y to
#    write result_N<N>_dt<dt>_<constrained|unconstrained>.txt (and .pdf).
python proj_main_sim.py            # add --no-plot to skip the figures

# 2. Compare an unconstrained run with a constrained one
python plot_saved_results.py result_N10_dt0p25_unconstrained.txt result_N10_dt0p25_constrained.txt

# 3. Run a low-level path follower on a saved run
python sim_path_follower.py result_N10_dt0p25_constrained.txt
```

Use `python sim_path_follower.py -h` to see the controllers and other options.

## MATLAB

The `.m` files need the [zonoLAB](https://github.com/ESCL-at-UTD/zonoLAB)
toolbox (`hybZono`, `conZono`, `zono`) and Gurobi.

## License

MIT. See [LICENSE](LICENSE).
