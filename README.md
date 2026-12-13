# Control of an Ackermann-steering vehicle with MPC and a hybrid zonotope turning constraint

Model predictive control (MPC) for a car-like robot, written as a mixed-integer
quadratic program over hybrid zonotopes. The robot has to avoid obstacles and
respect a minimum turning radius, i.e. a steering limit. The turning constraint
is not linear, so it is approximated by a hybrid zonotope built from graphs of
functions (bilinear, ratio, power, atan, log) and added to the MPC problem.

This started as a course project for ME 556 (Robotic Concepts).

## Contents

All Python code is in `main/sim/`. The original MATLAB version is in `Matlab_old/`.

| File | Purpose |
|---|---|
| `main/sim/proj_main_sim.py` | Main closed-loop MPC simulation: map, obstacles, optional sequence of goals, plots. Saves each run with `figData_save.py`. |
| `main/sim/approx_turningConstraint_HZ.py` | Builds the approximate turning-constraint hybrid zonotope that the MPC uses |
| `main/sim/get_turningConstraint_HZ.py`, `get_turningConstraint_HZ_2D.py` | Earlier, exact-graph versions of the turning constraint |
| `main/sim/zonoopt_gof.py` | Helpers that build graphs of functions with ZonoOpt |
| `main/sim/grb_direct.py` | Solves the MIQP by calling the Gurobi C library through `ctypes`, so the best solution found so far is kept when the time limit is hit (`--solver gurobi`) |
| `main/sim/scip_direct.py` | Solves the same MIQP with the open-source SCIP solver through PySCIPOpt, with the same warm start and stopping rule (`--solver scip`) |
| `main/sim/hertel_mehlhorn.py` | Splits free space into convex pieces |
| `main/sim/sim_path_follower.py` | Runs a low-level path follower on a saved MPC run |
| `main/sim/plot_saved_results.py` | Plots an unconstrained run and a constrained run on the same axes |
| `main/sim/figData_save.py` | Saves figures and run data without overwriting earlier runs |
| `Matlab_old/*.m` | The original MATLAB version (`proj_main_sim.m`, `make_*_GoF.m`, `sym2HZ.m`, …). See `Matlab_old/README.md`. |

## Setup (Python)

Run every command in this README from the **repository root** (the folder that
contains `main/`). The scripts import each other as `main.sim.<module>`, so they
are started with `python -m main.sim.<script>`, not `python <script>.py`.

**Linux (bash)**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r main/sim/requirements.txt
```

**Windows (PowerShell)**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r main\sim\requirements.txt
```

If PowerShell refuses to run `Activate.ps1`, run
`Set-ExecutionPolicy -Scope Process RemoteSigned` first. In Command Prompt
(`cmd`), activate with `.venv\Scripts\activate.bat` instead.

## Choosing a solver

`proj_main_sim.py` takes the MPC solver as a command-line argument,
`--solver {gurobi,scip,admm_fp,bnb}`. Without it, the script uses `SOLVER` near
the top of the file (`'gurobi'`).

| `--solver` | Solver | License | Notes |
|---|---|---|---|
| `gurobi` | Gurobi, called directly (`grb_direct.py`) | Commercial, free for academic use | Fastest. Default. |
| `scip` | SCIP, called directly (`scip_direct.py`) | Open source (Apache 2.0) | Same problem, warm start and stopping rule as `gurobi`. Comes with `pip install pyscipopt`, nothing else to install. |
| `admm_fp` | ZonoOpt's ADMM feasibility pump | Open source | Heuristic: no optimality gap. Did not finish one step of the default scenario in 6 minutes. |
| `bnb` | ZonoOpt's ADMM branch-and-bound | Open source | 3–90 s per step on the default scenario. |

`gurobi` and `scip` both stop each solve the same way (`GUROBI_STOP` and the
`GUROBI_*` settings in `proj_main_sim.py`): proven within 0.01 % of optimal, or
after 5 s the first plan within 5 %, or the best plan found at 60 s.

On the default scenario (the three-goal TL problem with the turning constraint),
`scip` follows essentially the same path as `gurobi` (49 steps each, no failed
steps, paths within 12 cm of each other), but solving takes about 6 times longer:
60 s in total instead of 10 s (median 0.67 s per step instead of 0.03 s).

**Gurobi setup.** You need a Gurobi license (free for academic use).

- Linux: `grb_direct.py` uses a local Gurobi install if `GUROBI_HOME` is set.
  Otherwise it uses the library inside the `gurobipy` pip package. Put the
  license in Gurobi's default location or point `GRB_LICENSE_FILE` at it.
- Windows: install Gurobi from gurobi.com (the installer sets `GUROBI_HOME`).
  `grb_direct.py` loads `gurobiXXX.dll` from `%GUROBI_HOME%\bin` or
  `C:\gurobi*\win64\bin`. The `gurobipy` pip package alone is not enough.

**SCIP setup.** `pip install -r main/sim/requirements.txt` already installs
PySCIPOpt, which includes SCIP on both Linux and Windows. No license is needed.

## Usage

### 1. Run the MPC simulation

Change `LAYOUT` / `useTLproblem` at the top of `proj_main_sim.py` to pick a
scenario. At the end the script asks `Save figure and data? [y/N]`. Answer `y`
to write `main/sim/result_N<N>_dt<dt>_<constrained|unconstrained>.txt` and
`.pdf`. An existing file is never overwritten: the new one gets `_1`, `_2`, …
The solver used is recorded in the `.txt` header (`SOLVER = ...`).

**Linux (bash)**

```bash
python -m main.sim.proj_main_sim                    # default solver (gurobi)
python -m main.sim.proj_main_sim --solver scip      # open-source SCIP
python -m main.sim.proj_main_sim --solver scip --no-plot   # no figures
python -m main.sim.proj_main_sim -h                 # list the options
```

**Windows (PowerShell or cmd)**

```powershell
python -m main.sim.proj_main_sim
python -m main.sim.proj_main_sim --solver scip
python -m main.sim.proj_main_sim --solver scip --no-plot
python -m main.sim.proj_main_sim -h
```

### 2. Compare an unconstrained run with a constrained one

**Linux (bash)**

```bash
python -m main.sim.plot_saved_results main/sim/result_N10_dt0p25_unconstrained.txt main/sim/result_N10_dt0p25_constrained.txt
```

**Windows (PowerShell or cmd)**

```powershell
python -m main.sim.plot_saved_results main\sim\result_N10_dt0p25_unconstrained.txt main\sim\result_N10_dt0p25_constrained.txt
```

### 3. Run a low-level path follower on a saved run

**Linux (bash)**

```bash
python -m main.sim.sim_path_follower main/sim/result_N10_dt0p25_constrained.txt
python -m main.sim.sim_path_follower -h             # controllers and other options
```

**Windows (PowerShell or cmd)**

```powershell
python -m main.sim.sim_path_follower main\sim\result_N10_dt0p25_constrained.txt
python -m main.sim.sim_path_follower -h
```

## MATLAB

The `.m` files need the [zonoLAB](https://github.com/ESCL-at-UTD/zonoLAB)
toolbox (`hybZono`, `conZono`, `zono`) and Gurobi.

## License

MIT. See [LICENSE](LICENSE).
