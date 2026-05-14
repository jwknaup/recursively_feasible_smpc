# Recursively Feasible Stochastic MPC for Affine Time-Varying Systems

Reference implementation accompanying the paper:

> **Recursively feasible stochastic model predictive control for time-varying linear systems subject to unbounded disturbances**
> Jacob W. Knaup and Panagiotis Tsiotras.
> *Automatica*, vol. 190, art. 112957, 2026.
> DOI: [10.1016/j.automatica.2026.112957](https://doi.org/10.1016/j.automatica.2026.112957)

This repository provides a Python implementation of the recursive-feasibility
machinery developed in the paper for **covariance-steering stochastic model
predictive control (CS-SMPC)** of affine time-varying (ATV) systems subject to
unbounded (Gaussian) disturbances, along with a reproduction of the numerical
example in Section 5 of the paper.

## What the code does

The code implements the three main results of the paper:

1. **Robust terminal covariance design** (Lemma 4, eq. 17). A semidefinite
   program returns a terminal covariance Σ_f and stabilizing feedback gain L̃
   that satisfy the robust covariance invariance condition over the convex
   hull of the time-varying system matrices.
2. **Robust terminal mean set** (Theorem 5, eq. 21). The maximal robust
   controlled invariant set inside the chance-constraint-tightened state
   space, computed by iterative one-step controllable set shrinkage.
3. **Convex CS-SMPC** with the affine state-feedback parameterisation of
   Theorem 10 (eq. 31), solved as a second-order cone / semidefinite program
   via MOSEK. Three initialisation strategies — the static (8) scheme, the
   probabilistic reachable set (PRS) initialisation, and the dynamic (29)
   scheme — are exercised and compared in closed-loop Monte Carlo
   simulation on the curvilinear kinematic-bicycle benchmark of Section 5.

The numerical example linearises the bicycle model along a velocity-and-
curvature schedule, formulates the resulting ATV system as a polytopic
inclusion over a set of vertex models, builds the recursively-feasible
terminal constraints, and runs 20 closed-loop Monte Carlo trials for each
method to reproduce Fig. 2, Fig. 3, and Table 2 of the paper.

## Repository layout

| File | Role |
|------|------|
| `recursive_feasibility_ltv_system.py` | Top-level numerical example. Builds the kinematic-bicycle ATV system, calls the terminal-constraint synthesis, runs Monte Carlo CS-SMPC, and plots Fig. 2 and Fig. 3. |
| `compute_terminal_constraints.py` | SDP for the robust terminal covariance (`compute_robust_terminal_covariance`), iterative computation of the robust terminal mean set (`compute_robust_terminal_set`), polytopic precursor / invariant-set utilities, and the lifted LTV system construction (`make_lifted_system`). |
| `terminal_const_cs_solver.py` | `CSSolver` class: convex CS-SMPC program (Theorem 10 / eq. 35) built once as a parametric MOSEK Fusion model and re-solved each MPC step. |

## Requirements

- Python ≥ 3.8
- numpy, scipy, matplotlib, [polytope](https://pypi.org/project/polytope/)
- [MOSEK](https://www.mosek.com/) ≥ 10 with the Python Fusion API

MOSEK is a commercial solver but offers **free academic and trial licenses**:
see <https://www.mosek.com/products/academic-licenses/>. Place the license
file at the location MOSEK expects (e.g. `~/mosek/mosek.lic`).

## Installation

```bash
git clone <repo-url>
cd recursively_feasible_smpc

# (recommended) use a virtual environment
python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

Or, equivalently, `pip install .` using the supplied `pyproject.toml`.

## Usage

To reproduce the numerical example from Section 5 of the paper:

```bash
python recursive_feasibility_ltv_system.py
```

This will:

1. Compute the robust terminal covariance Σ_f and feedback gain L̃ via SDP.
2. Compute the robust terminal mean set X_f^μ and the tightened safe set
   X_safe.
3. Run 20 Monte Carlo closed-loop trajectories for each of the comparison
   methods (no terminal constraint; nominal terminal constraint; robust
   terminal constraint with initialisations (8), (29), and PRS).
4. Print the per-method infeasibility counts and the average / standard
   deviation of the closed-loop cost (Table 2 of the paper).
5. Display Fig. 2 (terminal sets in (e_ψ, e_y) projection), Fig. 3
   (closed-loop trajectories in (e_y, s) coordinates), and the comparison
   of terminal-covariance ellipses.

The random seed is fixed (`np.random.seed(0)`) for reproducibility of the
published figures and table. Runtime is typically a few minutes on a modern
laptop; the dominant cost is the maximal-robust-control-invariant-set
iteration in `compute_robust_terminal_set`.

### Using the components in your own work

The three building blocks can be invoked independently:

```python
import numpy as np, polytope
from compute_terminal_constraints import (
    compute_robust_terminal_covariance,
    compute_robust_terminal_set,
    make_lifted_system,
)
from terminal_const_cs_solver import CSSolver

# 1. Robust terminal covariance for an ATV system specified by vertex
#    matrices A_ext, B_ext, D_ext (each a list of numpy arrays).
Sigma_f, L_tilde = compute_robust_terminal_covariance(A_ext, B_ext, D_ext)

# 2. Robust terminal mean set inside state polytope X, control polytope U,
#    with chance-constraint risk levels p_x, p_u.
X_f, X_safe = compute_robust_terminal_set(
    A_ext, B_ext, r_ext, X, U, L_tilde, Sigma_f, p_x=0.025, p_u=0.05,
)

# 3. CS-SMPC solver. Build once, then call populate_params + solve every
#    MPC step.
solver = CSSolver(n_x, n_u, n_w, N, X, U, p_x=0.025, p_u=0.05,
                  X_f=X_f, Sigma_f=Sigma_f, k_form=0)
solver.populate_params(AA, BB, rr, DD, mu_k, Sigma_k, Q_bar, R_bar, x_target)
V, K = solver.solve()
```

The lifted system `(AA, BB, DD, rr, LL)` may be assembled from per-step
matrices using `make_lifted_system`.

## Reproducibility

| Item | Value |
|------|-------|
| Random seed | `0` (set in `__main__` of `recursive_feasibility_ltv_system.py`) |
| Horizon length N | 4 |
| Simulation length T | 50 |
| Monte Carlo trials | 20 |
| Chance constraint levels | p_x = 0.025, p_u = 0.05 |

These match the values reported in Section 5 of the paper.

## Citation

If you use this code in academic work, please cite the paper:

```bibtex
@article{Knaup2026RecursivelyFeasibleSMPC,
  title   = {Recursively feasible stochastic model predictive control for
             time-varying linear systems subject to unbounded disturbances},
  author  = {Knaup, Jacob W. and Tsiotras, Panagiotis},
  journal = {Automatica},
  volume  = {190},
  pages   = {112957},
  year    = {2026},
  issn    = {0005-1098},
  doi     = {10.1016/j.automatica.2026.112957},
}
```

A `CITATION.cff` file is provided so that GitHub renders the citation
information automatically.

## Acknowledgements

This work was supported by ONR award N00014-23-1-2353 and NSF award
CNS-2219755.

## License

Released under the [MIT License](LICENSE).

## Contact

- Jacob W. Knaup — `jknaup@code19.ai`
- Panagiotis Tsiotras — `tsiotras@gatech.edu`
