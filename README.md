# Separable Optimization via Frank-Wolfe and Caratheodory.

This repository contains code for solving nonconvex separable optimization problems of the form

$$
\begin{align}
\text{minimize } \ &\sum_{i=1}^n f_i(x_i) \\
\text{subject to } \ &\sum_{i=1}^n A_i x_i \leq b \\
&x_i \in \text{dom}(f_i), \quad i=1, \dots, n
\end{align}
$$

where the functions $f_i$ and their domains need not be convex.

The full theoretical background can be found in our paper:

Benjamin Dubois-Taine, Laurent Pfeiffer, Nadia Oudjane, Adrien Seguret, Francis Bach. "Two-stage stochastic algorithm for solving large-scale (non)-convex separable optimization problems under affine constraints". In: arXiv preprint [[arXiv link](https://arxiv.org/abs/2602.06637)].

## Use the code

If your problem is convex, you should define the problem by creating a child of the `ConvexSeparableOptProblem` class defined in `separable_opt_problem.py` and implementing the required functions.

If your problem is nonconvex, you should define a child of the `NonConvexSeparableOptProblem` class defined in `separable_opt_problem.py` and implementing the required functions. You can use the file `PEVs/pev_problem.py` as template.

You can then run the two-stage solver implemented in `two_stage_solver.py`

## Reproduce experiments

The experiments are on the charging of electric vehicles problem, in the `PEVs` folder. The code requires `numpy` and `scipy`, plus `matplotlib` and `jupyter` for the figures.

**Figures from the saved results.** The results used in the paper are in `PEVs/results*/`. To regenerate all figures without rerunning the experiments, run the notebook `PEVs/plotting.ipynb` from the `PEVs` folder. It writes the figures to `PEVs/figures/`.

**Rerunning the experiments.** Each script writes a new `experiment-<date>.json` file to its results folder. To plot it, set `path_load` in the matching section of the notebook. Run the scripts from the `PEVs` folder:

| Figure | Script | Results folder | Figure file |
|---|---|---|---|
| Convergence on the convex bidual | `python script.py` | `results/` | `cvx_convergence.pdf` |
| Sensitivity to the smoothing parameter $\bar{\mu}$ | `python script_mu_sensitivity.py` | `results_mu_sensitivity/` | `mu_sensitivity.pdf`, `mu_sensitivity_stage2.pdf` |
| Convergence on the nonconvex primal | `python script_nonconvex.py` | `results_nonconvex/` | `noncvx_convergence.pdf` |

The second stage uses the Huber smoothing with $\mu = \bar{\mu}/\sqrt{K}$ and $\bar{\mu} = 600$ (argument `mu_bar_block_fw` of `TwoStageStochasticDualSubgradientBlockFrankWolfe.optimize`). Setting `mu_bar_block_fw=None` gives the squared penalty used in the first arXiv version of the paper.

## Citing our work

To cite our work please use:

```
@article{dubois2026two,
  title={Two-stage stochastic algorithm for solving large-scale (non)-convex separable optimization problems under affine constraints},
  author={Dubois-Taine, Benjamin and Pfeiffer, Laurent and Oudjane, Nadia and Seguret, Adrien and Bach, Francis},
  journal={arXiv preprint arXiv:2602.06637},
  year={2026}
}
```
