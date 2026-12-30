"""Sensitivity of the two-stage algorithm to the Huber smoothing parameter mu_bar (stage 2, mu = mu_bar / sqrt(K)).

Same setting as script.py (convex bidual of the PEV problem), without the deterministic dual subgradient.
For each round, the random generator is reseeded before every two-stage run, so that stage 1 is identical
for all values of mu_bar and only stage 2 differs. The reference dual value d_star is taken from the
Figure 1 experiment, so that both figures use the same reference.
"""
import numpy as np
import time
import json
from datetime import datetime

from script import create_pevs_problem, get_approximate_dual_lipschitz_constant
from two_stage_solver import TwoStageStochasticDualSubgradientBlockFrankWolfe


def test_function(n, m, max_number_oracle_calls, alpha_bar_two_stage, mu_bar_list, random_seed=0, nb_rounds=1):
    dimension_eq = 0
    dimension_ineq = m

    pev_problem = create_pevs_problem(n, m, random_seed=random_seed)
    two_stage_solver = TwoStageStochasticDualSubgradientBlockFrankWolfe(problem=pev_problem)

    G = get_approximate_dual_lipschitz_constant(pev_problem)
    print(f"Approximate value of G = {G}")

    ratio_iter_stoch_dual_subgradient = 0.5
    max_iter_stoch_dual_subgradient = int(max_number_oracle_calls * ratio_iter_stoch_dual_subgradient)
    max_iter_block_FW = int(max_number_oracle_calls * (1 - ratio_iter_stoch_dual_subgradient))
    freq_compute_dual_stoch = max_iter_stoch_dual_subgradient // 100
    mu_0 = np.zeros(dimension_ineq)
    lbd_0 = np.zeros(dimension_eq)
    alpha_bar_stoch_dual_sub = alpha_bar_two_stage * (1 / G)

    history_stoch_dual_sub_dic = {}
    history_block_FW_dic = {}
    for mu_bar in mu_bar_list:
        history_stoch_dual_sub_dic[str(mu_bar)] = {}
        history_block_FW_dic[str(mu_bar)] = {}
        for seed_round in range(nb_rounds):
            np.random.seed(seed_round)  # same stage 1 (and same stage-2 sampling) for every mu_bar
            start_time = time.time()
            history_stoch_dual_sub, history_block_FW, X_sol_two_stage = two_stage_solver.optimize(lbd_0=lbd_0,
                                                                                mu_0=mu_0,
                                                                                max_iter_stochastic_dual_subgradient=max_iter_stoch_dual_subgradient,
                                                                                alpha_bar=alpha_bar_stoch_dual_sub,
                                                                                max_iter_block_FW=max_iter_block_FW,
                                                                                freq_compute_dual_cost=freq_compute_dual_stoch,
                                                                                freq_compute_primal_cost=freq_compute_dual_stoch,
                                                                                stepsize_strategy_block_fw='linesearch',
                                                                                mu_bar_block_fw=mu_bar)
            infeasibility = np.linalg.norm(pev_problem.compute_infeasibility(X_sol_two_stage))
            print(f"mu_bar = {mu_bar}, round {seed_round}: value = {pev_problem.h(X_sol_two_stage)}, "
                  f"infeasibility = {infeasibility:.4e}, time = {time.time() - start_time:.1f} s")
            history_stoch_dual_sub_dic[str(mu_bar)][seed_round] = history_stoch_dual_sub
            history_block_FW_dic[str(mu_bar)][seed_round] = history_block_FW

    return pev_problem, history_stoch_dual_sub_dic, history_block_FW_dic


if __name__ == "__main__":
    n = 10000
    m = 24
    max_number_oracle_calls = n * 1000
    random_seed = 1
    alpha_bar_two_stage = 10
    nb_rounds = 5
    mu_bar_list = [0.06, 0.6, 6, 60, 600, 6000]  # mu_bar / (2D) = 1e-4, ..., 10, with D approx. 300

    path_fig1 = "results/experiment-2026-12-23_15-28-02.json"
    with open(path_fig1, 'r') as f:
        d_star = json.load(f)['d_star']

    pev_problem, history_stoch_dual_sub_dic, history_block_FW_dic = test_function(n, m, max_number_oracle_calls,
                                                                                  alpha_bar_two_stage, mu_bar_list,
                                                                                  random_seed=random_seed,
                                                                                  nb_rounds=nb_rounds)
    data = {
        'n': n, 'm': m, 'rho': pev_problem.rho, 'random_seed': random_seed, 'nb_rounds': nb_rounds,
        'd_star': d_star, 'd_star_source': path_fig1,
        'alpha_bar_two_stage': alpha_bar_two_stage, 'mu_bar_list': mu_bar_list,
        'history_stoch_dual_sub_dic': history_stoch_dual_sub_dic,
        'history_block_FW_dic': history_block_FW_dic,
    }
    date_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    with open(f"results_mu_sensitivity/experiment-{date_str}.json", 'w') as f:
        json.dump(data, f)
