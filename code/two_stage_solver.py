import numpy as np
from dual_solve.stochastic_dual_subgradient import StochasticDualSubgradient
from frank_wolfe_algorithms.bcfw import BlockCoordinateFrankWolfe
from separable_opt_problem import SeparableOptProblem
from separable_opt_problem import NonConvexSeparableOptProblem
from caratheodory.mnp import MetaCaratheodoryMNPSolve

class TwoStageStochasticDualSubgradientBlockFrankWolfe:
    
    def __init__(self, problem:SeparableOptProblem):
        """
        Args:
            oracles: list of functions, each oracle_i(g) returns argmin_{x in D_i} <g, x>
        """
        self.problem = problem
        self.n_components = problem.n
        if not problem.is_convex:
            if not isinstance(problem, NonConvexSeparableOptProblem):
                raise ValueError("For nonconvex problems, problem must be an instance of NonConvexSeparableOptProblem")


    def optimize(self, lbd_0, mu_0, max_iter_stochastic_dual_subgradient, alpha_bar, 
                 max_iter_block_FW, 
                 freq_compute_dual_cost=100,
                 freq_compute_primal_cost=100,
                 initialize_block_coordinate_FW_with_stochastic_dual_subgradient_output=True,
                 stepsize_strategy_block_fw="fixed",
                 mu_bar_block_fw=None):
        """
        mu_bar_block_fw: if None, stage 2 uses the squared penalty (original submission).
            Otherwise, stage 2 uses the Huber smoothing with mu = mu_bar_block_fw / sqrt(max_iter_block_FW).
        """
        
        stochastic_dual_subgradient_solver = StochasticDualSubgradient(problem=self.problem)

        history_stoch_dual_sub, X_stoch_dual_sub, beta_z_dic, x_dic, weights_dic = stochastic_dual_subgradient_solver.optimize(lbd_0=lbd_0, mu_0=mu_0,
                                                                             max_iter=max_iter_stochastic_dual_subgradient, 
                                                                             freq_compute_dual=freq_compute_dual_cost, 
                                                                             alpha_bar=alpha_bar)
        
        d_star = np.max(np.array(history_stoch_dual_sub["dual_value"]))

        huber_mu = None if mu_bar_block_fw is None else mu_bar_block_fw / np.sqrt(max_iter_block_FW)
        block_coordinate_FW_solver = BlockCoordinateFrankWolfe(problem=self.problem, d_star=d_star, huber_mu=huber_mu)

        #if initialize_block_coordinate_FW_with_stochastic_dual_subgradient_output:
        #    X0 = X
        #else:
        #    #create matrix of primal candidates
        #    X0 = np.zeros((self.problem.A_list[0].shape[1], self.n_components))
        #    for i in range(self.n_components):
                #initialize with a feasible primal point
        #        X0[:, i] = self.problem.oracle(i, 1, (np.random.randn(self.A_list[i].shape[1])))[0]

        if self.problem.is_convex:
            # we will just initialize the next step iwth the output of the stochastic dual subgradient method
            beta_z_dic, x_dic, weights_dic = None, None, None
        
        history_block_FW, X_sol, w_K, beta_z_dic, x_dic, weights_dic = block_coordinate_FW_solver.optimize(X_0=X_stoch_dual_sub, 
                                                               max_iter=max_iter_block_FW, 
                                                               freq_compute_cost=freq_compute_primal_cost,
                                                               stepsize_strategy=stepsize_strategy_block_fw,
                                                               beta_z_dic=beta_z_dic,
                                                               x_dic=x_dic,
                                                               weights_dic=weights_dic)
        #add the linear oracle calls from the previous algorithm
        history_block_FW['nb_oracle_calls'] = (np.array(history_block_FW['nb_oracle_calls']) + history_stoch_dual_sub['total_nb_oracle_calls']).tolist()
        history_block_FW['iteration'] = (np.array(history_block_FW['iteration']) + max_iter_stochastic_dual_subgradient).tolist()

        if not self.problem.is_convex:
            #call Caratheodory algorithm
            carathodory_mnp_solver = MetaCaratheodoryMNPSolve(y_dic=beta_z_dic, 
                                                              x_dic=x_dic,
                                                              weights_dic=weights_dic, verbose=True)

            caratheodory_output = carathodory_mnp_solver.solve(z=w_K, 
                                                                nb_indices_considered=2*(self.problem.b_eq.shape[0] + self.problem.b_ineq.shape[0]),
                                                                T=self.n_components * 10)
            
            X_sol = self.problem.build_final_solution_from_caratheodory_output(caratheodory_output)

            cost_final = self.problem.h(X_sol)
            infeasibility_final = np.linalg.norm(self.problem.compute_infeasibility(X_sol))
            print(f"After Caratheodory MNP: final cost = {cost_final}, infeasibility = {infeasibility_final}")


        return history_stoch_dual_sub, history_block_FW, X_sol