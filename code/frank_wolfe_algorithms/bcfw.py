import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from separable_opt_problem import SeparableOptProblem
import warnings
from utils import insert_column

def huber(t, mu):
    """Huber function psi_mu evaluated at a scalar t >= 0."""
    return t**2 / (2 * mu) if t <= mu else t - mu / 2


class BlockCoordinateFrankWolfe:
    
    def __init__(self, problem:SeparableOptProblem, d_star, huber_mu=None):
        """
        Args:
            huber_mu: if None, F uses the squared penalty 0.5*||.||^2 (original submission).
                Otherwise, F uses the Huber smoothing psi_mu of ||.|| with mu = huber_mu
                (revised version), applied to beta - d_star and to the constraint violation.
        """
        self.huber_mu = huber_mu
        self.problem = problem
        self.h_list = problem.h_list
        self.b_eq = problem.b_eq
        self.b_ineq = problem.b_ineq
        #self.oracle_list = problem.oracle_list
        self.n_components = problem.n
        self.d_star = d_star
    
    
    def optimize(self, X_0, max_iter=100, freq_compute_cost=1000, stepsize_strategy="fixed",
                 beta_z_dic=None, x_dic=None, weights_dic=None):
        
        X_k = X_0.copy()


        history = {
            'iteration': [],
            'step_size': [],
            'nb_oracle_calls': [],
            'primal_value': [],
            'infeasibility': [],
            'fw_objective_value': []
        }
        nb_oracle_calls = 0

        if beta_z_dic is None or x_dic is None or weights_dic is None:
            beta_k_list = np.zeros(self.n_components)
            z_eq_k_list = np.zeros((self.b_eq.shape[0], self.n_components))
            z_ineq_k_list = np.zeros((self.b_ineq.shape[0], self.n_components))
            for i in range(self.n_components):
                beta_k_list[i] = 1/self.n_components * self.problem.h_i(i, X_0[:, i])
                z_eq_k_list[:, i] = 1/self.n_components * self.problem.compute_Ai_eq_dot_x(i, X_0[:, i])
                z_ineq_k_list[:, i] = 1/self.n_components * self.problem.compute_Ai_ineq_dot_x(i, X_0[:, i])
            beta_k = np.sum(beta_k_list)
            z_eq_k = np.sum(z_eq_k_list, axis=1)
            z_ineq_k = np.sum(z_ineq_k_list, axis=1)
            index_counters = np.ones(self.n_components, dtype=int)

            beta_z_dic = {}
            x_dic = {}
            weights_dic = {}
            if not self.problem.is_convex:
                for i in range(self.n_components):
                    beta_z_dic[i] = [np.concatenate((np.array([beta_k_list[i]]), z_eq_k_list[:, i], z_ineq_k_list[:, i]))]
                    x_dic[i] = [X_0[:, i].copy()]
                    weights_dic[i] = [1.0]
        else:
            warnings.warn("beta_z_dic, x_dic and weights_dic have been provided, so value of X_0 will not be used for initialization")
            beta_k_list = np.zeros(self.n_components)
            z_eq_k_list = np.zeros((self.b_eq.shape[0], self.n_components))
            z_ineq_k_list = np.zeros((self.b_ineq.shape[0], self.n_components))
            index_counters = np.zeros(self.n_components, dtype=int)
            for i in range(self.n_components):
                cvx_combination = beta_z_dic[i] @ weights_dic[i]
                beta_k_list[i] = cvx_combination[0]
                z_eq_k_list[:, i] = cvx_combination[1:1+self.b_eq.shape[0]]
                z_ineq_k_list[:, i] = cvx_combination[1+self.b_eq.shape[0]:]

                index_counters[i] = beta_z_dic[i].shape[1]
                #increase the size of beta_z_dic to account for expected number of new elements
                new_beta_z_dic_i = np.zeros((beta_z_dic[i].shape[0], index_counters[i] + int(np.ceil(max_iter / self.n_components))))
                new_beta_z_dic_i[:, :index_counters[i]] = beta_z_dic[i]
                beta_z_dic[i] = new_beta_z_dic_i
                #do the same for x_dic
                new_x_dic_i = np.zeros((x_dic[i].shape[0], index_counters[i] + int(np.ceil(max_iter / self.n_components))))
                new_x_dic_i[:, :index_counters[i]] = x_dic[i]
                x_dic[i] = new_x_dic_i
                #do the same for weights_dic
                new_weights_dic_i = np.zeros(index_counters[i] + int(np.ceil(max_iter / self.n_components)))
                new_weights_dic_i[:index_counters[i]] = weights_dic[i]
                weights_dic[i] = new_weights_dic_i


            beta_k = np.sum(beta_k_list)
            z_eq_k = np.sum(z_eq_k_list, axis=1)
            z_ineq_k = np.sum(z_ineq_k_list, axis=1)


        for k in range(max_iter):

            #compute gradient
            gamma_k = max(beta_k - self.d_star, 0)
            #v_k = infeasibility_k
            v_eq_k = z_eq_k - self.b_eq
            v_ineq_k = np.clip(z_ineq_k - self.b_ineq, 0, None)
            if self.huber_mu is not None:
                #gradient of the Huber smoothing: divide by max(mu, norm)
                gamma_k = gamma_k / max(self.huber_mu, gamma_k)
                norm_violation_k = np.sqrt(v_eq_k.dot(v_eq_k) + v_ineq_k.dot(v_ineq_k))
                v_eq_k = v_eq_k / max(self.huber_mu, norm_violation_k)
                v_ineq_k = v_ineq_k / max(self.huber_mu, norm_violation_k)

            #pick index at random
            ik = np.random.randint(self.n_components)
            index_counters[ik] += 1

            s_ik = self.problem.oracle(ik, gamma_k, v_eq_k, v_ineq_k)[0]
            nb_oracle_calls += 1
            #update cost and infeasibility
            #d_ik = s_ik - X_k[:, ik]

            h_ik_sik = self.problem.h_i(ik, s_ik)
            Aeq_ik_sik = self.problem.compute_Ai_eq_dot_x(ik, s_ik)
            Aineq_ik_sik = self.problem.compute_Ai_ineq_dot_x(ik, s_ik)

            if stepsize_strategy == "fixed":
                rho_k = 2 * self.n_components / (k + 2*self.n_components)
                numerator, denominator = None, None
            elif stepsize_strategy == "linesearch":
                #if np.linalg.norm(d_ik) < 1e-6:
                    #does not matter
                #    rho_k = 1
                #else:
                numerator = gamma_k * (beta_k_list[ik] - 1/self.n_components * h_ik_sik)  + v_eq_k.dot( z_eq_k_list[:, ik] - 1/self.n_components * Aeq_ik_sik) + v_ineq_k.dot( z_ineq_k_list[:, ik] - 1/self.n_components * Aineq_ik_sik)
                denominator = ((beta_k_list[ik] - 1/self.n_components * h_ik_sik))**2 + np.linalg.norm(z_eq_k_list[:, ik] - 1/self.n_components * Aeq_ik_sik)**2 + np.linalg.norm(z_ineq_k_list[:, ik] - 1/self.n_components * Aineq_ik_sik)**2
                rho_k = numerator / denominator
                if self.huber_mu is not None:
                    #short step for the (1/mu)-smooth Huber objective (exact line search for the squared penalty)
                    rho_k = self.huber_mu * rho_k
                if numerator < 0 and numerator > -1e-6:
                    rho_k = 0
                if denominator == 0:
                    rho_k = 0
                rho_k = min(rho_k, 1)
                assert rho_k >= 0, f"rho_k must be non-negative, got rho_k = {rho_k}, numerator = {numerator}, denominator = {denominator}"

            #update beta_k and z_k
            beta_k += rho_k * (1/self.n_components * h_ik_sik - beta_k_list[ik])
            beta_k_list[ik] = (1 - rho_k) * beta_k_list[ik] + rho_k * 1/self.n_components * h_ik_sik
            z_eq_k += rho_k  * ( 1/ self.n_components * Aeq_ik_sik - z_eq_k_list[:, ik])
            z_eq_k_list[:, ik] = (1 - rho_k) * z_eq_k_list[:, ik] + rho_k * 1/self.n_components * Aeq_ik_sik
            z_ineq_k += rho_k  * ( 1/ self.n_components * Aineq_ik_sik - z_ineq_k_list[:, ik])
            z_ineq_k_list[:, ik] = (1 - rho_k) * z_ineq_k_list[:, ik] + rho_k * 1/self.n_components * Aineq_ik_sik

            #update iterate, useful only for the convex case
            X_k[:, ik] = (1-rho_k) * X_k[:, ik] + rho_k * s_ik

            if not self.problem.is_convex:
                #beta_z_dic[ik].append(np.concatenate((np.array([1/self.n_components * h_ik_sik]), 1/self.n_components * Aeq_ik_sik, 1/self.n_components * Aineq_ik_sik)))
                #x_dic[ik].append(s_ik.copy())
                #weights_dic[ik] = ((1-rho_k) * np.array(weights_dic[ik])).tolist()
                #weights_dic[ik].append(rho_k)

                res = insert_column(beta_z_dic[ik], 
                                    np.concatenate((np.array([1/self.n_components * h_ik_sik]), 1/self.n_components * Aeq_ik_sik, 1/self.n_components * Aineq_ik_sik)),
                                    index=index_counters[ik]-1,
                                    expand_size=1)
                if res is not None:
                    beta_z_dic[ik] = res.copy()

                #do the same with x_dic
                res = insert_column(x_dic[ik], 
                                    s_ik,
                                    index=index_counters[ik]-1,
                                    expand_size=1)
                if res is not None:
                    x_dic[ik] = res.copy()
                
                #do the same with weights_dic
                #do the same with x_dic
                weights_dic[ik] *= (1-rho_k)
                res = insert_column(weights_dic[ik], 
                                    rho_k,
                                    index=index_counters[ik]-1,
                                    expand_size=1)
                if res is not None:
                    weights_dic[ik] = res.copy()
            

            if k%freq_compute_cost == 0 or k== max_iter-1:
                history["iteration"].append(k)
                history['nb_oracle_calls'].append(nb_oracle_calls)
                infeasibility = np.sqrt(np.linalg.norm(z_eq_k - self.b_eq)**2 + np.linalg.norm(np.clip(z_ineq_k - self.b_ineq, 0, None))**2)
                history['infeasibility'].append(infeasibility)
                history['primal_value'].append(beta_k)
                gap_k = max(beta_k - self.d_star, 0)
                if self.huber_mu is None:
                    fw_objective_value = 0.5 * gap_k**2 + 0.5 * infeasibility**2
                else:
                    fw_objective_value = huber(gap_k, self.huber_mu) + huber(infeasibility, self.huber_mu)
                history['fw_objective_value'].append(fw_objective_value)
                print(f"At iteration {k}, primal value = {beta_k}, infeasibility = {infeasibility}, rho_k = {rho_k}, numerator = {numerator}, denominator = {denominator}, fw_objective_value = {fw_objective_value}")
        
        #put y_dic and weights as arrays
        #if not self.problem.is_convex:
        #    for i in range(self.n_components):
        #        beta_z_dic[i] = np.array(beta_z_dic[i]).T
        #        x_dic[i] = np.array(x_dic[i]).T
        #        weights_dic[i] = np.array(weights_dic[i])

        #output is concatenation of cost_k and infeasibility_k
        w_K = np.concatenate((np.array([beta_k]), z_eq_k, z_ineq_k))
        return history, X_k, w_K, beta_z_dic, x_dic, weights_dic