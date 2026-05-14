import numpy as np
import scipy
import time
from mosek.fusion import *


class CSSolver:
    def __init__(self, n, m, l, N, X, U, p_x, p_u, X_f, Sigma_f, k_form=0):
        try:
            M = Model()
            self.n = n
            self.m = m
            self.l = l
            self.N = N

            V = M.variable("V", [m*N, 1])
            k = None
            if k_form == 2:
                k = M.variable([m, n])
                k_rep = Expr.repeat(k, N, 0)
                k_rep2 = Expr.repeat(k_rep, N, 1)
                identity_k = np.kron(np.eye(N), np.ones((m, n)))
                K_dot = Matrix.sparse(identity_k)
                K = Expr.mulElm(K_dot, k_rep2)
            elif k_form == 1:
                pattern = []
                for ii in range(N):
                    for jj in range(m):
                        for ll in range(n):
                            row = ii*m + jj
                            col = ii*n + ll
                            pattern.append([row, col])
                K = M.variable([m*N, n*(N + 1)], Domain.sparse(Domain.unbounded(), pattern))
            else:
                pattern = []
                for ii in range(m * N):
                    for jj in range(n * N):
                        if jj >= n * (ii + 1):
                            break
                        row = ii
                        col = jj
                        pattern.append([row, col])
                K = M.variable([m * N, n * (N+1)], Domain.sparse(Domain.unbounded(), pattern))

            pattern = []
            for ii in range(m*N):
                pattern.append([ii, ii])
            R_bar_half = M.parameter([m*N, m*N], pattern)
            pattern = []
            for ii in range(n * N):
                pattern.append([ii, ii])
            Q_bar_half = M.parameter([n*(N+1), n*(N+1)], pattern)
            Sigma_y_half = M.parameter([n*(N+1), n*(N+1)])
            pattern = []
            for ii in range(n * N):
                for jj in range(l * N):
                    row = ii
                    col = jj
                    pattern.append([row, col])
                    if jj >= l * (ii + 1):
                        break
            D = M.parameter([n*(N+1), l*N])
            pattern = []
            for ii in range(n * N):
                for jj in range(m * N):
                    row = ii
                    col = jj
                    pattern.append([row, col])
                    if jj >= m * (ii + 1):
                        break
            B = M.parameter([n*(N+1), m*N])
            d = M.parameter([n*(N+1), 1])
            A = M.parameter([n*(N+1), n])

            I = np.eye(n*(N+1))
            inv_prob_x = scipy.stats.norm.ppf(1 - p_x)
            inv_prob_u = scipy.stats.norm.ppf(1 - p_u)
            mu_0 = M.parameter([n, 1])
            x_g = M.parameter([n * (N+1), 1])

            state_mean_cost = M.variable()
            M.constraint(Expr.vstack(0.5, state_mean_cost, Expr.flatten(Expr.mul(Q_bar_half, Expr.sub(Expr.add([Expr.mul(A, mu_0.asExpr()), Expr.mul(B, V), d]), x_g)))), Domain.inRotatedQCone())
            control_mean_cost = M.variable()
            M.constraint(Expr.vstack(0.5, control_mean_cost, Expr.flatten(Expr.mul(R_bar_half, V))), Domain.inRotatedQCone())
            state_cov_cost = M.variable()
            M.constraint(Expr.vstack(0.5, state_cov_cost, Expr.flatten(Expr.mul(Expr.mul(Q_bar_half, Expr.add(I, Expr.mul(B, K))), Sigma_y_half))), Domain.inRotatedQCone())
            control_cov_cost = M.variable()
            M.constraint(Expr.vstack(0.5, control_cov_cost, Expr.flatten(Expr.mul(R_bar_half, Expr.mul(K, Sigma_y_half)))), Domain.inRotatedQCone())
            M.objective(ObjectiveSense.Minimize, Expr.add([state_mean_cost, control_mean_cost, state_cov_cost, control_cov_cost]))

            # terminal mean constraint
            n_half_spaces = X_f.A.shape[0]
            e_n = np.eye(n)
            E_N = Matrix.sparse(np.hstack((np.zeros((n, (N) * n)), e_n)))
            for ii in range(n_half_spaces):
                M.constraint(Expr.sub(Expr.flatten(Expr.mul(X_f.A[ii:ii+1, :], Expr.mul(E_N, Expr.add(Expr.add(Expr.mul(A, mu_0.asExpr()), Expr.mul(B, V)), d)))), X_f.b[ii]), Domain.lessThan(0))

            # terminal covariance constraint
            sigma_F_inv = np.linalg.inv(Sigma_f)
            Z = Expr.mul(E_N, Expr.mul(Expr.add(I, Expr.mul(B, K)), Sigma_y_half))
            X_sym = Expr.vstack(Expr.hstack(Expr.constTerm(sigma_F_inv), Z),
                                Expr.hstack(Expr.transpose(Z), Expr.constTerm(np.eye(n * (N+1)))))
            M.constraint(X_sym, Domain.inPSDCone())

            # state chance constraint
            n_half_spaces = X.A.shape[0]
            for jj in range(n_half_spaces):
                for ii in range(N):
                    alpha = X.A[jj, :].reshape((-1, 1))
                    beta = X.b[jj]
                    e_k = np.eye(n)
                    E_k = np.hstack((np.zeros((n, (ii) * n)), e_k, np.zeros((n, (N - ii) * n))))
                    mean_part = Expr.mul(alpha.T, Expr.mul(E_k, Expr.add(Expr.add(Expr.mul(A, mu_0.asExpr()), Expr.mul(B, V)), d)))
                    cov_part = M.variable()
                    M.constraint(Expr.vstack(cov_part, Expr.flatten(Expr.mul(Expr.mul(Expr.mul(Sigma_y_half, Expr.add(I, Expr.mul(B, K))), E_k.T), alpha))), Domain.inQCone())
                    M.constraint(Expr.sub(Expr.add(mean_part, Expr.mul(cov_part, inv_prob_x)), beta),
                                 Domain.lessThan(0))

            # control chance constraint
            n_half_spaces = U.A.shape[0]
            for jj in range(n_half_spaces):
                for ii in range(N):
                    alpha = U.A[jj, :].reshape((-1, 1))
                    beta = U.b[jj]
                    f_k = np.eye(m)
                    F_k = np.hstack((np.zeros((m, (ii) * m)), f_k, np.zeros((m, (N - ii - 1) * m))))
                    mean_part = Expr.mul(alpha.T, Expr.mul(F_k, V))
                    cov_part = M.variable()
                    M.constraint(Expr.vstack(cov_part, Expr.flatten(Expr.mul(Expr.mul(Expr.mul(Sigma_y_half, K.transpose()), F_k.T), alpha))),
                                 Domain.inQCone())
                    M.constraint(Expr.sub(Expr.add(mean_part, Expr.mul(cov_part, inv_prob_u)), beta),
                                 Domain.lessThan(0))

            self.M = M
            self.V = V
            self.k = k
            self.K = K
            self.R_bar_half = R_bar_half
            self.Q_bar_half = Q_bar_half
            self.Sigma_y_half = Sigma_y_half
            self.D = D
            self.B = B
            self.d = d
            self.A = A
            self.mu_0 = mu_0
            self.x_g = x_g
            self.k_form = k_form
        finally:
            pass
            # M.dispose()

    def populate_params(self, A, B, d, D, mu_0, sigma_0, Q_bar, R_bar, x_target):
        n = self.n
        m = self.m
        l = self.l
        N = self.N

        # try:
        #     self.Q_bar_half_B.setValue(np.dot(scipy.linalg.cholesky(Q_bar), B))
        # except np.linalg.LinAlgError:
        # self.Q_bar_half_B.setValue(np.dot(np.sqrt(Q_bar), B))
        self.Q_bar_half.setValue(np.sqrt(Q_bar))
        # try:
        #     self.R_bar_half.setValue(scipy.linalg.cholesky(R_bar))
        # except np.linalg.LinAlgError:
        self.R_bar_half.setValue(np.sqrt(R_bar))
        self.Sigma_y_half.setValue(np.linalg.cholesky(A @ sigma_0 @ A.T + D @ D.T))
        self.D.setValue(D)
        self.B.setValue(B)
        self.d.setValue(d)
        self.A.setValue(A)
        self.mu_0.setValue(mu_0)
        self.x_g.setValue(x_target)

    def solve(self):
        t0 = time.time()
        self.M.solve()
        print('convex opt time: ', (time.time() - t0))
        try:
            if self.k_form == 2:
                K_level = np.kron(np.eye(self.N), self.k.level().reshape((self.m, self.n)))
            else:
                K_level = self.K.level()
            levels = (self.V.level(), K_level)
            # print(levels)
            return levels
        except SolutionError as e:
            raise e
