import time
import numpy as np
import scipy
import scipy.optimize
import scipy.stats
import polytope
import matplotlib
import matplotlib.pyplot as plt
from mosek.fusion import *

from terminal_const_cs_solver import CSSolver


def precursor_autonomous(X, A, r):
    P = polytope.Polytope(X.A @ A, X.b - (X.A @ r).flatten())
    return P


def precursor_robust_autonomous(X, A_ext, r_ext):
    P = X.copy()
    for A_l, r_l in zip(A_ext, r_ext):
        P_l = polytope.Polytope(X.A @ A_l, X.b - (X.A @ r_l).flatten())
        P = polytope.intersect(P, P_l)
    P = polytope.reduce(P)
    return P


def precursor_control(X, U, A, B, r):
    P_A = np.block([[X.A @ A, X.A @ B], [np.zeros((U.A.shape[0], A.shape[1])), U.A]])
    P_b = np.hstack((X.b - (X.A @ r).flatten(), U.b))
    P = polytope.Polytope(P_A, P_b)
    P_x = P.project(np.arange(X.dim)+1)
    P_x = polytope.reduce(P_x)
    return P_x


def precursor_robust_control(X, U, A_ext, B_ext, r_ext):
    for A_l, B_l, r_l in zip(A_ext, B_ext, r_ext):
        P_A = np.block([[X.A @ A_l, X.A @ B_l], [np.zeros((U.A.shape[0], A_l.shape[1])), U.A]])
        P_b = np.hstack((X.b - (X.A @ r_l).flatten(), U.b))
        P_l = polytope.Polytope(P_A, P_b)
        try:
            P = polytope.intersect(P_l, P)
        except UnboundLocalError:
            P = P_l.copy()
    t0 = time.time()
    P_x = P.project(np.arange(X.dim)+1)
    P_x = polytope.reduce(P_x)
    print(time.time() - t0)
    return P_x


def maximal_invariant_set(A, r, X, max_iters=100):
    Omega = X.copy()
    for kk in range(max_iters):
        Omega_new = polytope.intersect(precursor_autonomous(Omega, A, r), Omega)
        Omega_new = polytope.reduce(Omega_new)
        if Omega_new == Omega:
            break
        Omega = Omega_new.copy()
    print(kk)
    return Omega_new


def maximal_robust_invariant_set(A_ext, r_ext, X, max_iters=100):
    Omega = X.copy()
    for kk in range(max_iters):
        Omega_new = polytope.intersect(precursor_robust_autonomous(Omega, A_ext, r_ext), Omega)
        Omega_new = polytope.reduce(Omega_new)
        if Omega_new == Omega:
            break
        Omega = Omega_new.copy()
    print(kk)
    return Omega_new


def maximal_control_invariant_set(A, B, r, X, U, max_iters=35):
    Omega = X.copy()
    for kk in range(max_iters):
        Omega_new = polytope.intersect(precursor_control(Omega, U, A, B, r), Omega)
        Omega_new = polytope.reduce(Omega_new)
        if Omega_new == Omega:
            break
        Omega = Omega_new.copy()
        print(kk)
    return Omega_new


def maximal_robust_control_invariant_set(A_ext, B_ext, r_ext, X, U, max_iters=35):
    Omega = X.copy()
    for kk in range(max_iters):
        prec = precursor_robust_control(Omega, U, A_ext, B_ext, r_ext)
        Omega_new = polytope.intersect(prec, Omega)
        Omega_new = polytope.reduce(Omega_new)
        if Omega_new == Omega:
            break
        Omega = Omega_new.copy()
        print(kk)
    return Omega_new


def maximal_controllable_set(A, B, r, X, U, C, max_iters=100):
    K = C.copy()
    for kk in range(max_iters):
        K_new = polytope.intersect(precursor_control(K, U, A, B, r), X)
        K_new = polytope.reduce(K_new)
        if K_new == K:
            break
        K = K_new.copy()
    print(kk)
    return K_new


def construct_convex_hull(A_lim, B_lim, D_lim, r_lim):
    A_ext = []
    B_ext = []
    D_ext = []
    r_ext = []
    for A_l in A_lim:
        for B_l in B_lim:
            for D_l in D_lim:
                for r_l in r_lim:
                    A_ext.append(A_l)
                    B_ext.append(B_l)
                    D_ext.append(D_l)
                    r_ext.append(r_l)
    return A_ext, B_ext, D_ext, r_ext


def test_invariant_set_computations(A, B, r, X, U):
    plt.figure()
    ax = plt.gca()
    X.plot(ax)
    O_inf = maximal_invariant_set(A, r, X)
    print(O_inf)
    O_inf.plot(ax)
    plt.xlim(-2, 2)
    plt.ylim(-2, 2)

    plt.figure()
    ax = plt.gca()
    X.plot(ax)
    C_inf = maximal_control_invariant_set(A, B, r, X, U)
    print(C_inf)
    C_inf.plot(ax)
    plt.xlim(-2, 2)
    plt.ylim(-2, 2)

    # plt.figure()
    # ax = plt.gca()
    # X.plot(ax)
    K_inf = maximal_controllable_set(A, B, r, X, U, C_inf)
    print(K_inf)
    K_inf.plot(ax)
    plt.xlim(-2, 2)
    plt.ylim(-2, 2)
    plt.show()


def form_long_matrices_LTV(A, B, d, D):
    N = A.shape[2]
    n = A.shape[1]
    m = B.shape[1]
    l = D.shape[1]

    AA = np.zeros((n * N, n))
    BB = np.zeros((n * N, m * N))
    DD = np.zeros((n * N, l * N))
    dd = np.zeros((n * N, 1))
    AA_i_row = np.eye(n)
    dd_i_row = np.zeros((n, 1))
    for ii in np.arange(0, N):
        AA_i_row = np.dot(A[:, :, ii], AA_i_row)
        AA[ii*n:(ii+1) * n, :] = AA_i_row

        B_i_row = B[:, :, ii]
        D_i_row = D[:, :, ii]
        for jj in np.arange(ii-1, -1, -1):
            B_i_cell = np.dot(A[:, :, ii], BB[(ii-1)*n:ii*n, jj*m:(jj+1)*m])
            B_i_row = np.hstack((B_i_cell, B_i_row))
            D_i_cell = np.dot(A[:, :, ii], DD[(ii-1)*n:ii*n, jj*l:(jj+1)*l])
            D_i_row = np.hstack((D_i_cell, D_i_row))
        BB[ii*n:(ii+1)*n, :(ii+1)*m] = B_i_row
        DD[ii*n:(ii+1)*n, :(ii+1)*l] = D_i_row

        dd_i_row = np.dot(A[:, :, ii], dd_i_row) + d[:, :, ii]
        dd[ii*n:(ii+1)*n, :] = dd_i_row

    AA = np.vstack((np.eye(n), AA))
    BB = np.vstack((np.zeros((n, m * N)), BB))
    DD = np.vstack((np.zeros((n, l * N)), DD))
    dd = np.vstack((np.zeros((n, 1)), dd))

    return AA, BB, dd, DD


def make_lifted_system(A, B, D, r, L, N):
    if A.ndim < 3:
        AA = np.repeat(A[..., None], N, axis=2)
    else:
        AA = A.copy()
    if B.ndim < 3:
        BB = np.repeat(B[..., None], N, axis=2)
    else:
        BB = B.copy()
    if D.ndim < 3:
        DD = np.repeat(D[..., None], N, axis=2)
    else:
        DD = D.copy()
    if r.ndim < 3:
        rr = np.repeat(r[..., None], N, axis=2)
    else:
        rr = r.copy()
    AA, BB, rr, DD = form_long_matrices_LTV(AA, BB, rr, DD)
    # L = np.repeat(L[..., None], N, axis=2)
    n = A.shape[1]
    m = B.shape[1]
    LL = np.zeros((m * N, n * (N + 1)))
    for kk in range(N):
        LL[kk * m:(kk+1) * m, kk * n:(kk+1) * n] = L
    return AA, BB, DD, rr, LL


def get_K_from_L(L, B):
    I = np.eye(B.shape[0])
    K = L @ np.linalg.inv(I - B @ L)
    return K


def compute_terminal_covariance(A, B, D, L):
    coeff = (A + B @ L)
    offset = D @ D.T
    Sigma_f = scipy.linalg.solve_discrete_lyapunov(coeff, offset)
    return Sigma_f


def semidefinite_constraint(M, A, Z):
    n_1, m_1 = A.getShape()
    try:
        n_2, m_2 = Z.getShape()
    except AttributeError:
        n_2, m_2 = Expr.constTerm(Z).getShape()
    X = M.variable(Domain.inPSDCone(n_1 + n_2))
    M.constraint(Expr.sub(A, X.slice([0, n_1], [n_1, n_1 + m_1])), Domain.equalsTo(0))
    M.constraint(Expr.sub(Z, X.slice([n_1, n_1], [n_1 + n_2, n_1 + m_2])), Domain.equalsTo(0))
    epigraph = M.variable([n_1, n_1])
    M.constraint(Expr.sub(epigraph, X.slice([0, 0], [n_1, n_1])), Domain.equalsTo(0))
    return epigraph


def compute_robust_terminal_covariance(A_ext, B_ext, D_ext):
    M = Model()
    n_x = A_ext[0].shape[1]
    n_u = B_ext[0].shape[1]
    n_w = D_ext[0].shape[1]
    Z = M.variable([n_u, n_x])
    Sigma = M.variable([n_x, n_x])
    M.objective(ObjectiveSense.Minimize, Expr.sum(Expr.mulDiag(np.eye(n_x), Sigma)))
    for A_l, B_l, D_l in zip(A_ext, B_ext, D_ext):
        X_l = M.variable(Domain.inPSDCone(n_x + n_x))
        M.constraint(Expr.sub(Expr.add(Expr.mul(A_l, Sigma), Expr.mul(B_l, Z)), X_l.slice([0, n_x], [n_x, n_x + n_x])), Domain.equalsTo(0))
        M.constraint(Expr.sub(Sigma, X_l.slice([n_x, n_x], [n_x + n_x, n_x + n_x])), Domain.equalsTo(0))
        M.constraint(Expr.sub(Expr.sub(Sigma, D_l @ D_l.T), X_l.slice([0, 0], [n_x, n_x])), Domain.equalsTo(0))
    M.solve()
    Sigma_f = Sigma.level()
    Sigma_f = Sigma_f.reshape((n_x, n_x))
    Z_opt = Z.level()
    Z_opt = Z_opt.reshape((n_u, n_x))
    L = Z_opt @ np.linalg.inv(Sigma_f)

    for A_l, B_l, D_l in zip(A_ext, B_ext, D_ext):
        eig_vals, _ = np.linalg.eig(A_l + B_l @ L)
        assert (np.abs(eig_vals) < 1).all()
    return Sigma_f, L


def compute_terminal_set(A, B, r, X, U, L, Sigma_f, p_x, p_u, max_iters=35):
    b = X.b.copy()
    for ii in range(len(b)):
        a = X.A[ii, :]
        b_i = X.b[ii] - np.sqrt(a.reshape((1, -1)) @ Sigma_f @ a.reshape((-1, 1))) * scipy.stats.norm.ppf(1 - p_x)
        b[ii] = b_i[0, 0]
    X_safe = polytope.Polytope(X.A, b)

    b = U.b.copy()
    for ii in range(len(b)):
        a = U.A[ii, :]
        b_i = U.b[ii] - np.sqrt(a.reshape((1, -1)) @ L @ Sigma_f @ L.T @ a.reshape((-1, 1))) * scipy.stats.norm.ppf(1 - p_u)
        b[ii] = b_i[0, 0]
    U_safe = polytope.Polytope(U.A, b)

    X_f = maximal_control_invariant_set(A, B, r, X_safe, U_safe, max_iters=max_iters)
    return X_f, X_safe


def compute_robust_terminal_set(A_ext, B_ext, r_ext, X, U, L, Sigma_f, p_x, p_u, max_iters=35):
    b = X.b.copy()
    for ii in range(len(b)):
        a = X.A[ii, :]
        b_i = X.b[ii] - np.sqrt(a.reshape((1, -1)) @ Sigma_f @ a.reshape((-1, 1))) * scipy.stats.norm.ppf(1 - p_x)
        b[ii] = b_i[0, 0]
    X_safe = polytope.Polytope(X.A, b)

    b = U.b.copy()
    for ii in range(len(b)):
        a = U.A[ii, :]
        b_i = U.b[ii] - np.sqrt(a.reshape((1, -1)) @ L @ Sigma_f @ L.T @ a.reshape((-1, 1))) * scipy.stats.norm.ppf(1 - p_u)
        b[ii] = b_i[0, 0]
    U_safe = polytope.Polytope(U.A, b)

    print('X_safe and U_safe computed')

    X_f = maximal_robust_control_invariant_set(A_ext, B_ext, r_ext, X_safe, U_safe, max_iters=max_iters)
    return X_f, X_safe


def main():
    """1D Double Integrator"""
    dt = 0.1
    A = np.array([[1, 0],
                  [dt, 1]])
    B = np.array([[dt],
                  [0]])
    n = A.shape[1]
    m = B.shape[1]
    D = 0.2 * dt * np.array([[1, 0],
                             [0, 0.5]])
    r = np.array([[dt * 0.03],
                  [0.0]])
    Q_lqr = 10 * np.eye(2)
    R_lqr = 0.1 * np.eye(1)
    P = scipy.linalg.solve_discrete_are(A, B, Q_lqr, R_lqr)
    L_lqr = -1 * scipy.linalg.inv(B.T @ P @ B + R_lqr) @ B.T @ P @ A
    A_cl = A + B @ L_lqr
    eig_vals, _ = np.linalg.eig(A_cl)
    assert (np.abs(eig_vals) < 1).all()

    X_x = np.array([[1, 0],
                    [0, 1],
                    [-1, 0],
                    [0, -1]])
    X_c = np.array([[1],
                    [-0.2],
                    [1],
                    [1]])
    X = polytope.Polytope(X_x, X_c.flatten())

    U_A = np.array([[1],
                    [-1]])
    U_b = np.array([[10],
                    [10]])
    U = polytope.Polytope(U_A, U_b.flatten())

    N = 15

    test_feedback_equivalence(A, B, D, r, L_lqr, N)

    # test_CSSMPC_solution(A, B, D, L, X, U, N, CS)

    mu_0 = np.array([[0.5],
                     [-0.5]])
    Sigma_0 = 0.00001 * np.eye(2)
    Q = 0.1 * np.array([[0.01, 0],
                        [0.0, 10000.0]])
    R = 0.01 * np.eye(1)
    x_g = np.array([[0.0],
                    [0.0]])
    Q_bar = np.kron(Q, np.eye(N + 1))
    R_bar = np.kron(R, np.eye(N))
    X_g = np.repeat(x_g, N + 1)
    num_steps = 60
    num_trials = 2
    Bs = np.repeat(B[..., None], N, axis=2)
    Ds = np.repeat(D[..., None], N, axis=2)
    rs = np.repeat(r[..., None], N, axis=2)
    gamma_B = np.linspace(1.5, 0.1, num_steps + N)
    gamma_D = np.linspace(2.0, 1.0, num_steps + N)
    gamma_r = np.linspace(0, num_steps + N, num_steps + N)
    gamma_r = np.sin(gamma_r * 6 * np.pi / num_steps)
    for ii in range(N):
        Bs[:, :, ii] = B / gamma_B[ii]
        Ds[:, :, ii] = D / gamma_D[ii]
        rs[:, :, ii] = r * gamma_r[ii]
    B_min = B / np.max(gamma_B)
    B_max = B / np.min(gamma_B)
    B_mean = B / np.mean(gamma_B)
    D_min = D / np.max(gamma_D)
    D_max = D / np.min(gamma_D)
    D_mean = D / np.mean(gamma_D)
    r_min = r * np.min(gamma_r)
    r_max = r * np.max(gamma_r)
    r_mean = r * np.mean(gamma_r)
    A_ext, B_ext, D_ext, r_ext = construct_convex_hull([A], [B_min, B_max], [D_min, D_max], [r_min, r_max])
    Sigma_f_robust, L_tilde = compute_robust_terminal_covariance(A_ext, B_ext, D_ext)
    print("computed Sigma_f")
    X_f_robust, _ = compute_robust_terminal_set(A_ext, B_ext, r_ext, X, U, L_tilde, Sigma_f_robust, 0.025, 0.05, max_iters=10)
    print("computed X_f")

    plt.figure()
    ax = plt.gca()
    X.plot(ax, color='blue')
    P = scipy.linalg.solve_discrete_are(A, B_mean, Q_lqr, R_lqr)
    L_nominal = -1 * scipy.linalg.inv(B_mean.T @ P @ B_mean + R_lqr) @ B_mean.T @ P @ A
    Sigma_f_nominal = compute_terminal_covariance(A, B_mean, D_mean, L_nominal)
    print("computed Sigma_f_nom")
    X_f_nominal, X_safe = compute_terminal_set(A, B_mean, r_mean, X, U, L_nominal, Sigma_f_nominal, 0.025, 0.05, max_iters=10)
    print("computed X_f_nom")
    X_safe.plot(ax, color='violet')
    X_f_nominal.plot(ax, color='chartreuse')
    X_f_robust.plot(ax, color="cyan")

    CS_robust = CSSolver(A.shape[1], B.shape[1], D.shape[1], N, X, U, 0.025, 0.05, X_f_robust, Sigma_f_robust, k_form=0)
    print('Robust Solver Set up')
    CS_nominal = CSSolver(A.shape[1], B.shape[1], D.shape[1], N, X, U, 0.025, 0.05, X_f_nominal, Sigma_f_nominal, k_form=0)
    print('Nominal Solver Set up')
    CS_none = CSSolver(A.shape[1], B.shape[1], D.shape[1], N, X, U, 0.025, 0.05, X, np.eye(2), k_form=0)
    print('None Solver Set up')
    methods = [(CS_robust, 'orange'), (CS_nominal, 'darkgreen'), (CS_none, 'indigo')]
    for CS, color in methods:
        print('######################################################')
        for jj in range(num_trials):
            print(jj)
            xs = np.zeros((n, num_steps + 1))
            x_0 = np.random.multivariate_normal(mu_0.flatten(), Sigma_0)
            xs[:, 0] = x_0
            mu_ol = mu_0.copy()
            sigma_ol = Sigma_0.copy()
            for kk in range(num_steps):
                for ii in range(N):
                    Bs[:, :, ii] = B / gamma_B[ii + kk]
                    Ds[:, :, ii] = D / gamma_D[ii + kk]
                    rs[:, :, ii] = r * gamma_r[ii + kk]
                B_k = Bs[:, :, 0]
                D_k = Ds[:, :, 0]
                r_k = rs[:, :, 0]
                AA, BB, DD, rr, _ = make_lifted_system(A, Bs, Ds, rs, L_lqr, N)
                try:
                    mu_k = xs[:, kk:kk + 1]
                    Sigma_k = 0.000001 * np.eye(n)
                    CS.populate_params(AA, BB, rr, DD, mu_k, Sigma_k, Q_bar, R_bar, X_g)
                    V, K = CS.solve()
                except SolutionError:
                    print("Falling back on open-loop: {}".format(kk))
                    mu_k = mu_ol
                    Sigma_k = sigma_ol
                    CS.populate_params(AA, BB, rr, DD, mu_k, Sigma_k, Q_bar, R_bar, X_g)
                    try:
                        V, K = CS.solve()
                    except SolutionError:
                        print('!!!!!!!!!!!!!!!!!!!!!!!!!!INFEASIBILITY!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!')
                        break
                V = V.reshape((-1, 1))
                K = K.reshape((m * N, n * (N + 1)))

                v_k = V[0:m, :]
                K_k = K[:m, :n]
                u_k = v_k + K_k @ (xs[:, kk:kk + 1] - mu_ol)
                mu_ol = A @ mu_k + B_k @ v_k + r_k
                sigma_ol = (A + B_k @ K_k) @ Sigma_k @ (A + B_k @ K_k).T + D_k @ D_k.T

                w = np.random.multivariate_normal(np.zeros((n)), np.eye(n)).reshape((n, 1))
                xs[:, kk + 1:kk + 2] = A @ xs[:, kk:kk + 1] + B_k @ u_k + D_k @ w + r_k

            xs_truncated = xs[:, xs[1, :] != 0]
            plt.plot(xs_truncated[0, :], xs_truncated[1, :], '-o', color=color, alpha=0.2)
            if xs_truncated.shape[1] < num_steps:
                plt.plot(xs_truncated[0, -1], xs_truncated[1, -1], 'X', markersize=25, color=color, alpha=0.5)

    plt.plot(mu_0[0, 0], mu_0[1, 0], 'P', markersize=30, linewidth=10, color='black')
    plt.plot(x_g[0, 0], x_g[1, 0], '*', markersize=30, color='black')
    plt.legend(handles=[matplotlib.patches.Rectangle((0, 0), 2, 1, color='cyan', label='$\mathcal{X}_{f}^{\mu}$'),
                             matplotlib.patches.Rectangle((0, 0), 2, 1, color='chartreuse',
                                                          label='$\mathcal{X}_{f, \mathrm{nom}}^{\mu}$'),
                             matplotlib.patches.Rectangle((0, 0), 2, 1, color='violet',
                                                          label='$\mathcal{X}_{\mathrm{safe}}$'),
                             matplotlib.patches.Rectangle((0, 0), 2, 1, color='blue', label=r'$\mathcal{X}$'),
                             matplotlib.lines.Line2D([0], [0], marker='o', color='orange',
                                                     label='CS-SMPC: $\mathcal{X}_{f}^{\mu}$, $\Sigma_{f}$'),
                             matplotlib.lines.Line2D([0], [0], marker='o', color='darkgreen',
                                                     label='CS-SMPC: $\mathcal{X}_{f, \mathrm{nom}}^{\mu}$, $\Sigma_{f, \mathrm{nom}}$'),
                             matplotlib.lines.Line2D([0], [0], marker='o', color='indigo',
                                                     label='CS-SMPC: No terminal'),
                             (matplotlib.lines.Line2D([0], [0], marker='X', color='orange', linestyle='', markersize=15,
                                                      label='Infeasibility Point'),
                              matplotlib.lines.Line2D([0], [0], marker='X', color='darkgreen', linestyle='',
                                                      markersize=15, label='Infeasibility Point'),
                              matplotlib.lines.Line2D([0], [0], marker='X', color='indigo', linestyle='', markersize=15,
                                                      label='Infeasibility Point'),),
                             matplotlib.lines.Line2D([0], [0], marker='P', color='black', linestyle='', markersize=15,
                                                     label='$\mu_0$'),
                             matplotlib.lines.Line2D([0], [0], marker='*', color='black', linestyle='', markersize=15,
                                                     label='$x_g$')
                             ],
                    labels=['$\mathcal{X}_{f}^{\mu}$',
                            '$\mathcal{X}_{f, \mathrm{nom}}^{\mu}$',
                            '$\mathcal{X}_{\mathrm{safe}}$',
                            '$\mathcal{X}$',
                            'CS-SMPC: $\mathcal{X}_{f}^{\mu}$, $\Sigma_{f}$',
                            'CS-SMPC: $\mathcal{X}_{f, \mathrm{nom}}^{\mu}$, $\Sigma_{f, \mathrm{nom}}$',
                            'CS-SMPC: No terminal',
                            'Infeasibility Point',
                            '$\mu_0$',
                            '$x_g$'],
                    handler_map={tuple: matplotlib.legend_handler.HandlerTuple(ndivide=None)},
                    loc='lower right')
    plt.xlabel('velocity')
    plt.ylabel('position')
    plt.xlim(-1.2, 1.2)
    plt.ylim(-1.2, 1.2)

    plt.figure()
    ax = plt.gca()
    plot_gaussian(ax, np.zeros((n, 1)), Sigma_f_robust, color='darkorange', alpha=0.5)
    plot_gaussian(ax, np.zeros((n, 1)), Sigma_f_nominal, color='green', alpha=0.5)
    plot_gaussian(ax, np.zeros((n, 1)), D_max @ D_max.T, color='blue', alpha=0.5)
    plot_gaussian(ax, np.zeros((n, 1)), Sigma_0, color='black', alpha=0.5)
    plt.legend(handles=[matplotlib.patches.Ellipse([0, 0], 0.01, 0.01, color='darkorange', alpha=0.5, label='$\Sigma_{f}$'),
                        matplotlib.patches.Ellipse([0, 0], 0.01, 0.01, color='green', alpha=0.5,
                                                   label='$\Sigma_{f, \mathrm{nom}}$'),
                        matplotlib.patches.Ellipse([0, 0], 0.01, 0.01, color='blue', alpha=0.5,
                                                   label='$D D^\\top$'),
                        matplotlib.patches.Ellipse([0, 0], 0.01, 0.01, color='black', alpha=0.5,
                                                   label='$\Sigma_0$'),
                ], loc='lower right')

    ax.set_yscale('linear')
    plt.xlim(-0.22, 0.22)
    plt.ylim(-0.22, 0.22)
    plt.xlabel('velocity')
    plt.ylabel('position')

    plt.show()


def test_feedback_equivalence(A, B, D, r, L, N):
    mu_0 = np.zeros((2, 1))
    AA, BB, DD, rr, LL = make_lifted_system(A, B, D, r, L, N)
    W = np.random.randn(2 * N, 1)
    X_sf = np.linalg.inv(np.eye(2 * (N + 1)) - BB @ LL) @ (AA @ mu_0 + DD @ W)

    KK = get_K_from_L(LL, BB)
    X_af = (np.eye(BB.shape[0]) + BB @ KK) @ (AA @ mu_0 + DD @ W)
    assert np.allclose(X_sf, X_af)


def test_CSSMPC_solution(A, B, D, L, X, U, N, CS):
    Sigma_f = compute_terminal_covariance(A, B, D, L)
    X_f, X_safe = compute_terminal_set(A, B, X, U, L, Sigma_f, 0.025, 0.05)

    AA, BB, DD, rr, LL = make_lifted_system(A, B, D, r, L, N)
    n = A.shape[1]
    m = B.shape[1]

    plt.figure()
    ax = plt.gca()
    X.plot(ax, color='blue')
    X_safe.plot(ax, color='violet')
    X_f.plot(ax, color='chartreuse')
    plt.xlim(-1.2, 1.2)
    plt.ylim(-1.2, 1.2)

    mu_0 = np.array([[0.55],
                     [0.55]])
    Sigma_0 = 0.0001 * np.eye(2)
    Q = np.eye(2)
    R = 0.1 * np.eye(1)
    Q_bar = np.kron(Q, np.eye(N + 1))
    R_bar = np.kron(R, np.eye(N))
    x_g = np.array([[0.0],
                    [0.0]])
    X_g = np.repeat(x_g, N + 1)
    CS = CSSolver(A.shape[1], B.shape[1], D.shape[1], N, X, U, 0.025, 0.05, X_f, Sigma_f, k_form=0)
    CS.populate_params(AA, BB, np.zeros((AA.shape[0], 1)), DD, mu_0, Sigma_0, Q_bar, R_bar, X_g)
    V, K = CS.solve()
    V = V.reshape((-1, 1))
    K = K.reshape((m * N, n * (N + 1)))

    num_samples = 100
    x_0 = np.random.multivariate_normal(mu_0.flatten(), Sigma_0, num_samples)
    x_0 = x_0[..., np.newaxis]
    W = np.random.multivariate_normal(np.zeros(2 * N), np.eye(2 * N), num_samples)
    W = W[..., None]
    Y = AA @ (x_0 - mu_0) + DD @ W
    X_aug = AA @ x_0 + BB @ (V + K @ Y) + DD @ W
    X_bar = AA @ mu_0 + BB @ V
    x_bars = X_bar.reshape((n, N + 1), order='F')
    for ii in range(num_samples):
        xs = X_aug[ii, ...].reshape((n, N + 1), order='F')
        ax.plot(xs[0, :], xs[1, :], alpha=0.3)
    ax.plot(x_bars[0, :], x_bars[1, :], 'x')

    plt.legend([matplotlib.patches.Rectangle((0, 0), 2, 1, color='chartreuse'),
                matplotlib.patches.Rectangle((0, 0), 2, 1, color='blueviolet'),
                matplotlib.patches.Rectangle((0, 0), 2, 1, color='blue')],
               ('X_f', 'X_safe', 'X'))
    plt.xlabel('v')
    plt.ylabel('x')


def plot_gaussian(ax, mean, covariance, color, zorder=0, alpha=0.3):
    """Plots the mean and 2-std ellipse of a given Gaussian"""
    # plt.plot(mean[0], mean[1], color[0] + ".", zorder=zorder)

    if covariance.ndim == 1:
        covariance = np.diag(covariance)

    radius = np.sqrt(5.991)
    eigvals, eigvecs = np.linalg.eig(covariance)
    axis = np.sqrt(eigvals) * radius
    slope = eigvecs[1][0] / eigvecs[1][1]
    angle = 180.0 * np.arctan(slope) / np.pi

    ax.add_patch(matplotlib.patches.Ellipse(
        mean, 2 * axis[0], 2 * axis[1], angle=angle,
        fill=color, color=color, lw=2, zorder=zorder, alpha=alpha
    ))


if __name__ == '__main__':
    plt.rcParams.update({'font.size': 18, 'font.family': "serif"})
    plt.rcParams["font.serif"] = ["FreeSerif"]
    matplotlib.rcParams['mathtext.fontset'] = 'dejavuserif'
    # matplotlib.rcParams['mathtext.fontset'] = 'serif'
    # matplotlib.rcParams['mathtext.rm'] = 'FreeSerif'
    # matplotlib.rcParams['mathtext.it'] = 'FreeSerif:italic'
    # matplotlib.rcParams['mathtext.bf'] = 'FreeSerif:bold'
    np.random.seed(9291996)
    main()
