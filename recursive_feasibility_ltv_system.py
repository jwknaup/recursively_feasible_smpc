import numpy as np
import scipy
import matplotlib
import matplotlib.pyplot as plt
import mosek.fusion
import polytope

import compute_terminal_constraints
import terminal_const_cs_solver


class Pose:
    # heading is in radians
    def __init__(self, x=0, y=0, heading=0, velocity=0, acceleration=0):
        self.x = x
        self.y = y
        self.heading = heading
        self.velocity = velocity  # dy/dx
        self.acceleration = acceleration  # d2y/dx2

    def __str__(self):
        return "x: " + str(self.x) + ", y: " + str(self.y) + ", heading: " + str(self.heading) + ", velocity: " + str(
            self.velocity) + ", acceleration: " + str(self.acceleration)


# Cubic Hermite Spline path
# https://www.rose-hulman.edu/~finn/CCLI/Notes/day09.pdf
class CubicHermiteSpline:

    def __init__(self, poses):
        self.spline = []

        self.ITERATION_CONSTANT = 100

        self.initFromPoses(poses)

        self.ss = np.linspace(0.0, self.getLengthToT(1.0), 100)
        self.curvatures = np.zeros_like(self.ss)
        tt = 0
        for ii in range(len(self.curvatures)):
            tt += 0.01
            self.curvatures[ii] = self.getCurvature(tt)

    def initFromPoses(self, poses):
        self.spline = []
        for i in range(len(poses) - 1):
            self.spline.append(self.createSpline(poses[i], poses[i + 1]))

    def createSpline(self, pose1, pose2):

        x0 = pose1.x
        x1 = pose2.x
        y0 = pose1.y
        y1 = pose2.y

        heading0 = pose1.heading
        heading1 = pose2.heading

        mag0 = pose1.velocity
        mag1 = pose2.velocity

        distance = np.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2)

        if mag0 == 0:
            mag0 = distance
        if mag1 == 0:
            mag1 = distance

        vx0 = mag0 * np.cos(heading0)
        vx1 = mag1 * np.cos(heading1)
        vy0 = mag0 * np.sin(heading0)
        vy1 = mag1 * np.sin(heading1)

        return [x0, x1, y0, y1, vx0, vx1, vy0, vy1]

    # t is a value between 0 and 1
    def getPosition(self, t):
        num_segments = len(self.spline) - 1 if len(self.spline) > 1 else 1
        t_in_segment = t * num_segments
        segment_index = int(t_in_segment)
        t = t_in_segment - segment_index

        x0, x1, y0, y1, vx0, vx1, vy0, vy1 = self.spline[segment_index]

        h0 = 1 - 3 * t * t + 2 * t * t * t
        h1 = t - 2 * t * t + t * t * t
        h2 = -t * t + t * t * t
        h3 = 3 * t * t - 2 * t * t * t

        x = h0 * x0 + h1 * vx0 + h2 * vx1 + h3 * x1
        y = h0 * y0 + h1 * vy0 + h2 * vy1 + h3 * y1

        return (x, y)

    def getVelocity(self, t):
        num_segments = len(self.spline) - 1 if len(self.spline) > 1 else 1
        t_in_segment = t * num_segments
        segment_index = int(t_in_segment)
        t = t_in_segment - segment_index

        x0, x1, y0, y1, vx0, vx1, vy0, vy1 = self.spline[segment_index]

        h0 = 6 * t * t - 6 * t
        h1 = 3 * t * t - 4 * t + 1
        h2 = 3 * t * t - 2 * t
        h3 = -6 * t * t + 6 * t

        vx = h0 * x0 + h1 * vx0 + h2 * vx1 + h3 * x1
        vy = h0 * y0 + h1 * vy0 + h2 * vy1 + h3 * y1

        return (vx, vy)

    def getAcceleration(self, t):
        num_segments = len(self.spline) - 1 if len(self.spline) > 1 else 1
        t_in_segment = t * num_segments
        segment_index = int(t_in_segment)
        t = t_in_segment - segment_index

        x0, x1, y0, y1, vx0, vx1, vy0, vy1 = self.spline[segment_index]

        h0 = 12 * t - 6
        h1 = 6 * t - 4
        h2 = 6 * t - 2
        h3 = -12 * t + 6

        ax = h0 * x0 + h1 * vx0 + h2 * vx1 + h3 * x1
        ay = h0 * y0 + h1 * vy0 + h2 * vy1 + h3 * y1

        return (ax, ay)

    def addPose(self, pose):

        spline = self.createSpline(self.spline[-1], pose)
        self.spline.append(spline)

        return spline

    def delPose(self, index):
        return self.spline.pop(index)

    def getGaussianCoefficients(self):
        return [[0.417959183673469, 0.0000000000000000],
                [0.381830050505119, 0.405845151377397],
                [0.381830050505119, -0.405845151377397],
                [0.279705391489277, -0.741531185599395],
                [0.279705391489277, 0.741531185599395],
                [0.12948496616887, -0.949107912342759],
                [0.12948496616887, 0.949107912342759]]

    def getCurvature(self, t):
        vx, vy = self.getVelocity(t)
        ax, ay = self.getAcceleration(t)

        return (vx * ay - vy * ax) / (vx ** 2 + vy ** 2) ** (3 / 2)

    def getCurvatureFromS(self, s):
        difs = np.abs(self.ss.reshape((-1, 1)) - s.reshape((1, -1)))
        idxs = np.argmin(difs, axis=0)
        curvatures = self.curvatures[idxs]
        return curvatures


    def closestPointOnCurve(self, otherPoint):

        min_distance = np.inf
        min_t = 0
        min_x = 0
        min_y = 0

        for i in range(self.ITERATION_CONSTANT):
            t = i / self.ITERATION_CONSTANT
            x, y = self.getPosition(t)
            distance = np.sqrt((x - otherPoint[0]) ** 2 + (y - otherPoint[1]) ** 2)
            if distance < min_distance:
                min_distance = distance
                min_t = t
                min_x = x
                min_y = y

        # print(min_t)

        return (min_t, min_distance, min_x, min_y)

    def getLengthToT(self, t):

        start = 0
        end = t

        half = (end - start) / 2.0
        avg = (start + end) / 2.0
        length = 0

        for coefficient in self.getGaussianCoefficients():
            vx, vy = self.getVelocity(avg + half * coefficient[1])
            mag = np.sqrt(vx ** 2 + vy ** 2)
            length += coefficient[0] * mag

        return length * half

    def getTFromLength(self, length):

        t = length / self.getLengthToT(1)

        for i in range(5):
            deriv = self.getVelocity(t)
            derivMag = np.sqrt(deriv[0] ** 2 + deriv[1] ** 2)

            if derivMag > 0:
                t -= (self.getLengthToT(t) - length) / derivMag
                t = np.min([np.max([t, 0]), 1])

        return t

    def getPoseAt(self, t):
        x, y = self.getPosition(t)
        vx, vy = self.getVelocity(t)
        ax, ay = self.getAcceleration(t)
        heading = np.arctan2(vy, vx)
        velocity = np.sqrt(vx ** 2 + vy ** 2)
        acceleration = np.sqrt(ax ** 2 + ay ** 2)

        return Pose(x, y, heading, velocity, acceleration)


class CurvilinearKinematicBicycleModel:

    # parameters: wheelbase
    def __init__(self, path, L, dt=0.1):
        self.n = 3
        self.m = 1
        self.dt = dt

        self.path = path

        self.L = L
        self.Lf = L/2
        self.Lr = L/2

    def get_cartesian_position(self, curvilinear_state):
        s = curvilinear_state[4, :]
        d = curvilinear_state[3, :]
        t = self.path.getTFromLength(s)
        pose = self.path.getPoseAt(t)

        dx, dy = self.path.getVelocity(t)
        tan_angle = np.arctan2(dy, dx)
        x = pose.x - d * np.sin(tan_angle)
        y = pose.y + d * np.cos(tan_angle)

        return x, y

    # step function but isolated from the system - uses a given state, control, and dt.
    def propagate(self, state, control):
        dt = 0.01
        copied_state = state.copy()
        copied_control = control.copy()

        delta = copied_state[0, :]
        vx = copied_state[1, :]
        e_psi = copied_state[2, :]
        e_y = copied_state[3, :]
        s = copied_state[4, :]
        delta_dot = copied_control[0, :]
        accel = copied_control[1, :]

        tt = 0
        while tt < self.dt:
            # t = self.path.getTFromLength(s)
            # rho = self.path.getCurvature(t)
            rho = self.path.getCurvatureFromS(s)

            e_psi_dot = vx * delta / (self.Lf + self.Lr) - rho * vx + delta_dot * self.Lr / (self.Lf + self.Lr)
            e_y_dot = vx * delta * self.Lr / (self.Lf + self.Lr) + vx * e_psi
            s_dot =  1 / (1 - e_y * rho) * (vx - vx * delta * e_psi * self.Lr / (self.Lf + self.Lr))

            delta += delta_dot * dt
            vx += accel * dt
            e_psi += e_psi_dot * dt
            e_y += e_y_dot * dt
            s += s_dot * dt

            tt += dt

        return np.vstack((delta, vx, e_psi, e_y, s))

    def my_propagate(self, state, control, rho):
        dt = 0.01
        copied_state = state.copy()
        copied_control = control.copy()

        vx = copied_state[0, :]
        delta = copied_state[1, :]
        e_psi = copied_state[2, :]
        e_y = copied_state[3, :]
        s = copied_state[4, :]
        delta_dot = copied_control[0, :]
        accel = 0 # copied_control[1, :]

        tt = 0
        while tt < self.dt:
            # t = self.path.getTFromLength(s)
            # rho = self.path.getCurvature(t)
            # rho = self.path.getCurvatureFromS(s)

            e_psi_dot = vx * delta / (self.Lf + self.Lr) - rho * vx + delta_dot * self.Lr / (self.Lf + self.Lr)
            e_y_dot = vx * delta * self.Lr / (self.Lf + self.Lr) + vx * e_psi
            s_dot =  1 / (1 - e_y * rho) * (vx - vx * delta * e_psi * self.Lr / (self.Lf + self.Lr))

            vy = vx * delta * self.Lr / self.L
            psi_dot = np.tan(delta) * vx / self.L
            e_psi_dot = psi_dot - rho * vx + delta_dot * self.Lr / self.L
            e_y_dot = vy * np.cos(e_psi) + vx * np.sin(e_psi)
            s_dot = 1 / (1 - e_y * rho) * (vx * np.cos(e_psi) - vy * np.sin(e_psi))

            delta += delta_dot * dt
            vx += accel * dt
            e_psi += e_psi_dot * dt
            e_y += e_y_dot * dt
            s += s_dot * dt

            tt += dt

        return np.vstack((vx, delta, e_psi, e_y, s))

    def linearize_dynamics(self, states, controls):
        nx = self.n
        nu = self.m
        nN = states.shape[1]
        delta_x = 0.001 * np.ones((nx))
        delta_u = 0.001 * np.ones((nu))
        delta_x_flat = np.tile(delta_x, (1, nN))
        delta_u_flat = np.tile(delta_u, (1, nN))
        delta_x_final = np.multiply(np.tile(np.eye(nx), (1, nN)), delta_x_flat)
        delta_u_final = np.multiply(np.tile(np.eye(nu), (1, nN)), delta_u_flat)
        xx = np.tile(states, (nx, 1)).reshape((nx, nx * nN), order='F')
        # print(delta_x_final, xx)
        ux = np.tile(controls, (nx, 1)).reshape((nu, nx * nN), order='F')
        x_plus = xx + delta_x_final
        # print(x_plus, ux)
        x_minus = xx - delta_x_final
        fx_plus = self.propagate(x_plus, ux)
        # print(fx_plus)
        fx_minus = self.propagate(x_minus, ux)
        A = (fx_plus - fx_minus) / (2 * delta_x_flat)

        xu = np.tile(states, (nu, 1)).reshape((nx, nu * nN), order='F')
        uu = np.tile(controls, (nu, 1)).reshape((nu, nu * nN), order='F')
        u_plus = uu + delta_u_final
        # print(xu)
        u_minus = uu - delta_u_final
        fu_plus = self.propagate(xu, u_plus)
        # print(fu_plus)
        fu_minus = self.propagate(xu, u_minus)
        B = (fu_plus - fu_minus) / (2 * delta_u_flat)

        state_row = np.zeros((nx * nN, nN))
        input_row = np.zeros((nu * nN, nN))
        for ii in range(nN):
            state_row[ii * nx:ii * nx + nx, ii] = states[:, ii]
            input_row[ii * nu:ii * nu + nu, ii] = controls[:, ii]
        d = self.propagate(states, controls) - np.dot(A, state_row) - np.dot(B, input_row)

        return A, B, d

    def linear_kinematic_bicycle(self, v_bar, psi_dot_ref_bar=None, rho=None):
        if psi_dot_ref_bar is None:
            try:
                assert rho is not None
            except AssertionError as e:
                raise(e, 'psi_dot_ref_bar or rho must be given')
            psi_dot_ref_bar = rho * v_bar
        A = np.array([[1, 0, 0],
                      [v_bar / self.L * self.dt, 1, 0],
                      [self.Lr / self.L * v_bar * self.dt, v_bar * self.dt, 1]])
        B = np.array([[self.dt],
                      [self.Lr / self.L * self.dt],
                      [0]])
        d = np.array([[0],
                      [-1 * psi_dot_ref_bar * self.dt],
                      [0]])
        return A, B, d


def construct_convex_hull(sys, X, U):
    m = U.dim
    n = X.dim
    x_min, x_max = X.bounding_box
    u_min, u_max = U.bounding_box
    x_ext = polytope.extreme(X)
    u_ext = polytope.extreme(U)
    XU = polytope.box2poly(np.vstack((np.hstack((u_min, u_max)), np.hstack((x_min, x_max)))))
    xu_ext = polytope.extreme(XU)
    u_ext = xu_ext[:, :m].T
    x_ext = xu_ext[:, m:].T
    A, B, r = sys.linearize_dynamics(x_ext, u_ext)
    A = A.reshape((n, n, -1), order='F')
    B = B.reshape((n, m, -1), order='F')
    r = r.reshape((n, 1, -1), order='F')
    A = list(np.moveaxis(A, -1, 0))
    B = list(np.moveaxis(B, -1, 0))
    r = list(np.moveaxis(r, -1, 0))
    return A, B, r


def main():
    dt = 0.1
    waypoints = [
        Pose(x=0, y=0, heading=0, velocity=20),
        Pose(x=10, y=10, heading=0, velocity=20),
        Pose(x=20, y=20, heading=0, velocity=20),
        Pose(x=30, y=30, heading=0, velocity=20)
    ]
    path = CubicHermiteSpline(waypoints)
    sys = CurvilinearKinematicBicycleModel(path, 4.8, dt)
    N = 4
    n = 3#sys.n
    m = 1#sys.m
    D = np.diag([0.0001, 0.0001, 0.0001, 0.0001, 0.0001])
    D = np.diag([0.01, 0.01, 0.01])
    eps = 0.000001

    v_range = [1.0, 20.0]
    # d = 4.8
    # d_f = d / 3
    # d_r = d - d_f
    # rho = 1/10.
    psi_dot_ref_bar_range = [-0.5, 0.5]
    A_ext = []
    B_ext = []
    r_ext = []
    for v_bar in v_range:
        for psi_dot_ref_bar in psi_dot_ref_bar_range:
            # psi_dot_ref_bar = rho * v_bar
            A, B, r = sys.linear_kinematic_bicycle(v_bar, psi_dot_ref_bar)
            A_ext.append(A)
            B_ext.append(B)
            r_ext.append(r)

    # X_A = np.vstack((np.eye(n), -1*np.eye(n)))
    # X_c = np.array([, 3, np.pi/6, 0.1, path.getLengthToT(0.9), np.pi/8, 1, np.pi/6, 2, 0]).reshape((-1, 1))
    x_range = np.array([[-0.2, 0.2],
                        [0.0, 3.0],
                        [-0.2, 0.2],
                        [0.0, 0.2],
                        [1.0, 10.1]])
    x_range = np.array([[-np.pi/4, np.pi/4],
                        [-np.pi/4, np.pi/4],
                        [-2.0, 2.0]])
    # X = polytope.Polytope(X_A, X_c.flatten())
    X = polytope.box2poly(x_range)

    U_A = np.vstack((np.eye(m), -1*np.eye(m)))
    U_b = np.array([1000, 1000, 1000, 1000]).reshape((-1, 1))
    U = polytope.Polytope(U_A, U_b.flatten())
    U = polytope.box2poly(np.array([-1, 1]).reshape((1, 2)))

    mu_0 = np.array([0.0, 0.45, -1.0]).reshape((-1, 1))
    Sigma_0 = eps * np.diag([0.0001, 0.0005, 0.005])
    Q = np.diag([1.0, 1.0, 1.0])
    R = np.diag([100.0])
    x_g = np.array([0.0, 0.0, 0.0]).reshape((-1, 1))
    Q_bar = np.kron(Q, np.eye(N + 1))
    R_bar = np.kron(R, np.eye(N))
    X_g = np.repeat(x_g, N + 1)
    num_steps = 50#80
    num_trials = 20#20
    v_profile = np.linspace(v_range[0], v_range[-1], num_steps+N)
    rho_profile = np.linspace(0, 1/20, num_steps+N)

    # A_ext, B_ext, r_ext = construct_convex_hull(sys, X, U)
    # nominal_state = np.array([0.1, 1.0, 0.1, 0.1, 2.0]).reshape((-1, 1))
    # nominal_control = np.array([0.1, 0.1]).reshape((-1, 1))
    # A_ext, B_ext, r_ext = sys.linearize_dynamics(nominal_state, nominal_control)
    D_ext = [D]*len(A_ext)
    Sigma_f_robust, L_tilde = compute_terminal_constraints.compute_robust_terminal_covariance(A_ext, B_ext, D_ext)
    print("computed Sigma_f")
    X_f_robust, X_safe = compute_terminal_constraints.compute_robust_terminal_set(A_ext, B_ext, r_ext, X, U, L_tilde, Sigma_f_robust, 0.025, 0.05, max_iters=9)
    print("computed X_f")

    fig_road, ax_road = plt.subplots()
    fig_error, ax_error = plt.subplots()
    Xe = polytope.projection(X, [2, 3])
    Xe.plot(ax_error, color='blue')
    A_mean = A_ext[0] # np.mean(np.asarray(A_ext), axis=0)
    B_mean = B_ext[0] # np.mean(np.asarray(B_ext), axis=0)
    r_mean = r_ext[0] # np.mean(np.asarray(r_ext), axis=0)
    A_mean, B_mean, r_mean = sys.linear_kinematic_bicycle(np.mean(v_range), np.mean(psi_dot_ref_bar_range))
    # P = scipy.linalg.solve_discrete_are(A_mean, B_mean, np.eye(3), R)
    # L_nominal = -1 * scipy.linalg.inv(B_mean.T @ P @ B_mean + R) @ B_mean.T @ P @ A_mean
    Sigma_f_nominal, L_nominal = compute_terminal_constraints.compute_robust_terminal_covariance([A_mean], [B_mean], [D])
    print("computed Sigma_f")
    X_f_nominal, _ = compute_terminal_constraints.compute_terminal_set(A_mean, B_mean, r_mean, X, U, L_nominal, Sigma_f_nominal, 0.025, 0.05, max_iters=10)
    print("computed X_f")
    Xe_safe = polytope.projection(X_safe, [2, 3])
    Xe_safe.plot(ax_error, color='violet')
    Xe_f_nominal = polytope.projection(X_f_nominal, [2, 3])
    Xe_f_nominal.plot(ax_error, color='chartreuse')
    Xe_f_robust = polytope.projection(X_f_robust, [2, 3])
    Xe_f_robust.plot(ax_error, color="cyan")

    CS_robust = terminal_const_cs_solver.CSSolver(A.shape[1], B.shape[1], D.shape[1], N, X, U, 0.025, 0.05, X_f_robust, Sigma_f_robust, k_form=0)
    CS_nominal = terminal_const_cs_solver.CSSolver(A.shape[1], B.shape[1], D.shape[1], N, X, U, 0.025, 0.05, X_f_nominal, Sigma_f_nominal, k_form=0)
    CS_none = terminal_const_cs_solver.CSSolver(A.shape[1], B.shape[1], D.shape[1], N, X, U, 0.025, 0.05, X, np.eye(sys.n), k_form=0)
    methods = [(CS_robust, 'orange'), (CS_none, 'indigo'), (CS_nominal, 'darkgreen'), (CS_robust, 'magenta'), (CS_robust, 'maroon'), ]
    # methods = [(CS_nominal, 'darkgreen')]
    infeasibilities = []
    costs = []
    sim_costs = np.zeros((len(methods), num_trials))
    for mm, (CS, color) in enumerate(methods):
        print('######################################################')
        infeas = 0
        cost = 0
        for jj in range(num_trials):
            print(jj)
            reinits = np.empty((n+2, 0))
            xs = np.zeros((n, num_steps + 1))
            xs_nl = np.zeros((n+2, num_steps + 1))
            x_0 = np.random.multivariate_normal(mu_0.flatten(), Sigma_0)
            xs[:, 0] = x_0
            xs_nl[:, 0] = np.hstack((v_profile[0], x_0, 0))
            mu_ol = mu_0.copy()
            sigma_ol = Sigma_0.copy()
            sim_cost = 0
            for kk in range(num_steps):
                As = np.zeros((sys.n, sys.n, N))
                Bs = np.zeros((sys.n, sys.m, N))
                Ds = np.zeros((sys.n, sys.n, N))
                rs = np.zeros((sys.n, 1, N))
                for ii in range(N):
                    As[:, :, ii], Bs[:, :, ii], rs[:, :, ii] = sys.linear_kinematic_bicycle(v_profile[ii+kk], rho=rho_profile[ii+kk])
                    Ds[:, :, ii] = D
                A_k = As[:, :, 0]
                B_k = Bs[:, :, 0]
                D_k = Ds[:, :, 0]
                r_k = rs[:, :, 0]
                AA, BB, DD, rr, _ = compute_terminal_constraints.make_lifted_system(A, Bs, Ds, rs, np.zeros((sys.m, sys.n)), N)
                try:
                    mu_k = xs[:, kk:kk + 1]
                    if color == 'maroon' or color == 'indigo' or color == 'darkgreen':
                        raise mosek.fusion.SolutionError
                    elif color == 'magenta' and mu_k not in X_f_robust:
                        raise mosek.fusion.SolutionError
                    Sigma_k = eps * np.eye(n)
                    CS.populate_params(AA, BB, rr, DD, mu_k, Sigma_k, Q_bar, R_bar, X_g)
                    V, K = CS.solve()
                    mu_ol = mu_k.copy()
                    sigma_ol = Sigma_k.copy()
                    reinits = np.hstack((reinits, xs_nl[:, kk:kk+1]))
                except mosek.fusion.SolutionError:
                    print("Falling back on open-loop: {}".format(kk))
                    mu_k = mu_ol.copy()
                    Sigma_k = sigma_ol.copy()
                    CS.populate_params(AA, BB, rr, DD, mu_k, Sigma_k, Q_bar, R_bar, X_g)
                    try:
                        V, K = CS.solve()
                    except mosek.fusion.SolutionError:
                        print('!!!!!!!!!!!!!!!!!!!!!!!!!!INFEASIBILITY!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!')
                        break
                V = V.reshape((-1, 1))
                K = K.reshape((m * N, n * (N + 1)))

                v_k = V[0:m, :]
                K_k = L_tilde #K[:m, :n]
                u_k = v_k + K_k @ (xs[:, kk:kk + 1] - mu_ol)
                mu_ol = A_k @ mu_k + B_k @ v_k + r_k
                sigma_ol = (A_k + B_k @ K_k) @ Sigma_k @ (A_k + B_k @ K_k).T + D_k @ D_k.T

                w = np.random.multivariate_normal(np.zeros((n)), np.eye(n)).reshape((n, 1))
                xs[:, kk + 1:kk + 2] = A_k @ xs[:, kk:kk + 1] + B_k @ u_k + D_k @ w + r_k
                xs_nl[:, kk + 1:kk + 2] = sys.my_propagate(xs_nl[:, kk:kk + 1], u_k, rho_profile[kk]) + np.vstack((0, D_k @ w, 0))
                xs_nl[0, kk + 1] = v_profile[kk + 1]
                xs_nl[1:-1, kk + 1] = xs[:, kk+1]
                # xs[:, kk+1] = xs_nl[1:-1, kk+1]
                cost += u_k.T @ R @ u_k + xs[:, kk:kk + 1].T @ Q @ xs[:, kk:kk + 1]
                sim_cost += u_k.T @ R @ u_k + xs[:, kk:kk + 1].T @ Q @ xs[:, kk:kk + 1]

            xs_truncated = xs_nl[:, xs_nl[2, :] != 0]
            if mm in [2, 4]:
                ax_error.plot(xs_truncated[2, :], xs_truncated[3, :], '-o', color=color, alpha=0.2)
            ax_road.plot(xs_truncated[-2, :], xs_truncated[-1, :], '-o', color=color, alpha=0.2)
            if mm in [2, 4]:
                ax_error.plot(reinits[2, :], reinits[3, :], '^', markersize=10, color=color, alpha=0.7)
            ax_road.plot(reinits[-2, :], reinits[-1, :], '^', markersize=10, color=color, alpha=0.7)
            if xs_truncated.shape[1] < num_steps:
                infeas += 1
                if mm in [2, 4]:
                    ax_error.plot(xs_truncated[2, -1], xs_truncated[3, -1], 'X', markersize=25, color=color, alpha=0.75)
                ax_road.plot(xs_truncated[-2, -1], xs_truncated[-1, -1], 'X', markersize=25, color=color, alpha=0.75)
            sim_costs[mm, jj] = sim_cost
        infeasibilities.append(infeas)
        costs.append(cost / num_trials)
        

    ax_error.plot(mu_0[1, 0], mu_0[2, 0], 'P', markersize=30, linewidth=10, color='black')
    # ax_error.plot(x_g[1, 0], x_g[2, 0], '*', markersize=30, color='black')
    ax_error.legend(handles=[matplotlib.patches.Rectangle((0, 0), 2, 1, color='cyan', label='$\mathcal{X}_{f}^{\mu}$'),
                matplotlib.patches.Rectangle((0, 0), 2, 1, color='chartreuse', label='$\mathcal{X}_{f, \mathrm{nom}}^{\mu}$'),
                matplotlib.patches.Rectangle((0, 0), 2, 1, color='violet', label='$\mathcal{X}_{\mathrm{safe}}$'),
                matplotlib.patches.Rectangle((0, 0), 2, 1, color='blue', label=r'$\mathcal{X}$'),
                # matplotlib.lines.Line2D([0], [0], marker='o', color='indigo', label='No terminal'),
                matplotlib.lines.Line2D([0], [0], marker='o', color='darkgreen', label='$\mathcal{X}_{f, \mathrm{nom}}^{\mu}$, $\Sigma_{f, \mathrm{nom}}$'),                
                matplotlib.lines.Line2D([0], [0], marker='o', color='maroon', label='$\mathcal{X}_{f}^{\mu}$, $\Sigma_{f}$'),
                # matplotlib.lines.Line2D([0], [0], marker='o', color='magenta', label='CS-SMPC: $\mathcal{X}_{f}^{\mu}$, $\Sigma_{f}$, Init: PRS'),
                # matplotlib.lines.Line2D([0], [0], marker='o', color='orange', label='CS-SMPC: $\mathcal{X}_{f}^{\mu}$, $\Sigma_{f}$, Init: (29)'),
                (#matplotlib.lines.Line2D([0], [0], marker='X', color='orange', linestyle='', markersize=15, label='Infeasibility Point'),
                 matplotlib.lines.Line2D([0], [0], marker='X', color='darkgreen', linestyle='', markersize=15, label='Infeasibility Point'),
                #  matplotlib.lines.Line2D([0], [0], marker='X', color='indigo', linestyle='', markersize=15, label='Infeasibility Point'),
                 ),
                # (matplotlib.lines.Line2D([0], [0], marker='o', color='orange', linestyle='', markersize=5, label='Open-loop Point'),
                #  matplotlib.lines.Line2D([0], [0], marker='o', color='darkgreen', linestyle='', markersize=5, label='Open-loop Point'),
                #  matplotlib.lines.Line2D([0], [0], marker='o', color='indigo', linestyle='', markersize=5, label='Open-loop Point'),),
                # (#matplotlib.lines.Line2D([0], [0], marker='^', color='orange', linestyle='', markersize=15, label='Reinitialization Point'),
                #  matplotlib.lines.Line2D([0], [0], marker='^', color='darkgreen', linestyle='', markersize=15, label='Reinitialization Point'),
                #  matplotlib.lines.Line2D([0], [0], marker='^', color='indigo', linestyle='', markersize=15, label='Reinitialization Point'),),
                matplotlib.lines.Line2D([0], [0], marker='P', color='black', linestyle='', markersize=15, label='$\mu_0$'),
                matplotlib.lines.Line2D([0], [0], marker='*', color='black', linestyle='', markersize=15, label='$x_g$')
                ],
                labels=['$\mathcal{X}_{f}^{\mu}$',
                        '$\mathcal{X}_{f, \mathrm{nom}}^{\mu}$',
                        '$\mathcal{X}_{\mathrm{safe}}$',
                        '$\mathcal{X}$',
                        # 'No terminal, (8)',
                        '$\mathcal{X}_{f, \mathrm{nom}}^{\mu}$, $\Sigma_{f, \mathrm{nom}}$, (8)',
                        '$\mathcal{X}_{f}^{\mu}$, $\Sigma_{f}$, (8)',
                        # 'CS-SMPC: $\mathcal{X}_{f}^{\mu}$, $\Sigma_{f}$, Init: PRS',
                        # 'CS-SMPC: $\mathcal{X}_{f}^{\mu}$, $\Sigma_{f}$, Init: (29)',
                        'Infeasibility Point',
                        # 'Open-loop Point',
                        # 'Reinitialization Point',
                        '$\mu_0$',
                        # '$x_g$'
                        ],
                handler_map={tuple: matplotlib.legend_handler.HandlerTuple(ndivide=None)},
                loc='lower right')
    ax_error.set_xlabel('$e_\psi$')
    ax_error.set_ylabel('$e_y$')
    ax_error.set_xlim(-1.2, 1.2)
    ax_error.set_ylim(-2.2, 2.2)
    ax_road.fill_betweenx([-10, 100], [-2, -2], [-10, -10], alpha=0.5, color='red')
    ax_road.fill_betweenx([-10, 100], [2, 2], [10, 10], alpha=0.5, color='red')
    ax_road.set_xlabel('$e_y$')
    ax_road.set_ylabel('$s$')
    ax_road.set_xlim(-3.0, 3.0)
    ax_road.set_ylim(-1.0, 55.0)
    ax_road.legend(handles=[matplotlib.patches.Rectangle((0, 0), 2, 1, color='red', label='$\mathcal{X}^{\complement}$'),
                matplotlib.lines.Line2D([0], [0], marker='o', color='indigo', label='CS-SMPC: No terminal'),
                matplotlib.lines.Line2D([0], [0], marker='o', color='darkgreen', label='CS-SMPC: $\mathcal{X}_{f, \mathrm{nom}}^{\mu}$, $\Sigma_{f, \mathrm{nom}}$'),
                matplotlib.lines.Line2D([0], [0], marker='o', color='maroon', label='No reinit'),
                matplotlib.lines.Line2D([0], [0], marker='o', color='magenta', label='PRS'),
                matplotlib.lines.Line2D([0], [0], marker='o', color='orange', label='CS-SMPC: $\mathcal{X}_{f}^{\mu}$, $\Sigma_{f}$'),
                (matplotlib.lines.Line2D([0], [0], marker='X', color='orange', linestyle='', markersize=15, label='Infeasibility Point'),
                 matplotlib.lines.Line2D([0], [0], marker='X', color='darkgreen', linestyle='', markersize=15, label='Infeasibility Point'),
                 matplotlib.lines.Line2D([0], [0], marker='X', color='indigo', linestyle='', markersize=15, label='Infeasibility Point'),),
                # (matplotlib.lines.Line2D([0], [0], marker='o', color='orange', linestyle='', markersize=5, label='Open-loop Point'),
                #  matplotlib.lines.Line2D([0], [0], marker='o', color='darkgreen', linestyle='', markersize=5, label='Open-loop Point'),
                #  matplotlib.lines.Line2D([0], [0], marker='o', color='indigo', linestyle='', markersize=5, label='Open-loop Point'),),
                (matplotlib.lines.Line2D([0], [0], marker='^', color='orange', linestyle='', markersize=15, label='Reinitialization Point'),
                 matplotlib.lines.Line2D([0], [0], marker='^', color='darkgreen', linestyle='', markersize=15, label='Reinitialization Point'),
                 matplotlib.lines.Line2D([0], [0], marker='^', color='indigo', linestyle='', markersize=15, label='Reinitialization Point'),),
                ],
                labels=['$\mathcal{X}^{\complement}$',
                        'No terminal, (8)',
                        '$\mathcal{X}_{f, \mathrm{nom}}^{\mu}$, $\Sigma_{f, \mathrm{nom}}$, (8)',
                        '$\mathcal{X}_{f}^{\mu}$, $\Sigma_{f}$, (8)',
                        '$\mathcal{X}_{f}^{\mu}$, $\Sigma_{f}$, PRS',
                        '$\mathcal{X}_{f}^{\mu}$, $\Sigma_{f}$, (29)',
                        'Infeasibility Point',
                        # 'Open-loop Point',
                        'Reinitialization Point',
                    ],
                   handler_map={tuple: matplotlib.legend_handler.HandlerTuple(ndivide=None)},
                   loc='upper right')
    print(infeasibilities)
    print(costs)
    print(sim_costs)
    print(np.mean(sim_costs, axis=1))
    print(np.std(sim_costs, axis=1))

    plt.figure()
    ax = plt.gca()
    compute_terminal_constraints.plot_gaussian(ax, np.zeros((2, 1)), Sigma_f_robust[-2:, -2:], color='darkorange', alpha=0.5)
    compute_terminal_constraints.plot_gaussian(ax, np.zeros((2, 1)), Sigma_0[-2:, -2:], color='black', alpha=0.5)
    compute_terminal_constraints.plot_gaussian(ax, np.zeros((2, 1)), Sigma_f_nominal[-2:, -2:], color='green', alpha=0.5)
    compute_terminal_constraints.plot_gaussian(ax, np.zeros((2, 1)), (D @ D.T)[-2:, -2:], color='blue', alpha=0.5)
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
    plt.xlabel('$e_{\psi}$')
    plt.ylabel('$e_y$')

    plt.show()


if __name__ == '__main__':
    plt.rcParams.update({'font.size': 20, 'font.family': "serif"})
    plt.rcParams["font.serif"] = ["FreeSerif"]
    matplotlib.rcParams['mathtext.fontset'] = 'dejavuserif'
    # matplotlib.rcParams['mathtext.fontset'] = 'serif'
    # matplotlib.rcParams['mathtext.rm'] = 'FreeSerif'
    # matplotlib.rcParams['mathtext.it'] = 'FreeSerif:italic'
    # matplotlib.rcParams['mathtext.bf'] = 'FreeSerif:bold'
    np.random.seed(0)
    main()
