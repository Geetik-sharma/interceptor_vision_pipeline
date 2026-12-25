import numpy as np


class KalmanFilter2D:
    """
    6-State Constant-Acceleration (CA) Kalman Filter for 2D image-plane tracking.
    State vector x = [u, v, du, dv, ddu, ddv]^T
    """

    def __init__(self, jerk_std: float = 500.0, meas_std: float = 3.0) -> None:
        self.jerk_var = float(jerk_std ** 2)
        self.x = np.zeros((6, 1), dtype=np.float64)
        self.P = np.eye(6, dtype=np.float64)

        # Observation matrix H projects 6D state -> [u, v]^T
        self.H = np.zeros((2, 6), dtype=np.float64)
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0

        # Measurement noise covariance R (2x2)
        self.R = np.eye(2, dtype=np.float64) * (meas_std ** 2)
        self.initialized = False

    def initialize(self, u: float, v: float) -> None:
        """Sets initial target position with zero initial velocity/acceleration."""
        self.x = np.array([[u], [v], [0.0], [0.0], [0.0], [0.0]], dtype=np.float64)
        # Small position variance; large velocity/acceleration variance on frame 1
        self.P = np.diag([10.0, 10.0, 500.0, 500.0, 1000.0, 1000.0]).astype(np.float64)
        self.initialized = True

    def _build_F_and_Q(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """Constructs time-varying transition matrix F and white-jerk covariance Q."""
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt3 * dt
        dt5 = dt4 * dt
        dt6 = dt5 * dt

        F = np.eye(6, dtype=np.float64)
        # Position <- Velocity * dt + 0.5 * Accel * dt^2
        F[0, 2] = dt
        F[1, 3] = dt
        F[0, 4] = 0.5 * dt2
        F[1, 5] = 0.5 * dt2
        # Velocity <- Accel * dt
        F[2, 4] = dt
        F[3, 5] = dt

        # 1D white-noise jerk block G * G^T * sigma_j^2
        q1d = self.jerk_var * np.array(
            [
                [dt6 / 36.0, dt5 / 12.0, dt4 / 6.0],
                [dt5 / 12.0, dt4 / 4.0,  dt3 / 2.0],
                [dt4 / 6.0,  dt3 / 2.0,  dt2],
            ],
            dtype=np.float64,
        )

        Q = np.zeros((6, 6), dtype=np.float64)
        # Interleave 1D block onto u-indices (0, 2, 4) and v-indices (1, 3, 5)
        u_idx = [0, 2, 4]
        v_idx = [1, 3, 5]
        Q[np.ix_(u_idx, u_idx)] = q1d
        Q[np.ix_(v_idx, v_idx)] = q1d

        return F, Q

    def predict(self, dt: float) -> tuple[float, float]:
        """
        Propagates state and covariance forward by dt seconds.
        Returns predicted (u, v) center coordinates.
        """
        assert self.initialized, "Call initialize(u, v) before predict()."
        F, Q = self._build_F_and_Q(dt)

        # TODO 1: Propagate state vector self.x using F
        self.x=F@self.x
        # TODO 2: Propagate covariance matrix self.P using F and Q
        self.P=F@self.P@F.T+Q
        return float(self.x[0, 0]), float(self.x[1, 0])

    def update(
        self,
        u_meas: float,
        v_meas: float,
        gate_threshold: float = 9.21,
    ) -> tuple[bool, float]:
        """
        Corrects state with 2D centroid observation if Mahalanobis distance d^2 < gate_threshold.
        Returns (accepted, d_squared).
        """
        assert self.initialized, "Call initialize(u, v) before update()."
        z = np.array([[u_meas], [v_meas]], dtype=np.float64)

        # TODO 3: Compute innovation y = z - H @ x
        y = z - self.H @ self.x
        # TODO 4: Compute innovation covariance S = H @ P @ H.T + R
        S=self.H@self.P@self.H.T+self.R
        # TODO 5: Compute squared Mahalanobis distance d2 = float((y.T @ np.linalg.solve(S, y))[0, 0])
        #         If d2 > gate_threshold, return (False, d2) without modifying x or P
        d2 = float((y.T @ np.linalg.solve(S, y))[0, 0])
        if d2>gate_threshold:
            return False,d2
        # TODO 6: Compute Kalman gain K = P @ H.T @ np.linalg.inv(S)
        K=self.P@self.H.T@np.linalg.inv(S)
        # TODO 7: Update state self.x = self.x + K @ y
        self.x += K@y
        # TODO 8: Update covariance via Joseph form:
        #         I_KH = np.eye(6) - K @ self.H
        #         self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T

        I_KH=np.eye(6)-K@self.H
        self.P = (I_KH @ self.P @ I_KH.T) + (K @ self.R @ K.T)

        return True, d2

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    kf = KalmanFilter2D(jerk_std=500.0, meas_std=3.0)
    dt = 1.0 / 60.0

    # Ground truth: u(t) = 200 + 120t + 40t^2, v(t) = 150 + 60t - 30t^2
    kf.initialize(200.0, 150.0)

    for step in range(1, 61):
        t = step * dt
        u_true = 200.0 + 120.0 * t + 40.0 * (t ** 2)
        v_true = 150.0 + 60.0 * t - 30.0 * (t ** 2)

        kf.predict(dt)

        if step == 30:
            accepted, d2 = kf.update(900.0, 50.0)  # Inject false positive spike
            assert not accepted and d2 > 9.21, f"Outlier should be rejected (d2={d2})"
            print(f"Step {step}: Outlier rejected (d^2 = {d2:.1f})")
        else:
            u_noisy = u_true + rng.normal(0.0, 2.0)
            v_noisy = v_true + rng.normal(0.0, 2.0)
            accepted, d2 = kf.update(u_noisy, v_noisy)
            assert accepted, f"Valid measurement rejected at step {step} (d2={d2})"

    du_est, dv_est = kf.x[2, 0], kf.x[3, 0]
    ddu_est, ddv_est = kf.x[4, 0], kf.x[5, 0]
    print(f"Final Vel Est: ({du_est:.1f}, {dv_est:.1f}) px/s | True: (200.0, 0.0)")
    print(f"Final Acc Est: ({ddu_est:.1f}, {ddv_est:.1f}) px/s^2 | True: (80.0, -60.0)")
    print("Module 2 (kalman_2d.py) all checks passed!")