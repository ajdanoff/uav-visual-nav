from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EKFUpdateReport:
    accepted: bool
    mahalanobis_sq: float
    innovation_norm_m: float
    east_m: float
    north_m: float
    vel_east_mps: float
    vel_north_mps: float
    sigma_1d_m: float
    

class VisualNavEKF:
    """
    2D Constant-Velocity Extended/Linear Kalman Filter fusing:
      - High-rate noisy Visual-Inertial Odometry (VIO) velocity increments (drifts over time)
      - Low-rate georeferenced OrthoMapMatcher fixes with Chi-Square Mahalanobis gating
    State vector x = [east_m, north_m, vel_east_mps, vel_north_mps]^T
    """
    
    # 99.7% confidence gate for 2 degrees of freedom (Chi-square(2, 0.997) ~= 11.83, ~3-sigma)
    
    CHI2_2DOF_GATE = 11.83
    
    def __init__(
        self,
        init_east_m: float,
        init_north_m: float,
        init_vel_east_mps: float = 0.0,
        init_vel_north_mps: float = 0.0,
        init_pos_std_m: float = 2.0,
        init_vel_std_mps: float = 1.0,
        process_accel_std_mps2: float = 0.0
    ) -> None:
        self.x = np.array(
            [init_east_m, init_north_m, init_vel_east_mps, init_vel_north_mps],
            dtype = np.float64
        )
        
        self.P = np.diag(
            [
                init_pos_std_m**2,
                init_pos_std_m**2,
                init_vel_std_mps**2,
                init_vel_std_mps**2,
            ]
        )
        self.q_accel = process_accel_std_mps2**2
        
    @property
    def position_enu(self) -> tuple[float, float]:
        return float(self.x[0]), float(self.x[1])
    
    @property
    def velocity_enu(self) -> tuple[float, float]:
        return float(self.x[2]), float(self.x[3])
    
    @property
    def position_std_m(self) -> float:
        """RMS 1-sigma horizontal position uncertainty (meters)."""
        return float(np.sqrt(0.5 * (self.P[0, 0] + self.P[1, 1])))
    
    def predict_vio(
        self,
        dt_s: float,
        vio_vel_east_mps: float,
        vio_vel_north_mps: float,
        vio_vel_std_mps: float = 0.6,
    ) -> None:
        if dt_s <= 0.0:
            return

        alpha = 0.85
        self.x[2] = alpha * vio_vel_east_mps + (1.0 - alpha) * self.x[2]
        self.x[3] = alpha * vio_vel_north_mps + (1.0 - alpha) * self.x[3]

        F = np.array(
            [
                [1.0, 0.0, dt_s, 0.0],
                [0.0, 1.0, 0.0, dt_s],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        dt2 = dt_s**2
        dt3 = dt_s**3
        dt4 = dt_s**4

        Q = self.q_accel * np.array(
            [
                [0.25 * dt4, 0.0, 0.5 * dt3, 0.0],
                [0.0, 0.25 * dt4, 0.0, 0.5 * dt3],
                [0.5 * dt3, 0.0, dt2, 0.0],
                [0.0, 0.5 * dt3, 0.0, dt2],
            ],
            dtype=np.float64,
        )
        Q[0, 0] += (vio_vel_std_mps * dt_s) ** 2
        Q[1, 1] += (vio_vel_std_mps * dt_s) ** 2

        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        
    def update_map_match(
        self,
        meas_east_m: float,
        meas_north_m: float,
        meas_cov_enu: np.ndarray,
        gate_threshold: float | None = None,
    ) -> EKFUpdateReport:
        """
        Correct the state with a georeferenced map-matching measurement.

        The measurement is accepted only if its squared Mahalanobis distance
        passes the chi-square gate.
        """
        gate = self.CHI2_2DOF_GATE if gate_threshold is None else float(gate_threshold)
        if gate <= 0.0:
            raise ValueError("gate_threshold must be positive")

        meas_cov = np.asarray(meas_cov_enu, dtype=np.float64)
        if meas_cov.shape != (2, 2):
            raise ValueError("meas_cov_enu must have shape (2, 2)")
        if not np.all(np.isfinite(meas_cov)):
            raise ValueError("meas_cov_enu contains non-finite values")

        # A covariance matrix must be symmetric positive definite.
        meas_cov = 0.5 * (meas_cov + meas_cov.T)
        eigenvalues = np.linalg.eigvalsh(meas_cov)
        if eigenvalues[0] <= 0.0:
            raise ValueError("meas_cov_enu must be positive definite")

        H = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        z = np.array([meas_east_m, meas_north_m], dtype=np.float64)

        # Innovation and its covariance.
        y = z - H @ self.x
        S = H @ self.P @ H.T + meas_cov

        try:
            S_inv_y = np.linalg.solve(S, y)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Innovation covariance is singular") from exc

        mahalanobis_sq = float(y.T @ S_inv_y)
        innovation_norm = float(np.linalg.norm(y))

        if not np.isfinite(mahalanobis_sq):
            raise ValueError("Mahalanobis distance is not finite")

        # Rejected measurement: state and covariance remain unchanged.
        if mahalanobis_sq > gate:
            return EKFUpdateReport(
                accepted=False,
                mahalanobis_sq=mahalanobis_sq,
                innovation_norm_m=innovation_norm,
                east_m=float(self.x[0]),
                north_m=float(self.x[1]),
                vel_east_mps=float(self.x[2]),
                vel_north_mps=float(self.x[3]),
                sigma_1d_m=self.position_std_m,
            )

        # K = P H^T S^{-1}
        try:
            K = np.linalg.solve(S, (self.P @ H.T).T).T
        except np.linalg.LinAlgError as exc:
            raise ValueError("Innovation covariance is singular") from exc

        self.x = self.x + K @ y

        # Joseph stabilized covariance update.
        identity = np.eye(4, dtype=np.float64)
        ikh = identity - K @ H
        self.P = ikh @ self.P @ ikh.T + K @ meas_cov @ K.T

        # Remove numerical asymmetry accumulated over repeated updates.
        self.P = 0.5 * (self.P + self.P.T)

        return EKFUpdateReport(
            accepted=True,
            mahalanobis_sq=mahalanobis_sq,
            innovation_norm_m=innovation_norm,
            east_m=float(self.x[0]),
            north_m=float(self.x[1]),
            vel_east_mps=float(self.x[2]),
            vel_north_mps=float(self.x[3]),
            sigma_1d_m=self.position_std_m,
        )
        