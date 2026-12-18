from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from fluidics import analyze_rectangular_channel


@dataclass
class InverseDesignOutput:
    optimal_width_um: float
    optimal_height_um: float
    achieved_shear_dyn_cm2: float
    target_shear_dyn_cm2: float
    relative_error_pct: float
    surrogate_r2_score: float


class MicrofluidicSurrogateOptimizer:
    """
    Trains a lightweight neural surrogate (MLPRegressor) on fluidic physics
    and solves the inverse geometry problem: target shear stress -> (width, height).
    """

    def __init__(self, random_state: int = 42):
        self.scaler_x = StandardScaler()
        self.scaler_y = StandardScaler()
        self.model = MLPRegressor(
            hidden_layer_sizes=(32, 32),
            activation="relu",
            max_iter=600,
            random_state=random_state,
        )
        self.r2_score = 0.0
        self._fit_surrogate(random_state)

    def _fit_surrogate(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        n_samples = 450
        flows = rng.uniform(0.5, 50.0, n_samples)
        widths = rng.uniform(100.0, 1200.0, n_samples)
        heights = rng.uniform(50.0, 400.0, n_samples)

        x_data = np.column_stack([np.log10(flows), np.log10(widths), np.log10(heights)])
        y_vals = []
        for q, w, h in zip(flows, widths, heights):
            res = analyze_rectangular_channel(q, w, h)
            y_vals.append(np.log10(max(res.wall_shear_stress_dyn_cm2, 1e-6)))
        y_data = np.array(y_vals).reshape(-1, 1)

        x_scaled = self.scaler_x.fit_transform(x_data)
        y_scaled = self.scaler_y.fit_transform(y_data).ravel()

        self.model.fit(x_scaled, y_scaled)
        self.r2_score = float(self.model.score(x_scaled, y_scaled))

    def predict_shear_surrogate(
        self, flow_ul_min: float, width_um: float, height_um: float
    ) -> float:
        x_in = np.array([[np.log10(flow_ul_min), np.log10(width_um), np.log10(height_um)]])
        x_scaled = self.scaler_x.transform(x_in)
        y_pred_scaled = self.model.predict(x_scaled).reshape(-1, 1)
        log_tau = self.scaler_y.inverse_transform(y_pred_scaled)[0, 0]
        return float(10.0 ** log_tau)

    def solve_geometry(
        self,
        target_shear_dyn_cm2: float,
        flow_rate_ul_min: float,
        min_feature_um: float = 100.0,
        fixed_height_um: float = 100.0,
    ) -> InverseDesignOutput:
        low_w = max(min_feature_um, 100.0)
        high_w = 1500.0

        def objective(params):
            w_val = float(params[0])
            pred_tau = self.predict_shear_surrogate(
                flow_rate_ul_min, w_val, fixed_height_um
            )
            return ((pred_tau - target_shear_dyn_cm2) / max(target_shear_dyn_cm2, 1e-4)) ** 2

        result = minimize(
            objective,
            x0=np.array([400.0]),
            bounds=[(low_w, high_w)],
            method="L-BFGS-B",
        )
        opt_w = round(float(result.x[0]), 1)
        exact = analyze_rectangular_channel(
            flow_rate_ul_min, opt_w, fixed_height_um, min_feature_um=min_feature_um
        )
        err = (
            abs(exact.wall_shear_stress_dyn_cm2 - target_shear_dyn_cm2)
            / max(target_shear_dyn_cm2, 1e-6)
        ) * 100.0

        return InverseDesignOutput(
            optimal_width_um=opt_w,
            optimal_height_um=round(fixed_height_um, 1),
            achieved_shear_dyn_cm2=exact.wall_shear_stress_dyn_cm2,
            target_shear_dyn_cm2=target_shear_dyn_cm2,
            relative_error_pct=round(err, 2),
            surrogate_r2_score=round(self.r2_score, 4),
        )
