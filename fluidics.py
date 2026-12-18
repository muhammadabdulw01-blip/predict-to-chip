from dataclasses import dataclass


@dataclass
class ChannelPhysicsResult:
    wall_shear_stress_dyn_cm2: float
    wall_shear_stress_pa: float
    pressure_drop_kpa: float
    mean_velocity_mm_s: float
    reynolds_number: float
    residence_time_s: float
    is_laminar: bool
    is_printable: bool


def analyze_rectangular_channel(
    flow_rate_ul_min: float,
    width_um: float,
    height_um: float,
    length_mm: float = 15.0,
    min_feature_um: float = 100.0,
    viscosity_pa_s: float = 0.001,
    density_kg_m3: float = 1000.0,
) -> ChannelPhysicsResult:
    """
    Computes rectangular microchannel fluid dynamics using exact Hagen-Poiseuille
    series approximations for organ-on-a-chip perfusion.
    """
    q_m3_s = (flow_rate_ul_min * 1e-9) / 60.0
    w = width_um * 1e-6
    h = height_um * 1e-6
    length_m = length_mm * 1e-3

    area = w * h
    velocity_m_s = q_m3_s / area

    aspect = min(h, w) / max(h, w)
    correction = max(1.0 - (0.63 * aspect), 0.2)

    a_min = min(w, h)
    b_max = max(w, h)
    hydraulic_resistance = (12.0 * viscosity_pa_s * length_m) / (
        (a_min ** 3) * b_max * correction
    )
    delta_p_pa = q_m3_s * hydraulic_resistance

    tau_pa = (6.0 * viscosity_pa_s * q_m3_s) / (w * (h ** 2))
    tau_dyn = tau_pa * 10.0

    d_h = (2.0 * w * h) / (w + h)
    reynolds = (density_kg_m3 * velocity_m_s * d_h) / viscosity_pa_s

    volume_m3 = area * length_m
    residence_time = volume_m3 / q_m3_s if q_m3_s > 0 else 0.0

    return ChannelPhysicsResult(
        wall_shear_stress_dyn_cm2=round(tau_dyn, 4),
        wall_shear_stress_pa=round(tau_pa, 4),
        pressure_drop_kpa=round(delta_p_pa / 1000.0, 4),
        mean_velocity_mm_s=round(velocity_m_s * 1000.0, 3),
        reynolds_number=round(reynolds, 4),
        residence_time_s=round(residence_time, 2),
        is_laminar=reynolds < 10.0,
        is_printable=(width_um >= min_feature_um and height_um >= min_feature_um),
    )
