from cad.chip_builder import (
    export_triangles_to_ascii_stl,
    generate_gradient_chip_triangles,
)
from optimizer.inverse_design import MicrofluidicSurrogateOptimizer
from physics.fluidics import analyze_rectangular_channel
from physics.gradient import simulate_christmas_tree_gradient


def test_laminar_shear_calculation():
    res = analyze_rectangular_channel(flow_rate_ul_min=10.0, width_um=500.0, height_um=100.0)
    assert res.is_laminar is True
    assert res.wall_shear_stress_dyn_cm2 > 0.0


def test_gradient_monotonicity():
    concs = simulate_christmas_tree_gradient(0.0, 100.0, num_outlets=5, profile_type="Linear")
    assert concs == [0.0, 25.0, 50.0, 75.0, 100.0]


def test_inverse_design_and_stl_export():
    opt = MicrofluidicSurrogateOptimizer()
    out = opt.solve_geometry(target_shear_dyn_cm2=0.5, flow_rate_ul_min=8.0, fixed_height_um=100.0)
    assert out.relative_error_pct < 10.0

    tris = generate_gradient_chip_triangles(out.optimal_width_um, out.optimal_height_um, num_chambers=4)
    stl_text = export_triangles_to_ascii_stl(tris)
    assert stl_text.startswith("solid organ_on_chip_mold")
    assert stl_text.endswith("endsolid organ_on_chip_mold")
