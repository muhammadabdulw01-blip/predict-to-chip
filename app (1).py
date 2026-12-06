import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from cad.chip_builder import (
    export_triangles_to_ascii_stl,
    generate_gradient_chip_triangles,
)
from hardware.serial_controller import (
    dispatch_gcode_over_wire,
    list_wired_serial_ports,
)
from optimizer.inverse_design import MicrofluidicSurrogateOptimizer
from physics.fluidics import analyze_rectangular_channel
from physics.gradient import simulate_christmas_tree_gradient
from slicer.gcode_generator import generate_chip_mold_gcode

st.set_page_config(
    page_title="Predict-to-Chip | AI Microfluidic & Hardware Control",
    layout="wide",
)

ORGAN_PRESETS = {
    "Renal Proximal Tubule (Nephrotoxicity / AKI)": {
        "shear": 0.50,
        "flow": 8.0,
        "height": 100.0,
        "drug": "Cisplatin / Vancomycin",
        "c_max": 100.0,
    },
    "Skeletal Muscle Myobundle (Metabolic / Rhabdomyolysis)": {
        "shear": 0.25,
        "flow": 5.0,
        "height": 120.0,
        "drug": "Atorvastatin / AGEs",
        "c_max": 50.0,
    },
    "Hepatic Sinusoid (Hepatotoxicity / ADMET)": {
        "shear": 0.40,
        "flow": 6.0,
        "height": 100.0,
        "drug": "Acetaminophen",
        "c_max": 500.0,
    },
    "Custom Physiological Target": {
        "shear": 0.60,
        "flow": 10.0,
        "height": 100.0,
        "drug": "Investigational Compound",
        "c_max": 100.0,
    },
}


@st.cache_resource
def load_optimizer() -> MicrofluidicSurrogateOptimizer:
    return MicrofluidicSurrogateOptimizer()


optimizer = load_optimizer()

st.title("Predict-to-Chip: AI-Driven Microfluidic Design & Hardware Execution Workbench")
st.caption(
    "End-to-end desirability pipeline: Biological shear & gradient targets -> Neural surrogate "
    "geometry optimization -> 3D STL master mold -> Direct wired USB G-code equipment control."
)

with st.sidebar:
    st.header("1. Biological Desirability")
    preset_name = st.selectbox("Organ-on-a-Chip Model", list(ORGAN_PRESETS.keys()))
    preset = ORGAN_PRESETS[preset_name]

    target_shear = st.number_input(
        "Target Wall Shear Stress (dyn/cm²)",
        min_value=0.05,
        max_value=15.0,
        value=float(preset["shear"]),
        step=0.05,
    )
    flow_rate = st.number_input(
        "Perfusion Flow Rate per Chamber (µL/min)",
        min_value=0.5,
        max_value=50.0,
        value=float(preset["flow"]),
        step=0.5,
    )
    channel_height = st.number_input(
        "Fixed Mold Channel Height (µm)",
        min_value=50.0,
        max_value=400.0,
        value=float(preset["height"]),
        step=10.0,
    )

    st.header("2. Perturbation Gradient")
    num_chambers = st.slider("Parallel Tissue Chambers", min_value=3, max_value=8, value=5)
    c_min = st.number_input("Buffer Inlet Conc. (µM)", min_value=0.0, value=0.0, step=1.0)
    c_max = st.number_input(
        "Stock Drug Inlet Conc. (µM)",
        min_value=1.0,
        value=float(preset["c_max"]),
        step=10.0,
    )
    gradient_mode = st.selectbox(
        "Gradient Spacing",
        ["Linear", "Logarithmic (Dose-Response)", "Quadratic"],
    )

    st.header("3. Wired Hardware Settings")
    min_printer_res = st.number_input(
        "Printer / Lithography Min Feature (µm)",
        min_value=25.0,
        max_value=300.0,
        value=100.0,
        step=25.0,
    )
    nozzle_temp = st.number_input("Nozzle / Extruder Temp (°C)", min_value=20, max_value=260, value=210)
    bed_temp = st.number_input("Build Plate Temp (°C)", min_value=20, max_value=110, value=60)
    feedrate = st.number_input("Print Feedrate (mm/min)", min_value=200, max_value=3600, value=1200, step=100)

# Solve inverse geometry & fluidic physics
design = optimizer.solve_geometry(
    target_shear_dyn_cm2=target_shear,
    flow_rate_ul_min=flow_rate,
    min_feature_um=min_printer_res,
    fixed_height_um=channel_height,
)
physics = analyze_rectangular_channel(
    flow_rate_ul_min=flow_rate,
    width_um=design.optimal_width_um,
    height_um=design.optimal_height_um,
    min_feature_um=min_printer_res,
)
concentrations = simulate_christmas_tree_gradient(
    c_min_um=c_min,
    c_max_um=c_max,
    num_outlets=num_chambers,
    profile_type=gradient_mode,
)

# Top KPI Summary
col1, col2, col3, col4 = st.columns(4)
col1.metric("AI-Solved Channel Width", f"{design.optimal_width_um} µm")
col2.metric(
    "Achieved Shear Stress",
    f"{physics.wall_shear_stress_dyn_cm2} dyn/cm²",
    delta=f"{design.relative_error_pct}% error vs target",
)
col3.metric("Reynolds Number (Re)", f"{physics.reynolds_number}")
col4.metric("Hydraulic Pressure Drop", f"{physics.pressure_drop_kpa} kPa")

if physics.is_laminar and physics.is_printable:
    st.success(
        f"PASS — Laminar flow verified (Re = {physics.reynolds_number} < 10) and channel "
        f"dimensions ({design.optimal_width_um} x {design.optimal_height_um} µm) satisfy "
        f"fabrication resolution (>= {min_printer_res} µm). Surrogate R² = {design.surrogate_r2_score}."
    )
else:
    st.warning(
        "DESIGN GUARDRAIL ALERT — Check Reynolds number or minimum printer feature resolution."
    )

left_col, right_col = st.columns([1.1, 1.0])

with left_col:
    st.subheader("3D Parametric Master Mold Preview")
    triangles = generate_gradient_chip_triangles(
        channel_width_um=design.optimal_width_um,
        channel_height_um=design.optimal_height_um,
        num_chambers=num_chambers,
    )

    verts = []
    i_idx, j_idx, k_idx = [], [], []
    for idx, (p1, p2, p3) in enumerate(triangles):
        base = idx * 3
        verts.extend([p1, p2, p3])
        i_idx.append(base)
        j_idx.append(base + 1)
        k_idx.append(base + 2)
    verts_arr = np.array(verts)

    mesh_fig = go.Figure(
        data=[
            go.Mesh3d(
                x=verts_arr[:, 0],
                y=verts_arr[:, 1],
                z=verts_arr[:, 2],
                i=i_idx,
                j=j_idx,
                k=k_idx,
                color="#2E86AB",
                opacity=0.88,
                flatshading=True,
            )
        ]
    )
    mesh_fig.update_layout(
        scene=dict(
            xaxis_title="Length (mm)",
            yaxis_title="Width (mm)",
            zaxis_title="Height (mm)",
            aspectmode="data",
        ),
        margin=dict(l=0, r=0, t=10, b=0),
        height=400,
    )
    st.plotly_chart(mesh_fig, use_container_width=True)

with right_col:
    st.subheader("Predicted Chamber Drug Gradient")
    df_grad = pd.DataFrame(
        {
            "Chamber": [f"Chamber {i + 1}" for i in range(num_chambers)],
            "Concentration (µM)": concentrations,
            "Wall Shear (dyn/cm²)": [physics.wall_shear_stress_dyn_cm2] * num_chambers,
        }
    )
    bar_fig = go.Figure(
        data=[
            go.Bar(
                x=df_grad["Chamber"],
                y=df_grad["Concentration (µM)"],
                marker_color="#1B998B",
                text=df_grad["Concentration (µM)"],
                textposition="auto",
            )
        ]
    )
    bar_fig.update_layout(
        yaxis_title="Steady-State Drug Concentration (µM)",
        margin=dict(l=10, r=10, t=10, b=10),
        height=240,
    )
    st.plotly_chart(bar_fig, use_container_width=True)
    st.dataframe(df_grad, use_container_width=True, hide_index=True)

# Automated G-Code Generation & Wired Equipment Dispatch
st.subheader("4. Wired Equipment Command & G-Code Execution")
gcode_text = generate_chip_mold_gcode(
    channel_width_um=design.optimal_width_um,
    channel_height_um=design.optimal_height_um,
    num_chambers=num_chambers,
    nozzle_temp_c=int(nozzle_temp),
    bed_temp_c=int(bed_temp),
    feedrate_mm_min=int(feedrate),
)

detected_ports = list_wired_serial_ports()
port_options = ["SIMULATED_USB0"] + detected_ports

hw_col1, hw_col2, hw_col3 = st.columns([1.2, 1.0, 1.0])
selected_port = hw_col1.selectbox(
    "Wired Serial Port (USB / COM)",
    port_options,
    help="Connect your 3D printer or bioprinter via USB cable to detect live COM/ttyUSB ports.",
)
baud_rate = hw_col2.selectbox("Serial Baud Rate", [115200, 250000, 57600], index=0)
execute_clicked = hw_col3.button("Stream G-Code to Equipment", type="primary")

if execute_clicked:
    report = dispatch_gcode_over_wire(
        gcode_text=gcode_text,
        port=selected_port,
        baud_rate=int(baud_rate),
    )
    st.info(f"**{report.mode}** | Port: `{report.port}` @ `{report.baud_rate}` baud | Status: {report.status}")
    st.code("\n".join(report.telemetry_log), language="text")

with st.expander("Inspect Compiled G-Code Toolpath"):
    st.code(gcode_text, language="gcode")

# File Downloads
st.subheader("5. Export Artifacts")
stl_payload = export_triangles_to_ascii_stl(triangles)
protocol_json = json.dumps(
    {
        "organ_model": preset_name,
        "reference_compound": preset["drug"],
        "solved_channel_width_um": design.optimal_width_um,
        "channel_height_um": design.optimal_height_um,
        "flow_rate_ul_min": flow_rate,
        "wall_shear_stress_dyn_cm2": physics.wall_shear_stress_dyn_cm2,
        "reynolds_number": physics.reynolds_number,
        "chamber_concentrations_um": concentrations,
    },
    indent=2,
)

exp_col1, exp_col2, exp_col3 = st.columns(3)
exp_col1.download_button(
    label="Download 3D Master Mold (.STL)",
    data=stl_payload,
    file_name="organ_on_chip_master_mold.stl",
    mime="application/sla",
)
exp_col2.download_button(
    label="Download Machine Toolpath (.GCODE)",
    data=gcode_text,
    file_name="organ_on_chip_mold.gcode",
    mime="text/plain",
)
exp_col3.download_button(
    label="Download Perturbation Protocol (.JSON)",
    data=protocol_json,
    file_name="perturbation_protocol.json",
    mime="application/json",
)
