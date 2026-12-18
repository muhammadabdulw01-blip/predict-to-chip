import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from chip_builder import (
    export_triangles_to_ascii_stl,
    generate_gradient_chip_triangles,
)
from inverse_design import MicrofluidicSurrogateOptimizer
from fluidics import analyze_rectangular_channel
from gradient import simulate_christmas_tree_gradient

st.set_page_config(
    page_title="Predict-to-Chip | AI Microfluidic Designer",
    layout="wide",
)

ORGAN_PRESETS = {
    "Hepatic Sinusoid (Hepatotoxicity / ADMET)": {
        "shear": 0.40,
        "flow": 6.0,
        "height": 100.0,
        "drug": "Acetaminophen / Diclofenac",
        "c_max": 500.0,
    },
    "Renal Proximal Tubule (Nephrotoxicity / AKI)": {
        "shear": 0.50,
        "flow": 8.0,
        "height": 100.0,
        "drug": "Cisplatin / Vancomycin",
        "c_max": 100.0,
    },
    "Blood-Brain Barrier (CNS Permeability / LNP Delivery)": {
        "shear": 4.00,
        "flow": 15.0,
        "height": 80.0,
        "drug": "Temozolomide / mRNA-LNP",
        "c_max": 200.0,
    },
    "Vascular Endothelium (Thrombosis / Anti-Platelet)": {
        "shear": 6.00,
        "flow": 20.0,
        "height": 80.0,
        "drug": "Clopidogrel / Ticagrelor",
        "c_max": 50.0,
    },
    "Tumor Microenvironment (Oncology Spheroid Efficacy)": {
        "shear": 0.15,
        "flow": 3.0,
        "height": 150.0,
        "drug": "Doxorubicin / Bortezomib",
        "c_max": 50.0,
    },
    "Intestinal Epithelium (Oral Bioavailability / Gut)": {
        "shear": 0.10,
        "flow": 2.5,
        "height": 120.0,
        "drug": "Metformin / Ciprofloxacin",
        "c_max": 250.0,
    },
    "Alveolar-Capillary Barrier (Pulmonary / Inhalation)": {
        "shear": 1.20,
        "flow": 10.0,
        "height": 100.0,
        "drug": "Salbutamol / Budesonide",
        "c_max": 100.0,
    },
    "Skeletal Muscle Myobundle (Metabolic / Rhabdomyolysis)": {
        "shear": 0.25,
        "flow": 5.0,
        "height": 120.0,
        "drug": "Atorvastatin / AGEs",
        "c_max": 50.0,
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

st.title("Predict-to-Chip: AI-Driven Microfluidic Organ-on-a-Chip Workbench")
st.caption(
    "Translating clinical pharmacology & physiological shear targets into validated "
    "concentration-gradient microchannel geometries and 3D-printable STL master molds."
)

with st.sidebar:
    st.header("1. Biological & Clinical Inputs")
    preset_name = st.selectbox("Organ-on-a-Chip Model", list(ORGAN_PRESETS.keys()))
    preset = ORGAN_PRESETS[preset_name]
    st.info(f"Reference Assay Drug: **{preset['drug']}**")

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

    st.header("3. Fabrication Guardrails")
    min_printer_res = st.number_input(
        "Printer / Lithography Min Feature (µm)",
        min_value=25.0,
        max_value=300.0,
        value=100.0,
        step=25.0,
    )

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
        height=420,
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
        height=260,
    )
    st.plotly_chart(bar_fig, use_container_width=True)
    st.dataframe(df_grad, use_container_width=True, hide_index=True)

st.subheader("4. Direct Fabrication & Protocol Export")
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

exp_col1, exp_col2 = st.columns(2)
exp_col1.download_button(
    label="Download 3D Master Mold (.STL)",
    data=stl_payload,
    file_name="organ_on_chip_master_mold.stl",
    mime="application/sla",
)
exp_col2.download_button(
    label="Download Perturbation Protocol (.JSON)",
    data=protocol_json,
    file_name="perturbation_protocol.json",
    mime="application/json",
)
