# Predict-to-Chip: AI-Driven Microfluidic Organ-on-a-Chip Workbench

An open-source computational prototyping workbench that translates **physiological shear-stress targets** and **drug concentration gradient requirements** into validated microchannel dimensions and 3D-printable `.STL` master molds.

## Key Capabilities
1. **Neural Surrogate Inverse Design (`optimizer/inverse_design.py`):** Uses a `scikit-learn` MLP neural surrogate paired with constrained `SciPy` optimization to solve rectangular microchannel dimensions `(width, height)` from target biological wall shear stress (`dyn/cm²`) and perfusion flow rates (`µL/min`).
2. **Microfluidic Physics & Fabrication Guardrails (`physics/fluidics.py`):** Evaluates Hagen–Poiseuille wall shear stress, hydraulic pressure drop, laminar flow verification (`Re < 10`), and minimum feature printability checks.
3. **Concentration-Gradient Perturbation Solver (`physics/gradient.py`):** Models steady-state drug concentrations across parallel tissue chambers for dose-response and nephrotoxicity testing.
4. **Parametric 3D Mold Generation (`cad/chip_builder.py`):** Generates watertight 3D master molds (`STL`) ready for slicing or PDMS soft-lithography workflows alongside machine-readable JSON perturbation protocols.

## Repository Structure

```text
predict-to-chip/
├── app.py
├── requirements.txt
├── README.md
├── physics/
│   ├── __init__.py
│   ├── fluidics.py
│   └── gradient.py
├── optimizer/
│   ├── __init__.py
│   └── inverse_design.py
├── cad/
│   ├── __init__.py
│   └── chip_builder.py
└── tests/
    └── test_pipeline.py
```

## Quick Start

```bash
pip install -r requirements.txt
pytest
streamlit run app.py
```

## Disclaimer
Developed strictly as an academic research and computational prototyping tool. All generated geometries should undergo downstream finite-element verification (e.g., COMSOL Multiphysics) prior to physical fabrication.
