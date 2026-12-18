# Predict-to-Chip

An open-source microfluidic design workbench that converts target wall shear stress and drug concentration profiles into printable microchannel dimensions and fabrication files.

## Core Modules
<img width="1591" height="744" alt="image" src="https://github.com/user-attachments/assets/78b940b1-c2c6-4bcf-856b-cc77547e5f0f" />

- `app.py`: Interactive Streamlit interface for running inverse design, gradient calculations, and 3D previews.
- `inverse_design.py`: Neural surrogate modeling paired with constrained SciPy optimization to size channel width and height from shear-stress and flow-rate targets.
- `fluidics.py`: Analytical fluid mechanics solver calculating wall shear stress, pressure drop, laminar flow limits, and printability bounds.
- `gradient.py`: Steady-state concentration solver modeling drug distribution across parallel culture chambers.
- `chip_builder.py`: Parametric CAD generator exporting watertight 3D master molds in `.stl` format.
- `gcode_generator.py` & `serial_controller.py`: Toolpath generation and serial hardware communication for fabrication workflows.
- `test_pipeline.py`: Automated verification suite checking physics equations, optimization bounds, and mesh exports.

## Installation & Usage

Install dependencies and run the test suite or web interface:

    pip install -r requirements.txt
    pytest
    streamlit run app.py

## Research Note

This tool is built for rapid computational prototyping. Generated geometries should be verified with full finite-element CFD simulations before physical fabrication.
