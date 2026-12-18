from typing import List


def generate_chip_mold_gcode(
    channel_width_um: float,
    channel_height_um: float,
    num_chambers: int = 5,
    channel_length_mm: float = 16.0,
    nozzle_temp_c: int = 210,
    bed_temp_c: int = 60,
    feedrate_mm_min: int = 1200,
) -> str:
    """
    Compiles solved microfluidic master-mold dimensions directly into standard
    Marlin/RepRap G-code commands for wired USB 3D printer / bioprinter execution.
    """
    w_mm = max(channel_width_um / 1000.0, 0.1)
    h_mm = max(channel_height_um / 1000.0, 0.05)
    pitch_mm = max(2.2, w_mm * 2.5)
    span_y = (num_chambers - 1) * pitch_mm

    lines: List[str] = [
        "; Predict-to-Chip Automated G-Code Toolpath",
        f"; Target Channel: {channel_width_um} um x {channel_height_um} um | Chambers: {num_chambers}",
        "G21 ; Set units to millimeters",
        "G90 ; Absolute positioning",
        "M82 ; Absolute extrusion mode",
        f"M140 S{bed_temp_c} ; Set bed temperature",
        f"M104 S{nozzle_temp_c} ; Set extruder temperature",
        "G28 ; Home all axes",
        f"M190 S{bed_temp_c} ; Wait for bed temperature",
        f"M109 S{nozzle_temp_c} ; Wait for nozzle temperature",
        "G92 E0 ; Reset extruder",
        f"G1 Z{h_mm:.3f} F300 ; Move to microchannel ridge layer height",
    ]

    e_pos = 0.0
    extrusion_factor = 0.035 * w_mm

    # Dual inlet feed channels and transverse mixing manifold
    inlet_x = -channel_length_mm / 2.0 - 2.0
    mix_x = -channel_length_mm / 4.0
    bus_half_y = max(span_y / 2.0, 1.5)

    for sign in (-1.0, 1.0):
        iy = sign * (span_y / 3.0 if num_chambers > 1 else 1.5)
        seg_len = abs(mix_x - inlet_x)
        e_pos += seg_len * extrusion_factor
        lines.append(f"; Inlet feed channel ({'Drug' if sign > 0 else 'Buffer'})")
        lines.append(f"G0 X{inlet_x:.3f} Y{iy:.3f} F3000")
        lines.append(f"G1 X{mix_x:.3f} Y{iy:.3f} E{e_pos:.4f} F{feedrate_mm_min}")

    e_pos += (2.0 * bus_half_y) * extrusion_factor
    lines.append("; Transverse gradient mixing bus")
    lines.append(f"G0 X{mix_x:.3f} Y{-bus_half_y:.3f} F3000")
    lines.append(f"G1 X{mix_x:.3f} Y{bus_half_y:.3f} E{e_pos:.4f} F{feedrate_mm_min}")

    # Parallel tissue perturbation chambers
    x_end = channel_length_mm / 2.0
    for idx in range(num_chambers):
        y_pos = -span_y / 2.0 + idx * pitch_mm if num_chambers > 1 else 0.0
        seg_len = abs(x_end - mix_x)
        e_pos += seg_len * extrusion_factor
        lines.append(f"; Chamber {idx + 1} microchannel ridge")
        lines.append(f"G0 X{mix_x:.3f} Y{y_pos:.3f} F3000")
        lines.append(f"G1 X{x_end:.3f} Y{y_pos:.3f} E{e_pos:.4f} F{feedrate_mm_min}")

    lines.extend([
        "G91 ; Relative positioning",
        "G1 Z5.0 F600 ; Lift nozzle",
        "G90 ; Absolute positioning",
        "M104 S0 ; Turn off extruder",
        "M140 S0 ; Turn off bed",
        "M84 ; Disable stepper motors",
    ])
    return "\n".join(lines)
