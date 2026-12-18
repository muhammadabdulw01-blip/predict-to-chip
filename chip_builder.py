from typing import List, Tuple
import numpy as np


def _box_triangles(
    xmin: float, xmax: float, ymin: float, ymax: float, zmin: float, zmax: float
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Generates 12 outward-facing triangles for an axis-aligned 3D rectangular prism."""
    v = [
        np.array([xmin, ymin, zmin]),
        np.array([xmax, ymin, zmin]),
        np.array([xmax, ymax, zmin]),
        np.array([xmin, ymax, zmin]),
        np.array([xmin, ymin, zmax]),
        np.array([xmax, ymin, zmax]),
        np.array([xmax, ymax, zmax]),
        np.array([xmin, ymax, zmax]),
    ]
    faces = [
        (0, 3, 2), (0, 2, 1),
        (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4),
        (2, 3, 7), (2, 7, 6),
        (0, 4, 7), (0, 7, 3),
        (1, 2, 6), (1, 6, 5),
    ]
    return [(v[a], v[b], v[c]) for a, b, c in faces]


def generate_gradient_chip_triangles(
    channel_width_um: float,
    channel_height_um: float,
    num_chambers: int = 5,
    channel_length_mm: float = 16.0,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Constructs a 3D positive master mold (for PDMS soft lithography or direct SLA printing)
    with dual drug/buffer inlets, a mixing manifold, parallel tissue chambers, and outlets.
    """
    w_mm = max(channel_width_um / 1000.0, 0.1)
    h_mm = max(channel_height_um / 1000.0, 0.05)

    pitch_mm = max(2.2, w_mm * 2.5)
    span_y = (num_chambers - 1) * pitch_mm
    base_x = channel_length_mm + 12.0
    base_y = span_y + 10.0
    base_z = 2.0

    triangles: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    triangles.extend(
        _box_triangles(-base_x / 2, base_x / 2, -base_y / 2, base_y / 2, 0.0, base_z)
    )

    z0 = base_z
    z1 = base_z + h_mm
    port_top = base_z + h_mm + 1.2

    inlet_x = -channel_length_mm / 2.0 - 2.0
    mix_x = -channel_length_mm / 4.0
    for sign in (-1.0, 1.0):
        iy = sign * (span_y / 3.0 if num_chambers > 1 else 1.5)
        triangles.extend(_box_triangles(inlet_x - 0.8, inlet_x + 0.8, iy - 0.8, iy + 0.8, z0, port_top))
        triangles.extend(_box_triangles(inlet_x, mix_x, iy - w_mm / 2, iy + w_mm / 2, z0, z1))

    bus_half_y = max(span_y / 2.0 + w_mm / 2.0, 1.5)
    triangles.extend(_box_triangles(mix_x - w_mm, mix_x + w_mm, -bus_half_y, bus_half_y, z0, z1))

    outlet_x = channel_length_mm / 2.0 + 2.0
    y_positions = (
        np.linspace(-span_y / 2.0, span_y / 2.0, num_chambers)
        if num_chambers > 1
        else np.array([0.0])
    )
    for cy in y_positions:
        triangles.extend(_box_triangles(mix_x, outlet_x, cy - w_mm / 2, cy + w_mm / 2, z0, z1))
        triangles.extend(_box_triangles(outlet_x - 0.7, outlet_x + 0.7, cy - 0.7, cy + 0.7, z0, port_top))

    return triangles


def export_triangles_to_ascii_stl(
    triangles: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    solid_name: str = "organ_on_chip_mold",
) -> str:
    """Exports 3D mesh triangles into a standard ASCII STL string ready for slicing."""
    lines = [f"solid {solid_name}"]
    for p1, p2, p3 in triangles:
        normal = np.cross(p2 - p1, p3 - p1)
        norm_len = np.linalg.norm(normal)
        if norm_len > 1e-12:
            normal = normal / norm_len
        lines.append(f"  facet normal {normal[0]:.6e} {normal[1]:.6e} {normal[2]:.6e}")
        lines.append("    outer loop")
        for pt in (p1, p2, p3):
            lines.append(f"      vertex {pt[0]:.6e} {pt[1]:.6e} {pt[2]:.6e}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append(f"endsolid {solid_name}")
    return "\n".join(lines)
