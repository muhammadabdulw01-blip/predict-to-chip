from typing import List
import numpy as np


def simulate_christmas_tree_gradient(
    c_min_um: float,
    c_max_um: float,
    num_outlets: int = 5,
    profile_type: str = "Linear",
) -> List[float]:
    """
    Models steady-state drug concentration profiles across parallel organ-on-a-chip
    tissue chambers fed by a diffusive branching (Christmas-tree) gradient network.
    """
    if num_outlets < 2:
        return [round(c_max_um, 3)]

    if profile_type == "Linear":
        row = np.array([c_min_um, c_max_um], dtype=float)
        while len(row) < num_outlets:
            next_len = len(row) + 1
            next_row = np.zeros(next_len, dtype=float)
            next_row[0] = row[0]
            next_row[-1] = row[-1]
            for i in range(1, next_len - 1):
                next_row[i] = 0.5 * (row[i - 1] + row[i])
            row = next_row
        return [round(float(x), 3) for x in row]

    t = np.linspace(0.0, 1.0, num_outlets)
    if profile_type == "Logarithmic (Dose-Response)":
        scaled = (np.power(10.0, t) - 1.0) / 9.0
    else:
        scaled = t ** 2

    concentrations = c_min_um + scaled * (c_max_um - c_min_um)
    return [round(float(x), 3) for x in concentrations]
