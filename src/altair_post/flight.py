"""Flight analysis.

Milestone 1 only answers "is there a drop in this run?". Phases, release and
landing times, height above ground and descent rate come in milestone 4.
"""

import numpy as np

from . import G, R_D


def pressure_height(pressure_hpa, temp_c, reference_hpa):
    """Height in metres above the level where the pressure is reference_hpa."""
    return R_D * (temp_c + 273.15) / G * np.log(reference_hpa / pressure_hpa)


def detect_drop(table, config):
    """Largest fall in pressure height within a short time window.

    Returns detected = None ("not measured") if there is no time or pressure.
    """
    params = config["flight"]
    data = table.dropna(subset=["t_rel_s", "pressure_hpa", "temp_c"])
    if len(data) < 2:
        return {"detected": None, "largest_fall_m": None,
                "reason": "not measured: time, pressure or temperature missing"}
    t = data["t_rel_s"].to_numpy()
    height = pressure_height(data["pressure_hpa"].to_numpy(), data["temp_c"].to_numpy(),
                             data["pressure_hpa"].median())
    largest = 0.0
    for i in range(len(t)):
        end = np.searchsorted(t, t[i] + params["drop_window_s"], side="right")
        largest = max(largest, height[i] - height[i:end].min())
    return {"detected": bool(largest >= params["drop_min_m"]),
            "largest_fall_m": float(largest),
            "reason": f"largest fall within {params['drop_window_s']} s compared "
                      f"with a {params['drop_min_m']} m trigger"}
