import numpy as np

def _extract_texture_features(features, mask):
    gray_vals = features["gray"][mask]
    lap_vals = features["lap"][mask]

    if gray_vals.size == 0:
        return {
            "gray_mean": 0.0,
            "gray_std": 0.0,
            "lap_var": 0.0,
        }

    return {
        "gray_mean": float(gray_vals.mean()),
        "gray_std": float(gray_vals.std()),
        "lap_var": float(lap_vals.var()) if lap_vals.size else 0.0,
    }

