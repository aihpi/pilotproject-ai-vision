import numpy as np
from config import GroupingConfig

def _extract_flags(features, mask, config):
    gray_vals = features["gray"][mask]

    if gray_vals.size == 0:
        return {"highlight_present": False}

    ratio = np.mean(gray_vals >= config.highlight_threshold)

    return {
        "highlight_present": bool(ratio > config.highlight_min_ratio)
    }