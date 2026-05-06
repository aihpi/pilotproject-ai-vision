import numpy as np

def _extract_color_features(features, mask):
    lab_vals = features["lab"][mask]

    if lab_vals.size == 0:
        return {
            "lab": np.zeros(3, np.float32),
            "lab_std": np.zeros(3, np.float32),
        }

    return {
        "lab": lab_vals.mean(axis=0).astype(np.float32),
        "lab_std": lab_vals.std(axis=0).astype(np.float32),
    }
