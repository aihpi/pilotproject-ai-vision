import numpy as np

def _extract_color_features(features, mask):
    lab_vals = features["lab"][mask]

    if lab_vals.size == 0:
        return {
            "lab": np.zeros(3, np.float32),
            "lab_std": np.zeros(3, np.float32),
            "lab_robust": np.zeros(3, np.float32),
        }

    # robust colour: ignore highlights (brightest 15 %) and shadows (darkest 15 %) of the object,
    # median of the rest - one-sided light should not shift the colour of a glossy object
    L = lab_vals[:, 0]
    lo, hi = np.percentile(L, [15, 85])
    core = lab_vals[(L >= lo) & (L <= hi)]
    if len(core) < 20:
        core = lab_vals
    return {
        "lab": lab_vals.mean(axis=0).astype(np.float32),
        "lab_std": lab_vals.std(axis=0).astype(np.float32),
        "lab_robust": np.median(core, axis=0).astype(np.float32),
    }
