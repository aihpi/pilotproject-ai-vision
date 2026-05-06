import numpy as np
from config import GroupingConfig

def _pca_axes(mask, config):
    ys, xs = np.where(mask)

    if xs.size < config.min_pca_pixels:
        return 1.0, 1.0

    pts = np.column_stack([xs.astype(np.float32), ys.astype(np.float32)])
    mean = pts.mean(0, keepdims=True)
    X = pts - mean

    cov = (X.T @ X) / max(1, X.shape[0] - 1)
    vals, _ = np.linalg.eigh(cov)
    vals = np.sort(vals)[::-1]

    major = float(4 * np.sqrt(max(vals[0], config.eps)))
    minor = float(4 * np.sqrt(max(vals[1], config.eps)))

    return max(1.0, major), max(1.0, minor)


def _extract_size_features(mask, area, config):
    minor, major = _pca_axes(mask, config)
    minor, major = sorted((float(minor), float(major)))

    return {
        "pca_axes": (minor, major),
        "size_feat": np.array([
            np.log(max(config.eps, minor)),
            np.log(max(config.eps, major)),
            np.log(max(config.eps, float(area))),
        ], dtype=np.float32),
    }