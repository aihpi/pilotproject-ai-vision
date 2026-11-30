import numpy as np
import cv2

_EDGE_TH = 40.0      # gradient magnitude (Sobel on 8-bit gray) that counts as a line
_ERODE_PX = 7        # inner lines only: the outline itself is the shape feature
_BINS = 8


def _extract_edge_features(features, mask):
    """Lines inside the object: 8-bin histogram of gradient directions relative to the object's main axis
    (so it does not depend on how the object lies), magnitude-weighted, plus the edge density.
    E.g. a thread gives many lines across the axis, a smooth pin almost none."""
    ys, xs = np.where(mask)
    if xs.size == 0:
        return {"edge_feat": np.zeros(_BINS + 1, np.float32)}
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = mask[y0:y1, x0:x1].astype(np.uint8)
    # erode with a zero border so an object touching the image edge loses its outline there too
    inner = cv2.erode(crop, np.ones((_ERODE_PX, _ERODE_PX), np.uint8),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    if inner.sum() < 50:
        return {"edge_feat": np.zeros(_BINS + 1, np.float32)}

    pts = np.column_stack([xs, ys]).astype(np.float64)
    _, vecs = np.linalg.eigh(np.cov((pts - pts.mean(0)).T))
    axis = np.arctan2(vecs[1, 1], vecs[0, 1])

    mag = features["grad_mag"][y0:y1, x0:x1][inner]
    ang = (features["grad_ang"][y0:y1, x0:x1][inner] - axis) % np.pi
    strong = mag > _EDGE_TH
    hist = np.histogram(ang[strong], bins=_BINS, range=(0, np.pi), weights=mag[strong])[0]
    hist = hist / (hist.sum() + 1e-6)
    return {"edge_feat": np.r_[hist, 4.0 * strong.mean()].astype(np.float32)}
