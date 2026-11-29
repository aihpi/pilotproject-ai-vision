import cv2
import numpy as np
from config import GroupingConfig

def _extract_shape_features(contour, config):
    if contour is None:
        return {
            "contour": None,
            "shape_feat": np.zeros(10, np.float32),
        }

    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True)) + config.eps

    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull)) + config.eps

    # rotated rectangle, so a diagonal object gets the same extent as an upright one
    (_, _), (w, h), _ = cv2.minAreaRect(contour)

    extent = area / (float(w * h) + config.eps)
    solidity = area / hull_area
    circularity = (4 * np.pi * area) / (perimeter * perimeter)

    hu = cv2.HuMoments(cv2.moments(contour)).flatten()
    hu = np.sign(hu) * np.log10(np.abs(hu) + config.hu_eps)

    return {
        "contour": contour,
        "shape_feat": np.concatenate(
            [[solidity, extent, circularity], hu.astype(np.float32)]
        ).astype(np.float32),
    }