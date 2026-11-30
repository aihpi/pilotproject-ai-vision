import cv2
import numpy as np

from config import GroupingConfig
from .shape import _extract_shape_features
from .size import _extract_size_features
from .color import _extract_color_features
from .texture import _extract_texture_features
from .flags import _extract_flags
from .edges import _extract_edge_features
from .utils import _largest_contour

def objects_from_masks(bgr, masks, config: GroupingConfig | None = None, include_distance_transform=False):
    config = config or GroupingConfig()
    features = _prepare_image_features(bgr)

    objs = []
    for i, mask in enumerate(masks):
        geometry = _extract_geometry(mask)
        if geometry is None:
            continue

        contour = _largest_contour(mask)

        obj = {
            "id": i,
            "mask": mask,
            **geometry,
            **_extract_shape_features(contour, config),
            **_extract_size_features(mask, geometry["area"], config),
            **_extract_color_features(features, mask),
            **_extract_texture_features(features, mask),
            **_extract_flags(features, mask, config),
            **_extract_edge_features(features, mask),
        }

        if include_distance_transform:
            obj["dist_tf"] = _distance_transform(mask)

        objs.append(obj)

    return objs

def _prepare_image_features(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    return {
        "lab": cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB),
        "gray": gray,
        "lap": cv2.Laplacian(gray, cv2.CV_32F, ksize=3),
        "grad_mag": np.hypot(gx, gy),
        "grad_ang": np.arctan2(gy, gx),
    }

def _extract_geometry(mask):
    ys, xs = np.where(mask)

    if xs.size == 0:
        return None

    x1, y1 = int(xs.min()), int(ys.min())
    x2, y2 = int(xs.max() + 1), int(ys.max() + 1)

    width = x2 - x1
    height = y2 - y1

    return {
        "bbox": (x1, y1, x2, y2),
        "centroid": (float(xs.mean()), float(ys.mean())),
        "area": int(mask.sum()),
        "ar": width / max(1, height),
    }


def _distance_transform(mask):
    inv = ((~mask).astype(np.uint8) * 255)
    return cv2.distanceTransform(inv, cv2.DIST_L2, 3)


