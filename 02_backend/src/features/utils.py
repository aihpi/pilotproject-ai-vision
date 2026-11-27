import numpy as np
import cv2


def mask_fill_ratio(obj, mask):
    # fill of the rotated bounding rectangle, so the ratio does not depend on how the object lies
    mask_area = int(np.count_nonzero(mask))
    contour = obj.get("contour")
    if contour is not None:
        # same piece for area and rectangle, so fragmented masks cannot exceed 1
        mask_area = cv2.contourArea(contour)
        (_, _), (w, h), _ = cv2.minAreaRect(contour)
        rect_area = w * h
    else:
        x1, y1, x2, y2 = obj["bbox"]
        rect_area = (x2 - x1) * (y2 - y1)
    return mask_area / max(1.0, rect_area)

def _largest_contour(mask):
    binary = mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max(contours, key=cv2.contourArea) if contours else None