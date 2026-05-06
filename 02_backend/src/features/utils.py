import numpy as np
import cv2


def mask_fill_ratio(obj, mask):
    x1, y1, x2, y2 = obj["bbox"]
    bbox_area = max(1, (x2 - x1) * (y2 - y1))
    mask_area = int(np.count_nonzero(mask))
    return mask_area / bbox_area

def _largest_contour(mask):
    binary = mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max(contours, key=cv2.contourArea) if contours else None