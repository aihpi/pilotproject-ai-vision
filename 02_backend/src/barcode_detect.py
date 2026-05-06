import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import zxingcpp

from config import BarcodeConfig
from qr_detect import _as_detection

Box = Tuple[int, int, int, int]


def _rect_poly(x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    return np.array(
        [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        dtype=np.float32,
    )


def _order_points(pts: np.ndarray) -> np.ndarray:
    pts = pts.astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).reshape(-1)

    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(s)]
    ordered[1] = pts[np.argmin(d)]
    ordered[2] = pts[np.argmax(s)]
    ordered[3] = pts[np.argmax(d)]
    return ordered


def _score_label_candidate(rect, contour_area, gray_raw, image_shape, config):
    (_, _), (rw, rh), _ = rect
    if rw < 1 or rh < 1:
        return None

    rectangularity = contour_area / (rw * rh)
    if rectangularity < config.min_rectangularity:
        return None

    long_side = max(rw, rh)
    short_side = max(1.0, min(rw, rh))
    if long_side / short_side > config.max_aspect:
        return None

    h_img, w_img = image_shape[:2]
    roi_mask = np.zeros((h_img, w_img), dtype=np.uint8)
    box = cv2.boxPoints(rect).astype(np.int32)
    cv2.fillPoly(roi_mask, [box], 255)

    interior = gray_raw[roi_mask > 0]
    if interior.size == 0:
        return None

    dark_ratio = float(np.mean(interior < config.dark_pixel_threshold))
    intensity_std = float(interior.std())

    if dark_ratio < config.min_dark_ratio or intensity_std < config.min_intensity_std:
        return None

    return rectangularity * (0.5 + dark_ratio) * intensity_std


def _find_white_rotated_rects(image_bgr: np.ndarray, config: BarcodeConfig):
    gray_raw = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_eq = clahe.apply(gray_raw)

    blur = cv2.GaussianBlur(gray_eq, (5, 5), 0)
    _, mask = cv2.threshold(blur, config.bright_threshold, 255, cv2.THRESH_BINARY)

    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)

    open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    h_img, w_img = gray_raw.shape[:2]
    img_area = h_img * w_img
    candidates = []

    for c in contours:
        area = cv2.contourArea(c)
        if area < config.min_area_frac * img_area or area > config.max_area_frac * img_area:
            continue

        hull = cv2.convexHull(c)
        rect = cv2.minAreaRect(hull)
        (_, _), (rw, rh), _ = rect

        if rw < config.min_side_px or rh < config.min_side_px:
            continue

        score = _score_label_candidate(rect, area, gray_raw, image_bgr.shape, config)
        if score is None:
            continue

        candidates.append((score, rect))

    candidates.sort(key=lambda t: t[0], reverse=True)
    return [r for _, r in candidates]

def _extract_rotated_rect(image_bgr: np.ndarray, rect) -> np.ndarray:
    box = cv2.boxPoints(rect).astype(np.float32)
    box = _order_points(box)  # TL, TR, BR, BL

    w_top = np.linalg.norm(box[1] - box[0])
    w_bot = np.linalg.norm(box[2] - box[3])
    h_left = np.linalg.norm(box[3] - box[0])
    h_right = np.linalg.norm(box[2] - box[1])

    w = max(1, int(round((w_top + w_bot) / 2)))
    h = max(1, int(round((h_left + h_right) / 2)))

    if w <= 1 or h <= 1:
        return np.empty((0, 0, 3), dtype=image_bgr.dtype)

    dst = np.array(
        [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]],
        dtype=np.float32,
    )

    M = cv2.getPerspectiveTransform(box, dst)
    return cv2.warpPerspective(image_bgr, M, (w, h))

def _find_barcode_subroi(roi: np.ndarray):
    if roi.size == 0:
        return roi, None

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

    grad = cv2.convertScaleAbs(np.clip(np.abs(gx) - 0.2 * np.abs(gy), 0, 255))
    blur = cv2.GaussianBlur(grad, (5, 5), 0)
    _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 3))
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return roi, None

    h, w = gray.shape[:2]
    best = None
    best_score = -1.0

    for c in contours:
        x, y, bw_, bh_ = cv2.boundingRect(c)
        area = bw_ * bh_

        if bw_ < 16 or bh_ < 6:
            continue
        if area < 0.001 * (w * h):
            continue

        aspect = bw_ / max(bh_, 1)

        if aspect < 2.5:
            continue

        score = area * (aspect ** 3)

        if score > best_score:
            best_score = score
            best = (x, y, bw_, bh_)

    if best is None:
        return roi, None

    x, y, bw_, bh_ = best
    pad_x = max(10, int(0.20 * bw_))
    pad_y = max(6, int(0.20 * bh_))

    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(w, x + bw_ + pad_x)
    y1 = min(h, y + bh_ + pad_y)

    return roi[y0:y1, x0:x1], (x0, y0, x1, y1)


def _rotate(img: np.ndarray, angle: float) -> np.ndarray:
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(
        img,
        M,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _decode_with_zxing(roi: np.ndarray, config: BarcodeConfig) -> List[str]:
    if roi.size == 0:
        return []

    variants = []
    for scale in config.decode_scales:
        if float(scale) == 1.0:
            variants.append(roi)
        else:
            variants.append(
                cv2.resize(roi, None, fx=float(scale), fy=float(scale), interpolation=cv2.INTER_CUBIC)
            )

    for variant in variants:
        if variant.size == 0:
            continue

        for angle in config.decode_angles_deg:
            test_img = variant if angle == 0 else _rotate(variant, float(angle))
            results = zxingcpp.read_barcodes(test_img)
            texts = [r.text for r in results if getattr(r, "text", "")]
            if texts:
                return texts

    return []


def _rect_to_aabb(rect, image_shape) -> Box:
    h, w = image_shape[:2]
    box = cv2.boxPoints(rect)
    x, y, bw, bh = cv2.boundingRect(box.astype(np.float32))
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(w, x + bw)
    y1 = min(h, y + bh)
    return (x0, y0, x1, y1)


def _save_debug(image_bgr, rects, hits, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    vis = image_bgr.copy()

    for i, rect in enumerate(rects):
        poly = cv2.boxPoints(rect).astype(np.int32)
        color = (0, 255, 255)
        label = f"ROI {i}"

        aabb = _rect_to_aabb(rect, image_bgr.shape)
        for text, box in hits.items():
            if box == aabb:
                color = (0, 255, 0)
                label = f"{label}: {text}"
                break

        cv2.polylines(vis, [poly.reshape(-1, 1, 2)], True, color, 2, cv2.LINE_AA)
        px, py = poly[0]
        cv2.putText(
            vis,
            label[:80],
            (int(px), max(20, int(py) - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )

    if not cv2.imwrite(out_path, vis):
        raise RuntimeError(f"Could not save debug image: {out_path}")


def _resolve_debug_dir(config: BarcodeConfig) -> Path:
    if config.debug_dir:
        return Path(config.debug_dir).expanduser()
    return Path(tempfile.gettempdir()) / "ai-vision-barcode-debug"


def detect_barcodes(
    image_bgr: np.ndarray,
    config: Optional[BarcodeConfig] = None,
) -> List[Dict[str, Any]]:
    config = config or BarcodeConfig()

    image_bgr = np.ascontiguousarray(image_bgr, dtype=np.uint8)

    rects = _find_white_rotated_rects(image_bgr, config)
    merged: Dict[str, Dict[str, Any]] = {}
    debug_hits: Dict[str, Box] = {}

    for rect in rects:
        sticker_roi = _extract_rotated_rect(image_bgr, rect)
        if sticker_roi.size == 0:
            continue

        barcode_roi, _ = _find_barcode_subroi(sticker_roi)

        texts = _decode_with_zxing(barcode_roi, config)
        if not texts:
            texts = _decode_with_zxing(sticker_roi, config)
        if not texts:
            continue

        aabb = _rect_to_aabb(rect, image_bgr.shape)
        poly = _rect_poly(*aabb)

        text = texts[0]
        merged.setdefault(text, _as_detection(text, poly))
        debug_hits.setdefault(text, aabb)

    if config.debug:
        debug_dir = _resolve_debug_dir(config)
        debug_dir.mkdir(parents=True, exist_ok=True)
        timestamp = int(time.time() * 1000)
        debug_path = str(debug_dir / f"barcode_{timestamp}.png")
        _save_debug(image_bgr, rects, debug_hits, debug_path)

    if not merged:
        return []

    return list(merged.values())
