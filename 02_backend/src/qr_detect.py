import cv2
import numpy as np
from pathlib import Path
import csv
from typing import Any, Dict, List, Optional, Sequence, Tuple

def _ensure_u8(image_bgr: np.ndarray) -> np.ndarray:
    if image_bgr.dtype != np.uint8:
        image_bgr = np.clip(image_bgr, 0, 255).astype(np.uint8)
    return image_bgr

def _poly_center(poly: np.ndarray) -> Tuple[int, int]:
    poly_i = poly.astype(int)
    return int(poly_i[:, 0].mean()), int(poly_i[:, 1].mean())

def _as_detection(text: str, poly: Optional[np.ndarray]) -> Dict[str, Any]:
    if poly is None:
        return {"text": text or "", "center": None, "polygon": None}
    poly_i = poly.astype(int)
    return {"text": text or "", "center": _poly_center(poly_i), "polygon": poly_i}

def _to_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img

def matches_expected(results, expected):
    if expected is None:
        return bool(results)

    def _text(x):
        if hasattr(x, "text"):
            return x.text.strip()
        if isinstance(x, dict):
            return (x.get("text") or "").strip()
        return ""

    flat = []
    for r in results:
        if isinstance(r, list):
            flat.extend(r)
        else:
            flat.append(r)

    got = sorted({_text(r) for r in flat if _text(r)})
    exp = sorted({str(e).strip() for e in expected if str(e).strip()})
    return got == exp

"""def extract_expected(csv_path: Path, file_col: str, qr_col: str, image_name: str):
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row[file_col].strip() == image_name:
                return [row[qr_col].strip()]
    return []"""


def _iter_preprocessed_variants(image_bgr: np.ndarray):
    # 0) Original
    yield image_bgr

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # 1) Hintergrund-Normalisierung (hilft stark bei Glanz/Unebenheit)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    norm = cv2.divide(gray, bg, scale=255)
    yield _to_bgr(norm)
    yield _to_bgr(255 - norm)

    # 2) Adaptive Threshold auf norm (rekonstruiert QR bei Hotspots)
    thr = cv2.adaptiveThreshold(
        norm, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31, 5
    )
    yield _to_bgr(thr)
    yield _to_bgr(255 - thr)

    # 3) CLAHE (Kontrast-Boost) + optional sharpen
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    eq = clahe.apply(gray)
    yield _to_bgr(eq)

    blur = cv2.GaussianBlur(eq, (0, 0), 1.0)
    sharp = cv2.addWeighted(eq, 1.6, blur, -0.6, 0)
    yield _to_bgr(sharp)

    # 4) Upscale (für kleine QRs): nur 2x/3x, damit es nicht explodiert
    for scale in (2, 3):
        up = cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        yield up

        upg = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)

        # Upscale + Hintergrund-Norm (auch hier hilfreich bei Glanz)
        bg_up = cv2.morphologyEx(upg, cv2.MORPH_CLOSE, kernel)
        norm_up = cv2.divide(upg, bg_up, scale=255)
        yield _to_bgr(norm_up)

        # Upscale + adaptive threshold
        thr_up = cv2.adaptiveThreshold(
            norm_up, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31, 5
        )
        yield _to_bgr(thr_up)

    # 5) Tiling auf 3x Upscale (wirksam bei klein/gewölbt)
    up3 = cv2.resize(image_bgr, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    h, w = up3.shape[:2]

    tiles = [
        up3[0:h//2, 0:w//2],
        up3[0:h//2, w//2:w],
        up3[h//2:h, 0:w//2],
        up3[h//2:h, w//2:w],
    ]

    for t in tiles:
        yield t

def _detect_decode_zxing(
    image_bgr: np.ndarray,
    preprocessing: bool,
    expected: Optional[List[str]],
) -> Tuple[List[Dict[str, Any]], bool]:
    try:
        import zxingcpp
    except ImportError as e:
        raise RuntimeError("zxing-cpp is not installed") from e

    def run(img):
        h0, w0 = image_bgr.shape[:2]
        h, w = img.shape[:2]
        scale_x = w0 / w
        scale_y = h0 / h

        raw = [r for r in zxingcpp.read_barcodes(img) if r.format == zxingcpp.BarcodeFormat.QRCode]

        detections: List[Dict[str, Any]] = []
        for r in raw:
            text = (getattr(r, "text", "") or "").strip()

            poly = None
            pos = getattr(r, "position", None)
            if pos is not None:
                try:
                    poly = np.array(
                        [
                            (pos.top_left.x, pos.top_left.y),
                            (pos.top_right.x, pos.top_right.y),
                            (pos.bottom_right.x, pos.bottom_right.y),
                            (pos.bottom_left.x, pos.bottom_left.y),
                        ],
                        dtype=np.float32,
                    )
                    poly[:, 0] *= scale_x
                    poly[:, 1] *= scale_y
                except Exception:
                    poly = None

            detections.append(_as_detection(text, poly))

        return detections

    results = run(image_bgr) if not preprocessing else []
    if preprocessing:
        for v in _iter_preprocessed_variants(image_bgr):
            results = run(v)
            if matches_expected(results, expected):
                break

    return results, matches_expected(results, expected)


def _detect_decode_wechat(
    image_bgr: np.ndarray,
    wechat_models: Dict[str, str],
    preprocessing: bool,
    expected: Optional[List[str]],
) -> Tuple[List[Dict[str, Any]], bool]:
    scanner = cv2.wechat_qrcode.WeChatQRCode(
        wechat_models["detect_prototxt"],
        wechat_models["detect_caffemodel"],
        wechat_models["sr_prototxt"],
        wechat_models["sr_caffemodel"],
    )
    scanner.setScaleFactor(0.4)

    def run(img):
        h0, w0 = image_bgr.shape[:2]

        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        h, w = img.shape[:2]
        scale_x = w0 / w
        scale_y = h0 / h

        texts, polys = scanner.detectAndDecode(img)
        if polys is None or len(polys) == 0:
            return []

        out: List[Dict[str, Any]] = []
        for i, poly in enumerate(polys):
            text = (texts[i] if texts and i < len(texts) else "") or ""
            poly_np = np.asarray(poly, dtype=np.float32).reshape(4, 2)
            poly_np[:, 0] *= scale_x
            poly_np[:, 1] *= scale_y
            out.append(_as_detection(text, poly_np))
        return out

    det = run(image_bgr) if not preprocessing else []
    if preprocessing:
        for v in _iter_preprocessed_variants(image_bgr):
            det = run(v)
            if matches_expected(det, expected):
                break

    return det, matches_expected(det, expected)


def detect_qr_codes(
    image_bgr: np.ndarray,
    strict: bool = True,
    detector: str = "zxing",
    fallback: Optional[Sequence[str]] = None,
    preprocessing: bool = True,
    wechat_models: Optional[Dict[str, str]] = None,
    expected: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    image_bgr = _ensure_u8(image_bgr)

    order = [detector] + list(fallback or [])
    last: List[Dict[str, Any]] = []

    for name in order:
        name = name.lower().strip()

        if name == "zxing":
            res = _detect_decode_zxing(image_bgr, preprocessing=preprocessing, expected=expected)
        elif name == "wechat":
            if not wechat_models:
                raise RuntimeError("wechat_models is required for detector='wechat'")
            try:
                res = _detect_decode_wechat(image_bgr, wechat_models=wechat_models, preprocessing=preprocessing, expected=expected)
            except UnicodeDecodeError:
                # OpenCV's wechat binding cannot return non-UTF-8 payloads (e.g. Latin-1 "ü"); zxing can
                res = _detect_decode_zxing(image_bgr, preprocessing=preprocessing, expected=expected)
        else:
            raise ValueError(f"Unknown detector backend: {name}")

        if isinstance(res, tuple):
            last, matched = res
        else:
            last = res
            matched = matches_expected(last, expected)

        if matched:
            break
    if not last:
        return[]

    if strict and any((d.get("text") or "") == "" for d in last):
        return[]

    return last
