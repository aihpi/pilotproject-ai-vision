from typing import Optional

import numpy as np

from config import BarcodeConfig, QrConfig
from qr_detect import detect_qr_codes
from barcode_detect import detect_barcodes

def qr_info(qrs):
    out = []
    for i, d in enumerate(qrs):
        c = d.get("center")
        p = d.get("polygon")
        txt = d.get("text", "")

        if c is None:
            continue

        size = 40.0
        if p is not None and len(p) == 4:
            p = np.asarray(p, np.float32)
            size = float(np.mean([np.linalg.norm(p[(k + 1) % 4] - p[k]) for k in range(4)]))

        out.append({
            "gid": i,
            "text": txt,
            "center": (float(c[0]), float(c[1])),
            "poly": p,
            "size": size,
        })
    return out


def merge_detections(qr_detections, barcode_detections):
    merged = {}

    for d in qr_detections:
        text = (d.get("text") or "").strip()
        if text:
            merged[text] = d

    for d in barcode_detections:
        text = (d.get("text") or "").strip()
        if text and text not in merged:
            merged[text] = d

    return list(merged.values())


def detect_codes(
    bgr,
    expected_qrs=None,
    qr_config: Optional[QrConfig] = None,
    barcode_config: Optional[BarcodeConfig] = None,
):
    qr_config = qr_config or QrConfig()
    qr_enabled = qr_config.enabled
    barcode_enabled = barcode_config is not None and barcode_config.enabled

    qr_detections = []
    if qr_enabled:
        qr_detections = detect_qr_codes(
            bgr,
            strict=qr_config.strict,
            detector=qr_config.detector,
            fallback=list(qr_config.fallback),
            preprocessing=qr_config.preprocessing,
            wechat_models=qr_config.wechat_models,
            expected=expected_qrs,
        )

    barcode_detections = []
    if barcode_enabled:
        barcode_detections = detect_barcodes(bgr, barcode_config)

    if qr_enabled and barcode_enabled:
        all_detections = merge_detections(qr_detections, barcode_detections)
    elif qr_enabled:
        all_detections = qr_detections
    elif barcode_enabled:
        all_detections = barcode_detections
    else:
        all_detections = []

    return qr_info(all_detections)

