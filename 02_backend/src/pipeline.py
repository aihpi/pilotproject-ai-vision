from typing import Optional

import cv2
import numpy as np

from config import GroupingConfig, BarcodeConfig, QrConfig, DEFAULT_PROMPTS, DEFAULT_CROP
from detection import detect_codes
from segmentation import sam3_masks, hard_merge_overlaps
from features import objects_from_masks
from grouping import assign_to_qr_groups, touch_strength_to_group
from visualization import draw_debug

def load_image(path):
    bgr = cv2.imread(path)
    if bgr is None:
        raise ValueError(f"cannot read {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return bgr, rgb
def _get_fixed_crop_box(width, height):
    return (
        int(DEFAULT_CROP[0] * width),
        int(DEFAULT_CROP[1] * height),
        int(DEFAULT_CROP[2]* width),
        int(DEFAULT_CROP[3] * height),
    )
def crop_image(rgb, crop_box):
    x1, y1, x2, y2 = crop_box
    return rgb[y1:y2, x1:x2]
def _project_masks_to_full_image(masks, image_shape, crop_box):
    H, W = image_shape[:2]
    x1, y1, x2, y2 = crop_box
    full_masks = []

    for mk in masks:
        full = np.zeros((H, W), dtype=bool)
        full[y1:y2, x1:x2] = mk
        full_masks.append(full)

    return full_masks
def _merge_groups_by_qr_text(groups):
    merged = {}
    for g in groups:
        qr = g.get("qr")
        if qr and qr.get("text"):
            key = qr["text"]
            merged.setdefault(key, {"qr": qr, "items": []})
            merged[key]["items"].extend(g["items"])
    return list(merged.values())


def _group_trust(items, masks_u8):
    if not items:
        return 1.0

    idxk = [o["id"] for o in items]
    touches = [touch_strength_to_group(o["id"], idxk, masks_u8) for o in items]
    avg_touch = float(np.mean(touches)) if touches else 0.0

    if len(items) >= 2:
        sizes = np.array([o["size_feat"] for o in items])
        size_dev = float(np.max(np.std(sizes, axis=0)))
    else:
        size_dev = 0.0

    return float(np.clip(1.0 - (0.5 * avg_touch + 0.5 * size_dev), 0.0, 1.0))


def process_image(
    bgr,
    rgb,
    config=None,
    device="cpu",
    prompts=DEFAULT_PROMPTS,
    min_area_frac=0.01,
    max_area_frac=0.40,
    expected_qrs=None,
    qr_config: Optional[QrConfig] = None,
    barcode_config: Optional[BarcodeConfig] = None,
):

    H, W = bgr.shape[:2]

    qrs = detect_codes(
        bgr,
        expected_qrs=expected_qrs,
        qr_config=qr_config,
        barcode_config=barcode_config,
    )

    # crop picture to the inventory box [TODO: make it optional]
    crop_box = _get_fixed_crop_box(W, H)
    rgb_crop = crop_image(rgb, crop_box)
    # cv2.imwrite("debug_crop.png", cv2.cvtColor(rgb_crop, cv2.COLOR_RGB2BGR))

    # getting Sam masks kept= filtered masks(too big/small masks are out-> based on parameters)
    kept, dropped = sam3_masks(
        rgb_crop,
        prompts=prompts,
        device=device,
        min_area_frac=min_area_frac,
        max_area_frac=max_area_frac,
    )
    kept = _project_masks_to_full_image(kept, bgr.shape, crop_box)
    dropped = _project_masks_to_full_image(dropped, bgr.shape, crop_box)

    # hard merge if mask are strongly overlapping
    kept = hard_merge_overlaps(bgr, kept)

    # masks to objects
    objs = objects_from_masks(
        bgr,
        kept,
        config=config,
        include_distance_transform=True,
    )

    masks_u8 = [o["mask"].astype(np.uint8) for o in objs]


    result = assign_to_qr_groups(objs, qrs, W, H, config=config)
    groups = result["groups"]
    rejected = result["rejected"]

    # merge first so trust reflects the final grouping
    if qrs != []:
        groups = _merge_groups_by_qr_text(groups)

    # per-group trust attached to each group dict
    for g in groups:
        g["trust_score"] = _group_trust(g["items"], masks_u8)

    # overall trust = mean of per-group trusts
    if groups:
        trust_score = float(np.mean([g["trust_score"] for g in groups]))
    else:
        trust_score = 1.0

    dbg = draw_debug(bgr, groups, rejected=rejected)
    return dbg, groups, rejected, len(qrs), len(kept), len(dropped), trust_score