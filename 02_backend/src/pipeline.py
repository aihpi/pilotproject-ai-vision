from typing import Optional

import cv2
import numpy as np

from config import GroupingConfig, BarcodeConfig, QrConfig, DEFAULT_PROMPTS, DEFAULT_CROP
from detection import detect_codes
from segmentation import sam3_raw, filter_masks, hard_merge_overlaps, resolve_containment
from features import objects_from_masks
from grouping import assign_to_qr_groups, touch_strength_to_group
from grouping.appearance import assign_by_appearance
from grouping.memory import assign_with_memory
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


# an object this many times larger than the median of the other objects of its group lowers the
# reliability (conference captures: catches the fused-mask case, ~5 % warnings on single objects)
FUSED_AREA_RATIO = 1.6


def _group_trust(items, masks_u8, parts=False):
    if not items:
        return (1.0, 0.0, 0.0) if parts else 1.0

    idxk = [o["id"] for o in items]
    touches = [touch_strength_to_group(o["id"], idxk, masks_u8) for o in items]
    avg_touch = float(np.mean(touches)) if touches else 0.0

    if len(items) >= 2:
        sizes = np.array([o["size_feat"] for o in items])
        size_dev = float(np.max(np.std(sizes, axis=0)))
    else:
        size_dev = 0.0

    trust = float(np.clip(1.0 - (0.5 * avg_touch + 0.5 * size_dev), 0.0, 1.0))
    return (trust, avg_touch, size_dev) if parts else trust


def drop_qr_carriers(masks, qrs, max_area_ratio):
    """Remove the mask that carries each QR code (card, label): the smallest mask covering the code,
    if it is at most max_area_ratio times the code's area. Larger masks are objects the code lies on."""
    drop = set()
    for q in qrs:
        poly = q.get("poly")
        if poly is None or not masks:
            continue
        poly = np.asarray(poly, np.int32).reshape(-1, 2)
        if len(poly) < 3:
            continue
        qr_mask = np.zeros(masks[0].shape, np.uint8)
        cv2.fillPoly(qr_mask, [poly], 1)
        qr_mask = qr_mask.astype(bool)
        qr_area = int(qr_mask.sum())
        if qr_area == 0:
            continue
        covering = [i for i, m in enumerate(masks) if np.count_nonzero(m & qr_mask) >= 0.8 * qr_area]
        if not covering:
            continue
        carrier = min(covering, key=lambda i: masks[i].sum())
        if masks[carrier].sum() <= max_area_ratio * qr_area:
            drop.add(carrier)
    return [m for i, m in enumerate(masks) if i not in drop]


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
    memory=None,
    score_th=0.3,
):
    seg = segment_image(
        bgr,
        rgb,
        device=device,
        prompts=prompts,
        min_area_frac=min_area_frac,
        max_area_frac=max_area_frac,
        expected_qrs=expected_qrs,
        qr_config=qr_config,
        barcode_config=barcode_config,
        score_th=score_th,
    )
    res = group_objects(bgr, seg["qrs"], seg["kept"], config=config, memory=memory)

    dbg = draw_debug(bgr, res["groups"], rejected=res["rejected"])
    return (dbg, res["groups"], res["rejected"], len(seg["qrs"]), len(res["masks"]),
            len(seg["dropped"]), res["trust_score"])


def segment_image(
    bgr,
    rgb,
    device="cpu",
    prompts=DEFAULT_PROMPTS,
    min_area_frac=0.01,
    max_area_frac=0.40,
    expected_qrs=None,
    qr_config: Optional[QrConfig] = None,
    barcode_config: Optional[BarcodeConfig] = None,
    score_th=0.3,
):
    """QR/barcode detection and size-filtered SAM masks (full-image coordinates)."""
    raw = segment_raw(bgr, rgb, device=device, prompts=prompts, expected_qrs=expected_qrs, score_th=score_th,
                      qr_config=qr_config, barcode_config=barcode_config)
    return {"qrs": raw["qrs"], **select_masks(raw, min_area_frac, max_area_frac)}


def segment_raw(
    bgr,
    rgb,
    device="cpu",
    prompts=DEFAULT_PROMPTS,
    expected_qrs=None,
    qr_config: Optional[QrConfig] = None,
    barcode_config: Optional[BarcodeConfig] = None,
    score_th=0.3,
):
    """Slow, config-independent part: codes and ALL SAM masks with scores (cacheable)."""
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

    raw = sam3_raw(rgb_crop, prompts=prompts, device=device, score_th=score_th)
    masks = _project_masks_to_full_image([m for m, _ in raw], bgr.shape, crop_box)
    return {
        "qrs": qrs,
        "masks": masks,
        "scores": [s for _, s in raw],
        "crop_hw": rgb_crop.shape[:2],
    }


def select_masks(raw, min_area_frac, max_area_frac):
    """Size filter + NMS, in the same order as before (fractions of the cropped image SAM saw)."""
    Hc, Wc = raw["crop_hw"]
    kept, scores, dropped = filter_masks(
        list(zip(raw["masks"], raw["scores"])), Hc, Wc,
        min_area_frac=min_area_frac, max_area_frac=max_area_frac,
    )
    return {"kept": kept, "kept_scores": scores, "dropped": dropped}


def group_objects(bgr, qrs, kept, config=None, memory=None):
    """Fast, config-dependent part: merge masks, features, grouping to QR anchors, trust."""
    config = config or GroupingConfig()
    prepared = prepare_objects(bgr, qrs, kept, config)
    return assign_objects(bgr.shape, qrs, prepared, config, memory)


def prepare_objects(bgr, qrs, kept, config):
    """Masks -> objects with features. Depends on the config only through qr_carrier_counts,
    qr_carrier_max_area_ratio and feature constants, so tuning can reuse it across trials."""
    # drop the QR carrier before merging, so a card merged with a touching object cannot take it along
    carriers = []
    if not config.qr_carrier_counts:
        remaining = drop_qr_carriers(kept, qrs, config.qr_carrier_max_area_ratio)
        carriers = [m for m in kept if not any(m is r for r in remaining)]
        kept = remaining

    if config.merge_mode == "tree":
        # every other mask (incl. a dropped QR card) can be the object lying on top of a split object
        masks, ambiguous = resolve_containment(kept, config.contain_th, occluders=list(kept) + carriers)
    else:
        # hard merge if mask are strongly overlapping
        masks = hard_merge_overlaps(bgr, kept, overlap_th=config.contain_th)
        ambiguous = [False] * len(masks)

    # masks to objects
    objs = objects_from_masks(
        bgr,
        masks,
        config=config,
        include_distance_transform=True,
    )
    for o in objs:
        o["ambiguous"] = ambiguous[o["id"]]
    return {"masks": masks, "objs": objs}


def assign_objects(image_shape, qrs, prepared, config, memory=None):
    """Grouping to QR anchors, outlier rejection, trust."""
    H, W = image_shape[:2]
    masks, objs = prepared["masks"], prepared["objs"]
    # indexed by mask index = o["id"] (objects skip empty masks, so object order can differ)
    masks_u8 = [m.astype(np.uint8) for m in masks]

    if config.assign_mode == "memory":
        result = assign_with_memory(objs, qrs, W, H, config, memory)
    elif config.assign_mode == "appearance":
        result = assign_by_appearance(objs, qrs, W, H, config)
    else:
        result = assign_to_qr_groups(objs, qrs, W, H, config=config)
    groups = result["groups"]
    rejected = result["rejected"]

    # merge first so trust reflects the final grouping
    if qrs != []:
        groups = _merge_groups_by_qr_text(groups)

    # per-group trust attached to each group dict
    clarity = result.get("clarity", {})
    for g in groups:
        trust, touch, size_dev = _group_trust(g["items"], masks_u8, parts=True)
        reasons = []
        if touch > 0.3:
            reasons.append("objects touch each other")
        if size_dev > 0.3:
            reasons.append("sizes vary a lot")
        # how clearly the grouping by appearance separated this group (silhouette; 0.5 -> 0.75 = high)
        s = [clarity[o["id"]] for o in g["items"] if o["id"] in clarity]
        if s:
            sep = float(np.mean(s))
            trust = min(trust, float(np.clip(0.25 + sep, 0.0, 1.0)))
            if sep < 0.25:
                reasons.append("looks like another material in the image")
            elif sep < 0.5:
                reasons.append("only partly distinct from another material")
        # one outline may hold two objects (e.g. pens lying flush side by side): clearly larger than the
        # other objects of its group. A warning only - counting by size was measured to be unreliable.
        items = g["items"]
        if len(items) >= 2:
            areas = np.array([o["area"] for o in items], float)
            if any(areas[k] >= FUSED_AREA_RATIO * np.median(np.delete(areas, k)) for k in range(len(items))):
                trust = min(trust, 0.6)
                reasons.append("one outline may contain several objects")
        # a "several objects" decision of the merge step that the image cannot confirm
        g["needs_check"] = any(o.get("ambiguous", False) for o in g["items"])
        if g["needs_check"]:
            trust = min(trust, 0.6)  # at most "moderate"
            reasons.append("objects were split from one outline")
        g["trust_score"] = trust
        g["trust_reasons"] = reasons

    # overall trust = mean of per-group trusts
    if groups:
        trust_score = float(np.mean([g["trust_score"] for g in groups]))
    else:
        trust_score = 1.0

    return {"groups": groups, "rejected": rejected, "masks": masks, "trust_score": trust_score}