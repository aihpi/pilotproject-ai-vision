from typing import Any, Dict, List
from dataclasses import dataclass
import numpy as np
import cv2

from config import GroupingConfig

from .graph import _build_overlap_components, _precompute_contacts
from .assignment import _apply_component_constraints, _dpos

@dataclass
class GroupingContext:
    objs: List[Dict[str, Any]]
    qrs: List[Dict[str, Any]]
    W: int
    H: int
    config: GroupingConfig

    SH: np.ndarray
    SZ: np.ndarray
    DT: List[np.ndarray]
    SHz: np.ndarray

    MASKS: List[np.ndarray]
    masks_u8: List[np.ndarray]
    dilated_masks_u8: List[np.ndarray]

    matchshape_mat: np.ndarray
    contacts: List[List[tuple[int, int]]]
    dpos_mat: np.ndarray

@dataclass
class GroupingState:
    assign: np.ndarray
    proto_sh: np.ndarray
    proto_sz: np.ndarray
    anchor: List[int]
    components: List[List[int]]
    comp_forced_group: Dict[int, int]

def _prepare_context(objs, qrs, W, H, config) -> GroupingContext:
    SH, SZ, DT, CNT, MASKS, masks_u8, dilated_masks_u8, matchshape_mat = _extract_features(objs, config)
    contacts = _precompute_contacts(masks_u8, dilated_masks_u8)
    dpos_mat = _precompute_dpos(objs, qrs, DT, W, H, config)
    SHz = _normalize_shape_features(SH, config)

    return GroupingContext(
        objs=objs,
        qrs=qrs,
        W=W,
        H=H,
        config=config,
        SH=SH,
        SHz=SHz,
        SZ=SZ,
        DT=DT,
        MASKS=MASKS,
        masks_u8=masks_u8,
        dilated_masks_u8=dilated_masks_u8,
        matchshape_mat=matchshape_mat,
        contacts=contacts,
        dpos_mat=dpos_mat,
    )

def _initialize_state(ctx: GroupingContext) -> GroupingState:
    anchor, forced = _select_anchors(ctx)

    proto_sh = np.zeros((len(ctx.qrs), ctx.SHz.shape[1]), dtype=np.float32)
    proto_sz = np.zeros((len(ctx.qrs), ctx.SZ.shape[1]), dtype=np.float32)

    mean_sh = ctx.SHz.mean(axis=0)
    mean_sz = ctx.SZ.mean(axis=0)

    for k, i in enumerate(anchor):
        if i is not None:
            proto_sh[k] = ctx.SHz[i]
            proto_sz[k] = ctx.SZ[i]
        else:
            proto_sh[k] = mean_sh
            proto_sz[k] = mean_sz

    assign = _initialize_assignment(ctx)

    components = _build_overlap_components(
        ctx.objs,
        ctx.masks_u8,
        ctx.dilated_masks_u8,
        ctx.config,
    )

    comp_forced_group = _apply_component_constraints(
        components,
        forced,
        assign,
        ctx, 
    )

    return GroupingState(
        assign=assign,
        proto_sh=proto_sh,
        proto_sz=proto_sz,
        anchor=anchor,
        components=components,
        comp_forced_group=comp_forced_group,
    )

def _initialize_assignment(ctx: GroupingContext) -> np.ndarray:
    N = len(ctx.objs)
    assign = np.zeros(N, np.int32)

    for i in range(N):
        assign[i] = int(np.argmin(ctx.dpos_mat[i]))

    return assign

def _select_anchors(ctx: GroupingContext):
    K = len(ctx.qrs)

    anchor = [None] * K
    forced = {}
    used = set()

    for k, q in enumerate(ctx.qrs):
        x, y = _qr_to_pixel(q, ctx.W, ctx.H)

        inside = _objects_in_bbox(x, y, ctx.objs, ctx.MASKS, used, ctx.config)

        if len(inside) == 1:
            i = inside[0]

        elif len(inside) > 1:
            i = _best_object(inside, k, ctx)

        else:
            i = _closest_object(k, ctx, used)

        anchor[k] = i

        if i is not None:
            forced[i] = k
            if ctx.config.enforce_unique_anchor:
                used.add(ctx.objs[i]["id"])

    return anchor, forced

def _qr_to_pixel(q, W, H):
    qx, qy = q["center"]
    return (
        int(np.clip(round(qx), 0, W - 1)),
        int(np.clip(round(qy), 0, H - 1)),
    )

def _objects_in_bbox(x, y, objs, masks, used, config):
    inside = []

    for i, mk in enumerate(masks):
        if mk is None:
            continue

        if config.enforce_unique_anchor and objs[i]["id"] in used:
            continue

        bx1, by1, bx2, by2 = objs[i]["bbox"]
        if bx1 <= x <= bx2 and by1 <= y <= by2:
            inside.append(i)

    return inside

def _best_object(candidates, k, ctx: GroupingContext):
    return min(
        candidates,
        key=lambda i: (
            ctx.dpos_mat[i, k],
            -float(np.sum(ctx.masks_u8[i])) if ctx.masks_u8[i] is not None else 0.0,
        ),
    )

def _closest_object(k, ctx: GroupingContext, used):
    best, bestv = None, None

    for i, o in enumerate(ctx.objs):
        if ctx.config.enforce_unique_anchor and o["id"] in used:
            continue

        v = ctx.dpos_mat[i, k]

        if bestv is None or v < bestv:
            best, bestv = i, v

    return best

def _precompute_dpos(objs, qrs, DT, W, H, config):
    N, K = len(objs), len(qrs)
    mat = np.zeros((N, K), dtype=np.float32)

    for i in range(N):
        for k, q in enumerate(qrs):
            mat[i, k] = _dpos(i, q, DT, W, H, config)

    return mat

_SILHOUETTE_SIZE = 96  # scale 0.22 below fits objects up to ~20:1 (long pens) without clipping


def _canonical_silhouette(contour):
    """Contour rotated onto its main axis and scaled to a fixed area, drawn on a small canvas."""
    m = cv2.moments(contour)
    if m["m00"] <= 0:
        return None
    cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    cov = np.array([[m["mu20"], m["mu11"]], [m["mu11"], m["mu02"]]]) / m["m00"]
    _, vecs = np.linalg.eigh(cov)
    rot = vecs[:, ::-1].T  # rows: main axis, minor axis
    pts = (contour.reshape(-1, 2).astype(np.float64) - (cx, cy)) @ rot.T
    pts *= (_SILHOUETTE_SIZE * 0.22) / np.sqrt(m["m00"])  # equal area for every object
    canvas = np.zeros((_SILHOUETTE_SIZE, _SILHOUETTE_SIZE), np.uint8)
    # centre on the canvas' symmetry centre, so mirrored copies line up exactly
    centre = (_SILHOUETTE_SIZE - 1) / 2
    cv2.fillPoly(canvas, [np.round(pts + centre).astype(np.int32)], 1)
    return canvas.astype(bool)


def _silhouette_distance(a, b):
    """1 - IoU of two canonical silhouettes, best over mirror images and turns in 15 deg steps
    (the axis sign is arbitrary, and for round or square objects the main axis is too)."""
    best = 0.0
    centre = ((_SILHOUETTE_SIZE - 1) / 2, (_SILHOUETTE_SIZE - 1) / 2)
    b8 = b.astype(np.uint8)
    turned = [b8] + [
        cv2.warpAffine(b8, cv2.getRotationMatrix2D(centre, angle, 1.0), b8.shape[::-1], flags=cv2.INTER_NEAREST)
        for angle in (15, 30, 45, 60, 75)
    ]
    variants = []
    for t in turned:
        t = t.astype(bool)
        mirrors = (t, t[:, ::-1], t[::-1, :], t[::-1, ::-1])
        variants += list(mirrors) + [np.rot90(v) for v in mirrors]
    for f in variants:
        union = np.count_nonzero(a | f)
        if union:
            best = max(best, np.count_nonzero(a & f) / union)
    return 1.0 - best


_SHAPE_CACHE = {}  # tuning re-groups the same objects many times; the shape matrix only depends on contours


def _cached_matchshape_matrix(contours):
    key = tuple(id(c) for c in contours)
    hit = _SHAPE_CACHE.get(key)
    # keep references to the contours so their ids cannot be reused while cached
    if hit is not None and all(a is b for a, b in zip(hit[0], contours)):
        return hit[1]
    mat = _precompute_matchshape_matrix(contours)
    if len(_SHAPE_CACHE) > 512:
        _SHAPE_CACHE.clear()
    _SHAPE_CACHE[key] = (list(contours), mat)
    return mat


def _precompute_matchshape_matrix(contours):
    # shape distance in [0, 1], independent of position, rotation and size.
    # Replaces cv2.matchShapes (I1), whose values exploded for elongated objects (0.5 ... 65 for the same item).
    n = len(contours)
    mat = np.full((n, n), np.nan, dtype=np.float32)
    silhouettes = [_canonical_silhouette(c) if c is not None else None for c in contours]

    for i in range(n):
        mat[i, i] = 0.0
        if silhouettes[i] is None:
            continue
        for j in range(i + 1, n):
            if silhouettes[j] is None:
                continue
            d = _silhouette_distance(silhouettes[i], silhouettes[j])
            mat[i, j] = d
            mat[j, i] = d

    return mat

def _precompute_mask_variants(masks, touch_margin):
    kernel = None
    if touch_margin > 0:
        kernel = np.ones((2 * touch_margin + 1, 2 * touch_margin + 1), np.uint8)

    masks_u8 = []
    dilated_masks_u8 = []

    for m in masks:
        if m is None:
            masks_u8.append(None)
            dilated_masks_u8.append(None)
            continue

        mu8 = m.astype(np.uint8)
        masks_u8.append(mu8)

        if kernel is not None:
            dilated_masks_u8.append(cv2.dilate(mu8, kernel, iterations=1))
        else:
            dilated_masks_u8.append(mu8)

    return masks_u8, dilated_masks_u8

def _extract_features(
    objs: List[Dict[str, Any]],
    config: GroupingConfig,
):
    SH = np.stack([o["shape_feat"] for o in objs], axis=0).astype(np.float32)
    SZ = np.stack([o["size_feat"] for o in objs], axis=0).astype(np.float32)
    DT = [o["dist_tf"] for o in objs]
    CNT = [o.get("contour") for o in objs]
    MASKS = [o.get("mask") for o in objs]

    masks_u8, dilated_masks_u8 = _precompute_mask_variants(
        MASKS,
        touch_margin=int(config.touch_margin),
    )

    matchshape_mat = _cached_matchshape_matrix(CNT)

    return SH, SZ, DT, CNT, MASKS, masks_u8, dilated_masks_u8, matchshape_mat

def _normalize_shape_features(
    SH: np.ndarray,
    config: GroupingConfig,
) -> np.ndarray:
    if not config.enable_shape_normalization:
        return SH.copy()

    SHm = SH.mean(axis=0, keepdims=True)
    SHs = SH.std(axis=0, keepdims=True) + 1e-6
    return (SH - SHm) / SHs