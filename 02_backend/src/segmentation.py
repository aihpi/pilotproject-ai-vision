import numpy as np
import torch
import cv2
from PIL import Image
from transformers import Sam3Model, Sam3Processor

# -------segmentation.py--------
_SAM3={"m":None,"p":None}
def sam3_init(device="cpu", model_id="facebook/sam3"):
    if _SAM3["m"] is None:
        _SAM3["m"]=Sam3Model.from_pretrained(model_id).to(device)
        _SAM3["p"]=Sam3Processor.from_pretrained(model_id)
    return _SAM3["m"], _SAM3["p"]
def iou(a,b):
    inter=np.count_nonzero(a&b); uni=np.count_nonzero(a|b)
    return inter/uni if uni else 0.0
def nms(masks, scores, iou_th=0.85):
    if not masks: return []
    idx=sorted(range(len(masks)), key=lambda i: float(scores[i]), reverse=True)
    keep=[]
    for i in idx:
        m=masks[i]
        if all(iou(m,k)<iou_th for k in keep): keep.append(m)
    return keep
@torch.inference_mode()
def sam3_raw(
    rgb,
    prompts=("machine parts",),
    score_th=0.3,
    mask_th=0.4,
    device="cpu",
):
    """All SAM3 instance masks with their scores, before any size filter or NMS (cacheable)."""
    m, p = sam3_init(device=device)
    H, W = rgb.shape[:2]
    pil = Image.fromarray(rgb)

    raw = []
    for t in prompts:
        inputs = p(images=pil, text=t, return_tensors="pt").to(device)
        out = m(**inputs)
        r = p.post_process_instance_segmentation(
            out,
            threshold=score_th,
            mask_threshold=mask_th,
            target_sizes=[(H, W)]
        )[0]

        masks  = r["masks"].cpu().numpy().astype(bool)
        scores = r["scores"].cpu().numpy().astype(float)
        raw.extend((mm, float(sc)) for mm, sc in zip(masks, scores))
    return raw


def filter_masks(
    raw,
    H,
    W,
    min_area_frac=0.0005,
    max_area_frac=0.40,   # drop masks larger than this fraction of the image
    max_box_frac=0.95,    # drop masks whose bbox spans too much of the image
    nms_iou=0.85,
):
    """Size filter, then NMS on the remaining masks. H, W: size of the image SAM saw.
    Returns kept masks, their scores, and the dropped masks."""
    kept, kept_sc, dropped = [], [], []
    for mm, sc in raw:
        area = int(mm.sum())
        if area < min_area_frac*H*W or area > int(max_area_frac * H * W):
            dropped.append(mm)
            continue

        ys, xs = np.where(mm)
        if len(xs) == 0:
            dropped.append(mm)
            continue
        bw = int(xs.max() - xs.min() + 1)
        bh = int(ys.max() - ys.min() + 1)
        # a mask reaching (almost) across the whole image is the sheet, the tray or a tray wall;
        # 0.95 instead of 0.90 keeps a large object lying diagonally (a stocking spanning 92 % of the height)
        if bw > max_box_frac * W or bh > max_box_frac * H:
            dropped.append(mm)
            continue

        kept.append(mm)
        kept_sc.append(float(sc))

    order = sorted(range(len(kept)), key=lambda i: kept_sc[i], reverse=True)
    out, out_sc = [], []
    for i in order:
        if all(iou(kept[i], k) < nms_iou for k in out):
            out.append(kept[i])
            out_sc.append(kept_sc[i])
    return out, out_sc, dropped


def sam3_masks(
    rgb,
    prompts=("machine parts",),
    score_th=0.3,
    mask_th=0.4,
    min_area_frac=0.0005,
    max_area_frac=0.40,
    max_box_frac=0.95,
    nms_iou=0.85,
    device="cpu",
):
    H, W = rgb.shape[:2]
    raw = sam3_raw(rgb, prompts=prompts, score_th=score_th, mask_th=mask_th, device=device)
    kept, _, dropped = filter_masks(raw, H, W, min_area_frac, max_area_frac, max_box_frac, nms_iou)
    return kept, dropped
def hard_merge_overlaps(bgr, masks, overlap_th=0.80, color_far_th=22.0):
    if len(masks)<=1: return masks
    lab=cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    n=len(masks)
    area=np.array([m.sum() for m in masks],np.int64)
    col = [
        lab[m].mean(axis=0).astype(np.float32) if np.any(m) else np.zeros(3, np.float32)
        for m in masks
    ]
    parent=list(range(n))
    def f(i):
        while parent[i]!=i: parent[i]=parent[parent[i]]; i=parent[i]
        return i
    def u(a,b):
        ra,rb=f(a),f(b)
        if ra!=rb: parent[rb]=ra
    for i in range(n):
        for j in range(i+1,n):
            inter=np.count_nonzero(masks[i]&masks[j])
            if not inter: continue
            ov=inter/max(1,min(area[i],area[j]))
            #if ov<overlap_th: continue
            #if np.linalg.norm(col[i]-col[j])>=color_far_th: u(i,j)
            if ov >= overlap_th:
                u(i, j)
    out={}
    for i,m in enumerate(masks):
        r=f(i); out.setdefault(r, np.zeros_like(m,bool)); out[r]|=m
    return list(out.values())

def resolve_containment(masks, contain_th=0.80, occluders=(), min_child_frac=0.10, touch_px=3):
    """Containment tree instead of transitive union (merge_mode "tree").

    A child lies in a parent if at least contain_th of the child is inside it; each child belongs to its
    smallest parent; parents are decided bottom-up, so nested masks are handled level by level.
    Per parent:
      - >= 2 disjoint, substantial children (each >= min_child_frac of the parent) -> several objects:
        keep the children, drop the parent. Exception (occlusion): the children do not touch and the gap
        between them is mostly covered by another mask (e.g. a QR card on top) -> one occluded object.
      - otherwise -> one object made of fragments: parent and children are joined (as the old union).
    Returns (masks, ambiguous): ambiguous[i] is True where a "several objects" decision was made,
    so the UI can ask for a check.
    """
    n = len(masks)
    if n <= 1:
        return list(masks), [False] * n
    masks = [m.astype(bool) for m in masks]
    area = np.array([int(m.sum()) for m in masks])

    # smallest parent per child
    parent = [-1] * n
    for c in range(n):
        best = -1
        for p in range(n):
            if p == c or area[p] <= area[c]:
                continue
            if np.count_nonzero(masks[c] & masks[p]) >= contain_th * area[c]:
                if best < 0 or area[p] < area[best]:
                    best = p
        parent[c] = best

    alive = [True] * n
    ambiguous = [False] * n
    kernel = np.ones((2 * touch_px + 1, 2 * touch_px + 1), np.uint8)
    occluders = [o.astype(bool) for o in occluders]

    for p in sorted(range(n), key=lambda i: area[i]):  # bottom-up
        kids = [c for c in range(n) if parent[c] == p and alive[c]]
        if not kids:
            continue
        # greedy set of mutually disjoint, substantial children, largest first
        # children already decided as separate objects at a lower level count regardless of size:
        # a mask around confirmed separate objects is a container
        chosen = []
        for c in sorted(kids, key=lambda i: (not ambiguous[i], -area[i])):
            if area[c] < min_child_frac * area[p] and not ambiguous[c]:
                continue
            if all(np.count_nonzero(masks[c] & masks[d]) < 0.2 * min(area[c], area[d]) for d in chosen):
                chosen.append(c)

        several = len(chosen) >= 2
        if several:
            # masks that contain the parent (tray, box, table) cannot be the object lying on top
            outside = np.zeros_like(masks[p])
            for o in occluders:
                if np.count_nonzero(o & masks[p]) < contain_th * area[p]:
                    outside |= o
            if _occluded_gap(masks, chosen, p, outside, kernel):
                several = False

        if several:
            alive[p] = False
            for c in chosen:
                ambiguous[c] = True
                parent[c] = parent[p]  # the next mask up still has to decide about them
            # leftover children: a small piece of a chosen child joins it; anything else (a separate
            # small mask, or a substantial mask overlapping a chosen one = overlapping objects) stays
            # an object of its own, flagged like the others
            for c in kids:
                if c in chosen:
                    continue
                target = max(chosen, key=lambda d: np.count_nonzero(masks[c] & masks[d]))
                small = area[c] < min_child_frac * area[p]
                # a piece lies mostly inside the chosen child; touching by a few pixels is a neighbour
                if small and np.count_nonzero(masks[c] & masks[target]) >= 0.5 * area[c]:
                    masks[target] = masks[target] | masks[c]
                    alive[c] = False
                else:
                    ambiguous[c] = True
                    parent[c] = parent[p]
        else:
            for c in kids:
                masks[p] = masks[p] | masks[c]
                alive[c] = False
                ambiguous[p] = ambiguous[p] or ambiguous[c]

    out = [m for m, a in zip(masks, alive) if a]
    amb = [f for f, a in zip(ambiguous, alive) if a]
    return out, amb


def _occluded_gap(masks, chosen, parent, other_union, kernel):
    """True if the children do not touch each other and the gap between them is mostly covered
    by a mask that is not part of this family (an object lying on top). Gap pixels that the parent
    itself covers do not count, so this needs a parent mask with a hole where the occluder lies."""
    for i, a in enumerate(chosen):
        grown = cv2.dilate(masks[a].astype(np.uint8), kernel) > 0
        if any(np.count_nonzero(grown & masks[b]) for b in chosen[i + 1:]):
            return False  # children touch: no gap to explain
    union = np.zeros_like(masks[parent])
    for c in chosen:
        union |= masks[c]
    pts = cv2.findNonZero(union.astype(np.uint8))
    if pts is None:
        return False
    hull = np.zeros(union.shape, np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(pts), 1)
    gap = (hull > 0) & ~union
    if not gap.any():
        return False
    family = masks[parent].copy()
    for c in chosen:
        family |= masks[c]
    occluder = other_union & ~family
    return np.count_nonzero(gap & occluder) >= 0.5 * np.count_nonzero(gap)
