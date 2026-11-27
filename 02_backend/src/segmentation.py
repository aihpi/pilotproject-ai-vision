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
    max_box_frac=0.90,    # drop masks whose bbox spans too much of the image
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
    max_box_frac=0.90,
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