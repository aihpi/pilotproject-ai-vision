import cv2
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
import numpy as np
import random
import matplotlib.pyplot as plt
from pathlib import Path

def foreground_from_image(image_bgr):
    sam_masks, image_rgb = generate_sam_masks(
    image_bgr=image_bgr,
    checkpoint_path="sam_vit_b_01ec64.pth")

    sam_masks_filtered = filter_and_nms(sam_masks, image_rgb.shape[:2])

    #print("filtered: ",len(sam_masks_filtered))

    #sam_masks_filtered_merged = merge_masks(image_bgr, sam_masks_filtered, touch_th=0.2)

    #print("filtered and merged: ",len(sam_masks_filtered_merged))

    final_masks = masks_to_objects(
    sam_masks_filtered,
    close_k=5,      # Schatten-Lücken schließen
    min_area=300    # Noise raus
    )

    return final_masks, image_rgb


def compute_and_save_static_background(
    path_to_images,
    foreground_from_image,
    out_path="02_backend/data/outputs/static_bg.npy",
    x=30,
    ratio=0.9,
    ext="*.png"
    ):

    cnt = None
    n = 0

    for p in sorted(Path(path_to_images).glob(ext)):
        if n >= x:
            break

        img = cv2.imread(str(p))
        if img is None:
            continue

        fg = foreground_from_image(img).astype(bool)

        if cnt is None:
            cnt = np.zeros_like(fg, dtype=np.uint16)

        cnt += fg.astype(np.uint16)
        n += 1

    if n == 0:
        raise ValueError("No valid images found")

    static_bg = cnt >= int(ratio * n)
    np.save(out_path, static_bg.astype(np.uint8))
    cnt = None
    n = 0

    images = cv2.imread(str(path_to_images))
    for img in images:
        if n >= x:
            break

        fg = foreground_from_image(img).astype(bool)

        if cnt is None:
            cnt = np.zeros_like(fg, dtype=np.uint16)

        cnt += fg.astype(np.uint16)
        n += 1

    if n == 0:
        raise ValueError("No images provided")

    static_bg = cnt >= int(ratio * n)
    np.save(out_path, static_bg.astype(np.uint8))

    print(f"[OK] Static background saved to {out_path} (frames used: {n})")

def masks_to_objects(masks, close_k=5, min_area=300):
    fg = np.zeros_like(masks[0], np.uint8)
    for m in masks: fg |= m.astype(np.uint8)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
    fg = cv2.morphologyEx(fg*255, cv2.MORPH_CLOSE, k) > 0

    n, lab = cv2.connectedComponents(fg.astype(np.uint8))
    objs = [(lab == i) for i in range(1, n) if np.count_nonzero(lab == i) >= min_area]
    return objs

def merge_masks(img_bgr, masks, dilate=1, color_th=14, bbox_iou_th=0.05, touch_th=0.1):
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*dilate+1,)*2)

    yx = [np.where(m) for m in masks]
    bb = [(x.min(),y.min(),x.max()+1,y.max()+1) for y,x in yx]
    area = [len(x) for _,x in yx]
    col = [lab[m].mean(0) for m in masks]
    dm  = [(cv2.dilate(m.astype(np.uint8)*255,k)>0) for m in masks]

    def biou(a,b):
        w=max(0,min(a[2],b[2])-max(a[0],b[0])); h=max(0,min(a[3],b[3])-max(a[1],b[1]))
        inter=w*h; 
        return 0 if inter==0 else inter/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)

    p=list(range(len(masks)))
    f=lambda i: i if p[i]==i else f(p[i])

    for i in range(len(masks)):
        for j in range(i+1,len(masks)):
            if biou(bb[i],bb[j])<bbox_iou_th: continue
            t=np.count_nonzero(dm[i]&masks[j])
            if t/ max(1,min(area[i],area[j]))<touch_th: continue
            if np.linalg.norm(col[i]-col[j])<color_th: p[f(j)]=f(i)

    out={}
    for i,m in enumerate(masks):
        out.setdefault(f(i),np.zeros_like(m,bool))
        out[f(i)]|=m
    return list(out.values())

def touches_border(mask, margin=0):
    h, w = mask.shape
    if margin > 0:
        return (
            mask[:margin, :].any() or
            mask[-margin:, :].any() or
            mask[:, :margin].any() or
            mask[:, -margin:].any()
        )
    return (
        mask[0, :].any() or
        mask[-1, :].any() or
        mask[:, 0].any() or
        mask[:, -1].any()
    )

def mask_iou(a, b):
    inter = np.count_nonzero(a & b)
    union = np.count_nonzero(a | b)
    return inter / union if union else 0.0

def filter_and_nms(
    sam_masks,
    image_shape,
    min_area=300,
    max_area_ratio=0.6,
    min_stability=0.85,
    iou_thresh=0.85,
    drop_border=True,
    border_margin=10,
):
    H, W = image_shape
    max_area = max_area_ratio * H * W

    # 1) Filter
    masks = []
    for m in sam_masks:
        mask = m["segmentation"].astype(bool)
        area = m["area"]
        if area < min_area or area > max_area:
            continue
        if m.get("stability_score", 1.0) < min_stability:
            continue
        if drop_border and touches_border(mask, border_margin):
            continue 
        masks.append(mask)

    # 2) NMS (Duplikate entfernen)
    keep = []
    for m in masks:
        if all(mask_iou(m, k) < iou_thresh for k in keep):
            keep.append(m)

    return keep


def resize_max_side(image_rgb, max_side=1536):
    h, w = image_rgb.shape[:2]
    s = max_side / max(h, w)
    if s >= 1.0:
        return image_rgb, 1.0
    small = cv2.resize(image_rgb, (int(w*s), int(h*s)), interpolation=cv2.INTER_AREA)
    return small, s

def upscale_mask(mask_small, out_h, out_w):
    m = mask_small.astype(np.uint8) * 255
    m_up = cv2.resize(m, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
    return (m_up > 0)

def generate_sam_masks(
    image_bgr,
    checkpoint_path: str,
    model_type: str = "vit_b",
    device: str = "cpu",
    points_per_side: int = 32,
    pred_iou_thresh: float = 0.80,
    stability_score_thresh: float = 0.85,
    min_mask_region_area: int = 150,
):
    # BGR → RGB
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
      
    # Load SAM model
    sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
    sam.to(device=device)

    # Automatic Mask Generator
    mask_generator = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=points_per_side,
        pred_iou_thresh=pred_iou_thresh,
        stability_score_thresh=stability_score_thresh,
        min_mask_region_area=min_mask_region_area,
    )

    small, s = resize_max_side(image_rgb, max_side=1536)
    # Generate masks
    sam_masks = mask_generator.generate(small)#image_rgb

    H, W = image_rgb.shape[:2]
    for m in sam_masks:
        m["segmentation"] = upscale_mask(m["segmentation"], H, W)
        #x, y, w, h = m["bbox"]
        #m["bbox"] = [x/s, y/s, w/s, h/s]

    return sam_masks, image_rgb


def visualize_and_format_masks(
    image_rgb: np.ndarray,
    sam_masks: list,
    alpha: float = 0.5,
    seed: int = 42,
):
    random.seed(seed)

    overlay = image_rgb.copy().astype(float)

    for mask in sam_masks:
        mask = mask.astype(bool)
        color = np.array([random.randint(0, 255) for _ in range(3)], dtype=float)
        overlay[mask] = (1 - alpha) * overlay[mask] + alpha * color

    plt.imshow(overlay.astype(np.uint8))
    plt.axis("off")
    plt.show()

def segment_objects(
    image_bgr,
):
    final_masks, image_rgb = foreground_from_image(image_bgr)
    print("Foreground mask done")
    path_to_images = "02_backend/data/images"
    #compute_and_save_static_background(path_to_images, foreground_from_image)
    #static_bg = np.load("02_backend/data/outputs/static_bg.npy").astype(bool)
    #final_mask = final_masks & (~static_bg)

    print("mask to object: ", len(final_masks))
    return final_masks, image_rgb