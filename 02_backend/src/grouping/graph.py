import numpy as np
import cv2
from typing import List

from config import GroupingConfig
from features.utils import mask_fill_ratio

def _precompute_contacts(masks_u8, dilated_masks_u8):
    n = len(masks_u8)
    contacts = [[] for _ in range(n)]

    for i in range(n):
        mi = masks_u8[i]
        if mi is None:
            continue

        for j in range(i + 1, n):
            mj = masks_u8[j]
            if mj is None:
                continue

            contact = np.count_nonzero(dilated_masks_u8[i] & mj)
            if contact > 0:
                contacts[i].append((j, contact))
                contacts[j].append((i, contact))

    return contacts

def _build_overlap_components(
    objs,
    masks_u8,
    dilated_masks_u8,
    config: GroupingConfig,
):
    n = len(objs)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # --- fill ratios ---
    fill_ratios = [
        mask_fill_ratio(objs[i], masks_u8[i]) for i in range(n)
    ]

    for i in range(n):
        bi = objs[i]["bbox"]

        for j in range(i + 1, n):
            bj = objs[j]["bbox"]

            # --- bbox skip ---
            if (
                bi[2] < bj[0] - config.touch_margin
                or bj[2] < bi[0] - config.touch_margin
                or bi[3] < bj[1] - config.touch_margin
                or bj[3] < bi[1] - config.touch_margin
            ):
                continue

            mi = masks_u8[i]
            mj = masks_u8[j]

            if mi is None or mj is None:
                continue

            linked = False

            # --- echte Überlappung ---
            inter = np.count_nonzero((mi > 0) & (mj > 0))
            if inter > config.min_overlap_pixels:
                linked = True

            # --- touch (dilatation) ---
            if not linked:
                contact = np.count_nonzero((dilated_masks_u8[i] > 0) & (mj > 0))
                if contact > config.min_overlap_pixels:
                    linked = True

            if not linked:
                continue

            # --- fill ratio filter ---
            if (
                fill_ratios[i] < config.min_fill_ratio
                or fill_ratios[j] < config.min_fill_ratio
            ):
                continue

            union(i, j)

    comps = {}
    for i in range(n):
        r = find(i)
        comps.setdefault(r, []).append(i)

    return list(comps.values())

def touch_strength_to_group(i, idxk, masks_u8):
    mi = masks_u8[i]
    if mi is None:
        return 0.0
    
    kernel = np.ones((3, 3), np.uint8)
    border = cv2.morphologyEx(mi, cv2.MORPH_GRADIENT, kernel) > 0

    border_dil = cv2.dilate(border.astype(np.uint8), kernel, iterations=2) > 0

    contact = np.zeros_like(border_dil, dtype=bool)

    for j in idxk:
        if i == j:
            continue
        mj = masks_u8[j]
        if mj is None:
            continue
        contact |= (border_dil & (mj > 0))

    num_labels, labels = cv2.connectedComponents(contact.astype(np.uint8))

    if num_labels <= 1:
        return 0.0

    sizes = [(labels == k).sum() for k in range(1, num_labels)]
    max_comp = max(sizes)

    border_len = max(1, int(np.count_nonzero(border)))
    return max_comp / border_len

def _compute_touch_state(i, idxk, masks_u8, config):
    score = touch_strength_to_group(i, idxk, masks_u8)

    return {
        "score": score,
        "touches": score > config.min_touch_threshold,
        "strong": score >= config.strong_touch_threshold,
    }

def _neighbor_group_bias(i, k, assign, contacts):
    total = sum(contact for _, contact in contacts[i])
    if total == 0:
        return 0.0

    votes = sum(
        contact
        for j, contact in contacts[i]
        if assign[j] == k
    )

    return votes / total