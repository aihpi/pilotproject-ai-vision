"""Appearance-first assignment (assign_mode "appearance").

Inventory assumption: one code = one material, and different materials in the same image look
different. So the objects are first clustered by appearance into as many clusters as there are materials
(distinct code texts), and only then each cluster is matched to a material by proximity (Hungarian
assignment). Proximity alone decides only when clustering is not meaningful (one material, or not more
objects than materials).

Appearance = weighted sum of pairwise distances (config.cluster_weights = colour, shape, size, edges):
  colour: mean Lab / (25, 12, 12) - chroma counts twice as much as lightness (shading changes lightness)
  shape:  3 x (1 - IoU) of the PCA-aligned, area-normalised silhouettes (independent of pose and size)
  size:   |log area ratio|
  edges:  L1 distance of the inner-line feature (features/edges.py)
The raw scales differ between setups (colour distances are much larger on colourful items than on grey
metal), so a weight is relative to that; switch features per setup rather than fine-tuning numbers.
Clustering is k-medoids with a deterministic start (PAM BUILD), so the same image always gives the same result.
"""
from typing import Any, Dict, List

import numpy as np
from scipy.optimize import linear_sum_assignment

from .state import _dpos, _canonical_silhouette, _silhouette_distance

_LAB_SCALE = np.array([25.0, 12.0, 12.0], np.float32)


def assign_by_appearance(objs: List[Dict[str, Any]], qrs: List[Dict[str, Any]], W: int, H: int, config):
    groups = [{"qr": q, "items": []} for q in qrs]
    if not qrs:
        return {"groups": [{"qr": None, "items": list(objs)}], "rejected": []}
    if not objs:
        return {"groups": groups, "rejected": []}

    # normalised distance object -> code (same measure as the iterative assignment)
    dist = np.array([[_dpos(0, q, [o["dist_tf"]], W, H, config) for q in qrs] for o in objs])

    # one material per code text: several codes with the same text share one cluster
    texts = []
    for q in qrs:
        t = q.get("text") or id(q)
        if t not in texts:
            texts.append(t)
    codes_of = [[k for k, q in enumerate(qrs) if (q.get("text") or id(q)) == t] for t in texts]
    # distance object -> material = distance to its nearest code of that material
    dist_m = np.stack([dist[:, ks].min(axis=1) for ks in codes_of], axis=1)
    K = len(texts)

    def add(i, m):
        ks = codes_of[m]
        groups[ks[int(np.argmin(dist[i, ks]))]]["items"].append(objs[i])

    if K == 1 or len(objs) <= K:
        if K > 1 and config.min_one_per_code:
            # setup rule: every code has at least one object -> one object per material, chosen jointly
            # so that the total distance is smallest (instead of each object taking its nearest code)
            rows, cols = linear_sum_assignment(dist_m)
            for i, m in zip(rows, cols):
                add(i, m)
            return {"groups": groups, "rejected": []}
        for i in range(len(objs)):
            add(i, int(np.argmin(dist_m[i])))
        return {"groups": groups, "rejected": []}

    weights = tuple(config.cluster_weights)
    if len(weights) != 4 or not any(weights):
        weights = (1.0, 0.0, 0.0, 0.0)  # invalid or all off: fall back to colour
    D = appearance_distances(objs, weights, config)
    labels = _kmedoids(D, K)
    clarity = _silhouettes(D, labels)  # how clearly each object belongs to its cluster

    # cluster -> material: minimise the mean distance of the cluster members to the material's codes
    cost = np.full((K, K), 1e6)
    for c in range(K):
        members = labels == c
        if members.any():
            cost[c] = dist_m[members].mean(axis=0)
    rows, cols = linear_sum_assignment(cost)
    cluster_to_material = dict(zip(rows, cols))

    material = [int(cluster_to_material[c]) for c in labels]
    if config.min_one_per_code:
        # identical-looking objects can leave a cluster empty; give an empty material the nearest object
        # from a material that has more than one
        for m in range(K):
            if m in material:
                continue
            donors = [i for i in range(len(objs)) if material.count(material[i]) > 1]
            if donors:
                material[min(donors, key=lambda i: dist_m[i, m])] = m
    for i, m in enumerate(material):
        add(i, m)
    return {"groups": groups, "rejected": [],
            "clarity": {objs[i]["id"]: float(clarity[i]) for i in range(len(objs))}}


def _silhouettes(D, labels):
    """Silhouette coefficient per object: (b - a) / max(a, b), a = mean distance to its own cluster,
    b = mean distance to the nearest other cluster. > 0.5 clearly separated, < 0.25 no real separation
    (Kaufman & Rousseeuw). Objects alone in their cluster get 0 (no evidence either way)."""
    n = len(D)
    out = np.zeros(n)
    for i in range(n):
        own = (labels == labels[i]) & (np.arange(n) != i)
        if not own.any():
            continue
        a = D[i, own].mean()
        others = [D[i, labels == c].mean() for c in set(labels.tolist()) if c != labels[i]]
        if not others:
            continue
        b = min(others)
        out[i] = (b - a) / max(a, b, 1e-9)
    return out


def colour_of(o, config):
    return o["lab_robust"] if getattr(config, "robust_colour", False) and "lab_robust" in o else o["lab"]


def appearance_distances(objs, weights, config=None):
    wc, ws, wa, we = weights
    col = [colour_of(o, config) for o in objs]
    n = len(objs)
    D = np.zeros((n, n))
    sil = [_canonical_silhouette(o["contour"]) if (ws and o.get("contour") is not None) else None for o in objs]
    for i in range(n):
        for j in range(i):
            d = 0.0
            if wc:
                d += wc * float(np.linalg.norm((col[i] - col[j]) / _LAB_SCALE))
            if ws:
                d += ws * (3.0 * _silhouette_distance(sil[i], sil[j]) if sil[i] is not None and sil[j] is not None else 3.0)
            if wa:
                d += wa * abs(float(np.log(max(objs[i]["area"], 1) / max(objs[j]["area"], 1))))
            if we:
                d += we * float(np.abs(objs[i]["edge_feat"] - objs[j]["edge_feat"]).sum())
            D[i, j] = D[j, i] = d
    return D


def _kmedoids(D, K, iters=50):
    """k-medoids: deterministic BUILD start (greedy medoids that lower the total cost most), then
    alternate assignment / medoid update until stable."""
    n = len(D)
    medoids = [int(np.argmin(D.sum(1)))]
    while len(medoids) < K:
        nearest = D[:, medoids].min(1)
        gain = [np.maximum(nearest - D[:, c], 0).sum() if c not in medoids else -1.0 for c in range(n)]
        medoids.append(int(np.argmax(gain)))
    for _ in range(iters):
        labels = np.argmin(D[:, medoids], axis=1)
        new = []
        for k in range(K):
            members = np.flatnonzero(labels == k)
            new.append(int(members[np.argmin(D[np.ix_(members, members)].sum(1))]) if len(members) else medoids[k])
        if new == medoids:
            break
        medoids = new
    return np.argmin(D[:, medoids], axis=1)
