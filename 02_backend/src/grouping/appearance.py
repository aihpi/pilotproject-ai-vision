"""Appearance-first assignment (assign_mode "appearance").

Inventory assumption: one code = one material, and different materials in the same image differ in
colour. So the objects are first clustered by colour into as many clusters as there are codes, and only
then each cluster is matched to a code by proximity (Hungarian assignment). Proximity alone decides only
when clustering is not meaningful (one code, or not more objects than codes).

Colour features: mean Lab with chroma (a, b) weighted twice as much as lightness, because shading on a
surface changes lightness more than hue.
"""
from typing import Any, Dict, List

import numpy as np
from scipy.optimize import linear_sum_assignment

from .state import _dpos

_LAB_SCALE = np.array([25.0, 12.0, 12.0], np.float32)


def assign_by_appearance(objs: List[Dict[str, Any]], qrs: List[Dict[str, Any]], W: int, H: int, config):
    groups = [{"qr": q, "items": []} for q in qrs]
    if not qrs:
        return {"groups": [{"qr": None, "items": list(objs)}], "rejected": []}
    if not objs:
        return {"groups": groups, "rejected": []}

    # normalised distance object -> code (same measure as the iterative assignment)
    dist = np.array([[_dpos(0, q, [o["dist_tf"]], W, H, config) for q in qrs] for o in objs])
    K = len(qrs)

    if K == 1 or len(objs) <= K:
        for i, o in enumerate(objs):
            groups[int(np.argmin(dist[i]))]["items"].append(o)
        return {"groups": groups, "rejected": []}

    X = np.stack([o["lab"] / _LAB_SCALE for o in objs])
    labels = _kmeans(X, K, seed=config.cluster_seed)

    # cluster -> code: minimise the mean distance of the cluster members to the code
    cost = np.full((K, K), 1e6)
    for c in range(K):
        members = labels == c
        if members.any():
            cost[c] = dist[members].mean(axis=0)
    rows, cols = linear_sum_assignment(cost)
    cluster_to_code = dict(zip(rows, cols))

    for o, c in zip(objs, labels):
        groups[cluster_to_code[c]]["items"].append(o)
    return {"groups": groups, "rejected": []}


def _kmeans(X, K, seed=0, restarts=10, iters=50):
    """Plain k-means with k-means++-style spread starts; deterministic for a given seed."""
    rng = np.random.default_rng(seed)
    best_sse, best_labels = None, None
    for _ in range(restarts):
        centres = [X[rng.integers(len(X))]]
        for _ in range(1, K):
            d2 = np.min(((X[:, None] - np.array(centres)[None]) ** 2).sum(-1), axis=1)
            p = d2 / d2.sum() if d2.sum() > 0 else None
            centres.append(X[rng.choice(len(X), p=p)])
        centres = np.array(centres)
        for _ in range(iters):
            labels = np.argmin(((X[:, None] - centres[None]) ** 2).sum(-1), axis=1)
            new = np.array([X[labels == k].mean(0) if (labels == k).any() else centres[k] for k in range(K)])
            if np.allclose(new, centres):
                break
            centres = new
        sse = float(((X - centres[labels]) ** 2).sum())
        if best_sse is None or sse < best_sse:
            best_sse, best_labels = sse, labels
    return best_labels
