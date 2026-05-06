import numpy as np
from typing import Any, Dict, List, Optional

from config import GroupingConfig
from .graph import _neighbor_group_bias

def _refine_assignments(state, ctx) -> None:

    for _ in range(ctx.config.iters):
        group_indices = _compute_group_indices(state.assign, len(ctx.qrs))

        changed = _assign_components(
            state=state,
            ctx=ctx,
            group_indices=group_indices,
        )

        if changed:
            group_indices = _compute_group_indices(state.assign, len(ctx.qrs))

        _update_prototypes(state, ctx, group_indices)

        if ctx.config.early_stop and not changed:
            break

def _assign_components(state, ctx, group_indices):
    assign = state.assign
    components = state.components
    comp_forced_group = state.comp_forced_group
    K = len(ctx.qrs)

    changed = False

    for cid, comp in enumerate(components):

        if cid in comp_forced_group:
            gfix = comp_forced_group[cid]
            for i in comp:
                if assign[i] != gfix:
                    assign[i] = gfix
                    changed = True
            continue

        bestk, bestc = -1, None

        for k in range(K):
            idxk = group_indices[k]
            cost = _component_cost(comp, k, state, ctx, idxk)

            if cost is None:
                continue

            if bestc is None or cost < bestc:
                bestc = cost
                bestk = k

        if bestk >= 0:
            for i in comp:
                if assign[i] != bestk:
                    assign[i] = bestk
                    changed = True

    return changed

def _update_prototypes(state, ctx, group_indices):
    for k in range(len(state.proto_sh)):
        idx = group_indices[k]
        if len(idx) == 0:
            state.proto_sh[k] = ctx.SHz.mean(axis=0)
            state.proto_sz[k] = ctx.SZ.mean(axis=0)
            continue

        if ctx.config.use_median_prototypes:
            state.proto_sh[k] = np.median(ctx.SHz[idx], axis=0)
            state.proto_sz[k] = np.median(ctx.SZ[idx], axis=0)
        else:
            state.proto_sh[k] = np.mean(ctx.SHz[idx], axis=0)
            state.proto_sz[k] = np.mean(ctx.SZ[idx], axis=0)

def _compute_assignment_cost(i, k, state, ctx):
    dp = ctx.dpos_mat[i, k]
    dsh = _shape_distance(i, k, ctx.SHz, state.proto_sh)
    dsz = _size_cost(i, k, ctx.SZ, state.proto_sz)
    nb = _neighbor_group_bias(i, k, state.assign, ctx.contacts)

    return _assignment_cost(dp, dsh, dsz, nb, ctx.config)

def _assignment_cost(
    dp: float,
    dsh: float,
    dsz: float,
    neighbor_bias: float,
    config: GroupingConfig,
) -> float:
    return (
        config.alpha * dp
        + config.beta * dsh
        + config.gamma * dsz
        - config.neighbor_weight * neighbor_bias
    )

def _component_cost(comp, k, state, ctx, idxk):
    total = 0.0

    for i in comp:
        if not _is_valid_assignment(i, k, idxk, state, ctx):
            return None

        total += _compute_assignment_cost(i, k, state, ctx)

    return total / max(1, len(comp))


def _is_valid_assignment(i, k, idxk, state, ctx):
    if ctx.config.keep_anchor:
        if state.anchor[k] == i:
            return True
        if i in state.anchor:
            return False

    if not _passes_size_gate(i, k, ctx, state):
        return False

    if not _passes_matchshape_gate(i, idxk, ctx.matchshape_mat, ctx.config):
        return False

    return True

def _passes_size_gate(i, k, ctx, state):
    if not ctx.config.enable_size_gate:
        return True

    return _size_diff(i, k, ctx, state) <= ctx.config.axis_gate

def _passes_matchshape_gate(i, idxk, matchshape_mat, config):
    if not config.enable_matchshape_gate:
        return True

    if len(idxk) <= 1:
        return True

    ms = _shape_similarity(i, idxk, matchshape_mat)

    if ms is None:
        return True

    return ms <= config.matchshape_gate

def _shape_distance(i, k, SHz, proto_sh):
    a = SHz[i]
    b = proto_sh[k]
    na = np.linalg.norm(a) + 1e-12
    nb = np.linalg.norm(b) + 1e-12
    return 1.0 - float(np.dot(a, b) / (na * nb))

def _size_cost(i, k, SZ, proto_sz):
    return float(np.mean((SZ[i] - proto_sz[k]) ** 2))

def _size_diff(i, k, ctx, state):
    return float(np.max(np.abs(ctx.SZ[i, :2] - state.proto_sz[k, :2])))

def _apply_component_constraints(
    components,
    forced_assignments,
    assign,
    ctx,
):
    comp_forced_group = {}

    for cid, comp in enumerate(components):
        forced_groups = {forced_assignments[i] for i in comp if i in forced_assignments}

        if len(forced_groups) == 1:
            g = next(iter(forced_groups))
            comp_forced_group[cid] = g
            for i in comp:
                assign[i] = g

        elif len(forced_groups) > 1:
            bestg = None
            bestv = None

            for k, q in enumerate(ctx.qrs):
                v = float(np.mean([ctx.dpos_mat[i, k] for i in comp]))
                if bestv is None or v < bestv:
                    bestv = v
                    bestg = k

            comp_forced_group[cid] = bestg
            for i in comp:
                assign[i] = bestg

    return comp_forced_group 

def _dpos(
    i: int,
    q: Dict[str, Any],
    DT: List[np.ndarray],
    W: int,
    H: int,
    config: GroupingConfig,
) -> float:
    qx, qy = q["center"]
    rad = max(1.0, config.rad_mul * float(q["size"]))
    x = int(np.clip(round(qx), 0, W - 1))
    y = int(np.clip(round(qy), 0, H - 1))
    return float(DT[i][y, x]) / rad

def _shape_similarity(i, idxk, matchshape_mat):
    scores = [
        float(matchshape_mat[i, j])
        for j in idxk
        if j != i and not np.isnan(matchshape_mat[i, j])
    ]

    if not scores:
        return None

    return float(np.median(scores))

def _compute_group_indices(assign, K):
    return [np.flatnonzero(assign == k) for k in range(K)]