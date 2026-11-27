import numpy as np

from config import GroupingConfig
from .graph import _compute_touch_state
from .assignment import _size_diff, _shape_similarity

def _evaluate_rejection(
    i,
    k,
    idxk,
    state,
    ctx,
):
    config = ctx.config

    sz_diff = _size_diff(i, k, ctx, state)

    sz_bad = (
        config.enable_size_gate and
        sz_diff > config.axis_gate * config.reject_margin
    )

    ms = _shape_similarity(i, idxk, ctx.matchshape_mat)

    ms_bad = (
        config.enable_matchshape_gate and
        ms is not None and
        ms > config.matchshape_gate * config.reject_margin
    )
    touch = _compute_touch_state(
        i, idxk, ctx.masks_u8, ctx.config
    )

    if touch["touches"] and sz_bad:
        sz_bad = (
            sz_diff >
            ctx.config.axis_gate * ctx.config.reject_margin * ctx.config.touch_size_relax
        )

    color_bad, texture_bad, highlight_bad = _compute_visual_outliers(
        i, idxk, ctx.objs, ctx.config
    )

    if touch["strong"]:
        sz_bad = False
        ms_bad = False
        highlight_bad = False

    reject_now = _should_reject(
        ms_bad,
        sz_bad,
        color_bad,
        texture_bad,
        highlight_bad,
        touch["strong"],
        ctx.config,
    )

    return reject_now, sz_diff, ms

def _should_reject(
    shape_bad,
    sz_bad,
    color_bad,
    texture_bad,
    highlight_bad,
    strong_touch,
    config,
) -> bool:

    if strong_touch:
        return False

    visual_bad = texture_bad or color_bad or highlight_bad

    # one cue alone is not enough (SAM masks vary in size, objects are partly covered):
    # reject only if size or shape is off AND a second cue agrees
    return (sz_bad and (shape_bad or visual_bad)) or (shape_bad and visual_bad)

def _compute_visual_outliers(i, idxk, objs, config):
    if len(idxk) < config.min_group_size_stats:
        return False, False, False

    others = [j for j in idxk if j != i]
    if len(others) < config.min_stat_samples:
        return False, False, False

    gray = np.array(
        [objs[j]["gray_mean"] for j in others if "gray_mean" in objs[j]],
        dtype=np.float32
    )

    lap = np.array(
        [objs[j]["lap_var"] for j in others if "lap_var" in objs[j]],
        dtype=np.float32
    )

    lab = np.array(
        [objs[j]["lab"] for j in others if "lab" in objs[j]],
        dtype=np.float32
    )

    if (
        len(gray) < config.min_stat_samples or
        len(lap) < config.min_stat_samples or
        len(lab) < config.min_stat_samples
    ):
        return False, False, False

    med_lap = float(np.median(lap))
    med_lab = np.median(lab, axis=0)

    std_lap = max(float(np.std(lap)), config.min_lap_std)
    std_lab = np.maximum(np.std(lab, axis=0), config.min_lab_std)

    z_color = float(np.linalg.norm((objs[i]["lab"] - med_lab) / std_lab))
    z_texture = abs(objs[i]["lap_var"] - med_lap) / std_lap

    color_bad = config.color_weight > 0.0 and z_color > config.color_reject_th
    texture_bad = config.use_texture_reject and z_texture > config.texture_reject_th

    highlight_bad = False
    if config.use_highlight_reject:
        neigh = [objs[j].get("highlight_present", False) for j in others]
        if neigh:
            majority = sum(neigh) >= len(neigh) / 2.0
            highlight_bad = (objs[i].get("highlight_present", False) != majority)

    return color_bad, texture_bad, highlight_bad

def _is_size_outlier(i, k, ctx, state):
    sz_diff = _size_diff(i, k, ctx, state)

    sz_bad = ctx.config.enable_size_gate and (
        sz_diff > ctx.config.axis_gate * ctx.config.reject_margin
    )

    return sz_bad, sz_diff