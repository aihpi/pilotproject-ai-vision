from typing import Any, Dict, List, Optional
import numpy as np

from config import GroupingConfig

from .state import _initialize_state
from .assignment import _refine_assignments
from .graph import _precompute_contacts
from .rejection import _evaluate_rejection

from features.utils import mask_fill_ratio
from .state import GroupingContext
from .state import _initialize_assignment
from .state import _select_anchors
from .graph import _build_overlap_components
from .assignment import _apply_component_constraints

from .state import GroupingState
from .assignment import _compute_group_indices
from .state import _prepare_context  

def assign_to_qr_groups(
    objs: List[Dict[str, Any]],
    qrs: List[Dict[str, Any]],
    W: int,
    H: int,
    config: Optional[GroupingConfig] = None,
) -> Dict[str, Any]:

    config = config or GroupingConfig()

    # --- edge cases ---
    if not qrs:
        return {
            "groups": [{"qr": None, "items": objs}],
            "rejected": [],
        }

    if len(objs) == 0:
        return {
            "groups": [{"qr": q, "items": []} for q in qrs],
            "rejected": [],
        }

    # --- pipeline ---
    ctx = _prepare_context(objs, qrs, W, H, config)
    state = _initialize_state(ctx)
    _refine_assignments(state, ctx)

    return _build_output(state, ctx)

def _build_output(state: GroupingState, ctx: GroupingContext):
    groups = [{"qr": q, "items": []} for q in ctx.qrs]
    rejected = []
    group_indices = _compute_group_indices(state.assign, len(ctx.qrs))

    for i, o in enumerate(ctx.objs):
        k = int(state.assign[i])

        if ctx.config.keep_anchor and state.anchor[k] == i:
            groups[k]["items"].append(o)
            continue

        idxk = group_indices[k]
        reject, *_ = _evaluate_rejection(
            i,
            k,
            idxk,
            state,
            ctx,
        )

        if ctx.config.enable_final_reject and reject:
            rejected.append(o)
        else:
            groups[k]["items"].append(o)

    return {"groups": groups, "rejected": rejected}
