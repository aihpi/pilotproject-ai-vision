from dataclasses import dataclass
from typing import Dict, Optional

# -------config.py--------
@dataclass
class GroupingConfig:
    # --- iteration ---
    iters: int = 8
    early_stop: bool = True

    # --- cost weights ---
    alpha: float = 2.0   # proximity
    beta: float = 1.5    # shape
    gamma: float = 2.0   # size

    neighbor_weight: float = 3.0
    # --- adaptive gamma ---
    use_adaptive_gamma: bool = True
    gamma_touch: float = 0.5
    gamma_isolated: float = 6.0
    touch_margin: float = 3.0

    # --- proximity / anchor ---
    rad_mul: float = 6.0
    keep_anchor: bool = False
    enforce_unique_anchor: bool = True

    # --- assignment of objects to codes ---
    # "iterative":  start at the nearest code, refine with size/shape prototypes, cue-based rejection
    # "appearance": cluster objects by colour (one cluster per code), then match clusters to codes by
    #               proximity; no rejection
    # "memory":     "appearance" + material memory (reference objects per material from earlier images)
    assign_mode: str = "iterative"
    # appearance clustering: weights of (colour, shape, size, inner lines); 0 = feature off.
    # Colour + shape is the general default; inner lines help grey/metal parts (switch on per setup).
    cluster_weights: tuple = (1.0, 1.0, 0.0, 0.0)
    # colour without highlights and shadows (median of the middle 70 % of brightness) instead of the mean
    robust_colour: bool = False
    # setup rule for "appearance"/"memory": every code has at least one object (no empty locations).
    # Off by default: in a real stock an empty location (count 0) is a valid and important result.
    min_one_per_code: bool = False
    memory_min_refs: int = 5      # references a material needs before the memory is used for it
    memory_lambda: float = 1.0    # weight of proximity vs. appearance when the memory decides
    memory_margin: float = 0.2    # the memory overrides the colour clustering only if clearly better
    # not counted: objects whose colour + outline match no material in the image (e.g. the white cuff of a
    # stocking found as its own object); only when every material in the image has memory. None = off
    memory_reject_cost: Optional[float] = 1.7

    # --- overlapping SAM masks ---
    # "union": join every pair where the smaller mask lies >= contain_th inside the other, transitively
    #          (old behaviour; suits data where SAM splits objects into fragments)
    # "tree":  decide per containing mask: >= 2 disjoint inner masks = several objects (flagged for a
    #          check), unless the gap between them is covered by an object on top; else fragments -> join
    merge_mode: str = "union"
    contain_th: float = 0.80

    # --- QR carrier ---
    # False: the mask carrying the QR code (card, label) is not counted and never an anchor.
    qr_carrier_counts: bool = True
    # only masks up to this many times the QR area count as carrier (relative to the code, no fixed
    # card size): a card or label is a few times the code (conference cards 3-4.5x), an object the
    # code merely lies on is larger (advent calendars 11-13x) and is kept
    qr_carrier_max_area_ratio: float = 8.0

    # --- gates ---
    enable_size_gate: bool = True
    axis_gate: float = 0.20
    axis_gate_touch: float = 0.3
    enable_matchshape_gate: bool = True
    matchshape_gate: float = 0.5

    # --- fallback ---
    allow_fallback_assignment: bool = True

    # --- final reject ---
    enable_final_reject: bool = True
    reject_margin: float = 1.15
    # --- reject: color / texture ---
    use_texture_reject: bool = True
    use_color_texture_combo_reject: bool = True

    texture_weight: float = 1.5
    #color_weight: float = 0.75

    texture_reject_th: float = 2.0

    color_weight: float = 0.35
    color_texture_reject_th: float = 3.25
    color_reject_th: float = 2.0
    #color_texture_reject_th: float = 2.75

    touch_size_relax: float = 1.35

    # --- highlight / light spots ---
    use_highlight_reject: bool = True
    highlight_pixel_th: float = 235.0
    #highlight_reject_th: float = 2.0

    # --- prototype update ---
    use_median_prototypes: bool = True

    # --- feature preprocessing ---
    enable_shape_normalization: bool = True

    # --- debug ---
    attach_debug_to_objects: bool = True

    eps: float = 1e-6
    hu_eps: float = 1e-12
    min_pca_pixels: int = 10
    empty_shape_distance: float = 1e9
    highlight_threshold: float = 190.0
    highlight_min_ratio: float = 0.005

    # Anchor
    anchor_radius: int = 2

    # Overlap / Contact
    min_overlap_pixels: int = 20
    strong_touch_threshold: float = 0.15

    # Group statistics
    min_group_size_stats: int = 3
    min_stat_samples: int = 2

    # Robust std floors
    min_lap_std: float = 8.0
    min_lab_std: float = 4.0

    min_fill_ratio: float = 0.35

    min_touch_threshold: float = 0.0
DEFAULT_PROMPTS=("foreground object",)
#DEFAULT_CROP= [0.05,0.1,0.9,0.9] 
DEFAULT_CROP= [0.001,0.01,1.0,1.0] 



@dataclass
class QrConfig:
    enabled: bool = True
    detector: str = "wechat"
    fallback: tuple = ("zxing",)
    preprocessing: bool = True
    strict: bool = True
    wechat_models: Optional[Dict[str, str]] = None


@dataclass
class BarcodeConfig:
    # --- master switch ---
    enabled: bool = False            

    # --- candidate filtering
    min_area_frac: float = 0.0005       # min sticker area as fraction of image
    max_area_frac: float = 0.30         # max sticker area as fraction of image
    min_side_px: int = 30               # min length of either minAreaRect side
    bright_threshold: int = 180         # initial white-mask threshold (0-255)

    # --- label-vs-reflection discrimination ---
    min_rectangularity: float = 0.70    # contour_area / minAreaRect_area; reflections often <0.6
    min_dark_ratio: float = 0.02        # >=2% dark pixels inside (printed content)
    min_intensity_std: float = 15.0     # reflections are near-flat (std ~5-10)
    dark_pixel_threshold: int = 100     # gray < this counts as "dark print"
    max_aspect: float = 6.0             # filter long thin glints / edges

    # --- decode attempts ---
    decode_scales: tuple = (1.0, 2.0)
    decode_angles_deg: tuple = (0, -15, 15, -30, 30)

    # --- debug ---
    debug: bool = False
    debug_dir: Optional[str] = None     # None -> system temp dir, outside the repo
