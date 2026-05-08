from config import GroupingConfig

config = GroupingConfig(
    alpha=2.0,
    beta=2.0,
    gamma=2.0,
    neighbor_weight=3.0,
    axis_gate=0.20,
    matchshape_gate=0.50,
    enable_size_gate=False,
    enable_matchshape_gate=False,
    enable_final_reject=False,
    use_texture_reject=False,
    use_highlight_reject=False,
    color_weight=0.0,
)

min_area_frac = 0.002
max_area_frac = 0.40
