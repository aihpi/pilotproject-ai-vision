from config import GroupingConfig

config = GroupingConfig(
    alpha=2.0,
    beta=1.5,
    gamma=2.0,
    neighbor_weight=3.0,
    axis_gate=0.20,
    matchshape_gate=0.50,
    enable_size_gate=True,
    enable_matchshape_gate=True,
    enable_final_reject=True,
    use_texture_reject=True,
    use_highlight_reject=True,
    color_weight=0.35,
    # conference setup: QR codes on separate cards that never count
    qr_carrier_counts=False,
    # touching objects that SAM also outlines together are split; please-check flag
    merge_mode="tree",
    # colour clustering per code, matched to codes by proximity, plus the material memory (shape + colour
    # from earlier captures, .memory/config_conference.json). With min_one_per_code it never made fair tests
    # worse (capture order 42 -> 43 exact, wrong group 11 -> 2; cross-day equal or better).
    assign_mode="memory",
    # every QR code on the sheet has at least one object next to it
    min_one_per_code=True,
    # not counting objects that match no material (memory) is not decided yet for the conference
    memory_reject_cost=None,
)

# SAM score threshold: lower finds more (Post-its: 0.2 found 396/402 objects) but adds false detections;
# on the conference captures 0.3-0.35 gives the most exact images (0.2: 39/57, 0.3: 43/57). Tune per setup.
sam_score_th = 0.3

min_area_frac = 0.0005
max_area_frac = 0.40

# --- camera ---
camera_index = None  # None = pick the camera that delivers camera_width x camera_height (the 5MP USB camera)
camera_width = 2592
camera_height = 1944
crop = (0.0, 0.0, 1.0, 1.0)  # x, y, w, h as fraction of the frame
# wide-angle lens: radial distortion k1 (< 0 = barrel); 0.0 = off. Estimated so the sheet edges become straight
distortion = -0.24
# corners of the sheet (tl, tr, br, bl) as fraction of the lens-corrected frame; straightens the view, overrides crop
corners = [(0.1686, 0.3115), (0.9145, 0.1941), (0.9596, 0.9267), (0.2069, 0.9828)]
# white sheet: gamma = 2.2, flatten = True / black board: gamma = 1.0, flatten = False
gamma = 2.4  # > 1 darkens mid-tones (objects stand out more), 1.0 = unchanged
flatten = True  # even out uneven lighting across the crop
sharpen = 1.5  # unsharp mask strength, 0.0 = off
denoise = True  # smooth sensor noise before sharpening
black_point = 20  # values below become pure black
white_point = 246  # values above become pure white (lower = whiter background, but objects wash out)
