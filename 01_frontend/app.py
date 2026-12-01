import gradio as gr
import cv2
import sys
from pathlib import Path
import csv
import io
import base64
import textwrap

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_SRC = PROJECT_ROOT / "02_backend" / "src"
sys.path.insert(0, str(BACKEND_SRC))
LOGO_PATH = PROJECT_ROOT / "00_aisc" / "img" / "logo_aisc_bmftr.jpg"
with open(LOGO_PATH, "rb") as f:
    LOGO_BASE64 = base64.b64encode(f.read()).decode()


import dataclasses

from pipeline import process_image, load_image
from config import GroupingConfig, BarcodeConfig, QrConfig
from grouping.memory import MaterialMemory

# --camera: live view from the USB camera instead of image upload (conference demo)
CAMERA_MODE = "--camera" in sys.argv

if CAMERA_MODE:
    import config_conference as preset
    from camera import Camera
    camera = Camera(preset.camera_index, preset.camera_width, preset.camera_height, preset.crop, preset.gamma, preset.flatten, preset.sharpen,
                    preset.corners, preset.denoise, preset.black_point, preset.white_point, preset.distortion)
else:
    import config_default as preset
    camera = None

# material memory (assign_mode "memory"): persisted per preset, outside git (.memory/)
MEMORY_PATH = Path(getattr(preset, "memory_path", PROJECT_ROOT / ".memory" / f"{preset.__name__}.json"))
MEMORY = MaterialMemory.load(MEMORY_PATH)


# live captures: every camera analysis is kept for checking afterwards (outside git, see .gitignore)
LIVE_DIR = PROJECT_ROOT / "06_live_captures"


def save_live_capture(bgr, dbg, got, settings):
    import time
    LIVE_DIR.mkdir(exist_ok=True)
    name = time.strftime("%Y%m%d_%H%M%S")
    cv2.imwrite(str(LIVE_DIR / f"{name}.png"), bgr)
    cv2.imwrite(str(LIVE_DIR / f"{name}_result.jpg"), dbg, [cv2.IMWRITE_JPEG_QUALITY, 85])
    log = LIVE_DIR / "counts.csv"
    new = not log.exists()
    with open(log, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["Filename", "Anchor", "Amount", "Detected", "Settings"])
        for anchor, count in sorted(got.items()):
            w.writerow([f"{name}.png", anchor, "", count, settings])
    return name


def memory_status():
    if preset.config.assign_mode != "memory":
        return "Material memory is off (assign_mode is not \"memory\")."
    texts = sorted(t for t in set(MEMORY.refs) | set(MEMORY.verified) if MEMORY.count(t))
    if not texts:
        return "Material memory: empty — it learns from every analysed image."
    rows = [f"{t.split(';')[0].replace('Name: ', '')}: {MEMORY.count(t)} ({MEMORY.count_verified(t)} confirmed)"
            for t in texts]
    return "Material memory (references per material): " + ", ".join(rows)


def reset_memory():
    MEMORY.reset()
    MEMORY.save(MEMORY_PATH)
    return memory_status()


def confirm_last_image():
    n = MEMORY.confirm_last()
    MEMORY.save(MEMORY_PATH)
    gr.Info(f"{n} objects of the last image stored as confirmed references." if n else
            "Nothing to confirm: analyse an image first (only objects without 'please check' are stored).")
    return memory_status()


def forget_last_image():
    MEMORY.forget_last()
    MEMORY.save(MEMORY_PATH)
    return memory_status()


UI_DEFAULTS = {
    "min_object_size":         preset.min_area_frac * 100,
    "max_object_size":         preset.max_area_frac * 100,
    "size_tolerance":          preset.config.axis_gate,
    "shape_tolerance":         preset.config.matchshape_gate,
    "size_influence":          float(preset.config.gamma),
    "shape_influence":         float(preset.config.beta),
    "qr_proximity_influence":  float(preset.config.alpha),
    "neighbor_influence":      float(preset.config.neighbor_weight),
    "remove_outliers":         preset.config.enable_final_reject,
    "remove_unusual_size":     preset.config.enable_size_gate,
    "remove_unusual_shape":    preset.config.enable_matchshape_gate,
    "remove_unusual_texture":  preset.config.use_texture_reject,
    "remove_unusual_color":    preset.config.color_weight > 0.0,
    "remove_reflections":      preset.config.use_highlight_reject,
    "qr_carrier_counts":       preset.config.qr_carrier_counts,
    "use_colour":              preset.config.cluster_weights[0] > 0,
    "use_shape":               preset.config.cluster_weights[1] > 0,
    "use_size":                preset.config.cluster_weights[2] > 0,
    "use_inner_lines":         preset.config.cluster_weights[3] > 0,
    "min_one_per_code":        preset.config.min_one_per_code,
    "split_touching":          preset.config.merge_mode == "tree",
    "sam_score_th":            getattr(preset, "sam_score_th", 0.3),
}
LEGACY_GROUPING = preset.config.assign_mode == "iterative"  # old controls only act in the old assignment


def open_csv(file_obj):
    # Excel on Windows/macOS often saves as cp1252 (e.g. "Stück") and with ";" as delimiter
    raw = Path(file_obj).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    try:
        dialect = csv.Sniffer().sniff(text[:2048], delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    return csv.DictReader(io.StringIO(text, newline=""), dialect=dialect)


def get_csv_columns(file_obj):
    if file_obj is None:
        return []

    return open_csv(file_obj).fieldnames or []


def update_column_dropdowns(file_obj, current_file, current_anchor, current_count, current_name):
    cols = get_csv_columns(file_obj)

    def keep_or_reset(val):
        return gr.update(choices=cols, value=val if val in cols else None)

    return (
        keep_or_reset(current_file),
        keep_or_reset(current_anchor),
        keep_or_reset(current_count),
        keep_or_reset(current_name),
    )


def build_config(
    size_tolerance,
    shape_tolerance,
    size_influence,
    shape_influence,
    qr_proximity_influence,
    neighbor_influence,
    remove_outliers,
    remove_unusual_size,
    remove_unusual_shape,
    remove_unusual_texture,
    remove_unusual_color,
    remove_reflections,
    qr_carrier_counts=True,
    use_colour=True,
    use_shape=True,
    use_size=False,
    use_inner_lines=False,
    min_one_per_code=False,
    split_touching=False,
):
    # checked feature: the preset's weight, or a measured default if the preset has it off; unchecked: 0
    on_default = (1.0, 1.0, 1.0, 0.5)  # inner lines: 0.5 measured best on metal parts
    weights = tuple((w or d) if on else 0.0 for w, d, on in zip(
        preset.config.cluster_weights, on_default, (use_colour, use_shape, use_size, use_inner_lines)))
    if not any(weights):
        weights = (1.0, 0.0, 0.0, 0.0)  # all switched off: group by colour
    return dataclasses.replace(
        preset.config,
        alpha=float(qr_proximity_influence),
        beta=float(shape_influence),
        gamma=float(size_influence),
        neighbor_weight=float(neighbor_influence),
        axis_gate=float(size_tolerance),
        matchshape_gate=float(shape_tolerance),
        enable_final_reject=bool(remove_outliers),
        enable_size_gate=bool(remove_unusual_size),
        enable_matchshape_gate=bool(remove_unusual_shape),
        use_texture_reject=bool(remove_unusual_texture),
        use_highlight_reject=bool(remove_reflections),
        color_weight=(preset.config.color_weight or 0.35) if remove_unusual_color else 0.0,
        qr_carrier_counts=bool(qr_carrier_counts),
        cluster_weights=weights,
        min_one_per_code=bool(min_one_per_code),
        merge_mode="tree" if split_touching else "union",
    )


def analyze_failure(groups, rejected, expected_groups, got, nqr, nkept, ndrop):
    reasons = []

    if nqr == 0:
        reasons.append("No QR code detected.")
    if nkept == 0:
        reasons.append("No objects segmented.")
    if len(rejected) > 0:
        reasons.append(f"{len(rejected)} object(s) were rejected by the filtering logic.")
    if ndrop > 0:
        reasons.append(f"{ndrop} mask(s) were already discarded during segmentation (too small/too large).")

    expected_keys = set(expected_groups.keys())
    got_keys = set(got.keys())

    missing_qrs = sorted(expected_keys - got_keys)
    unexpected_qrs = sorted(got_keys - expected_keys)

    if missing_qrs:
        reasons.append("Expected material number(s) not detected: " + ", ".join(missing_qrs))
    if unexpected_qrs:
        reasons.append("Unexpected detected material number(s): " + ", ".join(unexpected_qrs))

    for qr in sorted(expected_keys & got_keys):
        entry = expected_groups.get(qr, {})
        expected_count = int(entry.get("count", 0))
        actual_count = int(got.get(qr, 0))

        if actual_count < expected_count:
            reasons.append(f"{qr}: too few objects detected ({actual_count}/{expected_count}).")
        elif actual_count > expected_count:
            reasons.append(f"{qr}: too many objects detected ({actual_count}/{expected_count}).")

    if not reasons:
        reasons.append("No issues detected. Result is consistent.")

    return reasons


def build_result_cards(got, expected_groups, failure_reasons=None, trust_score=0.0, has_qrs=True, group_trust=None,
                       needs_check=None,
                       group_reasons=None):
    group_trust = group_trust or {}
    needs_check = needs_check or set()

    def _check_line(key):
        if key not in needs_check:
            return ""
        return ("<div style='margin-top:6px; font-weight:700;'>⚠ Please check: objects here were split from one "
                "mask (touching or overlapping) — the count may be off.</div>")

    # Trust color logic
    if trust_score > 0.75:
        trust_text = "High Reliability"
        trust_color = "#16a34a"   # green
        trust_bg = "#56b57c"
    elif trust_score > 0.5:
        trust_text = "Moderate Reliability"
        trust_color = "#ca8a04"   # yellow
        trust_bg = "#fde68a"
    else:
        trust_text = "Low Reliability"
        trust_color = "#6d1414"   # red
        trust_bg = "#E06868"

    group_reasons = group_reasons or {}

    def _trust_line(score, key=None):
        if score is None:
            return ""
        if score > 0.75:
            c, lbl = "#16a34a", "High"
        elif score > 0.5:
            c, lbl = "#ca8a04", "Moderate"
        else:
            c, lbl = "#6d1414", "Low"
        reasons = group_reasons.get(key, [])
        why = f" <span style='opacity:0.85;'>({'; '.join(reasons)})</span>" if reasons and score <= 0.75 else ""
        return (f"<div style='margin-top:6px;'>Reliability: <b>{score:.2f}</b> — "
                f"<span style='color:{c}; font-weight:700;'>{lbl}</span>{why}</div>")

    cards = []
    overall_ok = True

    has_csv_data = bool(expected_groups)

    if not has_qrs:
        total_detected = sum(int(v) for v in got.values())
        total_expected = sum(int(e.get("count", 0)) for e in expected_groups.values())



        if has_csv_data:
            ok = total_detected == total_expected
            overall_ok = ok
            border = "#16a34a" if ok else "#6d1414"
            bg = "#56b57c" if ok else "#E06868"
            status = "OK" if ok else "FAILED"

            diff_text = ""
            if not ok:
                if total_detected < total_expected:
                    diff_text = f"<div style='margin-top:6px;'>Reason: Too few objects detected ({total_detected} of {total_expected}).</div>"
                else:
                    diff_text = f"<div style='margin-top:6px;'>Reason: Too many objects detected ({total_detected} of {total_expected}).</div>"

            cards.append(f"""
            <div style="
                border: 1px solid {border};
                background: {bg};
                color: #e5e7eb;
                border-radius: 14px;
                padding: 16px;
                margin-bottom: 12px;
                box-shadow: 0 4px 14px rgba(0,0,0,0.18);
            ">
                <div style="font-size: 18px; font-weight: 700; margin-bottom: 8px;">
                    No QR code detected — Total count
                </div>
                <div>Expected Count: <b>{total_expected}</b></div>
                <div>Actual Count: <b>{total_detected}</b></div>
                {_trust_line(group_trust.get("[Objektnummer]"), "[Objektnummer]")}{_check_line("[Objektnummer]")}
                {diff_text}
                <div style="margin-top: 10px; font-weight: 700; color: {border};">
                    {status}
                </div>
            </div>
            """)
        else:
            cards.append(f"""
            <div style="
                border: 1px solid #94a3b8;
                background: #475569;
                color: #e5e7eb;
                border-radius: 14px;
                padding: 16px;
                margin-bottom: 12px;
                box-shadow: 0 4px 14px rgba(0,0,0,0.18);
            ">
                <div style="font-size: 18px; font-weight: 700; margin-bottom: 8px;">
                    No QR code detected
                </div>
                <div>Detected Count: <b>{total_detected}</b></div>
                {_trust_line(group_trust.get("[Objektnummer]"), "[Objektnummer]")}{_check_line("[Objektnummer]")}
                <div style="margin-top: 10px; font-style: italic; color: #cbd5e1;">
                    No reference data provided.
                </div>
            </div>
            """)
            overall_ok = None
        all_qrs = []
    elif not has_csv_data:
        for qr in sorted(got.keys()):
            ist = int(got.get(qr, 0))
            cards.append(f"""
            <div style="
                border: 1px solid #94a3b8;
                background: #475569;
                color: #e5e7eb;
                border-radius: 14px;
                padding: 16px;
                margin-bottom: 12px;
                box-shadow: 0 4px 14px rgba(0,0,0,0.18);
            ">
                <div style="font-size: 18px; font-weight: 700; margin-bottom: 8px;">
                    Materialnummer: {qr}
                </div>
                <div>Detected Count: <b>{ist}</b></div>
                {_trust_line(group_trust.get(qr), qr)}{_check_line(qr)}
                <div style="margin-top: 10px; font-style: italic; color: #cbd5e1;">
                    No reference data provided.
                </div>
            </div>
            """)
        overall_ok = None
        all_qrs = []
    else:
        all_qrs = sorted(set(got.keys()) | set(expected_groups.keys()))

    for qr in all_qrs:
        ist = int(got.get(qr, 0))
        entry = expected_groups.get(qr, {})
        name= entry.get("name", "")
        soll = int(entry.get("count", 0))
        ok = ist == soll
        overall_ok = overall_ok and ok

        border = "#16a34a" if ok else "#6d1414"
        bg = "#56b57c" if ok else "#E06868"
        status = "OK" if ok else "FAILED"
        text_color = "#052e16" if ok else "#fef2f2"

        diff_text = ""
        if not ok:
            if ist < soll:
                diff_text = f"<div style='margin-top:6px;'>Reason: Too few objects detected ({ist} of {soll}).</div>"
            else:
                diff_text = f"<div style='margin-top:6px;'>Reason: Too many objects detected ({ist} of {soll}).</div>"

        cards.append(f"""
        <div style="
            border: 1px solid {border};
            background: {bg};
            color: #e5e7eb;
            border-radius: 14px;
            padding: 16px;
            margin-bottom: 12px;
            box-shadow: 0 4px 14px rgba(0,0,0,0.18);
        ">
            <div style="font-size: 18px; font-weight: 700; margin-bottom: 8px;">
                Materialnummer: {qr} Materialname {name}
            </div>
            <div>Expected Count: <b>{soll}</b></div>
            <div>Actual Count: <b>{ist}</b></div>
            {_trust_line(group_trust.get(qr), qr)}{_check_line(qr)}
            {diff_text}
            <div style="margin-top: 10px; font-weight: 700; color: {border};">
                {status}
            </div>
        </div>
        """)

    if overall_ok is None:
        overall_text = "No reference data"
        overall_color = "#94a3b8"
        overall_bg = "#475569"
    elif overall_ok:
        overall_text = "Inventory OK"
        overall_color = "#16a34a"
        overall_bg = "#56b57c"
    else:
        overall_text = "Inventory failed"
        overall_color = "#6d1414"
        overall_bg = "#E06868"


    failure_block = ""
    if failure_reasons and overall_ok is False:
        items = "".join([f"<li style='margin-bottom:6px;'>{r}</li>" for r in failure_reasons])
        failure_block = f"""
        <div style="
            border: 1px solid #6d1414;
            background: #E06868;
            color: #e5e7eb;
            border-radius: 14px;
            padding: 16px;
            margin-bottom: 12px;
            box-shadow: 0 4px 14px rgba(0,0,0,0.18);
        ">
            <div style="font-size: 18px; font-weight: 700; margin-bottom: 10px;">
                Possible Failure Reasons
            </div>
            <ul style="margin: 0; padding-left: 20px;">
                {items}
            </ul>
        </div>
        """

    header = f"""
    <div style="
        border: 1px solid {overall_color};
        border-radius: 14px;
        padding: 16px;
        margin-bottom: 16px;
        font-size: 20px;
        font-weight: 700;
        color: {overall_color};
        background: {overall_bg};
    ">
        {overall_text}
    </div>
    """

    trust_block = f"""
    <div style="
        border: 1px solid {trust_color};
        border-radius: 14px;
        padding: 16px;
        margin-bottom: 16px;
        font-size: 18px;
        font-weight: 700;
        color: {trust_color};
        background: {trust_bg};
    ">
        Reliability Score: {trust_score:.2f} — {trust_text}
    </div>
    """

    return trust_block + header + failure_block + "".join(cards)


def load_expected(file_obj, mapping):
    data = {}

    if file_obj is None:
        return data

    file_col = mapping.get("filename")
    anchor_col = mapping.get("anchor")
    count_col = mapping.get("expected_count")
    name_col = mapping.get("object_name")

    if not file_col or not anchor_col:
        return data

    for row in open_csv(file_obj):
        filename = (row.get(file_col) or "").strip()
        anchor = (row.get(anchor_col) or "").strip()
        if not filename or not anchor:
            continue

        count_raw = (row.get(count_col) or "0").strip() if count_col else "0"
        try:
            count = int(float(count_raw))
        except (ValueError, TypeError):
            count = 0

        entry = {
            "count": count,
            "name": (row.get(name_col) or "").strip() if name_col else "",
        }

        data.setdefault(filename, {})[anchor] = entry

    return data

wechat_models = {
    "detect_prototxt": "04_models/wechat_qr/detect.prototxt",
    "detect_caffemodel": "04_models/wechat_qr/detect.caffemodel",
    "sr_prototxt": "04_models/wechat_qr/sr.prototxt",
    "sr_caffemodel": "04_models/wechat_qr/sr.caffemodel",
}


def run_pipeline(
    image_path,
    min_object_size,
    max_object_size,
    prompt_text,
    size_tolerance,
    shape_tolerance,
    size_influence,
    shape_influence,
    qr_proximity_influence,
    neighbor_influence,
    remove_outliers,
    remove_unusual_size,
    remove_unusual_shape,
    remove_unusual_texture,
    remove_unusual_color,
    remove_reflections,
    csv_file,
    col_file,
    col_anchor,
    col_count,
    col_name,
    use_qr_anchor,
    use_barcode_anchor,
    qr_carrier_counts,
    use_colour=True,
    use_shape=True,
    use_size=False,
    use_inner_lines=False,
    min_one_per_code=False,
    split_touching=False,
    sam_score_th=0.3,
    ):
    if camera is not None:
        bgr = camera.snapshot()
        if bgr is None:
            return None, "<div style='color:#fca5a5;'>No camera frame available.</div>"
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        filename = None  # TODO: CSV matching for camera captures
    elif image_path is None:
        return None, "<div style='color:#fca5a5;'>No image chosen.</div>"
    else:
        bgr, rgb = load_image(image_path)
        filename = Path(image_path).name

    mapping = {
        "filename": col_file,
        "anchor": col_anchor,
        "expected_count": col_count,
        "object_name": col_name,
    }

    config = build_config(
    size_tolerance,
    shape_tolerance,
    size_influence,
    shape_influence,
    qr_proximity_influence,
    neighbor_influence,
    remove_outliers,
    remove_unusual_size,
    remove_unusual_shape,
    remove_unusual_texture,
    remove_unusual_color,
    remove_reflections,
    qr_carrier_counts,
    use_colour,
    use_shape,
    use_size,
    use_inner_lines,
    min_one_per_code,
    split_touching,
    )

    qr_config = QrConfig(
        enabled=bool(use_qr_anchor),
        wechat_models=wechat_models,
    )
    barcode_config = BarcodeConfig(enabled=bool(use_barcode_anchor))

    dbg, groups, rejected, nqr, nkept, ndrop, trust_score = process_image(
        bgr,
        rgb,
        config=config,
        prompts=tuple(p.strip() for p in prompt_text.split(",") if p.strip()),
        min_area_frac=min_object_size / 100.0,
        max_area_frac=max_object_size / 100.0,
        qr_config=qr_config,
        barcode_config=barcode_config,
        memory=MEMORY if config.assign_mode == "memory" else None,
        score_th=float(sam_score_th),
    )
    if config.assign_mode == "memory":
        MEMORY.learn(groups, config)
        MEMORY.save(MEMORY_PATH)

    got = {}
    trust_sum = {}
    trust_count = {}
    for g in groups:
        qr = g.get("qr")
        key = qr["text"] if (qr and qr.get("text")) else "[Objektnummer]"
        got[key] = got.get(key, 0) + len(g["items"])
        score = float(g.get("trust_score", 0.0))
        trust_sum[key] = trust_sum.get(key, 0.0) + score
        trust_count[key] = trust_count.get(key, 0) + 1

    group_trust = {k: trust_sum[k] / trust_count[k] for k in trust_sum}
    group_reasons = {}
    for g in groups:
        key = (g.get("qr") or {}).get("text") or "[Objektnummer]"
        for r in g.get("trust_reasons", []):
            group_reasons.setdefault(key, [])
            if r not in group_reasons[key]:
                group_reasons[key].append(r)
    needs_check = {((g.get("qr") or {}).get("text") or "[Objektnummer]") for g in groups if g.get("needs_check")}

    if csv_file is not None:
        expected_data = load_expected(csv_file, mapping)
    else:
        expected_data = {}

    expected_groups = expected_data.get(filename, {})
    failure_reasons = analyze_failure(groups, rejected, expected_groups, got, nqr, nkept, ndrop)
    result_html = build_result_cards(got, expected_groups, failure_reasons, trust_score, has_qrs=(nqr > 0),
                                     group_trust=group_trust, needs_check=needs_check,
                                     group_reasons=group_reasons)
    if camera is not None:
        settings = (f"sam {float(sam_score_th):.2f}; weights {config.cluster_weights}; merge {config.merge_mode}; "
                    f"min_one {config.min_one_per_code}; carrier {config.qr_carrier_counts}; assign {config.assign_mode}")
        saved = save_live_capture(bgr, dbg, got, settings)
        result_html += f"<div style='color:#94a3b8; margin-top:8px;'>Saved as 06_live_captures/{saved}.png</div>"

    dbg_rgb = cv2.cvtColor(dbg, cv2.COLOR_BGR2RGB)
    return dbg_rgb, result_html

def clear_image():
    return None
def set_all(value):
    return value, value, value, value
def show_hardcriteria_info():
    gr.Info("Deviation Tolerances that an object must satisfy to be considered for a group.<br><br>" \
    "<b>Size Tolerance:</b> <br> Unitless threshold representing relative size difference between objects (log-scale).<br><br>" \
    "<b>Shape Tolerance:</b> <br> Unitless contour similarity distance (lower = more similar).", duration=None)
def show_softcriteria_info():
    gr.Info("Controls how objects are compared and assigned when multiple groups are possible.<br><br>" \
    "<b>Size Influence:</b> <br>favors grouping objects with very similar sizes<br><br>" \
    "<b>Shape Influence:</b> <br> favors grouping objects with very similar shapes<br><br>" \
    "<b>QR Proximity Influence:</b> <br> favors assigning objects to the nearest QR code <br><br>" \
    "<b>Neighborhood Influence:</b> <br> favors assigning objects to the same group as surrounding/touching objects", duration=None)
def show_segmentation_info():
    gr.Info("Defines a fraction of the total image area in %, that will be kept after being detected. The aim is to <b>get rid of too small or too big fragments</b> from the object detection<br><br>" \
    "Example maximum object size: A value of 0.8 means that objects bigger than 80% of the image area are removed." , duration=None)
def show_filter_info():
    gr.Info("Applies a final cleanup step after grouping to remove objects that do not fit well into their assigned group." , duration=None)
css = """
:root {
    --bg-main: #0f172a;
    --bg-panel: #111827;
    --border: #334155;
    --border-soft: #1f2937;
    --text-main: #e5e7eb;
    --text-muted: #cbd5e1;
}

/* Gesamte App */
html, body, .gradio-container {
    background: var(--bg-main) !important;
    color: var(--text-main) !important;
}

/* Standard-Container */
.gr-block,
.gr-box,
.gr-panel,
.gr-group,
.gr-form,
.block {
    background: var(--bg-panel) !important;
    border-color: var(--border-soft) !important;
    color: var(--text-main) !important;
}

/* Markdown / Überschriften */
.gr-markdown,
.gr-markdown p,
.gr-markdown li,
.gr-markdown span,
label {
    color: var(--text-main) !important;
}

h1, h2, h3, h4 {
    color: #f8fafc !important;
}

/* Beschreibungstexte heller */
.gr-markdown p,
.gr-markdown li,
.info,
.gradio-container .prose,
.gradio-container .prose p {
    color: var(--text-muted) !important;
}

/* Buttons */
/* Standard-Buttons neutral */
button {
    border-radius: 10px !important;
    border: 1px solid var(--border) !important;
    background: #111827 !important;
    color: var(--text-main) !important;
}

button:hover {
    background: #1f2937 !important;
    border-color: #475569 !important;
}

/* Nur Run Button orange */
.run-btn button,
.run-btn {
    background: #F39200 !important;
    border: 1px solid #F39200 !important;
    color: #020617 !important;
    font-weight: 600;
}

.run-btn button:hover,
.run-btn:hover {
    background: #ffad33 !important;
    border-color: #ffad33 !important;
}

/* Accordion */
.gr-accordion {
    background: var(--bg-panel) !important;
    border: 1px solid var(--border-soft) !important;
    border-radius: 12px !important;
}

/* Accordion Header etwas heller */
.gr-accordion summary,
.gr-accordion button {
    background: #1e293b !important;
    color: #e5e7eb !important;
    border-left: 3px solid #F39200 !important;
}



/* Bild-Komponenten */
.image-frame,
.result-frame {
    border: 1px solid var(--border) !important;
    border-radius: 14px !important;
    overflow: hidden !important;
    background: #0b1220 !important;
}

/* Direkt innere Bild-Wrapper auch dunkel */
.image-frame > div,
.result-frame > div,
.image-frame [data-testid="image"],
.result-frame [data-testid="image"] {
    background: #0b1220 !important;
}

/* Upload-Bereich */
.image-frame label,
.result-frame label {
    background: transparent !important;
    color: var(--text-main) !important;
}

/* HTML Ergebnisbereich */
.result-html {
    background: transparent !important;
    color: var(--text-main) !important;
}

/* Mehr Luft */
.app-shell {
    max-width: 1600px;
    margin: 0 auto;
}

/* Standardtexte im Uploadbereich ausblenden */
.image-frame [data-testid="image"] button,
.image-frame [data-testid="image"] label {
    opacity: 0 !important;
}

.image-frame [data-testid="image"] span,
.image-frame .or,
.image-frame .hint,
.image-frame .placeholder {
    color: transparent !important;
}

.image-frame {
    position: relative !important;
}

.image-frame [data-testid="image"] {
    position: relative !important;
    min-height: 320px !important;
}

.image-frame [data-testid="image"] button,
.image-frame [data-testid="image"] label {
    position: absolute !important;
    inset: 0 !important;
    width: 100% !important;
    height: 100% !important;
    z-index: 30 !important;
    cursor: pointer !important;
}

.image-frame img,
.result-frame img {
    display: block !important;
    max-width: 100% !important;
    height: auto !important;
    position: relative !important;
    z-index: 20 !important;
}

.image-frame::after {
    content: "Click or drag image here";
    position: absolute;
    inset: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    background: #0b1220 !important;
    color: #cbd5e1 !important;
    font-size: 16px;
    pointer-events: none;
    z-index: 10;
    text-align: center;
    padding: 12px;
}

.image-frame:has(img[src])::after {
    display: none !important;
}

/* Live-Kamera */
.live-frame img {
    display: block;
    width: 100%;
    border: 1px solid var(--border);
    border-radius: 14px;
}

/* Checkbox-Bereich */
.gr-checkbox {
    background: transparent !important;
    color: #e5e7eb !important;
}

fieldset label {
    color: #e5e7eb !important;
}

/* Slider Track + Thumb */
input[type="range"],
.param-slider input[type="range"] {
    accent-color: #F39200 !important;
}

.intro-text,
.intro-text p {
    margin: 0 !important;
    padding: 0 !important;
    text-indent: 0 !important;
    color: #cbd5e1 !important;
    font-size: 16px !important;
}

/* Kleine Zahlbox rechts am Slider im App-Hintergrund statt schwarz/weiß */
.param-slider input[type="number"],
.param-slider input[type="text"] {
    background: var(--bg-panel) !important;
    background-color: var(--bg-panel) !important;
    color: var(--text-main) !important;
    -webkit-text-fill-color: var(--text-main) !important;
    border: 1px solid var(--border) !important;
    box-shadow: none !important;
}

/* Gesamter Radio-Block */
.param-slider {
    background: var(--bg-panel) !important;
    color: var(--text-main) !important;
}

/* Label/Titel oben */
.param-slider label,
.param-slider .block-title {
    color: var(--text-main) !important;
}

/* Container der Radio-Gruppe */
.param-slider [role="radiogroup"] {
    background: var(--bg-panel) !important;
    gap: 8px !important;
}

/* Jede einzelne Option */
.param-slider [role="radiogroup"] label {
    background: var(--bg-panel) !important;
    background-color: var(--bg-panel) !important;
    color: var(--text-main) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    padding: 8px 12px !important;
    box-shadow: none !important;
}

/* Text innerhalb der Option */
.param-slider [role="radiogroup"] label span {
    color: var(--text-main) !important;
    -webkit-text-fill-color: var(--text-main) !important;
}

/* Radio-Kreis selbst */
.param-slider input[type="radio"] {
    accent-color: var(--text-main) !important;
}

/* Hover */
.param-slider [role="radiogroup"] label:hover {
    border-color: var(--text-main) !important;
}

/* Ausgewählte Option */
.param-slider [role="radiogroup"] label:has(input[type="radio"]:checked) {
    background: var(--bg-panel) !important;
    border: 1px solid var(--text-main) !important;
}

.custom-label { 
    display: inline-block !important; 
    background: var(--bg-panel) !important; 
    color: #ffffff !important; 
    padding: 0px 0px !important; 
    border-radius: 2px !important; 
    margin-bottom: 0px !important; 
}

/* Checkbox-Label */
.gradio-container .gr-checkbox label,
.gradio-container .gr-checkbox label span,
.gradio-container .gr-checkboxgroup label,
.gradio-container .gr-checkboxgroup label span,
.gradio-container input[type="checkbox"] + span {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    opacity: 1 !important;
}


.small-info-text {
    font-size: 8px !important;
    color: #94a3b8;  /* gleich wie dein info-text */
    padding-left: 6px;
    margin-top: -4px;
    margin-bottom: 4px;
    line-height: 0.5;
}

.small-info-text * {
    font-size: 12px !important;
}

.param-slider input[type="radio"] {
    appearance: none;
    -webkit-appearance: none;
    width: 14px;
    height: 14px;
    border: 2px solid var(--border);
    border-radius: 50%;
    background: transparent;
    position: relative;
}

/* innerer Punkt */
.param-slider input[type="radio"]:checked::after {
    content: "";
    position: absolute;
    top: 50%;
    left: 50%;
    width: 6px;
    height: 6px;
    background: var(--text-main);
    border-radius: 50%;
    transform: translate(-50%, -50%);
}


/* kompletter äußerer Block */
.influence-radio {
    background: transparent !important;
    background-color: var(--bg-panel) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    color: var(--text-main) !important;
    box-shadow: none !important;
}

/* alles innerhalb erstmal dunkel erzwingen */
.influence-radio,
.influence-radio * {
    color: var(--text-main) !important;
}

/* Titelbereich */
.influence-radio > .block,
.influence-radio .block,
.influence-radio .label-wrap,
.influence-radio .block-title,
.influence-radio label,
.influence-radio legend,
.influence-radio span {
    background: transparent !important;
    color: var(--text-main) !important;
    -webkit-text-fill-color: var(--text-main) !important;
}

/* Container der Optionen */
.influence-radio [role="radiogroup"] {
    background: transparent !important;
    gap: 8px !important;
    padding: 0 !important;
}

/* einzelne Optionen */
.influence-radio [role="radiogroup"] label {
    background: var(--bg-panel) !important;
    background-color: var(--bg-panel) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text-main) !important;
    box-shadow: none !important;
    padding: 8px 12px !important;
}

/* Text in den Optionen */
.influence-radio [role="radiogroup"] label span {
    background: transparent !important;
    color: var(--text-main) !important;
    -webkit-text-fill-color: var(--text-main) !important;
}

/* Radio-Kreis */
.influence-radio input[type="radio"] {
    accent-color: var(--text-main) !important;
    background: transparent !important;
}

/* ausgewählte Option */
.influence-radio [role="radiogroup"] label:has(input[type="radio"]:checked) {
    border-color: var(--text-main) !important;
    box-shadow: inset 0 0 0 1px var(--text-main) !important;
}

.influence-radio input[type="radio"] {
    accent-color: var(--text-main) !important;
}

.influence-radio > div,
.influence-radio .block,
.influence-radio .wrap,
.influence-radio [role="radiogroup"] {
    background: var(--bg-panel) !important;
}
.influence-radio,
.influence-radio > div,
.influence-radio fieldset {
    background: var(--bg-panel) !important;
    border-radius: 12px !important;
    overflow: hidden !important;
}

.gradio-container [class*="toast"] {
    color: black !important;
}
.gradio-container [class*="toast"] button {
    background: white !important;
    color: black !important;
    border-radius: 4px;
}

.csv-frame {
    background: #0b1220 !important;
    background-color: #0b1220 !important;
    border: 1px solid var(--border) !important;
    border-radius: 14px !important;
    overflow: hidden !important;
    position: relative !important;
}

/* Alles innen transparent → dunkler Outer-Container scheint durch */
.csv-frame *,
.csv-frame *::before {
    background: transparent !important;
    background-color: transparent !important;
}

/* Default-Texte/Buttons im leeren Zustand unsichtbar machen */
.csv-frame:not(:has(a[download])) [data-testid="file"],
.csv-frame:not(:has(a[download])) [data-testid="file"] *,
.csv-frame:not(:has(a[download])) .wrap,
.csv-frame:not(:has(a[download])) .wrap * {
    color: transparent !important;
    -webkit-text-fill-color: transparent !important;
}

/* SVG-Icons (Upload-Icon) NUR im leeren Zustand verstecken */
.csv-frame:not(:has(a[download])) svg {
    display: none !important;
}

/* Im geladenen Zustand: X-Icon sichtbar und weiß */
.csv-frame:has(a[download]) svg,
.csv-frame:has(a[download]) svg * {
    display: inline-block !important;
    fill: #f8fafc !important;
    stroke: #f8fafc !important;
    color: #f8fafc !important;
    opacity: 1 !important;
}

/* Lösch-Button (Wrapper um das X) sichtbar */
.csv-frame:has(a[download]) button {
    color: #f8fafc !important;
    -webkit-text-fill-color: #f8fafc !important;
    opacity: 1 !important;
    cursor: pointer !important;
}



/* Label "Upload CSV" oben sichtbar im richtigen Ton */
.csv-frame label,
.csv-frame .label,
.csv-frame [class*="label"] {
    color: var(--text-main) !important;
    -webkit-text-fill-color: var(--text-main) !important;
}

/* Eigener Platzhaltertext */
.csv-frame:not(:has(a[download]))::after {
    content: "Click or drag CSV here";
    position: absolute;
    inset: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #cbd5e1 !important;
    font-size: 16px;
    pointer-events: none;
    z-index: 10;
    text-align: center;
    padding: 12px;
}

/* Sobald Datei geladen: Inhalt sichtbar, Platzhalter weg */
.csv-frame:has(a[download]) [data-testid="file"],
.csv-frame:has(a[download]) [data-testid="file"] *,
.csv-frame:has(a[download]) .wrap,
.csv-frame:has(a[download]) .wrap * {
    color: var(--text-main) !important;
    -webkit-text-fill-color: var(--text-main) !important;
}
.csv-frame a,
.csv-frame a *,
.csv-frame a:link,
.csv-frame a:visited,
.csv-frame a:hover,
.csv-frame a:active,
.csv-frame a[download],
.csv-frame a[download] * {
    color: #f8fafc !important;
    -webkit-text-fill-color: #f8fafc !important;
    font-weight: 500 !important;
    text-decoration: none !important;
}



.csv-frame:has(a[download])::after {
    display: none !important;
}

/* Hellere Schrift im "How to use this tool" Accordion */
.howto-text p,
.howto-text li,
.howto-text ul li,
.howto-text ol li,
.howto-text strong,
.howto-text em,
.howto-text h3,
.howto-text td,
.howto-text th {
    color: #f1f5f9 !important;
    -webkit-text-fill-color: #f1f5f9 !important;
}
/* facts table: dark rows instead of the theme's light table colours */
.howto-text table,
.howto-text thead,
.howto-text tbody,
.howto-text tr,
.howto-text td,
.howto-text th {
    background: #111827 !important;
    border-color: #334155 !important;
}
.howto-text tr:nth-child(even) td {
    background: #1f2937 !important;
}
/* Logo-Leiste ganz oben */
.logo-bar {
    display: flex;
    justify-content: center;
    align-items: center;
    width: 100%;
    margin: 0 0 16px 0;
    padding: 12px 0;
}

.logo-bar img {
    max-height: 100px;
    width: auto;
    display: block;
    position: sticky;
    top: 0;
    background: var(--bg-main);
    z-index: 100;

}
/* Pauschal hellweiße Schrift im geladenen Zustand (höhere Spezifität) */
.csv-frame:has(a[download]),
.csv-frame:has(a[download]) *,
.csv-frame:has(a[download]) span,
.csv-frame:has(a[download]) div,
.csv-frame:has(a[download]) p,
.csv-frame:has(a[download]) a {
    color: #f8fafc !important;
    -webkit-text-fill-color: #f8fafc !important;
}

/* Eingebauten Drag-Hint / Upload-Button von Gradio im geladenen Zustand verbergen */
.csv-frame:has(a[download]) .upload-button,
.csv-frame:has(a[download]) [class*="upload-button"],
.csv-frame:has(a[download]) [class*="dropzone"],
.csv-frame:has(a[download]) [class*="drop-zone"],
.csv-frame:has(a[download]) .or,
.csv-frame:has(a[download]) [class*="hint"] {
    display: none !important;
}


"""


theme = gr.themes.Soft(
    primary_hue="gray",
    secondary_hue="gray",
    neutral_hue="slate",
)

with gr.Blocks() as demo:

    with gr.Column(elem_classes=["app-shell"]):
        gr.HTML(f"""
            <div class="logo-bar">
                <img src="data:image/jpeg;base64,{LOGO_BASE64}" alt="AISC BMFTR Logo" />
            </div>
        """)

        gr.Markdown("# Inventory Detection Tool")
        gr.Markdown(
            "Counts objects per material: every material is marked by a QR code next to it."
            if CAMERA_MODE else
            "Upload an image; the tool counts the objects per material (QR code) and compares with a CSV.",
            elem_classes=["intro-text"]
        )
        with gr.Accordion("ℹ️ How it works & facts", open=False):
            gr.Markdown(
                elem_classes=["howto-text"],
                value=textwrap.dedent("""
                    ### How it works
                    1. **Image** – the camera image of the sheet is straightened and corrected for lens distortion.
                    2. **QR codes** – every code is read (WeChat QR detector in OpenCV, fallback zxing-cpp);
                       one code text = one material (two codes with the same text count as one material).
                    3. **Finding objects** – SAM 3 outlines every object for the prompt *"foreground object"*;
                       outlines below the *SAM confidence* or outside the object size limits are dropped.
                    4. **Cleaning up** (*Counting Rules*)
                       - *Object carrying the code counts* **off**: the card the code is printed on is removed
                         (only if it is at most a few times the size of the code, so a box carrying a code stays).
                       - *Split touching objects* **on**: when one outline encloses several separate objects, they are
                         counted separately and marked ⚠ *please check*; **off**: overlapping outlines are joined
                         into one object (for objects that SAM finds in pieces).
                    5. **Grouping** (*Grouping by Appearance*) – objects that look alike form one group per material,
                       each group goes to its nearest code. Checkboxes choose what "look alike" means:
                       *Colour*, *Shape* (outline, independent of position and size), *Size*, *Inner lines*
                       (thread, edges, print – useful for grey metal parts). *Every code has at least one object*
                       **on**: no code stays empty.
                    6. **Material memory** – remembers colour and outline of every material from earlier images
                       (up to 60 examples each). It only steps in when a material has at least 5 examples and an
                       object clearly fits another material better. It learns by itself from objects the tool was
                       sure about; *Confirm counts* stores all objects of the last image as checked examples,
                       *Forget last image* undoes the last image, *Reset memory* starts empty (do this after changing
                       light, camera or background).
                    7. **Counting** – objects per material, with a reliability per material (lower when materials
                       look alike, one outline may hold several objects, or objects were split) and the reason;
                       optionally compared with expected counts from a CSV.

                    ### Facts
                    | | |
                    |---|---|
                    | Detection model | **SAM 3** (Segment Anything Model 3, Meta AI, Nov 2025), 860 M parameters |
                    | SAM 3 training (by Meta) | 4 M concepts, 52 M masks annotated by people + AI, plus 1.4 B synthetic masks |
                    | Training on our objects | **none** – SAM 3 is used as is (zero-shot) |
                    | Our part | QR decoding, clean-up rules, grouping by similarity (k-medoids), material memory (stored examples, no neural training) |
                    | Hardware | runs locally on a laptop CPU, about 10–20 s per image |
                    | Camera | 5 MP USB camera, 2592 × 1944 px |
                    | Accuracy (57 test photos, 402 objects) | 96 % of the objects correct, 75 % of the photos counted exactly |
                    | Accuracy (72 rendered photos of metal parts) | 86 % of the photos counted exactly |
                """).strip(),
            )


        gr.Markdown(" ") 
        gr.Markdown(" ") 
        gr.Markdown(" ") 
        gr.Markdown(" ") 

        with gr.Row(equal_height=False):
            # ===== LEFT =====
            with gr.Column(scale=3, min_width=500):
                gr.Markdown("## Input")
                gr.Markdown("#### Prompts")
                prompt_text = gr.Textbox(
                        value="foreground object",
                        label="Prompt",
                        show_label=False,
                        info="Describe the target objects for segmentation.",
                        elem_classes=["custom-label"]  
                    )
                gr.Markdown(" ") 
                gr.Markdown(" ") 
                if CAMERA_MODE:
                    gr.Markdown("#### Live Camera")
                    gr.HTML('<img src="/stream" />', elem_classes=["live-frame"])
                    input_image = gr.State(None)
                else:
                    gr.Markdown("#### Image")
                    input_image = gr.Image(
                        type="filepath",
                        label="Upload Image",
                        sources=["upload"],
                        elem_classes=["image-frame"],
                    )
                with gr.Accordion("Validation Data (CSV)", open=False):
                    csv_file = gr.File(
                        label="Upload CSV",
                        file_types=[".csv"],
                        elem_classes=["csv-frame"],
                    )
                    gr.Markdown("#### CSV Column Mapping")
                    gr.Markdown("Name of Filename Column", elem_classes=["custom-label"])
                    col_file = gr.Dropdown(
                        choices=[],
                        show_label=False,
                        elem_classes=["param-slider"],
                    )

                    gr.Markdown("Name of Anchor Column", elem_classes=["custom-label"])
                    col_anchor = gr.Dropdown(
                        choices=[],
                        show_label=False,
                        elem_classes=["param-slider"],
                    )

                    gr.Markdown("Name of Expected-Count Column", elem_classes=["custom-label"])
                    col_count = gr.Dropdown(
                        choices=[],
                        show_label=False,
                        elem_classes=["param-slider"],
                    )

                    gr.Markdown("Name of Object-Name-Column", elem_classes=["custom-label"])
                    col_name = gr.Dropdown(
                        choices=[],
                        show_label=False,
                        elem_classes=["param-slider"],
                    )

                run_btn = gr.Button("Capture & Analyze" if CAMERA_MODE else "Run", elem_classes=["run-btn"])
                gr.Markdown(" ")
                gr.Markdown(" ")
                if not CAMERA_MODE:
                    clear_btn = gr.Button("✕ Clear Image")
                    gr.Markdown(" ")
                    gr.Markdown(" ")
                gr.Markdown("#### Adjust Parameters")
                with gr.Accordion("Grouping by Appearance", open=False):
                    gr.Markdown("Which features tell the materials apart when objects are grouped (assign_mode "
                                "\"appearance\"; with \"memory\" for the first grouping step, the memory "
                                "itself compares colour and shape). Colourful items: colour + shape; "
                                "grey/metal parts: add inner lines. All off = colour.")
                    use_colour = gr.Checkbox(label="Colour", value=UI_DEFAULTS["use_colour"])
                    use_shape = gr.Checkbox(label="Shape (outline)", value=UI_DEFAULTS["use_shape"])
                    use_size = gr.Checkbox(label="Size", value=UI_DEFAULTS["use_size"])
                    use_inner_lines = gr.Checkbox(label="Inner lines (thread, edges, print)",
                                                  value=UI_DEFAULTS["use_inner_lines"])
                with gr.Accordion("Material Memory", open=False):
                    memory_info = gr.Markdown(memory_status())
                    gr.Markdown("After an analysis: confirm the counts if they are right (the objects become "
                                "confirmed references), or forget the image if they are wrong.")
                    with gr.Row():
                        confirm_btn = gr.Button("✓ Confirm counts of last image")
                        forget_btn = gr.Button("↶ Forget last image")
                        reset_memory_btn = gr.Button("Reset memory")
                    confirm_btn.click(fn=confirm_last_image, outputs=memory_info)
                    forget_btn.click(fn=forget_last_image, outputs=memory_info)
                    reset_memory_btn.click(fn=reset_memory, outputs=memory_info)
                with gr.Accordion("Anchor Types", open=False):
                    use_qr_anchor = gr.Checkbox(
                        label="QR Codes",
                        value=True
                    )

                    use_barcode_anchor = gr.Checkbox(
                        label="Barcodes",
                        value=False
                    )

                with gr.Accordion("Counting Rules", open=False):
                    qr_carrier_counts = gr.Checkbox(
                        label="Object carrying the code counts",
                        info="Off: the card or label the code is printed on is not counted",
                        value=UI_DEFAULTS["qr_carrier_counts"]
                    )
                    min_one_per_code = gr.Checkbox(
                        label="Every code has at least one object",
                        info="On: no empty locations on the sheet (an empty shelf would need this off)",
                        value=UI_DEFAULTS["min_one_per_code"]
                    )
                    split_touching = gr.Checkbox(
                        label="Split touching objects",
                        info="On: one outline around several objects is split (⚠ please check if unsure). "
                             "Off: overlapping outlines are joined (objects found in pieces)",
                        value=UI_DEFAULTS["split_touching"]
                    )
                with gr.Accordion("Segmentation", open=False):
                    with gr.Row(equal_height=True):
                        gr.Markdown("#### Object Criteria:")
                        segmentation_info_btn = gr.Button("ℹ️", scale=0, min_width=20)
                    min_object_size = gr.Slider(
                        0, 5, value=UI_DEFAULTS["min_object_size"],
                        step=0.1,
                        show_label=False,
                        info="Minimum Object Size",
                        elem_classes=["param-slider"]
                    )
                    gr.Markdown("")
                    max_object_size = gr.Slider(
                        0, 100, value=UI_DEFAULTS["max_object_size"],
                        step=1,
                        show_label=False,
                        info="Maximum Object Size",
                        elem_classes=["param-slider"]
                    )
                    gr.Markdown("")
                    sam_score_th = gr.Slider(
                        0.15, 0.5, value=UI_DEFAULTS["sam_score_th"],
                        step=0.05,
                        show_label=False,
                        info="SAM confidence: lower finds more objects, but also more false ones",
                        elem_classes=["param-slider"]
                    )
                    gr.HTML("<div style='height:12px;'></div>")
                    
                with gr.Accordion("Grouping (old assignment)", open=False, visible=LEGACY_GROUPING):
                    with gr.Row(equal_height=True):
                        gr.Markdown("#### Hard Criteria")
                        hardcriteria_info_btn = gr.Button("ℹ️", scale=0, min_width=20)
                    size_tolerance = gr.Slider(
                        0, 1, value=UI_DEFAULTS["size_tolerance"],
                        show_label=False,
                        info="Size Tolerance",
                        elem_classes=["param-slider"]
                    )
                    gr.Markdown("")
                    shape_tolerance = gr.Slider(
                        0, 1, value=UI_DEFAULTS["shape_tolerance"],
                        show_label=False,
                        info="Shape Tolerance",
                        elem_classes=["param-slider"]
                    )
                    gr.HTML("<div style='height:18px;'></div>")



                    with gr.Row(equal_height=True):
                        gr.Markdown("#### Soft Criteria")
                        softcriteria_info_btn = gr.Button("ℹ️", scale=0, min_width=20)
                    choices = [
                        ("No Influence", 0),
                        ("Low Influence", 1),
                        ("Medium Influence", 2),
                        ("High Influence", 3),
                    ]

                    def with_preset(value):
                        # keep the exact config value selectable (e.g. beta 1.5), no rounding to a level
                        if any(v == value for _, v in choices):
                            return choices
                        return sorted(choices + [(f"Preset ({value:g})", value)], key=lambda c: c[1])

                    with gr.Row():
                        size_influence = gr.Radio(
                            choices=with_preset(UI_DEFAULTS["size_influence"]),
                            value=UI_DEFAULTS["size_influence"],
                            label="Size Influence",
                            elem_classes=["param-slider", "influence-radio"]
                        )

                        shape_influence = gr.Radio(
                            choices=with_preset(UI_DEFAULTS["shape_influence"]),
                            value=UI_DEFAULTS["shape_influence"],
                            label="Shape Influence",
                            elem_classes=["param-slider", "influence-radio"]
                        )

                        qr_proximity_influence = gr.Radio(
                            choices=with_preset(UI_DEFAULTS["qr_proximity_influence"]),
                            value=UI_DEFAULTS["qr_proximity_influence"],
                            label="QR Proximity Influence",
                            elem_classes=["param-slider", "influence-radio"]
                        )

                        neighbor_influence = gr.Radio(
                            choices=with_preset(UI_DEFAULTS["neighbor_influence"]),
                            value=UI_DEFAULTS["neighbor_influence"],
                            label="Neighborhood Influence",
                            elem_classes=["param-slider", "influence-radio"]
                        )


                    with gr.Row():
                        btn_none = gr.Button("All same Influence")

                    btn_none.click(lambda: set_all(1), outputs=[size_influence, shape_influence, qr_proximity_influence, neighbor_influence])

                with gr.Accordion("Filtering (old assignment)", open=False, visible=LEGACY_GROUPING):
                    with gr.Row(equal_height=True):
                        gr.Markdown("Outlier Removal Criteria")
                        filter_info_btn = gr.Button("ℹ️", scale=0, min_width=20)

                    remove_outliers = gr.Checkbox(
                        label="Outlier Removal",
                        value=UI_DEFAULTS["remove_outliers"]
                    )

                    remove_unusual_size = gr.Checkbox(
                        label="Remove Unusual Sizes",
                        value=UI_DEFAULTS["remove_unusual_size"]
                    )

                    remove_unusual_shape = gr.Checkbox(
                        label="Remove Unusual Shapes",
                        value=UI_DEFAULTS["remove_unusual_shape"]
                    )

                    remove_unusual_texture = gr.Checkbox(
                        label="Remove Unusual Textures",
                        value=UI_DEFAULTS["remove_unusual_texture"]
                    )

                    remove_unusual_color = gr.Checkbox(
                        label="Remove Unusual Colors",
                        value=UI_DEFAULTS["remove_unusual_color"]
                    )

                    remove_reflections = gr.Checkbox(
                        label="Remove Objects with Strong Reflection Deviations",
                        value=UI_DEFAULTS["remove_reflections"]
                    )   
            with gr.Column(scale=1, min_width=50):
                gr.Markdown("")

            # ===== RIGHT =====
            with gr.Column(scale=6, min_width=600):
                gr.Markdown("## Results")

                output_image = gr.Image(
                label="Processed Image",
                interactive=False,
                format="png",
                elem_classes=["result-frame"],
                )

                gr.Markdown("#### Inventory Summary")
                output_html = gr.HTML(
                    value="<div style='color:#94a3b8;'>No feedback yet.</div>",
                    elem_classes=["result-html"],
                )
    hardcriteria_info_btn.click(
        fn=show_hardcriteria_info,
        inputs=[],
        outputs=[]
    )
    softcriteria_info_btn.click(
        fn=show_softcriteria_info,
        inputs=[],
        outputs=[]
    )
    segmentation_info_btn.click(
        fn=show_segmentation_info,
        inputs=[],
        outputs=[]
    )
    filter_info_btn.click(
        fn=show_filter_info,
        inputs=[],
        outputs=[]
    )
    #gr.Info("")
    csv_file.change(
        fn=update_column_dropdowns,
        inputs=[csv_file, col_file, col_anchor, col_count, col_name],
        outputs=[col_file, col_anchor, col_count, col_name],
    )


    run_btn.click(
        fn=run_pipeline,
        inputs=[
            input_image,
            min_object_size,
            max_object_size,
            prompt_text,
            size_tolerance,
            shape_tolerance,
            size_influence,
            shape_influence,
            qr_proximity_influence,
            neighbor_influence,
            remove_outliers,
            remove_unusual_size,
            remove_unusual_shape,
            remove_unusual_texture,
            remove_unusual_color,
            remove_reflections,
            csv_file,
            col_file,
            col_anchor,
            col_count,
            col_name,
            use_qr_anchor,
            use_barcode_anchor,
            qr_carrier_counts,
            use_colour,
            use_shape,
            use_size,
            use_inner_lines,
            min_one_per_code,
            split_touching,
            sam_score_th,
        ],
        outputs=[output_image, output_html],
    ).then(fn=memory_status, outputs=memory_info)


    if not CAMERA_MODE:
        clear_btn.click(
            fn=clear_image,
            outputs=input_image
        )


if __name__ == "__main__":
    if CAMERA_MODE:
        from fastapi import FastAPI
        from fastapi.responses import StreamingResponse
        import uvicorn

        app = FastAPI()

        @app.get("/stream")
        def stream():
            return StreamingResponse(camera.mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame")

        app = gr.mount_gradio_app(app, demo, path="/", css=css, theme=theme)
        uvicorn.run(app, host="127.0.0.1", port=7860)
    else:
        demo.launch(css=css, theme=theme)