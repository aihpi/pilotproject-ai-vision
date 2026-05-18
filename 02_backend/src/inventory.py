import base64
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Optional
import csv
import json
import threading
import time

import cv2
import numpy as np

from pipeline import process_image, load_image
from config import QrConfig, BarcodeConfig
import config_web as preset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WECHAT_DIR = PROJECT_ROOT / "04_models" / "wechat_qr"
_LOGO_PATH = PROJECT_ROOT / "00_aisc" / "img" / "logo_aisc_bmftr.jpg"


def _logo_base64() -> str:
    if not _LOGO_PATH.exists():
        return ""
    with open(_LOGO_PATH, "rb") as f:
        return base64.b64encode(f.read()).decode()


_VIEWER_CSS = """
.app-shell {
    max-width: 1600px;
    margin: 0 auto;
    padding: 16px;
}

.logo-bar {
    display: flex;
    justify-content: center;
    align-items: center;
    width: 100%;
    margin: 0 0 16px 0;
}

.logo-bar img {
    max-height: 100px;
    width: auto;
    display: block;
}

#inv-refresh-btn {
    position: absolute !important;
    width: 1px !important;
    height: 1px !important;
    overflow: hidden !important;
    opacity: 0 !important;
    pointer-events: none !important;
}
"""

_DEFAULT_PROMPTS = ("foreground object", "small item", )

STATUS_SUCCESS = "success"
STATUS_QR_NOT_DETECTED = "qr_not_detected"
STATUS_QR_GROUP_MISSING = "qr_group_missing"
STATUS_WRONG_OBJECT_COUNT = "wrong_object_count"
STATUS_NO_EXPECTED_DATA = "no_expected_data"


@dataclass
class AnchorResult:
    anchor_text: str
    expected: int
    detected: int
    ok: bool
    object_name: str = ""
    trust_score: Optional[float] = None


@dataclass
class InventoryResult:
    status: str
    ok: bool
    per_anchor: dict
    message: str
    image_name: str = ""
    trust_score: Optional[float] = None
    failure_reasons: list = field(default_factory=list)
    total_detected: Optional[int] = None
    total_expected: Optional[int] = None

    def to_json(self, **kwargs) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, **kwargs)


def _default_qr_config() -> QrConfig:
    return QrConfig(
        enabled=True,
        wechat_models={
            "detect_prototxt": str(WECHAT_DIR / "detect.prototxt"),
            "detect_caffemodel": str(WECHAT_DIR / "detect.caffemodel"),
            "sr_prototxt": str(WECHAT_DIR / "sr.prototxt"),
            "sr_caffemodel": str(WECHAT_DIR / "sr.caffemodel"),
        },
    )


def _load_expected_for_image(
    csv_path: Path,
    image_name: str,
    file_col: str,
    qr_col: str,
    count_col: str,
    name_col: str = "Object Name",
) -> dict:
    expected: dict = {}
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            file = (row.get(file_col) or "").strip()
            if file != image_name:
                continue
            qr = (row.get(qr_col) or "").strip()
            count = (row.get(count_col) or "").strip()
            if not qr or not count:
                continue
            name = (row.get(name_col) or "").strip() if name_col else ""
            expected[qr] = {"count": int(float(count)), "name": name}
    return expected


def _analyze_failure(
    expected_groups: dict,
    got: dict,
    nqr: int,
    nkept: int,
    n_rejected: int,
    ndropped: int,
) -> list:
    reasons = []

    if nqr == 0:
        reasons.append("No QR code detected.")
    if nkept == 0:
        reasons.append("No objects segmented.")
    if n_rejected > 0:
        reasons.append(f"{n_rejected} object(s) rejected by filtering logic.")
    if ndropped > 0:
        reasons.append(f"{ndropped} mask(s) discarded during segmentation (too small/large).")

    expected_keys = set(expected_groups.keys())
    got_keys = set(got.keys())
    missing = sorted(expected_keys - got_keys)
    unexpected = sorted(got_keys - expected_keys)

    if missing:
        reasons.append("Expected anchor(s) not detected: " + ", ".join(missing))
    if unexpected:
        reasons.append("Unexpected anchor(s) detected: " + ", ".join(unexpected))

    for qr in sorted(expected_keys & got_keys):
        entry = expected_groups.get(qr, {})
        exp_count = int(entry.get("count", 0))
        act_count = int(got.get(qr, 0))
        if exp_count != act_count:
            label = entry.get("name") or qr
            if act_count < exp_count:
                reasons.append(f"Too few objects for {label}: {act_count} of {exp_count}.")
            else:
                reasons.append(f"Too many objects for {label}: {act_count} of {exp_count}.")
    return reasons


def _trust_color(score: Optional[float]) -> tuple[str, str, str]:
    """Return (label, fg_color, bg_color) for a reliability score."""
    if score is None:
        return ("Unknown", "#94a3b8", "#475569")
    if score > 0.75:
        return ("High", "#16a34a", "#56b57c")
    if score > 0.5:
        return ("Moderate", "#ca8a04", "#fde68a")
    return ("Low", "#6d1414", "#E06868")


def _render_cards_html(result: InventoryResult) -> str:
    """Build the right-side result panel HTML (overall + per-anchor + reasons)."""
    parts: list[str] = []

    label, trust_fg, trust_bg = _trust_color(result.trust_score)
    score_text = f"{result.trust_score:.2f}" if result.trust_score is not None else "—"
    overall_status = "OK" if result.ok else "FAILED"
    overall_border = "#16a34a" if result.ok else "#6d1414"
    overall_bg = "#1e3a2c" if result.ok else "#3a1f1f"

    parts.append(f"""
    <div style="
        border: 1px solid {overall_border};
        background: {overall_bg};
        color: #e5e7eb;
        border-radius: 14px;
        padding: 14px 16px;
        margin-bottom: 12px;
        box-shadow: 0 4px 14px rgba(0,0,0,0.18);
    ">
        <div style="font-size: 16px; font-weight: 700; margin-bottom: 6px;">
            {result.image_name or 'Result'}
        </div>
        <div style="margin-bottom: 4px;">
            Status: <span style="font-weight: 700; color: {overall_border};">{overall_status}</span>
            <span style="margin-left: 12px; color: #cbd5e1;">({result.status})</span>
        </div>
        <div>
            Reliability: <b>{score_text}</b>
            <span style="margin-left: 6px; padding: 2px 8px; border-radius: 8px;
                         background: {trust_bg}; color: #0b1220; font-weight: 700;">
                {label}
            </span>
        </div>
    </div>
    """)

    if result.status == STATUS_QR_NOT_DETECTED and result.total_detected is not None:
        td = int(result.total_detected)
        te = int(result.total_expected or 0)
        total_ok = td == te
        t_border = "#16a34a" if total_ok else "#6d1414"
        t_bg = "#1e3a2c" if total_ok else "#3a1f1f"
        t_badge = "OK" if total_ok else "FAILED"
        parts.append(f"""
        <div style="
            border: 1px solid {t_border};
            background: {t_bg};
            color: #e5e7eb;
            border-radius: 14px;
            padding: 14px 16px;
            margin-bottom: 10px;
            box-shadow: 0 4px 14px rgba(0,0,0,0.18);
        ">
            <div style="font-size: 16px; font-weight: 700;">
                Total count (no anchor)
            </div>
            <div style="color: #cbd5e1; font-size: 13px; margin-top: 2px;">
                Aggregated across all expected anchors
            </div>
            <div style="margin-top: 8px;">Expected: <b>{te}</b></div>
            <div>Detected: <b>{td}</b></div>
            <div style="margin-top: 10px; font-weight: 700; color: {t_border};">
                {t_badge}
            </div>
        </div>
        """)

    for anchor, ar in result.per_anchor.items():
        border = "#16a34a" if ar.ok else "#6d1414"
        bg = "#1e3a2c" if ar.ok else "#3a1f1f"
        badge = "OK" if ar.ok else "FAILED"
        name_line = (
            f"<div style='color: #cbd5e1; font-size: 13px; margin-top: 2px;'>{ar.object_name}</div>"
            if ar.object_name else ""
        )
        trust_line = ""
        if ar.trust_score is not None:
            t_label, t_fg, t_bg = _trust_color(ar.trust_score)
            trust_line = (
                f"<div style='margin-top:6px;'>Reliability: <b>{ar.trust_score:.2f}</b> — "
                f"<span style='color:{t_fg}; font-weight:700;'>{t_label}</span></div>"
            )
        parts.append(f"""
        <div style="
            border: 1px solid {border};
            background: {bg};
            color: #e5e7eb;
            border-radius: 14px;
            padding: 14px 16px;
            margin-bottom: 10px;
            box-shadow: 0 4px 14px rgba(0,0,0,0.18);
        ">
            <div style="font-size: 16px; font-weight: 700;">{ar.anchor_text}</div>
            {name_line}
            <div style="margin-top: 8px;">Expected: <b>{ar.expected}</b></div>
            <div>Detected: <b>{ar.detected}</b></div>
            {trust_line}
            <div style="margin-top: 10px; font-weight: 700; color: {border};">
                {badge}
            </div>
        </div>
        """)

    if result.failure_reasons:
        items = "".join(f"<li>{r}</li>" for r in result.failure_reasons)
        parts.append(f"""
        <div style="
            border: 1px solid #f59e0b;
            background: #422a08;
            color: #fde68a;
            border-radius: 14px;
            padding: 12px 16px;
            margin-bottom: 10px;
        ">
            <div style="font-weight: 700; margin-bottom: 6px;">Possible Failure Reasons</div>
            <ul style="margin: 0 0 0 18px; padding: 0;">{items}</ul>
        </div>
        """)

    return "\n".join(parts)


def _draw_banner(image: np.ndarray, ok: bool, lines: list[str]) -> np.ndarray:
    out = image.copy()
    color = (0, 180, 0) if ok else (0, 0, 255)
    box_h = 40 + 28 * len(lines)
    cv2.rectangle(out, (0, 0), (out.shape[1], box_h), (255, 255, 255), -1)
    cv2.rectangle(out, (0, 0), (out.shape[1] - 1, box_h - 1), color, 2)
    y = 30
    for i, line in enumerate(lines):
        col = color if i == 0 else (30, 30, 30)
        cv2.putText(out, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
        y += 26
    return out


def check_inventory(
    image_path,
    csv_path,
    *,
    file_col: str = "Filename",
    qr_col: str = "Anchor",
    object_count_col: str = "Amount",
    name_col: str = "Object Name",
    config=None,
    min_area_frac: Optional[float] = None,
    max_area_frac: Optional[float] = None,
    device: str = "cpu",
    prompts: Optional[tuple[str, ...]] = None,
    qr_config: Optional[QrConfig] = None,
    barcode_config: Optional[BarcodeConfig] = None,
    save_image_to=None,
    show: bool = False,
    server_port: int = 7861,
) -> tuple[InventoryResult, np.ndarray]:
    image_path = Path(image_path)
    csv_path = Path(csv_path)

    config = config if config is not None else preset.config
    min_area_frac = min_area_frac if min_area_frac is not None else preset.min_area_frac
    max_area_frac = max_area_frac if max_area_frac is not None else preset.max_area_frac
    prompts = prompts if prompts is not None else _DEFAULT_PROMPTS
    qr_config = qr_config if qr_config is not None else _default_qr_config()
    barcode_config = barcode_config if barcode_config is not None else BarcodeConfig(enabled=False)

    expected = _load_expected_for_image(
        csv_path, image_path.name, file_col, qr_col, object_count_col, name_col
    )

    if not expected:
        bgr, _ = load_image(str(image_path))
        msg = f"Image '{image_path.name}' is not in the CSV — no expected counts available."
        annotated = _draw_banner(bgr, False, ["NO EXPECTED DATA", msg])
        result = InventoryResult(
            status=STATUS_NO_EXPECTED_DATA,
            ok=False,
            per_anchor={},
            message=msg,
            image_name=image_path.name,
        )
        return _finalize(result, annotated, save_image_to, show, server_port)

    bgr, rgb = load_image(str(image_path))
    expected_qrs = sorted(expected.keys())

    dbg, groups, rejected, nqr, nkept, ndropped, trust_score = process_image(
        bgr,
        rgb,
        config=config,
        device=device,
        prompts=prompts,
        min_area_frac=min_area_frac,
        max_area_frac=max_area_frac,
        expected_qrs=expected_qrs,
        qr_config=qr_config,
        barcode_config=barcode_config,
    )

    if nqr == 0:
        per_anchor = {
            qr: AnchorResult(
                anchor_text=qr,
                expected=int(expected[qr]["count"]),
                detected=0,
                ok=False,
                object_name=expected[qr].get("name", ""),
            )
            for qr in expected_qrs
        }
        total_detected = sum(len(g.get("items", [])) for g in groups)
        total_expected = sum(int(e["count"]) for e in expected.values())
        ok_total = total_detected == total_expected
        msg = (
            f"No anchor detected. Expected anchors: {', '.join(expected_qrs)}. "
            f"Detected {total_detected} object(s) total vs {total_expected} expected."
        )
        annotated = _draw_banner(
            dbg, False,
            [
                "NO ANCHOR",
                f"Detected {total_detected} of {total_expected} objects (total)",
                f"Expected anchors: {', '.join(expected_qrs)}",
            ],
        )
        reasons = _analyze_failure(expected, {}, nqr, nkept, len(rejected), ndropped)
        result = InventoryResult(
            status=STATUS_QR_NOT_DETECTED,
            ok=ok_total,
            per_anchor=per_anchor,
            message=msg,
            image_name=image_path.name,
            trust_score=trust_score,
            failure_reasons=reasons,
            total_detected=total_detected,
            total_expected=total_expected,
        )
        return _finalize(result, annotated, save_image_to, show, server_port)

    detected: dict = {}
    group_trust: dict = {}
    for g in groups:
        qr = g.get("qr")
        if qr and qr.get("text"):
            text = qr["text"]
            detected[text] = detected.get(text, 0) + len(g["items"])
            ts = g.get("trust_score")
            if ts is not None:
                group_trust[text] = ts

    missing = sorted(set(expected_qrs) - set(detected.keys()))

    per_anchor = {
        qr: AnchorResult(
            anchor_text=qr,
            expected=int(expected[qr]["count"]),
            detected=int(detected.get(qr, 0)),
            ok=int(detected.get(qr, 0)) == int(expected[qr]["count"]),
            object_name=expected[qr].get("name", ""),
            trust_score=group_trust.get(qr),
        )
        for qr in expected_qrs
    }

    if missing:
        msg = f"Anchor not decoded or not assigned to any group: {', '.join(missing)}"
        annotated = _draw_banner(
            dbg, False,
            ["FAILED", "Reason: anchor not decoded or not assigned to a group",
             f"Missing: {', '.join(missing)}"],
        )
        reasons = _analyze_failure(expected, detected, nqr, nkept, len(rejected), ndropped)
        result = InventoryResult(
            status=STATUS_QR_GROUP_MISSING,
            ok=False,
            per_anchor=per_anchor,
            message=msg,
            image_name=image_path.name,
            trust_score=trust_score,
            failure_reasons=reasons,
        )
        return _finalize(result, annotated, save_image_to, show, server_port)

    mismatches = [a for a in per_anchor.values() if not a.ok]

    if mismatches:
        lines = ["FAILED", "Reason: wrong object count"]
        lines.extend(
            f"{a.anchor_text}: expected {a.expected}, detected {a.detected}"
            for a in mismatches
        )
        annotated = _draw_banner(dbg, False, lines)
        msg = "Wrong object count: " + ", ".join(
            f"{a.anchor_text} (expected {a.expected}, detected {a.detected})"
            for a in mismatches
        )
        reasons = _analyze_failure(expected, detected, nqr, nkept, len(rejected), ndropped)
        result = InventoryResult(
            status=STATUS_WRONG_OBJECT_COUNT,
            ok=False,
            per_anchor=per_anchor,
            message=msg,
            image_name=image_path.name,
            trust_score=trust_score,
            failure_reasons=reasons,
        )
        return _finalize(result, annotated, save_image_to, show, server_port)

    lines = ["SUCCESS"] + [
        f"{a.anchor_text}: {a.detected} objects" for a in per_anchor.values()
    ]
    annotated = _draw_banner(dbg, True, lines)
    result = InventoryResult(
        status=STATUS_SUCCESS,
        ok=True,
        per_anchor=per_anchor,
        message="",
        image_name=image_path.name,
        trust_score=trust_score,
        failure_reasons=[],
    )
    return _finalize(result, annotated, save_image_to, show, server_port)


def _finalize(
    result: InventoryResult,
    annotated: np.ndarray,
    save_image_to,
    show: bool,
    server_port: int,
) -> tuple[InventoryResult, np.ndarray]:
    if save_image_to is not None:
        cv2.imwrite(str(save_image_to), annotated)
    if show:
        _push_to_viewer(result, annotated, server_port)
    return result, annotated


# ----------------------- Viewer -----------------------

_LOCK = threading.Lock()
_RESULTS: list[tuple[InventoryResult, np.ndarray]] = []
_DEMO = None

_FILTER_CHOICES = ["all", "success", "failed", "no anchor", "wrong count"]


def _push_to_viewer(result: InventoryResult, image_bgr: np.ndarray, server_port: int):
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    _ensure_viewer_running(server_port)
    with _LOCK:
        _RESULTS.append((result, image_rgb))


def _passes_filter(r: InventoryResult, flt: str) -> bool:
    if flt == "all":
        return True
    if flt == "success":
        return r.ok
    if flt == "failed":
        return not r.ok
    if flt == "no anchor":
        return r.status == STATUS_QR_NOT_DETECTED
    if flt == "wrong count":
        return r.status == STATUS_WRONG_OBJECT_COUNT
    return True


def _status_icon(r: InventoryResult) -> str:
    if r.ok:
        return "OK"
    if r.status == STATUS_QR_NOT_DETECTED:
        return "--"
    return "X"


def _ensure_viewer_running(server_port: int):
    global _DEMO
    if _DEMO is not None:
        return

    import gradio as gr

    def _list_rows(flt: str, search: str):
        with _LOCK:
            snapshot = list(_RESULTS)
        s = (search or "").lower()
        out = []
        for r, _ in snapshot:
            if not _passes_filter(r, flt):
                continue
            if s and s not in r.image_name.lower():
                continue
            out.append(r)
        return out

    def list_data(flt: str, search: str):
        rows = _list_rows(flt, search)

        if not rows:
            html = (
                "<div style='padding: 24px; color: #94a3b8; text-align: center;'>"
                "No images yet. Waiting for results..."
                "</div>"
            )
            return html, gr.update(choices=[], value=None)

        items_html = []
        items_html.append(
            "<table style='width: 100%; border-collapse: collapse; "
            "color: #e5e7eb; font-size: 14px;'>"
            "<thead><tr>"
            "<th style='padding: 6px 8px; text-align: left; border-bottom: 1px solid #334155;'></th>"
            "<th style='padding: 6px 8px; text-align: left; border-bottom: 1px solid #334155;'>File</th>"
            "<th style='padding: 6px 8px; text-align: left; border-bottom: 1px solid #334155;'>Status</th>"
            "</tr></thead><tbody>"
        )
        for r in rows:
            icon = _status_icon(r)
            icon_color = "#16a34a" if r.ok else "#6d1414"
            items_html.append(
                f"<tr>"
                f"<td style='padding: 6px 8px; color: {icon_color}; "
                f"font-weight: 700; border-bottom: 1px solid #1f2937;'>{icon}</td>"
                f"<td style='padding: 6px 8px; border-bottom: 1px solid #1f2937;'>"
                f"{r.image_name}</td>"
                f"<td style='padding: 6px 8px; color: #cbd5e1; "
                f"border-bottom: 1px solid #1f2937;'>{r.status}</td>"
                f"</tr>"
            )
        items_html.append("</tbody></table>")

        choices = [r.image_name for r in rows]
        return "".join(items_html), gr.update(choices=choices)

    def select_detail(image_name: str):
        empty = "_Select an image from the list on the left._"
        if not image_name:
            return None, empty, ""
        with _LOCK:
            match = None
            for r, img in _RESULTS:
                if r.image_name == image_name:
                    match = (r, img)
                    break
        if match is None:
            return None, empty, ""
        r, img = match
        color = "#16a34a" if r.ok else "#6d1414"
        badge = (
            f"### <span style='color:{color}'>{r.status.upper()}</span>"
            f"<br><small>{r.image_name}</small>"
        )
        cards_html_value = _render_cards_html(r)
        return img, badge, cards_html_value

    theme = gr.themes.Soft(
        primary_hue="gray",
        secondary_hue="gray",
        neutral_hue="slate",
    ).set(
        body_background_fill="#0f172a",
        body_text_color="#e5e7eb",
        body_text_color_subdued="#cbd5e1",
        background_fill_primary="#111827",
        background_fill_secondary="#0b1220",
        block_background_fill="#111827",
        block_border_color="#334155",
        block_label_background_fill="#0b1220",
        block_label_text_color="#e5e7eb",
        block_title_text_color="#f8fafc",
        input_background_fill="#0b1220",
        input_background_fill_focus="#0b1220",
        input_border_color="#334155",
        input_placeholder_color="#94a3b8",
        button_secondary_background_fill="#1f2937",
        button_secondary_background_fill_hover="#334155",
        button_secondary_text_color="#e5e7eb",
        table_border_color="#334155",
        table_even_background_fill="#111827",
        table_odd_background_fill="#0b1220",
        table_text_color="#e5e7eb",
        border_color_primary="#334155",
        border_color_accent="#334155",
        panel_background_fill="#111827",
        color_accent_soft="#1f2937",
    )

    logo_b64 = _logo_base64()
    logo_html = (
        f'<div class="logo-bar"><img src="data:image/jpeg;base64,{logo_b64}" '
        f'alt="AISC BMFTR Logo" /></div>'
        if logo_b64 else ""
    )

    with gr.Blocks(title="Inventory Viewer", theme=theme, css=_VIEWER_CSS) as demo:
        with gr.Column(elem_classes=["app-shell"]):
            if logo_html:
                gr.HTML(logo_html)

            gr.Markdown("# Inventory Viewer")
            gr.Markdown(
                "Live overview of the batch-processed images. "
                "Pick an image from the dropdown to see details.",
                elem_classes=["intro-text"],
            )

            with gr.Row():
                with gr.Column(scale=2):
                    gr.Markdown("### Processed Images")
                    filter_dd = gr.Dropdown(
                        choices=_FILTER_CHOICES,
                        value="all",
                        label="Filter",
                    )
                    search_box = gr.Textbox(label="Search (filename)", value="")
                    image_selector = gr.Dropdown(
                        choices=[],
                        value=None,
                        label="Select image to view",
                        interactive=True,
                    )
                    list_html = gr.HTML(value="")
                with gr.Column(scale=3):
                    gr.Markdown("### Detail View")
                    status_md = gr.Markdown("_Select an image from the list on the left._")
                    image_out = gr.Image(label="Output image", type="numpy")
                    cards_html = gr.HTML(value="")

            refresh_btn = gr.Button("refresh", visible=True, elem_id="inv-refresh-btn")

        refresh_btn.click(
            list_data,
            inputs=[filter_dd, search_box],
            outputs=[list_html, image_selector],
        )

        demo.load(
            list_data,
            inputs=[filter_dd, search_box],
            outputs=[list_html, image_selector],
        )

        filter_dd.change(
            list_data,
            inputs=[filter_dd, search_box],
            outputs=[list_html, image_selector],
        )
        search_box.input(
            list_data,
            inputs=[filter_dd, search_box],
            outputs=[list_html, image_selector],
        )

        image_selector.change(
            select_detail,
            inputs=[image_selector],
            outputs=[image_out, status_md, cards_html],
        )

        demo.load(
            fn=None,
            inputs=None,
            outputs=None,
            js="""
            () => {
                if (window._invRefreshSet) { return; }
                window._invRefreshSet = true;
                console.log('[InvViewer] auto-refresh installer firing');
                setInterval(() => {
                    let btn = document.getElementById('inv-refresh-btn');
                    if (btn && btn.tagName !== 'BUTTON') {
                        btn = btn.querySelector('button');
                    }
                    if (!btn) {
                        const candidates = document.querySelectorAll('[id*="inv-refresh-btn"] button, button');
                        for (const c of candidates) {
                            if ((c.textContent || '').trim() === 'refresh') { btn = c; break; }
                        }
                    }
                    if (btn) {
                        btn.click();
                    } else {
                        console.warn('[InvViewer] refresh button not found this tick');
                    }
                }, 1000);
            }
            """,
        )

    demo.queue()
    demo.launch(
        server_port=server_port,
        prevent_thread_lock=True,
        inbrowser=True,
        quiet=True,
    )
    _DEMO = demo


def wait_for_viewer():
    global _DEMO
    if _DEMO is None:
        return
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass


def close_viewer():
    global _DEMO
    if _DEMO is not None:
        _DEMO.close()
        _DEMO = None
