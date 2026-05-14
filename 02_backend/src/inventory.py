from __future__ import annotations

from dataclasses import dataclass, asdict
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
import config_default as preset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WECHAT_DIR = PROJECT_ROOT / "04_models" / "wechat_qr"

_DEFAULT_PROMPTS = (
    "part of tubes",
    "objects in layers",
    "foreground object",
    "object",
    "item",
    "thing",
)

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


@dataclass
class InventoryResult:
    status: str
    ok: bool
    per_anchor: dict[str, AnchorResult]
    message: str
    image_name: str = ""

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
) -> dict[str, int]:
    expected: dict[str, int] = {}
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
            expected[qr] = int(float(count))
    return expected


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
    file_col: str = "file",
    qr_col: str = "qr_text",
    object_count_col: str = "object_count",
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
        csv_path, image_path.name, file_col, qr_col, object_count_col
    )

    if not expected:
        bgr, _ = load_image(str(image_path))
        msg = f"Bild '{image_path.name}' steht nicht in der CSV — kein Soll-Vergleich moeglich."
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

    dbg, groups, _rejected, nqr, _nkept, _ndropped, _ts = process_image(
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
        per_anchor = {qr: AnchorResult(qr, expected[qr], 0, False) for qr in expected_qrs}
        msg = f"Kein Anker erkannt. Erwartet: {', '.join(expected_qrs)}"
        annotated = _draw_banner(
            bgr, False,
            ["FAILED", "Grund: Anker nicht erkannt", f"Erwartet: {', '.join(expected_qrs)}"],
        )
        result = InventoryResult(
            status=STATUS_QR_NOT_DETECTED,
            ok=False,
            per_anchor=per_anchor,
            message=msg,
            image_name=image_path.name,
        )
        return _finalize(result, annotated, save_image_to, show, server_port)

    detected: dict[str, int] = {}
    for g in groups:
        qr = g.get("qr")
        if qr and qr.get("text"):
            detected[qr["text"]] = detected.get(qr["text"], 0) + len(g["items"])

    missing = sorted(set(expected_qrs) - set(detected.keys()))

    per_anchor = {
        qr: AnchorResult(
            anchor_text=qr,
            expected=expected[qr],
            detected=int(detected.get(qr, 0)),
            ok=int(detected.get(qr, 0)) == expected[qr],
        )
        for qr in expected_qrs
    }

    if missing:
        msg = f"Anker nicht decodiert oder keiner Gruppe zugeordnet: {', '.join(missing)}"
        annotated = _draw_banner(
            dbg, False,
            ["FAILED", "Grund: Code nicht decodiert oder keiner Gruppe zugeordnet",
             f"Fehlt: {', '.join(missing)}"],
        )
        result = InventoryResult(
            status=STATUS_QR_GROUP_MISSING,
            ok=False,
            per_anchor=per_anchor,
            message=msg,
            image_name=image_path.name,
        )
        return _finalize(result, annotated, save_image_to, show, server_port)

    mismatches = [a for a in per_anchor.values() if not a.ok]

    if mismatches:
        lines = ["FAILED", "Grund: falsche Objektzaehlung"]
        lines.extend(
            f"{a.anchor_text}: erwartet {a.expected}, erkannt {a.detected}"
            for a in mismatches
        )
        annotated = _draw_banner(dbg, False, lines)
        msg = "Falsche Objektzaehlung: " + ", ".join(
            f"{a.anchor_text} (erwartet {a.expected}, erkannt {a.detected})"
            for a in mismatches
        )
        result = InventoryResult(
            status=STATUS_WRONG_OBJECT_COUNT,
            ok=False,
            per_anchor=per_anchor,
            message=msg,
            image_name=image_path.name,
        )
        return _finalize(result, annotated, save_image_to, show, server_port)

    lines = ["SUCCESS"] + [
        f"{a.anchor_text}: {a.detected} Objekte" for a in per_anchor.values()
    ]
    annotated = _draw_banner(dbg, True, lines)
    result = InventoryResult(
        status=STATUS_SUCCESS,
        ok=True,
        per_anchor=per_anchor,
        message="",
        image_name=image_path.name,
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

_FILTER_CHOICES = ["alle", "erfolgreich", "fehlgeschlagen", "kein anker", "falsche zaehlung"]


def _push_to_viewer(result: InventoryResult, image_bgr: np.ndarray, server_port: int):
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    _ensure_viewer_running(server_port)
    with _LOCK:
        _RESULTS.append((result, image_rgb))


def _passes_filter(r: InventoryResult, flt: str) -> bool:
    if flt == "alle":
        return True
    if flt == "erfolgreich":
        return r.ok
    if flt == "fehlgeschlagen":
        return not r.ok
    if flt == "kein anker":
        return r.status == STATUS_QR_NOT_DETECTED
    if flt == "falsche zaehlung":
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

    def list_data(flt: str, search: str):
        with _LOCK:
            snapshot = list(enumerate(_RESULTS))

        rows: list[list] = []
        indices: list[int] = []
        s = (search or "").lower()
        for idx, (r, _) in snapshot:
            if not _passes_filter(r, flt):
                continue
            if s and s not in r.image_name.lower():
                continue
            rows.append([_status_icon(r), r.image_name, r.status])
            indices.append(idx)

        return rows, indices

    def select_detail(evt, indices_state):
        if evt is None or evt.index is None:
            return None, "_Wähle ein Bild aus der Liste links._", [], ""
        row_idx = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
        if indices_state is None or row_idx >= len(indices_state):
            return None, "_Wähle ein Bild aus der Liste links._", [], ""
        global_idx = indices_state[row_idx]
        with _LOCK:
            if global_idx >= len(_RESULTS):
                return None, "_Wähle ein Bild aus der Liste links._", [], ""
            r, img = _RESULTS[global_idx]

        anchor_rows = [
            [a.anchor_text, a.expected, a.detected, "OK" if a.ok else "X"]
            for a in r.per_anchor.values()
        ]
        color = "#28a745" if r.ok else "#dc3545"
        badge = (
            f"### <span style='color:{color}'>{r.status.upper()}</span>"
            f"<br><small>{r.image_name}</small>"
        )
        return img, badge, anchor_rows, r.message

    with gr.Blocks(title="Inventur-Viewer") as demo:
        gr.Markdown("# Inventur-Viewer")

        indices_state = gr.State([])

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Verarbeitete Bilder")
                filter_dd = gr.Dropdown(
                    choices=_FILTER_CHOICES,
                    value="alle",
                    label="Filter",
                )
                search_box = gr.Textbox(label="Suche (Dateiname)", value="")
                table = gr.Dataframe(
                    headers=["", "Datei", "Status"],
                    datatype=["str", "str", "str"],
                    interactive=False,
                    wrap=True,
                )
            with gr.Column(scale=2):
                gr.Markdown("### Detail-Ansicht")
                status_md = gr.Markdown("_Wähle ein Bild aus der Liste links._")
                image_out = gr.Image(label="Output-Bild", type="numpy")
                anchor_table = gr.Dataframe(
                    headers=["Anker", "Soll", "Ist", "OK"],
                    datatype=["str", "number", "number", "str"],
                    interactive=False,
                )
                message_box = gr.Textbox(label="Nachricht", interactive=False)

        timer = gr.Timer(1.0)
        timer.tick(
            list_data,
            inputs=[filter_dd, search_box],
            outputs=[table, indices_state],
        )

        filter_dd.change(
            list_data,
            inputs=[filter_dd, search_box],
            outputs=[table, indices_state],
        )
        search_box.change(
            list_data,
            inputs=[filter_dd, search_box],
            outputs=[table, indices_state],
        )

        table.select(
            select_detail,
            inputs=[indices_state],
            outputs=[image_out, status_md, anchor_table, message_box],
        )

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
