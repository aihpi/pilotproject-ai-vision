import csv
from pathlib import Path
import cv2
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_SRC = PROJECT_ROOT / "02_backend" / "src"
sys.path.insert(0, str(BACKEND_SRC))

from pipeline import process_image
from config import QrConfig, BarcodeConfig
from conftest import FAILED_INVENTORY, INVENTORY_STATS
import config_default as preset


def load_dataset(csv_path: str, img_dir: Path, file_col: str, qr_col: str, object_count_col: str, amount: str, subset_dir: str):
    data = {}
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)

        if not reader.fieldnames:
            raise ValueError("CSV has no header row")

        for row in reader:
            file = (row.get(file_col) or "").strip()
            qr = (row.get(qr_col) or "").strip()
            obj_count = (row.get(object_count_col) or "").strip()
            img_path = (img_dir / file).resolve()

            if not file or not qr or not obj_count:
                continue
            if not img_path.exists():
                continue

            data.setdefault(file, {})[qr] = int(float(obj_count))

    return [(img_dir / filename, qr_map) for filename, qr_map in data.items()]


def pytest_generate_tests(metafunc):
    if "img_path" not in metafunc.fixturenames:
        return

    cfg = metafunc.config
    params = load_dataset(
        cfg.getoption("--csv"),
        Path(cfg.getoption("--img-dir")),
        cfg.getoption("--file-col"),
        cfg.getoption("--qr-col"),
        cfg.getoption("--object-count-col"),
        cfg.getoption("--amount"),
        cfg.getoption("subset_dir"),
    )

    metafunc.parametrize(
        "img_path,expected_groups",
        params,
        ids=[p[0].name for p in params],
    )


def save_result_image(img, out_dir: str, img_name: str, lines, ok=False):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    out = img.copy()
    color = (0, 180, 0) if ok else (0, 0, 255)

    box_h = 40 + 28 * len(lines)
    cv2.rectangle(out, (0, 0), (out.shape[1], box_h), (255, 255, 255), -1)
    cv2.rectangle(out, (0, 0), (out.shape[1] - 1, box_h - 1), color, 2)

    y = 30
    for line in lines:
        cv2.putText(out, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color if y == 30 else (30, 30, 30), 2)
        y += 26

    cv2.imwrite(str(out_dir / img_name), out)


def test_object_grouping(img_path: Path, expected_groups, pytestconfig):
    INVENTORY_STATS["total"] += 1
    prompts_raw = pytestconfig.getoption("--grouping-prompts")
    prompts = tuple(p.strip() for p in prompts_raw.split(",") if p.strip())
    device = pytestconfig.getoption("--device")
    success_dir = pytestconfig.getoption("--inventory-success-dir")
    failed_dir = pytestconfig.getoption("--inventory-failed-dir")

    wechat_models = {
        "detect_prototxt": "04_models/wechat_qr/detect.prototxt",
        "detect_caffemodel": "04_models/wechat_qr/detect.caffemodel",
        "sr_prototxt": "04_models/wechat_qr/sr.prototxt",
        "sr_caffemodel": "04_models/wechat_qr/sr.caffemodel",
    }

    bgr = cv2.imread(str(img_path))
    assert bgr is not None, f"Kann Bild nicht laden: {img_path}"
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    expected_qrs = sorted(expected_groups.keys())

    qr_config = QrConfig(enabled=True, wechat_models=wechat_models)
    barcode_config = BarcodeConfig(enabled=False)

    dbg, groups, rejected, nqr, nkept, ndropped, _ = process_image(
        bgr,
        rgb,
        config=preset.config,
        device=device,
        prompts=prompts,
        min_area_frac=preset.min_area_frac,
        max_area_frac=preset.max_area_frac,
        expected_qrs=expected_qrs,
        qr_config=qr_config,
        barcode_config=barcode_config,
    )

    if nqr == 0:
        INVENTORY_STATS["qr_not_detected"] += 1
        FAILED_INVENTORY.append({
            "image": img_path.name,
            "expected": expected_groups,
            "error": "qr_code_not_detected",
        })
        save_result_image(
            bgr, failed_dir, img_path.name,
            ["FAILED", "Grund: QR/Barcode nicht erkannt",
             f"Erwartet: {', '.join(expected_qrs)}"]
        )
        assert False, f"No QR or barcode detected in {img_path.name}"

    got = {}
    for g in groups:
        qr = g.get("qr")
        if qr and qr.get("text"):
            got[qr.get("text")] = got.get(qr.get("text"), 0) + len(g["items"])

    missing_groups = sorted(set(expected_qrs) - set(got.keys()))
    if missing_groups:
        INVENTORY_STATS["qr_group_missing"] += 1
        FAILED_INVENTORY.append({
            "image": img_path.name,
            "expected": expected_groups,
            "detected": got,
            "error": "qr_group_missing",
        })
        save_result_image(
            dbg, failed_dir, img_path.name,
            ["FAILED", "Grund: Code nicht decodiert oder keiner Gruppe zugeordnet",
             f"Fehlt: {', '.join(missing_groups)}"]
        )
        assert False, f"QR/barcode group missing in {img_path.name}: {missing_groups}"

    mismatches = {
        qr: {"expected": exp, "detected": got.get(qr)}
        for qr, exp in expected_groups.items()
        if got.get(qr) != exp
    }

    if mismatches:
        INVENTORY_STATS["wrong_object_count"] += 1
        FAILED_INVENTORY.append({
            "image": img_path.name,
            "expected": expected_groups,
            "detected": got,
            "error": "wrong_object_count",
        })
        lines = ["FAILED", "Grund: falsche Objektzaehlung"]
        lines.extend(
            f"{qr}: erwartet {v['expected']}, erkannt {v['detected']}"
            for qr, v in mismatches.items()
        )
        save_result_image(dbg, failed_dir, img_path.name, lines)
        assert False, f"Wrong object count in {img_path.name}: {mismatches}"

    INVENTORY_STATS["success"] += 1
    lines = ["SUCCESS"] + [f"{qr}: {got[qr]} Objekte" for qr in sorted(got.keys())]
    save_result_image(dbg, success_dir, img_path.name, lines, ok=True)

    assert got == expected_groups