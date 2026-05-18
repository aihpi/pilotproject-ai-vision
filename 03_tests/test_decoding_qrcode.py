import csv
from pathlib import Path
import cv2
import sys
from conftest import FAILED_QR

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_SRC = PROJECT_ROOT / "02_backend" / "src"
sys.path.insert(0, str(BACKEND_SRC))

from qr_detect import detect_qr_codes

def load_dataset(csv_path: str, img_dir: Path, file_col: str, qr_col: str, amount: str, subset_dir: str):
    data = {}
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)

        if not reader.fieldnames:
            raise ValueError("CSV has no header row")

        for row in reader:
            file = (row.get(file_col) or "").strip()
            qr   = (row.get(qr_col) or "").strip()
            img_path = (img_dir / file).resolve()
            if not file or not qr:
                continue
            if not img_path.exists():
                continue
            data.setdefault(file, []).append(qr)
    #print("Anzahl Testfälle:", len(data))
    return [(img_dir / filename, qr_list) for filename, qr_list in data.items()]


def pytest_generate_tests(metafunc):
    if "img_path" not in metafunc.fixturenames:
        return

    cfg = metafunc.config
    params = load_dataset(
        cfg.getoption("--csv"),
        Path(cfg.getoption("--img-dir")),
        cfg.getoption("--file-col"),
        cfg.getoption("--qr-col"),
        cfg.getoption("--amount"),
        cfg.getoption("subset_dir"),
    )
    # print("PARAM FILES:", [p[0].name for p in params])
    metafunc.parametrize(
        "img_path,expected_qr_content",
        params,
        ids=[p[0].name for p in params],
    )


def test_qr(img_path: Path, expected_qr_content):
    wechat_models = {
    "detect_prototxt": "04_models/wechat_qr/detect.prototxt",
    "detect_caffemodel": "04_models/wechat_qr/detect.caffemodel",
    "sr_prototxt": "04_models/wechat_qr/sr.prototxt",
    "sr_caffemodel": "04_models/wechat_qr/sr.caffemodel",
}

    img = cv2.imread(str(img_path))
    assert img is not None, f"Kann Bild nicht laden: {img_path}"

    det = detect_qr_codes(
        img,
        detector="wechat",
        fallback=["zxing"],
        preprocessing=True,
        wechat_models=wechat_models,
        expected=expected_qr_content,
    )

    if not det:
        FAILED_QR.append({
            "image": img_path.name,
            "expected": expected_qr_content,
            "detected": [],
            "error": "no_qr_detected",
        })
        assert False, f"No QR code detected in {img_path.name}"

    got = list(dict.fromkeys(sorted(d.get("text", "") for d in det)))
    exp = list(dict.fromkeys(sorted(expected_qr_content)))

    print("got",got)
    print("expected", exp)

    if got != exp:
        FAILED_QR.append({
            "image": img_path.name,
            "expected": exp,
            "detected": got,
            "error": "mismatch",
        })

    assert got == exp
