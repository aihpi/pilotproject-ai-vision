from pathlib import Path
import json

FAILED_QR = []
def pytest_addoption(parser):
    parser.addoption("--csv", action="store")
    parser.addoption("--img-dir", action="store")
    parser.addoption("--file-col", action="store")
    parser.addoption("--qr-col", action="store")
    parser.addoption("--amount", action="store", type=int)
    parser.addoption("--img", action="store", help="Path to a single image")
    parser.addoption("--subset-dir", action="store", default="Test")

def pytest_sessionfinish(session, exitstatus):
    out = Path("03_tests/outputs/failed_qr_cases_batch_2.json")
    with out.open("w", encoding="utf-8") as f:
        json.dump(FAILED_QR, f, indent=2, ensure_ascii=False, default=str)

    print(f"\nGespeichert in: {out.resolve()}")