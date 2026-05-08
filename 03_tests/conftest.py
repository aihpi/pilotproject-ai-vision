from pathlib import Path
import json

FAILED_QR = []
FAILED_INVENTORY = []

INVENTORY_STATS = {
    "total": 0,
    "success": 0,
    "qr_not_detected": 0,
    "qr_group_missing": 0,
    "wrong_object_count": 0,
}


def pytest_addoption(parser):
    parser.addoption("--csv", action="store", required=True)
    parser.addoption("--img-dir", action="store", required=True)
    parser.addoption("--file-col", action="store", default="file")
    parser.addoption("--qr-col", action="store", default="qr_text")
    parser.addoption("--object-count-col", action="store", default="object_count")
    parser.addoption("--amount", action="store", default="all")
    parser.addoption("--subset_dir", action="store", default="")
    parser.addoption("--img", action="store", help="Path to a single image")
    parser.addoption(
        "--grouping-prompts",
        action="store",
        default="part of tubes,objects in layers,foreground object,object,item,thing",
    )
    parser.addoption("--device", action="store", default="cpu")
    parser.addoption("--inventory-success-dir", action="store",
                     default="03_tests/outputs/inventory_success")
    parser.addoption("--inventory-failed-dir", action="store",
                     default="03_tests/outputs/inventory_failed")


def pytest_sessionfinish(session, exitstatus):
    out_dir = Path("03_tests/outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    failed_path = out_dir / "failed_inventory_cases.json"
    with failed_path.open("w", encoding="utf-8") as f:
        json.dump(FAILED_INVENTORY, f, indent=2, ensure_ascii=False, default=str)

    total = INVENTORY_STATS["total"]
    success = INVENTORY_STATS["success"]
    success_rate = (success / total * 100.0) if total else 0.0

    summary = {
        "total": total,
        "success": success,
        "success_rate_percent": round(success_rate, 2),
        "qr_not_detected": INVENTORY_STATS["qr_not_detected"],
        "qr_group_missing": INVENTORY_STATS["qr_group_missing"],
        "wrong_object_count": INVENTORY_STATS["wrong_object_count"],
        "device": session.config.getoption("--device"),
        "img_dir": session.config.getoption("--img-dir"),
        "csv": session.config.getoption("--csv"),
    }

    summary_json = out_dir / "inventory_summary.json"
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    summary_txt = out_dir / "inventory_summary.txt"
    with summary_txt.open("w", encoding="utf-8") as f:
        f.write("Inventory Test Summary\n")
        f.write("======================\n")
        f.write(f"Dataset:            {summary['img_dir']}\n")
        f.write(f"CSV:                {summary['csv']}\n")
        f.write(f"Device:             {summary['device']}\n")
        f.write("\n")
        f.write(f"Total images:       {total}\n")
        f.write(f"Success:            {success}\n")
        f.write(f"Success rate:       {success_rate:.2f}%\n")
        f.write("\n")
        f.write(f"QR not detected:    {summary['qr_not_detected']}\n")
        f.write(f"QR group missing:   {summary['qr_group_missing']}\n")
        f.write(f"Wrong object count: {summary['wrong_object_count']}\n")

    print(f"\nGespeichert: {failed_path.resolve()}")
    print(f"Gespeichert: {summary_json.resolve()}")
    print(f"Gespeichert: {summary_txt.resolve()}")


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    terminalreporter.write_sep("=", "Inventory Test Summary")

    total = INVENTORY_STATS["total"]
    success = INVENTORY_STATS["success"]
    qr_not_detected = INVENTORY_STATS["qr_not_detected"]
    qr_group_missing = INVENTORY_STATS["qr_group_missing"]
    wrong_object_count = INVENTORY_STATS["wrong_object_count"]
    success_rate = (success / total * 100.0) if total else 0.0

    terminalreporter.write_line(f"Total images:         {total}")
    terminalreporter.write_line(f"Success:              {success}")
    terminalreporter.write_line(f"Success rate:         {success_rate:.2f}%")
    terminalreporter.write_line(f"QR not detected:      {qr_not_detected}")
    terminalreporter.write_line(f"QR group missing:     {qr_group_missing}")
    terminalreporter.write_line(f"Wrong object count:   {wrong_object_count}")

    if FAILED_INVENTORY:
        terminalreporter.write_sep("-", "Failed inventory cases")
        for item in FAILED_INVENTORY:
            img = item.get("image", "-")
            err = item.get("error", "-")
            terminalreporter.write_line(f"{img}: {err}")
