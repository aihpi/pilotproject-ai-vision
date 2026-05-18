"""Run inventory.check_inventory() over a folder of images.

Per-image annotated outputs land in --output-dir/{success,failed}/ by default.
The Gradio viewer (from inventory.py) opens automatically unless --no-viewer.

CLI:
    python run_inventory_demo.py --csv path/to.csv --img-dir path/to/images
"""

import argparse
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from inventory import (
    check_inventory,
    close_viewer,
    wait_for_viewer,
    STATUS_SUCCESS,
)

PROJECT_ROOT = HERE.parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "03_tests" / "outputs" / "inventory_demo"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def discover_images(img_dir: Path) -> list[Path]:
    return sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run inventory check on every image in a folder."
    )
    parser.add_argument("--csv", required=True,
                        help="CSV with expected counts (cols: Filename, Anchor, Amount).")
    parser.add_argument("--img-dir", required=True, help="Directory with images.")
    parser.add_argument("--file-col", default="Filename")
    parser.add_argument("--qr-col", default="Anchor")
    parser.add_argument("--amount-col", default="Amount")
    parser.add_argument("--name-col", default="Object Name",
                        help="CSV column with the object name (shown in result cards).")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR),
                        help="Where to save annotated images. Subdirs success/ and failed/.")
    parser.add_argument("--no-save", action="store_true",
                        help="Skip saving annotated images to disk.")
    parser.add_argument("--no-viewer", action="store_true",
                        help="Run as batch only (do not launch Gradio viewer).")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only process the first N images.")
    parser.add_argument("--server-port", type=int, default=7861,
                        help="Port for the Gradio viewer (default 7861).")
    parser.add_argument("--device", default="cpu", help="cpu | cuda | mps")
    args = parser.parse_args()

    csv_path = Path(args.csv).resolve()
    img_dir = Path(args.img_dir).resolve()
    output_dir = Path(args.output_dir).resolve()

    if not csv_path.exists():
        print(f"[error] CSV not found: {csv_path}")
        return 2
    if not img_dir.is_dir():
        print(f"[error] image directory not found: {img_dir}")
        return 2

    images = discover_images(img_dir)
    if args.limit is not None:
        images = images[: args.limit]
    if not images:
        print(f"[error] no images in {img_dir}")
        return 2

    success_dir = output_dir / "success"
    failed_dir = output_dir / "failed"
    if not args.no_save:
        success_dir.mkdir(parents=True, exist_ok=True)
        failed_dir.mkdir(parents=True, exist_ok=True)

    stats = {"success": 0, "failed": 0, "errors": 0, "by_status": {}}

    for i, img_path in enumerate(images, start=1):
        prefix = f"[{i}/{len(images)}] {img_path.name}"
        try:
            save_image_to = None
            if not args.no_save:
                save_image_to = success_dir / img_path.name  # adjusted after result is known

            result, annotated = check_inventory(
                image_path=img_path,
                csv_path=csv_path,
                file_col=args.file_col,
                qr_col=args.qr_col,
                object_count_col=args.amount_col,
                name_col=args.name_col,
                device=args.device,
                show=not args.no_viewer,
                server_port=args.server_port,
                save_image_to=None,
            )

            if not args.no_save:
                target_dir = success_dir if result.ok else failed_dir
                target_dir.mkdir(parents=True, exist_ok=True)
                import cv2  # local import keeps top of file lean
                cv2.imwrite(str(target_dir / img_path.name), annotated)

            status = result.status
            stats["by_status"][status] = stats["by_status"].get(status, 0) + 1
            if result.ok:
                stats["success"] += 1
                print(f"{prefix} -> {status}")
            else:
                stats["failed"] += 1
                print(f"{prefix} -> {status}: {result.message}")

        except Exception as exc:
            stats["errors"] += 1
            print(f"{prefix} -> ERROR: {exc.__class__.__name__}: {exc}")
            traceback.print_exc()

    print()
    print("=" * 60)
    print(f"Processed:   {len(images)}")
    print(f"Success:     {stats['success']}")
    print(f"Failed:      {stats['failed']}")
    print(f"Errors:      {stats['errors']}")
    print("By status:")
    for status, n in sorted(stats["by_status"].items()):
        print(f"  {status:25s} {n}")
    if not args.no_save:
        print(f"Images saved under: {output_dir}")
    print("=" * 60)

    if not args.no_viewer:
        print("\nViewer is open. Press Ctrl+C to close.")
        try:
            wait_for_viewer()
        finally:
            close_viewer()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
