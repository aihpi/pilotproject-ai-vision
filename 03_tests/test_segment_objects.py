from pathlib import Path
import sys
import cv2
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "02_backend" / "src"))

from qr_detect import _ensure_u8
from segmentation import segment_objects, visualize_and_format_masks


def test_segmentation(request):
    img_arg = request.config.getoption("--img")
    if not img_arg:
        raise RuntimeError("Please provide --img /path/to/image.png")

    img_path = Path(img_arg)

    img = cv2.imread(str(img_path))
    image_bgr = _ensure_u8(img)

    masks, image_rgb = segment_objects(image_bgr)
    overlay = visualize_and_format_masks(image_rgb, masks)

    plt.imshow(overlay)
    plt.axis("off")
    plt.title(img_path.name)
    plt.show()
