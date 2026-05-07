<div style="background-color: #ffffff; color: #000000; padding: 10px;">
<img src="00_aisc/img/logo_aisc_bmftr.jpg">
<h1>Inventory Detection Tool</h1>
</div>

A computer-vision tool for automated inventory detection in images. The pipeline locates QR-codes and barcodes as anchors, segments individual objects, groups them by configurable visual properties, and matches results against a reference CSV.

## Features

- **QR-Code Detection** — Standard decoder plus WeChat-QR with super-resolution for low-resolution codes
- **Barcode Detection** — Recognition of common 1D and 2D barcodes
- **Object Segmentation** — Automatic isolation of individual inventory items
- **Adaptive Grouping** — Configurable by size, shape, texture, color, and proximity to the QR anchor
- **CSV Data Enrichment** — Matches detected objects against a reference CSV with freely selectable columns
- **Gradio Web UI** — Interactive interface for upload, parameter tuning, and result visualization

## Setup and Installation

### Prerequisites

- Python 3.10 or newer
- [Conda](https://docs.conda.io/) **or** Python's built-in `venv` module

### Installation

1. **Clone the repository:**
   ```bash
   git clone <repo-url>
   cd pilotproject-ai-vision
   ```

2. **Create an environment:**
   ```bash
   # Option A — Conda
   conda create -n inventory python=3.10
   conda activate inventory

   # Option B — venv
   python3 -m venv .venv
   source .venv/bin/activate     # macOS/Linux
   .venv\Scripts\activate        # Windows
   ```

3. **Install dependencies:**
   ```bash
   pip install -r 02_backend/requirements.txt
   ```

4. **Start the app:**
   ```bash
   python 01_frontend/app.py
   ```
   The terminal will print a local URL (typically `http://127.0.0.1:7860`). Open it in your browser.

## Project Structure

```
pilotproject-ai-vision/
├── 00_aisc/         # Branding assets (AISC and BMFTR logos)
├── 01_frontend/     # Gradio frontend (app.py)
├── 02_backend/      # Computer-vision pipeline
│   ├── src/         #   Detection, segmentation, grouping, visualization
│   └── test_data/   #   Sample images and reference CSV
├── 03_tests/        # pytest test suite
├── 04_models/       # Pretrained model weights (e.g., WeChat-QR)
└── README.md
```

## User Guide

### Using the Tool

1. Upload one or more inventory images
2. Optional: upload a reference CSV and select the relevant columns (file, anchor, count, name)
3. Adjust the grouping parameters (size, shape, texture tolerance, QR proximity, etc.)
4. Run the pipeline — the output consists of annotated images and matched CSV rows

### Recommendations

- QR-codes and barcodes should be clearly visible and sharply imaged
- Even lighting noticeably improves segmentation quality
- Start with the default parameters and only adjust them when needed

## Tests

Run the test suite with:
```bash
pytest 03_tests/
```
The sample data under `02_backend/test_data/` is used automatically.

## License

Licensed under the Apache License 2.0 — see [LICENSE](LICENSE).

## Author

- [AI Service Centre Berlin Brandenburg](https://hpi.de/kisz)

---

## Acknowledgements

<img src="00_aisc/img/logo_bmftr_de.png" alt="BMFTR logo" style="width:170px;"/>

The [AI Service Centre Berlin Brandenburg](http://hpi.de/kisz) is funded by the [Federal Ministry of Research, Technology and Space](https://www.bmbf.de/) under the funding code 01IS22092.
