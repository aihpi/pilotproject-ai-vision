<div style="background-color: #ffffff; color: #000000; padding: 10px;">
<img src="00_aisc/img/logo_aisc_bmftr.jpg">
<h1>Inventory Detection Tool</h1>
</div>

[English](README.md) | [Deutsch](README.de.md)

> **Documentation map**
> - **This file** — installation, setup, troubleshooting
> - [USER_GUIDE.md](USER_GUIDE.md) — day-to-day operation, parameter tuning, CLI flags
> - [ARCHITECTURE.md](ARCHITECTURE.md) — internal pipeline design, extension points, limitations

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

### Windows-specific notes

**Visual C++ Redistributable** is required for PyTorch on Windows. Without it, `import torch` fails with `WinError 1114` on `c10.dll`. Install the latest [VC++ Redistributable (x64)](https://aka.ms/vs/17/release/vc_redist.x64.exe) and restart Windows.

**PowerShell ExecutionPolicy** may block `.venv\Scripts\Activate.ps1`. Run once per user:
```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```
Alternative: use `.venv\Scripts\activate.bat`, which is not affected by the policy.

### GPU acceleration

- **macOS (Apple Silicon)** — works out of the box via MPS, no extra steps.
- **Linux with NVIDIA GPU** — works out of the box, the PyPI torch wheel bundles CUDA.
- **Windows with NVIDIA GPU** — after `pip install -r requirements.txt`, reinstall torch from the CUDA index matching your driver:
   ```powershell
   pip uninstall -y torch torchvision
   pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
   ```
   Replace `cu128` with the CUDA version reported by `nvidia-smi` (e.g. `cu124`, `cu126`).

Verify the GPU is recognized:
```bash
python -c "import torch; print(torch.cuda.is_available())"
```

### Model files

Two model groups are required at runtime — both are **gitignored** and must be provided locally.

**WeChat-QR models** under `04_models/wechat_qr/`:
- `detect.prototxt`, `detect.caffemodel`
- `sr.prototxt`, `sr.caffemodel`

Source: [WeChatCV OpenCV 3rdparty repository](https://github.com/WeChatCV/opencv_3rdparty).

**SAM3** (Segment Anything Model 3) is downloaded from Hugging Face on first run (~1-2 GB, cached locally). Requires:
1. A Hugging Face account with access to [`facebook/sam3`](https://huggingface.co/facebook/sam3) granted
2. Login on the machine:
   ```bash
   hf auth login
   ```
   (For older `huggingface_hub` versions: `huggingface-cli login`.)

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

## Tests

Run the test suite with:
```bash
pytest 03_tests/
```
The sample data under `02_backend/test_data/` is used automatically.

## Troubleshooting

**`OSError: ... opt/miniconda3/...` during `pip install`**
The requirements file contains conda-local paths from an old `pip freeze`. Pull the latest `main` for the fix, or regenerate from a working environment with `pip list --format=freeze`.

**`WinError 1114 ... c10.dll` when importing torch (Windows)**
Visual C++ Redistributable is missing or outdated. Install the latest [VC++ Redistributable x64](https://aka.ms/vs/17/release/vc_redist.x64.exe) and restart Windows.

**`WinError 10054 ... connection closed` during SAM3 download**
Network or firewall closes the Hugging Face connection. Most commonly caused by corporate antivirus performing TLS inspection. Try:
- Pause antivirus briefly
- Use a different network (mobile hotspot)
- Set `HTTPS_PROXY` / `HTTP_PROXY` if behind a corporate proxy

**`RuntimeError: No usable images (QR detection failed everywhere)`**
QR detection found nothing on any image. Check:
- WeChat models present and non-empty at `04_models/wechat_qr/`
- Running from project root (model paths are relative)
- CSV column names match (use `--file-col` / `--qr-col` / `--amount-col` for non-default schemas)

**`huggingface-cli` not found**
With `huggingface_hub >= 1.0` the CLI was renamed to `hf`. Use `hf auth login` instead, or `python -c "from huggingface_hub import login; login()"` as a portable fallback.

## License

Licensed under the Apache License 2.0 — see [LICENSE](LICENSE).

## Author

- [AI Service Centre Berlin Brandenburg](https://hpi.de/kisz)

---

## Acknowledgements

<img src="00_aisc/img/logo_bmftr_de.png" alt="BMFTR logo" style="width:170px;"/>

The [AI Service Centre Berlin Brandenburg](http://hpi.de/kisz) is funded by the [Federal Ministry of Research, Technology and Space](https://www.bmbf.de/) under the funding code 01IS22092.
