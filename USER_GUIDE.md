# User Guide

[English](USER_GUIDE.md) | [Deutsch](USER_GUIDE.de.md)

How to operate the Inventory Detection Tool day-to-day: which entry point fits which task, how to point it at your own data, how to inspect and save results, and how to tweak parameters for your images. For installation see [README.md](README.md).

## 1. Overview — which tool for which task?

| Tool | Use it when | Mode |
|---|---|---|
| **`app.py`** (Gradio) | You want to interactively inspect one image at a time and play with parameters | Interactive, single image |
| **`run_inventory_demo.py`** | You want to process a folder of images and review the results in a browser | Batch, with live viewer |
| **`inventory.py`** | You want to call the pipeline from your own Python code | Library function |
| **`tuning.py`** | The default parameters do not work well on your data — find better ones automatically | Offline optimization |

All four share the same underlying pipeline (QR detection → segmentation → grouping → inventory check) and the same set of configuration parameters.

## 2. Prerequisites (quick check)

Before any run, the following must already be in place — details in the [README](README.md):

- Active virtual environment with all requirements installed
- `04_models/wechat_qr/` contains the four WeChat QR model files
- Hugging Face account with access to `facebook/sam3`, logged in via `hf auth login` (only required the first time SAM3 is loaded — afterwards the model is cached locally)

## 3. `app.py` — Interactive Web Mode

Single-image exploration with live parameter tuning. Best for "what would happen if I tweak X?".

### Start

```bash
python 01_frontend/app.py
```

The console prints a local URL (e.g. `http://127.0.0.1:7860`). Open it in your browser.

### UI walkthrough

- **Left column**: upload an image, optionally upload a reference CSV and map its columns to *file / anchor / count / name*, then enter a **prompt** (what SAM3 should look for, e.g. `"object"`, `"machine parts"`)
- **Middle / right**: a series of accordions with sliders and toggles — segmentation size limits, hard / soft grouping criteria, filtering rules
- **Run** button at the bottom — produces an annotated image plus per-anchor result cards on the right

### What the most important controls do

| Control | Effect |
|---|---|
| **Prompt** | The text passed to SAM3. Generic terms (`"object"`) are robust; specific ones (`"nail"`) often perform worse |
| **Min / max object size** | Drops masks smaller / larger than this fraction of the image area |
| **Size tolerance / shape tolerance** | How strictly an object must match the dominant size / shape of its group |
| **QR-proximity influence** | How strongly the distance to the QR anchor pulls an object into a group |
| **Filtering toggles** | Switch the visual outlier filters on / off (size, shape, texture, color, reflections) |

### Reading the result

- The **annotated image** shows each object color-coded by group, plus a banner with the overall status
- The **result cards** list each anchor with `Expected`, `Detected`, status (`OK` / `FAILED`) and a per-group reliability score
- The **reliability score** is a confidence value between 0 and 1; below 0.5 the result should be reviewed manually

## 4. `run_inventory_demo.py` — Batch Mode

Process many images at once and review the results in a browser-based viewer that auto-refreshes.

### Standard call

```bash
python 02_backend/src/run_inventory_demo.py \
    --csv path/to/your.csv \
    --img-dir path/to/images
```

The browser opens automatically at `http://127.0.0.1:7861` after the first image is processed. Each completed image appears in the list within ~1 second; pick one from the dropdown on the left to see its detail view.

### CLI flags

| Flag | Default | Purpose |
|---|---|---|
| `--csv` | required | Ground-truth CSV with expected counts |
| `--img-dir` | required | Folder containing the images to process |
| `--file-col` | `Filename` | CSV column with the image filename |
| `--qr-col` | `Anchor` | CSV column with the QR / anchor text |
| `--amount-col` | `Amount` | CSV column with the expected object count |
| `--name-col` | `Object Name` | CSV column with the object name shown in the result cards |
| `--output-dir` | `03_tests/outputs/inventory_demo/` | Where annotated images are saved |
| `--no-save` | off | Skip writing annotated images to disk |
| `--no-viewer` | off | Run as headless batch only — no browser |
| `--limit N` | unlimited | Process only the first N images (useful for smoke tests) |
| `--server-port` | `7861` | Port for the viewer (change if 7861 is busy) |
| `--device` | `cpu` | `cpu`, `cuda` or `mps` (Apple Silicon) |

### Where results land

By default the script writes to:

```
03_tests/outputs/inventory_demo/
├── success/    # Annotated images for cases where Soll == Ist
└── failed/     # Annotated images for all other cases
```

Failure-bucket assignment matches the same status used in the live viewer (`success`, `qr_not_detected`, `qr_group_missing`, `wrong_object_count`, `no_expected_data`). The viewer also shows a per-image "Possible Failure Reasons" card listing concrete diagnostics for each non-success case.

## 5. `inventory.py` — Programmatic Use

When you want to call the pipeline from your own scripts (e.g. integrate it into a larger workflow), use the `check_inventory()` function directly.

### Minimal example

```python
import sys
sys.path.insert(0, "02_backend/src")
from inventory import check_inventory

result, annotated_image = check_inventory(
    image_path="path/to/image.jpg",
    csv_path="path/to/ground_truth.csv",
    file_col="Filename",
    qr_col="Anchor",
    object_count_col="Amount",
    name_col="Object Name",
    device="mps",                  # or "cuda" / "cpu"
    save_image_to="out.png",       # optional — writes annotated image
    show=False,                    # set True to push to the live viewer
)
print(result.to_json(indent=2))
```

### Return value

`check_inventory()` returns a tuple of `(InventoryResult, np.ndarray)`:

- `InventoryResult` — dataclass with `status`, `ok`, `per_anchor` (dict of `AnchorResult`), `message`, `image_name`, `trust_score`, `failure_reasons`, optional `total_detected` / `total_expected`. `result.to_json(indent=2)` gives a JSON dump.
- `np.ndarray` — annotated image in BGR (OpenCV convention). Save with `cv2.imwrite(path, image)` if you did not pass `save_image_to`.

## 6. `tuning.py` — Hyperparameter Tuning

Use this when the default configuration gives you too many wrong counts. The script runs Optuna (TPE sampler) against a ground-truth CSV and writes the best configuration back as a Python file you can import.

### Standard call

```bash
python 02_backend/src/tuning.py \
    --csv path/to/ground_truth.csv \
    --img-dir path/to/images \
    --trials 200
```

### Three modes

| Mode | Parameters | Use when | Recommended trials |
|---|---|---|---|
| **`--mode full`** (default) | ~30 incl. all gate sub-thresholds and reject heuristics | You have time and want the most thorough search | 300+ |
| **`--mode web`** | 14 — cost weights, gate thresholds, color weight, five enable/use booleans, area fractions | You want what the web UI exposes; mid-size search | 140–280 |
| **`--mode minimal`** | 7 — `alpha`, `beta`, `gamma`, `axis_gate`, `matchshape_gate`, `min_area_frac`, `max_area_frac` (all reject booleans forced to True) | You want a fast, focused tune that converges reliably; recommended starting point | 70–140 |

Rule of thumb: budget at least **10–20 trials per parameter** for TPE to get past the warm-up phase. With ~30 parameters and only 50–100 trials, TPE has no chance to do real exploitation. With 7 parameters and 100 trials, it converges comfortably.

### How many images should you tune on?

Tune on a **filtered subset** of 50–100 representative images — not on the full raw dataset.

- Images where the QR code is not visible at all are automatically skipped by the tuner (`skipped_no_qr`), so they only slow the precompute but add nothing.
- Physically unsolvable cases (severe occlusion, stacked objects) add a constant offset to the loss against which no parameter change can win — they make TPE's signal noisier.
- After tuning, validate on the full raw set via `pytest 03_tests/test_segment_objects.py` to see real-world performance.

Diversity matters more than count: 50 diverse images beat 200 similar ones.

### Useful flags

| Flag | Default | Purpose |
|---|---|---|
| `--trials` | `200` | Number of Optuna trials |
| `--seed` | `42` | Random seed for reproducibility |
| `--device` | auto | `cpu` / `cuda` / `mps` (auto-detected by default) |
| `--no-cache` | off | Disable the disk cache for SAM/QR precomputations |
| `--file-col` / `--qr-col` / `--amount-col` | `Filename` / `Anchor` / `Amount` | Override CSV column names |
| `--prompts` | `"foreground object"` | Comma-separated SAM3 prompts (mirrors `_DEFAULT_PROMPTS` in `inventory.py`) |

### Output

- `03_tests/outputs/tuning_results.json` — every trial with its parameters, loss and exact-match count, plus a per-image breakdown of the best trial
- `02_backend/src/config_tuned.py` — best `GroupingConfig` as importable Python, overwritten on each run

### How to use the tuned configuration

After tuning, switch the active preset in the file that loads it:

- `02_backend/src/inventory.py` — change `import config_web as preset` to `import config_tuned as preset`
- `03_tests/test_segment_objects.py` — change `import config_default as preset` to `import config_tuned as preset`
- `01_frontend/app.py` — same line (`import config_default as preset`)

Re-run the tool — defaults shown in the UI / used by the batch are now the tuned ones.

## 7. Working with Configurations

Three preset files live in `02_backend/src/`:

| Preset | Intended use |
|---|---|
| `config_default.py` | All `GroupingConfig` defaults, used by the test suite |
| `config_web.py` | Tuned for the interactive web app — gates and reject filters configured for typical inventory shots |
| `config_tuned.py` | Auto-generated by `tuning.py` — the best parameters found on your ground-truth CSV |

To switch between them, change the import line in the script that loads the preset:

```python
import config_default as preset    # original
import config_web as preset        # for the web UI
import config_tuned as preset      # after a tuning run
```

To create your own preset, copy one of the existing files (e.g. `cp config_web.py config_mine.py`) and edit the values, then import it via `import config_mine as preset`.

### Key parameters at a glance

| Parameter | What it controls | Effect of larger value |
|---|---|---|
| `alpha` | Weight of QR-anchor proximity in grouping | Stronger pull toward the closest anchor |
| `beta` | Weight of shape similarity in grouping | Stronger preference for similarly shaped neighbors |
| `gamma` | Weight of size similarity in grouping | Stronger preference for similarly sized neighbors |
| `neighbor_weight` | Bonus for objects touching each other | Touching objects more likely in the same group |
| `axis_gate` | Size-deviation threshold for the strict gate | More size variation allowed in a group |
| `matchshape_gate` | Shape-mismatch threshold | More shape variation allowed |
| `reject_margin` | Global multiplier applied at the final-reject step | More tolerant final rejection |
| `min_area_frac` / `max_area_frac` | Drop masks outside this size range (fraction of image area) | Larger range → more masks survive |
| `enable_size_gate` / `enable_matchshape_gate` | Turn the size / shape gates on / off | When off, no size / shape filtering |
| `enable_final_reject`, `use_texture_reject`, `use_highlight_reject` | Toggle visual outlier rejection | When all off, every assigned object is kept |

## 8. File and Output Paths

Everything the tool reads or writes lives inside the repository or in your home cache directory.

| What | Where |
|---|---|
| Input images | Wherever you point `--img-dir` to |
| Ground-truth CSV | Wherever you point `--csv` to |
| WeChat QR models | `04_models/wechat_qr/` (gitignored — you provide these) |
| SAM3 model cache | `~/.cache/huggingface/hub/models--facebook--sam3/` |
| Tuning cache (SAM/QR precomputes) | `02_backend/test_data/.tuning_cache/` |
| Tuning results JSON | `03_tests/outputs/tuning_results.json` |
| Auto-generated tuned config | `02_backend/src/config_tuned.py` |
| Demo annotated outputs | `03_tests/outputs/inventory_demo/{success,failed}/` |
| Test-suite outputs | `03_tests/outputs/inventory_summary.{json,txt}`, `failed_inventory_cases.json`, `inventory_success/`, `inventory_failed/` |

## 9. Common Customizations

### Different CSV column names

All scripts accept `--file-col`, `--qr-col`, `--amount-col` (and `--name-col` for the demo). The default values are `Filename`, `Anchor`, `Amount`, `Object Name`.

### Different SAM3 prompt(s)

Edit `_DEFAULT_PROMPTS` at the top of `02_backend/src/inventory.py`:

```python
_DEFAULT_PROMPTS = ("object",)   # robust default for unknown content
```

Or pass `--prompts "object,item,part"` to `tuning.py`. Prefer generic terms — SAM3 localizes them more reliably than domain-specific vocabulary.

### Different image crop

`DEFAULT_CROP` in `02_backend/src/config.py` defines the rectangle SAM3 sees as fractions of width / height (`[left, top, right, bottom]`). The current default `[0.001, 0.01, 1.0, 1.0]` uses nearly the full image. If your images have a fixed frame you want to ignore, use something like `[0.05, 0.1, 0.95, 0.95]`.

### Stricter or more tolerant rejection

In your active config (`config_web.py`, `config_tuned.py` or your own):

- Want **fewer** rejections (keep more objects): increase `axis_gate`, `matchshape_gate`, `reject_margin`, and `touch_size_relax`
- Want **stricter** rejection (drop more outliers): decrease the same values
- Want to disable rejection altogether: set `enable_final_reject = False`

### Switching device per run

All entry points accept `--device cpu | cuda | mps`. CUDA needs an NVIDIA GPU with the correct PyTorch wheel installed (see [README](README.md#gpu-acceleration)). MPS is Apple Silicon.
