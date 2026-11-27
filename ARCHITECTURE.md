# AI-Vision — Architecture and Workflow

[English](ARCHITECTURE.md) | [Deutsch](ARCHITECTURE.de.md)

This document describes **what** the tool does, **how** the pipeline works internally, **which parts** are intended to be customized by external users, and **where its limits** are. It is meant as an entry point for people who want to understand or adapt the tool for their own use cases — without reading the code line by line.

---

## 1. What does the tool do?

The tool takes **an image** and **a CSV with expected counts**, locates **anchors** (e.g. QR codes or barcodes) in the image, segments individual objects, assigns each object to the nearest matching anchor and checks the resulting counts against the CSV. The output is an annotated image plus a status per anchor (count correct / wrong / anchor not detected).

The target application is semi-automated inventory: `n` objects are expected per marker — the tool tells you whether this is the case.

---

## 2. Anchor concept

An **anchor** is a uniquely identifiable marker in the image that defines an object group. Two anchor types are currently supported:

- **QR codes** (default, [qr_detect.py](02_backend/src/qr_detect.py))
- **Barcodes** (optional, disabled by default, [barcode_detect.py](02_backend/src/barcode_detect.py))

The term *anchor* is used consistently throughout this document. QR codes are only **one example** of an anchor implementation — AprilTags, ArUco markers or other identifiable markers would also be conceivable. What an anchor delivers is always the same: a position in the image and an identifying text that is matched against the CSV.

If the tool finds no anchor at all, it enters a special case — see section 6.

---

## 3. Pipeline overview

```
Image + CSV ─► anchor detection (QR / barcode)
            ─► image crop to inventory region
            ─► SAM3 text-prompt segmentation ─► masks
            ─► hard-merge of strongly overlapping masks
            ─► masks → objects with features
            ─► assignment objects → anchor groups (iterative)
            ─► per-group outlier reject
            ─► trust score + debug image
            ─► comparison against CSV expected counts
```

Main entry point: `process_image()` in [pipeline.py](02_backend/src/pipeline.py).

---

## 4. Features per object

For each segmented mask an object dictionary is created with several feature groups ([features/](02_backend/src/features/)). These features are the basis for grouping and outlier detection.

### Geometry ([core.py](02_backend/src/features/core.py))
- **Bbox** — enclosing rectangle of the mask
- **Centroid** — center of mass (mean of mask pixels)
- **Area** — number of pixels in the mask
- **Aspect ratio** — width / height of the bbox

### Size ([size.py](02_backend/src/features/size.py))
A PCA over the mask pixels yields major and minor axis. Both are stored together with the area, **log-scaled**.

- Advantage: rotation-invariant in the image plane and comparable across several orders of magnitude.
- Used by: size cost term in grouping (`gamma`) and size outlier reject (`axis_gate`, `reject_margin`).

### Shape ([shape.py](02_backend/src/features/shape.py))
Ten shape descriptors are computed from the largest contour of the mask:

- **Solidity** = area / convex hull (concavity measure)
- **Extent** = area / bbox area (bbox-fill measure)
- **Circularity** = `4π · area / perimeter²` (roundness measure)
- **7 log-Hu moments** — translation-, rotation- and scale-invariant shape description

Used by: shape cost term in grouping (`beta`) and shape outlier reject (`matchshape_gate`).

### Color ([color.py](02_backend/src/features/color.py))
Mean and standard deviation of the mask pixels in the **LAB color space**.

- Why LAB instead of BGR/RGB: in LAB, luminance (L) is cleanly separated from the two chromatic channels (a, b). Lighting changes primarily affect L, not hue.
- Used by: color outlier reject in grouping (z-score against group median).

### Texture ([texture.py](02_backend/src/features/texture.py))
- **Gray mean / std** — brightness and brightness spread of the mask pixels
- **Laplacian variance** — variance of the Laplacian filter over the mask; measures how structured / sharp the surface is (smooth ≈ small, rough / printed ≈ large)

Used by: texture outlier reject (`texture_reject_th`).

### Highlight flag ([flags.py](02_backend/src/features/flags.py))
Bool: is the fraction of very bright pixels above a threshold? Used as a simple reflection / glare indicator.

Used by: highlight outlier reject (majority comparison within the group).

---

## 5. Grouping logic

Implementation: [grouping/](02_backend/src/grouping/). The inputs are the objects (with features) and the anchors. Workflow:

### 5.1 Anchor representative per anchor
Source: [state.py:_select_anchors](02_backend/src/grouping/state.py#L116)

A **representative object** is determined for each anchor — the object that initially represents the group:

1. **Exactly one** object lies at the anchor position → that is the representative.
2. **Several** objects there → the spatially closest / largest one wins.
3. **None** there → the spatially closest object in the image.

By default (`enforce_unique_anchor=True`) each object may represent only one anchor — if it is already taken, it is skipped.

### 5.2 Initial assignment
Each object is assigned to its nearest anchor (distance transform on the masks).

### 5.3 Overlap components
Source: [graph.py](02_backend/src/grouping/graph.py)

Objects that **touch or overlap** are merged into a component. In the subsequent iteration this component moves **as a whole** between groups — connected structures are preserved.

### 5.4 Iterative refinement
Source: [assignment.py:_refine_assignments](02_backend/src/grouping/assignment.py#L7)

Per iteration, each component is assigned to the group that yields the lowest cost:

```
cost = α · anchor distance
     + β · shape deviation from group prototype
     + γ · size deviation from group prototype
     − neighbor_weight · bonus_for_touching_neighbors_in_same_group
```

Afterwards the prototypes of each group (median or mean of the currently assigned objects) are recomputed. The loop terminates either when nothing changes anymore (`early_stop`) or when the maximum iteration count `iters` is reached.

### 5.5 Gates during assignment
Before an object is assigned to a group at all, it has to pass two hard gates — when active:

- **`axis_gate`** — size deviation from the group prototype must not exceed a threshold
- **`matchshape_gate`** — shape distance to the group median must not exceed a threshold. The distance is 1 − IoU of the two silhouettes after aligning them on their main axis and scaling them to equal area (best over mirror images and turns), so it lies in [0, 1] and ignores position, rotation and size. It replaced OpenCV `matchShapes`, whose values were unbounded.

When the gates are disabled, every object may join any group — filtering then happens only via reject.

### 5.6 Final outlier reject
Source: [rejection.py](02_backend/src/grouping/rejection.py)

After the final assignment, each object is checked against the rest of its group:

- **`shape_bad`** / **`size_bad`** — shape / size exceeds `gate · reject_margin`
- **`color_bad`** — z-score on LAB median of the group > `color_reject_th`
- **`texture_bad`** — z-score on Laplacian variance > `texture_reject_th`
- **`highlight_bad`** — highlight status disagrees with the group majority

An object is rejected when:

```
(shape_bad OR size_bad) AND (color_bad OR texture_bad OR highlight_bad)
OR
size_bad alone above the hard threshold
```

**Protection rule:** If the object strongly touches its group members (`strong_touch`), **nothing** is rejected — touch beats every indicator, because connected structures (e.g. a long part spread across several masks) should not be artificially split.

Statistics-based rejects (color, texture, highlight) only fire from `min_group_size_stats=3` members onwards. For groups with 1–2 objects only size / shape filtering is active.

### 5.7 Per-group trust score
Source: [pipeline.py:_group_trust](02_backend/src/pipeline.py#L51)

Combines the average touch strength of the group members with the size variance — the more homogeneous and compact the group, the higher the score. The value is used for sorting / inspection but is **not** a calibrated probability (see Limitations).

---

## 6. Special case: no anchor detected

Source: [grouping/core.py:33-37](02_backend/src/grouping/core.py#L33-L37)

When **no anchor** can be decoded in the image, the pipeline behaves as follows:

- All segmented objects land in **a single anonymous group** (`qr=None`).
- **No reject** is performed — size / shape / color / texture outliers are not removed.
- **No expected-count comparison** is performed — the trust score defaults to 1.0.
- The inventory function rates this case as a failure (`status = qr_not_detected`), because without an anchor there is no basis for an expected-count comparison.

The tool can still deliver an annotated image in this case (all objects with bbox), but **no statement** of the form "X items at marker Y".

---

## 7. Externally swappable / customizable points

All places where external users can adapt the tool to their use case live in a handful of config classes and preset files.

### Anchor configuration
[config.py](02_backend/src/config.py) — `QrConfig`, `BarcodeConfig`

- Detector (`wechat` / `zxing`)
- Paths to the WeChat model files
- Preprocessing flag, strict mode
- Barcode on / off, size filters, decode attempts (scales, angles)

### Grouping behavior
[config.py:GroupingConfig](02_backend/src/config.py#L5)

| Category | Parameter | Effect |
|---|---|---|
| **Cost weights** | `alpha`, `beta`, `gamma`, `neighbor_weight` | Weighting of anchor proximity, shape, size and touch bonus during assignment |
| **Gates** (during assignment) | `axis_gate`, `matchshape_gate`, `enable_size_gate`, `enable_matchshape_gate` | How strictly an object is filtered when entering a group |
| **Reject** (after assignment) | `enable_final_reject`, `reject_margin`, `texture_reject_th`, `color_reject_th`, `color_texture_reject_th`, `use_highlight_reject`, `color_weight` | Which outlier criteria are active and how strict |
| **Iteration** | `iters`, `early_stop`, `use_adaptive_gamma` | Convergence behavior |
| **Anchor behavior** | `keep_anchor`, `enforce_unique_anchor`, `rad_mul` | How anchors are handled and how far their reach extends |

### Presets
- [config_default.py](02_backend/src/config_default.py) — pipeline default with all rejects active, `beta=1.5`. Used in the tests.
- [config_web.py](02_backend/src/config_web.py) — preset tuned for the web tool sliders: typical reject configuration and `beta=2.0`. Also loaded by [inventory.py](02_backend/src/inventory.py) as the default preset.
- [config_tuned.py](02_backend/src/config_tuned.py) — **automatically** generated by [tuning.py](02_backend/src/tuning.py) and contains the best parameter combination optimized against a ground-truth CSV. Overwritten on every tuning run.

> **Note:** The true pipeline default for `beta` is 1.5. The web tool slider rounds the display to 2.0 — that is a UI detail, not a pipeline default value.

### Segmentation prompts
[segmentation.py](02_backend/src/segmentation.py) — the text prompts to SAM3 control **what** is found at all. The default is broad (`"foreground object"`, `"item"`, `"thing"`); for narrower domains, specific terms can be set here ("machine parts", "bottles", …).

### Size filter
- `min_area_frac` — masks smaller than this fraction of the image area are discarded before grouping
- `max_area_frac` — masks larger than this fraction are also discarded

### Crop region
[config.py:DEFAULT_CROP](02_backend/src/config.py#L97) — defines the evaluated image region (relative coordinates). Adjust if the inventory region is not central in the image.

---

## 8. Usage — web tool

[01_frontend/app.py](01_frontend/app.py) is a Gradio app that runs `process_image()` interactively:

1. Upload an image, optionally a CSV with expected counts
2. Map the CSV columns (file, anchor text, object count)
3. Operate the relevant config sliders (size / shape tolerances, reject toggles, anchor influence, …)
4. Run the pipeline — annotated output image plus inventory summary are displayed

Start:
```bash
python 01_frontend/app.py
```

The app runs locally on `http://localhost:7860`. No images or data are sent to external services.

---

## 9. Usage — API module

For programmatic access [02_backend/src/inventory.py](02_backend/src/inventory.py) is available. It allows the pipeline to be called from scripts or notebooks without operating a web tool manually.

### Function `check_inventory()`

```python
from inventory import check_inventory

result, image = check_inventory(
    image_path="photo.jpg",
    csv_path="expected.csv",
    file_col="Filename",
    qr_col="Anchor",
    object_count_col="Amount",
    show=False,                  # True ⇒ live viewer in the browser
)
```

Most important parameters:

| Parameter | Default | Meaning |
|---|---|---|
| `image_path` | — | path to the image |
| `csv_path` | — | path to the CSV with expected counts |
| `file_col` / `qr_col` / `object_count_col` | `"Filename"` / `"Anchor"` / `"Amount"` | CSV column mapping |
| `name_col` | `"Object Name"` | CSV column with the object name (shown in result cards) |
| `config` | `config_web.config` | `GroupingConfig` instance |
| `min_area_frac` / `max_area_frac` | from preset | size filter |
| `device` | `"cpu"` | SAM3 device (`"cpu"` / `"cuda"` / `"mps"`) |
| `prompts` | default prompts | SAM3 text prompts |
| `qr_config` | with WeChat defaults | `QrConfig` instance |
| `barcode_config` | disabled | `BarcodeConfig` instance |
| `save_image_to` | `None` | optional: path to save the annotated image |
| `show` | `False` | when `True` the live viewer opens (see below) |
| `server_port` | `7861` | viewer port (not 7860 — avoids collision with the web tool) |

### Return value — `InventoryResult` + image

The function returns a tuple:

```python
result: InventoryResult        # structured inventory data
image:  np.ndarray (BGR)       # annotated output image with banner and bboxes
```

**`InventoryResult` fields:**

| Field | Type | Meaning |
|---|---|---|
| `status` | str | one of `"success"`, `"qr_not_detected"`, `"qr_group_missing"`, `"wrong_object_count"`, `"no_expected_data"` |
| `ok` | bool | overall flag — `True` only when `status == "success"` |
| `per_anchor` | dict[str, AnchorResult] | per anchor: expected, detected, own `ok` flag |
| `message` | str | human-readable error / success message (empty on `success`) |
| `image_name` | str | filename of the processed image |
| `trust_score` | Optional[float] | overall recognition confidence (0–1, averaged over the groups) |
| `failure_reasons` | list[str] | concrete diagnostic strings for any non-success case (e.g. "Too few objects for Nails: 4 of 5") |
| `total_detected` | Optional[int] | only on `qr_not_detected`: total number of segmented objects (comparable against the sum of expected counts) |
| `total_expected` | Optional[int] | only on `qr_not_detected`: sum of all expected counts from the CSV |

**`AnchorResult` fields** (per entry in `per_anchor`):

| Field | Type | Meaning |
|---|---|---|
| `anchor_text` | str | decoded anchor content (e.g. QR text) |
| `expected` | int | expected count from the CSV |
| `detected` | int | detected count from the pipeline |
| `ok` | bool | `True` when `expected == detected` |
| `object_name` | str | human-readable object name (from the `Object Name` column of the CSV) |
| `trust_score` | Optional[float] | confidence value of the individual group (0–1) |

`InventoryResult.to_json(indent=2)` yields a JSON-string representation.

**Note on `per_anchor`:** On `qr_not_detected` and `qr_group_missing`, `per_anchor` contains all expected anchors (with `detected=0` and `ok=False` if not detected). Anchors detected in the image but not present in the CSV are ignored (same logic as the pytest test). On `no_expected_data` `per_anchor` is empty.

### Status order

When several failures are possible, the first applicable one wins:

1. `no_expected_data` — image name not in the CSV
2. `qr_not_detected` — no anchor found in the image
3. `qr_group_missing` — at least one expected anchor not decoded / not assigned to any group
4. `wrong_object_count` — at least one count mismatches
5. `success` — everything matches

### Live viewer with `show=True`

With `show=True` a Gradio viewer starts in the background on the first call (default port 7861) and automatically opens a browser tab. Every further call with `show=True` adds the new result to the list — the **tab stays open** and is not restarted.

The viewer has two areas:

- **Left — list of processed images.** An HTML table with status icon, filename and status text. It auto-refreshes every second via a JS `setInterval`, so new results appear during the pipeline run without a manual reload. Above it: a filter dropdown (`all`, `success`, `failed`, `no anchor`, `wrong count`), a search box (filename match) and a **"Select image to view" dropdown** with the currently visible entries — the detail view is triggered via this dropdown.
- **Right — detail view.** Updates when the dropdown selection changes. Shows the annotated image and a series of **colored result cards**: an overall card with status and reliability score, one card per anchor with expected / detected / object name and per-anchor reliability, and — on failures — a "Possible Failure Reasons" card with the diagnostic strings from `result.failure_reasons`. On `qr_not_detected` an additional total-count card (sum of detected vs sum of expected) is shown.

The default filter on opening is `all`.

### Viewer lifecycle

The Gradio server lives only as long as the Python process. If the script ends right after the last `check_inventory(..., show=True)` call, the browser tab closes too. To keep the tab alive:

```python
from inventory import check_inventory, wait_for_viewer

for path in image_paths:
    check_inventory(path, csv_path, show=True)

wait_for_viewer()    # blocks until Ctrl-C; tab stays usable
```

`close_viewer()` shuts the server down programmatically.

### Example — batch processing with inspection

```python
from inventory import check_inventory, wait_for_viewer

results = []
for path in image_paths:
    result, _ = check_inventory(path, "expected.csv", show=True)
    results.append(result)

# JSON export of the overall evaluation
import json
summary = {
    "total": len(results),
    "ok":    sum(1 for r in results if r.ok),
    "fail":  sum(1 for r in results if not r.ok),
    "items": [json.loads(r.to_json()) for r in results],
}

# Keep browser tab open so users can click through the results
wait_for_viewer()
```

---

## 10. Batch demo — `run_inventory_demo.py`

[02_backend/src/run_inventory_demo.py](02_backend/src/run_inventory_demo.py) is a thin CLI wrapper around `check_inventory()` that processes a complete image folder and stores annotated results in a directory tree — while the live viewer from section 9.5 runs in the browser.

```bash
python 02_backend/src/run_inventory_demo.py \
       --csv path/to/ground_truth.csv \
       --img-dir path/to/images
```

Behavior:
- discovers all images in `--img-dir` (extensions `jpg`, `jpeg`, `png`, `bmp`, `tif`, `tiff`)
- calls `check_inventory(..., show=True)` per image — the viewer opens automatically after the first result
- writes the annotated image to `--output-dir/success/` or `.../failed/` (default output: `03_tests/outputs/inventory_demo/`)
- catches exceptions per image and logs them without killing the entire run
- prints a summary at the end (total / success / failed / errors / per status)
- stays alive after the last image via `wait_for_viewer()` so the browser tab remains usable; Ctrl-C shuts down cleanly

Important flags (full list in `--help` and the [User Guide](USER_GUIDE.md#4-run_inventory_demopy--batch-mode)):

| Flag | Default | Purpose |
|---|---|---|
| `--no-save` | off | do not write annotated images to disk |
| `--no-viewer` | off | run as batch only — no browser |
| `--limit N` | unlimited | process only the first N images |
| `--server-port` | 7861 | viewer port (change if 7861 is busy) |
| `--device` | `cpu` | `cpu` / `cuda` / `mps` |

---

## 11. Hyperparameter tuning — `tuning.py`

[02_backend/src/tuning.py](02_backend/src/tuning.py) searches for a GroupingConfig that aligns the detected object counts with a ground-truth CSV. **Optuna** with the TPE sampler is used.

### Workflow

1. **Precompute**: SAM3 + QR detection is run once per image; the result (masks + QRs + crop) is stored as a pickle in `02_backend/test_data/.tuning_cache/`, keyed by MD5 of the image content. On a second run the SAM inference is skipped.
2. **Optuna loop**: per trial, the TPE sampler suggests a parameter combination. From the full pipeline only the fast stages now run (filter → `objects_from_masks` → `assign_to_qr_groups`).
3. **Scoring**: loss = sum `|expected − detected|` over all images × anchors. Images without a recognizable QR are skipped (they would contribute equally to every trial), logged separately in `skipped_no_qr`. `exact_match_count` is tracked per trial as a secondary metric.
4. **Output**: best trial as `02_backend/src/config_tuned.py` (full `GroupingConfig` plus `min_area_frac` / `max_area_frac` as module-level variables) and all trials in `03_tests/outputs/tuning_results.json`.

### Conditional sampling

The search space is conditional in `full` mode: if e.g. `enable_size_gate=False` is selected for a trial, `axis_gate` and `axis_gate_touch` are not suggested at all for that trial — Optuna does not waste trials on inactive dimensions.

### Modes

- **`--mode full`** (default) — ~30 tunable parameters, including all gate sub-thresholds and reject thresholds. Optuna needs ~30–50 warm-up trials; for meaningful convergence budget 300+ trials.
- **`--mode web`** — 14 tunable parameters, identical to what `config_web.py` exposes (cost weights, gate thresholds, five reject booleans, `color_weight`, area fractions). Converges faster; useful for interactive iteration. Budget 140–280 trials.
- **`--mode minimal`** — 7 tunable parameters only: `alpha`, `beta`, `gamma`, `axis_gate`, `matchshape_gate`, `min_area_frac`, `max_area_frac`. All five reject booleans (`enable_size_gate`, `enable_matchshape_gate`, `enable_final_reject`, `use_texture_reject`, `use_highlight_reject`) are pinned to True. Other GroupingConfig fields keep their defaults. Best starting point — converges reliably within 70–140 trials.

Rule of thumb for trial budget: at least **10–20 trials per tunable parameter**. With ~30 parameters in `full` mode and only 50–100 trials, TPE rarely gets past warm-up and best trials tend to appear by accident in the early random phase.

### How many images to tune on

Tune on a curated subset of 50–100 diverse, representative images, not the full raw dataset:

- Images without a recognizable QR are auto-skipped (`skipped_no_qr`); they only inflate precompute time.
- Physically unsolvable cases (severe occlusion, stacked objects) create a constant loss offset that no parameter change can defeat, weakening TPE's signal-to-noise ratio.

After tuning, validate the resulting config on the full raw dataset via `pytest 03_tests/test_segment_objects.py`.

### Using the tuned config

`config_tuned.py` is a complete, importable preset. It is activated by a single import switch:

```python
import config_tuned as preset    # instead of config_default / config_web
```

Affected places: [inventory.py](02_backend/src/inventory.py#L15), [test_segment_objects.py](03_tests/test_segment_objects.py#L13), [app.py](01_frontend/app.py).

---

## 12. Tests

[03_tests/test_segment_objects.py](03_tests/test_segment_objects.py) contains a pytest-based batch test that runs the full pipeline against a CSV dataset:

```bash
pytest 03_tests/test_segment_objects.py \
       --csv=<path_to_csv> \
       --img-dir=<images-folder>
```

Output:
- annotated images per case in `03_tests/outputs/inventory_success/` or `inventory_failed/`
- `inventory_summary.json` with success rates and failure categories
- `failed_inventory_cases.json` with detailed failures per image

The test logic is identical to the API function — just run as a batch.

---

## 13. Limitations

The tool operates **without labeled training data** and combines a pretrained segmentation model (SAM3) with heuristic grouping and outlier detection. From this follow systematic limits that may require adaptation depending on the use case.

### Image content and capture conditions
- **Strongly overlapping objects** — the hard-merge only kicks in from 80 % overlap ([segmentation.py:78](02_backend/src/segmentation.py#L78)). In between (~40–80 %) a mask may double-count or two objects may be detected as one. SAM3 often does not cleanly separate occluded or stacked parts.
- **Poor lighting** — reflections, hard cast shadows and strongly varying color temperature distort color and texture features. The highlight reject is heuristic and only catches clear glare, not large-area over- / underexposure. Recommendation: even, diffuse light.
- **Different viewing angles** — shape features (Hu moments, solidity) and PCA size axes are rotation-invariant **in the image plane** but **not** perspective-invariant. A part viewed from above has different shape values than the same part from the side — it may end up in different groups or be rejected as an outlier. Recommendation: images with a consistent camera perspective.
- **Objects outside the SAM3 domain** — SAM3 segments prompt-based with generic terms. Very fine, very thin, transparent or highly specialized objects (wires, glass, objects with a similar background color) may not be detected — not even with other prompts. The remedy here would be fine-tuning or a domain-specific detector.

### Pipeline architecture
- **Anchor detection as a single point of failure** — if the anchor is not decoded (too small, too rotated, damaged, reflection on the code), the inventory check fails for that image even when the objects were segmented perfectly.
- **CSV matching is exact** — expected counts are looked up via exact text equality of the anchor content. Decoding typos (e.g. 0 / O confusion) lead to `qr_group_missing` even though the anchor is physically present.
- **Statistics-based reject needs group size ≥ 3** — color / texture / highlight outlier detection only fires for groups with at least three objects ([rejection.py:83](02_backend/src/grouping/rejection.py#L83)). For groups with 1–2 objects only size / shape filtering is active.
- **Touch logic can "glue" foreign objects together** — if two objects of different classes touch each other, they are treated as one component and assigned to a group together ([state.py:84](02_backend/src/grouping/state.py#L84)). In dense bulk piles this can produce misassignments.
- **Fixed image crop** — `DEFAULT_CROP` defines the evaluated image region. If the inventory region is outside (shifted camera, different layout), objects are lost — adjustment in the config is required.
- **Fixed relative size filters** — `min_area_frac` / `max_area_frac` are fractions of the image area. With strongly varying capture distance or mixed object sizes the values have to be calibrated per use case.

### Performance and confidence
- **SAM3 is slow without a GPU** — on CPU segmentation takes several seconds per image. Practical batch processing requires a GPU.
- **The trust score is informative, not a reliable confidence measure** — it combines mean touch and size spread ([pipeline.py:51](02_backend/src/pipeline.py#L51)) and is useful for sorting results, but it does not replace a calibrated probability.

---

## 14. Installation

Setup, dependencies and model files are documented in [README.md](README.md) under *Setup and Installation*. Short version:

1. Create a Python 3.10 environment using Conda or venv
2. `pip install -r 02_backend/requirements.txt`
3. Place the WeChat QR models in `04_models/wechat_qr/` (see note below)

### Note on the WeChat QR models

The model files

- `detect.prototxt`
- `detect.caffemodel`
- `sr.prototxt`
- `sr.caffemodel`

are **not included in the repository** and have to be obtained separately and placed manually under `04_models/wechat_qr/`. Without these files QR detection fails and the pipeline reports `qr_not_detected` for every image. If access on the upstream source is restricted, request it beforehand.
