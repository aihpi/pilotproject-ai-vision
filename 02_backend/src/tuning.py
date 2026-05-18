import argparse
import csv as csvmod
import hashlib
import json
import pickle
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from config import (
    GroupingConfig,
    QrConfig,
    BarcodeConfig,
    DEFAULT_PROMPTS,
)
from detection import detect_codes
from segmentation import sam3_masks, hard_merge_overlaps
from features import objects_from_masks
from grouping import assign_to_qr_groups
from pipeline import (
    _get_fixed_crop_box,
    crop_image,
    _project_masks_to_full_image,
    _merge_groups_by_qr_text,
)

PROJECT_ROOT = HERE.parents[1]
DEFAULT_CACHE_DIR = PROJECT_ROOT / "02_backend" / "test_data" / ".tuning_cache"

WECHAT_MODELS = {
    "detect_prototxt": "04_models/wechat_qr/detect.prototxt",
    "detect_caffemodel": "04_models/wechat_qr/detect.caffemodel",
    "sr_prototxt": "04_models/wechat_qr/sr.prototxt",
    "sr_caffemodel": "04_models/wechat_qr/sr.caffemodel",
}


# --- device ------------------------------------------------------------------

def auto_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# --- dataset -----------------------------------------------------------------

def load_dataset(
    csv_path: Path,
    img_dir: Path,
    file_col: str = "Filename",
    qr_col: str = "Anchor",
    amount_col: str = "Amount",
) -> List[Tuple[Path, Dict[str, int]]]:
    data: Dict[str, Dict[str, int]] = {}
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csvmod.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV {csv_path} has no header row")
        missing = [c for c in (file_col, qr_col, amount_col) if c not in reader.fieldnames]
        if missing:
            raise ValueError(
                f"CSV {csv_path} is missing required columns {missing}. "
                f"Found columns: {list(reader.fieldnames)}"
            )
        for row in reader:
            filename = (row.get(file_col) or "").strip()
            anchor = (row.get(qr_col) or "").strip()
            amount = (row.get(amount_col) or "").strip()
            if not filename or not anchor or not amount:
                continue
            img_path = (img_dir / filename).resolve()
            if not img_path.exists():
                continue
            data.setdefault(filename, {})[anchor] = int(float(amount))
    return [(img_dir / fname, qrs) for fname, qrs in data.items()]


# --- precompute (config-independent prefix) ---------------------------------

def _hash_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def precompute(
    img_path: Path,
    qr_config: QrConfig,
    barcode_config: BarcodeConfig,
    device: str,
    prompts: tuple,
    expected_qrs: List[str],
    cache_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    cache_path: Optional[Path] = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        digest = _hash_file(img_path)
        cache_path = cache_dir / f"{digest}_{device}.pkl"
        if cache_path.exists():
            with open(cache_path, "rb") as f:
                return pickle.load(f)

    bgr = cv2.imread(str(img_path))
    if bgr is None:
        raise ValueError(f"cannot read {img_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    H, W = bgr.shape[:2]

    qrs = detect_codes(
        bgr,
        expected_qrs=expected_qrs,
        qr_config=qr_config,
        barcode_config=barcode_config,
    )

    crop_box = _get_fixed_crop_box(W, H)
    rgb_crop = crop_image(rgb, crop_box)
    Hc, Wc = rgb_crop.shape[:2]

    # Permissive area bounds: cache every candidate mask, re-filter per trial.
    masks_crop, _ = sam3_masks(
        rgb_crop,
        prompts=prompts,
        device=device,
        min_area_frac=0.0,
        max_area_frac=1.0,
    )
    mask_areas = [int(m.sum()) for m in masks_crop]

    result = {
        "img_path": str(img_path),
        "bgr": bgr,
        "qrs": qrs,
        "crop_box": crop_box,
        "crop_hw": (Hc, Wc),
        "bgr_shape": bgr.shape,
        "masks_crop": masks_crop,
        "mask_areas": mask_areas,
    }

    if cache_path is not None:
        with open(cache_path, "wb") as f:
            pickle.dump(result, f)

    return result


# --- score (config-dependent suffix) ----------------------------------------

def score_config(
    precomputed: Dict[str, Any],
    grouping_config: GroupingConfig,
    min_area_frac: float,
    max_area_frac: float,
    expected_groups: Dict[str, int],
) -> Dict[str, Any]:
    bgr = precomputed["bgr"]
    qrs = precomputed["qrs"]
    crop_box = precomputed["crop_box"]
    Hc, Wc = precomputed["crop_hw"]
    masks_crop = precomputed["masks_crop"]
    areas = precomputed["mask_areas"]
    bgr_shape = precomputed["bgr_shape"]
    H, W = bgr_shape[:2]

    min_px = min_area_frac * Hc * Wc
    max_px = max_area_frac * Hc * Wc
    filtered = [m for m, a in zip(masks_crop, areas) if min_px <= a <= max_px]

    full_masks = _project_masks_to_full_image(filtered, bgr_shape, crop_box)
    full_masks = hard_merge_overlaps(bgr, full_masks)

    objs = objects_from_masks(
        bgr,
        full_masks,
        config=grouping_config,
        include_distance_transform=True,
    )

    res = assign_to_qr_groups(objs, qrs, W, H, config=grouping_config)
    groups = res["groups"]
    if qrs:
        groups = _merge_groups_by_qr_text(groups)

    got: Dict[str, int] = {}
    for g in groups:
        qr = g.get("qr")
        if qr and qr.get("text"):
            got[qr["text"]] = got.get(qr["text"], 0) + len(g["items"])

    abs_err = 0
    exact_per_qr: Dict[str, bool] = {}
    for qr_text, expected_count in expected_groups.items():
        detected = got.get(qr_text, 0)
        abs_err += abs(expected_count - detected)
        exact_per_qr[qr_text] = (detected == expected_count)

    return {
        "detected": got,
        "abs_err": abs_err,
        "exact_match_all": all(exact_per_qr.values()) if exact_per_qr else False,
        "exact_per_qr": exact_per_qr,
    }


# --- search space -----------------------------------------------------------

def _suggest_params_minimal(trial) -> Tuple[GroupingConfig, float, float]:
    """Minimal search space: cost weights (alpha, beta, gamma), gate thresholds
    (axis_gate, matchshape_gate) and area fractions. All five enable/use
    booleans are forced to True so filtering stays active. All other
    GroupingConfig fields keep their defaults."""
    p: Dict[str, Any] = {}

    # Cost weights
    p["alpha"] = trial.suggest_float("alpha", 0.5, 6.0)
    p["beta"] = trial.suggest_float("beta", 0.3, 4.5)
    p["gamma"] = trial.suggest_float("gamma", 0.5, 6.0)

    # Gate thresholds
    p["axis_gate"] = trial.suggest_float("axis_gate", 0.05, 0.6)
    p["matchshape_gate"] = trial.suggest_float("matchshape_gate", 0.1, 1.5)

    # Filtering forced on
    p["enable_size_gate"] = True
    p["enable_matchshape_gate"] = True
    p["enable_final_reject"] = True
    p["use_texture_reject"] = True
    p["use_highlight_reject"] = True

    min_area_frac = trial.suggest_float("min_area_frac", 1e-4, 1e-2, log=True)
    max_area_frac = trial.suggest_float("max_area_frac", 0.15, 0.85)

    return GroupingConfig(**p), min_area_frac, max_area_frac


def _suggest_params_web(trial) -> Tuple[GroupingConfig, float, float]:
    """Small search space mirroring config_web's parameters."""
    p: Dict[str, Any] = {}

    # Cost weights
    p["alpha"] = trial.suggest_float("alpha", 0.5, 6.0)
    p["beta"] = trial.suggest_float("beta", 0.3, 4.5)
    p["gamma"] = trial.suggest_float("gamma", 0.5, 6.0)
    p["neighbor_weight"] = trial.suggest_float("neighbor_weight", 0.5, 9.0)

    # Gate thresholds (tuned even when the gates are off, since the gates
    # themselves are also tunable below)
    p["axis_gate"] = trial.suggest_float("axis_gate", 0.05, 0.6)
    p["matchshape_gate"] = trial.suggest_float("matchshape_gate", 0.1, 1.5)

    # Color weight (0.0 = effectively off, matching config_web's default)
    p["color_weight"] = trial.suggest_float("color_weight", 0.0, 1.5)

    # Five booleans that config_web pins to False — let Optuna decide
    p["enable_size_gate"] = trial.suggest_categorical("enable_size_gate", [True, False])
    p["enable_matchshape_gate"] = trial.suggest_categorical("enable_matchshape_gate", [True, False])
    p["enable_final_reject"] = trial.suggest_categorical("enable_final_reject", [True, False])
    p["use_texture_reject"] = trial.suggest_categorical("use_texture_reject", [True, False])
    p["use_highlight_reject"] = trial.suggest_categorical("use_highlight_reject", [True, False])

    min_area_frac = trial.suggest_float("min_area_frac", 1e-4, 1e-2, log=True)
    max_area_frac = trial.suggest_float("max_area_frac", 0.15, 0.85)

    return GroupingConfig(**p), min_area_frac, max_area_frac


def suggest_params(trial, mode: str = "full") -> Tuple[GroupingConfig, float, float]:
    """Build a GroupingConfig + min/max_area_frac from an Optuna trial.

    mode="full": ~30 parameters incl. all gate sub-params and reject thresholds.
    mode="web":  small focused search space mirroring what config_web touches —
                 cost weights, gate thresholds, color_weight, the five enable/
                 use booleans, and min/max_area_frac. Other fields keep
                 GroupingConfig() defaults.

    Conditional params (e.g. axis_gate when enable_size_gate=False) are
    skipped in full mode so trials don't waste samples on dead dimensions."""
    if mode == "web":
        return _suggest_params_web(trial)
    if mode == "minimal":
        return _suggest_params_minimal(trial)
    p: Dict[str, Any] = {}

    # cost weights
    p["alpha"] = trial.suggest_float("alpha", 0.5, 6.0)
    p["beta"] = trial.suggest_float("beta", 0.3, 4.5)
    p["gamma"] = trial.suggest_float("gamma", 0.5, 6.0)
    p["neighbor_weight"] = trial.suggest_float("neighbor_weight", 0.5, 9.0)
    p["early_stop"] = trial.suggest_categorical("early_stop", [True, False])

    # adaptive gamma
    p["use_adaptive_gamma"] = trial.suggest_categorical("use_adaptive_gamma", [True, False])
    if p["use_adaptive_gamma"]:
        p["gamma_touch"] = trial.suggest_float("gamma_touch", 0.1, 2.0)
        p["gamma_isolated"] = trial.suggest_float("gamma_isolated", 2.0, 18.0)
    p["touch_margin"] = trial.suggest_float("touch_margin", 0.5, 9.0)

    # proximity / anchor
    p["rad_mul"] = trial.suggest_float("rad_mul", 1.0, 18.0)
    p["keep_anchor"] = trial.suggest_categorical("keep_anchor", [True, False])
    p["enforce_unique_anchor"] = trial.suggest_categorical("enforce_unique_anchor", [True, False])

    # size gate
    p["enable_size_gate"] = trial.suggest_categorical("enable_size_gate", [True, False])
    if p["enable_size_gate"]:
        p["axis_gate"] = trial.suggest_float("axis_gate", 0.05, 0.6)
        p["axis_gate_touch"] = trial.suggest_float("axis_gate_touch", 0.05, 0.9)

    # shape gate
    p["enable_matchshape_gate"] = trial.suggest_categorical("enable_matchshape_gate", [True, False])
    if p["enable_matchshape_gate"]:
        p["matchshape_gate"] = trial.suggest_float("matchshape_gate", 0.1, 1.5)

    # fallback
    p["allow_fallback_assignment"] = trial.suggest_categorical("allow_fallback_assignment", [True, False])

    # final reject
    p["enable_final_reject"] = trial.suggest_categorical("enable_final_reject", [True, False])
    if p["enable_final_reject"]:
        p["reject_margin"] = trial.suggest_float("reject_margin", 1.0, 3.0)
        p["use_texture_reject"] = trial.suggest_categorical("use_texture_reject", [True, False])
        p["use_color_texture_combo_reject"] = trial.suggest_categorical(
            "use_color_texture_combo_reject", [True, False]
        )
        if p["use_texture_reject"]:
            p["texture_reject_th"] = trial.suggest_float("texture_reject_th", 0.5, 6.0)
        if p["use_color_texture_combo_reject"]:
            p["color_texture_reject_th"] = trial.suggest_float("color_texture_reject_th", 0.5, 10.0)
        p["color_reject_th"] = trial.suggest_float("color_reject_th", 0.5, 6.0)

    p["texture_weight"] = trial.suggest_float("texture_weight", 0.3, 4.5)
    p["color_weight"] = trial.suggest_float("color_weight", 0.1, 1.5)
    p["touch_size_relax"] = trial.suggest_float("touch_size_relax", 1.0, 3.0)

    # highlight
    p["use_highlight_reject"] = trial.suggest_categorical("use_highlight_reject", [True, False])
    if p["use_highlight_reject"]:
        p["highlight_pixel_th"] = trial.suggest_float("highlight_pixel_th", 200.0, 255.0)
    p["highlight_threshold"] = trial.suggest_float("highlight_threshold", 150.0, 240.0)
    p["highlight_min_ratio"] = trial.suggest_float("highlight_min_ratio", 0.001, 0.05)

    # prototypes / preprocessing
    p["use_median_prototypes"] = trial.suggest_categorical("use_median_prototypes", [True, False])
    p["enable_shape_normalization"] = trial.suggest_categorical("enable_shape_normalization", [True, False])

    # anchor / overlap / touch / stats / stds / fill
    p["anchor_radius"] = trial.suggest_int("anchor_radius", 1, 5)
    p["min_overlap_pixels"] = trial.suggest_int("min_overlap_pixels", 5, 100)
    p["strong_touch_threshold"] = trial.suggest_float("strong_touch_threshold", 0.02, 0.5)
    p["min_group_size_stats"] = trial.suggest_int("min_group_size_stats", 2, 6)
    p["min_stat_samples"] = trial.suggest_int("min_stat_samples", 1, 5)
    p["min_lap_std"] = trial.suggest_float("min_lap_std", 1.0, 25.0)
    p["min_lab_std"] = trial.suggest_float("min_lab_std", 1.0, 15.0)
    p["min_fill_ratio"] = trial.suggest_float("min_fill_ratio", 0.05, 0.8)
    p["min_touch_threshold"] = trial.suggest_float("min_touch_threshold", 0.0, 0.3)

    min_area_frac = trial.suggest_float("min_area_frac", 1e-4, 1e-2, log=True)
    max_area_frac = trial.suggest_float("max_area_frac", 0.15, 0.85)

    return GroupingConfig(**p), min_area_frac, max_area_frac


def _materialize_params(params: Dict[str, Any]) -> Tuple[GroupingConfig, float, float]:
    cfg_kwargs = {f.name: params[f.name] for f in fields(GroupingConfig) if f.name in params}
    return (
        GroupingConfig(**cfg_kwargs),
        float(params["min_area_frac"]),
        float(params["max_area_frac"]),
    )


# --- output ------------------------------------------------------------------

def _write_config_tuned(
    path: Path,
    config: GroupingConfig,
    min_area_frac: float,
    max_area_frac: float,
    best_loss: float,
    exact_count: int,
    n_images: int,
) -> None:
    lines = [
        '"""Auto-generated by tuning.py. Overwritten on each run."""',
        f"# best_loss={best_loss}  exact_match={exact_count}/{n_images}",
        "from config import GroupingConfig",
        "",
        "config = GroupingConfig(",
    ]
    for f in fields(GroupingConfig):
        val = getattr(config, f.name)
        lines.append(f"    {f.name}={val!r},")
    lines.append(")")
    lines.append(f"min_area_frac = {min_area_frac!r}")
    lines.append(f"max_area_frac = {max_area_frac!r}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


# --- orchestration -----------------------------------------------------------

def tune_parameters(
    csv_path: Path,
    img_dir: Path,
    n_trials: int,
    seed: int,
    device: str,
    output_dir: Path,
    cache_dir: Optional[Path],
    prompts: tuple = DEFAULT_PROMPTS,
    config_tuned_path: Optional[Path] = None,
    file_col: str = "Filename",
    qr_col: str = "Anchor",
    amount_col: str = "Amount",
    mode: str = "full",
) -> Dict[str, Any]:
    import optuna
    from optuna.samplers import TPESampler

    output_dir.mkdir(parents=True, exist_ok=True)
    config_tuned_path = config_tuned_path or (HERE / "config_tuned.py")

    qr_config = QrConfig(enabled=True, wechat_models=WECHAT_MODELS)
    barcode_config = BarcodeConfig(enabled=False)

    dataset = load_dataset(
        csv_path,
        img_dir,
        file_col=file_col,
        qr_col=qr_col,
        amount_col=amount_col,
    )
    print(f"[tuning] dataset: {len(dataset)} images")

    precomputed: List[Tuple[Dict[str, Any], Dict[str, int]]] = []
    skipped_no_qr: List[str] = []
    for img_path, expected in dataset:
        print(f"[precompute] {img_path.name}")
        pre = precompute(
            img_path=img_path,
            qr_config=qr_config,
            barcode_config=barcode_config,
            device=device,
            prompts=prompts,
            expected_qrs=sorted(expected.keys()),
            cache_dir=cache_dir,
        )
        if not pre["qrs"]:
            skipped_no_qr.append(img_path.name)
            continue
        precomputed.append((pre, expected))

    print(
        f"[tuning] usable images: {len(precomputed)} "
        f"(skipped {len(skipped_no_qr)} without QR)"
    )
    if not precomputed:
        raise RuntimeError("No usable images (QR detection failed everywhere).")

    def objective(trial):
        config, min_a, max_a = suggest_params(trial, mode=mode)
        total_err = 0
        exact_count = 0
        for pre, expected in precomputed:
            res = score_config(pre, config, min_a, max_a, expected)
            total_err += res["abs_err"]
            if res["exact_match_all"]:
                exact_count += 1
        trial.set_user_attr("exact_match_count", exact_count)
        trial.set_user_attr("total_images", len(precomputed))
        return total_err

    sampler = TPESampler(seed=seed)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best = study.best_trial
    best_config, best_min_a, best_max_a = _materialize_params(best.params)

    per_image: List[Dict[str, Any]] = []
    for pre, expected in precomputed:
        res = score_config(pre, best_config, best_min_a, best_max_a, expected)
        per_image.append({
            "image": Path(pre["img_path"]).name,
            "expected": expected,
            "detected": res["detected"],
            "abs_err": res["abs_err"],
            "exact_match_all": res["exact_match_all"],
        })

    results = {
        "n_trials": n_trials,
        "seed": seed,
        "device": device,
        "n_images_total": len(dataset),
        "n_images_used": len(precomputed),
        "skipped_no_qr": skipped_no_qr,
        "best_params": best.params,
        "best_loss": best.value,
        "best_exact_match_count": best.user_attrs.get("exact_match_count"),
        "best_min_area_frac": best_min_a,
        "best_max_area_frac": best_max_a,
        "best_per_image": per_image,
        "trials": [
            {
                "number": t.number,
                "loss": t.value,
                "exact_match_count": t.user_attrs.get("exact_match_count"),
                "params": t.params,
            }
            for t in study.trials
        ],
    }
    results_path = output_dir / "tuning_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)

    _write_config_tuned(
        config_tuned_path,
        best_config,
        best_min_a,
        best_max_a,
        best.value,
        best.user_attrs.get("exact_match_count", 0),
        len(precomputed),
    )

    print(
        f"\n[tuning] best loss = {best.value}  "
        f"({best.user_attrs.get('exact_match_count')}/{len(precomputed)} exact)"
    )
    print(f"[tuning] wrote {results_path}")
    print(f"[tuning] wrote {config_tuned_path}")
    return results


# --- CLI ---------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tune GroupingConfig + min/max_area_frac against ground truth CSV."
    )
    parser.add_argument("--csv", required=True,
                        help="Ground truth CSV with columns Filename, Anchor, Amount.")
    parser.add_argument("--img-dir", required=True, help="Image directory.")
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None,
                        help="cpu|cuda|mps. Default: auto-detect.")
    parser.add_argument("--no-cache", action="store_true",
                        help="Disable disk cache for precomputed SAM/QR results.")
    parser.add_argument("--output-dir",
                        default=str(PROJECT_ROOT / "03_tests" / "outputs"))
    parser.add_argument("--prompts", default=",".join(DEFAULT_PROMPTS),
                        help="Comma-separated SAM3 prompts.")
    parser.add_argument("--file-col", default="Filename",
                        help="CSV column with image filename.")
    parser.add_argument("--qr-col", default="Anchor",
                        help="CSV column with QR/anchor text.")
    parser.add_argument("--amount-col", default="Amount",
                        help="CSV column with expected object count.")
    parser.add_argument("--mode", choices=["full", "web", "minimal"], default="full",
                        help="full = ~30 parameter search space. "
                             "web = small subset matching config_web (cost weights, "
                             "gate thresholds, 5 enable/use booleans, area fracs). "
                             "minimal = 7 parameters only (alpha, beta, gamma, "
                             "axis_gate, matchshape_gate, min/max_area_frac); "
                             "all reject booleans forced to True.")
    args = parser.parse_args()

    device = args.device or auto_device()
    print(f"[tuning] device = {device}")

    cache_dir = None if args.no_cache else DEFAULT_CACHE_DIR
    prompts = tuple(p.strip() for p in args.prompts.split(",") if p.strip())

    tune_parameters(
        csv_path=Path(args.csv).resolve(),
        img_dir=Path(args.img_dir).resolve(),
        n_trials=args.trials,
        seed=args.seed,
        device=device,
        output_dir=Path(args.output_dir).resolve(),
        cache_dir=cache_dir,
        prompts=prompts,
        file_col=args.file_col,
        qr_col=args.qr_col,
        amount_col=args.amount_col,
        mode=args.mode,
    )


if __name__ == "__main__":
    main()
