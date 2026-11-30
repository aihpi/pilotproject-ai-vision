"""Tune a few GroupingConfig parameters against labelled images, with k-fold cross-validation.

Uses exactly the app's code path (pipeline.segment_raw -> select_masks -> prepare_objects ->
assign_objects) and evaluate.py's cache and metrics. QR codes are decoded as in the app (no expected
codes are passed to the decoder).

Loss per image: if a points.csv (one click per object) exists, the number of object errors
(clicked objects not found in the right group + counted masks without a click); otherwise the absolute
count error. So "right count, wrong objects" is not rewarded when clicks exist.

Cross-validation: the images are split into k folds; for every fold the parameters are tuned on the
other folds and scored on the held-out fold against the base config. Only adopt the tuned values if
they are better on every fold. Finally the parameters are tuned on all images and written out.

    python 02_backend/src/tuning.py --dir 05_captures --config config_conference --trials 80
    python 02_backend/src/tuning.py --dir 02_backend/test_data --csv test_data.csv --barcode
"""
import argparse
import dataclasses
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from config import DEFAULT_PROMPTS  # noqa: E402
from pipeline import select_masks, prepare_objects, assign_objects  # noqa: E402
from evaluate import read_csv, load_config, cached_raw, evaluate_points, filter_score, RAW_FLOOR  # noqa: E402

PROJECT_ROOT = HERE.parents[1]


# --- search spaces (only parameters that are used by the code) -----------------------------------

def _space_minimal(trial) -> Dict[str, Any]:
    """Tolerances of the gates and the colour cue."""
    return {
        "axis_gate": trial.suggest_float("axis_gate", 0.05, 0.6),
        "matchshape_gate": trial.suggest_float("matchshape_gate", 0.1, 1.0),
        "color_weight": trial.suggest_float("color_weight", 0.0, 1.0),
    }


def _space_web(trial) -> Dict[str, Any]:
    """minimal + cost weights + the on/off switches the app exposes."""
    p = _space_minimal(trial)
    p.update({
        "alpha": trial.suggest_float("alpha", 0.5, 6.0),
        "beta": trial.suggest_float("beta", 0.3, 4.5),
        "gamma": trial.suggest_float("gamma", 0.5, 6.0),
        "neighbor_weight": trial.suggest_float("neighbor_weight", 0.5, 9.0),
        "enable_size_gate": trial.suggest_categorical("enable_size_gate", [True, False]),
        "enable_matchshape_gate": trial.suggest_categorical("enable_matchshape_gate", [True, False]),
        "enable_final_reject": trial.suggest_categorical("enable_final_reject", [True, False]),
        "use_texture_reject": trial.suggest_categorical("use_texture_reject", [True, False]),
        "use_highlight_reject": trial.suggest_categorical("use_highlight_reject", [True, False]),
    })
    return p


def _space_full(trial) -> Dict[str, Any]:
    """web + internal thresholds. Many knobs: only with many images.
    Feature constants (e.g. highlight thresholds) are not tuned: objects are built once per image."""
    p = _space_web(trial)
    p.update({
        "early_stop": trial.suggest_categorical("early_stop", [True, False]),
        "touch_margin": trial.suggest_float("touch_margin", 0.5, 9.0),
        "rad_mul": trial.suggest_float("rad_mul", 1.0, 18.0),
        "keep_anchor": trial.suggest_categorical("keep_anchor", [True, False]),
        "enforce_unique_anchor": trial.suggest_categorical("enforce_unique_anchor", [True, False]),
        "reject_margin": trial.suggest_float("reject_margin", 1.0, 3.0),
        "texture_reject_th": trial.suggest_float("texture_reject_th", 0.5, 6.0),
        "color_reject_th": trial.suggest_float("color_reject_th", 0.5, 6.0),
        "touch_size_relax": trial.suggest_float("touch_size_relax", 1.0, 3.0),
        "use_median_prototypes": trial.suggest_categorical("use_median_prototypes", [True, False]),
        "enable_shape_normalization": trial.suggest_categorical("enable_shape_normalization", [True, False]),
        "min_overlap_pixels": trial.suggest_int("min_overlap_pixels", 5, 100),
        "strong_touch_threshold": trial.suggest_float("strong_touch_threshold", 0.02, 0.5),
        "min_group_size_stats": trial.suggest_int("min_group_size_stats", 2, 6),
        "min_stat_samples": trial.suggest_int("min_stat_samples", 1, 5),
        "min_lap_std": trial.suggest_float("min_lap_std", 1.0, 25.0),
        "min_lab_std": trial.suggest_float("min_lab_std", 1.0, 15.0),
        "min_fill_ratio": trial.suggest_float("min_fill_ratio", 0.05, 0.8),
        "min_touch_threshold": trial.suggest_float("min_touch_threshold", 0.0, 0.3),
    })
    return p


SPACES = {"none": lambda trial: {}, "minimal": _space_minimal, "web": _space_web, "full": _space_full}

# SAM score thresholds tried when --tune-sam is set (objects are prepared once per threshold)
SAM_THRESHOLDS = (0.15, 0.2, 0.25, 0.3, 0.35)


# --- setup search: discrete switches instead of numbers -------------------------------------------

SETUP_SAM = (0.2, 0.25, 0.3, 0.35)
SETUP_PREP = [dict(merge_mode=m, qr_carrier_counts=c) for m in ("tree", "union") for c in (False, True)]
SETUP_WEIGHTS = {  # colour, shape, size, inner lines
    "colour": (1.0, 0.0, 0.0, 0.0),
    "colour+shape": (1.0, 1.0, 0.0, 0.0),
    "colour+shape+lines": (1.0, 1.0, 0.0, 0.5),
    "colour+shape+size": (1.0, 1.0, 1.0, 0.0),
    "shape+lines": (0.0, 1.0, 0.0, 0.5),
}
SETUP_ASSIGN = [dict(assign_mode="iterative")] + [
    dict(assign_mode="appearance", cluster_weights=w, min_one_per_code=one)
    for w in SETUP_WEIGHTS.values() for one in (False, True)]


def _describe(sam_th, prep, assign):
    if assign["assign_mode"] == "iterative":
        how = "old assignment (nearest code + rejection)"
    else:
        name = next(k for k, v in SETUP_WEIGHTS.items() if v == assign["cluster_weights"])
        how = f"appearance [{name}]" + (", min 1 per code" if assign["min_one_per_code"] else "")
    return (f"SAM {sam_th}, merge {prep['merge_mode']}, carrier {'counts' if prep['qr_carrier_counts'] else 'not counted'}, "
            f"{how}")


def setup_search(args, preset, base_config):
    """Try every combination of the setup switches on every image; one combination of the preparation
    (SAM threshold, merge, carrier) is held in memory at a time, only per-image losses are kept."""
    data = Path(args.dir) if Path(args.dir).is_absolute() else Path.cwd() / args.dir
    cache_dir = Path(args.cache) if args.cache else data / ".eval_cache"
    expected = defaultdict(dict)
    for r in read_csv(data / args.csv):
        if (r.get("Amount") or "").strip():
            expected[r["Filename"].strip()][r["Anchor"].strip()] = int(float(r["Amount"]))
    points = defaultdict(list)
    if (data / "points.csv").exists():
        for r in read_csv(data / "points.csv"):
            points[r["Filename"].strip()].append((r["Anchor"].strip(), int(float(r["x"])), int(float(r["y"]))))
    files = [fn for fn in sorted(expected) if (data / fn).exists()]

    combos = [(th, prep, assign) for th in SETUP_SAM for prep in SETUP_PREP for assign in SETUP_ASSIGN]
    loss = np.zeros((len(files), len(combos)))
    exact = np.zeros((len(files), len(combos)), bool)
    for n, fn in enumerate(files):
        print(f"[setup] {n + 1}/{len(files)} {fn}", flush=True)
        bgr = cv2.imread(str(data / fn))
        raw = cached_raw(data / fn, bgr, None, cache_dir, args.prompts, args.device, args.barcode, score_th=RAW_FLOOR)
        img = {"name": fn, "shape": bgr.shape, "expected": expected[fn], "points": points.get(fn, [])}
        for th in SETUP_SAM:
            seg = {"qrs": raw["qrs"], **select_masks(filter_score(raw, th), preset.min_area_frac, preset.max_area_frac)}
            for prep in SETUP_PREP:
                cfg = dataclasses.replace(base_config, **prep)
                prepared = prepare_objects(bgr, seg["qrs"], seg["kept"], cfg) if seg["qrs"] else None
                for assign in SETUP_ASSIGN:
                    c = combos.index((th, prep, assign))
                    if prepared is None:  # no code read: every setup fails the same way
                        loss[n, c] = sum(img["expected"].values()); continue
                    res = assign_objects(bgr.shape, seg["qrs"], prepared, dataclasses.replace(cfg, **assign))
                    got = defaultdict(int)
                    for g in res["groups"]:
                        got[(g.get("qr") or {}).get("text")] += len(g["items"])
                    exact[n, c] = all(got.get(a, 0) == v for a, v in img["expected"].items())
                    if img["points"]:
                        outcomes, fps = evaluate_points(img["points"], seg, res)
                        loss[n, c] = (sum(o != "ok" for _, o in outcomes)
                                      + fps["qr_carrier_counted"] + fps["other_counted"])
                    else:
                        loss[n, c] = sum(abs(got.get(a, 0) - v) for a, v in img["expected"].items())
    return files, combos, loss, exact


def _param_names(space):
    class _Recorder:
        def __init__(self):
            self.names = []

        def _record(self, name, *args, **kwargs):
            self.names.append(name)
            return None

        suggest_float = suggest_int = suggest_categorical = _record

    rec = _Recorder()
    space(rec)
    return rec.names


# --- data ----------------------------------------------------------------------------------------

def load_images(args, preset, base_config) -> List[Dict[str, Any]]:
    """Cached SAM/QR + objects per image (independent of the tuned parameters)."""
    data = Path(args.dir) if Path(args.dir).is_absolute() else Path.cwd() / args.dir
    cache_dir = Path(args.cache) if args.cache else data / ".eval_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    expected = defaultdict(dict)
    for r in read_csv(data / args.csv):
        if (r.get("Amount") or "").strip():
            expected[r["Filename"].strip()][r["Anchor"].strip()] = int(float(r["Amount"]))
    points = defaultdict(list)
    if (data / "points.csv").exists():
        for r in read_csv(data / "points.csv"):
            points[r["Filename"].strip()].append((r["Anchor"].strip(), int(float(r["x"])), int(float(r["y"]))))

    images = []
    for fn in sorted(expected):
        img_path = data / fn
        if not img_path.exists():
            continue
        print(f"[prepare] {fn}", flush=True)
        bgr = cv2.imread(str(img_path))
        base_th = getattr(preset, "sam_score_th", 0.3)
        ths = SAM_THRESHOLDS if args.tune_sam else (base_th,)
        raw = cached_raw(img_path, bgr, None, cache_dir, args.prompts, args.device, args.barcode,
                         score_th=min(min(ths), RAW_FLOOR))
        if not raw["qrs"]:
            print(f"[prepare]   no code detected, skipped")
            continue
        variants = {}
        for th in ths:
            seg = {"qrs": raw["qrs"], **select_masks(filter_score(raw, th), preset.min_area_frac, preset.max_area_frac)}
            variants[th] = (seg, prepare_objects(bgr, seg["qrs"], seg["kept"], base_config))
        images.append({
            "name": fn,
            "shape": bgr.shape,
            "variants": variants,
            "expected": expected[fn],
            "points": points.get(fn, []),
        })
    return images


def image_loss(img, config, sam_th) -> float:
    seg, prepared = img["variants"][sam_th]
    res = assign_objects(img["shape"], seg["qrs"], prepared, config)
    if img["points"]:
        outcomes, fps = evaluate_points(img["points"], seg, res)
        return sum(o != "ok" for _, o in outcomes) + fps["qr_carrier_counted"] + fps["other_counted"]
    got = defaultdict(int)
    for g in res["groups"]:
        got[(g.get("qr") or {}).get("text") or "[none]"] += len(g["items"])
    return sum(abs(got.get(a, 0) - n) for a, n in img["expected"].items())


def total_loss(images, config, sam_th) -> float:
    return sum(image_loss(img, config, sam_th) for img in images)


def tune(images, base_config, base_th, space, n_trials, seed, tune_sam):
    """Returns (config, sam_score_th) with the lowest loss on `images`."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        params = space(trial)
        th = trial.suggest_categorical("sam_score_th", SAM_THRESHOLDS) if tune_sam else base_th
        return total_loss(images, dataclasses.replace(base_config, **params), th)

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    # the base settings are always the first candidate, so tuning can never end up worse on the training set
    first = {name: getattr(base_config, name) for name in _param_names(space)}
    if tune_sam:
        first["sam_score_th"] = min(SAM_THRESHOLDS, key=lambda t: abs(t - base_th))
    study.enqueue_trial(first)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best = dict(study.best_params)
    th = best.pop("sam_score_th", base_th)
    return dataclasses.replace(base_config, **best), th


# --- output --------------------------------------------------------------------------------------

def write_config(path: Path, base_module: str, params: Dict[str, Any], preset, note: str, sam_th=None):
    lines = [
        f'"""Generated by tuning.py from {base_module}. {note}"""',
        "import dataclasses",
        f"import {base_module} as base",
        "",
        "config = dataclasses.replace(",
        "    base.config,",
    ]
    lines += [f"    {k}={v!r}," for k, v in sorted(params.items())]
    lines += [")", f"min_area_frac = {preset.min_area_frac!r}", f"max_area_frac = {preset.max_area_frac!r}"]
    if sam_th is not None:
        lines.append(f"sam_score_th = {sam_th!r}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


# --- CLI -----------------------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="folder with images and the label CSV")
    ap.add_argument("--csv", default="labels.csv", help="label CSV inside --dir (Filename, Anchor, Amount)")
    ap.add_argument("--config", default="config_default", help="base config module")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a base GroupingConfig field, repeatable (e.g. qr_carrier_counts=False)")
    ap.add_argument("--mode", choices=list(SPACES) + ["setup"], default="minimal",
                    help="minimal: 3 tolerances (default); web: + weights and switches; full: + internal thresholds")
    ap.add_argument("--trials", type=int, default=80, help="trials per tuning run")
    ap.add_argument("--folds", type=int, default=5, help="cross-validation folds (0 = skip)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prompts", default=",".join(DEFAULT_PROMPTS))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--barcode", action="store_true", help="also use barcodes as anchors")
    ap.add_argument("--cache", help="cache folder (default <dir>/.eval_cache, shared with evaluate.py)")
    ap.add_argument("--out", default=str(HERE / "config_tuned.py"), help="where to write the tuned config")
    ap.add_argument("--tune-sam", action="store_true",
                    help=f"also tune the SAM score threshold over {SAM_THRESHOLDS} (SAM runs once at the lowest)")
    args = ap.parse_args()
    args.prompts = tuple(p.strip() for p in args.prompts.split(",") if p.strip())

    preset, base_config = load_config(args.config, args.set)
    if args.mode == "setup":
        return main_setup(args, preset, base_config)
    space = SPACES[args.mode]
    images = load_images(args, preset, base_config)
    if not images:
        raise SystemExit("No usable images (no code detected anywhere).")
    loss_kind = "object errors" if all(img["points"] for img in images) else "count errors"
    base_th = getattr(preset, "sam_score_th", 0.3)
    if args.tune_sam:
        base_th = min(SAM_THRESHOLDS, key=lambda t: abs(t - base_th))
    print(f"\n[tuning] {len(images)} images, loss = {loss_kind}, mode = {args.mode}, trials = {args.trials}"
          f"{', SAM threshold tuned' if args.tune_sam else ''}")

    all_better, cv_ran = True, False
    if args.folds and args.folds >= 2 and len(images) >= args.folds:
        cv_ran = True
        order = list(range(len(images)))
        random.Random(args.seed).shuffle(order)
        folds = [order[f::args.folds] for f in range(args.folds)]
        print(f"[cv] {args.folds} folds; per fold: base loss -> tuned loss on the held-out images")
        for f, held in enumerate(folds):
            train = [images[i] for i in order if i not in held]
            test = [images[i] for i in held]
            tuned, th = tune(train, base_config, base_th, space, args.trials, args.seed + f, args.tune_sam)
            base_l, tuned_l = total_loss(test, base_config, base_th), total_loss(test, tuned, th)
            all_better &= tuned_l < base_l
            print(f"[cv] fold {f + 1}: {base_l:5.0f} -> {tuned_l:5.0f}  ({len(test)} images, SAM {th})", flush=True)

    tuned, th = tune(images, base_config, base_th, space, args.trials, args.seed, args.tune_sam)
    base_l, tuned_l = total_loss(images, base_config, base_th), total_loss(images, tuned, th)
    # everything that differs from the base module: tuned values and --set overrides
    params = {f.name: getattr(tuned, f.name) for f in dataclasses.fields(tuned)
              if getattr(tuned, f.name) != getattr(preset.config, f.name)}
    verdict = ("better on every held-out fold" if cv_ran and all_better
               else "NOT better on every held-out fold - do not adopt blindly" if cv_ran
               else "no cross-validation")
    note = f"{loss_kind}: base {base_l:.0f} -> tuned {tuned_l:.0f} on {len(images)} images; {verdict}."
    write_config(Path(args.out), args.config, params, preset, note, th if args.tune_sam else None)
    print(f"\n[tuning] all images: {base_l:.0f} -> {tuned_l:.0f}; {verdict}")
    print(f"[tuning] params: {params}" + (f", sam_score_th: {th}" if args.tune_sam else ""))
    print(f"[tuning] wrote {args.out}")


def main_setup(args, preset, base_config):
    files, combos, loss, exact = setup_search(args, preset, base_config)
    n = len(files)
    kind = "object errors" if (Path(args.dir) / "points.csv").exists() else "count errors"
    print(f"\n[setup] {n} images, {len(combos)} combinations, loss = {kind}")
    order = np.argsort(loss.sum(0), kind="stable")
    print("[setup] best combinations on all images:")
    for c in order[:8]:
        print(f"   {exact[:, c].sum():3d}/{n} exact ({exact[:, c].mean():4.0%}), {loss[:, c].sum():5.0f} errors  "
              f"{_describe(*combos[c])}")
    if args.folds and args.folds >= 2 and n >= args.folds:
        idx = list(range(n)); random.Random(args.seed).shuffle(idx)
        folds = [idx[f::args.folds] for f in range(args.folds)]
        held_exact = 0
        print(f"[cv] {args.folds} folds: setup chosen on the other images, scored on the held-out ones")
        for f, held in enumerate(folds):
            train = [i for i in idx if i not in held]
            best = int(np.argmin(loss[train].sum(0)))
            held_exact += exact[held, best].sum()
            print(f"[cv] fold {f + 1}: {exact[held, best].sum()}/{len(held)} exact  {_describe(*combos[best])}")
        print(f"[cv] held-out exact overall: {held_exact}/{n} ({held_exact / n:.0%}) - expected on new images")
    th, prep, assign = combos[order[0]]
    params = {**prep, **assign}
    note = (f"setup search: {exact[:, order[0]].sum()}/{n} exact, {loss[:, order[0]].sum():.0f} {kind} "
            f"on {n} images; {_describe(th, prep, assign)}")
    write_config(Path(args.out), args.config, params, preset, note, th)
    print(f"[setup] wrote {args.out}")


if __name__ == "__main__":
    main()
