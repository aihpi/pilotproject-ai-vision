"""Evaluate the pipeline on a labelled image folder; prints metrics only.

The folder needs images and a CSV with the columns Filename, Anchor (= QR text), Amount.
If a points.csv (Filename, Anchor, x, y; one click per countable object) is next to it,
object-level metrics are added (which objects were found, not just how many).

QR detection and SAM run once per image and are cached (delete <dir>/.eval_cache after changing
detection or segmentation code); later runs only redo the grouping, so comparing configs takes seconds.
Grouping uses the same code as the app (pipeline.group_objects) with the config module's exact values;
the app rounds some UI values (e.g. beta 1.5 -> 2), so its numbers can differ slightly.

    python 02_backend/src/evaluate.py --dir 05_captures --config config_conference
    python 02_backend/src/evaluate.py --dir 02_backend/test_data --csv test_data.csv --barcode
    python 02_backend/src/evaluate.py --dir 05_captures --set qr_carrier_counts=False
"""
import argparse
import csv
import dataclasses
import hashlib
import importlib
import io
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

SRC = Path(__file__).resolve().parent
PROJECT_ROOT = SRC.parents[1]
sys.path.insert(0, str(SRC))

from config import BarcodeConfig, QrConfig, DEFAULT_PROMPTS, DEFAULT_CROP  # noqa: E402
from pipeline import load_image, segment_raw, select_masks, prepare_objects, assign_objects  # noqa: E402
from grouping.memory import MaterialMemory  # noqa: E402

WECHAT_DIR = PROJECT_ROOT / "04_models" / "wechat_qr"
WECHAT_MODELS = {
    "detect_prototxt": str(WECHAT_DIR / "detect.prototxt"),
    "detect_caffemodel": str(WECHAT_DIR / "detect.caffemodel"),
    "sr_prototxt": str(WECHAT_DIR / "sr.prototxt"),
    "sr_caffemodel": str(WECHAT_DIR / "sr.caffemodel"),
}
POINT_OUTCOMES = ["ok", "wrong_group", "rejected", "merged_step", "merged_sam", "dropped_size", "missed"]


def read_csv(path):
    # utf-8 or Excel (cp1252), delimiter , ; or tab
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    try:
        dialect = csv.Sniffer().sniff(text[:2048], delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    return list(csv.DictReader(io.StringIO(text, newline=""), dialect=dialect))


def parse_value(text):
    if "," in text:  # tuple, e.g. cluster_weights=1,1,0,0.5
        try:
            return tuple(float(v) for v in text.split(","))
        except ValueError:
            return text
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return {"true": True, "false": False, "none": None}.get(text.lower(), text)


def load_config(module_name, overrides):
    preset = importlib.import_module(module_name)
    config = preset.config
    for item in overrides:
        if "=" not in item:
            raise SystemExit(f"--set expects KEY=VALUE, got '{item}'")
        key, value = item.split("=", 1)
        if not hasattr(config, key):
            raise SystemExit(f"GroupingConfig has no field '{key}'")
        config = dataclasses.replace(config, **{key: parse_value(value)})
    return preset, config


CACHE_VERSION = "raw-v1"  # bump when QR detection or SAM code changes
RAW_FLOOR = 0.15  # SAM runs once at this score threshold; higher thresholds are filtered from the cache


def filter_score(raw, score_th):
    """Masks with SAM score >= score_th (same as running SAM with that threshold)."""
    keep = [i for i, s in enumerate(raw["scores"]) if s >= score_th]
    return dict(raw, masks=[raw["masks"][i] for i in keep], scores=[raw["scores"][i] for i in keep])


def cached_raw(img_path, bgr, rgb, cache_dir, prompts, device="cpu", barcode=False, expected_qrs=None,
               score_th=0.3):
    """Codes + ALL SAM masks with scores (before size filter and NMS), cached per image and settings."""
    key = hashlib.sha1(img_path.read_bytes())
    if score_th != 0.3:  # default keeps existing cache keys valid
        key.update(repr(("score_th", score_th)).encode())
    key.update(repr((CACHE_VERSION, tuple(prompts), device, barcode, expected_qrs, tuple(DEFAULT_CROP),
                     sorted(WECHAT_MODELS.items()))).encode())
    path = Path(cache_dir) / f"{img_path.stem}_{key.hexdigest()[:12]}.pkl"
    if path.exists():
        with open(path, "rb") as f:
            c = pickle.load(f)
        h, w = c["shape"]
        masks = [np.unpackbits(p)[:h * w].reshape(h, w).astype(bool) for p in c["masks"]]
        return {"qrs": c["qrs"], "masks": masks, "scores": c["scores"], "crop_hw": c["crop_hw"]}

    if rgb is None:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    raw = segment_raw(
        bgr, rgb,
        device=device,
        prompts=tuple(prompts),
        expected_qrs=expected_qrs,
        score_th=score_th,
        qr_config=QrConfig(enabled=True, wechat_models=WECHAT_MODELS),
        barcode_config=BarcodeConfig(enabled=barcode),
    )
    with open(path, "wb") as f:
        pickle.dump({"shape": bgr.shape[:2], "qrs": raw["qrs"], "scores": raw["scores"],
                     "crop_hw": raw["crop_hw"], "masks": [np.packbits(m) for m in raw["masks"]]}, f)
    return raw


def cached_segmentation(img_path, bgr, rgb, args, preset, cache_dir, expected_qrs=None):
    """Same result as pipeline.segment_image, from the raw cache."""
    score_th = getattr(args, "score_th", None)
    score_th = score_th if score_th is not None else getattr(preset, "sam_score_th", 0.3)
    raw = cached_raw(img_path, bgr, rgb, cache_dir, args.prompts, args.device, args.barcode, expected_qrs,
                     min(score_th, RAW_FLOOR))
    raw = filter_score(raw, score_th)
    return {"qrs": raw["qrs"], **select_masks(raw, preset.min_area_frac, preset.max_area_frac)}


def owner(masks, x, y, tol=12):
    # smallest mask containing the click; clicks within tol px of the edge still count
    for t in (0, tol):
        hits = [i for i, m in enumerate(masks)
                if (m[y, x] if t == 0 else m[max(0, y - t):y + t + 1, max(0, x - t):x + t + 1].any())]
        if hits:
            return min(hits, key=lambda i: masks[i].sum())
    return None


def covers_qr(mask, qr):
    poly = qr.get("poly")
    if poly is None or len(np.asarray(poly).reshape(-1, 2)) < 3:
        cx, cy = map(int, qr["center"])
        return bool(mask[cy, cx])
    qr_mask = np.zeros(mask.shape, np.uint8)
    cv2.fillPoly(qr_mask, [np.asarray(poly, np.int32).reshape(-1, 2)], 1)
    qr_mask = qr_mask.astype(bool)
    return (mask & qr_mask).sum() >= 0.8 * qr_mask.sum()


def evaluate_points(points, seg, res):
    """Assign every click one outcome; every mask without a click is a false positive."""
    masks, raw = res["masks"], seg["kept"]
    status = {}
    for g in res["groups"]:
        text = (g.get("qr") or {}).get("text") or "[none]"
        for o in g["items"]:
            status[o["id"]] = text
    for o in res["rejected"]:
        status[o["id"]] = "REJECTED"

    own = [owner(masks, x, y) for _, x, y in points]
    raw_own = [owner(raw, x, y) for _, x, y in points]
    n_in, raw_n_in = Counter(o for o in own if o is not None), Counter(o for o in raw_own if o is not None)

    outcomes = []
    for (anchor, x, y), o, ro in zip(points, own, raw_own):
        if o is None:
            out = "dropped_size" if owner(seg["dropped"], x, y) is not None else "missed"
        elif n_in[o] > 1:
            out = "merged_step" if (ro is not None and raw_n_in[ro] == 1) else "merged_sam"
        elif status.get(o) == "REJECTED":
            out = "rejected"
        elif status.get(o) == anchor:
            out = "ok"
        else:
            out = "wrong_group"
        outcomes.append((anchor, out))

    fps = Counter()
    for i, m in enumerate(masks):
        if i in n_in or i not in status:
            continue
        kind = "qr_carrier" if any(covers_qr(m, q) for q in seg["qrs"]) else "other"
        fps[kind + ("_rejected" if status[i] == "REJECTED" else "_counted")] += 1
    return outcomes, fps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="folder with images and the label CSV")
    ap.add_argument("--csv", default="labels.csv", help="label CSV inside --dir (default labels.csv)")
    ap.add_argument("--config", default="config_default", help="config module, e.g. config_conference")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a GroupingConfig field, repeatable")
    ap.add_argument("--prompts", default=",".join(DEFAULT_PROMPTS))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--barcode", action="store_true", help="also use barcodes as anchors (as the app checkbox)")
    ap.add_argument("--score-th", type=float, default=None,
                    help="SAM score threshold (default: the preset's sam_score_th, else 0.3)")
    ap.add_argument("--expected-qrs", action="store_true",
                    help="pass the CSV anchors to the QR decoder (as tuning.py and the tests do; the app does not)")
    ap.add_argument("--cache", help="cache folder (default <dir>/.eval_cache)")
    ap.add_argument("--memory", choices=["loo", "sequential"], default="loo",
                    help="assign_mode=memory: build it from all other images (loo) or only from the "
                         "images before, in file (= capture) order, like the app (sequential)")
    ap.add_argument("-v", "--verbose", action="store_true", help="per image details")
    args = ap.parse_args()
    args.prompts = tuple(p.strip() for p in args.prompts.split(",") if p.strip())

    data = Path(args.dir) if Path(args.dir).is_absolute() else Path.cwd() / args.dir
    cache_dir = Path(args.cache) if args.cache else data / ".eval_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    preset, config = load_config(args.config, args.set)

    expected = defaultdict(dict)
    for r in read_csv(data / args.csv):
        if (r.get("Amount") or "").strip():
            expected[r["Filename"].strip()][r["Anchor"].strip()] = int(float(r["Amount"]))
    points = defaultdict(list)
    if (data / "points.csv").exists():
        for r in read_csv(data / "points.csv"):
            points[r["Filename"].strip()].append((r["Anchor"].strip(), int(float(r["x"])), int(float(r["y"]))))

    n_img = n_exact = abs_err = signed_err = n_expected = 0
    per_anchor = defaultdict(lambda: [0, 0])  # anchor -> [expected, detected]
    outcomes, fps = Counter(), Counter()
    per_anchor_points = defaultdict(Counter)
    missing = []

    images = []
    for fn in sorted(expected):
        img_path = data / fn
        if not img_path.exists():
            missing.append(fn)
            continue
        bgr, rgb = load_image(str(img_path))
        exp_qrs = sorted(expected[fn]) if args.expected_qrs else None
        seg = cached_segmentation(img_path, bgr, rgb, args, preset, cache_dir, exp_qrs)
        images.append((fn, bgr.shape, seg, prepare_objects(bgr, seg["qrs"], seg["kept"], config)))

    memories = [None] * len(images)
    if config.assign_mode == "memory":
        # memory from the pipeline's own colour-clustering result of OTHER images (no labels used)
        first = dataclasses.replace(config, assign_mode="appearance")
        entries = [MaterialMemory.entries(assign_objects(shape, seg["qrs"], prep, first)["groups"], config)
                   for _, shape, seg, prep in images]
        for i in range(len(images)):
            mem = MaterialMemory()
            others = range(i) if args.memory == "sequential" else [j for j in range(len(images)) if j != i]
            for j in others:
                mem.add_entries(entries[j])
            memories[i] = mem

    for (fn, shape, seg, prep), mem in zip(images, memories):
        res = assign_objects(shape, seg["qrs"], prep, config, mem)

        got = Counter()
        for g in res["groups"]:
            got[(g.get("qr") or {}).get("text") or "[none]"] += len(g["items"])
        err = {a: got.get(a, 0) - n for a, n in expected[fn].items()}
        n_img += 1
        n_exact += all(e == 0 for e in err.values())
        abs_err += sum(abs(e) for e in err.values())
        signed_err += sum(err.values())
        n_expected += sum(expected[fn].values())
        for a, n in expected[fn].items():
            per_anchor[a][0] += n
            per_anchor[a][1] += got.get(a, 0)

        line = f"{fn} ({len(seg['qrs'])} codes): " + ", ".join(f"{a.split(';')[0]} {got.get(a, 0)}/{n}" for a, n in expected[fn].items())
        if points.get(fn):
            img_out, img_fp = evaluate_points(points[fn], seg, res)
            outcomes.update(o for _, o in img_out)
            fps.update(img_fp)
            for a, o in img_out:
                per_anchor_points[a][o] += 1
            line += f" | ok {sum(o == 'ok' for _, o in img_out)}/{len(img_out)}"
        if args.verbose:
            print(line)

    if missing:
        print(f"warning: {len(missing)} image(s) from the CSV not found, e.g. {missing[0]}")
    overrides = " ".join(args.set) or "-"
    print(f"\n== {n_img} images, {n_expected} objects | config {args.config} | overrides {overrides} ==")
    print(f"images with all counts exact: {n_exact}/{n_img}")
    print(f"count error: abs {abs_err} ({abs_err / max(1, n_expected):.1%} of objects), "
          f"signed {signed_err:+d} (negative = too few)")
    print("per material (detected / expected):")
    for a, (exp, det) in sorted(per_anchor.items()):
        print(f"  {a.split(';')[0]:40s} {det:4d} / {exp:4d}")

    if outcomes:
        n = sum(outcomes.values())
        counted_fp = fps["qr_carrier_counted"] + fps["other_counted"]
        print(f"\nobject level ({n} clicked objects):")
        for k in POINT_OUTCOMES:
            print(f"  {k:13s} {outcomes[k]:4d}  {outcomes[k] / n:6.1%}")
        print(f"  false positives: {dict(fps)}")
        print(f"  recall {outcomes['ok'] / n:.3f}, "
              f"precision {outcomes['ok'] / max(1, outcomes['ok'] + outcomes['wrong_group'] + counted_fp):.3f}")
        if args.verbose:
            print("per material (ok / clicked):")
            for a, c in sorted(per_anchor_points.items()):
                rest = ", ".join(f"{k} {v}" for k, v in c.items() if k != "ok")
                print(f"  {a.split(';')[0]:40s} {c['ok']:3d} / {sum(c.values()):3d}  {rest}")


if __name__ == "__main__":
    main()
