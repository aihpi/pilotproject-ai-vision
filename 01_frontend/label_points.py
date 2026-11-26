"""Click one point per object on dataset images, for object-level evaluation.

Expects a folder with images and a labels.csv (Filename, Anchor, Amount, ...), e.g. 05_captures/.
Start:  python 01_frontend/label_points.py --dir 05_captures   ->  http://127.0.0.1:7861
Points are stored next to labels.csv in points.csv (Filename, Anchor, x, y), pixel coordinates of the image.
"""
import argparse
import csv
from pathlib import Path

import cv2
import gradio as gr

PROJECT_ROOT = Path(__file__).resolve().parents[1]

COLORS = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180),
          (70, 240, 240), (240, 50, 230), (210, 245, 60), (128, 128, 0), (0, 128, 128)]

parser = argparse.ArgumentParser()
parser.add_argument("--dir", default="05_captures", help="folder with the images and labels.csv")
parser.add_argument("--port", type=int, default=7861)
args = parser.parse_args()

DATA_DIR = Path(args.dir) if Path(args.dir).is_absolute() else PROJECT_ROOT / args.dir
LABELS_CSV = DATA_DIR / "labels.csv"
POINTS_CSV = DATA_DIR / "points.csv"


def short_name(anchor):
    # "Name: Kugelschreiber; Materialnummer: 40010001" -> "Kugelschreiber"
    return anchor.split(";")[0].replace("Name:", "").strip() or anchor


def load_labels():
    labels = {}
    with open(LABELS_CSV, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            amount = (row.get("Amount") or "").strip()
            labels.setdefault(row["Filename"], []).append((row["Anchor"], int(float(amount)) if amount else None))
    return labels


def load_points():
    points = {}
    if POINTS_CSV.exists():
        with open(POINTS_CSV, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                points.setdefault(row["Filename"], []).append([row["Anchor"], int(row["x"]), int(row["y"])])
    return points


def save_points(points):
    with open(POINTS_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["Filename", "Anchor", "x", "y"])
        for filename in sorted(points):
            for anchor, x, y in points[filename]:
                writer.writerow([filename, anchor, x, y])


LABELS = load_labels()
FILES = sorted(f for f in LABELS if (DATA_DIR / f).exists())


def is_done(filename, points):
    pts = points.get(filename, [])
    return all(amount is not None and sum(p[0] == anchor for p in pts) == amount
               for anchor, amount in LABELS[filename])


def render(idx, points):
    filename = FILES[idx]
    anchors = [a for a, _ in LABELS[filename]]
    img = cv2.imread(str(DATA_DIR / filename))
    for n, (anchor, x, y) in enumerate(points.get(filename, []), 1):
        r, g, b = COLORS[anchors.index(anchor) % len(COLORS)] if anchor in anchors else (0, 0, 0)
        cv2.circle(img, (x, y), 16, (255, 255, 255), -1)
        cv2.circle(img, (x, y), 16, (b, g, r), 5)
        cv2.putText(img, str(n), (x - 9, y + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    lines = []
    for i, (anchor, amount) in enumerate(LABELS[filename]):
        clicks = sum(p[0] == anchor for p in points.get(filename, []))
        mark = "✅" if amount is not None and clicks == amount else "❌"
        r, g, b = COLORS[i % len(COLORS)]
        lines.append(f"<span style='color:rgb({r},{g},{b})'>●</span> **{short_name(anchor)}**: "
                     f"{clicks} geklickt / Amount {amount if amount is not None else '–'} {mark}")
    done = sum(is_done(f, points) for f in FILES)
    header = f"### Bild {idx + 1} / {len(FILES)} — `{filename}`  ·  fertig: {done} / {len(FILES)}"
    choices = [short_name(a) for a in anchors]
    return (cv2.cvtColor(img, cv2.COLOR_BGR2RGB), header, "\n\n".join(lines),
            gr.update(choices=choices, value=choices[0] if choices else None))


def anchor_for(idx, choice):
    return next((a for a, _ in LABELS[FILES[idx]] if short_name(a) == choice), None)


def on_click(idx, choice, points, evt: gr.SelectData):
    anchor = anchor_for(idx, choice)
    if anchor is not None:
        x, y = evt.index
        points.setdefault(FILES[idx], []).append([anchor, int(x), int(y)])
        save_points(points)
    img, header, status, _ = render(idx, points)
    return img, header, status, points


def undo(idx, points):
    if points.get(FILES[idx]):
        points[FILES[idx]].pop()
        save_points(points)
    img, header, status, _ = render(idx, points)
    return img, header, status, points


def go(idx, step, points):
    idx = max(0, min(len(FILES) - 1, idx + step))
    return (idx, *render(idx, points))


def next_open(idx, points):
    for k in range(1, len(FILES) + 1):
        j = (idx + k) % len(FILES)
        if not is_done(FILES[j], points):
            return (j, *render(j, points))
    return (idx, *render(idx, points))


with gr.Blocks(title="Objekte anklicken") as demo:
    idx = gr.State(0)
    points = gr.State(load_points())

    header = gr.Markdown()
    gr.Markdown("Material wählen, dann **jedes zu zählende Objekt einmal anklicken**. "
                "Den Träger des QR-Codes nicht anklicken, wenn er nicht mitgezählt wird. "
                "Jeder Klick wird sofort gespeichert.")
    with gr.Row():
        with gr.Column(scale=4):
            image = gr.Image(interactive=False, show_label=False)
        with gr.Column(scale=1, min_width=260):
            material = gr.Radio(label="Material", choices=[])
            status = gr.Markdown()
            undo_btn = gr.Button("↶ Letzten Punkt löschen")
            with gr.Row():
                prev_btn = gr.Button("← Zurück")
                next_btn = gr.Button("Weiter →")
            open_btn = gr.Button("Nächstes unfertiges Bild ⏭")

    outputs = [idx, image, header, status, material]
    demo.load(lambda p: (0, *render(0, p)), [points], outputs)
    image.select(on_click, [idx, material, points], [image, header, status, points])
    undo_btn.click(undo, [idx, points], [image, header, status, points])
    prev_btn.click(lambda i, p: go(i, -1, p), [idx, points], outputs)
    next_btn.click(lambda i, p: go(i, 1, p), [idx, points], outputs)
    open_btn.click(next_open, [idx, points], outputs)


if __name__ == "__main__":
    demo.launch(server_port=args.port)
