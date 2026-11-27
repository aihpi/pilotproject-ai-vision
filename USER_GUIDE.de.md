# Benutzerhandbuch

[English](USER_GUIDE.md) | [Deutsch](USER_GUIDE.de.md)

Wie du das Inventory Detection Tool im Alltag bedienst: welcher Einstiegspunkt für welche Aufgabe, wie du es auf deine eigenen Daten richtest, wie du Ergebnisse ansiehst und speicherst, und wie du Parameter an deine Bilder anpasst. Für die Installation siehe [README.de.md](README.de.md).

## 1. Übersicht — welches Tool für welchen Zweck?

| Tool | Wann benutzen | Modus |
|---|---|---|
| **`app.py`** (Gradio) | Du willst ein Bild interaktiv inspizieren und Parameter live verändern | Interaktiv, einzelnes Bild |
| **`run_inventory_demo.py`** | Du willst einen Ordner Bilder verarbeiten und die Ergebnisse im Browser durchklicken | Batch, mit Live-Viewer |
| **`inventory.py`** | Du willst die Pipeline aus eigenem Python-Code aufrufen | Bibliotheks-Funktion |
| **`tuning.py`** | Die Default-Parameter passen nicht zu deinen Daten — bessere automatisch finden | Offline-Optimierung |

Alle vier teilen sich dieselbe Pipeline (QR-Erkennung → Segmentierung → Gruppierung → Inventur-Abgleich) und dieselben Konfigurationsparameter.

## 2. Voraussetzungen (kurzer Check)

Vor jedem Lauf muss Folgendes bereits eingerichtet sein — Details in der [README.de.md](README.de.md):

- Aktives Virtual Environment mit allen Requirements installiert
- `04_models/wechat_qr/` enthält die vier WeChat-QR-Modelldateien
- Hugging-Face-Konto mit Zugriff auf `facebook/sam3`, eingeloggt via `hf auth login` (nur beim allerersten SAM3-Laden nötig — danach ist das Modell lokal gecached)

## 3. `app.py` — Interaktiver Web-Modus

Erkundung eines einzelnen Bildes mit Live-Parameter-Anpassung. Am besten für „was wäre, wenn ich X drehe?".

### Starten

```bash
python 01_frontend/app.py
```

Die Konsole gibt eine lokale URL aus (z. B. `http://127.0.0.1:7860`). Im Browser öffnen.

### UI-Durchgang

- **Linke Spalte**: Bild hochladen, optional eine Referenz-CSV mit Mapping ihrer Spalten auf *Datei / Anker / Anzahl / Name*, dann ein **Prompt** eingeben (was SAM3 suchen soll, z. B. `"object"`, `"machine parts"`)
- **Mitte / rechts**: Akkordeons mit Slidern und Schaltern — Segmentierungs-Größenlimits, harte / weiche Gruppierungs­kriterien, Filterregeln
- **Run**-Button unten — produziert ein annotiertes Bild plus Per-Anker-Ergebniskarten rechts

### Was die wichtigsten Bedienelemente tun

| Bedienelement | Wirkung |
|---|---|
| **Prompt** | Der Text, der SAM3 übergeben wird. Generische Begriffe (`"object"`) sind robust; spezifische (`"nail"`) schneiden oft schlechter ab |
| **Min / max object size** | Verwirft Masken, die kleiner / größer als dieser Anteil der Bildfläche sind |
| **Size tolerance / shape tolerance** | Wie strikt ein Objekt mit der dominanten Größe / Form seiner Gruppe übereinstimmen muss |
| **QR-proximity influence** | Wie stark die Entfernung zum QR-Anker ein Objekt in eine Gruppe zieht |
| **Filtering toggles** | Schalten die visuellen Outlier-Filter ein/aus (Größe, Form, Textur, Farbe, Reflexionen) |

### Ergebnis lesen

- Das **annotierte Bild** zeigt jedes Objekt farbcodiert nach Gruppe, plus ein Banner mit dem Gesamtstatus
- Die **Ergebniskarten** listen jeden Anker mit `Expected`, `Detected`, Status (`OK` / `FAILED`) und einem Zuverlässigkeits-Score pro Gruppe
- Der **Reliability-Score** ist ein Vertrauenswert zwischen 0 und 1; unter 0.5 sollte das Ergebnis manuell geprüft werden

## 4. `run_inventory_demo.py` — Batch-Modus

Viele Bilder auf einmal verarbeiten und die Ergebnisse in einem browserbasierten Viewer durchklicken, der sich automatisch aktualisiert.

### Standard-Aufruf

```bash
python 02_backend/src/run_inventory_demo.py \
    --csv pfad/zur/deiner.csv \
    --img-dir pfad/zu/bildern
```

Der Browser öffnet sich automatisch unter `http://127.0.0.1:7861`, sobald das erste Bild verarbeitet wurde. Jedes fertige Bild erscheint innerhalb von ~1 Sekunde in der Liste; wähle eines im Dropdown links aus, um die Detail-Ansicht zu sehen.

### CLI-Flags

| Flag | Default | Zweck |
|---|---|---|
| `--csv` | Pflicht | Ground-Truth-CSV mit Soll-Zahlen |
| `--img-dir` | Pflicht | Ordner mit den zu verarbeitenden Bildern |
| `--file-col` | `Filename` | CSV-Spalte mit Dateinamen |
| `--qr-col` | `Anchor` | CSV-Spalte mit QR-/Anker-Text |
| `--amount-col` | `Amount` | CSV-Spalte mit erwarteter Objektzahl |
| `--name-col` | `Object Name` | CSV-Spalte mit Objektname (in den Ergebniskarten angezeigt) |
| `--output-dir` | `03_tests/outputs/inventory_demo/` | Wo annotierte Bilder gespeichert werden |
| `--no-save` | aus | Annotierte Bilder nicht auf Disk schreiben |
| `--no-viewer` | aus | Nur als Batch laufen, kein Browser |
| `--limit N` | unbegrenzt | Nur die ersten N Bilder verarbeiten (nützlich für Smoke-Tests) |
| `--server-port` | `7861` | Port für den Viewer (ändern, wenn 7861 belegt) |
| `--device` | `cpu` | `cpu`, `cuda` oder `mps` (Apple Silicon) |

### Wo Ergebnisse landen

Standardmäßig schreibt das Skript nach:

```
03_tests/outputs/inventory_demo/
├── success/    # Annotierte Bilder, bei denen Soll = Ist
└── failed/     # Annotierte Bilder für alle anderen Fälle
```

Die Zuordnung in „erfolgreich/fehlgeschlagen" folgt demselben Status wie im Live-Viewer (`success`, `qr_not_detected`, `qr_group_missing`, `wrong_object_count`, `no_expected_data`). Der Viewer zeigt zusätzlich eine „Possible Failure Reasons"-Karte mit konkreten Diagnosen für jeden Nicht-Erfolg.

## 5. `inventory.py` — Programmatische Nutzung

Wenn du die Pipeline aus eigenen Skripten aufrufen willst (z. B. in einen größeren Workflow integrieren), nutze die Funktion `check_inventory()` direkt.

### Minimal-Beispiel

```python
import sys
sys.path.insert(0, "02_backend/src")
from inventory import check_inventory

result, annotated_image = check_inventory(
    image_path="pfad/zum/bild.jpg",
    csv_path="pfad/zur/ground_truth.csv",
    file_col="Filename",
    qr_col="Anchor",
    object_count_col="Amount",
    name_col="Object Name",
    device="mps",                  # oder "cuda" / "cpu"
    save_image_to="out.png",       # optional — schreibt annotiertes Bild
    show=False,                    # auf True setzen, um in den Live-Viewer zu pushen
)
print(result.to_json(indent=2))
```

### Rückgabewert

`check_inventory()` gibt ein Tupel `(InventoryResult, np.ndarray)` zurück:

- `InventoryResult` — Dataclass mit `status`, `ok`, `per_anchor` (Dict aus `AnchorResult`), `message`, `image_name`, `trust_score`, `failure_reasons`, optional `total_detected` / `total_expected`. `result.to_json(indent=2)` liefert einen JSON-Dump.
- `np.ndarray` — annotiertes Bild im BGR-Format (OpenCV-Konvention). Mit `cv2.imwrite(pfad, bild)` speichern, falls du `save_image_to` nicht übergeben hast.

## 6. `tuning.py` — Hyperparameter-Tuning

Verwenden, wenn die Default-Konfiguration zu viele falsche Zählungen produziert. Das Skript stellt einige `GroupingConfig`-Parameter mit Optuna (TPE-Sampler) gegen gelabelte Bilder ein und schreibt sie als importierbare Python-Datei. Es nutzt genau den Codeweg der App und teilt den Cache mit `evaluate.py` (unten).

### Standard-Aufruf

```bash
python 02_backend/src/tuning.py --dir pfad/zu/bildern --config config_default --trials 80
```

Der Ordner braucht die Bilder und eine `labels.csv` (Spalten `Filename`, `Anchor` = QR-Text, `Amount`); anderer Name über `--csv`. Liegt daneben eine `points.csv` (`Filename`, `Anchor`, `x`, `y`; ein Klick pro zählbarem Objekt), zählt der Loss falsch erkannte Objekte statt Mengendifferenzen — „richtige Anzahl, falsche Objekte“ wird so nicht belohnt.

### Kreuzvalidierung

Standardmäßig werden die Bilder in 5 Teilmengen geteilt. Für jede wird auf den anderen getuned und auf den zurückgehaltenen Bildern gegen die Basis-Config bewertet. Am Ende steht „better on every held-out fold“ oder eine Warnung — die Werte nur im ersten Fall übernehmen. Zum Schluss wird auf allen Bildern getuned.

### Drei Modi

| Modus | Parameter | Wann verwenden |
|---|---|---|
| **`--mode minimal`** (Default) | 3 — `axis_gate`, `matchshape_gate`, `color_weight` | Empfohlen; wenige Parameter, wenig Gefahr, sich an einen Datensatz anzupassen |
| **`--mode web`** | minimal + Kostengewichte und die fünf Ein/Aus-Schalter der App | Viele, unterschiedliche Bilder |
| **`--mode full`** | web + interne Schwellen | Nur mit vielen, unterschiedlichen Bildern |

Faustregel: mindestens **10–20 Trials pro Parameter**. Ein Lauf mit 80 Trials und 5 Teilmengen dauert bei 57 Bildern auf der CPU etwa 30 Minuten (nach dem ersten, langsameren SAM-Durchlauf).

### Nützliche Flags

| Flag | Default | Zweck |
|---|---|---|
| `--config` | `config_default` | Basis-Preset; getunte Werte werden relativ dazu geschrieben |
| `--set KEY=VALUE` | – | Basis-Feld überschreiben, z. B. `--set qr_carrier_counts=False` |
| `--folds` | `5` | Teilmengen der Kreuzvalidierung (`0` = aus) |
| `--trials` | `80` | Trials pro Tuning-Lauf |
| `--barcode` | aus | Auch Barcodes als Anker nutzen |
| `--cache` | `<dir>/.eval_cache` | Cache-Ordner für QR- und SAM-Ergebnisse |
| `--out` | `02_backend/src/config_tuned.py` | Ausgabedatei |

### Messen ohne Tuning: `evaluate.py`

```bash
python 02_backend/src/evaluate.py --dir pfad/zu/bildern --config config_default
python 02_backend/src/evaluate.py --dir pfad/zu/bildern --set qr_carrier_counts=False -v
```

Gibt nur Kennzahlen aus (exakte Bilder, Zählfehler, pro Material; mit `points.csv` auch gefunden / verworfen / zusammengelegt / falsche Gruppe / Fehlerkennungen). Die Bilder bleiben in ihrem Ordner; geschrieben wird nur der Cache (umlenkbar mit `--cache`).

### Output

- `02_backend/src/config_tuned.py` — Basis-Preset plus jeder davon abweichende Wert, mit Loss und Urteil der Kreuzvalidierung im Docstring; wird bei jedem Lauf überschrieben

### Wie man die getunte Konfiguration nutzt

Nach dem Tuning den aktiven Preset in der Datei umstellen, die ihn lädt:

- `02_backend/src/inventory.py` — `import config_web as preset` → `import config_tuned as preset`
- `03_tests/test_segment_objects.py` — `import config_default as preset` → `import config_tuned as preset`
- `01_frontend/app.py` — gleiche Zeile (`import config_default as preset`)

Tool neu starten — die in der UI angezeigten / vom Batch genutzten Defaults sind jetzt die getunten.

## 7. Mit Konfigurationen arbeiten

Drei Preset-Dateien liegen in `02_backend/src/`:

| Preset | Verwendungszweck |
|---|---|
| `config_default.py` | Alle `GroupingConfig`-Defaults, von der Testsuite genutzt |
| `config_web.py` | Auf die interaktive Web-App abgestimmt — Gates und Reject-Filter für typische Inventur-Aufnahmen |
| `config_tuned.py` | Auto-generiert von `tuning.py` — die besten Parameter, die auf deiner Ground-Truth-CSV gefunden wurden |

Um zwischen ihnen zu wechseln, die Import-Zeile in der Datei ändern, die den Preset lädt:

```python
import config_default as preset    # Original
import config_web as preset        # für die Web-UI
import config_tuned as preset      # nach einem Tuning-Lauf
```

Um einen eigenen Preset zu erstellen, eine der vorhandenen Dateien kopieren (z. B. `cp config_web.py config_mine.py`), die Werte ändern und via `import config_mine as preset` importieren.

### Wichtige Parameter im Überblick

| Parameter | Was er steuert | Effekt bei größerem Wert |
|---|---|---|
| `alpha` | Gewicht der QR-Anker-Nähe in der Gruppierung | Stärkere Anziehung zum nächsten Anker |
| `beta` | Gewicht der Formähnlichkeit in der Gruppierung | Stärkere Bevorzugung formähnlicher Nachbarn |
| `gamma` | Gewicht der Größenähnlichkeit in der Gruppierung | Stärkere Bevorzugung größenähnlicher Nachbarn |
| `neighbor_weight` | Bonus für sich berührende Objekte | Berührende Objekte landen eher in derselben Gruppe |
| `axis_gate` | Größenabweichungs-Schwelle für das strikte Gate | Mehr Größenvariation in der Gruppe erlaubt |
| `matchshape_gate` | Form-Abweichungs-Schwelle | Mehr Formvariation erlaubt |
| `reject_margin` | Globaler Multiplikator beim Final-Reject | Toleranter beim Final-Reject |
| `min_area_frac` / `max_area_frac` | Verwirft Masken außerhalb dieses Größenbereichs (Anteil Bildfläche) | Größerer Bereich → mehr Masken überleben |
| `enable_size_gate` / `enable_matchshape_gate` | Größen-/Form-Gate ein/aus | Bei „aus" keine Größen-/Form-Filterung |
| `enable_final_reject`, `use_texture_reject`, `use_highlight_reject` | Visuelle Outlier-Rejection ein/aus | Bei allen „aus" wird jedes zugewiesene Objekt behalten |

## 8. Datei- und Ausgabepfade

Alles, was das Tool liest oder schreibt, liegt innerhalb des Repositories oder im Home-Cache.

| Was | Wo |
|---|---|
| Eingabe-Bilder | Wo du `--img-dir` hinzeigen lässt |
| Ground-Truth-CSV | Wo du `--csv` hinzeigen lässt |
| WeChat-QR-Modelle | `04_models/wechat_qr/` (gitignored — du stellst sie bereit) |
| SAM3-Modell-Cache | `~/.cache/huggingface/hub/models--facebook--sam3/` |
| Tuning-Cache (SAM/QR-Vorberechnungen) | `02_backend/test_data/.tuning_cache/` |
| Tuning-Ergebnis-JSON | `03_tests/outputs/tuning_results.json` |
| Auto-generierte getunte Config | `02_backend/src/config_tuned.py` |
| Demo-annotierte-Ausgaben | `03_tests/outputs/inventory_demo/{success,failed}/` |
| Test-Suite-Ausgaben | `03_tests/outputs/inventory_summary.{json,txt}`, `failed_inventory_cases.json`, `inventory_success/`, `inventory_failed/` |

## 9. Häufige Anpassungen

### Andere CSV-Spaltennamen

Alle Skripte akzeptieren `--file-col`, `--qr-col`, `--amount-col` (und `--name-col` für die Demo). Die Default-Werte sind `Filename`, `Anchor`, `Amount`, `Object Name`.

### Andere SAM3-Prompts

`_DEFAULT_PROMPTS` am Anfang von `02_backend/src/inventory.py` editieren:

```python
_DEFAULT_PROMPTS = ("object",)   # robuster Default für unbekannten Inhalt
```

Oder bei `tuning.py` `--prompts "object,item,part"` mitgeben. Generische Begriffe bevorzugen — SAM3 lokalisiert sie zuverlässiger als domänenspezifisches Vokabular.

### Anderer Bild-Crop

`DEFAULT_CROP` in `02_backend/src/config.py` definiert das Rechteck, das SAM3 sieht, als Anteile von Breite/Höhe (`[links, oben, rechts, unten]`). Der aktuelle Default `[0.001, 0.01, 1.0, 1.0]` nutzt nahezu das volle Bild. Wenn deine Bilder einen festen Rahmen haben, den du ignorieren willst, etwas wie `[0.05, 0.1, 0.95, 0.95]` verwenden.

### Strengere oder lockerere Rejection

In deiner aktiven Config (`config_web.py`, `config_tuned.py` oder eigene):

- **Weniger** Rejections (mehr Objekte behalten): `axis_gate`, `matchshape_gate`, `reject_margin` und `touch_size_relax` erhöhen
- **Strengere** Rejection (mehr Outlier verwerfen): dieselben Werte verringern
- Rejection ganz **deaktivieren**: `enable_final_reject = False`

### Device pro Lauf wechseln

Alle Einstiegspunkte akzeptieren `--device cpu | cuda | mps`. CUDA braucht eine NVIDIA-GPU mit dem passenden PyTorch-Wheel (siehe [README.de.md](README.de.md#gpu-beschleunigung)). MPS ist Apple Silicon.
