# AI-Vision — Architektur und Funktionsweise

[English](ARCHITECTURE.md) | [Deutsch](ARCHITECTURE.de.md)

Diese Datei beschreibt, **was** das Tool tut, **wie** die Pipeline intern arbeitet,
**welche Stellen** für externe Nutzer austauschbar sind, und **wo seine Grenzen**
liegen. Sie ist als Einstieg für Personen gedacht, die das Tool verstehen oder
für eigene Anwendungsfälle anpassen wollen — ohne den Code Zeile für Zeile lesen
zu müssen.

---

## 1. Was tut das Tool?

Das Tool nimmt **ein Bild** und **eine CSV mit Soll-Zählungen** entgegen, findet
im Bild **Anker** (z. B. QR-Codes oder Barcodes), segmentiert die einzelnen
Objekte, ordnet jedes Objekt dem nächstpassenden Anker zu und prüft die
gefundene Anzahl gegen die CSV. Das Ergebnis ist ein annotiertes Bild plus eine
Statusaussage pro Anker (Anzahl korrekt / falsch / Anker nicht erkannt).

Zielanwendung ist halb­automatisierte Inventur: pro Marker sollen `n` Objekte
liegen — das Tool sagt, ob das stimmt.

---

## 2. Anker-Konzept

Ein **Anker** ist ein eindeutig identifizierbarer Marker im Bild, der eine
Objektgruppe definiert. Aktuell werden zwei Anker-Typen unterstützt:

- **QR-Codes** (Standard, [qr_detect.py](02_backend/src/qr_detect.py))
- **Barcodes** (optional, standardmäßig deaktiviert,
  [barcode_detect.py](02_backend/src/barcode_detect.py))

Im weiteren Text wird durchgängig der Begriff *Anker* verwendet. QR-Codes sind
nur **ein Beispiel** für eine Anker-Implementierung — denkbar wären auch
AprilTags, ArUco-Marker oder andere identifizierbare Marker. Was der Anker
liefert, ist immer dasselbe: eine Position im Bild und einen identifizierenden
Text, der mit der CSV abgeglichen wird.

Wenn das Tool keinen Anker findet, geht es in einen Sonderfall — siehe
Abschnitt 6.

---

## 3. Pipeline im Überblick

```
Bild + CSV ─► Anker-Erkennung (QR/Barcode)
           ─► Bild-Crop auf Inventur-Bereich
           ─► SAM3 Text-Prompt-Segmentierung ─► Masken
           ─► Hard-Merge stark überlappender Masken
           ─► Masken → Objekte mit Features
           ─► Zuordnung Objekte → Anker-Gruppen (iterativ)
           ─► Outlier-Reject pro Gruppe
           ─► Trust-Score + Debug-Bild
           ─► Vergleich gegen CSV-Soll
```

Hauptfunktion: `process_image()` in [pipeline.py](02_backend/src/pipeline.py).

---

## 4. Features pro Objekt

Aus jeder segmentierten Maske wird ein Objekt-Dictionary mit mehreren
Feature-Gruppen erzeugt ([features/](02_backend/src/features/)). Diese
Features sind die Grundlage für Gruppierung und Outlier-Erkennung.

### Geometrie ([core.py](02_backend/src/features/core.py))
- **Bbox** — umschließendes Rechteck der Maske
- **Centroid** — Schwerpunkt (Mittelwert der Maskenpixel)
- **Area** — Anzahl Pixel in der Maske
- **Aspect Ratio** — Breite/Höhe der Bbox

### Größe ([size.py](02_backend/src/features/size.py))
PCA über die Maskenpixel liefert Haupt- und Nebenachse. Beide werden zusammen
mit der Fläche **log-skaliert** abgespeichert.

- Vorteil: rotationsinvariant in der Bildebene und über mehrere
  Größenordnungen vergleichbar.
- Verwendung: Größen-Cost-Term im Grouping (`gamma`) und Größen-Outlier-Reject
  (`axis_gate`, `reject_margin`).

### Form ([shape.py](02_backend/src/features/shape.py))
Aus der größten Kontur der Maske werden zehn Form-Deskriptoren berechnet:
- **Solidity** = Fläche / Konvex-Hülle (Maß für Konkavität)
- **Extent** = Fläche / Bbox-Fläche (Maß für Bbox-Ausfüllung)
- **Circularity** = `4π · Fläche / Umfang²` (Maß für Rundheit)
- **7 log-Hu-Moments** — translations-, rotations- und skalierungs­invariante
  Form-Beschreibung

Verwendung: Form-Cost-Term im Grouping (`beta`) und Form-Outlier-Reject
(`matchshape_gate`).

### Farbe ([color.py](02_backend/src/features/color.py))
Mittelwert und Standardabweichung der Maskenpixel im **LAB-Farbraum**.

- Warum LAB statt BGR/RGB: in LAB ist die Helligkeit (L) sauber von den beiden
  Farb­kanälen (a, b) getrennt. Lichtschwankungen wirken sich primär auf L
  aus, nicht auf den Farbton.
- Verwendung: Color-Outlier-Reject im Grouping (z-Score gegen Gruppen-Median).

### Textur ([texture.py](02_backend/src/features/texture.py))
- **Gray Mean / Std** — Helligkeit und Helligkeits­streuung der Maskenpixel
- **Laplacian Variance** — Varianz des Laplace-Filters auf der Maske; misst,
  wie strukturiert/scharf die Oberfläche ist (glatt ≈ klein, rau/bedruckt ≈ groß)

Verwendung: Texture-Outlier-Reject (`texture_reject_th`).

### Highlight-Flag ([flags.py](02_backend/src/features/flags.py))
Bool: liegt der Anteil sehr heller Pixel über einer Schwelle? Gedacht als
einfacher Reflexions-/Glanzlicht-Indikator.

Verwendung: Highlight-Outlier-Reject (Mehrheits­vergleich innerhalb der Gruppe).

---

## 5. Grouping-Logik

Implementierung: [grouping/](02_backend/src/grouping/). Eingang sind die
Objekte (mit Features) und die Anker. Ablauf:

### 5.1 Anker-Auswahl pro Anker
Quelle: [state.py:_select_anchors](02_backend/src/grouping/state.py#L116)

Pro Anker wird ein **Anker-Repräsentant** bestimmt — das Objekt, das die
Gruppe initial repräsentiert:

1. Liegt **genau ein** Objekt an der Anker-Position → das ist der
   Repräsentant.
2. Liegen **mehrere** Objekte dort → das räumlich nächste / größte gewinnt.
3. Liegt **keines** dort → das räumlich nächstliegende Objekt im Bild.

Standardmäßig (`enforce_unique_anchor=True`) darf jedes Objekt nur einen Anker
repräsentieren — ist es schon vergeben, wird es übersprungen.

### 5.2 Initial-Zuordnung
Jedes Objekt wird seinem nächstliegenden Anker zugewiesen (Distance-Transform
auf den Masken).

### 5.3 Overlap-Komponenten
Quelle: [graph.py](02_backend/src/grouping/graph.py)

Objekte, die sich **berühren oder überlappen**, werden zu einer Komponente
verschmolzen. Diese Komponente wandert in der späteren Iteration **gemeinsam**
zwischen Gruppen — zusammenhängende Strukturen bleiben also erhalten.

### 5.4 Iterative Verfeinerung
Quelle: [assignment.py:_refine_assignments](02_backend/src/grouping/assignment.py#L7)

Pro Iteration wird jede Komponente derjenigen Gruppe zugewiesen, die die
niedrigsten Kosten erzeugt:

```
cost = α · Anker-Distanz
     + β · Form-Abweichung vom Gruppen-Prototyp
     + γ · Größen-Abweichung vom Gruppen-Prototyp
     − neighbor_weight · Bonus_für_berührende_Nachbarn_in_gleicher_Gruppe
```

Anschließend werden die Prototypen jeder Gruppe (Median oder Mean der aktuell
zugeordneten Objekte) neu berechnet. Abbruch entweder, wenn nichts mehr
wechselt (`early_stop`) oder die maximale Iterations­zahl `iters` erreicht
ist.

### 5.5 Gates während der Zuordnung
Bevor ein Objekt einer Gruppe überhaupt zugewiesen wird, müssen es zwei harte
Gates passieren — sofern aktiv:

- **`axis_gate`** — Größen-Abweichung vom Gruppen-Prototyp darf eine Schwelle
  nicht überschreiten
- **`matchshape_gate`** — Form-Distanz zum Gruppen-Median darf eine Schwelle
  nicht überschreiten. Die Distanz ist 1 − IoU der beiden Silhouetten, nachdem
  sie an ihrer Hauptachse ausgerichtet und auf gleiche Fläche skaliert wurden
  (bestes Ergebnis über Spiegelungen und Drehungen). Sie liegt in [0, 1] und ist
  unabhängig von Lage, Drehung und Größe. Sie ersetzt OpenCV `matchShapes`,
  dessen Werte unbeschränkt waren.

Sind die Gates deaktiviert, darf jedes Objekt jeder Gruppe beitreten —
Filterung passiert dann nur noch im Reject.

### 5.6 Outlier-Reject am Ende
Quelle: [rejection.py](02_backend/src/grouping/rejection.py)

Nach der finalen Zuordnung wird jedes Objekt gegen den Rest seiner Gruppe
geprüft:

- **`shape_bad`** / **`size_bad`** — Form/Größe weichen über
  `gate · reject_margin` ab
- **`color_bad`** — z-Score auf LAB-Median der Gruppe > `color_reject_th`
- **`texture_bad`** — z-Score auf Laplacian-Varianz > `texture_reject_th`
- **`highlight_bad`** — Highlight-Status passt nicht zur Gruppen­mehrheit

Verworfen wird, wenn:

```
(shape_bad ODER size_bad) UND (color_bad ODER texture_bad ODER highlight_bad)
ODER
size_bad allein über harte Schwelle
```

**Schutzregel:** Berührt das Objekt seine Gruppen­mitglieder stark
(`strong_touch`), wird **nichts** verworfen — Touch schlägt jedes Indiz, weil
zusammenhängende Strukturen (z. B. ein langes Bauteil über mehrere Masken)
nicht künstlich zerlegt werden sollen.

Statistik-basierte Rejects (Color, Texture, Highlight) springen erst ab
`min_group_size_stats=3` Mitgliedern an. Bei Gruppen mit 1–2 Objekten ist nur
Größen-/Form-Filterung aktiv.

### 5.7 Trust-Score pro Gruppe
Quelle: [pipeline.py:_group_trust](02_backend/src/pipeline.py#L51)

Kombiniert die mittlere Touch-Stärke der Gruppen­mitglieder mit der
Größen­streuung — je homogener und kompakter die Gruppe, desto höher der
Score. Der Wert dient zur Sortierung/Inspektion, ist aber keine kalibrierte
Wahrscheinlichkeit (siehe Limitationen).

---

## 6. Sonderfall: kein Anker erkannt

Quelle: [grouping/core.py:33-37](02_backend/src/grouping/core.py#L33-L37)

Wenn im Bild **kein Anker** decodiert werden kann, verhält sich die Pipeline
so:

- Alle segmentierten Objekte landen in **einer einzigen anonymen Gruppe**
  (`qr=None`).
- Es findet **kein Reject** statt — Größen-/Form-/Farb-/Textur-Outlier werden
  nicht entfernt.
- Es findet **kein Soll-Vergleich** statt — der Trust-Score ist standardmäßig 1.0.
- Die Inventur-Funktion bewertet diesen Fall als Fehler (`status =
  qr_not_detected`), weil ohne Anker keine Soll-Vergleichsbasis existiert.

Das Tool kann auch in diesem Fall ein annotiertes Bild liefern (alle Objekte
mit Bbox), aber **keine Aussage** der Form „X Stück zu Marker Y".

---

## 7. Was extern austauschbar/anpassbar ist

Alle Stellen, an denen externe Nutzer das Tool an ihren Anwendungsfall
anpassen können, befinden sich in einer Handvoll von Config-Klassen und
Preset-Dateien.

### Anker-Konfiguration
[config.py](02_backend/src/config.py) — `QrConfig`, `BarcodeConfig`

- Detektor (`wechat` / `zxing`)
- Pfade zu den WeChat-Modell­dateien
- Preprocessing-Flag, Strict-Modus
- Barcode an/aus, Größen­filter, Decode-Versuche (Skalen, Winkel)

### Grouping-Verhalten
[config.py:GroupingConfig](02_backend/src/config.py#L5)

| Kategorie | Parameter | Wirkung |
|---|---|---|
| **Cost-Gewichte** | `alpha`, `beta`, `gamma`, `neighbor_weight` | Gewichtung von Anker-Nähe, Form, Größe und Touch-Bonus bei der Zuordnung |
| **Gates** (während Zuordnung) | `axis_gate`, `matchshape_gate`, `enable_size_gate`, `enable_matchshape_gate` | Wie streng beim Eintritt in eine Gruppe gefiltert wird |
| **Reject** (nach Zuordnung) | `enable_final_reject`, `reject_margin`, `texture_reject_th`, `color_reject_th`, `color_texture_reject_th`, `use_highlight_reject`, `color_weight` | Welche Outlier-Kriterien aktiv sind und wie streng |
| **Iteration** | `iters`, `early_stop`, `use_adaptive_gamma` | Konvergenz-Verhalten |
| **Anker-Verhalten** | `keep_anchor`, `enforce_unique_anchor`, `rad_mul` | Wie Anker behandelt und wie weit ihre Reichweite ist |

### Presets
- [config_default.py](02_backend/src/config_default.py) — Pipeline-Standard mit
  allen Rejects aktiv, `beta=1.5`. Wird in den Tests verwendet.
- [config_web.py](02_backend/src/config_web.py) — auf die Webtool-Schieber
  abgestimmte Vorlage: typische Reject-Konfiguration und `beta=2.0`. Wird auch
  von [inventory.py](02_backend/src/inventory.py) als Default-Preset geladen.
- [config_tuned.py](02_backend/src/config_tuned.py) — wird **automatisch** von
  [tuning.py](02_backend/src/tuning.py) erzeugt und enthält die beste, gegen
  eine Ground-Truth-CSV optimierte Parameterkombination. Bei jedem Tuning-Lauf
  überschrieben.

> **Hinweis:** Der echte Pipeline-Default für `beta` ist 1.5. Das Webtool-Radio
> rundet die Anzeige auf 2.0 — das ist ein UI-Detail, kein Pipeline-Defaultwert.

### Segmentierungs-Prompts
[segmentation.py](02_backend/src/segmentation.py) — die Textprompts an SAM3
steuern, **was** überhaupt gefunden wird. Der Standard ist breit gefasst
(`"foreground object"`, `"item"`, `"thing"`); für engere Domänen können hier
spezifische Begriffe gesetzt werden („machine parts", „bottles", …).

### Größen­filter
- `min_area_frac` — Masken kleiner als dieser Anteil der Bildfläche werden
  vor dem Grouping verworfen
- `max_area_frac` — Masken größer als dieser Anteil werden ebenfalls verworfen

### Crop-Bereich
[config.py:DEFAULT_CROP](02_backend/src/config.py#L97) — definiert den
ausgewerteten Bildbereich (relative Koordinaten). Anpassen, wenn der
Inventur-Bereich nicht zentral im Bild liegt.

---

## 8. Benutzung — Webtool

[01_frontend/app.py](01_frontend/app.py) ist eine Gradio-App, die `process_image()`
interaktiv ausführt:

1. Bild hochladen, optional CSV mit Soll-Zählungen
2. Spalten der CSV mappen (Datei, Anker-Text, Objekt-Anzahl)
3. Wichtige Config-Regler bedienen (Größen-/Form-Toleranzen, Reject-Schalter,
   Anker-Einfluss usw.)
4. Pipeline laufen lassen — annotiertes Output-Bild plus Inventur-Zusammenfassung
   werden angezeigt

Start:
```bash
python 01_frontend/app.py
```

Die App läuft lokal auf `http://localhost:7860`. Es werden keine Bilder oder
Daten an externe Dienste gesendet.

---

## 9. Benutzung — API-Modul

Für programmatischen Zugriff steht
[02_backend/src/inventory.py](02_backend/src/inventory.py) bereit. Damit kann
die Pipeline aus Skripten oder Notebooks heraus aufgerufen werden, ohne dass
ein Webtool manuell bedient werden muss.

### Funktion `check_inventory()`

```python
from inventory import check_inventory

result, image = check_inventory(
    image_path="foto.jpg",
    csv_path="soll.csv",
    file_col="file",
    qr_col="qr_text",
    object_count_col="object_count",
    show=False,                  # True ⇒ Live-Viewer im Browser
)
```

Wichtigste Parameter:

| Parameter | Default | Bedeutung |
|---|---|---|
| `image_path` | — | Pfad zum Bild |
| `csv_path` | — | Pfad zur CSV mit Soll-Zählungen |
| `file_col` / `qr_col` / `object_count_col` | `"file"` / `"qr_text"` / `"object_count"` | CSV-Spaltenmapping |
| `config` | `config_default.config` | `GroupingConfig`-Objekt |
| `min_area_frac` / `max_area_frac` | aus Preset | Größenfilter |
| `device` | `"cpu"` | SAM3-Device (`"cpu"` / `"cuda"`) |
| `prompts` | Standard-Prompts | SAM3-Textprompts |
| `qr_config` | mit WeChat-Defaults | `QrConfig`-Objekt |
| `barcode_config` | deaktiviert | `BarcodeConfig`-Objekt |
| `save_image_to` | `None` | optional: Pfad zum Speichern des annotierten Bilds |
| `show` | `False` | bei `True` öffnet sich der Live-Viewer (siehe unten) |
| `server_port` | `7861` | Port des Viewers (nicht 7860, um nicht mit dem Webtool zu kollidieren) |

### Rückgabe — `InventoryResult` + Bild

Die Funktion gibt ein Tupel zurück:

```python
result: InventoryResult        # strukturierte Inventur-Daten
image:  np.ndarray (BGR)       # annotiertes Output-Bild mit Banner und Bboxen
```

**`InventoryResult`-Felder:**

| Feld | Typ | Bedeutung |
|---|---|---|
| `status` | str | einer von `"success"`, `"qr_not_detected"`, `"qr_group_missing"`, `"wrong_object_count"`, `"no_expected_data"` |
| `ok` | bool | Gesamt-Flag — `True` nur bei `status == "success"` |
| `per_anchor` | dict[str, AnchorResult] | pro Anker: Soll, Ist, eigene `ok`-Flag |
| `message` | str | menschenlesbare Fehler-/Erfolgsmeldung (leer bei `success`) |
| `image_name` | str | Dateiname des verarbeiteten Bildes |
| `trust_score` | Optional[float] | Gesamt-Vertrauenswert der Erkennung (0–1, Mittel über die Gruppen) |
| `failure_reasons` | list[str] | konkrete Diagnose-Strings für jeden Nicht-Erfolg (z. B. „Too few objects for Nails: 4 of 5") |
| `total_detected` | Optional[int] | nur bei `qr_not_detected`: Gesamt-Anzahl segmentierter Objekte (kann gegen die Summe der Soll-Werte verglichen werden) |
| `total_expected` | Optional[int] | nur bei `qr_not_detected`: Summe aller Soll-Anzahlen aus der CSV |

**`AnchorResult`-Felder** (pro Eintrag in `per_anchor`):

| Feld | Typ | Bedeutung |
|---|---|---|
| `anchor_text` | str | dekodierter Anker-Inhalt (z. B. QR-Text) |
| `expected` | int | Soll-Anzahl aus der CSV |
| `detected` | int | Ist-Anzahl aus der Pipeline |
| `ok` | bool | `True`, wenn `expected == detected` |
| `object_name` | str | Klartext-Name des Bauteils (aus der `Object Name`-Spalte der CSV) |
| `trust_score` | Optional[float] | Vertrauenswert der einzelnen Gruppe (0–1) |

`InventoryResult.to_json(indent=2)` liefert eine JSON-String-Repräsentation.

**Hinweis zu `per_anchor`:** Bei `qr_not_detected` und `qr_group_missing`
enthält `per_anchor` alle erwarteten Anker (mit `detected=0` und `ok=False`,
sofern nicht erkannt). Anker, die im Bild detektiert werden, aber nicht in der
CSV stehen, werden ignoriert (gleiche Logik wie der pytest-Test). Bei
`no_expected_data` ist `per_anchor` leer.

### Status-Reihenfolge

Bei mehreren möglichen Fehlern gewinnt der zuerst zutreffende:

1. `no_expected_data` — Bildname nicht in CSV
2. `qr_not_detected` — kein Anker im Bild gefunden
3. `qr_group_missing` — mindestens ein erwarteter Anker nicht decodiert / keiner Gruppe zugeordnet
4. `wrong_object_count` — mindestens eine Anzahl stimmt nicht
5. `success` — alles passt

### Live-Viewer mit `show=True`

Bei `show=True` startet beim ersten Aufruf ein Gradio-Viewer im Hintergrund
(Default-Port 7861) und öffnet automatisch einen Browser-Tab. Jeder weitere
Aufruf mit `show=True` fügt das neue Ergebnis der Liste hinzu — der **Tab
bleibt offen** und wird nicht neu gestartet.

Der Viewer hat zwei Bereiche:

- **Links — Liste der verarbeiteten Bilder.** Eine HTML-Tabelle mit Status-Icon,
  Dateiname und Status-Text. Wird per JS-`setInterval` jede Sekunde
  aktualisiert, sodass neue Ergebnisse beim Pipeline-Lauf erscheinen, ohne
  manuelles Reload. Darüber: ein Filter-Dropdown (`all`, `success`, `failed`,
  `no anchor`, `wrong count`), eine Suchbox (nach Dateiname) und ein **Dropdown
  „Select image to view"** mit den aktuell sichtbaren Einträgen — über dieses
  Dropdown wird die Detail-Ansicht ausgelöst.
- **Rechts — Detail-Ansicht.** Wird beim Wechsel im Dropdown aktualisiert.
  Zeigt das annotierte Bild und eine Reihe **farbiger Ergebniskarten**: eine
  Overall-Karte mit Status und Reliability-Score, je Anker eine Karte mit Soll
  / Ist / Object-Name und Per-Anchor-Reliability, sowie — bei Fehlern — eine
  „Possible Failure Reasons"-Karte mit den Diagnose-Strings aus
  `result.failure_reasons`. Bei `qr_not_detected` zusätzlich eine
  Total-Count-Karte (Summe der erkannten Objekte gegen Summe der erwarteten).

Default-Filter beim Öffnen ist `all`.

### Lebenszyklus des Viewers

Der Gradio-Server lebt nur, solange der Python-Prozess lebt. Endet das Skript
direkt nach dem letzten `check_inventory(..., show=True)`-Aufruf, schließt der
Browser-Tab mit. Um den Tab am Leben zu erhalten:

```python
from inventory import check_inventory, wait_for_viewer

for path in image_paths:
    check_inventory(path, csv_path, show=True)

wait_for_viewer()    # blockiert bis Strg-C; Tab bleibt nutzbar
```

`close_viewer()` beendet den Server programmatisch.

### Beispiel — Batch-Verarbeitung mit Inspektion

```python
from inventory import check_inventory, wait_for_viewer

results = []
for path in image_paths:
    result, _ = check_inventory(path, "soll.csv", show=True)
    results.append(result)

# JSON-Export der Gesamt-Auswertung
import json
summary = {
    "total": len(results),
    "ok":    sum(1 for r in results if r.ok),
    "fail":  sum(1 for r in results if not r.ok),
    "items": [json.loads(r.to_json()) for r in results],
}

# Browser-Tab offen halten, damit User die Ergebnisse durchklicken kann
wait_for_viewer()
```

---

## 10. Batch-Demo — `run_inventory_demo.py`

[02_backend/src/run_inventory_demo.py](02_backend/src/run_inventory_demo.py)
ist ein dünner CLI-Wrapper um `check_inventory()`, der einen kompletten
Bildordner abarbeitet und annotierte Ergebnisse in einer Verzeichnisstruktur
ablegt — während im Browser der Live-Viewer aus Abschnitt 9.5 mitläuft.

```bash
python 02_backend/src/run_inventory_demo.py \
       --csv path/to/ground_truth.csv \
       --img-dir path/to/images
```

Verhalten:
- erkennt alle Bilder im `--img-dir` (Endungen `jpg`, `jpeg`, `png`, `bmp`,
  `tif`, `tiff`)
- ruft pro Bild `check_inventory(..., show=True)` auf — der Viewer öffnet
  sich automatisch nach dem ersten Ergebnis
- legt das annotierte Bild in `--output-dir/success/` oder `.../failed/` ab
  (Default-Output: `03_tests/outputs/inventory_demo/`)
- fängt Exceptions pro Bild ab und protokolliert sie, ohne den gesamten Lauf
  zu killen
- gibt am Ende eine Zusammenfassung (Total / Success / Failed / Errors / pro
  Status) aus
- bleibt nach dem letzten Bild via `wait_for_viewer()` aktiv, damit der
  Browser-Tab nutzbar bleibt; Strg-C beendet sauber

Wichtige Flags (vollständige Liste siehe `--help` bzw. das
[User Guide](USER_GUIDE.de.md#4-run_inventory_demopy--batch-modus)):

| Flag | Default | Zweck |
|---|---|---|
| `--no-save` | aus | annotierte Bilder nicht auf Disk schreiben |
| `--no-viewer` | aus | nur als Batch laufen, kein Browser |
| `--limit N` | unbegrenzt | nur die ersten N Bilder verarbeiten |
| `--server-port` | 7861 | Viewer-Port (anpassen, wenn belegt) |
| `--device` | `cpu` | `cpu` / `cuda` / `mps` |

---

## 11. Hyperparameter-Tuning — `tuning.py`

[02_backend/src/tuning.py](02_backend/src/tuning.py) sucht eine
GroupingConfig, die die erkannte Objektzahl mit einer Ground-Truth-CSV in
Übereinstimmung bringt. Genutzt wird **Optuna** mit dem TPE-Sampler.

### Workflow

1. **Precompute**: pro Bild wird einmal SAM3 + QR-Detection ausgeführt;
   das Ergebnis (Masken + QRs + Crop) wird als Pickle in
   `02_backend/test_data/.tuning_cache/` abgelegt, MD5-gehasht über den
   Bildinhalt. Beim zweiten Lauf entfällt die SAM-Inferenz.
2. **Optuna-Loop**: pro Trial schlägt der TPE-Sampler eine Parameter­kombination
   vor. Aus der kompletten Pipeline laufen jetzt nur noch die schnellen Stufen
   (Filter → `objects_from_masks` → `assign_to_qr_groups`).
3. **Scoring**: Loss = Summe `|expected − detected|` über alle Bilder × Anker.
   Bilder ohne erkennbaren QR werden geskippt (würden für jeden Trial gleich
   beitragen), separat in `skipped_no_qr` protokolliert. `exact_match_count`
   wird als sekundäre Metrik pro Trial mitgeschleppt.
4. **Output**: bestes Trial als `02_backend/src/config_tuned.py` (vollständige
   `GroupingConfig` plus `min_area_frac`/`max_area_frac` als Modul-Variablen)
   und alle Trials in `03_tests/outputs/tuning_results.json`.

### Konditionales Sampling

Der Suchraum ist im `full`-Modus konditional: wenn z. B.
`enable_size_gate=False` für einen Trial gewählt wird, werden `axis_gate`
und `axis_gate_touch` für diesen Trial gar nicht vorgeschlagen — Optuna
verschwendet damit keine Trials auf inaktive Dimensionen.

### Modi

- **`--mode full`** (Default) — ~30 tunbare Parameter, inkl. aller Gate-Sub-
  Thresholds und Reject-Schwellen. Optuna braucht ~30–50 Trials Aufwärmphase;
  für brauchbare Konvergenz 300+ Trials einplanen.
- **`--mode web`** — 14 tunbare Parameter, identisch zu dem was
  `config_web.py` exponiert (Cost-Weights, Gate-Thresholds, fünf Reject-
  Booleans, `color_weight`, Area-Fractions). Konvergiert schneller; eignet
  sich für interaktive Iteration. 140–280 Trials einplanen.
- **`--mode minimal`** — nur 7 tunbare Parameter: `alpha`, `beta`, `gamma`,
  `axis_gate`, `matchshape_gate`, `min_area_frac`, `max_area_frac`. Alle fünf
  Reject-Booleans (`enable_size_gate`, `enable_matchshape_gate`,
  `enable_final_reject`, `use_texture_reject`, `use_highlight_reject`) sind
  hartcodiert auf True. Andere GroupingConfig-Felder behalten ihre Defaults.
  Bester Startpunkt — konvergiert zuverlässig innerhalb von 70–140 Trials.

Faustregel zur Trial-Anzahl: mindestens **10–20 Trials pro tunbarem
Parameter**. Bei ~30 Parametern im `full`-Modus und nur 50–100 Trials kommt
TPE selten über die Aufwärmphase hinaus, und das beste Trial taucht meist
zufällig in der frühen Random-Phase auf.

### Auf wie vielen Bildern tunen

Tune auf einer kuratierten Teilmenge von 50–100 diversen, repräsentativen
Bildern, nicht auf dem vollständigen Rohdatensatz:

- Bilder ohne erkennbaren QR werden automatisch übersprungen
  (`skipped_no_qr`); sie verlängern nur die Precompute-Phase.
- Physikalisch unlösbare Fälle (starke Verdeckung, gestapelte Objekte)
  erzeugen einen konstanten Loss-Sockel, gegen den keine Parameter-Änderung
  anschlagen kann — sie verschlechtern das Signal-Rausch-Verhältnis von TPE.

Nach dem Tuning die resultierende Config auf dem vollen Rohdatensatz via
`pytest 03_tests/test_segment_objects.py` validieren.

### Nutzung der getunten Config

`config_tuned.py` ist ein vollständiger, importfähiger Preset. Aktiviert wird
er durch einen einzigen Import-Wechsel:

```python
import config_tuned as preset    # statt config_default / config_web
```

Betroffene Stellen: [inventory.py](02_backend/src/inventory.py#L15),
[test_segment_objects.py](03_tests/test_segment_objects.py#L13),
[app.py](01_frontend/app.py).

---

## 12. Tests

[03_tests/test_segment_objects.py](03_tests/test_segment_objects.py) enthält
einen Pytest-basierten Batch-Test, der die komplette Pipeline gegen ein
CSV-Datenset laufen lässt:

```bash
pytest 03_tests/test_segment_objects.py \
       --csv=<pfad_zur_csv> \
       --img-dir=<bilder-ordner>
```

Output:
- annotierte Bilder pro Fall in `03_tests/outputs/inventory_success/` bzw.
  `inventory_failed/`
- `inventory_summary.json` mit Quoten und Fehler-Kategorien
- `failed_inventory_cases.json` mit Detail­fehlern pro Bild

Die Test-Logik ist identisch zur geplanten API-Funktion — nur als Batch.

---

## 13. Limitationen

Das Tool arbeitet **ohne gelabelte Trainingsdaten** und kombiniert ein
vortrainiertes Segmentierungs­modell (SAM3) mit heuristischer Gruppierung und
Outlier-Erkennung. Daraus ergeben sich systematische Grenzen, die je nach
Anwendungsfall Anpassungen erfordern können.

### Bildinhalt und Aufnahme­bedingungen
- **Stark überlappende Objekte** — Hard-Merge greift erst ab 80 % Überlappung
  ([segmentation.py:78](02_backend/src/segmentation.py#L78)). Im Bereich
  dazwischen (~40–80 %) kann es passieren, dass eine Maske doppelt zählt oder
  zwei Objekte als eines erkannt werden. SAM3 trennt verdeckte oder
  aufeinander­gestapelte Teile oft nicht sauber.
- **Schlechte Lichtverhältnisse** — Reflexionen, harte Schlagschatten und
  stark wechselnde Farb­temperatur verzerren Farb- und Textur-Features. Der
  Highlight-Reject ist heuristisch und fängt nur klare Glanzlichter, keine
  flächige Über-/Unter­belichtung. Empfehlung: gleichmäßiges, diffuses Licht.
- **Verschiedene Blickwinkel** — Form-Features (Hu-Moments, Solidity) und
  PCA-Größen­achsen sind rotationsinvariant **in der Bildebene**, aber
  **nicht** perspektiv­invariant. Ein Bauteil von oben hat andere Form-Werte
  als dasselbe Teil von der Seite — landet u. U. in unterschiedlichen Gruppen
  oder wird per Reject als Outlier verworfen. Empfehlung: Bilder mit
  konsistenter Kameraperspektive.
- **Objekte außerhalb der SAM3-Domäne** — SAM3 segmentiert prompt-basiert mit
  allgemeinen Begriffen. Sehr feine, sehr dünne, transparente oder
  hoch­spezialisierte Objekte (Drähte, Glas, Objekte mit ähnlicher
  Hintergrund­farbe) werden u. U. nicht erkannt — auch nicht durch andere
  Prompts. Lösung wäre hier nur Fine-Tuning oder ein domänen­spezifischer
  Detektor.

### Pipeline-Architektur
- **Anker-Erkennung als Single Point of Failure** — wird der Anker nicht
  decodiert (zu klein, zu stark gedreht, beschädigt, Reflexion auf dem Code),
  schlägt die Inventur für dieses Bild fehl, auch wenn die Objekte perfekt
  segmentiert wurden.
- **CSV-Matching ist exakt** — Soll-Zählungen werden über exakte
  Text-Gleichheit des Anker-Inhalts gefunden. Decodier-Tippfehler (z. B.
  0/O-Verwechslung) führen zu `qr_group_missing`, obwohl der Anker physisch
  vorhanden ist.
- **Statistik-basierter Reject braucht Gruppengröße ≥ 3** — Color-/Texture-/
  Highlight-Outlier-Erkennung springt erst bei mindestens drei Objekten pro
  Gruppe an ([rejection.py:83](02_backend/src/grouping/rejection.py#L83)).
  Bei 1–2 Objekten pro Anker ist nur Größen-/Form-Filterung aktiv.
- **Touch-Logik kann Fremdobjekte „verkleben"** — berühren sich zwei Objekte
  unterschiedlicher Klassen, werden sie als Komponente behandelt und
  gemeinsam einer Gruppe zugewiesen
  ([state.py:84](02_backend/src/grouping/state.py#L84)). In dichten Schütt­ablagen
  kann das Falsch-Zuordnungen erzeugen.
- **Fester Bild-Crop** — `DEFAULT_CROP` definiert den ausgewerteten
  Bildbereich. Liegt der Inventur-Bereich außerhalb (verschobene Kamera,
  anderes Layout), gehen Objekte verloren — Anpassung in der Config nötig.
- **Feste relative Größen­filter** — `min_area_frac` / `max_area_frac` sind
  in % der Bildfläche. Bei stark variabler Aufnahme­distanz oder gemischten
  Objekt­größen müssen die Werte pro Use Case kalibriert werden.

### Performance und Vertrauen
- **SAM3 ohne GPU langsam** — auf CPU dauert die Segmentierung pro Bild
  mehrere Sekunden. Für Batch-Verarbeitung praktisch nur mit GPU sinnvoll.
- **Trust-Score ist informativ, kein verlässliches Konfidenzmaß** — er
  kombiniert Touch-Mittel und Größen­streuung
  ([pipeline.py:51](02_backend/src/pipeline.py#L51)) und eignet sich zum
  Sortieren von Ergebnissen, ersetzt aber keine kalibrierte Wahrscheinlichkeit.

---

## 14. Installation

Setup, Abhängigkeiten und Modell­dateien sind in der [README.md](README.md)
unter *Setup and Installation* dokumentiert. Kurzfassung:

1. Python 3.10 in Conda- oder venv-Umgebung anlegen
2. `pip install -r 02_backend/requirements.txt`
3. WeChat-QR-Modelle in `04_models/wechat_qr/` ablegen (siehe Hinweis unten)

### Hinweis zu den WeChat-QR-Modellen

Die Modelldateien

- `detect.prototxt`
- `detect.caffemodel`
- `sr.prototxt`
- `sr.caffemodel`

sind **nicht im Repository enthalten** und müssen separat von Hugging Face
bezogen und manuell unter `04_models/wechat_qr/` abgelegt werden. Ohne diese
Dateien schlägt die QR-Erkennung fehl, und die Pipeline meldet für jedes Bild
`qr_not_detected`. Falls der Zugriff bei Hugging Face beschränkt ist, muss
der Zugang vorher angefragt werden.
