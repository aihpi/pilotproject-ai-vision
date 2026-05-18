<div style="background-color: #ffffff; color: #000000; padding: 10px;">
<img src="00_aisc/img/logo_aisc_bmftr.jpg">
<h1>Inventory Detection Tool</h1>
</div>

[English](README.md) | [Deutsch](README.de.md)

> **Dokumentations-Übersicht**
> - **Diese Datei** — Installation, Setup, Troubleshooting
> - [USER_GUIDE.de.md](USER_GUIDE.de.md) — alltägliche Bedienung, Parameter-Tuning, CLI-Flags
> - [ARCHITECTURE.de.md](ARCHITECTURE.de.md) — interner Pipeline-Aufbau, Erweiterungspunkte, Limitationen

Ein Computer-Vision-Werkzeug zur automatisierten Inventarerkennung in Bildern. Die Pipeline findet QR-Codes und Barcodes als Ankerpunkte, segmentiert einzelne Objekte, gruppiert sie nach konfigurierbaren visuellen Eigenschaften und gleicht das Ergebnis mit einer Referenz-CSV ab.

## Features

- **QR-Code-Erkennung** — Standard-Decoder plus WeChat-QR mit Super-Resolution für niedrig aufgelöste Codes
- **Barcode-Erkennung** — Erkennung gängiger 1D- und 2D-Barcodes
- **Objekt-Segmentierung** — automatische Isolation einzelner Inventar-Objekte
- **Adaptive Gruppierung** — konfigurierbar nach Größe, Form, Textur, Farbe und Nähe zum QR-Anchor
- **CSV-Datenanreicherung** — Abgleich erkannter Objekte mit einer Referenz-CSV mit frei wählbaren Spalten
- **Gradio-Web-UI** — interaktive Oberfläche für Upload, Parametersteuerung und Ergebnis-Visualisierung

## Setup und Installation

### Voraussetzungen

- Python 3.10 oder neuer
- [Conda](https://docs.conda.io/) **oder** Pythons eingebautes `venv`-Modul

### Installation

1. **Repository klonen:**
   ```bash
   git clone <repo-url>
   cd pilotproject-ai-vision
   ```

2. **Environment anlegen:**
   ```bash
   # Option A — Conda
   conda create -n inventory python=3.10
   conda activate inventory

   # Option B — venv
   python3 -m venv .venv
   source .venv/bin/activate     # macOS/Linux
   .venv\Scripts\activate        # Windows
   ```

3. **Abhängigkeiten installieren:**
   ```bash
   pip install -r 02_backend/requirements.txt
   ```

4. **App starten:**
   ```bash
   python 01_frontend/app.py
   ```
   Im Terminal erscheint eine lokale URL (typisch `http://127.0.0.1:7860`). Im Browser öffnen.

### Hinweise für Windows

**Visual C++ Redistributable** wird unter Windows für PyTorch zwingend gebraucht. Ohne sie schlägt `import torch` mit `WinError 1114` auf `c10.dll` fehl. Installiere das aktuelle [VC++ Redistributable (x64)](https://aka.ms/vs/17/release/vc_redist.x64.exe) und starte Windows neu.

**PowerShell-ExecutionPolicy** blockiert eventuell `.venv\Scripts\Activate.ps1`. Einmal pro Benutzer ausführen:
```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```
Alternative: `.venv\Scripts\activate.bat` — das ist von der Policy nicht betroffen.

### GPU-Beschleunigung

- **macOS (Apple Silicon)** — funktioniert sofort über MPS, keine zusätzlichen Schritte.
- **Linux mit NVIDIA-GPU** — funktioniert sofort, der PyPI-Torch-Wheel enthält CUDA.
- **Windows mit NVIDIA-GPU** — nach `pip install -r requirements.txt` torch über den passenden CUDA-Index neu installieren:
   ```powershell
   pip uninstall -y torch torchvision
   pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
   ```
   `cu128` an die CUDA-Version aus `nvidia-smi` anpassen (z. B. `cu124`, `cu126`).

GPU-Erkennung verifizieren:
```bash
python -c "import torch; print(torch.cuda.is_available())"
```

### Modell-Dateien

Zwei Modell-Gruppen werden zur Laufzeit benötigt — beide sind **gitignored** und müssen lokal bereitgestellt werden.

**WeChat-QR-Modelle** unter `04_models/wechat_qr/`:
- `detect.prototxt`, `detect.caffemodel`
- `sr.prototxt`, `sr.caffemodel`

Quelle: [WeChatCV OpenCV 3rdparty Repository](https://github.com/WeChatCV/opencv_3rdparty).

**SAM3** (Segment Anything Model 3) wird beim ersten Lauf von Hugging Face geladen (~1-2 GB, lokal gecached). Voraussetzungen:
1. Hugging-Face-Konto mit gewährtem Zugriff auf [`facebook/sam3`](https://huggingface.co/facebook/sam3)
2. Login auf dem Rechner:
   ```bash
   hf auth login
   ```
   (Bei älteren `huggingface_hub`-Versionen: `huggingface-cli login`.)

## Projektstruktur

```
pilotproject-ai-vision/
├── 00_aisc/         # Branding (AISC- und BMFTR-Logos)
├── 01_frontend/     # Gradio-Frontend (app.py)
├── 02_backend/      # Computer-Vision-Pipeline
│   ├── src/         #   Detection, Segmentation, Grouping, Visualization
│   └── test_data/   #   Beispielbilder und Referenz-CSV
├── 03_tests/        # pytest-Testsuite
├── 04_models/       # Vortrainierte Modell-Gewichte (z. B. WeChat-QR)
└── README.md
```

## Tests

Testsuite ausführen:
```bash
pytest 03_tests/
```
Die Beispiel-Daten unter `02_backend/test_data/` werden automatisch genutzt.

## Troubleshooting

**`OSError: ... opt/miniconda3/...` bei `pip install`**
Die requirements-Datei enthält Conda-lokale Pfade aus einem alten `pip freeze`. Aktuellen `main` ziehen, oder aus einer funktionierenden Umgebung mit `pip list --format=freeze` neu generieren.

**`WinError 1114 ... c10.dll` beim Import von torch (Windows)**
Visual C++ Redistributable fehlt oder ist veraltet. Aktuellen [VC++ Redistributable x64](https://aka.ms/vs/17/release/vc_redist.x64.exe) installieren und Windows neu starten.

**`WinError 10054 ... Verbindung geschlossen` beim SAM3-Download**
Netzwerk oder Firewall trennt die Hugging-Face-Verbindung. Häufige Ursache: Firmen-Antivirus mit TLS-Inspection. Optionen:
- Antivirus kurz pausieren
- Anderes Netz testen (z. B. Handy-Hotspot)
- `HTTPS_PROXY` / `HTTP_PROXY` setzen, falls hinter Firmen-Proxy

**`RuntimeError: No usable images (QR detection failed everywhere)`**
QR-Detection fand nichts auf irgendeinem Bild. Prüfen:
- WeChat-Modelle vorhanden und nicht-leer unter `04_models/wechat_qr/`
- Aufruf aus dem Projekt-Root (Modell-Pfade sind relativ)
- CSV-Spaltennamen passen (für abweichende Header `--file-col` / `--qr-col` / `--amount-col` nutzen)

**`huggingface-cli` nicht gefunden**
Ab `huggingface_hub >= 1.0` heißt das CLI `hf`. Stattdessen `hf auth login` benutzen, oder als portabler Fallback `python -c "from huggingface_hub import login; login()"`.

## Lizenz

Lizenziert unter der Apache License 2.0 — siehe [LICENSE](LICENSE).

## Autor

- [AI Service Centre Berlin Brandenburg](https://hpi.de/kisz)

---

## Förderung

<img src="00_aisc/img/logo_bmftr_de.png" alt="BMFTR-Logo" style="width:170px;"/>

Das [AI Service Centre Berlin Brandenburg](http://hpi.de/kisz) wird vom [Bundesministerium für Forschung, Technologie und Raumfahrt](https://www.bmbf.de/) unter dem Förderkennzeichen 01IS22092 gefördert.
