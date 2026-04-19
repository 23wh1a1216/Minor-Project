# Handwriting Feedback App — Telugu & English

## Folder Structure

```
handwriting_app/
├── run.sh                  ← Linux/Mac: just run this
├── run.bat                 ← Windows: just run this
├── requirements.txt
├── frontend/
│   └── index.html          ← UI (no build needed)
├── models/
│   ├── english_cnn_model.pth
│   ├── english_class_names.txt
│   ├── best_telugu_cnn.pth        ← add after training
│   └── class_names.txt            ← add after training
└── src/
    └── app.py              ← Flask backend
```

---

## How to Run

### Step 1 — Install Python dependencies

```bash
pip install -r requirements.txt
```

### Step 2 — Start the server

```bash
cd src
python app.py
```

Or use the one-click scripts from inside the `handwriting_app/` folder:

| OS | Command |
|----|---------|
| Linux / Mac | `bash run.sh` |
| Windows | Double-click `run.bat` or run `run.bat` in CMD |

### Step 3 — Open in browser

```
http://localhost:5000
```

---

## Adding Telugu CNN Model

After training `telugu_feedback_cnn.ipynb`, copy these two files into `models/`:

| File | Source |
|------|--------|
| `best_telugu_cnn.pth` | saved by the notebook |
| `class_names.txt` | list of 631 Telugu character names, one per line (UTF-8) |

The app detects them automatically on startup — no code changes needed.

---

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/analyze` | POST | Page-level analysis. Form field: `language=telugu` or `language=english`, `file=<image>` |
| `/api/analyze/english/char` | POST | English CNN character recognition (47 classes) |
| `/api/analyze/telugu/char` | POST | Telugu CNN character recognition (631 classes) |
| `/api/health` | GET | Model load status |

---

## Features

- **Accurate line counting** — horizontal morphological smear correctly counts written lines
- **Script mismatch detection** — shows an error if you upload Telugu writing in English mode (or vice versa) with a one-click "Switch Mode" button
- **Page-level analysis** — pen pressure, stroke uniformity, letter consistency, baseline, spacing, slant
- **CNN character recognition** — top-5 predictions with confidence scores
