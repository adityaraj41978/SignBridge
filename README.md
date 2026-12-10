# SignBridge

**Real-time Indian Sign Language (ISL) isolated-word recognition web app** built with MediaPipe, TensorFlow/Keras, and FastAPI. SignBridge captures webcam signs, converts recognized ISL glosses into readable English using a rule-based grammar formatter, and speaks sentences aloud via the browser Web Speech API.

> **Scope & Limitations:** SignBridge is an **isolated-word recognition + rule-based grammar prototype**, not a full continuous ISL translator. It recognizes individual signs separated by brief pauses and does not currently model non-manual markers (facial expressions, head tilts) or complex spatial grammar.

---

## Key Features

- **262-Word ISL Vocabulary (V8):** Trained on 4,283 clips across 262 daily ISL words using a 96-feature 2D pose-anchored landmark pipeline (`Conv1D` + `BiGRU`).
- **Desktop & Mobile Web Studio (`app.py`):** Live MJPEG webcam feed with state/framing HUD, animated gloss chips, copyable English output, spoken sentence history, and a searchable 262-word dictionary.
- **Browser Text-to-Speech:** Auto-speaks confirmed words or full sentences with selectable system voices and adjustable speech rate (`0.8x–1.4x`).
- **Personal Few-Shot Calibration (`calibrate_v8.py`):** 5-clip cosine-prototype calibration on the penultimate `Dense(192)` layer (`trained_model_v8/personal_prototypes.npz`) to adapt signs to your own camera angle and signing style.
- **Rule-Based Grammar (`isl_grammar.py`):** Cleans merged tokens (e.g., `thankyou` → `thank you`), infers tense from time markers (`yesterday`, `tomorrow`), and inserts helper verbs/prepositions.

---

## Model Progression & Verified Benchmarks

| Version | Dataset / Scope | Key Architecture & Features | Verified Accuracy |
| :--- | :--- | :--- | :--- |
| **V1 (Mirror)** | 27 ISL words (ISL500, 15 signers) | Geometric hand-slot swap + X-mirroring | `46.91%` test (`38/81`) |
| **V4** | 27 ISL words (ISL500) | 137 physics-aware features (palm-scaled shape, trajectory, velocity, inter-hand vector) | `70.37%` test (`57/81`) |
| **V5** | 27 ISL words (15-signer 5-fold CV) | `Conv1D(64)` + `BiGRU(64)` + temporal crop/stretch + Gaussian jitter | **`87.65%` Top-1**, **`96.79%` Top-2** (`355/405`) |
| **V7** | 83 conversational ISL words | 96-feature 2D `(x, y)` + Nose/Shoulder pose anchors | **`96.05%` Top-1**, `99.12%` Top-3 (val) |
| **V8 (Current)** | **262 daily ISL words** (4,283 clips) | 96-feature 2D pose-anchored + `Conv1D(128)` + `BiGRU(128)` + `Dense(192)` | **`93.99%` Top-1**, **`97.73%` Top-3** (val) |

---

## Project Structure

```text
SignBridge/
├── app.py                        # FastAPI web server + responsive PC/phone UI
├── realtime_signbridge_v8.py     # Core V8 inference, feature extraction, and OpenCV runner
├── isl_grammar.py                # Rule-based ISL gloss-to-English formatter
├── calibrate_v8.py               # 5-clip personal cosine-prototype calibration tool
├── hand_landmarker.task          # MediaPipe Hand Landmarker model
├── pose_landmarker_full.task     # MediaPipe Pose Landmarker (Full) model
├── trained_model_v8/
│   ├── best_model_v8.keras       # Trained V8 Conv1D + BiGRU model
│   └── class_mapping_v8.json     # 262-class index-to-word mapping
├── requirements.txt
└── .gitignore
```

---

## Setup & Usage

### 1. Create a Python 3.12 Virtual Environment
```bash
python3.12 -m venv .venv312
source .venv312/bin/activate
pip install -r requirements.txt
```

### 2. Run the Web App (PC & Phone)
```bash
python app.py
```
- Opens automatically on your computer at `http://127.0.0.1:8000`
- Open the printed `http://<your-local-ip>:8000` URL on your phone (same Wi-Fi)

### 3. Optional: Calibrate Specific Signs
If a word isn't recognizing reliably for your camera angle or lighting, record 5 short clips to calibrate it:
```bash
python calibrate_v8.py
```

---

## Keyboard Shortcuts (Web UI)
- **`S`** — Speak & Refresh (speaks the sentence, saves to history, clears current glosses)
- **`Z`** — Undo last recognized word
- **`C`** — Clear current sentence

---

## Acknowledgments & Licenses
- **INCLUDE Dataset:** [AI4Bharat INCLUDE](https://huggingface.co/datasets/ai4bharat/INCLUDE) (CC BY 4.0) and pre-extracted landmarks via [Kaggle INCLUDE MediaPipe Holistic Landmarks](https://www.kaggle.com/datasets/swaptr/indian-sign-language-mediapipe-holistic-landmarks).
- **MediaPipe Landmarkers:** [MediaPipe Hand & Pose Landmarker](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task) (Apache-2.0).