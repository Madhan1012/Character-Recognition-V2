# Project Kalvettu – Vatteluthu OCR

**Kalvettu** is a lightweight end‑to‑end system that recognizes and transcribes the ancient Tamil script *Vatteluthu* from photographs of stone inscriptions or palm leaves.  The pipeline consists of:

1. **Image preprocessing** – contrast normalization, Otsu binarisation, auto‑invert, morphological cleaning, resize to 64×64.
2. **Deep Convolutional Neural Network (DCNN)** – three Conv‑BatchNorm‑MaxPool blocks followed by a Dense(512) + Dropout(0.5) classifier with 71 output classes.
3. **FastAPI backend** – `/predict` endpoint that accepts an image file and returns the most probable Tamil character, confidence score, and folder name.
4. **Web UI** – live webcam capture or drag‑and‑drop upload; results are shown in a transcription pad.

---

## Quick Start

```bash
# 1. Clone & enter repo
git clone <repo-url>
cd Kalvettu

# 2. Create virtualenv and install dependencies
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # (tensorflow, fastapi, uvicorn, opencv-python, albumentations)

# 3. Train the model (optional – you can skip if you already have vatteluthu_model.keras)
python train.py

# 4. Run inference server
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` in a browser to see the UI.

---

## Project Structure

```
├── data_set/          # training images (grayscale, folder per character)
├── textures/          # stone background images for synthetic augmentation
├── train.py           # model definition & training script
├── main.py            # FastAPI inference server
├── for_noised.py      # alternate preprocessing for noisy inputs
├── generate_images.py # scripts to produce figures and synthetic data
├── validating/        # sanity‑check scripts (test.py, fake_ocr.py, etc.)
└── index.html         # web UI
```

---

## Model Details

- **Input**: 64×64 grayscale image.
- **Architecture**:
  - Conv2D(64) → BatchNorm → MaxPool
  - Conv2D(128) → BatchNorm → MaxPool
  - Conv2D(256) → BatchNorm → MaxPool
  - Flatten → Dense(512, relu) → Dropout(0.5) → Dense(71, softmax)
- **Training**: Adam with exponential decay (lr=0.001→decay_rate=0.9), EarlyStopping(patience=12), ModelCheckpoint.

---

## Image Preprocessing Pipeline

1. Grayscale conversion.
2. Contrast normalization (`cv2.normalize`).
3. Otsu thresholding.
4. Auto‑invert if >50% pixels are white.
5. Morphological opening (kernel 2×2).
6. Resize to 64×64 and reshape to `(1,64,64,1)`.

---

## API Usage

```http
POST /predict
Content-Type: multipart/form-data
Body: file=<image>
```

Response:
```json
{ "predicted_character": "ம", "confidence": "98.4%", "folder": "3" }
```

---

## Frontend

- Live webcam capture via `navigator.mediaDevices.getUserMedia`.
- Drag‑and‑drop image upload.
- Results displayed in a transcription pad.

---

## Key Resources

- `int_to_class.pkl`: mapping from model indices to folder names.
- `map.txt`: mapping from folder IDs to modern Tamil characters.
- `vatteluthu_model.keras`: trained DCNN weights.
- `image.html`: visual diagram of the architecture (for presentations).

---

## Troubleshooting

- **Model not loading**: Ensure `vatteluthu_model.keras` is in the repo root.
- **FastAPI 404**: Verify the server is running on port 8000 and CORS is enabled.
- **Low confidence**: Check image quality; try the `/for_noised.py` pipeline if the input is very noisy.

---
