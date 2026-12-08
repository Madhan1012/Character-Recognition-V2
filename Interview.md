# Project Kalvettu – Vatteluthu OCR

## Quick Overview
Project Kalvettu is a lightweight end‑to‑end system that recognizes and transcribes the ancient Tamil script *Vatteluthu* from photographs of stone inscriptions or palm leaves.

- **Input**: Grayscale image, resized to 64×64. 
- **Model**: 3‑block DCNN → Dense(512) + Dropout(0.5) → Softmax(71). 
- **Backend**: FastAPI `/predict` endpoint (Uvicorn ASGI). 
- **Frontend**: Live webcam capture or drag‑and‑drop upload; results displayed in a transcription pad.

---

## Project Structure
```
├── data_set/          # training images, folder per character
├── textures/          # stone background images for synthetic augmentation
├── train.py           # model definition & training
├── main.py            # FastAPI inference server
├── for_noised.py      # alternate preprocessing for noisy inputs
├── generate_images.py # scripts to produce figures and synthetic data
├── validating/        # sanity‑check scripts (test.py, fake_ocr.py, etc.)
└── index.html         # web UI
```

---

## Model & Training (`train.py`)
- **Input**: `(64, 64, 1)` grayscale.
- **Architecture**:
  - Conv2D(64) → BatchNorm → MaxPool
  - Conv2D(128) → BatchNorm → MaxPool
  - Conv2D(256) → BatchNorm → MaxPool
  - Flatten → Dense(512, relu) → Dropout(0.5) → Dense(71, softmax)
- **Optimizer**: Adam + ExponentialDecay (lr=0.001→decay_rate=0.9).
- **Callbacks**: EarlyStopping(patience=12), ModelCheckpoint(`vatteluthu_model.keras`).

---

## Image Preprocessing Pipeline (`main.py`, `for_noised.py`)
1. Grayscale conversion.
2. Contrast normalization (`cv2.normalize`).
3. Otsu binarization.
4. Auto‑invert if >50% pixels are white.
5. Morphological opening (kernel 2×2).
6. Resize to 64×64 → reshape `(1,64,64,1)`.

---

## Backend (`main.py`)
- FastAPI with CORS.
- `POST /predict`: receives image bytes, preprocesses, runs model inference, maps index→folder via `int_to_class.pkl`, folder→Tamil character via `map.txt`. Returns JSON `{predicted_character, confidence, folder}`.

---

## Frontend (`index.html`)
- Live webcam capture using `navigator.mediaDevices.getUserMedia` and Canvas.
- Drag‑and‑drop file upload.
- Async POST to `/predict`; results shown in transcription pad.

---

## Key Resources
- `int_to_class.pkl`: model index → folder name.
- `map.txt`: folder ID → Unicode Tamil character.
- `vatteluthu_model.keras`: trained weights.
- `image.html`: architecture diagram (for presentations).

---

## Interview Prep – Core Questions
1. **What is Vatteluthu?** – Ancient script used in South India, 6th‑14th CE.
2. **Model design rationale?** – 3 Conv blocks capture low‑ to high‑level glyph features; Dropout & EarlyStopping prevent overfitting.
3. **Why auto‑invert?** – Training data uses white on black; real photos may be inverted, so we detect and flip.
4. **Handling stone noise?** – Upscale to 256×256 → Gaussian/Bilateral blur → Otsu → Morph open.
5. **Overfitting mitigation?** – Data augmentation (rotation/zoom/translation), Dropout(0.5), EarlyStopping, synthetic Albumentations.
6. **`map.txt` & `int_to_class.pkl` purpose?** – Convert model output indices to modern Tamil characters.
7. **Common misclassifications?** – Pseudo‑strokes from cracks; future work: connected‑component analysis.
8. **FastAPI vs Flask/Django?** – Asynchronous, low latency, easy Uvicorn integration.
9. **Tailwind CSS choice?** – Utility‑first styling for rapid UI iteration without custom CSS.

---

## Quick Snippets
```python
# Preprocess image
img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
_, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
if cv2.countNonZero(thresh) > (thresh.shape[0]*thresh.shape[1]/2):
    thresh = cv2.bitwise_not(thresh)
kernel = np.ones((2,2),np.uint8)
img_clean = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
img_final = cv2.resize(img_clean,(64,64))
return img_final.reshape(1,64,64,1)
```
```python
# Training callbacks
my_callbacks=[tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=12,restore_best_weights=True),
              tf.keras.callbacks.ModelCheckpoint('vatteluthu_model.keras',monitor='val_accuracy',save_best_only=True)]
```

* [x] **Core Model**: 3 Conv-BatchNorm-MaxPool blocks + Dense 512 + Dropout(0.5) + Softmax(71)
* [x] **Image Preprocessing**: Normalize -> Otsu Binarization -> Auto-Invert -> Morph Opening (2x2)
* [x] **Backend**: FastAPI (`/predict` POST endpoint), Uvicorn server
* [x] **Frontend**: HTML5, Vanilla JS, Tailwind CSS, MediaDevices Webcam API
* [x] **Key Challenges Handled**: Stone noise, lighting variation, inverted backgrounds, overfitting
