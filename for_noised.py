import uvicorn
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import cv2
import pickle
from tensorflow.keras.models import load_model

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Load Resources
model = load_model("vatteluthu_model.keras")
with open("int_to_class.pkl", "rb") as f:
    class_names = pickle.load(f)

def load_tamil_map(path):
    t_map = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if "->" in line:
                k, v = line.split("->")
                t_map[k.strip()] = v.strip()
    return t_map

FOLDER_TO_TAMIL = load_tamil_map("map.txt")

def preprocess(image_bytes):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
    
    # 1. NEW: Resize to a "Working Resolution" FIRST
    # This makes the stone grain smaller relative to the filters.
    img = cv2.resize(img, (256, 256))

    # 2. Gaussian Blur: "Melts" the stone grain.
    # Because we are now at 256x256, a 5x5 blur is very powerful.
    img = cv2.GaussianBlur(img, (5, 5), 0)
    
    # 3. Boost Contrast (Keep your original logic)
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    
    # 4. Otsu Binarization
    _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # 5. AUTO-INVERT
    if cv2.countNonZero(thresh) > (thresh.shape[0] * thresh.shape[1] / 2):
        thresh = cv2.bitwise_not(thresh)

    # 6. Cleaning at the 256x256 level
    # A 3x3 kernel here will delete clusters of noise effectively.
    kernel = np.ones((3, 3), np.uint8)
    img_clean = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    
    # 7. Final Downscale for the Model
    img_final = cv2.resize(img_clean, (64, 64))
    
    # DEBUG: Check if last_processed.png is finally clean!
    cv2.imwrite("last_processed.png", img_final)

    return img_final.reshape(1, 64, 64, 1)

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    processed_image = preprocess(contents)
    
    # Using direct call for better reliability in Python 3.12
    preds = model(processed_image, training=False)
    preds_np = preds.numpy()
    
    idx = np.argmax(preds_np[0])
    conf = np.max(preds_np[0])
    
    folder_name = class_names[idx]
    tamil_char = FOLDER_TO_TAMIL.get(folder_name, "?")
    
    return {
        "predicted_character": tamil_char,
        "confidence": f"{conf*100:.1f}%",
        "folder": folder_name
    }

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)