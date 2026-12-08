import tensorflow as tf
import numpy as np
import cv2
import pickle

"""
Simple testing script that reads a image from the training set, predicts the output and returns the confidence.
"""

# Load model and class names
model = tf.keras.models.load_model("vatteluthu_model.keras")
with open("int_to_class.pkl", "rb") as f:
    class_names = pickle.load(f)

def test_single_image(img_path):
    # Load exactly like the training data
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (64, 64))

    # Reshape for model (Batch, Height, Width, Channel)
    img_input = img.reshape(1, 64, 64, 1)

    preds = model.predict(img_input)
    class_idx = np.argmax(preds)
    confidence = np.max(preds)

    print(f"File: {img_path}")
    print(f"Predicted Folder: {class_names[class_idx]}")
    print(f"Confidence: {confidence*100:.2f}%")

# Test with a file from your training folder
test_single_image("data_set/8/Letter8_78.png")
