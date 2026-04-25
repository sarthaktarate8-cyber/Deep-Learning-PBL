import os
import sys
import numpy as np
import cv2
from pathlib import Path
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image as keras_image
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model" / "fake_currency_detector.h5"
BEST_MODEL_PATH = BASE_DIR / "model" / "best_model.h5"
IMG_WIDTH = 128
IMG_HEIGHT = 128
IMG_SIZE = (IMG_WIDTH, IMG_HEIGHT)
def load_trained_model():
    if BEST_MODEL_PATH.exists():
        print(f"[INFO] Loading best model: {BEST_MODEL_PATH}")
        model = load_model(str(BEST_MODEL_PATH))
    elif MODEL_PATH.exists():
        print(f"[INFO] Loading model: {MODEL_PATH}")
        model = load_model(str(MODEL_PATH))
    else:
        print("[ERROR] No trained model found!")
        print("        Run 'python train_model.py' first to train the model.")
        sys.exit(1)
    print("[INFO] Model loaded successfully.\n")
    return model
def preprocess_input_image(img_path):
    if not os.path.exists(img_path):
        print(f"[ERROR] Image file not found: {img_path}")
        sys.exit(1)
    original_img = cv2.imread(img_path)
    if original_img is None:
        print(f"[ERROR] Could not read image: {img_path}")
        sys.exit(1)
    img = cv2.GaussianBlur(original_img, (3, 3), 0)
    img = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_array = img.astype(np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array, original_img
def predict_currency(model, img_path):
    img_array, original_img = preprocess_input_image(img_path)
    prediction_prob = model.predict(img_array, verbose=0)[0][0]
    prob_real = float(prediction_prob)
    prob_fake = 1.0 - prob_real
    if prob_real >= 0.5:
        prediction = "REAL"
        confidence = prob_real * 100
    else:
        prediction = "FAKE"
        confidence = prob_fake * 100
    authenticity = prob_real * 100
    result = {
        'prediction': prediction,
        'confidence': round(confidence, 2),
        'authenticity': round(authenticity, 2),
        'prob_real': round(prob_real, 4),
        'prob_fake': round(prob_fake, 4),
        'image_path': img_path,
        'original_image': original_img
    }
    return result
def display_result(result):
    print("=" * 55)
    print("   FAKE CURRENCY DETECTION SYSTEM — PREDICTION")
    print("=" * 55)
    print(f"   Image:          {result['image_path']}")
    print("-" * 55)
    if result['prediction'] == 'REAL':
        label = "[REAL] NOTE"
    else:
        label = "[FAKE] NOTE"
    print(f"   Prediction:     {label}")
    print(f"   Confidence:     {result['confidence']}%")
    print(f"   Authenticity:   {result['authenticity']}%")
    print("-" * 55)
    print(f"   P(Real):        {result['prob_real']}")
    print(f"   P(Fake):        {result['prob_fake']}")
    print("=" * 55)
def predict_from_file(img_path):
    model = load_trained_model()
    result = predict_currency(model, img_path)
    display_result(result)
    return result
if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python predict.py <path_to_image>")
        print("Example: python predict.py Dataset/2000_dataset/2000_s1.jpg")
        sys.exit(1)
    image_path = sys.argv[1]
    predict_from_file(image_path)
