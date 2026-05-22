import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import sys
import json
import cv2
import joblib
import numpy as np
import keras

MODEL_DIR = "saved_models"
IMG_SIZE = (256, 256)

svm_model = joblib.load(os.path.join(MODEL_DIR, "svm_model.joblib"))
rf_model = joblib.load(os.path.join(MODEL_DIR, "random_forest_model.joblib"))
knn_model = joblib.load(os.path.join(MODEL_DIR, "knn_model.joblib"))
cnn_model = keras.models.load_model(os.path.join(MODEL_DIR, "cnn_model.h5"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
label_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.joblib"))
feature_cols = joblib.load(os.path.join(MODEL_DIR, "feature_columns.joblib"))

MODELS = {
    "svm": svm_model,
    "random_forest": rf_model,
    "knn": knn_model,
    "cnn": cnn_model
}

def preprocess_image(image_path, target_size=IMG_SIZE):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    img = cv2.resize(img, target_size)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    _, binary = cv2.threshold(
        blurred, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    kernel = np.ones((3, 3), np.uint8)
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    return gray, blurred, binary, cleaned

def detect_lines(binary_img):
    row_sums = np.sum(binary_img, axis=1)
    threshold = row_sums.max() * 0.05
    in_line, lines, start = False, [], 0

    for y, val in enumerate(row_sums):
        if val > threshold and not in_line:
            in_line, start = True, y
        elif val <= threshold and in_line:
            in_line = False
            if y - start > 5:
                lines.append((start, y))
    return lines

def extract_features(image_path):
    gray, blurred, binary, cleaned = preprocess_image(image_path)

    h, w = binary.shape
    features = {}

    total_px = h * w
    ink_px = int(np.sum(binary > 0))
    features["ink_density"] = ink_px / total_px
    features["ink_pixel_count"] = ink_px

    col_sums = np.sum(binary, axis=0).astype(float)
    features["spacing_mean"] = float(np.mean(col_sums))
    features["spacing_std"] = float(np.std(col_sums))
    features["spacing_cv"] = features["spacing_std"] / (features["spacing_mean"] + 1e-6)

    lines = detect_lines(binary)
    features["n_lines"] = len(lines)

    if len(lines) > 1:
        heights = [e - s for s, e in lines]
        centers = [(s + e) / 2 for s, e in lines]
        gaps = np.diff(centers)
        features["line_height_mean"] = float(np.mean(heights))
        features["line_height_std"] = float(np.std(heights))
        features["line_spacing_std"] = float(np.std(gaps))
    else:
        features["line_height_mean"] = float(h)
        features["line_height_std"] = 0.0
        features["line_spacing_std"] = 0.0

    features["contrast_mean"] = float(np.mean(gray))
    features["contrast_std"] = float(np.std(gray))

    row_sums = np.sum(binary, axis=1).astype(float)
    features["row_mean"] = float(np.mean(row_sums))
    features["row_std"] = float(np.std(row_sums))

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    areas = [cv2.contourArea(c) for c in contours if cv2.contourArea(c) > 10]

    if areas:
        features["contour_count"] = len(areas)
        features["contour_area_std"] = float(np.std(areas))
    else:
        features["contour_count"] = 0
        features["contour_area_std"] = 0.0

    edges = cv2.Canny(cleaned, 50, 150)
    hlines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=40)

    if hlines is not None:
        angles = [l[0][1] * (180 / np.pi) for l in hlines]
        features["slant_mean"] = float(np.mean(angles))
        features["slant_std"] = float(np.std(angles))
    else:
        features["slant_mean"] = 90.0
        features["slant_std"] = 0.0

    return features

def predict(image_path, model_name):
    if model_name not in MODELS:
        raise ValueError("Invalid model name")

    if model_name == "cnn":
        gray, blurred, binary, cleaned = preprocess_image(image_path, target_size=(128, 64))
        
        # The training snippet passed `preprocessed.reshape(...)` without any scaling.
        # Since Dysgraphia datasets are typically black ink on white paper, `gray` is the likely format.
        # And since there is no Rescaling layer in the CNN and no division in the notebook, we must pass [0, 255].
        x = gray.astype("float32")
        x = np.expand_dims(x, axis=-1)
        x = np.expand_dims(x, axis=0)
        
        model = MODELS["cnn"]
        proba = model.predict(x, verbose=0)[0]
        pred_idx = int(np.argmax(proba))
        label = label_encoder.inverse_transform([pred_idx])[0]
        
        output = {
            "model": model_name,
            "prediction": label,
            "probabilities": {
                cls: float(p) for cls, p in zip(label_encoder.classes_, proba)
            }
        }
        return output

    feats = extract_features(image_path)
    x = np.array([feats[f] for f in feature_cols]).reshape(1, -1)
    x = scaler.transform(x)

    model = MODELS[model_name]
    pred = model.predict(x)[0]
    label = label_encoder.inverse_transform([pred])[0]

    output = {
        "model": model_name,
        "prediction": label
    }

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(x)[0]
        output["probabilities"] = {
            cls: float(p) for cls, p in zip(label_encoder.classes_, proba)
        }

    return output

if __name__ == "__main__":
    try:
        image_path = sys.argv[1]
        model_name = sys.argv[2] if len(sys.argv) > 2 else "random_forest"
        result = predict(image_path, model_name)
        print(json.dumps(result))
    except Exception as e:
        print(json.dumps({"error": str(e)}))
        sys.exit(1)