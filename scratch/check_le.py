import joblib
import os
MODEL_DIR = "saved_models"
label_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.joblib"))
print("Classes:", label_encoder.classes_)
for i, c in enumerate(label_encoder.classes_):
    print(f"{i} -> {c}")
