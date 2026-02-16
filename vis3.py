import sys
import os
cbam_path = os.path.abspath("ultralytics-main_CBAM2")
if cbam_path not in sys.path:
    sys.path.insert(0, cbam_path)

from ultralytics import YOLO
import torch

# --- Load your model (change path if needed) ---
model_path = r"C:\Users\rgie0\OneDrive\Desktop\cbam-yolo_web\models\neck-before-fusion_best.pt"
yolo_model = YOLO(model_path)
pytorch_model = yolo_model.model

# --- Print model structure ---
print("\n📜 Full model.model layer list:\n")
for i, layer in enumerate(pytorch_model.model):
    print(f"model.model[{i}] ➜ {layer.__class__.__name__}")
    # Optional: uncomment to see internal details
    # print(layer)
