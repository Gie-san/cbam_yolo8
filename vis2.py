import sys
import os
cbam_path = os.path.abspath("ultralytics-main_CBAM2")
if cbam_path not in sys.path:
    sys.path.insert(0, cbam_path)

from ultralytics import YOLO
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
import cv2, torch, math, numpy as np
import matplotlib.pyplot as plt

# --- Paths ---
model_dir = r"C:\Users\rgie0\OneDrive\Desktop\cbam-yolo_web\models"
img_path = r"C:\Users\rgie0\OneDrive\Desktop\cbam-yolo_web\chick.jpg"
output_dir = "cbam_heatmaps"
os.makedirs(output_dir, exist_ok=True)

# --- Load and preprocess image ---
img_bgr = cv2.imread(img_path)
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
img_resized = cv2.resize(img_rgb, (640, 640))
img_normalized = img_resized.astype(np.float32) / 255.0

# Convert to tensor
img_tensor = torch.from_numpy(img_normalized).permute(2, 0, 1).unsqueeze(0).float()
device = 'cuda' if torch.cuda.is_available() else 'cpu'
img_tensor = img_tensor.to(device)
img_tensor.requires_grad = True  # ✅ Enable gradients for CAM

# --- Model dictionary ---
models = {
    "YOLOv8 (Baseline)": "yolo_best.pt",
    "CBAM After SPPF": "after-sppf_best.pt",
    "CBAM Before SPPF": "before-sppf_best.pt",
    "CBAM Backbone": "backbone_best.pt",
    "CBAM Backbone-SPPF": "backbone-sppf_best.pt",
    "CBAM Neck-Before-Fusion": "neck-before-fusion_best.pt",
    "CBAM Neck-After-Fusion": "neck-after-fusion_best.pt",
    "CBAM Neck-Combined-Fusion": "neck-combined-fusion_best.pt"
}

# --- Custom wrapper so GradCAM works with YOLOv8 ---
class YOLOGradCAMWrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        outputs = self.model(x)
        if isinstance(outputs, (tuple, list)):
            outputs = outputs[0]

        # Ensure a 2D tensor output (B, C)
        if outputs.dim() == 4:
            outputs = outputs.mean(dim=(2, 3))
        elif outputs.dim() == 3:
            outputs = outputs.mean(dim=1)
        elif outputs.dim() == 2:
            pass
        else:
            raise ValueError(f"Unexpected output dimension: {outputs.shape}")

        return outputs

# --- Main loop ---
for name, weight in models.items():
    print(f"\n🔍 Processing: {name}")
    model_path = os.path.join(model_dir, weight)

    if not os.path.exists(model_path):
        print(f"⚠️ Model not found: {model_path}")
        continue

    # Load model
    yolo_model = YOLO(model_path)
    pytorch_model = yolo_model.model.to(device)
    pytorch_model.eval()

    wrapped_model = YOLOGradCAMWrapper(pytorch_model)

    # ✅ Target the neck output layer (before detection head)
    try:
        target_layer = pytorch_model.model[20]
        print(f"🎯 Using target layer: model.model[20] -> {target_layer.__class__.__name__}")
    except Exception as e:
        print(f"⚠️ Could not access model.model[20]: {e}")
        continue

    # Initialize GradCAM
    cam = GradCAM(model=wrapped_model, target_layers=[target_layer])

    # --- Generate Grad-CAM heatmap ---
    try:
        grayscale_cam = cam(input_tensor=img_tensor)[0, :]
        visualization = show_cam_on_image(img_normalized, grayscale_cam, use_rgb=True)

        # Save visualization
        save_name = f"{name.replace(' ', '_').replace('(', '').replace(')', '')}_neck_output.jpg"
        save_path = os.path.join(output_dir, save_name)
        cv2.imwrite(save_path, cv2.cvtColor((visualization * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        print(f"✅ Saved Grad-CAM heatmap: {save_path}")

        # Optional: Display inline
        plt.figure(figsize=(5, 5))
        plt.imshow(visualization)
        plt.title(f"{name} - Neck Output (Layer 20)")
        plt.axis("off")
        plt.show()

    except Exception as e:
        print(f"❌ Error processing {name}: {e}")

print("\n🎉 All Grad-CAM heatmaps (Neck Output) generated successfully!")
