import sys
import os
cbam_path = os.path.abspath("ultralytics-main_CBAM2")
if cbam_path not in sys.path:
    sys.path.insert(0, cbam_path)

import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO

# ==========================
# 1. Load Models
# ==========================
yolo = YOLO("cbam_best.pt")    # baseline YOLOv8
cbam = YOLO("yolo_best.pt")    # YOLOv8 + CBAM

# ==========================
# 2. Choose an image
# ==========================
img_path = "chick.jpg"   # <-- change to your test image
img_bgr = cv2.imread(img_path)
assert img_bgr is not None, f"Image not found: {img_path}"
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

# Prepare image tensor
img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).float() / 255

# ==========================
# 3. Helper function to get feature maps
# ==========================
def get_feature_map(model, layer_name, img_tensor):
    fmap = {}

    def hook_fn(m, i, o):
        fmap['value'] = o.detach()

    # Register forward hook
    layer = dict(model.model.named_modules())[layer_name]
    handle = layer.register_forward_hook(hook_fn)

    # Run forward pass (single image)
    model.predict(source=img_tensor, verbose=False)
    handle.remove()

    return fmap['value']

# ==========================
# 4. Helper to visualize attention
# ==========================
def visualize_attention(fmap, img_rgb, title):
    # Average across channels
    fmap_mean = fmap.mean(1).squeeze().cpu().numpy()

    # Normalize to [0, 1]
    fmap_norm = (fmap_mean - fmap_mean.min()) / (fmap_mean.max() - fmap_mean.min() + 1e-8)

    # Resize to image size
    fmap_resized = cv2.resize(fmap_norm, (img_rgb.shape[1], img_rgb.shape[0]))

    # Apply colormap and overlay
    heatmap = cv2.applyColorMap(np.uint8(255 * fmap_resized), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(img_rgb, 0.5, heatmap, 0.5, 0)

    plt.imshow(overlay)
    plt.axis('off')
    plt.title(title)

# ==========================
# 5. Extract feature maps
# ==========================
# Mid-level conv layer (baseline YOLO)
fmap_yolo = get_feature_map(yolo, "model.6.m.1.cv2.conv", img_tensor)

# Spatial Attention layer (CBAM)
fmap_cbam = get_feature_map(cbam, "model.13.sa.conv", img_tensor)

# ==========================
# 6. Display results
# ==========================
plt.figure(figsize=(15, 5))

# (a) Original
plt.subplot(1, 3, 1)
plt.imshow(img_rgb)
plt.title("a. Original Image")
plt.axis('off')

# (b) YOLOv8 attention
plt.subplot(1, 3, 2)
visualize_attention(fmap_yolo, img_rgb, "b. YOLOv8 Attention")

# (c) YOLOv8 + CBAM attention
plt.subplot(1, 3, 3)
visualize_attention(fmap_cbam, img_rgb, "c. YOLOv8 + CBAM Attention")

plt.tight_layout()

# Save the figure for web/thesis use
os.makedirs("static/results", exist_ok=True)
plt.savefig("static/results/attention_comparison.png", bbox_inches="tight")
plt.show()

print("✅ Saved: static/results/attention_comparison.png")
