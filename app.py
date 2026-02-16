import sys
import os
cbam_path = os.path.abspath("ultralytics-main_CBAM2")
if cbam_path not in sys.path:
    sys.path.insert(0, cbam_path)
from ultralytics import YOLO
from flask import Flask, render_template, request, redirect, url_for, send_from_directory, jsonify
from PIL import Image
import io
import uuid
import base64
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import numpy as np

import ultralytics
print("Loaded YOLO from:", ultralytics.__file__)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['RESULT_FOLDER'] = 'static/results'
app.config['CHART_FOLDER'] = 'static/charts'

# Load your CBAM+YOLOv8 model
model_cbam = YOLO("cbam_best.pt")
model_vanilla = YOLO("yolo_best.pt")

# Ensure folders exist
for folder in [app.config['UPLOAD_FOLDER'], app.config['RESULT_FOLDER'], app.config['CHART_FOLDER']]:
    os.makedirs(folder, exist_ok=True)

def plot_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png')
    buf.seek(0)
    img_b64 = base64.b64encode(buf.getvalue()).decode()
    plt.close(fig)
    return img_b64


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/detect', methods=['POST'])
def detect():
    file = request.files['image']
    original_filename = file.filename
    image_name = os.path.splitext(os.path.basename(original_filename))[0]

    # Save temporarily
    temp_path = os.path.join("temp", original_filename)
    os.makedirs("temp", exist_ok=True)
    file.save(temp_path)

    # Ground truth
    gt_labels_folder = os.path.join("datasets", "valid", "labels")
    class_names = ["broiler"]

    # --- Run both models ---
    model_results = {}
    for key, model, tag, folder in [
        ("cbam", model_cbam, "CBAM+YOLOv8", "predict_cbam"),
        ("yolo", model_vanilla, "Vanilla YOLOv8", "predict_vanilla")
    ]:
        results = model.predict(
            source=temp_path,
            save=True,
            save_txt=True,
            project=app.config['RESULT_FOLDER'],
            name=folder,
            exist_ok=True
        )

        # Make small visual labels
        for r in results:
            im_array = r.plot(line_width=1, font_size=0.4)
            save_dir = os.path.join(app.config['RESULT_FOLDER'], folder)
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, f"{image_name}_small_labels.jpg")
            Image.fromarray(im_array).save(save_path)

        # Paths
        pred_labels_folder = os.path.join("static", "results", folder, "labels")
        result_img_path = os.path.join(app.config['RESULT_FOLDER'], folder, f"{image_name}_small_labels.jpg").replace('\\', '/')

        # Metrics
        detections = results[0].boxes
        num_objects = len(detections)
        conf_scores = detections.conf.cpu().numpy() if num_objects > 0 else []

        pred_file = os.path.join(pred_labels_folder, f"{image_name}.txt")
        gt_file = os.path.join(gt_labels_folder, f"{image_name}.txt")
        precision, recall, f1, mAP50 = compute_metrics_per_image(pred_file, gt_file)

        gt_count = sum(1 for _ in open(gt_file)) if os.path.exists(gt_file) else 0
        pred_count = sum(1 for _ in open(pred_file)) if os.path.exists(pred_file) else 0

        TP = round(precision * pred_count) if precision > 0 else 0
        FP = max(pred_count - TP, 0)
        FN = max(gt_count - TP, 0)

        model_results[key] = {
            "tag": tag,
            "img": result_img_path,
            "conf": conf_scores,
            "gt_count": gt_count,
            "pred_count": pred_count,
            "TP": TP, "FP": FP, "FN": FN,
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
            "mAP50": round(mAP50, 3)
        }

    # --- Combine charts ---
    plt.rcParams.update({
        "figure.figsize": (6, 4),
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.3
    })

    # (1) Confidence Distribution (combined)
    conf_chart_path = os.path.join(app.config['CHART_FOLDER'], f"{uuid.uuid4().hex}_conf_combined.png")
    plt.figure()
    if len(model_results["cbam"]["conf"]) > 0:
        plt.hist(model_results["cbam"]["conf"], bins=10, alpha=0.6, color='skyblue', label="CBAM+YOLOv8")
    if len(model_results["yolo"]["conf"]) > 0:
        plt.hist(model_results["yolo"]["conf"], bins=10, alpha=0.6, color='salmon', label="Vanilla YOLOv8")
    plt.title("Confidence Distribution (CBAM vs YOLO)")
    plt.xlabel("Confidence")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.savefig(conf_chart_path, dpi=150)
    plt.close()

    # (2) GT vs Pred Counts
    counts_chart_path = os.path.join(app.config['CHART_FOLDER'], f"{uuid.uuid4().hex}_counts_combined.png")
    plt.figure()
    bars = ["Ground Truth", "CBAM Detected", "YOLO Detected"]
    values = [model_results["cbam"]["gt_count"], model_results["cbam"]["pred_count"], model_results["yolo"]["pred_count"]]
    colors = ['orange', 'skyblue', 'salmon']
    plt.bar(bars, values, color=colors)
    plt.title("Ground Truth vs CBAM vs YOLO Detection Counts")
    for i, v in enumerate(values):
        plt.text(i, v + 0.1, str(v), ha='center', va='bottom')
    plt.tight_layout()
    plt.savefig(counts_chart_path, dpi=150)
    plt.close()

    # (3) Detection Quality (TP, FP, FN)
    quality_chart_path = os.path.join(app.config['CHART_FOLDER'], f"{uuid.uuid4().hex}_tp_fp_fn_combined.png")
    plt.figure()
    labels = ["TP", "FP", "FN"]
    x = range(len(labels))
    width = 0.35
    plt.bar([i - width/2 for i in x],
            [model_results["cbam"]["TP"], model_results["cbam"]["FP"], model_results["cbam"]["FN"]],
            width=width, label="CBAM+YOLOv8", color='skyblue')
    plt.bar([i + width/2 for i in x],
            [model_results["yolo"]["TP"], model_results["yolo"]["FP"], model_results["yolo"]["FN"]],
            width=width, label="Vanilla YOLOv8", color='salmon')
    plt.title("Detection Quality Comparison (TP / FP / FN)")
    plt.xticks(x, labels)
    plt.legend()
    plt.tight_layout()
    plt.savefig(quality_chart_path, dpi=150)
    plt.close()

    # os.remove(temp_path)

    return render_template(
        'index.html',
        image_name=image_name,
        cbam=model_results["cbam"],
        yolo=model_results["yolo"],
        conf_chart=conf_chart_path,
        counts_chart=counts_chart_path,
        quality_chart=quality_chart_path
    )


def count_objects_in_file(folder):
    """
    Count number of detections per class in all label files.
    Returns: dict {class_id: count}
    """
    class_counts = {}

    if not os.path.exists(folder):
        print(f"[Warning] Folder not found: {folder}")
        return {}

    for file in os.listdir(folder):
        file_path = os.path.join(folder, file)
        if os.path.isdir(file_path):
            continue
        if file.endswith(".txt"):
            with open(file_path, "r") as f:
                lines = f.readlines()
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) > 0:
                        cls_id = int(parts[0])
                        class_counts[cls_id] = class_counts.get(cls_id, 0) + 1
    return class_counts


def plot_detection_vs_gt(pred_folder, gt_folder, class_names, image_name):
    """Compare detection count vs ground truth count for a single image."""
    det_counts = count_objects_in_file(pred_folder)
    
    gt_file = os.path.join(gt_folder, f"{image_name}.txt")
    gt_counts = {}

    if os.path.exists(gt_file):
        with open(gt_file, 'r') as f:
            lines = f.readlines()
            for line in lines:
                parts = line.strip().split()
                if len(parts) > 0:
                    cls = int(parts[0])
                    gt_counts[cls] = gt_counts.get(cls, 0) + 1
    else:
        print(f"⚠️ Ground truth not found for: {image_name}")

    classes = list(range(len(class_names)))
    det_values = [det_counts.get(i, 0) for i in classes]
    gt_values = [gt_counts.get(i, 0) for i in classes]

    plt.rcParams.update({
    "figure.figsize": (5, 4),
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"]
})

    bar_width = 0.35
    indices = range(len(classes))

    plt.bar(indices, gt_values, bar_width, label='Ground Truth', color='gray')
    plt.bar([i + bar_width for i in indices], det_values, bar_width, label='Detections', color='skyblue')

    plt.xlabel('Class')
    plt.ylabel('Count')
    plt.title(f'Detection vs Ground Truth')
    plt.xticks([i + bar_width/2 for i in indices], class_names, rotation=45)
    plt.legend()
    plt.tight_layout()

    save_path = os.path.join('static', 'results', f'{image_name}_detect_vs_gt.png')
    plt.savefig(save_path, dpi=150)
    plt.close()

    return save_path

import numpy as np


def calculate_iou(box1, box2):
    """Compute IoU between two boxes: [x1, y1, x2, y2]"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - inter_area

    return inter_area / union_area if union_area != 0 else 0


def read_yolo_labels(file_path, img_size=640):
    """Read YOLO label file and return list of [x1, y1, x2, y2, class_id]."""
    boxes = []
    if not os.path.exists(file_path):
        return boxes

    with open(file_path, 'r') as f:
        for line in f.readlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls, x, y, w, h = map(float, parts)
            x1 = (x - w / 2) * img_size
            y1 = (y - h / 2) * img_size
            x2 = (x + w / 2) * img_size
            y2 = (y + h / 2) * img_size
            boxes.append([x1, y1, x2, y2, int(cls)])
    return boxes


def compute_metrics_per_image(pred_file, gt_file, iou_threshold=0.5):
    """Compute precision, recall, f1, and mAP@50 for a single image."""
    preds = read_yolo_labels(pred_file)
    gts = read_yolo_labels(gt_file)

    if len(preds) == 0 and len(gts) == 0:
        return 1, 1, 1, 1  # perfect empty match
    if len(preds) == 0:
        return 0, 0, 0, 0
    if len(gts) == 0:
        return 0, 0, 0, 0

    tp, fp, fn = 0, 0, 0
    matched_gt = set()

    for pred in preds:
        best_iou = 0
        best_gt_idx = -1
        for i, gt in enumerate(gts):
            if i in matched_gt:
                continue
            iou = calculate_iou(pred[:4], gt[:4])
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = i

        if best_iou >= iou_threshold:
            tp += 1
            matched_gt.add(best_gt_idx)
        else:
            fp += 1

    fn = len(gts) - len(matched_gt)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    mAP50 = precision  # simplified per-image approximation

    return precision, recall, f1, mAP50


@app.route('/training_metrics')
def training_metrics():
    # Load all training performance images
    curves = {
        "F1_Curve": "results/train/F1_curve.png",
        "P_Curve": "results/train/P_curve.png",
        "R_Curve": "results/train/R_curve.png",
        "PR_Curve": "results/train/PR_curve.png",
        "Overall": "results/train/Overall.png"
    }

    # Convert paths to web-safe (slashes for HTML)
    for k in curves:
        curves[k] = curves[k].replace('\\', '/')

    return render_template('training_metrics.html', curves=curves)


@app.route('/evaluation_results')
def evaluation_results():
    # Dictionary with all your charts
    curves = {
        # Phase 1
        'F1_Results_phase1': 'results/eval/phase1/F1-Results.png',
        'F1_Improvements_phase1': 'results/eval/phase1/F1-Improv.png',
        'mAP50_Results_phase1': 'results/eval/phase1/mAP50-Results.png',
        'mAP50_Improvements_phase1': 'results/eval/phase1/mAP50-Improv.png',
        'mAP5095_Results_phase1': 'results/eval/phase1/mAP95-Results.png',
        'mAP5095_Improvements_phase1': 'results/eval/phase1/mAP95-Improv.png',
        # Phase 2
        'F1_Results_phase2': 'results/eval/phase2/F1-Results-scale.png',
        'F1_Improvements_phase2': 'results/eval/phase2/F1-Improv-scale.png',
        'mAP50_Results_phase2': 'results/eval/phase2/mAP50-Results-scale.png',
        'mAP50_Improvements_phase2': 'results/eval/phase2/mAP50-Improv-scale.png',
        'mAP5095_Results_phase2': 'results/eval/phase2/mAP95-Results-scale.png',
        'mAP5095_Improvements_phase2': 'results/eval/phase2/mAP95-Improv-scale.png'
    }

    # Convert paths to web-safe (slashes for HTML)
    for k in curves:
        curves[k] = curves[k].replace('\\', '/')

    return render_template('evaluation_results.html', curves=curves)

@app.route('/ttest_results')
def ttest_results():
    # Example paired t-test results
    training_results_cbam = [
        {
            'name': 'F1-Score',
            'fold1': 0.8463,
            'fold2': 0.8498,
            'fold3': 0.8500,
            'fold4': 0.8472,
            'fold5': 0.8488
        },
        {
            'name': 'mAP@50',
            'fold1': 0.9215,
            'fold2': 0.9274,
            'fold3': 0.9296,
            'fold4': 0.9295,
            'fold5': 0.9239
        },
        {
            'name': 'mAP@50-95',
            'fold1': 0.5833,
            'fold2': 0.5905,
            'fold3': 0.6155,
            'fold4': 0.6171,
            'fold5': 0.6055
        },
    ]
    training_results_yolo = [
        {
            'name': 'F1-Score',
            'fold1': 0.8414,
            'fold2': 0.8297,
            'fold3': 0.8390,
            'fold4': 0.8244,
            'fold5': 0.8364
        },
        {
            'name': 'mAP@50',
            'fold1': 0.8970,
            'fold2': 0.9092,
            'fold3': 0.9090,
            'fold4': 0.8983,
            'fold5': 0.9092
        },
        {
            'name': 'mAP@50-95',
            'fold1': 0.5775,
            'fold2': 0.5567,
            'fold3': 0.5922,
            'fold4': 0.5742,
            'fold5': 0.5844
        },
    ]
    comparison_images = [
        {
            'title': 'Sample 1',
            'yolo_image': 'static/results/comparison/YOLO-1 (30).jpg',
            'yolo_image_count': 30,
            'cbam_image': 'static/results/comparison/CBAM-1 (38).jpg',
            'cbam_image_count': 38
        },
        {
            'title': 'Sample 2',
            'yolo_image': 'static/results/comparison/YOLO-2 (42).jpg',
            'yolo_image_count': 42,
            'cbam_image': 'static/results/comparison/CBAM-2 (52).jpg',
            'cbam_image_count': 52
        },
        {
            'title': 'Sample 3',
            'yolo_image': 'static/results/comparison/YOLO-5 (61).jpg',
            'yolo_image_count': 61,
            'cbam_image': 'static/results/comparison/CBAM-5 (73).jpg',
            'cbam_image_count': 73
        }
    ]
    ttest_results = [
        {
            'name': 'F1-Score',
            'mean_yolo': 0.834,
            'mean_cbam': 0.848,
            'sd_cbam': 0.00161,
            'sd_yolo': 0.00698,
            'n': 5,
            'mean_diff': 0.0142,
            '95%_ci_lower': 0.00735,
            '95%_ci_upper': "Infinity",
            't(df)': "4.41(4)",
            'p_value': 0.006
        },
        {
            'name': 'mAP@50',
            'mean_yolo': 0.904,
            'mean_cbam': 0.926,
            'sd_cbam': 0.00373,
            'sd_yolo': 0.00631,
            'n': 5,
            'mean_diff': 0.0218,
            '95%_ci_lower': 0.01570,
            '95%_ci_upper': "Infinity",
            't(df)': "7.63(4)",            
            'p_value': "<.001"
        },
        {
            'name': 'mAP@50-95',
            'mean_yolo': 0.577,
            'mean_cbam': 0.602,
            'sd_cbam': 0.01502,
            'sd_yolo': 0.0132,
            'n': 5,
            'mean_diff': 0.0254,
            '95%_ci_lower': 0.01207,
            '95%_ci_upper': "Infinity",
            't(df)': "4.06(4)",            
            'p_value': 0.008
        },
        {
            'name': 'count',
            'mean_yolo': 28.03,
            'mean_cbam': 29.46,
            'sd_cbam': 16.10,
            'sd_yolo': 15.00,
            'n': 389,
            'mean_diff': 1.43,
            '95%_ci_lower': 0.97,
            '95%_ci_upper': 1.89,
            't(df)': "6.06(388)",            
            'p_value': "<.001"
        },
    ]
    return render_template(
        'ttest_results.html', 
        ttest_results=ttest_results, 
        training_results_yolo=training_results_yolo, 
        training_results_cbam=training_results_cbam,
        comparison_images=comparison_images
        )


if __name__ == "__main__":
    app.run(debug=True)
