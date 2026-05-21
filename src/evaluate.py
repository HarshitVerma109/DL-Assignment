
"""
Evaluation pipeline for DenseNet-121 Pneumonia Detection.
Generates test-set evaluation metrics, plots, and Grad-CAM heatmaps.
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

from src.config import (
    DEVICE, BEST_MODEL_PATH, RESULTS_DIR,
    CLASS_NAMES, IMAGENET_MEAN, IMAGENET_STD
)
from src.utils import (
    plot_confusion_matrix, plot_roc_curve,
    plot_sample_predictions, save_metrics
)


def evaluate_model(model, test_loader, save_results=True):
    model.eval()

    all_preds = []
    all_labels = []
    all_probs = []
    sample_images = None
    sample_true = None
    sample_pred = None

    print(f"\n{'=' * 60}")
    print(f"EVALUATING ON TEST SET")
    print(f"{'=' * 60}\n")

    with torch.no_grad():
        pbar = tqdm(test_loader, desc="  Testing", ncols=100)

        for batch_idx, (images, labels) in enumerate(pbar):
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())

            if batch_idx == 0:
                sample_images = images[:16].cpu()
                sample_true = labels[:16].cpu().numpy()
                sample_pred = predicted[:16].cpu().numpy()

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    accuracy = accuracy_score(all_labels, all_preds) * 100
    precision = precision_score(all_labels, all_preds, average='binary')
    recall = recall_score(all_labels, all_preds, average='binary')
    f1 = f1_score(all_labels, all_preds, average='binary')
    auc_roc = roc_auc_score(all_labels, all_probs)

    cm = confusion_matrix(all_labels, all_preds)

    class_report = classification_report(
        all_labels, all_preds, target_names=CLASS_NAMES, digits=4
    )

    fpr, tpr, _ = roc_curve(all_labels, all_probs)

    print(f"\n{'=' * 60}")
    print(f"TEST SET RESULTS")
    print(f"{'=' * 60}")
    print(f"  Accuracy:    {accuracy:.2f}%")
    print(f"  Precision:   {precision:.4f}")
    print(f"  Recall:      {recall:.4f}")
    print(f"  F1-Score:    {f1:.4f}")
    print(f"  AUC-ROC:     {auc_roc:.4f}")
    print(f"\nConfusion Matrix:")
    print(f"  {'':<12} Pred NORMAL  Pred PNEUMONIA")
    print(f"  {'True NORMAL':<12} {cm[0][0]:>11}  {cm[0][1]:>14}")
    print(f"  {'True PNEUM.':<12} {cm[1][0]:>11}  {cm[1][1]:>14}")
    print(f"\nClassification Report:")
    print(class_report)
    print(f"{'=' * 60}\n")

    if save_results:
        plot_confusion_matrix(cm, CLASS_NAMES)
        plot_roc_curve(fpr, tpr, auc_roc)

        if sample_images is not None:
            plot_sample_predictions(
                sample_images, sample_true, sample_pred,
                CLASS_NAMES, IMAGENET_MEAN, IMAGENET_STD
            )

        metrics = {
            'accuracy': round(accuracy, 4),
            'precision': round(float(precision), 4),
            'recall': round(float(recall), 4),
            'f1_score': round(float(f1), 4),
            'auc_roc': round(float(auc_roc), 4),
            'confusion_matrix': cm.tolist(),
            'total_test_samples': len(all_labels),
            'class_distribution': {
                CLASS_NAMES[0]: int(np.sum(all_labels == 0)),
                CLASS_NAMES[1]: int(np.sum(all_labels == 1)),
            }
        }
        save_metrics(metrics)

    return metrics


def generate_gradcam(model, test_loader, num_images=8, save_path=None):
    if save_path is None:
        save_path = os.path.join(RESULTS_DIR, "gradcam_heatmaps.png")

    try:
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    except ImportError:
        print("[WARNING] pytorch-grad-cam not installed. Skipping Grad-CAM.")
        print("         Install with: pip install pytorch-grad-cam")
        return

    model.eval()

    target_layer = None
    for name, module in model.model.features.named_modules():
        if 'denseblock4' in name and 'denselayer16' in name and 'conv2' in name:
            target_layer = module
            break

    if target_layer is None:
        target_layers = [model.model.features[-1]]
    else:
        target_layers = [target_layer]

    cam = GradCAM(model=model.model, target_layers=target_layers)

    images_list = []
    labels_list = []

    for images, labels in test_loader:
        for i in range(min(num_images - len(images_list), len(images))):
            images_list.append(images[i])
            labels_list.append(labels[i].item())
        if len(images_list) >= num_images:
            break

    fig, axes = plt.subplots(2, num_images // 2, figsize=(4 * (num_images // 2), 8))
    axes = axes.flatten()

    mean = np.array(IMAGENET_MEAN)
    std = np.array(IMAGENET_STD)

    for idx, (img_tensor, label) in enumerate(zip(images_list, labels_list)):
        input_tensor = img_tensor.unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            output = model(input_tensor)
            pred_class = output.argmax(dim=1).item()

        targets = [ClassifierOutputTarget(pred_class)]
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
        grayscale_cam = grayscale_cam[0, :]

        img_np = img_tensor.cpu().numpy().transpose(1, 2, 0)
        img_np = img_np * std + mean
        img_np = np.clip(img_np, 0, 1).astype(np.float32)

        cam_image = show_cam_on_image(img_np, grayscale_cam, use_rgb=True)

        axes[idx].imshow(cam_image)
        axes[idx].set_title(
            f"True: {CLASS_NAMES[label]} | Pred: {CLASS_NAMES[pred_class]}",
            fontsize=10, fontweight='bold',
            color='green' if label == pred_class else 'red'
        )
        axes[idx].axis('off')

    plt.suptitle("Grad-CAM: Model Attention Heatmaps",
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Grad-CAM heatmaps saved to {save_path}")


def load_and_evaluate(test_loader, model):
    if os.path.exists(BEST_MODEL_PATH):
        checkpoint = torch.load(BEST_MODEL_PATH, map_location=DEVICE, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"[INFO] Loaded best model from: {BEST_MODEL_PATH}")
        print(f"  Checkpoint Val AUC: {checkpoint.get('val_auc', 'N/A')}")
    else:
        print(f"[WARNING] No checkpoint found at {BEST_MODEL_PATH}. Using current weights.")

    metrics = evaluate_model(model, test_loader)
    generate_gradcam(model, test_loader)

    return metrics
