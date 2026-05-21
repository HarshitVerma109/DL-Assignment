"""
Utility functions for training, evaluation, and visualization.
"""

import os
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import timedelta

from src.config import RESULTS_DIR


class EarlyStopping:
    def __init__(self, patience=7, min_delta=1e-4, mode='min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, metric):
        if self.best_score is None:
            self.best_score = metric
            return False

        if self.mode == 'min':
            improved = metric < (self.best_score - self.min_delta)
        else:
            improved = metric > (self.best_score + self.min_delta)

        if improved:
            self.best_score = metric
            self.counter = 0
        else:
            self.counter += 1
            print(f"  [EarlyStopping] No improvement for {self.counter}/{self.patience} epochs")
            if self.counter >= self.patience:
                self.early_stop = True
                print("  [EarlyStopping] TRIGGERED — Stopping training.")
                return True

        return False


class MetricTracker:
    def __init__(self):
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'val_auc': [],
            'lr': [],
        }
        self.start_time = None
        self.epoch_times = []

    def start_training(self):
        self.start_time = time.time()

    def update(self, epoch_metrics):
        for key, value in epoch_metrics.items():
            if key in self.history:
                self.history[key].append(value)

    def get_total_time(self):
        if self.start_time:
            elapsed = time.time() - self.start_time
            return str(timedelta(seconds=int(elapsed)))
        return "N/A"

    def save(self, filepath=None):
        if filepath is None:
            filepath = os.path.join(RESULTS_DIR, "training_history.json")

        serializable = {}
        for key, values in self.history.items():
            serializable[key] = [float(v) if v is not None else None for v in values]

        with open(filepath, 'w') as f:
            json.dump(serializable, f, indent=2)
        print(f"[INFO] Training history saved to {filepath}")


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def plot_training_curves(history, save_path=None):
    if save_path is None:
        save_path = os.path.join(RESULTS_DIR, "training_curves.png")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(history['train_loss']) + 1)

    axes[0].plot(epochs, history['train_loss'], 'b-o', label='Train Loss',
                 markersize=3, linewidth=1.5)
    axes[0].plot(epochs, history['val_loss'], 'r-o', label='Val Loss',
                 markersize=3, linewidth=1.5)
    axes[0].set_title('Training & Validation Loss', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history['train_acc'], 'b-o', label='Train Accuracy',
                 markersize=3, linewidth=1.5)
    axes[1].plot(epochs, history['val_acc'], 'r-o', label='Val Accuracy',
                 markersize=3, linewidth=1.5)
    axes[1].set_title('Training & Validation Accuracy', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Training curves saved to {save_path}")


def plot_confusion_matrix(cm, class_names, save_path=None):
    if save_path is None:
        save_path = os.path.join(RESULTS_DIR, "confusion_matrix.png")

    fig, ax = plt.subplots(figsize=(8, 6))

    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=class_names, yticklabels=class_names,
        ax=ax, annot_kws={'size': 16},
        cbar_kws={'shrink': 0.8}
    )

    ax.set_title('Confusion Matrix', fontsize=16, fontweight='bold', pad=15)
    ax.set_xlabel('Predicted Label', fontsize=13, labelpad=10)
    ax.set_ylabel('True Label', fontsize=13, labelpad=10)
    ax.tick_params(axis='both', labelsize=12)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Confusion matrix saved to {save_path}")


def plot_roc_curve(fpr, tpr, auc_score, save_path=None):
    if save_path is None:
        save_path = os.path.join(RESULTS_DIR, "roc_curve.png")

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(fpr, tpr, color='#2196F3', lw=2.5,
            label=f'ROC Curve (AUC = {auc_score:.4f})')
    ax.plot([0, 1], [0, 1], color='gray', lw=1.5, linestyle='--',
            label='Random Classifier')

    ax.fill_between(fpr, tpr, alpha=0.15, color='#2196F3')

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=13, labelpad=10)
    ax.set_ylabel('True Positive Rate', fontsize=13, labelpad=10)
    ax.set_title('Receiver Operating Characteristic (ROC) Curve',
                 fontsize=14, fontweight='bold', pad=15)
    ax.legend(loc='lower right', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis='both', labelsize=11)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[INFO] ROC curve saved to {save_path}")


def plot_sample_predictions(images, true_labels, pred_labels, class_names,
                            mean, std, save_path=None, n_samples=16):
    if save_path is None:
        save_path = os.path.join(RESULTS_DIR, "sample_predictions.png")

    n_samples = min(n_samples, len(images))
    n_cols = 4
    n_rows = (n_samples + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
    axes = axes.flatten()

    mean = np.array(mean)
    std = np.array(std)

    for i in range(n_samples):
        img = images[i].cpu().numpy().transpose(1, 2, 0)
        img = img * std + mean
        img = np.clip(img, 0, 1)

        true_label = class_names[true_labels[i]]
        pred_label = class_names[pred_labels[i]]
        correct = true_label == pred_label

        axes[i].imshow(img)
        axes[i].set_title(
            f"True: {true_label}\nPred: {pred_label}",
            fontsize=10, fontweight='bold',
            color='green' if correct else 'red'
        )
        axes[i].axis('off')

    for j in range(n_samples, len(axes)):
        axes[j].axis('off')

    plt.suptitle("Sample Predictions", fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Sample predictions saved to {save_path}")


def save_metrics(metrics_dict, save_path=None):
    if save_path is None:
        save_path = os.path.join(RESULTS_DIR, "metrics.json")

    with open(save_path, 'w') as f:
        json.dump(metrics_dict, f, indent=2)
    print(f"[INFO] Metrics saved to {save_path}")


def format_time(seconds):
    return str(timedelta(seconds=int(seconds)))
