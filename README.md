# Pneumonia Detection from Chest X-Rays Using DenseNet-121

> **Deep Learning Assignment #5**
> Team: 23BCS036 | 23BCS049 | 23BCS021

## Overview

This project implements a **DenseNet-121** based deep learning model for binary classification of chest X-ray images into **Normal** and **Pneumonia** categories. The model leverages **transfer learning** from ImageNet and employs a two-phase training strategy for optimal performance.

### Key Features
- **DenseNet-121 Architecture**: Dense connections where each layer receives feature maps from all preceding layers, enabling maximum feature reuse
- **Transfer Learning**: ImageNet pre-trained weights with two-phase fine-tuning
- **Comprehensive Evaluation**: Accuracy, Precision, Recall, F1-Score, AUC-ROC, Confusion Matrix
- **Grad-CAM Visualization**: Visual explainability showing which regions of X-rays the model focuses on
- **Class Imbalance Handling**: Weighted loss function and weighted random sampling

## Dataset

**Chest X-Ray Images (Pneumonia)** — [Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

| Split | Normal | Pneumonia | Total |
|-------|--------|-----------|-------|
| Train | ~1,200 | ~3,500 | ~4,700 |
| Val | ~130 | ~390 | ~520 |
| Test | 234 | 390 | 624 |

> **Note**: The validation set has been re-split from the training data (10%) since the original Kaggle val set contains only 16 images.

## Architecture

```
DenseNet-121
├── Features (Pre-trained, ImageNet)
│   ├── Conv0 (7×7, stride 2) + BN + ReLU + MaxPool
│   ├── DenseBlock1 (6 layers, k=32)
│   ├── Transition1 (1×1 conv + 2×2 avg pool)
│   ├── DenseBlock2 (12 layers, k=32)
│   ├── Transition2
│   ├── DenseBlock3 (24 layers, k=32)  ← Unfrozen in Phase 2
│   ├── Transition3
│   ├── DenseBlock4 (16 layers, k=32)  ← Unfrozen in Phase 2
│   └── BatchNorm (final)
└── Classifier (Custom)
    ├── Linear(1024, 512) + BN + ReLU + Dropout(0.4)
    ├── Linear(512, 256) + BN + ReLU + Dropout(0.3)
    └── Linear(256, 2)
```

## Project Structure

```
DL Assignment/
├── main.py                  # Entry point (full pipeline)
├── src/
│   ├── config.py            # Hyperparameters & paths
│   ├── dataset.py           # Data loading & augmentation
│   ├── model.py             # DenseNet-121 architecture
│   ├── train.py             # Two-phase training loop
│   ├── evaluate.py          # Metrics, plots, Grad-CAM
│   └── utils.py             # Helpers & visualization
├── notebooks/
│   └── DenseNet121_Pneumonia.ipynb  # Colab-ready notebook
├── paper/
│   └── main.tex             # IEEE-format research paper
├── weights/                 # Saved model weights (.pth)
├── results/                 # Generated plots & metrics
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Setup Kaggle API
```bash
# Place your kaggle.json in ~/.kaggle/
pip install kaggle
kaggle datasets download -d paultimothymooney/chest-xray-pneumonia
```

### 3. Run Full Pipeline
```bash
python main.py
```

### 4. Evaluate Only (with pre-trained weights)
```bash
python main.py --eval-only
```

### 5. Run on Google Colab
Open the notebook in `notebooks/DenseNet121_Pneumonia.ipynb` and run all cells.

## Training Strategy

| Phase | Layers Trained | Learning Rate | Epochs | Optimizer |
|-------|---------------|---------------|--------|-----------|
| Phase 1 | Classifier head only | 1e-3 | 5 | AdamW |
| Phase 2 | DenseBlock3 + DenseBlock4 + Classifier | 1e-4 | 20 | AdamW |

- **Scheduler**: CosineAnnealingWarmRestarts (T₀=5, T_mult=2)
- **Early Stopping**: Patience = 7 epochs
- **Loss**: CrossEntropyLoss with class weights

## Results

Results will be saved to the `results/` directory after training:
- `confusion_matrix.png` — Confusion matrix heatmap
- `roc_curve.png` — ROC curve with AUC score
- `training_curves.png` — Loss & accuracy over epochs
- `sample_predictions.png` — Grid of test predictions
- `gradcam_heatmaps.png` — Grad-CAM attention maps
- `metrics.json` — All numeric metrics

## Technologies Used

- **Framework**: PyTorch 2.0+
- **Model**: torchvision DenseNet-121
- **Visualization**: Matplotlib, Seaborn
- **Explainability**: pytorch-grad-cam
- **Metrics**: scikit-learn

## References

1. Huang, G., et al. "Densely Connected Convolutional Networks." CVPR 2017.
2. Rajpurkar, P., et al. "CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays." 2017.
3. Kermany, D., et al. "Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning." Cell, 2018.

## License

This project is for academic purposes — Deep Learning Course Assignment.

---

*Built with ❤️ by Team 23BCS036, 23BCS049, 23BCS021*
