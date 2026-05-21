# Pneumonia Detection from Chest X-Rays Using DenseNet-121

**Deep Learning Assignment** — Team: 23BCS036, 23BCS049, 23BCS021

## About

A DenseNet-121 based classifier that detects **Pneumonia** from pediatric chest X-ray images using transfer learning from ImageNet.

- **Dataset:** [Chest X-Ray Pneumonia](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) (5,856 images)
- **Architecture:** DenseNet-121 with custom classifier head
- **Training:** Two-phase — freeze features first, then fine-tune deeper layers

## Results

| Metric | Score |
|--------|-------|
| Accuracy | 86.70% |
| Precision | 0.8344 |
| Recall | 0.9821 |
| F1-Score | 0.9022 |
| AUC-ROC | 0.8847 |

## How to Run

```bash
pip install -r requirements.txt
python main.py
```

## Project Structure

```
├── main.py              # Entry point
├── src/
│   ├── config.py        # Hyperparameters
│   ├── dataset.py       # Data loading & augmentation
│   ├── model.py         # DenseNet-121 model
│   ├── train.py         # Training pipeline
│   ├── evaluate.py      # Evaluation & Grad-CAM
│   └── utils.py         # Helpers & plotting
├── weights/             # Trained model (.pth)
├── results/             # Plots & metrics
└── requirements.txt
```

## Technologies

PyTorch, torchvision, scikit-learn, matplotlib, pytorch-grad-cam
