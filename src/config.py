"""
Configuration file for DenseNet-121 Pneumonia Detection.
All hyperparameters, paths, and settings in one place.
"""

import os
import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "chest_xray")
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR = os.path.join(DATA_DIR, "val")
TEST_DIR = os.path.join(DATA_DIR, "test")
WEIGHTS_DIR = os.path.join(BASE_DIR, "weights")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(WEIGHTS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

KAGGLE_DATASET = "paultimothymooney/chest-xray-pneumonia"
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
NUM_CLASSES = 2
VAL_SPLIT_RATIO = 0.1

IMAGE_SIZE = 224
RESIZE_DIM = 256
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

PHASE1_EPOCHS = 5
PHASE1_LR = 1e-3

PHASE2_EPOCHS = 20
PHASE2_LR = 1e-4

BATCH_SIZE = 32
NUM_WORKERS = 4
WEIGHT_DECAY = 1e-4

SCHEDULER_T0 = 5
SCHEDULER_TMULT = 2

EARLY_STOPPING_PATIENCE = 7

MODEL_NAME = "densenet121"
BEST_MODEL_PATH = os.path.join(WEIGHTS_DIR, "densenet121_pneumonia_best.pth")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEED = 42
