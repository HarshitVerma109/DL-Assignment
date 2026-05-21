"""
Dataset module for Chest X-Ray Pneumonia Detection.
Handles data loading, transforms, augmentation, and train/val re-splitting.
"""

import os
import shutil
import random
import numpy as np
from PIL import Image

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms

from src.config import (
    TRAIN_DIR, VAL_DIR, TEST_DIR, DATA_DIR,
    IMAGE_SIZE, RESIZE_DIM, IMAGENET_MEAN, IMAGENET_STD,
    BATCH_SIZE, NUM_WORKERS, VAL_SPLIT_RATIO, SEED, KAGGLE_DATASET
)


def set_seed(seed=SEED):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def download_dataset():
    """
    Download the Chest X-Ray Pneumonia dataset from Kaggle.
    Requires the Kaggle API key to be set up (~/.kaggle/kaggle.json).
    """
    if os.path.exists(TRAIN_DIR) and len(os.listdir(TRAIN_DIR)) > 0:
        print("[INFO] Dataset already exists. Skipping download.")
        return

    print("[INFO] Downloading Chest X-Ray Pneumonia dataset from Kaggle...")
    os.makedirs(DATA_DIR, exist_ok=True)

    try:
        import kaggle
        kaggle.api.authenticate()
        kaggle.api.dataset_download_files(
            KAGGLE_DATASET,
            path=os.path.join(DATA_DIR, ".."),
            unzip=True
        )
        print("[INFO] Dataset downloaded and extracted successfully.")
    except Exception as e:
        print(f"[ERROR] Failed to download dataset: {e}")
        print("[INFO] Please download manually from:")
        print("       https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia")
        print(f"       Extract to: {DATA_DIR}")
        raise


def resplit_validation(val_ratio=VAL_SPLIT_RATIO, seed=SEED):
    """
    Re-split the dataset: move val_ratio of training data to validation.
    The original Kaggle val set has only 16 images, which is too small.
    This creates a proper validation split (~520 images).
    """
    val_normal = os.path.join(VAL_DIR, "NORMAL")
    val_pneumonia = os.path.join(VAL_DIR, "PNEUMONIA")

    if os.path.exists(val_normal) and os.path.exists(val_pneumonia):
        val_count = len(os.listdir(val_normal)) + len(os.listdir(val_pneumonia))
        if val_count > 100:
            print(f"[INFO] Validation set already re-split ({val_count} images). Skipping.")
            return

    print("[INFO] Re-splitting: moving {:.0%} of train data to validation...".format(val_ratio))
    random.seed(seed)

    for class_name in ["NORMAL", "PNEUMONIA"]:
        train_class_dir = os.path.join(TRAIN_DIR, class_name)
        val_class_dir = os.path.join(VAL_DIR, class_name)
        os.makedirs(val_class_dir, exist_ok=True)

        images = sorted(os.listdir(train_class_dir))
        images = [f for f in images if f.lower().endswith(('.jpeg', '.jpg', '.png'))]
        n_val = int(len(images) * val_ratio)

        random.shuffle(images)
        val_images = images[:n_val]

        for img_name in val_images:
            src = os.path.join(train_class_dir, img_name)
            dst = os.path.join(val_class_dir, img_name)
            shutil.move(src, dst)

        print(f"  {class_name}: moved {len(val_images)} images to val")

    print("[INFO] Re-split complete.")


def get_transforms():
    """
    Returns train and test/val transforms.

    Train transforms include augmentation to combat overfitting and class imbalance.
    Val/Test transforms only resize and normalize.
    """
    train_transform = transforms.Compose([
        transforms.Resize(RESIZE_DIM),
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    val_test_transform = transforms.Compose([
        transforms.Resize(RESIZE_DIM),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    return train_transform, val_test_transform


def get_class_weights(dataset):
    """
    Compute class weights inversely proportional to class frequency.
    Used to handle the Normal vs. Pneumonia class imbalance.
    """
    targets = [sample[1] for sample in dataset.samples]
    class_counts = np.bincount(targets)
    total = len(targets)
    class_weights = total / (len(class_counts) * class_counts)
    return torch.FloatTensor(class_weights)


def get_weighted_sampler(dataset):
    """
    Create a WeightedRandomSampler for balanced training batches.
    Oversamples the minority class to ensure equal representation.
    """
    targets = [sample[1] for sample in dataset.samples]
    class_counts = np.bincount(targets)
    weights_per_class = 1.0 / class_counts
    sample_weights = [weights_per_class[t] for t in targets]
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    return sampler


def get_dataloaders():
    """
    Create train, validation, and test dataloaders.

    Returns:
        train_loader, val_loader, test_loader, class_weights
    """
    set_seed()

    train_transform, val_test_transform = get_transforms()

    train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
    val_dataset = datasets.ImageFolder(VAL_DIR, transform=val_test_transform)
    test_dataset = datasets.ImageFolder(TEST_DIR, transform=val_test_transform)

    class_weights = get_class_weights(train_dataset)

    train_sampler = get_weighted_sampler(train_dataset)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=train_sampler,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    print("\n" + "=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)
    print(f"  Training samples:   {len(train_dataset):,}")
    print(f"  Validation samples: {len(val_dataset):,}")
    print(f"  Test samples:       {len(test_dataset):,}")
    print(f"  Classes:            {train_dataset.classes}")
    print(f"  Class weights:      {class_weights.numpy()}")
    print("=" * 60 + "\n")

    return train_loader, val_loader, test_loader, class_weights
