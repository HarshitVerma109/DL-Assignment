"""
Main entry point for DenseNet-121 Pneumonia Detection.
Runs the complete pipeline: Download → Re-split → Train → Evaluate.

Usage:
    python main.py                  # Full pipeline
    python main.py --eval-only      # Evaluate only (requires trained weights)
    python main.py --download-only  # Download dataset only
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import DEVICE, BEST_MODEL_PATH
from src.dataset import set_seed, download_dataset, resplit_validation, get_dataloaders
from src.model import build_model
from src.train import train_model
from src.evaluate import load_and_evaluate


def main():
    parser = argparse.ArgumentParser(
        description="DenseNet-121 Pneumonia Detection from Chest X-Rays"
    )
    parser.add_argument(
        '--eval-only', action='store_true',
        help='Skip training and only run evaluation (requires saved weights)'
    )
    parser.add_argument(
        '--download-only', action='store_true',
        help='Only download and prepare the dataset'
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  DenseNet-121 Pneumonia Detection")
    print("  Team: 23BCS036, 23BCS049, 23BCS021")
    print(f"  Device: {DEVICE}")
    print("=" * 60)

    set_seed()

    print("\n[STEP 1] Preparing Dataset...")
    download_dataset()
    resplit_validation()

    if args.download_only:
        print("\n[DONE] Dataset downloaded and prepared. Exiting.")
        return

    print("\n[STEP 2] Creating DataLoaders...")
    train_loader, val_loader, test_loader, class_weights = get_dataloaders()

    print("\n[STEP 3] Building DenseNet-121 Model...")
    model = build_model(pretrained=True)

    if not args.eval_only:
        print("\n[STEP 4] Training Model...")
        model, tracker = train_model(train_loader, val_loader, model, class_weights)

    print("\n[STEP 5] Evaluating on Test Set...")
    metrics = load_and_evaluate(test_loader, model)

    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE!")
    print(f"  Results saved to: results/")
    print(f"  Model weights: {BEST_MODEL_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
