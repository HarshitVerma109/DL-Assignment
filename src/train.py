"""
Training pipeline for DenseNet-121 Pneumonia Detection.
Two-phase training: classifier head first, then fine-tuning deeper layers.
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from tqdm import tqdm
import numpy as np
from sklearn.metrics import roc_auc_score

from src.config import (
    DEVICE, BEST_MODEL_PATH,
    PHASE1_EPOCHS, PHASE1_LR,
    PHASE2_EPOCHS, PHASE2_LR,
    WEIGHT_DECAY, SCHEDULER_T0, SCHEDULER_TMULT,
    EARLY_STOPPING_PATIENCE
)
from src.utils import (
    EarlyStopping, MetricTracker, AverageMeter,
    plot_training_curves, format_time
)


def train_one_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    loss_meter = AverageMeter()
    correct = 0
    total = 0

    pbar = tqdm(train_loader, desc="  Training", leave=False, ncols=100)

    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        loss_meter.update(loss.item(), images.size(0))
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        pbar.set_postfix({
            'loss': f'{loss_meter.avg:.4f}',
            'acc': f'{100 * correct / total:.1f}%'
        })

    accuracy = 100 * correct / total
    return loss_meter.avg, accuracy


def validate(model, val_loader, criterion, device):
    model.eval()
    loss_meter = AverageMeter()
    correct = 0
    total = 0
    all_probs = []
    all_labels = []

    with torch.no_grad():
        pbar = tqdm(val_loader, desc="  Validation", leave=False, ncols=100)

        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss_meter.update(loss.item(), images.size(0))
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            probs = torch.softmax(outputs, dim=1)[:, 1]
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = 100 * correct / total

    try:
        auc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        auc = 0.0

    return loss_meter.avg, accuracy, auc


def train_phase(model, train_loader, val_loader, criterion, optimizer,
                scheduler, num_epochs, phase_name, tracker, early_stopping):
    print(f"\n{'#' * 60}")
    print(f"  {phase_name}")
    print(f"  Epochs: {num_epochs} | LR: {optimizer.param_groups[0]['lr']:.1e}")
    print(f"{'#' * 60}\n")

    best_val_auc = 0.0

    for epoch in range(1, num_epochs + 1):
        epoch_start = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, DEVICE
        )

        val_loss, val_acc, val_auc = validate(
            model, val_loader, criterion, DEVICE
        )

        if scheduler is not None:
            scheduler.step()

        epoch_time = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]['lr']

        print(f"  Epoch [{epoch}/{num_epochs}] "
              f"| Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% "
              f"| Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% "
              f"| Val AUC: {val_auc:.4f} "
              f"| LR: {current_lr:.2e} | Time: {format_time(epoch_time)}")

        tracker.update({
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'val_auc': val_auc,
            'lr': current_lr,
        })

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
                'val_auc': val_auc,
                'phase': phase_name,
            }, BEST_MODEL_PATH)
            print(f"  ★ Best model saved! (Val AUC: {val_auc:.4f})")

        if early_stopping(val_loss):
            break

    return best_val_auc


def train_model(train_loader, val_loader, model, class_weights):
    tracker = MetricTracker()
    tracker.start_training()

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE))

    model.freeze_features()

    optimizer_phase1 = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=PHASE1_LR,
        weight_decay=WEIGHT_DECAY
    )

    scheduler_phase1 = CosineAnnealingWarmRestarts(
        optimizer_phase1, T_0=SCHEDULER_T0, T_mult=SCHEDULER_TMULT
    )

    early_stopping_phase1 = EarlyStopping(
        patience=EARLY_STOPPING_PATIENCE, mode='min'
    )

    train_phase(
        model, train_loader, val_loader, criterion,
        optimizer_phase1, scheduler_phase1,
        PHASE1_EPOCHS, "PHASE 1: Classifier Head Training",
        tracker, early_stopping_phase1
    )

    model.unfreeze_deep_layers()

    optimizer_phase2 = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=PHASE2_LR,
        weight_decay=WEIGHT_DECAY
    )

    scheduler_phase2 = CosineAnnealingWarmRestarts(
        optimizer_phase2, T_0=SCHEDULER_T0, T_mult=SCHEDULER_TMULT
    )

    early_stopping_phase2 = EarlyStopping(
        patience=EARLY_STOPPING_PATIENCE, mode='min'
    )

    train_phase(
        model, train_loader, val_loader, criterion,
        optimizer_phase2, scheduler_phase2,
        PHASE2_EPOCHS, "PHASE 2: Fine-Tuning (DenseBlock3 + DenseBlock4)",
        tracker, early_stopping_phase2
    )

    print(f"\n{'=' * 60}")
    print(f"TRAINING COMPLETE")
    print(f"{'=' * 60}")
    print(f"  Total training time: {tracker.get_total_time()}")

    checkpoint = torch.load(BEST_MODEL_PATH, map_location=DEVICE, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"  Best model loaded from: {BEST_MODEL_PATH}")
    print(f"  Best Val AUC: {checkpoint['val_auc']:.4f}")
    print(f"  Best Val Acc: {checkpoint['val_acc']:.2f}%")
    print(f"{'=' * 60}\n")

    tracker.save()
    plot_training_curves(tracker.history)

    return model, tracker
