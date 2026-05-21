"""
DenseNet-121 Model for Pneumonia Detection.

Transfer Learning Strategy:
- Phase 1: Freeze all feature layers, train only the custom classifier head.
- Phase 2: Unfreeze DenseBlock3 + DenseBlock4 for fine-tuning.
"""

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import DenseNet121_Weights

from src.config import NUM_CLASSES, DEVICE


class PneumoniaDenseNet121(nn.Module):
    """DenseNet-121 with custom classifier head for binary pneumonia detection."""

    def __init__(self, num_classes=NUM_CLASSES, pretrained=True):
        super(PneumoniaDenseNet121, self).__init__()

        if pretrained:
            self.model = models.densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1)
            print("[INFO] Loaded DenseNet-121 with ImageNet pre-trained weights.")
        else:
            self.model = models.densenet121(weights=None)
            print("[INFO] Loaded DenseNet-121 without pre-trained weights.")

        num_features = self.model.classifier.in_features

        self.model.classifier = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.4),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(256, num_classes)
        )

        self._initialize_classifier()

    def _initialize_classifier(self):
        for m in self.model.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.model(x)

    def freeze_features(self):
        for param in self.model.features.parameters():
            param.requires_grad = False
        print("[INFO] Feature layers FROZEN. Training classifier head only.")

    def unfreeze_deep_layers(self):
        for param in self.model.features.parameters():
            param.requires_grad = False

        layers_to_unfreeze = ['denseblock3', 'transition3', 'denseblock4', 'norm5']

        for name, param in self.model.features.named_parameters():
            for layer_name in layers_to_unfreeze:
                if layer_name in name:
                    param.requires_grad = True
                    break

        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        print(f"[INFO] DenseBlock3 + DenseBlock4 UNFROZEN.")
        print(f"[INFO] Trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.1f}%)")

    def get_features_module(self):
        return self.model.features

    def get_classifier_module(self):
        return self.model.classifier


def build_model(pretrained=True):
    model = PneumoniaDenseNet121(num_classes=NUM_CLASSES, pretrained=pretrained)
    model = model.to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n{'=' * 60}")
    print(f"MODEL SUMMARY: DenseNet-121")
    print(f"{'=' * 60}")
    print(f"  Total parameters:     {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Device:               {DEVICE}")
    print(f"{'=' * 60}\n")

    return model
