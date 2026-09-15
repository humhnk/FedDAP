# Simple CNN for MNIST and CIFAR-10 experiments.
# Two variants: SmallCNN (MNIST) and MediumCNN (CIFAR-10/100).

import torch
import torch.nn as nn
import torch.nn.functional as F


class SmallCNN(nn.Module):
    """Lightweight CNN for MNIST (1x28x28 input), feature dim=128."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.num_classes = num_classes
        self.feature_dim = 128

        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),         # 14x14
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),         # 7x7
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, self.feature_dim),
            nn.ReLU(),
        )
        self.classifier = nn.Linear(self.feature_dim, num_classes)

    def forward(self, x):
        feat = self.encoder(x)
        out = self.classifier(feat)
        return out

    def extract_features(self, x):
        """Return normalized feature vector for prototype computation."""
        feat = self.encoder(x)
        return F.normalize(feat, dim=1)


class MediumCNN(nn.Module):
    """Medium CNN for CIFAR-10/100 (3x32x32 input), feature dim=256."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.num_classes = num_classes
        self.feature_dim = 256

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),         # 16x16
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),         # 8x8
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), # 1x1
            nn.Flatten(),
            nn.Linear(256, self.feature_dim),
            nn.ReLU(),
        )
        self.classifier = nn.Linear(self.feature_dim, num_classes)

    def forward(self, x):
        feat = self.encoder(x)
        out = self.classifier(feat)
        return out

    def extract_features(self, x):
        """Return normalized feature vector for prototype computation."""
        feat = self.encoder(x)
        return F.normalize(feat, dim=1)


def get_model(dataset: str, num_classes: int) -> nn.Module:
    """Factory function to get model by dataset name."""
    if dataset in ("mnist", "femnist", "fmnist"):
        return SmallCNN(num_classes=num_classes)
    elif dataset in ("cifar10", "cifar100"):
        return MediumCNN(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
