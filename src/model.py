import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class OrdinalResNet18(nn.Module):
    """
    Single-hemisphere ordinal classifier using ResNet-18 + CORAL head.
    Outputs K-1 cumulative logits: P(y > 0), P(y > 1), P(y > 2).
    """

    def __init__(self, num_classes=4, dropout=0.5, freeze_early=True):
        super().__init__()
        self.num_classes = num_classes
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        if freeze_early:
            for name, param in self.backbone.named_parameters():
                if any(name.startswith(layer) for layer in ["conv1", "bn1", "layer1", "layer2"]):
                    param.requires_grad = False

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        self.dropout = nn.Dropout(p=dropout)
        # CORAL shares a single weight vector across K-1 thresholds with distinct biases
        self.fc = nn.Linear(in_features, 1, bias=False)
        self.biases = nn.Parameter(torch.zeros(num_classes - 1))

    def forward(self, x):
        feat = self.backbone(x)
        feat = self.dropout(feat)
        logits = self.fc(feat) + self.biases  # Shape: [B, num_classes - 1]
        return logits


class CoralOrdinalLoss(nn.Module):
    """Binary cross-entropy loss over cumulative ordinal thresholds with optional class weights."""

    def __init__(self, num_classes=4, class_weights=None):
        super().__init__()
        self.num_classes = num_classes
        self.class_weights = class_weights

    def forward(self, logits, targets):
        # Convert integer labels (0..3) into binary cumulative levels: e.g. 2 -> [1, 1, 0]
        levels = torch.arange(self.num_classes - 1, device=targets.device).expand(targets.size(0), -1)
        binary_targets = (targets.unsqueeze(1) > levels).float()

        loss_per_sample = F.binary_cross_entropy_with_logits(
            logits, binary_targets, reduction="none"
        ).sum(dim=1)

        if self.class_weights is not None:
            sample_weights = self.class_weights[targets]
            loss_per_sample = loss_per_sample * sample_weights

        return loss_per_sample.mean()


def logits_to_predictions(logits):
    """Converts CORAL logits [B, K-1] into discrete class predictions [0..K-1]."""
    probs = torch.sigmoid(logits)
    return (probs > 0.5).sum(dim=1)