import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class OrdinalResNet18(nn.Module):
    """
    Single-hemisphere ordinal classifier using ResNet-18 + CORAL head.
    Freezes conv1, bn1, layer1, layer2, and layer3 by default to prevent overfitting.
    """

    def __init__(self, num_classes=4, dropout=0.5, freeze_early=True):
        super().__init__()
        self.num_classes = num_classes
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        if freeze_early:
            frozen_prefixes = ("conv1", "bn1", "layer1", "layer2", "layer3")
            for name, param in self.backbone.named_parameters():
                if name.startswith(frozen_prefixes):
                    param.requires_grad = False

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(in_features, 1, bias=False)
        self.biases = nn.Parameter(torch.tensor([1.5, 0.0, -1.5]))

    def forward(self, x):
        feat = self.backbone(x)
        feat = self.dropout(feat)
        return self.fc(feat) + self.biases


class OrdinalBiomedCLIP(nn.Module):
    """
    Frozen BiomedCLIP ViT-B/16 image encoder + regularized linear CORAL head.
    Requires: pip install open_clip_torch
    """

    def __init__(self, num_classes=4, dropout=0.5):
        super().__init__()
        import open_clip

        clip_model, _, _ = open_clip.create_model_and_transforms(
            "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        )
        self.visual = clip_model.visual
        for param in self.visual.parameters():
            param.requires_grad = False

        # ViT-B/16 projection output dim for BiomedCLIP is 512
        in_features = 512
        self.norm = nn.LayerNorm(in_features)
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(in_features, 1, bias=False)
        self.biases = nn.Parameter(torch.tensor([1.5, 0.0, -1.5]))

    def forward(self, x):
        with torch.no_grad():
            feat = self.visual(x)
        feat = self.norm(feat)
        feat = self.dropout(feat)
        return self.fc(feat) + self.biases


class CoralOrdinalLoss(nn.Module):
    def __init__(self, num_classes=4, class_weights=None):
        super().__init__()
        self.num_classes = num_classes
        self.class_weights = class_weights

    def forward(self, logits, targets):
        levels = torch.arange(self.num_classes - 1, device=targets.device).expand(targets.size(0), -1)
        binary_targets = (targets.unsqueeze(1) > levels).float()

        loss_per_sample = F.binary_cross_entropy_with_logits(
            logits, binary_targets, reduction="none"
        ).sum(dim=1)

        if self.class_weights is not None:
            loss_per_sample = loss_per_sample * self.class_weights[targets]

        return loss_per_sample.mean()


def logits_to_predictions(logits):
    probs = torch.sigmoid(logits)
    return (probs > 0.5).sum(dim=1)