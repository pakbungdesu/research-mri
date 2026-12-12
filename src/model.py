from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from src import config


class OrdinalResNet18(nn.Module):
    """
    Single-hemisphere ordinal classifier using ResNet-18 + CORAL head.
    Freezes conv1, bn1, layer1, layer2, and layer3 by default to prevent overfitting,
    and locks frozen BatchNorm running statistics during training.
    """

    def __init__(self, num_classes=4, dropout=0.3, freeze_early=True):
        super().__init__()
        self.num_classes = num_classes
        self.freeze_early = freeze_early
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.frozen_prefixes = ("conv1", "bn1", "layer1", "layer2", "layer3")

        if self.freeze_early:
            for name, param in self.backbone.named_parameters():
                if name.startswith(self.frozen_prefixes):
                    param.requires_grad = False

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(in_features, 1, bias=False)
        self.biases = nn.Parameter(torch.tensor([1.5, 0.0, -1.5]))

    def train(self, mode=True):
        super().train(mode)
        if mode and self.freeze_early:
            for name, module in self.backbone.named_modules():
                if name.startswith(self.frozen_prefixes) and isinstance(module, nn.BatchNorm2d):
                    module.eval()
        return self

    def forward(self, x):
        feat = self.backbone(x)
        feat = self.dropout(feat)
        return self.fc(feat) + self.biases


class OrdinalRadImageNetResNet50(nn.Module):
    """
    RadImageNet-pretrained ResNet-50 with a CORAL ordinal head.
    Locks frozen BatchNorm running statistics during training.
    """

    def __init__(
        self,
        num_classes=4,
        dropout=0.3,
        freeze_early=True,
        weights_path=config.RADIMAGENET_WEIGHTS_PATH,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.freeze_early = freeze_early
        self.frozen_prefixes = ("0", "1", "4", "5", "6")

        weights_path = Path(weights_path)
        resnet = models.resnet50(weights=None)
        self.backbone = nn.Sequential(*list(resnet.children())[:9])

        if not weights_path.is_file():
            raise FileNotFoundError(
                f"RadImageNet weights not found: {weights_path}. "
                "Download the official PyTorch ResNet50 weights and save them "
                "at this path; see README.md."
            )
        self.backbone.load_state_dict(
            torch.load(weights_path, map_location="cpu", weights_only=True),
            strict=True,
        )

        if self.freeze_early:
            for name, param in self.backbone.named_parameters():
                if name.split(".", 1)[0] in self.frozen_prefixes:
                    param.requires_grad = False

        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(2048, 1, bias=False)
        self.biases = nn.Parameter(torch.tensor([1.5, 0.0, -1.5]))

    def train(self, mode=True):
        super().train(mode)
        if mode and self.freeze_early:
            for name, module in self.backbone.named_modules():
                if name.split(".", 1)[0] in self.frozen_prefixes and isinstance(module, nn.BatchNorm2d):
                    module.eval()
        return self

    def forward(self, x):
        feat = torch.flatten(self.backbone(x), 1)
        feat = self.dropout(feat)
        return self.fc(feat) + self.biases


class OrdinalBiomedCLIP(nn.Module):
    """
    BiomedCLIP ViT-B/16 with the last `unfreeze_blocks` transformer blocks unfrozen + CORAL head.
    Uses reduced dropout (0.25) to avoid severe signal attenuation in the 1D bottleneck.
    """

    def __init__(self, num_classes=4, dropout=0.25, unfreeze_blocks=2):
        super().__init__()
        import open_clip

        clip_model, _, _ = open_clip.create_model_and_transforms(
            "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        )
        self.visual = clip_model.visual

        # Freeze entire vision encoder first
        for param in self.visual.parameters():
            param.requires_grad = False

        # Unfreeze the last `unfreeze_blocks` transformer blocks + final norm/projection
        if unfreeze_blocks > 0 and hasattr(self.visual, "trunk"):
            for block in self.visual.trunk.blocks[-unfreeze_blocks:]:
                for param in block.parameters():
                    param.requires_grad = True
            if hasattr(self.visual.trunk, "norm"):
                for param in self.visual.trunk.norm.parameters():
                    param.requires_grad = True
        if hasattr(self.visual, "head"):
            for param in self.visual.head.parameters():
                param.requires_grad = True

        in_features = 512
        self.head = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 128),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(128, 1, bias=False),
        )
        self.biases = nn.Parameter(torch.tensor([1.0, 0.0, -1.0]))

    def forward(self, x):
        feat = self.visual(x)
        return self.head(feat) + self.biases


class CoralOrdinalLoss(nn.Module):
    """
    CORAL Ordinal Loss with support for both threshold-level `pos_weights`
    (to prevent minority threshold drift) and sample-level `class_weights`.
    """

    def __init__(self, num_classes=4, class_weights=None, pos_weights=None):
        super().__init__()
        self.num_classes = num_classes
        self.class_weights = class_weights
        self.pos_weights = pos_weights

    def forward(self, logits, targets):
        levels = torch.arange(self.num_classes - 1, device=targets.device).expand(
            targets.size(0), -1
        )
        binary_targets = (targets.unsqueeze(1) > levels).float()

        loss_matrix = F.binary_cross_entropy_with_logits(
            logits,
            binary_targets,
            pos_weight=self.pos_weights,
            reduction="none",
        )
        loss_per_sample = loss_matrix.sum(dim=1)

        if self.class_weights is not None:
            loss_per_sample = loss_per_sample * self.class_weights[targets]

        return loss_per_sample.mean()


def logits_to_predictions(logits, thresholds=None):
    """
    Converts CORAL logits to ordinal class predictions (0 to K-1).
    If `thresholds` (length K-1) is provided, applies custom cutoffs to the
    continuous expected score sum_k P(y > k).
    """
    probs = torch.sigmoid(logits)
    if thresholds is not None:
        scores = probs.sum(dim=1)
        thresh_tensor = torch.as_tensor(thresholds, dtype=scores.dtype, device=scores.device)
        return torch.bucketize(scores, thresh_tensor)
    return (probs > 0.5).sum(dim=1)
