from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from src import config

VALID_LOSS_TYPES = ("coral", "corn", "soft_ce", "regression")


def _validate_num_classes(num_classes):
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}")


def _init_coral_biases(num_classes, span=1.5):
    _validate_num_classes(num_classes)
    return torch.linspace(span, -span, steps=num_classes - 1, dtype=torch.float32)


def _freeze_early_batchnorm(backbone, frozen_prefixes, use_first_token=False):
    for name, module in backbone.named_modules():
        key = name.split(".", 1)[0] if use_first_token else name
        matched = key in frozen_prefixes if use_first_token else name.startswith(frozen_prefixes)
        if matched and isinstance(module, nn.BatchNorm2d):
            module.eval()


class OrdinalHead(nn.Module):
    """
    Flexible ordinal output head supporting:
    - 'coral': shared-weight rank-consistent cumulative logits (K-1 outputs)
    - 'corn': unconstrained conditional cumulative logits (K-1 outputs)
    - 'soft_ce': K class logits for soft ordinal cross-entropy
    - 'regression': 1 continuous score output
    Optionally concatenates scalar metadata features (e.g., side, slice_norm).
    """

    def __init__(
        self,
        in_features,
        num_classes=4,
        dropout=0.3,
        loss_type="coral",
        bias_span=1.5,
        hidden_dim=None,
        use_layernorm=False,
        meta_dim=0,
    ):
        super().__init__()
        _validate_num_classes(num_classes)
        if loss_type not in VALID_LOSS_TYPES:
            raise ValueError(f"Unknown loss_type={loss_type!r}. Choose from {VALID_LOSS_TYPES}")

        self.num_classes = num_classes
        self.loss_type = loss_type
        self.meta_dim = meta_dim

        total_in = in_features + meta_dim
        layers = []
        if use_layernorm:
            layers.append(nn.LayerNorm(total_in))
        layers.append(nn.Dropout(p=dropout))
        if hidden_dim is not None:
            layers.extend([
                nn.Linear(total_in, hidden_dim),
                nn.GELU(),
                nn.Dropout(p=dropout),
            ])
            proj_in = hidden_dim
        else:
            proj_in = total_in
        self.trunk = nn.Sequential(*layers)

        if loss_type == "coral":
            self.fc = nn.Linear(proj_in, 1, bias=False)
            self.biases = nn.Parameter(_init_coral_biases(num_classes, span=bias_span))
        elif loss_type == "corn":
            self.fc = nn.Linear(proj_in, num_classes - 1, bias=True)
            self.biases = None
        elif loss_type == "soft_ce":
            self.fc = nn.Linear(proj_in, num_classes, bias=True)
            self.biases = None
        else:  # regression
            self.fc = nn.Linear(proj_in, 1, bias=True)
            self.biases = None

    def forward(self, feat, meta=None):
        if self.meta_dim > 0:
            if meta is None:
                raise ValueError(f"Expected metadata tensor of dim {self.meta_dim}, got None")
            feat = torch.cat([feat, meta.to(dtype=feat.dtype)], dim=1)
        h = self.trunk(feat)
        out = self.fc(h)
        if self.biases is not None:
            return out + self.biases
        return out


class OrdinalResNet18(nn.Module):
    """
    Single-hemisphere ordinal classifier using ResNet-18 + configurable ordinal head.
    Freezes conv1, bn1, layer1, layer2, and layer3 by default to prevent overfitting,
    and locks frozen BatchNorm running statistics during training.
    """

    def __init__(
        self,
        num_classes=4,
        dropout=0.3,
        freeze_early=True,
        pretrained=True,
        loss_type="coral",
        meta_dim=0,
        aux_tasks=None,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.freeze_early = freeze_early
        self.loss_type = loss_type
        self.frozen_prefixes = ("conv1", "bn1", "layer1", "layer2", "layer3")

        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=weights)

        if self.freeze_early:
            for name, param in self.backbone.named_parameters():
                if name.startswith(self.frozen_prefixes):
                    param.requires_grad = False

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        self.head = OrdinalHead(
            in_features=in_features,
            num_classes=num_classes,
            dropout=dropout,
            loss_type=loss_type,
            bias_span=1.5,
            meta_dim=meta_dim,
        )
        self.aux_heads = nn.ModuleDict({
            task_name: OrdinalHead(
                in_features=in_features,
                num_classes=task_classes,
                dropout=dropout,
                loss_type="coral",
                bias_span=1.5,
                meta_dim=meta_dim,
            )
            for task_name, task_classes in (aux_tasks or {}).items()
        })

    def train(self, mode=True):
        super().train(mode)
        if mode and self.freeze_early:
            _freeze_early_batchnorm(self.backbone, self.frozen_prefixes, use_first_token=False)
        return self

    def extract_features(self, x):
        return self.backbone(x)

    def forward(self, x, meta=None, return_aux=False):
        feat = self.extract_features(x)
        logits = self.head(feat, meta=meta)
        if return_aux and len(self.aux_heads) > 0:
            aux_logits = {name: head(feat, meta=meta) for name, head in self.aux_heads.items()}
            return logits, aux_logits
        return logits


class OrdinalRadImageNetResNet50(nn.Module):
    """
    RadImageNet-pretrained ResNet-50 with a configurable ordinal head.
    Locks frozen BatchNorm running statistics during training.
    Pass `pretrained=False` when building the architecture solely to load a saved checkpoint.
    """

    def __init__(
        self,
        num_classes=4,
        dropout=0.3,
        freeze_early=True,
        weights_path=config.RADIMAGENET_WEIGHTS_PATH,
        pretrained=True,
        loss_type="coral",
        meta_dim=0,
        aux_tasks=None,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.freeze_early = freeze_early
        self.loss_type = loss_type
        self.frozen_prefixes = ("0", "1", "4", "5", "6")

        resnet = models.resnet50(weights=None)
        self.backbone = nn.Sequential(*list(resnet.children())[:9])

        if pretrained:
            weights_path = Path(weights_path)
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

        in_features = 2048
        self.head = OrdinalHead(
            in_features=in_features,
            num_classes=num_classes,
            dropout=dropout,
            loss_type=loss_type,
            bias_span=1.5,
            meta_dim=meta_dim,
        )
        self.aux_heads = nn.ModuleDict({
            task_name: OrdinalHead(
                in_features=in_features,
                num_classes=task_classes,
                dropout=dropout,
                loss_type="coral",
                bias_span=1.5,
                meta_dim=meta_dim,
            )
            for task_name, task_classes in (aux_tasks or {}).items()
        })

    def train(self, mode=True):
        super().train(mode)
        if mode and self.freeze_early:
            _freeze_early_batchnorm(self.backbone, self.frozen_prefixes, use_first_token=True)
        return self

    def extract_features(self, x):
        return torch.flatten(self.backbone(x), 1)

    def forward(self, x, meta=None, return_aux=False):
        feat = self.extract_features(x)
        logits = self.head(feat, meta=meta)
        if return_aux and len(self.aux_heads) > 0:
            aux_logits = {name: head(feat, meta=meta) for name, head in self.aux_heads.items()}
            return logits, aux_logits
        return logits


class OrdinalBiomedCLIP(nn.Module):
    """
    BiomedCLIP ViT-B/16 with the last `unfreeze_blocks` transformer blocks unfrozen + ordinal head.
    Uses reduced dropout (0.25) to avoid severe signal attenuation in the 1D bottleneck.
    Pass `pretrained=False` when building the architecture solely to load a saved checkpoint.
    """

    def __init__(
        self,
        num_classes=4,
        dropout=0.25,
        unfreeze_blocks=2,
        pretrained=True,
        loss_type="coral",
        meta_dim=0,
        aux_tasks=None,
    ):
        super().__init__()
        import open_clip

        self.num_classes = num_classes
        self.loss_type = loss_type
        model_id = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"

        if pretrained:
            clip_model, _, _ = open_clip.create_model_and_transforms(model_id)
        else:
            clip_model = open_clip.create_model(model_id, pretrained=None)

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
        self.head = OrdinalHead(
            in_features=in_features,
            num_classes=num_classes,
            dropout=dropout,
            loss_type=loss_type,
            bias_span=1.0,
            hidden_dim=128,
            use_layernorm=True,
            meta_dim=meta_dim,
        )
        self.aux_heads = nn.ModuleDict({
            task_name: OrdinalHead(
                in_features=in_features,
                num_classes=task_classes,
                dropout=dropout,
                loss_type="coral",
                bias_span=1.0,
                hidden_dim=128,
                use_layernorm=True,
                meta_dim=meta_dim,
            )
            for task_name, task_classes in (aux_tasks or {}).items()
        })

    def extract_features(self, x):
        return self.visual(x)

    def forward(self, x, meta=None, return_aux=False):
        feat = self.extract_features(x)
        logits = self.head(feat, meta=meta)
        if return_aux and len(self.aux_heads) > 0:
            aux_logits = {name: head(feat, meta=meta) for name, head in self.aux_heads.items()}
            return logits, aux_logits
        return logits


class CoralOrdinalLoss(nn.Module):
    """
    CORAL Ordinal Loss with support for both threshold-level `pos_weights`
    and sample-level `class_weights`, stored as registered buffers.
    Ignores samples with target < 0 (e.g. 'NG' in auxiliary tasks).
    """

    def __init__(self, num_classes=4, class_weights=None, pos_weights=None, label_smoothing=0.0):
        super().__init__()
        _validate_num_classes(num_classes)
        self.num_classes = num_classes
        self.label_smoothing = float(label_smoothing)
        self.register_buffer("class_weights", class_weights)
        self.register_buffer("pos_weights", pos_weights)

    def forward(self, logits, targets):
        valid_mask = targets >= 0
        if not valid_mask.any():
            return logits.sum() * 0.0

        logits = logits[valid_mask]
        targets = targets[valid_mask]

        levels = torch.arange(self.num_classes - 1, device=targets.device).expand(
            targets.size(0), -1
        )
        binary_targets = (targets.unsqueeze(1) > levels).float()
        if self.label_smoothing > 0.0:
            binary_targets = binary_targets * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing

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


class CornOrdinalLoss(nn.Module):
    """
    CORN (Conditional Ordinal Regression for Neural Networks) loss.
    Learns P(y > k | y > k - 1) without CORAL's parallel-hyperplane constraint.
    """

    def __init__(self, num_classes=4, class_weights=None):
        super().__init__()
        _validate_num_classes(num_classes)
        self.num_classes = num_classes
        self.register_buffer("class_weights", class_weights)

    def forward(self, logits, targets):
        valid_mask = targets >= 0
        if not valid_mask.any():
            return logits.sum() * 0.0

        logits = logits[valid_mask]
        targets = targets[valid_mask]

        total_loss = logits.sum() * 0.0
        total_weight = 0.0
        for k in range(self.num_classes - 1):
            subset_mask = targets >= k
            if not subset_mask.any():
                continue
            sub_logits = logits[subset_mask, k]
            sub_targets = (targets[subset_mask] > k).float()
            per_sample = F.binary_cross_entropy_with_logits(
                sub_logits, sub_targets, reduction="none"
            )
            if self.class_weights is not None:
                weights = self.class_weights[targets[subset_mask]]
                total_loss = total_loss + (per_sample * weights).sum()
                total_weight += float(weights.sum().item())
            else:
                total_loss = total_loss + per_sample.sum()
                total_weight += float(sub_targets.numel())

        if total_weight == 0.0:
            return logits.sum() * 0.0
        return total_loss / total_weight


class SoftOrdinalCELoss(nn.Module):
    """
    Cross-entropy against soft ordinal target distributions centered at the true class
    (Gaussian-like decay across adjacent stages) to respect ordinal distance.
    """

    def __init__(self, num_classes=4, class_weights=None, sigma=0.6):
        super().__init__()
        _validate_num_classes(num_classes)
        self.num_classes = num_classes
        self.sigma = float(sigma)
        self.register_buffer("class_weights", class_weights)

    def forward(self, logits, targets):
        valid_mask = targets >= 0
        if not valid_mask.any():
            return logits.sum() * 0.0

        logits = logits[valid_mask]
        targets = targets[valid_mask]

        classes = torch.arange(self.num_classes, device=targets.device, dtype=torch.float32)
        dist_sq = (classes.unsqueeze(0) - targets.float().unsqueeze(1)) ** 2
        if self.sigma > 0.0:
            soft_targets = torch.exp(-dist_sq / (2.0 * (self.sigma**2)))
            soft_targets = soft_targets / soft_targets.sum(dim=1, keepdim=True)
        else:
            soft_targets = F.one_hot(targets, num_classes=self.num_classes).float()

        log_probs = F.log_softmax(logits, dim=1)
        loss_per_sample = -(soft_targets * log_probs).sum(dim=1)
        if self.class_weights is not None:
            loss_per_sample = loss_per_sample * self.class_weights[targets]
        return loss_per_sample.mean()


class OrdinalRegressionLoss(nn.Module):
    """Smooth L1 regression loss for continuous ordinal staging."""

    def __init__(self, num_classes=4, class_weights=None, beta=0.5):
        super().__init__()
        _validate_num_classes(num_classes)
        self.num_classes = num_classes
        self.beta = float(beta)
        self.register_buffer("class_weights", class_weights)

    def forward(self, logits, targets):
        valid_mask = targets >= 0
        if not valid_mask.any():
            return logits.sum() * 0.0

        preds = logits[valid_mask].squeeze(-1)
        targets = targets[valid_mask]
        loss_per_sample = F.smooth_l1_loss(
            preds, targets.float(), beta=self.beta, reduction="none"
        )
        if self.class_weights is not None:
            loss_per_sample = loss_per_sample * self.class_weights[targets]
        return loss_per_sample.mean()


def logits_to_probs(logits, loss_type="coral"):
    """
    Converts raw model outputs to probability-like vectors depending on loss_type:
    - 'coral': P(y > k) via sigmoid (N, K-1)
    - 'corn': unconditional P(y > k) via cumprod(sigmoid(logits)) (N, K-1)
    - 'soft_ce': class probabilities P(y = c) via softmax (N, K)
    - 'regression': continuous predicted score (N, 1)
    """
    if loss_type == "coral":
        return torch.sigmoid(logits)
    if loss_type == "corn":
        cond_probs = torch.sigmoid(logits)
        return torch.cumprod(cond_probs, dim=1)
    if loss_type == "soft_ce":
        return F.softmax(logits, dim=1)
    if loss_type == "regression":
        return logits
    raise ValueError(f"Unknown loss_type={loss_type!r}")


def probs_to_scores(probs, loss_type="coral"):
    """
    Converts probability outputs (torch Tensor or numpy ndarray) to a 1D continuous
    expected ordinal score in [0, K-1].
    """
    is_torch = isinstance(probs, torch.Tensor)
    if loss_type in ("coral", "corn"):
        return probs.sum(dim=1) if is_torch else probs.sum(axis=1)
    if loss_type == "soft_ce":
        num_classes = probs.shape[1]
        if is_torch:
            idx = torch.arange(num_classes, device=probs.device, dtype=probs.dtype)
            return (probs * idx).sum(dim=1)
        idx = np.arange(num_classes, dtype=probs.dtype)
        return (probs * idx).sum(axis=1)
    if loss_type == "regression":
        return probs.squeeze(-1) if is_torch else probs.squeeze(-1)
    raise ValueError(f"Unknown loss_type={loss_type!r}")


def scores_to_predictions(scores, thresholds=None, num_classes=4):
    """Maps continuous ordinal scores to discrete labels in {0, ..., num_classes-1}."""
    if thresholds is None:
        thresholds = [k + 0.5 for k in range(num_classes - 1)]

    if isinstance(scores, torch.Tensor):
        thresh_tensor = torch.as_tensor(thresholds, dtype=scores.dtype, device=scores.device)
        return torch.bucketize(scores, thresh_tensor).clamp(0, num_classes - 1)

    return np.clip(np.digitize(scores, thresholds), 0, num_classes - 1)


def logits_to_predictions(logits, thresholds=None, loss_type="coral", num_classes=None):
    """
    Converts model logits to discrete ordinal class predictions (0 to K-1).
    Shared across training, validation, and ensemble test evaluation.
    """
    probs = logits_to_probs(logits, loss_type=loss_type)
    if num_classes is None:
        if loss_type in ("coral", "corn"):
            num_classes = logits.shape[1] + 1
        elif loss_type == "soft_ce":
            num_classes = logits.shape[1]
        else:
            num_classes = config.NUM_CLASSES

    if thresholds is not None:
        scores = probs_to_scores(probs, loss_type=loss_type)
        return scores_to_predictions(scores, thresholds=thresholds, num_classes=num_classes)

    if loss_type in ("coral", "corn"):
        return (probs > 0.5).sum(dim=1)
    if loss_type == "soft_ce":
        return probs.argmax(dim=1)
    return torch.round(probs.squeeze(-1)).long().clamp(0, num_classes - 1)
