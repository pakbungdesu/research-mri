import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from sklearn.metrics import classification_report, cohen_kappa_score, confusion_matrix, f1_score
from src import config
from src.dataset import get_kfold_dataloaders, get_train_test_dataloaders
from src.external_datasets import get_external_dataloaders
from src.model import (
    BiomedCLIPZeroShot,
    CoralOrdinalLoss,
    CornOrdinalLoss,
    DEFAULT_OPENAI_CLIP_MODEL,
    OpenAICLIPZeroShot,
    OrdinalBiomedCLIP,
    OrdinalOpenAICLIP,
    OrdinalRadImageNetResNet50,
    OrdinalRegressionLoss,
    OrdinalResNet18,
    SoftOrdinalCELoss,
    VALID_LOSS_TYPES,
    logits_to_predictions,
    logits_to_probs,
    probs_to_scores,
    scores_to_predictions,
)

VALID_IMBALANCE_MODES = ("pos_weight", "oversample", "class_weight", "none")
ZERO_SHOT_BACKBONES = ("biomedclip_zeroshot", "clip_openai_zeroshot")
VALID_BACKBONES = (
    "radimagenet_resnet50",
    "biomedclip",
    "biomedclip_zeroshot",
    "clip_openai",
    "clip_openai_zeroshot",
    "resnet18",
)


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def compute_class_weights(train_loader, num_classes, device, smooth_power=0.5):
    labels = train_loader.dataset.df["label"].values
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    raw_weights = len(labels) / (num_classes * counts)
    weights = np.power(raw_weights, smooth_power)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


def compute_threshold_pos_weights(train_loader, num_classes, device, smooth_power=0.5):
    """
    Computes smoothed negative-to-positive ratios for each binary threshold (y > k).
    Should ONLY be used when oversampling is disabled to avoid double compensation.
    """
    labels = train_loader.dataset.df["label"].values
    pos_weights = []
    for k in range(num_classes - 1):
        pos = float(np.sum(labels > k))
        neg = float(np.sum(labels <= k))
        ratio = max(neg, 1.0) / max(pos, 1.0)
        # Keep middle threshold neutral when K=4 to reduce Class 2 leaking into Class 1
        w = 1.0 if (num_classes == 4 and k == 1) else (ratio**smooth_power)
        pos_weights.append(w)
    return torch.tensor(pos_weights, dtype=torch.float32, device=device)


def build_criterion(
    loss_type,
    num_classes,
    device,
    class_weights=None,
    pos_weights=None,
    label_smoothing=0.0,
):
    if loss_type == "coral":
        return CoralOrdinalLoss(
            num_classes=num_classes,
            class_weights=class_weights,
            pos_weights=pos_weights,
            label_smoothing=label_smoothing,
        ).to(device)
    if loss_type == "corn":
        return CornOrdinalLoss(
            num_classes=num_classes,
            class_weights=class_weights,
        ).to(device)
    if loss_type == "soft_ce":
        return SoftOrdinalCELoss(
            num_classes=num_classes,
            class_weights=class_weights,
        ).to(device)
    if loss_type == "regression":
        return OrdinalRegressionLoss(
            num_classes=num_classes,
            class_weights=class_weights,
        ).to(device)
    raise ValueError(f"Unknown loss_type={loss_type!r}. Choose from {VALID_LOSS_TYPES}")


def _safe_qwk(y_true, y_pred):
    if len(y_true) == 0:
        return float("nan")
    if len(set(y_true)) < 2 and len(set(y_pred)) < 2:
        return 1.0 if list(y_true) == list(y_pred) else 0.0
    if len(set(y_pred)) < 2:
        return 0.0
    return float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))


def optimize_ordinal_thresholds(
    probs_np,
    targets_np,
    loss_type="coral",
    num_classes=4,
    qwk_weight=0.7,
    acc_weight=0.3,
    n_grid=41,
    n_rounds=3,
):
    """
    Finds optimal monotonic cutoffs [t_0, ..., t_{K-2}] on continuous expected scores
    using multi-round coordinate grid search followed by Powell polish.
    Much more reliable than Nelder-Mead on piecewise-constant QWK/Accuracy objectives.
    """
    scores = probs_to_scores(probs_np, loss_type=loss_type)
    low_bound = 0.05
    high_bound = float(num_classes - 1) - 0.05
    min_gap = 0.05
    init_thresholds = np.array([k + 0.5 for k in range(num_classes - 1)], dtype=np.float64)

    def objective(thresh):
        if len(thresh) != num_classes - 1:
            return 10.0
        if thresh[0] <= low_bound or thresh[-1] >= high_bound:
            return 10.0
        if np.any(np.diff(thresh) <= min_gap):
            return 10.0
        preds = scores_to_predictions(scores, thresholds=thresh, num_classes=num_classes)
        qwk = _safe_qwk(targets_np, preds)
        acc = float(np.mean(preds == targets_np))
        return -(qwk_weight * qwk + acc_weight * acc)

    best_thresh = init_thresholds.copy()
    best_obj = objective(best_thresh)

    # Coordinate grid search (coarse-to-fine across rounds)
    span = 0.75
    for _ in range(n_rounds):
        for k in range(num_classes - 1):
            lo = low_bound + min_gap if k == 0 else best_thresh[k - 1] + min_gap
            hi = high_bound - min_gap if k == num_classes - 2 else best_thresh[k + 1] - min_gap
            lo = max(lo, best_thresh[k] - span)
            hi = min(hi, best_thresh[k] + span)
            if hi <= lo:
                continue
            for cand in np.linspace(lo, hi, n_grid):
                trial = best_thresh.copy()
                trial[k] = cand
                val = objective(trial)
                if val < best_obj:
                    best_obj = val
                    best_thresh = trial
        span *= 0.45

    # Local derivative-free polish
    res = minimize(
        objective,
        x0=best_thresh,
        method="Powell",
        options={"maxiter": 400, "xtol": 1e-3, "ftol": 1e-4},
    )
    if res.fun < best_obj:
        best_thresh = np.asarray(res.x, dtype=np.float64)

    return best_thresh


def compute_nested_oof_thresholds(
    oof_probs_list,
    oof_targets_list,
    loss_type="coral",
    num_classes=4,
):
    """
    Fits thresholds on K-1 folds and applies them to the held-out fold to produce
    unbiased nested out-of-fold predictions. Also returns final full-OOF thresholds
    to apply to the held-out test set.
    """
    n_folds = len(oof_probs_list)
    nested_preds = []
    fold_thresholds = []

    if n_folds >= 2:
        for i in range(n_folds):
            tr_probs = np.vstack([p for j, p in enumerate(oof_probs_list) if j != i])
            tr_targets = np.concatenate([t for j, t in enumerate(oof_targets_list) if j != i])
            t_i = optimize_ordinal_thresholds(
                tr_probs, tr_targets, loss_type=loss_type, num_classes=num_classes
            )
            fold_thresholds.append(t_i)
            val_scores = probs_to_scores(oof_probs_list[i], loss_type=loss_type)
            nested_preds.append(
                scores_to_predictions(val_scores, thresholds=t_i, num_classes=num_classes)
            )
        nested_preds_all = np.concatenate(nested_preds)
    else:
        nested_preds_all = None

    all_probs = np.vstack(oof_probs_list)
    all_targets = np.concatenate(oof_targets_list)
    final_thresholds = optimize_ordinal_thresholds(
        all_probs, all_targets, loss_type=loss_type, num_classes=num_classes
    )
    return final_thresholds, nested_preds_all, fold_thresholds


def bootstrap_ci(y_true, y_pred, metric_fn, n_bootstrap=1000, alpha=0.05, seed=42):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    if n < 2:
        return float("nan"), float("nan")
    vals = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        vals.append(metric_fn(y_true[idx], y_pred[idx]))
    lo = float(np.nanpercentile(vals, 100.0 * (alpha / 2.0)))
    hi = float(np.nanpercentile(vals, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi


def build_model(
    backbone,
    num_classes,
    dropout,
    freeze_early,
    device,
    pretrained=True,
    loss_type="coral",
    unfreeze_blocks=2,
    meta_dim=0,
    aux_tasks=None,
    clip_model_name=DEFAULT_OPENAI_CLIP_MODEL,
    prompt_set="erica",
    class_prompts=None,
    trainable_prototypes=False,
):
    if backbone == "biomedclip":
        return OrdinalBiomedCLIP(
            num_classes=num_classes,
            dropout=dropout,
            unfreeze_blocks=unfreeze_blocks,
            pretrained=pretrained,
            loss_type=loss_type,
            meta_dim=meta_dim,
            aux_tasks=aux_tasks,
        ).to(device)
    if backbone == "biomedclip_zeroshot":
        return BiomedCLIPZeroShot(
            num_classes=num_classes,
            unfreeze_blocks=unfreeze_blocks,
            pretrained=pretrained,
            prompt_set=prompt_set,
            class_prompts=class_prompts,
            trainable_prototypes=trainable_prototypes,
            dropout=dropout,
            meta_dim=meta_dim,
            aux_tasks=aux_tasks,
        ).to(device)
    if backbone == "clip_openai_zeroshot":
        return OpenAICLIPZeroShot(
            num_classes=num_classes,
            unfreeze_blocks=unfreeze_blocks,
            pretrained=pretrained,
            model_name=clip_model_name,
            prompt_set=prompt_set,
            class_prompts=class_prompts,
            trainable_prototypes=trainable_prototypes,
            dropout=dropout,
            meta_dim=meta_dim,
            aux_tasks=aux_tasks,
        ).to(device)
    if backbone == "clip_openai":
        return OrdinalOpenAICLIP(
            num_classes=num_classes,
            dropout=dropout,
            unfreeze_blocks=unfreeze_blocks,
            pretrained=pretrained,
            loss_type=loss_type,
            model_name=clip_model_name,
            meta_dim=meta_dim,
            aux_tasks=aux_tasks,
        ).to(device)
    if backbone == "radimagenet_resnet50":
        return OrdinalRadImageNetResNet50(
            num_classes=num_classes,
            dropout=dropout,
            freeze_early=freeze_early,
            pretrained=pretrained,
            loss_type=loss_type,
            meta_dim=meta_dim,
            aux_tasks=aux_tasks,
        ).to(device)
    if backbone == "resnet18":
        return OrdinalResNet18(
            num_classes=num_classes,
            dropout=dropout,
            freeze_early=freeze_early,
            pretrained=pretrained,
            loss_type=loss_type,
            meta_dim=meta_dim,
            aux_tasks=aux_tasks,
        ).to(device)
    raise ValueError(f"Unknown backbone={backbone!r}. Choose from {VALID_BACKBONES}")


def _unpack_batch(batch, use_aux=False):
    if len(batch) == 5:
        imgs, targets, sides, file_ids, aux = batch
        return imgs, targets, sides, file_ids, aux
    imgs, targets, sides, file_ids = batch
    if use_aux:
        raise ValueError("DataLoader did not return auxiliary targets; pass return_aux=True.")
    return imgs, targets, sides, file_ids, None


def _evaluate(
    model,
    loader,
    eval_criterion,
    device,
    loss_type="coral",
    use_meta=False,
    return_probs=False,
):
    model.eval()
    total_loss = 0.0
    all_preds, all_targets, all_probs, all_sides, all_files = [], [], [], [], []

    with torch.no_grad():
        for batch in loader:
            imgs, targets, sides, file_ids, aux = _unpack_batch(batch)
            imgs, targets = imgs.to(device), targets.to(device)
            meta = aux["meta"].to(device) if (use_meta and aux is not None) else None

            logits = model(imgs, meta=meta)
            loss = eval_criterion(logits, targets)
            total_loss += loss.item() * imgs.size(0)

            probs = logits_to_probs(logits, loss_type=loss_type)
            preds = logits_to_predictions(
                logits, loss_type=loss_type, num_classes=config.NUM_CLASSES
            )
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            all_sides.extend(sides)
            all_files.extend(file_ids)
            if return_probs:
                all_probs.append(probs.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    preds_arr = np.array(all_preds)
    targets_arr = np.array(all_targets)
    acc = float(np.mean(preds_arr == targets_arr))
    qwk = _safe_qwk(targets_arr, preds_arr)
    unique_preds = len(set(all_preds))

    if return_probs:
        return (
            avg_loss,
            acc,
            qwk,
            np.vstack(all_probs),
            targets_arr,
            all_sides,
            all_files,
        )
    return avg_loss, acc, qwk, unique_preds


def _default_dropout(backbone):
    return 0.25 if backbone in ("biomedclip", "biomedclip_zeroshot", "clip_openai", "clip_openai_zeroshot") else 0.3


def _default_loss_type(backbone):
    return "soft_ce" if backbone in ZERO_SHOT_BACKBONES else "coral"


def _make_optimizer(model, backbone, lr_backbone=None, lr_head=None, weight_decay=None):
    wd = config.WEIGHT_DECAY if weight_decay is None else weight_decay
    if backbone in ("biomedclip", "clip_openai"):
        bb_lr = 1e-5 if lr_backbone is None else lr_backbone
        hd_lr = 5e-4 if lr_head is None else lr_head
        bb_params = [p for p in model.visual.parameters() if p.requires_grad]
        hd_params = [p for p in model.head.parameters() if p.requires_grad]
    elif backbone in ZERO_SHOT_BACKBONES:
        bb_lr = 1e-5 if lr_backbone is None else lr_backbone
        hd_lr = 5e-4 if lr_head is None else lr_head
        bb_params = [p for p in model.visual.parameters() if p.requires_grad]
        hd_params = []
        if hasattr(model, "logit_scale") and model.logit_scale.requires_grad:
            hd_params.append(model.logit_scale)
        if hasattr(model, "text_features") and model.text_features.requires_grad:
            hd_params.append(model.text_features)
    elif backbone == "radimagenet_resnet50":
        bb_lr = 1e-4 if lr_backbone is None else lr_backbone
        hd_lr = 5e-4 if lr_head is None else lr_head
        bb_params = [p for p in model.backbone.parameters() if p.requires_grad]
        hd_params = [p for p in model.head.parameters() if p.requires_grad]
    else:
        bb_lr = config.LEARNING_RATE if lr_backbone is None else lr_backbone
        hd_lr = config.LEARNING_RATE if lr_head is None else lr_head
        bb_params = [p for p in model.backbone.parameters() if p.requires_grad]
        hd_params = [p for p in model.head.parameters() if p.requires_grad]

    if hasattr(model, "aux_heads") and len(model.aux_heads) > 0:
        hd_params.extend([p for p in model.aux_heads.parameters() if p.requires_grad])

    param_groups = []
    if bb_params:
        param_groups.append({"params": bb_params, "lr": bb_lr, "weight_decay": wd})
    if hd_params:
        param_groups.append({"params": hd_params, "lr": hd_lr, "weight_decay": wd})
    if not param_groups:
        return None
    return torch.optim.AdamW(param_groups)


def _train(
    train_loader,
    device,
    ckpt_path,
    val_loader=None,
    label="Run",
    backbone="radimagenet_resnet50",
    epochs=None,
    patience=None,
    imbalance_mode="pos_weight",
    loss_type="coral",
    label_smoothing=0.0,
    dropout=None,
    weight_decay=None,
    lr_backbone=None,
    lr_head=None,
    unfreeze_blocks=2,
    mixup_alpha=0.0,
    multi_task=False,
    aux_weight=0.3,
    use_meta=False,
    history_rows=None,
    fold_idx=0,
    clip_model_name=DEFAULT_OPENAI_CLIP_MODEL,
    prompt_set="erica",
    class_prompts=None,
    trainable_prototypes=False,
    model=None,
):
    epochs = config.EPOCHS if epochs is None else epochs
    patience = config.PATIENCE if patience is None else patience
    dropout_rate = _default_dropout(backbone) if dropout is None else dropout
    aux_tasks = config.AUX_TASKS if multi_task else None
    meta_dim = 2 if use_meta else 0

    if model is None:
        model = build_model(
            backbone=backbone,
            num_classes=config.NUM_CLASSES,
            dropout=dropout_rate,
            freeze_early=True,
            device=device,
            pretrained=True,
            loss_type=loss_type,
            unfreeze_blocks=unfreeze_blocks,
            meta_dim=meta_dim,
            aux_tasks=aux_tasks,
            clip_model_name=clip_model_name,
            prompt_set=prompt_set,
            class_prompts=class_prompts,
            trainable_prototypes=trainable_prototypes,
        )

    # Resolve imbalance handling without double compensation
    class_weights = None
    pos_weights = None
    if imbalance_mode == "pos_weight":
        if loss_type == "coral":
            pos_weights = compute_threshold_pos_weights(
                train_loader, config.NUM_CLASSES, device, smooth_power=0.5
            )
        else:
            print(
                f"  [Info] imbalance_mode='pos_weight' only applies to loss_type='coral'; "
                f"falling back to smoothed class_weights for '{loss_type}'."
            )
            class_weights = compute_class_weights(
                train_loader, config.NUM_CLASSES, device, smooth_power=0.5
            )
    elif imbalance_mode == "class_weight":
        class_weights = compute_class_weights(
            train_loader, config.NUM_CLASSES, device, smooth_power=0.5
        )
    # When imbalance_mode in ('oversample', 'none'), keep both weights None

    criterion = build_criterion(
        loss_type=loss_type,
        num_classes=config.NUM_CLASSES,
        device=device,
        class_weights=class_weights,
        pos_weights=pos_weights,
        label_smoothing=label_smoothing,
    )
    # Unweighted eval criterion makes Val Loss directly comparable across folds/epochs
    eval_criterion = build_criterion(
        loss_type=loss_type,
        num_classes=config.NUM_CLASSES,
        device=device,
        class_weights=None,
        pos_weights=None,
        label_smoothing=0.0,
    )
    aux_criteria = {
        name: CoralOrdinalLoss(num_classes=n_cls).to(device)
        for name, n_cls in (aux_tasks or {}).items()
    }

    optimizer = _make_optimizer(
        model,
        backbone=backbone,
        lr_backbone=lr_backbone,
        lr_head=lr_head,
        weight_decay=weight_decay,
    )

    if optimizer is None or epochs <= 0:
        print(f"  [Zero-Shot] Skipping training for {label} (0 gradient updates).")
        torch.save(model.state_dict(), ckpt_path)
        if val_loader is None:
            return 0.0, None, None, None, None
        val_loss, val_acc, val_qwk, val_probs, val_targets, val_sides, val_files = _evaluate(
            model,
            val_loader,
            eval_criterion,
            device,
            loss_type=loss_type,
            use_meta=use_meta,
            return_probs=True,
        )
        print(
            f"  [Zero-Shot] {label} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2%} | Val QWK: {val_qwk:.4f}"
        )
        if history_rows is not None:
            if loss_type == "soft_ce":
                pred_cls = val_probs.argmax(axis=1)
            else:
                pred_cls = scores_to_predictions(
                    probs_to_scores(val_probs, loss_type=loss_type),
                    num_classes=config.NUM_CLASSES,
                )
            history_rows.append({
                "fold": fold_idx,
                "epoch": 0,
                "train_loss": float("nan"),
                "train_acc": float("nan"),
                "train_qwk": float("nan"),
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_qwk": val_qwk,
                "val_unique_preds": len(set(pred_cls.tolist())),
            })
        return val_qwk, val_probs, val_targets, val_sides, val_files

    warmup_epochs = min(3, max(1, epochs // 10))
    if epochs > warmup_epochs:
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.2, total_iters=warmup_epochs
        )
        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs - warmup_epochs)
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_epochs],
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_qwk = -float("inf")
    best_val_loss = float("inf")
    saved_non_degenerate = False
    epochs_without_improvement = 0
    train_qwk = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_preds, train_targets = [], []

        for batch in train_loader:
            imgs, targets, _, _, aux = _unpack_batch(batch, use_aux=(multi_task or use_meta))
            imgs, targets = imgs.to(device), targets.to(device)
            meta = aux["meta"].to(device) if (use_meta and aux is not None) else None

            optimizer.zero_grad()

            # Optional Mixup (for image inputs; skipped on auxiliary hard labels)
            if mixup_alpha > 0.0 and imgs.size(0) > 1 and not multi_task:
                lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                perm = torch.randperm(imgs.size(0), device=device)
                mixed_imgs = lam * imgs + (1.0 - lam) * imgs[perm]
                mixed_meta = (
                    lam * meta + (1.0 - lam) * meta[perm] if meta is not None else None
                )
                logits = model(mixed_imgs, meta=mixed_meta)
                loss = lam * criterion(logits, targets) + (1.0 - lam) * criterion(
                    logits, targets[perm]
                )
            elif multi_task:
                logits, aux_logits = model(imgs, meta=meta, return_aux=True)
                loss = criterion(logits, targets)
                for task_name, task_crit in aux_criteria.items():
                    task_targets = aux[task_name].to(device)
                    loss = loss + aux_weight * task_crit(aux_logits[task_name], task_targets)
            else:
                logits = model(imgs, meta=meta)
                loss = criterion(logits, targets)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            train_loss += loss.item() * imgs.size(0)
            train_preds.extend(
                logits_to_predictions(
                    logits.detach(), loss_type=loss_type, num_classes=config.NUM_CLASSES
                )
                .cpu()
                .numpy()
            )
            train_targets.extend(targets.cpu().numpy())

        scheduler.step()
        train_loss /= len(train_loader.dataset)
        train_acc = float(np.mean(np.array(train_preds) == np.array(train_targets)))
        train_qwk = _safe_qwk(train_targets, train_preds)

        if val_loader is not None:
            val_loss, val_acc, val_qwk, unique_preds = _evaluate(
                model,
                val_loader,
                eval_criterion,
                device,
                loss_type=loss_type,
                use_meta=use_meta,
            )
            print(
                f"Epoch {epoch:02d}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2%} | Train QWK: {train_qwk:.4f} | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2%} | Val QWK: {val_qwk:.4f}"
            )
            if history_rows is not None:
                history_rows.append({
                    "fold": fold_idx,
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    "train_qwk": train_qwk,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "val_qwk": val_qwk,
                    "val_unique_preds": unique_preds,
                })

            is_non_degenerate = unique_preds > 1
            improved = (
                is_non_degenerate
                and (
                    val_qwk > best_qwk
                    or (abs(val_qwk - best_qwk) < 1e-8 and val_loss < best_val_loss)
                )
            )
            if improved:
                best_qwk = val_qwk
                best_val_loss = val_loss
                saved_non_degenerate = True
                epochs_without_improvement = 0
                torch.save(model.state_dict(), ckpt_path)
                print(
                    f"  -> Saved new best model for {label} "
                    f"(Val QWK: {best_qwk:.4f}, Val Loss: {best_val_loss:.4f})."
                )
            else:
                if not saved_non_degenerate and not Path(ckpt_path).exists():
                    # Keep a fallback checkpoint only if no non-degenerate epoch occurs
                    torch.save(model.state_dict(), ckpt_path)
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    print(
                        f"  -> Early stopping triggered at epoch {epoch} "
                        f"(best Val QWK: {max(best_qwk, 0.0):.4f})."
                    )
                    break
        else:
            print(
                f"Epoch {epoch:02d}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Train Acc: {train_acc:.2%} | Train QWK: {train_qwk:.4f}"
            )
            if history_rows is not None:
                history_rows.append({
                    "fold": fold_idx,
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    "train_qwk": train_qwk,
                })

    if val_loader is None:
        torch.save(model.state_dict(), ckpt_path)
        print(f"  -> Saved final model to {ckpt_path}")
        return train_qwk, None, None, None, None

    if not saved_non_degenerate:
        print(
            f"  [WARNING] {label} never produced >1 unique validation class; "
            "using fallback checkpoint."
        )
        best_qwk = 0.0

    # Load best fold checkpoint and collect out-of-fold validation probabilities
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    _, _, _, val_probs, val_targets, val_sides, val_files = _evaluate(
        model,
        val_loader,
        eval_criterion,
        device,
        loss_type=loss_type,
        use_meta=use_meta,
        return_probs=True,
    )
    return best_qwk, val_probs, val_targets, val_sides, val_files


def _print_and_collect_report(y_true, y_pred, name, num_classes=4, n_bootstrap=1000, seed=42):
    if len(y_true) == 0:
        return None
    qwk = _safe_qwk(y_true, y_pred)
    acc = float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    labels = list(range(num_classes))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    qwk_lo, qwk_hi = bootstrap_ci(y_true, y_pred, _safe_qwk, n_bootstrap=n_bootstrap, seed=seed)
    acc_lo, acc_hi = bootstrap_ci(
        y_true, y_pred, lambda yt, yp: float(np.mean(yt == yp)), n_bootstrap=n_bootstrap, seed=seed
    )

    print(
        f"\n=== {name} Test Report | Acc: {acc:.2%} (95% CI [{acc_lo:.2%}, {acc_hi:.2%}]) "
        f"| QWK: {qwk:.4f} (95% CI [{qwk_lo:.4f}, {qwk_hi:.4f}]) | Macro F1: {macro_f1:.4f} ==="
    )
    print(classification_report(y_true, y_pred, labels=labels, digits=4, zero_division=0))
    print(f"{name} Raw Confusion Matrix (rows=True, cols=Pred):")
    print(cm)

    return {
        "n": int(len(y_true)),
        "accuracy": acc,
        "accuracy_ci95": [acc_lo, acc_hi],
        "qwk": qwk,
        "qwk_ci95": [qwk_lo, qwk_hi],
        "macro_f1": macro_f1,
        "confusion_matrix": cm.tolist(),
    }


def evaluate_test_ensemble(
    ckpt_paths,
    test_loader,
    device,
    backbone="radimagenet_resnet50",
    use_flip_tta=False,
    allow_flip_tta=False,
    thresholds=None,
    loss_type=None,
    unfreeze_blocks=2,
    dropout=None,
    use_meta=False,
    multi_task=False,
    output_dir=None,
    n_bootstrap=1000,
    seed=42,
    clip_model_name=DEFAULT_OPENAI_CLIP_MODEL,
    prompt_set="erica",
    class_prompts=None,
):
    """
    Evaluates 1 or more saved checkpoints on test_loader using `pretrained=False`
    to avoid redundant backbone weight downloads. Reports Combined + per-side metrics,
    95% bootstrap CIs, per-fold test QWK variance, and optionally saves predictions CSV.
    """
    if use_flip_tta and not allow_flip_tta:
        raise ValueError(
            "Horizontal flip TTA reverses hemisphere midline anatomy unless trained with flips. "
            "Pass allow_flip_tta=True only for full un-mirrored slices or flip-trained models."
        )

    loss_type = _default_loss_type(backbone) if loss_type is None else loss_type
    dropout_rate = _default_dropout(backbone) if dropout is None else dropout
    aux_tasks = config.AUX_TASKS if multi_task else None
    meta_dim = 2 if use_meta else 0

    models_list = []
    for path in ckpt_paths:
        m = build_model(
            backbone=backbone,
            num_classes=config.NUM_CLASSES,
            dropout=dropout_rate,
            freeze_early=False,
            device=device,
            pretrained=False,
            loss_type=loss_type,
            unfreeze_blocks=unfreeze_blocks,
            meta_dim=meta_dim,
            aux_tasks=aux_tasks,
            clip_model_name=clip_model_name,
            prompt_set=prompt_set,
            class_prompts=class_prompts,
        )
        m.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        m.eval()
        models_list.append(m)

    all_targets, all_sides, all_files, all_probs = [], [], [], []
    per_model_probs = [[] for _ in models_list]

    with torch.no_grad():
        for batch in test_loader:
            imgs, targets, sides, file_ids, aux = _unpack_batch(batch)
            imgs = imgs.to(device)
            meta = aux["meta"].to(device) if (use_meta and aux is not None) else None

            batch_probs = []
            for m_idx, m in enumerate(models_list):
                p = logits_to_probs(m(imgs, meta=meta), loss_type=loss_type)
                if use_flip_tta:
                    imgs_flipped = torch.flip(imgs, dims=[3])
                    p_flip = logits_to_probs(m(imgs_flipped, meta=meta), loss_type=loss_type)
                    p = 0.5 * (p + p_flip)
                batch_probs.append(p)
                per_model_probs[m_idx].append(p.cpu().numpy())

            avg_probs = torch.stack(batch_probs, dim=0).mean(dim=0)
            all_probs.append(avg_probs.cpu().numpy())
            all_targets.extend(targets.numpy())
            all_sides.extend(sides)
            all_files.extend(file_ids)

    probs_np = np.vstack(all_probs)
    targets_np = np.asarray(all_targets)
    scores_np = probs_to_scores(probs_np, loss_type=loss_type)
    preds_np = scores_to_predictions(
        scores_np, thresholds=thresholds, num_classes=config.NUM_CLASSES
    )

    # Per-fold test variance
    fold_test_qwks = []
    for m_probs_chunks in per_model_probs:
        m_probs = np.vstack(m_probs_chunks)
        m_scores = probs_to_scores(m_probs, loss_type=loss_type)
        m_preds = scores_to_predictions(
            m_scores, thresholds=thresholds, num_classes=config.NUM_CLASSES
        )
        fold_test_qwks.append(_safe_qwk(targets_np, m_preds))

    if len(fold_test_qwks) > 1:
        print(
            f"\n=== Per-Fold Test QWK: {[round(q, 4) for q in fold_test_qwks]} "
            f"| Mean: {np.mean(fold_test_qwks):.4f} ± {np.std(fold_test_qwks):.4f} ==="
        )

    metrics = {
        "thresholds": (
            [float(t) for t in thresholds]
            if thresholds is not None
            else [k + 0.5 for k in range(config.NUM_CLASSES - 1)]
        ),
        "per_fold_test_qwk": fold_test_qwks,
        "combined": _print_and_collect_report(
            targets_np,
            preds_np,
            name="COMBINED",
            num_classes=config.NUM_CLASSES,
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
        "by_side": {},
    }

    present_sides = sorted(set(all_sides))
    side_labels = {"R": "ERICA_RIGHT", "L": "ERICA_LEFT", "FULL": "FULL_SLICE"}
    if len(present_sides) > 1:
        for side in present_sides:
            mask = np.array([s == side for s in all_sides])
            if mask.any():
                metrics["by_side"][side] = _print_and_collect_report(
                    targets_np[mask],
                    preds_np[mask],
                    name=side_labels.get(side, side),
                    num_classes=config.NUM_CLASSES,
                    n_bootstrap=n_bootstrap,
                    seed=seed,
                )

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        pred_df = pd.DataFrame({
            "File": all_files,
            "side": all_sides,
            "target": targets_np,
            "pred": preds_np,
            "score": scores_np,
            "abs_error": np.abs(targets_np - preds_np),
        })
        for col_i in range(probs_np.shape[1]):
            pred_df[f"prob_{col_i}"] = probs_np[:, col_i]
        pred_df.to_csv(output_dir / "test_predictions.csv", index=False)

        worst = pred_df.sort_values("abs_error", ascending=False).head(10)
        print("\nTop worst test errors:")
        print(worst[["File", "side", "target", "pred", "score", "abs_error"]].to_string(index=False))

    return metrics


def _save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _save_history_csv(rows, path):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _make_exp_name(
    backbone,
    loss_type,
    imbalance_mode,
    multi_task,
    use_meta,
    pad_to_square,
    seed,
    external_source=None,
    clip_model_name=None,
    finetune=False,
):
    parts = [backbone]
    if backbone in ("clip_openai", "clip_openai_zeroshot") and clip_model_name and clip_model_name != DEFAULT_OPENAI_CLIP_MODEL:
        parts.append(clip_model_name.lower().replace("/", "-"))
    if backbone in ZERO_SHOT_BACKBONES:
        parts.append("ft" if finetune else "zs")
    parts.extend([loss_type, imbalance_mode])
    if external_source:
        parts.append(external_source)
    if multi_task:
        parts.append("mt")
    if use_meta:
        parts.append("meta")
    if pad_to_square:
        parts.append("pad")
    parts.append(f"s{seed}")
    return "_".join(parts)


def train(
    device,
    use_validation=True,
    n_splits=5,
    test_size=0.15,
    backbone="radimagenet_resnet50",
    tune_thresholds=True,
    nested_thresholds=True,
    imbalance_mode="pos_weight",
    loss_type=None,
    label_smoothing=0.0,
    epochs=None,
    patience=None,
    batch_size=None,
    dropout=None,
    weight_decay=None,
    lr_backbone=None,
    lr_head=None,
    unfreeze_blocks=2,
    mixup_alpha=0.0,
    multi_task=False,
    aux_weight=0.3,
    use_meta=False,
    pad_to_square=None,
    cache_images=False,
    num_workers=None,
    seed=None,
    exp_name=None,
    external_source=None,
    external_root=None,
    kaggle_dataset=None,
    split_hemispheres=False,
    clip_model_name=DEFAULT_OPENAI_CLIP_MODEL,
    prompt_set=None,
    class_prompts=None,
    finetune=False,
    trainable_prototypes=False,
):
    if imbalance_mode not in VALID_IMBALANCE_MODES:
        raise ValueError(f"imbalance_mode must be one of {VALID_IMBALANCE_MODES}")

    loss_type = _default_loss_type(backbone) if loss_type is None else loss_type
    if loss_type not in VALID_LOSS_TYPES:
        raise ValueError(f"loss_type must be one of {VALID_LOSS_TYPES}")

    if backbone in ZERO_SHOT_BACKBONES and loss_type != "soft_ce":
        print(
            f"[Info] backbone='{backbone}' outputs {config.NUM_CLASSES} class logits; "
            f"overriding loss_type='{loss_type}' -> 'soft_ce'."
        )
        loss_type = "soft_ce"

    prompt_set = prompt_set or ("dementia" if external_source is not None else "erica")
    pure_zeroshot = backbone in ZERO_SHOT_BACKBONES and not finetune
    if pure_zeroshot:
        unfreeze_blocks = 0
        trainable_prototypes = False
        epochs = 0
        if multi_task or use_meta:
            print("[Info] Pure zero-shot mode ignores --multi-task and --use-side-meta.")
            multi_task = False
            use_meta = False

    seed = config.RANDOM_SEED if seed is None else seed
    pad_to_square = config.PAD_TO_SQUARE if pad_to_square is None else pad_to_square
    oversample = False if pure_zeroshot else (imbalance_mode == "oversample")
    return_aux = (multi_task or use_meta) and (external_source is None)

    if external_source is not None and (multi_task or use_meta):
        print("[WARNING] --multi-task and --use-side-meta are ignored for external datasets.")
        multi_task = False
        use_meta = False

    exp_name = exp_name or _make_exp_name(
        backbone=backbone,
        loss_type=loss_type,
        imbalance_mode=imbalance_mode,
        multi_task=multi_task,
        use_meta=use_meta,
        pad_to_square=pad_to_square,
        seed=seed,
        external_source=external_source,
        clip_model_name=clip_model_name,
        finetune=finetune,
    )
    run_dir = config.OUTPUT_DIR / exp_name
    run_dir.mkdir(parents=True, exist_ok=True)
    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    seed_everything(seed)
    extra_info = ""
    if backbone == "clip_openai":
        extra_info = f" | CLIPModel: {clip_model_name}"
    elif backbone == "clip_openai_zeroshot":
        mode_lbl = "finetune" if finetune else "pure_zero_shot"
        extra_info = f" | CLIPModel: {clip_model_name} | Mode: {mode_lbl} | PromptSet: {prompt_set}"
    elif backbone == "biomedclip_zeroshot":
        mode_lbl = "finetune" if finetune else "pure_zero_shot"
        extra_info = f" | Mode: {mode_lbl} | PromptSet: {prompt_set}"
    print(
        f"Experiment: {exp_name}\n"
        f"Device: {device} | Backbone: {backbone} | Loss: {loss_type} | "
        f"Imbalance: {imbalance_mode} | PadToSquare: {pad_to_square} | "
        f"MultiTask: {multi_task} | Meta: {use_meta}{extra_info}"
    )

    run_config = {
        "exp_name": exp_name,
        "backbone": backbone,
        "loss_type": loss_type,
        "imbalance_mode": imbalance_mode,
        "oversample": oversample,
        "use_validation": use_validation,
        "n_splits": n_splits,
        "test_size": test_size,
        "epochs": 0 if pure_zeroshot else (epochs if epochs is not None else config.EPOCHS),
        "patience": patience or config.PATIENCE,
        "batch_size": batch_size or config.BATCH_SIZE,
        "dropout": _default_dropout(backbone) if dropout is None else dropout,
        "weight_decay": config.WEIGHT_DECAY if weight_decay is None else weight_decay,
        "lr_backbone": lr_backbone,
        "lr_head": lr_head,
        "unfreeze_blocks": unfreeze_blocks,
        "label_smoothing": label_smoothing,
        "mixup_alpha": mixup_alpha,
        "multi_task": multi_task,
        "aux_weight": aux_weight,
        "use_meta": use_meta,
        "pad_to_square": pad_to_square,
        "seed": seed,
        "external_source": external_source,
        "kaggle_dataset": kaggle_dataset,
        "split_hemispheres": split_hemispheres,
        "clip_model_name": clip_model_name if backbone in ("clip_openai", "clip_openai_zeroshot") else None,
        "prompt_set": prompt_set if backbone in ZERO_SHOT_BACKBONES else None,
        "finetune": finetune if backbone in ZERO_SHOT_BACKBONES else None,
        "trainable_prototypes": trainable_prototypes if backbone in ZERO_SHOT_BACKBONES else None,
    }
    _save_json(run_config, run_dir / "config.json")

    ckpt_paths = []
    optimal_thresholds = None
    history_rows = []
    summary = {"exp_name": exp_name}
    shared_zeroshot_model = None
    if pure_zeroshot:
        shared_zeroshot_model = build_model(
            backbone=backbone,
            num_classes=config.NUM_CLASSES,
            dropout=_default_dropout(backbone) if dropout is None else dropout,
            freeze_early=True,
            device=device,
            pretrained=True,
            loss_type=loss_type,
            unfreeze_blocks=0,
            meta_dim=0,
            aux_tasks=None,
            clip_model_name=clip_model_name,
            prompt_set=prompt_set,
            class_prompts=class_prompts,
            trainable_prototypes=False,
        )

    if external_source is not None:
        tr_loader, va_loader, test_loader = get_external_dataloaders(
            source=external_source,
            root_dir=external_root,
            backbone=backbone,
            split_hemispheres=split_hemispheres,
            oversample_train=oversample,
            batch_size=batch_size,
            num_workers=0 if num_workers is None else num_workers,
            seed=seed,
            pad_to_square=pad_to_square,
            kaggle_dataset=kaggle_dataset,
        )
        ckpt_path = config.CHECKPOINT_DIR / f"{exp_name}_best.pth"
        best_qwk, val_probs, val_targets, val_sides, val_files = _train(
            train_loader=tr_loader,
            device=device,
            ckpt_path=ckpt_path,
            val_loader=va_loader,
            label=external_source,
            backbone=backbone,
            epochs=epochs,
            patience=patience,
            imbalance_mode=imbalance_mode,
            loss_type=loss_type,
            label_smoothing=label_smoothing,
            dropout=dropout,
            weight_decay=weight_decay,
            lr_backbone=lr_backbone,
            lr_head=lr_head,
            unfreeze_blocks=unfreeze_blocks,
            mixup_alpha=mixup_alpha,
            multi_task=False,
            aux_weight=aux_weight,
            use_meta=False,
            history_rows=history_rows,
            fold_idx=1,
            clip_model_name=clip_model_name,
            prompt_set=prompt_set,
            class_prompts=class_prompts,
            trainable_prototypes=trainable_prototypes,
            model=shared_zeroshot_model,
        )
        ckpt_paths.append(ckpt_path)
        summary["val_qwk"] = float(best_qwk)
        if tune_thresholds and val_probs is not None:
            optimal_thresholds = optimize_ordinal_thresholds(
                val_probs, val_targets, loss_type=loss_type, num_classes=config.NUM_CLASSES
            )
            print(f"=== Tuned Val Thresholds: {np.round(optimal_thresholds, 4).tolist()} ===")

    elif use_validation:
        folds, test_loader = get_kfold_dataloaders(
            n_splits=n_splits,
            test_size=test_size,
            backbone=backbone,
            oversample=oversample,
            pad_to_square=pad_to_square,
            return_aux=return_aux,
            cache_images=cache_images,
            batch_size=batch_size,
            num_workers=num_workers,
            seed=seed,
        )
        fold_qwks = []
        oof_probs_list, oof_targets_list, oof_sides_list, oof_files_list = [], [], [], []
        zeroshot_ckpt = config.CHECKPOINT_DIR / f"{exp_name}_zeroshot.pth" if pure_zeroshot else None

        for fold, train_loader, val_loader in folds:
            seed_everything(seed + fold)
            print(f"\n========== Fold {fold}/{n_splits} ==========")
            ckpt_path = (
                zeroshot_ckpt
                if pure_zeroshot
                else config.CHECKPOINT_DIR / f"{exp_name}_fold{fold}.pth"
            )
            best_qwk, val_probs, val_targets, val_sides, val_files = _train(
                train_loader=train_loader,
                device=device,
                ckpt_path=ckpt_path,
                val_loader=val_loader,
                label=f"Fold {fold}",
                backbone=backbone,
                epochs=epochs,
                patience=patience,
                imbalance_mode=imbalance_mode,
                loss_type=loss_type,
                label_smoothing=label_smoothing,
                dropout=dropout,
                weight_decay=weight_decay,
                lr_backbone=lr_backbone,
                lr_head=lr_head,
                unfreeze_blocks=unfreeze_blocks,
                mixup_alpha=mixup_alpha,
                multi_task=multi_task,
                aux_weight=aux_weight,
                use_meta=use_meta,
                history_rows=history_rows,
                fold_idx=fold,
                clip_model_name=clip_model_name,
                prompt_set=prompt_set,
                class_prompts=class_prompts,
                trainable_prototypes=trainable_prototypes,
                model=shared_zeroshot_model,
            )
            fold_qwks.append(float(best_qwk))
            if not pure_zeroshot or not ckpt_paths:
                ckpt_paths.append(ckpt_path)
            oof_probs_list.append(val_probs)
            oof_targets_list.append(val_targets)
            oof_sides_list.append(val_sides)
            oof_files_list.append(val_files)
            _save_history_csv(history_rows, run_dir / "history.csv")

        mean_val = float(np.mean(fold_qwks))
        std_val = float(np.std(fold_qwks))
        print(
            f"\n=== Validation QWK across {n_splits} folds: {[round(q, 4) for q in fold_qwks]} "
            f"| Mean: {mean_val:.4f} ± {std_val:.4f} ==="
        )
        summary["fold_val_qwks"] = fold_qwks
        summary["mean_val_qwk"] = mean_val
        summary["std_val_qwk"] = std_val

        oof_probs = np.vstack(oof_probs_list)
        oof_targets = np.concatenate(oof_targets_list)
        oof_scores = probs_to_scores(oof_probs, loss_type=loss_type)
        oof_sides = [s for chunk in oof_sides_list for s in chunk]
        oof_files = [fid for chunk in oof_files_list for fid in chunk]
        np.save(run_dir / "oof_probs.npy", oof_probs)

        if tune_thresholds and oof_probs_list:
            if nested_thresholds:
                optimal_thresholds, nested_preds, fold_thresholds = compute_nested_oof_thresholds(
                    oof_probs_list,
                    oof_targets_list,
                    loss_type=loss_type,
                    num_classes=config.NUM_CLASSES,
                )
                nested_qwk = _safe_qwk(oof_targets, nested_preds)
                nested_acc = float(np.mean(nested_preds == oof_targets))
                print(
                    f"=== Nested OOF (unbiased) Acc: {nested_acc:.2%} | QWK: {nested_qwk:.4f} ==="
                )
                summary["nested_oof_acc"] = nested_acc
                summary["nested_oof_qwk"] = nested_qwk
                summary["fold_thresholds"] = [t.tolist() for t in fold_thresholds]
                oof_preds = nested_preds
            else:
                optimal_thresholds = optimize_ordinal_thresholds(
                    oof_probs, oof_targets, loss_type=loss_type, num_classes=config.NUM_CLASSES
                )
                oof_preds = scores_to_predictions(
                    oof_scores, thresholds=optimal_thresholds, num_classes=config.NUM_CLASSES
                )

            in_sample_preds = scores_to_predictions(
                oof_scores, thresholds=optimal_thresholds, num_classes=config.NUM_CLASSES
            )
            tuned_qwk = _safe_qwk(oof_targets, in_sample_preds)
            tuned_acc = float(np.mean(in_sample_preds == oof_targets))
            print(
                f"=== Full-OOF Tuned Thresholds: {np.round(optimal_thresholds, 4).tolist()} "
                f"| Full-OOF Acc: {tuned_acc:.2%} | Full-OOF QWK: {tuned_qwk:.4f} ==="
            )
            summary["full_oof_acc"] = tuned_acc
            summary["full_oof_qwk"] = tuned_qwk
        else:
            oof_preds = scores_to_predictions(
                oof_scores, thresholds=None, num_classes=config.NUM_CLASSES
            )

        oof_df = pd.DataFrame({
            "File": oof_files,
            "side": oof_sides,
            "target": oof_targets,
            "pred": oof_preds,
            "score": oof_scores,
        })
        oof_df.to_csv(run_dir / "oof_predictions.csv", index=False)

    else:
        print("\n========== Direct Train-Test Mode (No Validation) ==========")
        train_loader, test_loader = get_train_test_dataloaders(
            test_size=test_size,
            backbone=backbone,
            oversample=oversample,
            pad_to_square=pad_to_square,
            return_aux=return_aux,
            cache_images=cache_images,
            batch_size=batch_size,
            num_workers=num_workers,
            seed=seed,
        )
        ckpt_path = config.CHECKPOINT_DIR / f"{exp_name}_final.pth"
        _train(
            train_loader=train_loader,
            device=device,
            ckpt_path=ckpt_path,
            val_loader=None,
            label="Full Train",
            backbone=backbone,
            epochs=epochs,
            patience=patience,
            imbalance_mode=imbalance_mode,
            loss_type=loss_type,
            label_smoothing=label_smoothing,
            dropout=dropout,
            weight_decay=weight_decay,
            lr_backbone=lr_backbone,
            lr_head=lr_head,
            unfreeze_blocks=unfreeze_blocks,
            mixup_alpha=mixup_alpha,
            multi_task=multi_task,
            aux_weight=aux_weight,
            use_meta=use_meta,
            history_rows=history_rows,
            fold_idx=0,
            clip_model_name=clip_model_name,
            prompt_set=prompt_set,
            class_prompts=class_prompts,
            trainable_prototypes=trainable_prototypes,
            model=shared_zeroshot_model,
        )
        ckpt_paths.append(ckpt_path)

    _save_history_csv(history_rows, run_dir / "history.csv")
    if optimal_thresholds is not None:
        _save_json({"thresholds": [float(t) for t in optimal_thresholds]}, run_dir / "thresholds.json")
    _save_json(summary, run_dir / "metrics.json")

    return ckpt_paths, optimal_thresholds, test_loader, run_dir


def parse_args():
    parser = argparse.ArgumentParser(description="Train & evaluate ordinal MRI grading models.")
    parser.add_argument("--backbone", choices=VALID_BACKBONES, default="radimagenet_resnet50")
    parser.add_argument(
        "--loss-type",
        choices=VALID_LOSS_TYPES,
        default=None,
        help="Defaults to 'soft_ce' for zero-shot backbones and 'coral' for other backbones.",
    )
    parser.add_argument(
        "--clip-model-name",
        type=str,
        default=DEFAULT_OPENAI_CLIP_MODEL,
        help="OpenAI CLIP architecture for clip_openai / clip_openai_zeroshot (e.g., ViT-B-16, ViT-B-32, ViT-L-14).",
    )
    parser.add_argument(
        "--prompt-set",
        choices=["erica", "dementia"],
        default=None,
        help="Zero-shot text prompt set for *_zeroshot backbones (defaults to 'dementia' for external datasets, else 'erica').",
    )
    parser.add_argument(
        "--finetune",
        action="store_true",
        help="Fine-tune a *_zeroshot backbone starting from its zero-shot text prototypes instead of pure zero-shot evaluation.",
    )
    parser.add_argument(
        "--trainable-prototypes",
        action="store_true",
        help="Allow text class prototypes to be updated when running a *_zeroshot backbone with --finetune.",
    )
    parser.add_argument("--imbalance-mode", choices=VALID_IMBALANCE_MODES, default="pos_weight")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--no-validation", action="store_true")
    parser.add_argument("--eval-test", action="store_true", help="Evaluate ensemble on held-out test set.")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and load saved checkpoints.")
    parser.add_argument("--exp-name", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--lr-backbone", type=float, default=None)
    parser.add_argument("--lr-head", type=float, default=None)
    parser.add_argument("--unfreeze-blocks", type=int, default=2)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--mixup-alpha", type=float, default=0.0)
    parser.add_argument("--multi-task", action="store_true", help="Add auxiliary MTA/GCA/PA ordinal heads.")
    parser.add_argument("--aux-weight", type=float, default=0.3)
    parser.add_argument("--use-side-meta", action="store_true", help="Concatenate side and slice metadata.")
    parser.add_argument("--no-pad-to-square", action="store_true", help="Disable aspect-ratio padding.")
    parser.add_argument("--cache-images", action="store_true", help="Cache cropped PNGs in RAM.")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument("--no-tune-thresholds", action="store_true")
    parser.add_argument("--no-nested-thresholds", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--external-source", choices=["kaggle", "mendeley", "huggingface"], default=None)
    parser.add_argument("--external-root", type=str, default=None)
    parser.add_argument(
        "--kaggle-dataset",
        type=str,
        default=None,
        help="Kaggle dataset slug to auto-download via kagglehub when --external-root is omitted.",
    )
    parser.add_argument("--split-hemispheres", action="store_true")
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    pad_to_square = not args.no_pad_to_square
    use_validation = not args.no_validation
    resolved_loss_type = args.loss_type or _default_loss_type(args.backbone)
    resolved_prompt_set = args.prompt_set or ("dementia" if args.external_source is not None else "erica")
    pure_zeroshot = args.backbone in ZERO_SHOT_BACKBONES and not args.finetune
    effective_multi_task = args.multi_task and (args.external_source is None) and not pure_zeroshot
    effective_use_meta = args.use_side_meta and (args.external_source is None) and not pure_zeroshot

    if args.eval_only:
        exp_name = args.exp_name or _make_exp_name(
            backbone=args.backbone,
            loss_type=resolved_loss_type,
            imbalance_mode=args.imbalance_mode,
            multi_task=effective_multi_task,
            use_meta=effective_use_meta,
            pad_to_square=pad_to_square,
            seed=args.seed,
            external_source=args.external_source,
            clip_model_name=args.clip_model_name,
            finetune=args.finetune,
        )
        run_dir = config.OUTPUT_DIR / exp_name
        ckpt_paths = sorted(config.CHECKPOINT_DIR.glob(f"{exp_name}_fold*.pth"))
        if not ckpt_paths:
            single = sorted(config.CHECKPOINT_DIR.glob(f"{exp_name}_*.pth"))
            ckpt_paths = single
        if not ckpt_paths:
            raise FileNotFoundError(f"No checkpoints found for experiment '{exp_name}' in {config.CHECKPOINT_DIR}")

        thresholds = None
        thresh_path = run_dir / "thresholds.json"
        if thresh_path.is_file():
            with open(thresh_path, "r", encoding="utf-8") as f:
                thresholds = json.load(f).get("thresholds")

        return_aux = effective_multi_task or effective_use_meta
        if args.external_source is not None:
            _, _, test_loader = get_external_dataloaders(
                source=args.external_source,
                root_dir=args.external_root,
                backbone=args.backbone,
                split_hemispheres=args.split_hemispheres,
                oversample_train=False,
                batch_size=args.batch_size,
                num_workers=0 if args.num_workers is None else args.num_workers,
                seed=args.seed,
                pad_to_square=pad_to_square,
                kaggle_dataset=args.kaggle_dataset,
            )
        elif use_validation:
            _, test_loader = get_kfold_dataloaders(
                n_splits=args.n_splits,
                test_size=args.test_size,
                backbone=args.backbone,
                oversample=False,
                pad_to_square=pad_to_square,
                return_aux=return_aux,
                cache_images=args.cache_images,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                seed=args.seed,
            )
        else:
            _, test_loader = get_train_test_dataloaders(
                test_size=args.test_size,
                backbone=args.backbone,
                oversample=False,
                pad_to_square=pad_to_square,
                return_aux=return_aux,
                cache_images=args.cache_images,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                seed=args.seed,
            )

        test_metrics = evaluate_test_ensemble(
            ckpt_paths=ckpt_paths,
            test_loader=test_loader,
            device=device,
            backbone=args.backbone,
            thresholds=thresholds,
            loss_type=resolved_loss_type,
            unfreeze_blocks=args.unfreeze_blocks,
            dropout=args.dropout,
            use_meta=effective_use_meta,
            multi_task=effective_multi_task,
            output_dir=run_dir,
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
            clip_model_name=args.clip_model_name,
            prompt_set=resolved_prompt_set,
        )
        _save_json(test_metrics, run_dir / "test_metrics.json")
        return

    ckpt_paths, optimal_thresholds, test_loader, run_dir = train(
        device=device,
        use_validation=use_validation,
        n_splits=args.n_splits,
        test_size=args.test_size,
        backbone=args.backbone,
        tune_thresholds=not args.no_tune_thresholds,
        nested_thresholds=not args.no_nested_thresholds,
        imbalance_mode=args.imbalance_mode,
        loss_type=resolved_loss_type,
        label_smoothing=args.label_smoothing,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        dropout=args.dropout,
        weight_decay=args.weight_decay,
        lr_backbone=args.lr_backbone,
        lr_head=args.lr_head,
        unfreeze_blocks=args.unfreeze_blocks,
        mixup_alpha=args.mixup_alpha,
        multi_task=effective_multi_task,
        aux_weight=args.aux_weight,
        use_meta=effective_use_meta,
        pad_to_square=pad_to_square,
        cache_images=args.cache_images,
        num_workers=args.num_workers,
        seed=args.seed,
        exp_name=args.exp_name,
        external_source=args.external_source,
        external_root=args.external_root,
        kaggle_dataset=args.kaggle_dataset,
        split_hemispheres=args.split_hemispheres,
        clip_model_name=args.clip_model_name,
        prompt_set=resolved_prompt_set,
        finetune=args.finetune,
        trainable_prototypes=args.trainable_prototypes,
    )

    if args.eval_test:
        test_metrics = evaluate_test_ensemble(
            ckpt_paths=ckpt_paths,
            test_loader=test_loader,
            device=device,
            backbone=args.backbone,
            thresholds=optimal_thresholds,
            loss_type=resolved_loss_type,
            unfreeze_blocks=args.unfreeze_blocks,
            dropout=args.dropout,
            use_meta=effective_use_meta,
            multi_task=effective_multi_task,
            output_dir=run_dir,
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
            clip_model_name=args.clip_model_name,
            prompt_set=resolved_prompt_set,
        )
        _save_json(test_metrics, run_dir / "test_metrics.json")


if __name__ == "__main__":
    main()
