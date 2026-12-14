import random
import numpy as np
import torch
from scipy.optimize import minimize
from sklearn.metrics import classification_report, cohen_kappa_score, confusion_matrix, f1_score
from src import config
from src.dataset import get_kfold_dataloaders, get_train_test_dataloaders
from src.model import (
    CoralOrdinalLoss,
    OrdinalBiomedCLIP,
    OrdinalRadImageNetResNet50,
    OrdinalResNet18,
    logits_to_predictions,
)


def _seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _compute_class_weights(train_loader, num_classes, device, smooth_power=0.5):
    labels = train_loader.dataset.df["label"].values
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    raw_weights = len(labels) / (num_classes * counts)
    # Square-root smoothing prevents extreme gradient spikes from very rare Class 0
    weights = np.power(raw_weights, smooth_power)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


def _compute_threshold_pos_weights(train_loader, num_classes, device, smooth_power=0.5):
    """
    Computes smoothed negative-to-positive ratios for each binary threshold (y > k).
    Prevents threshold 0 (y > 0) from collapsing into always predicting > 0.
    """
    labels = train_loader.dataset.df["label"].values
    pos_weights = []
    for k in range(num_classes - 1):
        pos = float(np.sum(labels > k))
        neg = float(np.sum(labels <= k))
        ratio = max(neg, 1.0) / max(pos, 1.0)
        # Keep middle threshold (k=1, Class 1 vs 2) neutral (1.0) so Class 2 doesn't leak into Class 1
        w = 1.0 if k == 1 else (ratio ** smooth_power)
        pos_weights.append(w)
    return torch.tensor(pos_weights, dtype=torch.float32, device=device)


def _optimize_ordinal_thresholds(probs_np, targets_np):
    """
    Finds optimal cutoffs [t0, t1, t2] on continuous expected score sum_k P(y > k)
    to maximize a blend of QWK and Accuracy on out-of-fold validation predictions.
    """
    scores = probs_np.sum(axis=1)
    best_thresholds = np.array([0.5, 1.5, 2.5], dtype=np.float64)

    def objective(thresh):
        if not (0.05 < thresh[0] < thresh[1] < thresh[2] < 2.95):
            return 10.0
        preds = np.digitize(scores, thresh)
        qwk = cohen_kappa_score(targets_np, preds, weights="quadratic")
        acc = np.mean(preds == targets_np)
        return -(0.7 * qwk + 0.3 * acc)

    res = minimize(
        objective,
        x0=best_thresholds,
        method="Nelder-Mead",
        options={"maxiter": 600, "xatol": 1e-3, "fatol": 1e-4},
    )
    if res.success or res.fun < objective(best_thresholds):
        best_thresholds = res.x
    return best_thresholds


def build_model(backbone, num_classes, dropout, freeze_early, device):
    if backbone == "biomedclip":
        return OrdinalBiomedCLIP(num_classes=num_classes, dropout=dropout).to(device)
    if backbone == "radimagenet_resnet50":
        return OrdinalRadImageNetResNet50(
            num_classes=num_classes,
            dropout=dropout,
            freeze_early=freeze_early,
        ).to(device)
    return OrdinalResNet18(
        num_classes=num_classes, dropout=dropout, freeze_early=freeze_early
    ).to(device)


def _evaluate(model, loader, criterion, device, return_probs=False):
    model.eval()
    total_loss = 0.0
    all_preds, all_targets, all_probs = [], [], []

    with torch.no_grad():
        for imgs, targets, _, _ in loader:
            imgs, targets = imgs.to(device), targets.to(device)
            logits = model(imgs)
            loss = criterion(logits, targets)
            total_loss += loss.item() * imgs.size(0)

            probs = torch.sigmoid(logits)
            preds = logits_to_predictions(logits)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            if return_probs:
                all_probs.append(probs.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    acc = np.mean(np.array(all_preds) == np.array(all_targets))
    qwk = cohen_kappa_score(all_targets, all_preds, weights="quadratic")

    if return_probs:
        return avg_loss, acc, qwk, np.vstack(all_probs), np.array(all_targets)
    return avg_loss, acc, qwk


def _train(
    train_loader,
    device,
    ckpt_path,
    val_loader=None,
    label="Run",
    backbone="radimagenet_resnet50",
    patience=8,
):
    dropout_rate = 0.25 if backbone == "biomedclip" else 0.3
    model = build_model(
        backbone=backbone,
        num_classes=config.NUM_CLASSES,
        dropout=dropout_rate,
        freeze_early=True,
        device=device,
    )
    # class_weights = _compute_class_weights(train_loader, config.NUM_CLASSES, device, smooth_power=0.35)
    pos_weights = _compute_threshold_pos_weights(train_loader, config.NUM_CLASSES, device, smooth_power=0.5)
    criterion = CoralOrdinalLoss(
        num_classes=config.NUM_CLASSES,
        class_weights=None,
        pos_weights=pos_weights,
    )

    if backbone == "biomedclip":
        vit_params = [p for p in model.visual.parameters() if p.requires_grad]
        head_params = list(model.head.parameters()) + [model.biases]
        optimizer = torch.optim.AdamW(
            [
                {"params": vit_params, "lr": 1e-5, "weight_decay": 1e-2},
                {"params": head_params, "lr": 5e-4, "weight_decay": 1e-2},
            ]
        )
    elif backbone == "radimagenet_resnet50":
        backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
        head_params = list(model.fc.parameters()) + [model.biases]
        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": 1e-4, "weight_decay": 1e-2},
                {"params": head_params, "lr": 5e-4, "weight_decay": 1e-2},
            ]
        )
    else:
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=config.LEARNING_RATE,
            weight_decay=1e-2,
        )

    warmup_epochs = min(3, max(1, config.EPOCHS // 10))
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.2, total_iters=warmup_epochs
    )
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, config.EPOCHS - warmup_epochs)
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_epochs],
    )

    best_qwk = -1.0
    epochs_without_improvement = 0

    for epoch in range(1, config.EPOCHS + 1):
        model.train()
        train_loss = 0.0
        train_preds, train_targets = [], []

        for imgs, targets, _, _ in train_loader:
            imgs, targets = imgs.to(device), targets.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            train_loss += loss.item() * imgs.size(0)
            train_preds.extend(logits_to_predictions(logits).cpu().numpy())
            train_targets.extend(targets.cpu().numpy())

        scheduler.step()
        train_loss /= len(train_loader.dataset)
        train_acc = np.mean(np.array(train_preds) == np.array(train_targets))
        train_qwk = cohen_kappa_score(train_targets, train_preds, weights="quadratic")

        if val_loader is not None:
            val_loss, val_acc, val_qwk = _evaluate(model, val_loader, criterion, device)
            print(
                f"Epoch {epoch:02d}/{config.EPOCHS} | "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2%} | Train QWK: {train_qwk:.4f} | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2%} | Val QWK: {val_qwk:.4f}"
            )
            if val_qwk > best_qwk:
                best_qwk = val_qwk
                epochs_without_improvement = 0
                torch.save(model.state_dict(), ckpt_path)
                print(f"  -> Saved new best model for {label} (Val QWK: {best_qwk:.4f}).")
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    print(f"  -> Early stopping triggered at epoch {epoch} (best Val QWK: {best_qwk:.4f}).")
                    break
        else:
            print(
                f"Epoch {epoch:02d}/{config.EPOCHS} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Train Acc: {train_acc:.2%} | Train QWK: {train_qwk:.4f}"
            )

    if val_loader is None:
        torch.save(model.state_dict(), ckpt_path)
        print(f"  -> Saved final model to {ckpt_path}")
        return train_qwk, None, None

    # Load best fold checkpoint and collect out-of-fold validation probabilities
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    _, _, _, val_probs, val_targets = _evaluate(
        model, val_loader, criterion, device, return_probs=True
    )
    return best_qwk, val_probs, val_targets


def evaluate_test_ensemble(
    ckpt_paths,
    test_loader,
    device,
    backbone="radimagenet_resnet50",
    use_flip_tta=False,
    thresholds=None,
):
    """Evaluates 1 or more saved checkpoints on test_loader using optional tuned thresholds."""
    models_list = []
    dropout_rate = 0.25 if backbone == "biomedclip" else 0.3

    for path in ckpt_paths:
        m = build_model(
            backbone=backbone,
            num_classes=config.NUM_CLASSES,
            dropout=dropout_rate,
            freeze_early=False,
            device=device,
        )
        m.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        m.eval()
        models_list.append(m)

    results = {"R": {"preds": [], "targets": []}, "L": {"preds": [], "targets": []}}

    with torch.no_grad():
        for imgs, targets, sides, _ in test_loader:
            imgs = imgs.to(device)
            avg_probs = sum(torch.sigmoid(m(imgs)) for m in models_list) / len(models_list)

            if use_flip_tta:
                imgs_flipped = torch.flip(imgs, dims=[3])
                probs_flip = sum(torch.sigmoid(m(imgs_flipped)) for m in models_list) / len(models_list)
                avg_probs = 0.5 * (avg_probs + probs_flip)

            if thresholds is not None:
                scores = avg_probs.sum(dim=1).cpu().numpy()
                preds = np.digitize(scores, thresholds)
            else:
                preds = (avg_probs > 0.5).sum(dim=1).cpu().numpy()

            targets_np = targets.numpy()

            for p, t, s in zip(preds, targets_np, sides):
                results[s]["preds"].append(p)
                results[s]["targets"].append(t)

    for side, name in [("R", "ERICA_RIGHT"), ("L", "ERICA_LEFT")]:
        y_true = results[side]["targets"]
        y_pred = results[side]["preds"]
        qwk = cohen_kappa_score(y_true, y_pred, weights="quadratic")
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])

        print(f"\n=== {name} Test Report (QWK: {qwk:.4f}) ===")
        print(classification_report(y_true, y_pred, digits=4, zero_division=0))
        print(f"{name} Raw Confusion Matrix (rows=True, cols=Pred):")
        print(cm)


def train(
    device,
    use_validation=True,
    n_splits=5,
    test_size=0.15,
    backbone="radimagenet_resnet50",
    tune_thresholds=True,
):
    _seed_everything(config.RANDOM_SEED)
    print(f"Using device: {device} | Backbone: {backbone}")
    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    ckpt_paths = []
    optimal_thresholds = None

    if use_validation:
        folds, test_loader = get_kfold_dataloaders(
            n_splits=n_splits, test_size=test_size, backbone=backbone
        )
        fold_qwks = []
        oof_probs_list, oof_targets_list = [], []

        for fold, train_loader, val_loader in folds:
            print(f"\n========== Fold {fold}/{n_splits} ==========")
            ckpt_path = config.CHECKPOINT_DIR / f"best_ordinal_{backbone}_fold{fold}.pth"
            best_qwk, val_probs, val_targets = _train(
                train_loader=train_loader,
                device=device,
                ckpt_path=ckpt_path,
                val_loader=val_loader,
                label=f"Fold {fold}",
                backbone=backbone,
            )
            fold_qwks.append(best_qwk)
            ckpt_paths.append(ckpt_path)
            oof_probs_list.append(val_probs)
            oof_targets_list.append(val_targets)

        print(f"\n=== Mean Validation QWK across {n_splits} folds: {np.mean(fold_qwks):.4f} ===")

        if tune_thresholds and oof_probs_list:
            oof_probs = np.vstack(oof_probs_list)
            oof_targets = np.concatenate(oof_targets_list)
            optimal_thresholds = _optimize_ordinal_thresholds(oof_probs, oof_targets)
            oof_preds = np.digitize(oof_probs.sum(axis=1), optimal_thresholds)
            tuned_qwk = cohen_kappa_score(oof_targets, oof_preds, weights="quadratic")
            tuned_acc = np.mean(oof_preds == oof_targets)
            print(
                f"=== OOF Tuned Thresholds: {np.round(optimal_thresholds, 4).tolist()} "
                f"| OOF Acc: {tuned_acc:.2%} | OOF QWK: {tuned_qwk:.4f} ==="
            )
    else:
        print("\n========== Direct Train-Test Mode (No Validation) ==========")
        train_loader, test_loader = get_train_test_dataloaders(test_size=test_size, backbone=backbone)
        ckpt_path = config.CHECKPOINT_DIR / f"final_ordinal_{backbone}.pth"
        _train(
            train_loader=train_loader,
            device=device,
            ckpt_path=ckpt_path,
            val_loader=None,
            label="Full Train",
            backbone=backbone,
        )
        ckpt_paths.append(ckpt_path)

    return ckpt_paths, optimal_thresholds, test_loader



def re_evaluate_saved_folds(device, backbone="biomedclip", acc_weight=0.55):
    folds, test_loader = get_kfold_dataloaders(n_splits=5, test_size=0.15, backbone=backbone)
    ckpt_paths = [config.CHECKPOINT_DIR / f"best_ordinal_{backbone}_fold{i}.pth" for i in range(1, 6)]

    oof_probs_list, oof_targets_list = [], []
    dropout_rate = 0.25 if backbone == "biomedclip" else 0.3
    dummy_criterion = CoralOrdinalLoss(num_classes=config.NUM_CLASSES)

    for (fold, _, val_loader), path in zip(folds, ckpt_paths):
        m = build_model(backbone, config.NUM_CLASSES, dropout_rate, freeze_early=False, device=device)
        m.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        _, _, _, val_probs, val_targets = _evaluate(m, val_loader, dummy_criterion, device, return_probs=True)
        oof_probs_list.append(val_probs)
        oof_targets_list.append(val_targets)

    oof_probs = np.vstack(oof_probs_list)
    oof_targets = np.concatenate(oof_targets_list)
    scores = oof_probs.sum(axis=1)

    # Grid + Nelder-Mead search with stronger Accuracy weight to stop Class 2 -> Class 1 leakage
    def objective(thresh):
        # Keep t0, t1, t2 in safe anatomical ranges so no class is ever zeroed out
        if not (0.35 <= thresh[0] <= 0.60 and 1.35 <= thresh[1] <= 1.48 and 2.15 <= thresh[2] <= 2.40):
            return 10.0
        preds = np.digitize(scores, thresh)
        qwk = cohen_kappa_score(oof_targets, preds, weights="quadratic")
        acc = np.mean(preds == oof_targets)
        macro_f1 = f1_score(oof_targets, preds, average="macro", zero_division=0)
        # Blend 40% QWK + 35% Accuracy + 25% Macro-F1 (protects minority Classes 0 & 3)
        return -(0.40 * qwk + 0.35 * acc + 0.25 * macro_f1)

    best_x, best_val = [0.5, 1.35, 2.3], 10.0
    # Boundary between Class 0 and Class 1: 0.35 to 0.75, Step: 0.05, Values: 9
    for t0 in np.linspace(0.35, 0.75, 9):
        # Boundary between Class 1 and Class 2: 1.15 to 1.50, Step: 0.05, Values: 8
        for t1 in np.linspace(1.15, 1.50, 15):
            # Boundary between Class 2 and Class 3: 2.10 to 2.55, Step: 0.05, Values: 10
            for t2 in np.linspace(2.10, 2.55, 10):
                val = objective([t0, t1, t2])
                # Lower (better) negative score than best_val, it saves that combination into best_x
                if val < best_val:
                    best_val, best_x = val, [t0, t1, t2]

    res = minimize(objective, x0=best_x, method="Nelder-Mead")
    tuned_thresh = res.x if res.fun < best_val else np.array(best_x)

    oof_preds = np.digitize(scores, tuned_thresh)
    print(
        f"\n[{backbone}] New Balanced Thresholds: {np.round(tuned_thresh, 4).tolist()} "
        f"| OOF Acc: {np.mean(oof_preds == oof_targets):.2%} "
        f"| OOF QWK: {cohen_kappa_score(oof_targets, oof_preds, weights='quadratic'):.4f}"
    )

    evaluate_test_ensemble(
        ckpt_paths=ckpt_paths,
        test_loader=test_loader,
        device=device,
        backbone=backbone,
        use_flip_tta=True,
        thresholds=tuned_thresh,
    )
    return tuned_thresh



if __name__ == "__main__":
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Run 5-Fold CV with RadImageNet-pretrained ResNet-50:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_paths, optimal_thresholds, test_loader = train(device, use_validation=True, n_splits=5,
                                                         test_size=0.15, backbone="radimagenet_resnet50")

    # 2. To compare against BiomedCLIP, uncomment:
    # train(device, use_validation=True, n_splits=5, test_size=0.15, backbone="biomedclip")

    # Re-evaluate BiomedCLIP and ResNet-50 with balanced thresholds + Flip TTA (no retraining needed!)
    # re_evaluate_saved_folds(device, "biomedclip", acc_weight=0.55)
    # re_evaluate_saved_folds(device, "radimagenet_resnet50", acc_weight=0.55)

    # tuned_thresh = evaluate_test_ensemble(
    #     ckpt_paths=ckpt_paths,
    #     test_loader=test_loader,
    #     device=device,
    #     backbone=backbone,
    #     thresholds=optimal_thresholds,
    # )
