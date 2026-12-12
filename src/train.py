import random
import numpy as np
import torch
from sklearn.metrics import classification_report, cohen_kappa_score, confusion_matrix
from src import config
from src.dataset import get_kfold_dataloaders, get_train_test_dataloaders
from src.model import (
    CoralOrdinalLoss,
    OrdinalBiomedCLIP,
    OrdinalRadImageNetResNet50,
    OrdinalResNet18,
    logits_to_predictions,
)


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_class_weights(train_loader, num_classes, device, smooth_power=0.5):
    labels = train_loader.dataset.df["label"].values
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    raw_weights = len(labels) / (num_classes * counts)
    # Square-root smoothing prevents extreme gradient spikes from very rare Class 0
    weights = np.power(raw_weights, smooth_power)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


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


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []

    with torch.no_grad():
        for imgs, targets, _, _ in loader:
            imgs, targets = imgs.to(device), targets.to(device)
            logits = model(imgs)
            loss = criterion(logits, targets)
            total_loss += loss.item() * imgs.size(0)

            preds = logits_to_predictions(logits)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    acc = np.mean(np.array(all_preds) == np.array(all_targets))
    qwk = cohen_kappa_score(all_targets, all_preds, weights="quadratic")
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
    model = build_model(
        backbone=backbone,
        num_classes=config.NUM_CLASSES,
        dropout=0.5,
        freeze_early=True,
        device=device,
    )
    class_weights = compute_class_weights(train_loader, config.NUM_CLASSES, device)
    criterion = CoralOrdinalLoss(num_classes=config.NUM_CLASSES, class_weights=class_weights)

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
            weight_decay=1e-1,
        )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.EPOCHS)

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
            optimizer.step()

            train_loss += loss.item() * imgs.size(0)
            train_preds.extend(logits_to_predictions(logits).cpu().numpy())
            train_targets.extend(targets.cpu().numpy())

        scheduler.step()
        train_loss /= len(train_loader.dataset)
        train_acc = np.mean(np.array(train_preds) == np.array(train_targets))
        train_qwk = cohen_kappa_score(train_targets, train_preds, weights="quadratic")

        if val_loader is not None:
            val_loss, val_acc, val_qwk = evaluate(model, val_loader, criterion, device)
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
        return train_qwk

    return best_qwk


def evaluate_test_ensemble(
    ckpt_paths, test_loader, device, backbone="radimagenet_resnet50", use_flip_tta=False
):
    """Evaluates 1 or more saved checkpoints on test_loader."""
    models_list = []

    for path in ckpt_paths:
        m = build_model(
            backbone=backbone,
            num_classes=config.NUM_CLASSES,
            dropout=0.5,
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


def train(use_validation=True, n_splits=5, test_size=0.15, backbone="radimagenet_resnet50"):
    seed_everything(config.RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | Backbone: {backbone}")
    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    ckpt_paths = []

    if use_validation:
        folds, test_loader = get_kfold_dataloaders(
            n_splits=n_splits, test_size=test_size, backbone=backbone
        )
        fold_qwks = []

        for fold, train_loader, val_loader in folds:
            print(f"\n========== Fold {fold}/{n_splits} ==========")
            ckpt_path = config.CHECKPOINT_DIR / f"best_ordinal_{backbone}_fold{fold}.pth"
            best_qwk = _train(
                train_loader=train_loader,
                device=device,
                ckpt_path=ckpt_path,
                val_loader=val_loader,
                label=f"Fold {fold}",
                backbone=backbone,
            )
            fold_qwks.append(best_qwk)
            ckpt_paths.append(ckpt_path)

        print(f"\n=== Mean Validation QWK across {n_splits} folds: {np.mean(fold_qwks):.4f} ===")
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

    return ckpt_paths, test_loader, device


if __name__ == "__main__":
    # 1. Run 5-Fold CV with RadImageNet-pretrained ResNet-50:
    train(use_validation=True, n_splits=5, test_size=0.15, backbone="radimagenet_resnet50")

    # 2. To compare against BiomedCLIP, uncomment:
    # train(use_validation=True, n_splits=5, test_size=0.15, backbone="biomedclip")