import random
import numpy as np
import torch
from sklearn.metrics import classification_report, cohen_kappa_score, confusion_matrix
from src import config
from src.dataset import get_kfold_dataloaders, get_train_test_dataloaders
from src.model import CoralOrdinalLoss, OrdinalResNet18, logits_to_predictions


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_class_weights(train_loader, num_classes, device):
    labels = train_loader.dataset.df["label"].values
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = len(labels) / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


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


def _train(train_loader, device, ckpt_path, val_loader=None, label="Run"):
    """
    Shared training loop.
    - If val_loader is provided: tracks validation QWK and saves the best checkpoint.
    - If val_loader is None: trains for all epochs and saves the final checkpoint.
    """
    model = OrdinalResNet18(num_classes=config.NUM_CLASSES, dropout=0.5, freeze_early=True).to(device)
    # class_weights = compute_class_weights(train_loader, config.NUM_CLASSES, device)
    criterion = CoralOrdinalLoss(num_classes=config.NUM_CLASSES, class_weights=None)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.LEARNING_RATE,
        weight_decay=1e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.EPOCHS)

    best_qwk = -1.0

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
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_acc:.2%} | Val QWK: {val_qwk:.4f}"
            )
            if val_qwk > best_qwk:
                best_qwk = val_qwk
                torch.save(model.state_dict(), ckpt_path)
                print(f"  -> Saved new best model for {label} (QWK: {best_qwk:.4f}).")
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


def evaluate_test_ensemble(ckpt_paths, test_loader, device):
    """Evaluates 1 or more saved checkpoints on test_loader using Horizontal Flip TTA."""
    models_list = []

    for path in ckpt_paths:
        m = OrdinalResNet18(num_classes=config.NUM_CLASSES, freeze_early=False).to(device)
        m.load_state_dict(torch.load(path, map_location=device))
        m.eval()
        models_list.append(m)

    results = {"R": {"preds": [], "targets": []}, "L": {"preds": [], "targets": []}}

    with torch.no_grad():
        for imgs, targets, sides, _ in test_loader:
            imgs = imgs.to(device)
            imgs_flipped = torch.flip(imgs, dims=[3])

            probs_orig = sum(torch.sigmoid(m(imgs)) for m in models_list) / len(models_list)
            probs_flip = sum(torch.sigmoid(m(imgs_flipped)) for m in models_list) / len(models_list)
            avg_probs = 0.5 * (probs_orig + probs_flip)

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


def train(use_validation=True, n_splits=5, test_size=0.15):
    """
    Switches cleanly between:
      - use_validation=True  -> 5-Fold Train/Validation + Ensemble Test
      - use_validation=False -> Direct Train/Test (no validation set)
    """
    seed_everything(config.RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    ckpt_paths = []

    if use_validation:
        folds, test_loader = get_kfold_dataloaders(n_splits=n_splits, test_size=test_size)
        fold_qwks = []

        for fold, train_loader, val_loader in folds:
            print(f"\n========== Fold {fold}/{n_splits} ==========")
            ckpt_path = config.CHECKPOINT_DIR / f"best_ordinal_resnet18_fold{fold}.pth"
            best_qwk = _train(
                train_loader=train_loader,
                device=device,
                ckpt_path=ckpt_path,
                val_loader=val_loader,
                label=f"Fold {fold}",
            )
            fold_qwks.append(best_qwk)
            ckpt_paths.append(ckpt_path)

        print(f"\n=== Mean Validation QWK across {n_splits} folds: {np.mean(fold_qwks):.4f} ===")
        return ckpt_paths, test_loader, device
    else:
        print("\n========== Direct Train-Test Mode (No Validation) ==========")
        train_loader, test_loader = get_train_test_dataloaders(test_size=test_size)
        ckpt_path = config.CHECKPOINT_DIR / "final_ordinal_resnet18.pth"
        _train(
            train_loader=train_loader,
            device=device,
            ckpt_path=ckpt_path,
            val_loader=None,
            label="Full Train",
        )
        ckpt_paths.append(ckpt_path)

        return ckpt_paths, test_loader, device


if __name__ == "__main__":
    # Switch between modes easily:
    # train(use_validation=True, n_splits=5, test_size=0.15)
    train(use_validation=False, test_size=0.15)