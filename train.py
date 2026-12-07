import random
import numpy as np
import torch
import torch.nn as nn
from src import config
from src.dataset import get_kfold_dataloaders
from src.model import MultiHeadResNet50


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, criterion, device, heads):
    """Evaluates a single model on a dataloader and returns average loss and per-head accuracies."""
    model.eval()
    total_loss = 0.0
    correct = {h: 0 for h in heads}
    total_samples = len(loader.dataset)

    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            outputs = model(imgs)

            loss = sum(criterion(outputs[h], labels[h].to(device)) for h in heads)
            total_loss += loss.item() * imgs.size(0)

            for h in heads:
                preds = outputs[h].argmax(dim=1)
                correct[h] += (preds == labels[h].to(device)).sum().item()

    avg_loss = total_loss / total_samples
    accuracies = {h: correct[h] / total_samples for h in heads}
    return avg_loss, accuracies


def train(n_splits=5, test_size=0.15):
    """
    Trains MultiHeadResNet50 using StratifiedGroupKFold cross-validation,
    saves the best checkpoint per fold, and evaluates the ensemble on the test set.
    """
    seed_everything(config.RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    heads = ["erica_r", "erica_l"]

    folds, test_loader = get_kfold_dataloaders(n_splits=n_splits, test_size=test_size)
    fold_results = []

    for fold, train_loader, val_loader in folds:
        print(f"\n========== Fold {fold}/{n_splits} ==========")
        model = MultiHeadResNet50(num_classes=config.NUM_CLASSES).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.LEARNING_RATE, weight_decay=1e-4
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.EPOCHS)

        best_val_loss = float("inf")
        best_val_acc = None
        fold_ckpt = config.CHECKPOINT_DIR / f"best_resnet50_fold{fold}.pth"

        for epoch in range(1, config.EPOCHS + 1):
            model.train()
            train_loss = 0.0

            for imgs, labels in train_loader:
                imgs = imgs.to(device)
                optimizer.zero_grad()
                outputs = model(imgs)

                loss = sum(criterion(outputs[h], labels[h].to(device)) for h in heads)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * imgs.size(0)

            scheduler.step()
            train_loss /= len(train_loader.dataset)
            val_loss, val_acc = evaluate(model, val_loader, criterion, device, heads)

            print(
                f"Epoch {epoch:02d}/{config.EPOCHS} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc (R/L): {val_acc['erica_r']:.2%} / {val_acc['erica_l']:.2%}"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_acc = val_acc
                torch.save(model.state_dict(), fold_ckpt)
                print(f"  -> Saved new best model for Fold {fold}.")

        fold_results.append((fold, best_val_loss, best_val_acc))

    # Cross-Validation Summary
    avg_r = sum(r[2]["erica_r"] for r in fold_results) / n_splits
    avg_l = sum(r[2]["erica_l"] for r in fold_results) / n_splits
    print(f"\n=== {n_splits}-Fold Cross-Validation Summary ===")
    print(f"Mean Val Acc ERICA_RIGHT: {avg_r:.2%} | Mean Val Acc ERICA_LEFT: {avg_l:.2%}")

    # Final Ensemble Evaluation on the Held-Out Test Set
    print("\n--- Final Ensemble Test Evaluation ---")
    fold_models = []
    for fold in range(1, n_splits + 1):
        m = MultiHeadResNet50(num_classes=config.NUM_CLASSES).to(device)
        m.load_state_dict(
            torch.load(config.CHECKPOINT_DIR / f"best_resnet50_fold{fold}.pth", map_location=device)
        )
        m.eval()
        fold_models.append(m)

    correct = {h: 0 for h in heads}
    total_samples = len(test_loader.dataset)

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(device)
            avg_probs = {
                h: sum(torch.softmax(m(imgs)[h], dim=1) for m in fold_models) / n_splits
                for h in heads
            }
            for h in heads:
                preds = avg_probs[h].argmax(dim=1)
                correct[h] += (preds == labels[h].to(device)).sum().item()

    print(
        f"Ensemble Test Acc ERICA_RIGHT: {correct['erica_r'] / total_samples:.2%} | "
        f"ERICA_LEFT: {correct['erica_l'] / total_samples:.2%}"
    )


if __name__ == "__main__":
    train()