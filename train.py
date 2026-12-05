import torch
import torch.nn as nn
from src import config
from src.dataset import get_dataloaders
from src.model import MultiHeadResNet50


def evaluate(model, loader, criterion, device, heads):
    """Evaluates the model on a given dataloader and returns average loss and per-head accuracies.
    args:
        model (nn.Module): The trained model to evaluate.
        loader (DataLoader): The dataloader for the dataset to evaluate on.
        criterion (nn.Module): The loss function used during training.
        device (torch.device): The device to run the evaluation on (CPU or GPU).
        heads (list): A list of head names to evaluate (e.g., ["erica_r", "erica_l"]).

    returns:
        avg_loss (float): The average loss over the entire dataset.
        accuracies (dict): A dictionary containing the accuracy for each head.
    """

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


def train(val_size=0.1765, test_size=0.15):
    '''Trains the MultiHeadResNet50 model on the brain MRI dataset and evaluates it on validation and test sets.
    args:
        val_size (float): The proportion of the training data to use for validation.
        test_size (float): The proportion of the entire dataset to use for testing.
    returns:
        None
    '''
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    best_model_path = config.CHECKPOINT_DIR / "best_resnet50.pth"

    # Unpack all 3 dataloaders using your updated function signature
    train_loader, val_loader, test_loader = get_dataloaders(
        val_size=val_size, test_size=test_size
    )

    model = MultiHeadResNet50(num_classes=config.NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE)

    best_val_loss = float("inf")
    heads = ["erica_r", "erica_l"]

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
            torch.save(model.state_dict(), best_model_path)
            print("  -> Saved new best model.")

    # Final unbiased evaluation on the held-out test set using the best checkpoint
    print("\n--- Final Test Evaluation ---")
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    test_loss, test_acc = evaluate(model, test_loader, criterion, device, heads)
    print(
        f"Test Loss: {test_loss:.4f} | "
        f"Test Acc ERICA_RIGHT: {test_acc['erica_r']:.2%} | "
        f"Test Acc ERICA_LEFT: {test_acc['erica_l']:.2%}"
    )


if __name__ == "__main__":
    train()