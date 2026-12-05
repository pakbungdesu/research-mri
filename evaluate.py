import torch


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

if __name__ == "__main__":
    evaluate()