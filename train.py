import torch
import torch.nn as nn


def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct = 0.0, 0

    for x, y in loader:
        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        correct += (output.argmax(dim=1) == y).sum().item()

    return total_loss / len(loader), correct / len(loader.dataset)


@torch.no_grad()
def validate(model, loader, criterion):
    model.eval()
    total_loss, correct = 0.0, 0

    for x, y in loader:
        output = model(x)
        total_loss += criterion(output, y).item()
        correct += (output.argmax(dim=1) == y).sum().item()

    return total_loss / len(loader), correct / len(loader.dataset)


def fit(model, train_loader, val_loader, optimizer, epochs, patience=None, checkpoint=None):
    """Train for `epochs`, stopping early after `patience` epochs without a new best val loss.

    The best state_dict is saved to `checkpoint` when one is given.
    """
    criterion = nn.CrossEntropyLoss()
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val, bad_epochs = float("inf"), 0

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion)
        val_loss, val_acc = validate(model, val_loader, criterion)

        for key, value in zip(history, (train_loss, train_acc, val_loss, val_acc)):
            history[key].append(value)
        print(f"epoch {epoch}: train loss {train_loss:.4f}, train acc {train_acc:.4f}, "
              f"val loss {val_loss:.4f}, val acc {val_acc:.4f}, gap {train_acc - val_acc:.4f}")

        if val_loss < best_val:
            best_val, bad_epochs = val_loss, 0
            if checkpoint:
                torch.save(model.state_dict(), checkpoint)
        elif patience is not None:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"stopped at epoch {epoch}")
                break

    return history
