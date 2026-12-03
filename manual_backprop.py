import torch
import torch.nn as nn

from data import SEED, train_loader


def main():
    torch.manual_seed(SEED)
    model = nn.Sequential(nn.Flatten(), nn.Linear(784, 64), nn.ReLU(), nn.Linear(64, 10))
    criterion = nn.CrossEntropyLoss()

    x, y = next(iter(train_loader))
    loss = criterion(model(x), y)
    print("loss before:", loss.item())  # about 2.3

    loss.backward()
    for name, p in model.named_parameters():
        print(name, p.grad.shape)

    lr = 0.1
    with torch.no_grad():
        for p in model.parameters():
            p -= lr * p.grad

    print("loss after: ", criterion(model(x), y).item())  # should be lower


if __name__ == "__main__":
    main()
