import torch.nn as nn


def baseline_mlp():
    """Phase 3 and 4: 784 -> 256 -> 128 -> 10."""
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, 256), nn.ReLU(),
        nn.Linear(256, 128), nn.ReLU(),
        nn.Linear(128, 10),
    )


def wide_mlp(dropout=0.0):
    """Phase 5 and 6: 784 -> 512 -> 512 -> 10, with dropout after each hidden layer."""
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, 512), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(512, 512), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(512, 10),
    )
