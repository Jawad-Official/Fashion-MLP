import argparse

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, Subset

from data import BATCH_SIZE, SEED, augmented_train_set, train_loader, train_set, val_loader
from model import baseline_mlp, wide_mlp
from train import fit

BEST_LR, BEST_MOMENTUM = 0.01, 0.9  # Phase 4 winner

LR_GRID = [0.001, 0.01, 0.1, 1.0]
MOMENTUM_GRID = [0.0, 0.9]

# Phase 5: exp1 forces overfitting, exp2-5 add one fix each, exp6 combines all on the full 50k set.
PHASE5_EXPERIMENTS = {
    "exp1": {},
    "exp2": {"dropout": 0.3},
    "exp3": {"weight_decay": 1e-4},
    "exp4": {"augment": True},
    "exp5": {"patience": 3},
    "exp6": {"dropout": 0.3, "weight_decay": 1e-4, "augment": True, "patience": 3,
             "full_data": True, "checkpoint": "best.pt"},
}


def sgd(model, lr=BEST_LR, momentum=BEST_MOMENTUM, weight_decay=0.0):
    return torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)


def phase3_baseline():
    torch.manual_seed(SEED)
    model = baseline_mlp()
    fit(model, train_loader, val_loader, sgd(model, lr=0.01, momentum=0.0), epochs=15)


def phase4_lr_sweep(epochs=5, path="plots/phase4/lr_sweep.png"):
    runs = {}
    for momentum in MOMENTUM_GRID:
        for lr in LR_GRID:
            print(f"\nlr={lr}, momentum={momentum}")
            torch.manual_seed(SEED)
            model = baseline_mlp()
            history = fit(model, train_loader, val_loader, sgd(model, lr, momentum), epochs)
            runs[(lr, momentum)] = history["val_loss"]

    winner = min(runs, key=lambda k: runs[k][-1])
    fig, ax = plt.subplots(figsize=(10, 6))
    for (lr, momentum), losses in runs.items():
        failed = losses[-1] > 1.0  # diverged or still crawling after `epochs` epochs
        ax.plot(range(1, epochs + 1), losses, marker="o",
                linewidth=3.0 if (lr, momentum) == winner else 1.8,
                linestyle="--" if failed else "-",
                label=f"lr={lr}, mom={momentum}" + (" (winner)" if (lr, momentum) == winner else ""))

    ax.set_title("Validation Loss Across 8 (Learning Rate, Momentum) Pairs")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Loss")
    ax.set_xticks(range(1, epochs + 1))
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=300)


def phase5_run(name, dropout=0.0, weight_decay=0.0, augment=False, patience=None,
               full_data=False, checkpoint=None, epochs=30):
    print(f"\n{name}")
    torch.manual_seed(SEED)
    dataset = augmented_train_set() if augment else train_set
    if not full_data:
        dataset = Subset(dataset, range(5_000))
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = wide_mlp(dropout)
    history = fit(model, loader, val_loader, sgd(model, weight_decay=weight_decay),
                  epochs, patience, checkpoint)

    fig, ax = plt.subplots()
    ax.plot(history["train_loss"], label="train loss")
    ax.plot(history["val_loss"], label="val loss")
    ax.set_xlabel("epoch")
    ax.legend()
    fig.savefig(f"plots/phase5/{name}.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Fashion-MNIST MLP experiments (Phases 3 to 5)")
    parser.add_argument("phase", choices=["phase3", "phase4", "phase5"])
    parser.add_argument("--exp", choices=list(PHASE5_EXPERIMENTS),
                        help="run a single Phase 5 experiment instead of all six")
    args = parser.parse_args()

    if args.phase == "phase3":
        phase3_baseline()
    elif args.phase == "phase4":
        phase4_lr_sweep()
    else:
        names = [args.exp] if args.exp else list(PHASE5_EXPERIMENTS)
        for name in names:
            phase5_run(name, **PHASE5_EXPERIMENTS[name])


if __name__ == "__main__":
    main()
