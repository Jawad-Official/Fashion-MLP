"""Phase 6: score the best checkpoint on the held-out test set, exactly once.

Nothing here feeds back into training. The test set stands in for new customer photos,
so every number this script prints is the one that goes in the README.
"""
import matplotlib.pyplot as plt
import torch
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassConfusionMatrix,
    MulticlassF1Score,
)

from data import CLASSES, test_loader, test_set
from model import wide_mlp

NUM_CLASSES = len(CLASSES)
CHECKPOINT = "best.pt"
BYTES_PER_FLOAT32 = 4


def load_model():
    # best.pt was saved by Phase 5 exp6, so the architecture (including the dropout layers,
    # which shift the layer indices in the state_dict) has to match it exactly.
    model = wide_mlp(dropout=0.3)
    model.load_state_dict(torch.load(CHECKPOINT))
    model.eval()  # dropout off: every neuron is used at inference time
    return model


@torch.no_grad()
def predict(model):
    """Return predicted and true labels for all 10k test images, in dataset order."""
    preds, labels = [], []
    for x, y in test_loader:
        preds.append(model(x).argmax(dim=1))
        labels.append(y)
    return torch.cat(preds), torch.cat(labels)


def report_scores(preds, labels):
    # Micro accuracy = plain "fraction correct". Macro F1 weights every class equally,
    # so a weak class (Shirt) pulls it down even though the classes are balanced.
    acc = MulticlassAccuracy(num_classes=NUM_CLASSES, average="micro")(preds, labels)
    f1_macro = MulticlassF1Score(num_classes=NUM_CLASSES, average="macro")(preds, labels)
    f1_per_class = MulticlassF1Score(num_classes=NUM_CLASSES, average=None)(preds, labels)

    print(f"test accuracy: {acc.item():.4f}")
    print(f"macro F1:      {f1_macro.item():.4f}")
    print(f"mistakes:      {(preds != labels).sum().item()} / {len(labels)}")

    print("\nF1 per class:")
    for name, score in zip(CLASSES, f1_per_class):
        print(f"  {name:12s} {score.item():.4f}")


def plot_confusion_matrix(cm, path="plots/phase6/confusion_matrix.png"):
    # Rows are the true class, columns the prediction: off-diagonal cells are the errors.
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_xticklabels(CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_yticklabels(CLASSES)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, cm[i, j].item(), ha="center", va="center", fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(path)


def report_top_confusions(cm, k=2):
    off = cm.clone()
    off.fill_diagonal_(0)  # remove the correct predictions

    print(f"\ntop {k} confusions:")
    values, idx = off.flatten().topk(k)
    for v, i in zip(values, idx):
        true, pred = divmod(i.item(), NUM_CLASSES)  # flat index back to (row, column)
        print(f"  true {CLASSES[true]} -> predicted {CLASSES[pred]}: {v.item()} images")


def plot_mistakes(preds, labels, n=16, path="plots/phase6/misclassified.png"):
    wrong_idx = (preds != labels).nonzero().squeeze()[:n]  # first n mistakes in test order

    fig, axes = plt.subplots(4, 4, figsize=(8, 9))
    for ax, i in zip(axes.flat, wrong_idx.tolist()):
        img, true = test_set[i]
        ax.imshow(img.squeeze(), cmap="gray")
        ax.set_title(f"true: {CLASSES[true]}\npred: {CLASSES[preds[i]]}", fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path)


def report_size(model):
    # Every parameter is one float32, so the weights take params x 4 bytes in memory.
    params = sum(p.numel() for p in model.parameters())
    size_mb = params * BYTES_PER_FLOAT32 / 1_000_000
    print(f"\nparameters: {params:,}")
    print(f"model size: {size_mb:.2f} MB (float32)")


def main():
    model = load_model()
    preds, labels = predict(model)

    report_scores(preds, labels)

    cm = MulticlassConfusionMatrix(num_classes=NUM_CLASSES)(preds, labels)
    plot_confusion_matrix(cm)
    report_top_confusions(cm)
    plot_mistakes(preds, labels)
    report_size(model)


if __name__ == "__main__":
    main()
