import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

DATA_DIR = "data"
BATCH_SIZE = 64
SEED = 42

to_tensor = transforms.ToTensor()

full_train = datasets.FashionMNIST(DATA_DIR, train=True, download=True, transform=to_tensor)
test_set = datasets.FashionMNIST(DATA_DIR, train=False, download=True, transform=to_tensor)
CLASSES = test_set.classes

# Same indices torch.utils.data.random_split produces with this generator, kept explicit so
# the augmented train set below reuses the exact 50k / 10k split.
split = torch.randperm(len(full_train), generator=torch.Generator().manual_seed(SEED)).tolist()
train_idx, val_idx = split[:50_000], split[50_000:]

train_set = Subset(full_train, train_idx)
val_set = Subset(full_train, val_idx)

train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)


def augmented_train_set():
    """The same 50k train split with random horizontal flips. Validation is never flipped."""
    flip = transforms.Compose([transforms.RandomHorizontalFlip(), transforms.ToTensor()])
    return Subset(datasets.FashionMNIST(DATA_DIR, train=True, transform=flip), train_idx)


def show_samples(path="plots/phase1/samples.png"):
    x, y = next(iter(train_loader))
    print(x.shape, y.shape)  # expect [64, 1, 28, 28] and [64]

    fig, axes = plt.subplots(2, 4, figsize=(8, 4))
    for ax, img, label in zip(axes.flat, x[:8], y[:8]):
        ax.imshow(img.squeeze(), cmap="gray")
        ax.set_title(CLASSES[label])
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path)


if __name__ == "__main__":
    show_samples()
