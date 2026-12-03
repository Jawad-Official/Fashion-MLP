# Fashion-MNIST MLP: from hand-checked gradients to a tested classifier

A plain multilayer perceptron (only `nn.Linear` layers, no CNNs, no pretrained weights) that tags clothing photos into 10 categories. The point of the project is the process, not just the score: every training setting is backed by a measured run, and the test set is used only once, at the very end.

**Result:** **87.71% test accuracy** and **0.877 macro F1**, from a 669,706-parameter model that takes **2.68 MB** in float32. That is 0.29 points short of the 88% target (see [Phase 6](#phase-6-evaluate-on-the-test-set)).

## The problem

An online clothing store gets thousands of seller uploads a day, and someone tags each one by hand. The goal is a small, fast baseline that tags the category automatically, with evidence for 3 questions before anyone trusts it:

1. Do we understand what the model does inside? ([Phase 2](#phase-2-backpropagation))
2. Were the training settings picked on purpose, or by luck? ([Phases 3](#phase-3-mlp-baseline) and [4](#phase-4-learning-rate-and-momentum))
3. Will it work on new photos, not just the ones it trained on? ([Phases 5](#phase-5-fighting-overfitting) and [6](#phase-6-evaluate-on-the-test-set))

**Data:** [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), 70,000 grayscale 28×28 images in 10 balanced classes: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot. The 4 "tops" classes look alike at this resolution, so most errors are expected there.

## Repository layout

```
fashion-mlp/
├── data.py             # Phase 1: dataset, 50k/10k/10k split, DataLoaders
├── manual_backprop.py  # Phase 2: one forward/backward pass and a manual SGD step
├── model.py            # MLP definitions (baseline and wide)
├── train.py            # train/validation loops, early stopping, checkpointing
├── experiments.py      # Phases 3 to 5
├── evaluate.py         # Phase 6: test-set metrics and plots
├── best.pt             # final checkpoint (Phase 5, exp6)
├── logs/               # per-epoch logs of the Phase 5 runs
├── plots/              # every figure in this README, by phase
└── requirements.txt
```

## How to run

```bash
pip install -r requirements.txt

python data.py                     # Phase 1: prints a batch shape, saves sample images
python manual_backprop.py          # Phase 2
python experiments.py phase3       # Phase 3: ReLU baseline
python experiments.py phase4       # Phase 4: 8-run lr x momentum sweep
python experiments.py phase5       # Phase 5: all six runs (or --exp exp6 for one)
python evaluate.py                 # Phase 6: test metrics on best.pt
```

The dataset downloads to `data/` on the first run. Everything runs on a CPU in minutes. Every run is seeded with `torch.manual_seed(42)`, so runs are comparable with each other.

## Phase 1: Data

The 60k training images are split into **50k train / 10k validation** with a fixed generator (seed 42). The 10k test set is not touched until Phase 6. All tuning decisions below come from the validation set, because tuning on the test set would make the final number a lie. The batch size is 64, and inputs are `ToTensor()` only (pixels scaled to [0, 1]).

```
torch.Size([64, 1, 28, 28]) torch.Size([64])
```

![8 training samples with labels](plots/phase1/samples.png)

## Phase 2: Backpropagation

A tiny network (784 → 64 → ReLU → 10) is run on one batch. The script backpropagates the cross-entropy loss, prints the shape of each gradient, and then applies one SGD step by hand (`p -= lr * p.grad`, lr 0.1) instead of using an optimizer:

| | Loss on the batch |
|---|---|
| Before the step | 2.3427 (≈ ln 10, an untrained 10-way guess) |
| After one manual step | 2.2280 |

The loss drops after a single step in the negative-gradient direction, so the update rule works.

> **Status:** the gradients here come from autograd. The hand-derived gradients (starting from `dL/dlogits = (softmax − one_hot) / N`) and the `torch.allclose` check against autograd are not in the code yet.

## Phase 3: MLP baseline

`784 → 256 → ReLU → 128 → ReLU → 10`, trained with `nn.CrossEntropyLoss` on raw logits (no softmax before the loss) and plain SGD at lr 0.01 for 15 epochs.

| Epoch | Train loss | Val loss | Val acc |
|---|---|---|---|
| 1 | 1.5236 | 0.9122 | 65.82% |
| 5 | 0.5241 | 0.5143 | 81.99% |
| 10 | 0.4391 | 0.4691 | 83.36% |
| 15 | 0.4017 | 0.4205 | **85.27%** |

The baseline needs all 15 epochs to clear 85%: plain SGD at lr 0.01 is still improving steadily at the end, which is the slow convergence that Phase 4 fixes. Full log: [`logs/phase3_baseline.txt`](logs/phase3_baseline.txt).

**Baseline: 85.27% val accuracy.** This is the reference number every later change has to beat.

> **Status:** the Sigmoid comparison run and the layer-1 gradient-norm logging are not in the code yet.

## Phase 4: Learning rate and momentum

The baseline model was trained on a grid of 4 learning rates × 2 momentum values, 5 epochs each. All runs started from the same seed.

![Validation loss for the 8 runs](plots/phase4/lr_sweep.png)

Validation loss after each epoch:

| lr | momentum | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 | Epoch 5 | Verdict |
|---|---|---|---|---|---|---|---|
| 0.001 | 0 | 2.2365 | 2.1244 | 1.9188 | 1.6386 | 1.3958 | Crawls |
| 0.01 | 0 | 0.9122 | 0.7083 | 0.6216 | 0.5672 | 0.5143 | Steady but slow |
| 0.1 | 0 | 0.7384 | 0.4700 | 0.9662 | 0.5066 | 0.3579 | Fast but spiky |
| 1.0 | 0 | 2.3861 | 1.7866 | 1.7375 | 2.3542 | 2.3424 | Diverges |
| 0.001 | 0.9 | 0.9203 | 0.7134 | 0.6050 | 0.5553 | 0.5156 | Steady but slow |
| **0.01** | **0.9** | **0.4759** | **0.4269** | **0.3877** | **0.3716** | **0.3462** | **Winner** |
| 0.1 | 0.9 | 0.5185 | 0.4954 | 0.4352 | 0.4471 | 0.3902 | Noisy |
| 1.0 | 0.9 | 2.3188 | 2.3412 | 2.3266 | 2.3190 | 2.3073 | Diverges |

**Pick: lr 0.01, momentum 0.9.** It had the lowest validation loss at every epoch, and its loss went down every epoch.

**Why the others failed:**

- **lr 1.0 diverged:** with or without momentum, each step overshoots. The loss sits at about 2.30 ≈ ln 10, which is the loss of a uniform guess over 10 classes, and validation accuracy fell to about 10%, so the network collapsed to chance.
- **lr 0.001 without momentum crawled:** the steps are so small that after 5 epochs the loss is still where the good runs were after 1.
- **The middle runs:** momentum 0.9 scales the effective step by about 1/(1 − 0.9) = 10×. That is why `lr 0.001 + momentum` and `lr 0.01 without momentum` trace almost the same curve, and why `lr 0.1 + momentum` (effective step about 1.0) and `lr 0.1` alone bounce. The winner sits at the largest effective step that still descends smoothly.

## Phase 5: Fighting overfitting

**Setup:** to make overfitting visible, the model is first broken on purpose. A wider net (`784 → 512 → 512 → 10`) is trained for 30 epochs on only **5k** training images, with the Phase 4 optimizer (SGD, lr 0.01, momentum 0.9). Each fix is then added **on its own** to that same setup, so its effect can be measured alone. Finally, all 4 fixes are combined on the full 50k set.

| Run | Change from exp1 | Data | Epochs | Train acc | Val acc | Gap |
|---|---|---|---|---|---|---|
| exp1 | none (forced overfit) | 5k | 30 | 91.08% | 85.16% | 5.92 pts |
| exp2 | `Dropout(0.3)` after each hidden layer | 5k | 30 | 89.82% | 84.75% | 5.07 pts |
| exp3 | `weight_decay=1e-4` | 5k | 30 | 89.20% | 84.96% | 4.24 pts |
| exp4 | `RandomHorizontalFlip`, train only | 5k | 30 | 88.56% | 84.50% | 4.06 pts |
| exp5 | early stopping, patience 3 on val loss | 5k | 24 (best: 21) | 86.96% | 85.11% | 1.85 pts |
| **exp6** | **all 4 fixes** | **50k** | **23 (best: 20)** | **89.36%** | **88.92%** | **0.44 pts** |

The numbers are from the final epoch, or from the saved best epoch for the early-stopping runs. Train accuracy is measured during training, so dropout and flipping are active when it is counted. Full per-epoch logs are in [`logs/phase5_runs.txt`](logs/phase5_runs.txt).

| exp1: forced overfit | exp2: dropout | exp3: weight decay |
|---|---|---|
| ![exp1](plots/phase5/exp1.png) | ![exp2](plots/phase5/exp2.png) | ![exp3](plots/phase5/exp3.png) |
| **exp4: horizontal flip** | **exp5: early stopping** | **exp6: all fixes, 50k images** |
| ![exp4](plots/phase5/exp4.png) | ![exp5](plots/phase5/exp5.png) | ![exp6](plots/phase5/exp6.png) |

**Findings:**

- **The overfit is real:** in exp1, train loss keeps falling to 0.24 while val loss flattens around 0.45, and the train/val gap grows from negative to about 6–7 points.
- **Each regularizer narrows the gap, but none raises val accuracy on 5k images.** Dropout, weight decay and flipping each cut the gap by 1–2 points while val accuracy stays at 84.5–85%. They stop the model from memorizing, but they cannot add information that 5k images do not contain.
- **Early stopping gives the smallest gap on 5k** (1.85 points), because it keeps the weights from before the memorizing starts, and it saves 6 epochs of compute.
- **More data beats every regularizer.** exp6 adds the other 45k images: val accuracy jumps about 4 points to 88.92% and the gap almost disappears. Its checkpoint (`best.pt`, the epoch with the lowest val loss) is the final model.

## Phase 6: Evaluate on the test set

`best.pt` was loaded and run on the 10k test images **once**. All metrics come from `torchmetrics`.

| Metric | Value |
|---|---|
| Test accuracy | **87.71%** (1,229 mistakes out of 10,000) |
| Macro F1 | **0.8770** |
| Parameters | 669,706 |
| Model size (params × 4 bytes, float32) | **2.68 MB** |

F1 per class:

| Class | F1 | | Class | F1 |
|---|---|---|---|---|
| Trouser | 0.9777 | | Dress | 0.8822 |
| Bag | 0.9688 | | T-shirt/top | 0.8192 |
| Sandal | 0.9596 | | Coat | 0.7976 |
| Ankle boot | 0.9510 | | Pullover | 0.7853 |
| Sneaker | 0.9369 | | **Shirt** | **0.6920** |

![Confusion matrix on the test set](plots/phase6/confusion_matrix.png)

**The 2 most confused class pairs:**

1. **T-shirt/top ↔ Shirt: 248 errors** (135 T-shirts predicted as Shirt, 113 Shirts predicted as T-shirt). These are the two most frequent single mistakes.
2. **Pullover ↔ Coat: 202 errors** (102 Pullovers predicted as Coat, 100 Coats predicted as Pullover).

Both pairs are long- or short-sleeved tops with the same silhouette at 28×28. The cue that separates them (a collar, buttons, a zipper, the fabric texture) is a few pixels wide, and an MLP gets no spatial structure to find it. As expected, Shirt is the weakest class: it is confused with all 3 of the other tops.

16 misclassified test images (the first 16 in test-set order):

![16 misclassified test images](plots/phase6/misclassified.png)

Many of these are hard for a person too: a dark, textured coat read as a pullover, a long dress read as a coat, a boot with a low shaft read as a sneaker.

**Against the targets:**

| Check | Target | Result |
|---|---|---|
| Baseline val accuracy (Phase 3) | ≥ 85% | 85.27% |
| Final model beats the baseline (Phase 5) | yes | 88.92% vs 85.27% val (+3.65 pts) |
| Test accuracy (Phase 6) | ≥ 88% | **87.71%, missed by 0.29 pts** |

Test accuracy is 1.2 points below the 88.92% validation accuracy. Some drop is expected: the checkpoint was chosen because it scored best on validation, so the validation number is slightly optimistic.

## Deployment notes

At 2.68 MB and about 670k multiply-adds per image, the model fits comfortably on the cheapest CPU server. The weak spot is the tops group. In production, low-confidence predictions among T-shirt, Shirt, Pullover and Coat are the ones to route to a human for review.

## What I would try next

- **Train longer with a learning-rate schedule.** exp6 stopped at epoch 23 while val loss was still slowly falling (0.314 at epoch 15, 0.301 at epoch 20). A patience above 3, or decaying the lr, may close the last 0.3 points.
- **Normalize the inputs** with the dataset mean and std, which usually speeds up SGD.
- **Measure each fix on the full 50k set.** On 5k images, dropout, weight decay and flipping only narrowed the gap, so their individual value at full scale is still unmeasured.
- **Move to a small CNN** once the MLP baseline is accepted. The remaining errors are spatial-detail errors, which convolutions are built for.
