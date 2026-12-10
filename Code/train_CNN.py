"""Train a custom CNN from scratch (random weights): edible (1) vs. not edible (0).

    python Code/train_CNN.py --smoke          # quick check of every output
    python Code/train_CNN.py --name baseline  # full run

Reads the cache written by build_cache.py (uint8, 0-255, 224x224, padded with black).
Data, splits, augmentation, threshold rule and metrics are the same as in
train_efficientnet.py, so the two runs compare directly; only the model and the
training schedule differ.

Each run writes to results/cnn_scratch/<YYYYMMDD-HHMM>_<name>/ and appends one row
to results/runs.csv.
"""
import argparse
import json
import logging
import random
import time
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from config import CLASSES_DIR, REPO

CACHE = CLASSES_DIR.parents[1] / "cache"
SPLITS = REPO / "Dataset" / "splits"
RESULTS = REPO / "results"
CATEGORIES = ("edible", "conditionally_edible", "poisonous", "deadly")
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
PRECISION_TARGETS = (0.95, 0.90)  # tried in this order
MIN_PREDICTED = 50  # a precision estimate on fewer validation images is not trusted
log = logging.getLogger("train")

# Lecture 11: normalize inputs. The ImageNet statistics are kept so preprocessing is
# identical to the EfficientNet run; from scratch any fixed per-channel normalization works.
NORMALIZE = [v2.ToDtype(torch.float32, scale=True), v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
TRAIN_TRANSFORM = v2.Compose([
    v2.RandomResizedCrop(224, scale=(0.6, 1.0), antialias=True),
    v2.RandomHorizontalFlip(),
    v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
    *NORMALIZE,
])
EVAL_TRANSFORM = v2.Compose(NORMALIZE)


class CachedImages(Dataset):
    """Rows `indices` of one cached split. Each worker opens its own memory map."""

    def __init__(self, split, indices, transform):
        self.path = CACHE / f"{split}_224.npy"
        self.indices = np.asarray(indices)
        self.labels = np.load(CACHE / f"{split}_labels.npy")[self.indices]
        self.transform = transform
        self.images = None  # opened lazily: pickling a memmap would copy the whole array

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        if self.images is None:
            self.images = np.load(self.path, mmap_mode="r")
        image = torch.from_numpy(np.array(self.images[self.indices[i]])).permute(2, 0, 1)
        assert image.dtype == torch.uint8, "cache must be raw uint8 so we normalize only once"
        return self.transform(image), int(self.labels[i])


def make_loader(dataset, args, shuffle):
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle,
                      num_workers=args.workers, pin_memory=True,
                      persistent_workers=args.workers > 0,
                      generator=torch.Generator().manual_seed(args.seed))


def load_split(name):
    """The split CSV, checked against the cached labels (same rows, same order)."""
    df = pd.read_csv(SPLITS / f"{name}.csv")
    labels = np.load(CACHE / f"{name}_labels.npy")
    assert len(df) == len(labels) and (df["label"].to_numpy() == labels).all(), \
        f"{name}: cache does not match the split CSV; rerun build_cache.py"
    return df


def stratified_slice(df, indices, n, seed):
    """n of `indices`, keeping the category proportions (used by --smoke)."""
    part, _ = train_test_split(indices, train_size=n, random_state=seed,
                               stratify=df["category"].to_numpy()[indices])
    return np.sort(part)


class CustomCNN(nn.Module):
    """5 conv blocks (3x3 conv, BatchNorm, ReLU; 2x2 max pool after the first 4), global
    average pooling, dropout and a 2-output head. 224x224x3 -> 14x14x512 -> 512 -> 2."""

    def __init__(self, dropout=0.5):
        super(CustomCNN, self).__init__()

        # Convolutional feature extraction
        self.features = nn.Sequential(

            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            # Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),

            # Block 5
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),

            # Global average pooling
            nn.AdaptiveAvgPool2d((1, 1))
        )

        # Classification head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(512, 2)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def build_model(dropout, device):
    model = CustomCNN(dropout=dropout)
    return model.to(device)


def param_counts(model):
    return {"total": sum(p.numel() for p in model.parameters()),
            "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}


def predict(model, loader, device, tag):
    """P(edible), labels and per-image cross-entropy for every image in `loader`."""
    model.eval()  # Lectures 9 and 15: dropout off, BatchNorm uses its running statistics
    probs, labels, losses = [], [], []
    with torch.inference_mode():  # Lectures 9 and 15: no gradient tracking in evaluation
        assert not model.training and not torch.is_grad_enabled()
        log.info("[%s] eval mode: model.training=%s, grad_enabled=%s",
                 tag, model.training, torch.is_grad_enabled())
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(x)
            logits = logits.float()
            losses.append(nn.functional.cross_entropy(logits, y, reduction="none").cpu())
            probs.append(logits.softmax(1)[:, 1].cpu())
            labels.append(y.cpu())
    model.train()
    return tuple(torch.cat(v).numpy() for v in (probs, labels, losses))


def metrics_at(labels, probs, threshold):
    """Lectures 4 and 5: confusion matrix and the metrics for the Edible class."""
    pred = probs >= threshold
    edible = labels == 1
    tp, fp = int((pred & edible).sum()), int((pred & ~edible).sum())
    fn, tn = int((~pred & edible).sum()), int((~pred & ~edible).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"threshold": float(threshold), "accuracy": (tp + tn) / len(labels),
            "precision": precision, "recall": recall, "f1": f1,
            "balanced_accuracy": (recall + specificity) / 2,
            "predicted_edible": tp + fp, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def choose_threshold(labels, probs):
    """Lectures 4 and 5: threshold for "edible", chosen on validation only.

    Only thresholds that call at least MIN_PREDICTED images edible count. Take the
    highest recall with precision >= 0.95, else with precision >= 0.90, else the
    highest precision. Returns the threshold, the rule used and its target.
    """
    order = np.argsort(-probs, kind="stable")
    p, tp = probs[order], np.cumsum(labels[order] == 1)
    last = np.r_[p[1:] != p[:-1], True]  # a threshold takes all images with a tied score
    thresholds, tp, count = p[last], tp[last], np.flatnonzero(last) + 1
    precision, recall = tp / count, tp / tp[-1]
    enough = count >= MIN_PREDICTED
    for target in PRECISION_TARGETS:
        ok = np.flatnonzero(enough & (precision >= target))
        if len(ok):
            best = ok[np.lexsort((precision[ok], recall[ok]))[-1]]
            rule = f"max recall with precision >= {target:.2f}"
            return float(thresholds[best]), rule, target
    ok = np.flatnonzero(enough)
    best = ok[np.lexsort((recall[ok], precision[ok]))[-1]]
    return float(thresholds[best]), "highest precision (no target reached)", None


def train_one_epoch(model, loader, optimizer, scaler, scheduler, device, weight=None):
    model.train()  # every layer trains, BatchNorm statistics included
    assert all(m.training for m in model.modules())
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y, weight=weight)
        scaler.scale(loss).backward()
        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        # A lowered scale means the optimizer step was skipped (fp16 overflow).
        if scheduler is not None and scaler.get_scale() >= scale_before:
            scheduler.step()
        total_loss += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return total_loss / n, correct / n


def class_weights(labels, device):
    """Inverse class frequency, scaled so a balanced set gets weight 1 for both classes:
    w_c = N / (2 * n_c). Lets the full, imbalanced training split count both classes equally."""
    counts = np.bincount(labels, minlength=2)
    return torch.tensor(len(labels) / (2 * counts), dtype=torch.float32, device=device)


def train(args, run_dir, data, device):
    """Train a CNN from scratch. Saves best.pt and returns history and summary."""

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    train_loader = make_loader(
        CachedImages(args.train_split, data["train_idx"], TRAIN_TRANSFORM),
        args,
        shuffle=True
    )
    weight = None
    if args.class_weights:
        weight = class_weights(train_loader.dataset.labels, device)
        log.info("Class weights (not edible, edible): %s", weight.tolist())

    monitor_loader = make_loader(
        CachedImages("val", data["monitor_idx"], EVAL_TRANSFORM),
        args,
        shuffle=False
    )

    # Custom CNN initialized with random weights.
    model = build_model(args.dropout, device)

    # Make sure ALL model parameters are trainable.
    for p in model.parameters():
        p.requires_grad = True

    counts = param_counts(model)

    log.info(
        "CNN from scratch | total parameters: %s, trainable parameters: %s",
        f"{counts['total']:,}",
        f"{counts['trainable']:,}"
    )

    # Mixed precision training.
    scaler = torch.amp.GradScaler(
        device.type,
        enabled=device.type == "cuda"
    )

    history = []
    best_score = -1.0
    best_epoch = 0
    stale = 0

    start = time.perf_counter()

    # Single-phase training: all CNN layers train from the beginning.
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    # Cosine learning-rate scheduler.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, args.epochs * len(train_loader))
    )

    for epoch in range(1, args.epochs + 1):

        tick = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]

        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            scheduler,
            device,
            weight
        )

        train_seconds = time.perf_counter() - tick

        # Validation.
        probs, labels, losses = predict(
            model,
            monitor_loader,
            device,
            f"epoch {epoch} val"
        )

        val = metrics_at(labels, probs, 0.5)

        row = {
            "epoch": epoch,
            "lr": lr,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": float(losses.mean()),
            "val_balanced_loss": float(
                (losses[labels == 0].mean()
                 + losses[labels == 1].mean()) / 2
            ),
            "val_accuracy": val["accuracy"],
            "val_precision": val["precision"],
            "val_recall": val["recall"],
            "val_f1": val["f1"],
            "val_balanced_accuracy": val["balanced_accuracy"],
            "train_seconds": train_seconds,
            "seconds": time.perf_counter() - tick
        }

        history.append(row)

        log.info(
            "epoch %d | lr %.2e | train loss %.4f acc %.4f "
            "| val loss %.4f (balanced %.4f) acc %.4f "
            "P %.4f R %.4f F1 %.4f BA %.4f "
            "| %.1f s (train %.1f s)",
            epoch, lr,
            train_loss, train_acc,
            row["val_loss"], row["val_balanced_loss"],
            val["accuracy"], val["precision"],
            val["recall"], val["f1"],
            val["balanced_accuracy"],
            row["seconds"], train_seconds
        )

        # Save the best model based on validation balanced accuracy.
        if val["balanced_accuracy"] > best_score:

            best_score = val["balanced_accuracy"]
            best_epoch = epoch
            stale = 0

            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "dropout": args.dropout,
                    "val_balanced_accuracy": best_score
                },
                run_dir / "best.pt"
            )

        else:
            stale += 1

        # Early stopping.
        if stale >= args.patience:
            log.info(
                "Early stopping: no improvement in %d epochs",
                args.patience
            )
            break

    return {
        "history": history,
        "param_counts": {"cnn": counts},
        "class_weights": None if weight is None else weight.tolist(),
        "best_epoch": best_epoch,
        "best_val_monitor_balanced_accuracy": best_score,
        "minutes_trained": (time.perf_counter() - start) / 60
    }


def plot_curves(history, path, train_label="train (50/50)"):
    """Lecture 3: train vs. validation curves to diagnose under- and overfitting."""
    epochs = [r["epoch"] for r in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    panels = (("Loss", [("train_loss", train_label, "-"),
                        ("val_loss", "validation (real mix)", "-"),
                        ("val_balanced_loss", "validation, class-balanced", "--")]),
              ("Accuracy", [("train_accuracy", train_label, "-"),
                            ("val_accuracy", "validation (real mix)", "-"),
                            ("val_balanced_accuracy", "validation, balanced", "--")]))
    for ax, (title, lines) in zip(axes, panels):
        for key, label, style in lines:
            ax.plot(epochs, [r[key] for r in history], style, marker="o", label=label)
        ax.set(title=title, xlabel="Epoch")
        ax.set_xticks(epochs)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(m, title, path):
    matrix = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    share = matrix / matrix.sum(1, keepdims=True).clip(min=1)
    names = ["not edible", "edible"]
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{matrix[i, j]:,}\n{share[i, j]:.1%}", ha="center", va="center",
                    color="white" if share[i, j] > 0.5 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=names, yticklabels=names,
           xlabel="Predicted", ylabel="Actual", title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pr(labels, probs, marks, target, path):
    """Lectures 4 and 5: precision vs. recall for Edible across all thresholds."""
    precision, recall, thresholds = precision_recall_curve(labels, probs)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, label=f"validation (AP {average_precision_score(labels, probs):.3f})")
    for (name, m), marker in zip(marks.items(), "*o"):
        ax.plot(m["recall"], m["precision"], marker, markersize=12, linestyle="none",
                label=f"{name} t={m['threshold']:.4f}: P {m['precision']:.3f}, R {m['recall']:.3f}")
    for t, style in zip(PRECISION_TARGETS, (":", "--")):
        used = " (used)" if t == target else ""
        ax.axhline(t, color="gray", linestyle=style, label=f"precision {t:.2f}{used}")
    ax.set(xlabel="Recall (edible)", ylabel="Precision (edible)", xlim=(0, 1), ylim=(0, 1.02),
           title="Precision-recall, validation set")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def category_table(split, categories, probs, thresholds):
    rows = []
    for name, t in thresholds.items():
        for category in CATEGORIES:
            mask = categories == category
            called = int((probs[mask] >= t).sum())
            rows.append({"split": split, "threshold_name": name, "threshold": t,
                         "category": category, "images": int(mask.sum()),
                         "called_edible": called, "called_not_edible": int(mask.sum()) - called,
                         "fraction_called_edible": called / max(1, int(mask.sum()))})
    return rows


def evaluate(args, run_dir, data, device):
    """Pick the threshold on validation, then score the test set once."""
    checkpoint = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
    model = build_model(checkpoint["dropout"], device)
    model.load_state_dict(checkpoint["model"])
    log.info("Loaded best.pt (epoch %d)", checkpoint["epoch"])

    results = {}
    for split in ("val", "test"):  # test is only scored after the threshold is fixed
        idx = data[f"{split}_idx"]
        loader = make_loader(CachedImages(split, idx, EVAL_TRANSFORM), args, shuffle=False)
        probs, labels, losses = predict(model, loader, device, f"full {split}")
        if split == "val":
            chosen, rule, target = choose_threshold(labels, probs)
            thresholds = {"chosen": chosen, "default": 0.5}
            log.info("Threshold %.4f chosen on validation by rule: %s, at least %d images "
                     "predicted edible", chosen, rule, MIN_PREDICTED)
        results[split] = {"loss": float(losses.mean()),
                          "average_precision": float(average_precision_score(labels, probs)),
                          "at": {n: metrics_at(labels, probs, t) for n, t in thresholds.items()}}
        results[split]["probs"], results[split]["labels"] = probs, labels
        results[split]["categories"] = data[f"{split}_df"]["category"].to_numpy()[idx]
        for name, m in results[split]["at"].items():
            log.info("%s @ %s threshold %.4f: P %.4f R %.4f F1 %.4f BA %.4f acc %.4f "
                     "(%d called edible)", split, name, m["threshold"], m["precision"],
                     m["recall"], m["f1"], m["balanced_accuracy"], m["accuracy"],
                     m["predicted_edible"])

    table = []
    for split, r in results.items():
        table += category_table(split, r["categories"], r["probs"], thresholds)
        np.savez_compressed(run_dir / f"{split}_predictions.npz", p_edible=r["probs"],
                            label=r["labels"], index=data[f"{split}_idx"])
    pd.DataFrame(table).to_csv(run_dir / "per_category.csv", index=False)
    log.info("Per-category predictions:\n%s", pd.DataFrame(table).to_string(index=False))

    for name, m in results["test"]["at"].items():
        plot_confusion(m, f"Test set, {name} threshold {m['threshold']:.4f}",
                       run_dir / f"confusion_{name}.png")
    plot_pr(results["val"]["labels"], results["val"]["probs"], results["val"]["at"],
            target, run_dir / "pr_curve.png")

    summary = {"chosen_threshold": chosen, "threshold_rule": rule,
               "precision_target_used": target, "min_predicted_edible": MIN_PREDICTED}
    for split, r in results.items():
        summary[split] = {k: r[k] for k in ("loss", "average_precision", "at")}
    return summary


def append_run_row(args, run_dir, metrics):
    test = metrics["test"]["at"]
    row = {"run_folder": run_dir.relative_to(REPO).as_posix(), "smoke": args.smoke,
           "train_split": args.train_split, "class_weights": args.class_weights,
           "train_images": metrics["config"]["image_counts"]["train"],
           "batch_size": args.batch_size, "dropout": args.dropout,
           "model": "cnn_scratch", "epochs_max": args.epochs,
           "epochs_run": len(metrics["history"]), "lr": args.lr,
           "weight_decay": args.weight_decay, "seed": args.seed,
           "best_epoch": metrics["best_epoch"],
           "val_monitor_balanced_accuracy": metrics["best_val_monitor_balanced_accuracy"],
           "val_full_balanced_accuracy_at_0.5":
               metrics["val"]["at"]["default"]["balanced_accuracy"],
           "chosen_threshold": metrics["chosen_threshold"],
           "threshold_rule": metrics["threshold_rule"]}
    for name, suffix in (("default", "0.5"), ("chosen", "chosen")):
        for key in ("precision", "recall", "f1"):
            row[f"test_{key}_{suffix}"] = test[name][key]
    row["minutes_trained"] = round(metrics["minutes_trained"], 2)
    path = RESULTS / "runs.csv"
    # Rewrite the whole table so that older rows stay aligned if columns change.
    old = [pd.read_csv(path, dtype=str)] if path.exists() else []
    pd.concat([*old, pd.DataFrame([row])]).to_csv(path, index=False)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--name", default="baseline", help="short name used in the run folder")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=30,
                   help="maximum epochs; the cosine schedule spans all of them")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-split", default="train",
                   help="training split: train (balanced 10k) or train_full (whole 70%% pool)")
    p.add_argument("--class-weights", action="store_true",
                   help="weight the loss by inverse class frequency of the training split")
    p.add_argument("--smoke", action="store_true",
                   help="1 epoch on 500 images and small val/test slices")
    args = p.parse_args()
    if args.smoke:
        args.epochs, args.name = 1, "smoke"
    return args


def main():
    args = parse_args()
    stamp = f"{datetime.now():%Y%m%d-%H%M}_{args.name}"
    run_dir = RESULTS / "cnn_scratch" / stamp
    k = 2
    while run_dir.exists():  # never overwrite an earlier run
        run_dir = run_dir.with_name(f"{stamp}-{k}")
        k += 1
    run_dir.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(run_dir / "train.log", encoding="utf-8")])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    gpu = torch.cuda.get_device_name() if device.type == "cuda" else "none"
    log.info("Run folder: %s", run_dir)
    log.info("Device: %s (%s), torch %s", device, gpu, torch.__version__)
    log.info("Config: %s", vars(args))

    data = {}
    for split in ("train", "val", "test"):
        data[f"{split}_df"] = load_split(args.train_split if split == "train" else split)
        data[f"{split}_idx"] = np.arange(len(data[f"{split}_df"]))
    data["monitor_idx"] = np.load(CACHE / "val_monitor_idx.npy")
    if args.smoke:
        for key, df_key, n in (("train_idx", "train_df", 500), ("monitor_idx", "val_df", 200),
                               ("val_idx", "val_df", 500), ("test_idx", "test_df", 500)):
            data[key] = stratified_slice(data[df_key], data[key], n, args.seed)
    sizes = {k: len(data[f"{k}_idx"]) for k in ("train", "monitor", "val", "test")}
    log.info("Images: %s", sizes)
    log.info("Transforms: train %s\neval %s", TRAIN_TRANSFORM, EVAL_TRANSFORM)

    while True:
        try:
            trained = train(args, run_dir, data, device)
            break
        except torch.cuda.OutOfMemoryError:
            if args.batch_size <= 8:
                raise
            args.batch_size //= 2
            log.warning("CUDA out of memory: restarting with batch size %d", args.batch_size)
        torch.cuda.empty_cache()  # outside `except`, so the failed model is released

    plot_curves(trained["history"], run_dir / "training_curves.png",
                "train (50/50)" if args.train_split == "train"
                else f"train ({args.train_split}, real mix)")
    config = {**vars(args), "model": "CustomCNN, 5 conv blocks, random init, 2-output head",
              "optimizer": "AdamW, all layers, single phase",
              "schedule": "cosine over all epochs, per batch",
              "train_transform": str(TRAIN_TRANSFORM), "eval_transform": str(EVAL_TRANSFORM),
              "normalize_mean": IMAGENET_MEAN, "normalize_std": IMAGENET_STD,
              "train_class_weights": trained["class_weights"],
              "image_counts": sizes, "device": gpu, "torch": torch.__version__}
    metrics = {"config": config, **trained, **evaluate(args, run_dir, data, device)}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    append_run_row(args, run_dir, metrics)
    log.info("Done. Trained %.1f minutes; outputs in %s", trained["minutes_trained"], run_dir)


if __name__ == "__main__":
    main()
