"""4-class version of the baseline: edible, conditionally edible, poisonous, deadly.

    python Code/train_4class.py --smoke  # quick check of every output
    python Code/train_4class.py          # full run

Everything not listed here comes from train_efficientnet.py (imported, not copied or
changed): splits, cache, validation monitor, transforms, phases, learning rates,
schedule, batch size, fp16 and seed. What differs: a 4-output head, class-weighted
cross-entropy, and an edible score P(edible) from the 4-way softmax. Every binary
metric treats edible as positive and the 3 other classes as negative.

Each run writes to results/efficientnet_4class/<YYYYMMDD-HHMM>_4class/.
"""
import json
import logging
import random
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve
from torch import nn

import train_efficientnet as te  # also selects the Agg backend
from operating_points import HARMFUL, METRICS, TARGETS, markdown, short

plt = te.plt
log = te.log
CLASSES = te.CATEGORIES  # class index = position here; edible is 0
N = len(CLASSES)
EXPECTED_TRAIN = [5000, 2111, 2111, 778]
BASELINE = te.RESULTS / "efficientnet_finetuned" / "20261203-1533_baseline"
ARGMAX = "argmax"


def class_ids(df):
    return df["category"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy(np.int64)


class FourClassImages(te.CachedImages):
    """The same cached images, labelled with the 4 categories."""

    def __init__(self, split, df, indices, transform):
        super().__init__(split, indices, transform)
        self.labels = class_ids(df)[self.indices]


def build_model(dropout, device):
    model = te.efficientnet_b0(weights=te.EfficientNet_B0_Weights.IMAGENET1K_V1)
    model.classifier[0] = nn.Dropout(p=dropout, inplace=True)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, N)
    return model.to(device)


def predict(model, loader, device, tag):
    """Class probabilities (N, 4), 4-class labels and unweighted per-image cross-entropy."""
    model.eval()
    probs, labels, losses = [], [], []
    with torch.inference_mode():
        assert not model.training and not torch.is_grad_enabled()
        log.info("[%s] eval mode: model.training=%s, grad_enabled=%s",
                 tag, model.training, torch.is_grad_enabled())
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(x)
            logits = logits.float()
            losses.append(nn.functional.cross_entropy(logits, y, reduction="none").cpu())
            probs.append(logits.softmax(1).cpu())
            labels.append(y.cpu())
    model.train()
    return tuple(torch.cat(v).numpy() for v in (probs, labels, losses))


def binary_argmax(labels4, probs):
    """Edible-vs-rest metrics when "edible" means edible is the most probable class."""
    m = te.metrics_at((labels4 == 0).astype(int), (probs.argmax(1) == 0).astype(float), 0.5)
    m["threshold"] = None
    return m


def confusion4(labels4, probs):
    return np.bincount(labels4 * N + probs.argmax(1), minlength=N * N).reshape(N, N)


def macro_recall(matrix):
    return float((np.diag(matrix) / matrix.sum(1).clip(min=1)).mean())


def train_one_epoch(model, loader, weights, optimizer, scaler, scheduler, phase, device):
    te.set_train_mode(model, phase)
    total_loss, total_weight, correct, n = 0.0, 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y, weight=weights)
        scaler.scale(loss).backward()
        scale_before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None and scaler.get_scale() >= scale_before:
            scheduler.step()
        batch_weight = weights[y].sum().item()  # the loss is a weighted mean
        total_loss += loss.item() * batch_weight
        total_weight += batch_weight
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return total_loss / total_weight, correct / n


def train(args, run_dir, data, weight_list, device):
    """Same two phases as te.train. Saves phase1.pt and best.pt."""
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_loader = te.make_loader(FourClassImages(
        "train", data["train_df"], data["train_idx"], te.TRAIN_TRANSFORM), args, shuffle=True)
    monitor_loader = te.make_loader(FourClassImages(
        "val", data["val_df"], data["monitor_idx"], te.EVAL_TRANSFORM), args, shuffle=False)
    model = build_model(args.dropout, device)
    weights = torch.tensor(weight_list, dtype=torch.float32, device=device)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    history, counts = [], {}
    best_score, best_epoch, epoch = -1.0, 0, 0
    start = time.perf_counter()

    for phase, epochs in ((1, args.phase1_epochs), (2, args.phase2_epochs)):
        for p in model.features.parameters():
            p.requires_grad = phase == 2
        counts[f"phase{phase}"] = te.param_counts(model)
        log.info("Phase %d parameters: %s", phase, counts[f"phase{phase}"])
        if phase == 1:
            groups = [{"params": model.classifier.parameters(), "lr": args.head_lr}]
        else:
            groups = [{"params": model.features.parameters(), "lr": args.backbone_lr},
                      {"params": model.classifier.parameters(), "lr": args.head_lr}]
        optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
        scheduler = None if phase == 1 else torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs * len(train_loader)))
        frozen_stats = {k: v.clone() for k, v in model.features.named_buffers()}
        stale = 0

        for _ in range(epochs):
            epoch += 1
            tick = time.perf_counter()
            lrs = [g["lr"] for g in optimizer.param_groups]
            train_loss, train_acc = train_one_epoch(model, train_loader, weights, optimizer,
                                                    scaler, scheduler, phase, device)
            train_seconds = time.perf_counter() - tick
            probs, labels, losses = predict(model, monitor_loader, device, f"epoch {epoch} val")
            val = binary_argmax(labels, probs)
            matrix = confusion4(labels, probs)
            per_class = [float(losses[labels == c].mean()) for c in range(N)]
            row = {"epoch": epoch, "phase": phase,
                   "lr_backbone": lrs[0] if phase == 2 else 0.0, "lr_head": lrs[-1],
                   "train_loss": train_loss, "train_accuracy": train_acc,
                   "val_loss": float(losses.mean()),
                   # Equal weight per class: comparable with the weighted train loss.
                   "val_balanced_loss": float(np.mean(per_class)),
                   "val_loss_per_class": dict(zip(CLASSES, per_class)),
                   "val_accuracy_4class": float(np.trace(matrix) / matrix.sum()),
                   "val_macro_recall_4class": macro_recall(matrix),
                   "val_accuracy": val["accuracy"], "val_precision": val["precision"],
                   "val_recall": val["recall"], "val_f1": val["f1"],
                   "val_balanced_accuracy": val["balanced_accuracy"],
                   "train_seconds": train_seconds, "seconds": time.perf_counter() - tick}
            history.append(row)
            log.info("epoch %d (phase %d) lr backbone %.2e head %.2e | train loss %.4f acc4 %.4f "
                     "| val loss %.4f (balanced %.4f) acc4 %.4f macro R %.4f | edible P %.4f "
                     "R %.4f F1 %.4f BA %.4f | %.1f s (train %.1f s)", epoch, phase,
                     row["lr_backbone"], row["lr_head"], train_loss, train_acc, row["val_loss"],
                     row["val_balanced_loss"], row["val_accuracy_4class"],
                     row["val_macro_recall_4class"], val["precision"], val["recall"], val["f1"],
                     val["balanced_accuracy"], row["seconds"], train_seconds)

            if val["balanced_accuracy"] > best_score:
                best_score, best_epoch, stale = val["balanced_accuracy"], epoch, 0
                torch.save({"model": model.state_dict(), "epoch": epoch, "dropout": args.dropout,
                            "classes": list(CLASSES), "val_balanced_accuracy": best_score},
                           run_dir / "best.pt")
            else:
                stale += 1
            if phase == 2 and stale >= args.patience:
                log.info("Early stop: no improvement in %d epochs", args.patience)
                break

        if phase == 1:
            assert all(torch.equal(v, frozen_stats[k]) for k, v in model.features.named_buffers()), \
                "frozen BatchNorm statistics changed during phase 1"
            log.info("Phase 1 check: backbone BatchNorm statistics unchanged")
            torch.save({"model": model.state_dict(), "dropout": args.dropout},
                       run_dir / "phase1.pt")

    return {"history": history, "param_counts": counts, "best_epoch": best_epoch,
            "best_val_monitor_balanced_accuracy": best_score,
            "minutes_trained": (time.perf_counter() - start) / 60}


def plot_curves(history, path):
    epochs = [r["epoch"] for r in history]
    boundary = sum(r["phase"] == 1 for r in history) + 0.5
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    panels = (("Loss", [("train_loss", "train (class-weighted)", "-"),
                        ("val_loss", "validation (real mix)", "-"),
                        ("val_balanced_loss", "validation, class-balanced", "--")]),
              ("Accuracy", [("train_accuracy", "train, 4-class", "-"),
                            ("val_accuracy_4class", "validation, 4-class", "-"),
                            ("val_macro_recall_4class", "validation, 4-class macro recall", "--"),
                            ("val_balanced_accuracy", "validation, edible vs. rest balanced",
                             "--")]))
    for ax, (title, lines) in zip(axes, panels):
        for key, label, style in lines:
            ax.plot(epochs, [r[key] for r in history], style, marker="o", label=label)
        ax.axvline(boundary, color="gray", linestyle=":", label="phase 1 | phase 2")
        ax.set(title=title, xlabel="Epoch")
        ax.set_xticks(epochs)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion4(matrix, title, path):
    share = matrix / matrix.sum(1, keepdims=True).clip(min=1)
    names = [c.replace("_", "\n") for c in CLASSES]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(N):
        for j in range(N):
            ax.text(j, i, f"{matrix[i, j]:,}\n{share[i, j]:.1%}", ha="center", va="center",
                    color="white" if share[i, j] > 0.5 else "black")
    ax.set(xticks=range(N), yticks=range(N), xticklabels=names, yticklabels=names,
           xlabel="Predicted", ylabel="Actual", title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def confusion4_markdown(matrix):
    share = matrix / matrix.sum(1, keepdims=True).clip(min=1)
    body = [[CLASSES[i], *(f"{matrix[i, j]:,} ({share[i, j]:.1%})" for j in range(N))]
            for i in range(N)]
    return markdown(["Actual \\ Predicted", *CLASSES], body)


def plot_pr(val, rows, path, with_test):
    precision, recall, _ = precision_recall_curve(val["y"], val["p"][:, 0])
    ap = average_precision_score(val["y"], val["p"][:, 0])
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(recall, precision, color="#2a78d6", linewidth=2,
            label=f"validation PR curve (AP {ap:.3f})")
    series = [("val", "#2a78d6", "o", "validation operating point")]
    if with_test:
        series.append(("test", "#eb6834", "D", "test, same threshold"))
    reached = [r for r in rows if r["reached"]]
    for split, color, marker, label in series:
        ax.plot([r[f"{split}_recall"] for r in reached], [r[f"{split}_precision"] for r in reached],
                marker, color=color, markersize=9 if split == "val" else 7,
                markeredgecolor="white", linestyle="none", label=label, zorder=3)
    for r in reached:
        name = r["precision_target"]
        ax.annotate(ARGMAX if name == ARGMAX else f"target {name}",
                    (r["val_recall"], r["val_precision"]), xytext=(8, 8),
                    textcoords="offset points", fontsize=9, color="#52514e")
    ax.set(xlabel="Recall (edible)", ylabel="Precision (edible)", xlim=(0, 1), ylim=(0, 1.02),
           title="Edible precision vs. recall, 4-class model")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def choose_points(y, p_edible):
    """(name, threshold, reached) for each precision target, from validation only."""
    points, original = [], te.PRECISION_TARGETS
    for target in TARGETS:
        te.PRECISION_TARGETS = (target,)
        threshold, _, used = te.choose_threshold(y, p_edible)
        points.append((f"{target:.2f}", threshold if used is not None else None, used is not None))
    te.PRECISION_TARGETS = original
    return points + [(ARGMAX, None, True)]


def called_edible(probs, name, threshold):
    return probs.argmax(1) == 0 if name == ARGMAX else probs[:, 0] >= threshold


def operating_markdown(rows):
    def label(r):
        if r["precision_target"] == ARGMAX:
            return ARGMAX
        return short(r["threshold"]) if r["reached"] else "not reached"

    ident = ["Precision target", "Threshold"]
    tables = []
    for split, title in (("val", "Validation"), ("test", "Test")):
        body = [[r["precision_target"], label(r),
                 *([f"{r[f'{split}_{k}']:.3f}" for k in METRICS[:-1]]
                   + [f"{r[f'{split}_predicted_edible']:,}"] if r["reached"] else ["-"] * 6)]
                for r in rows]
        tables.append(f"### {title}\n\n" + markdown(
            ident + ["Precision", "Recall", "F1", "Balanced acc.", "Accuracy",
                     "Predicted edible"], body))
    body = [[r["precision_target"], label(r),
             *(f"{r[f'test_{c}_called_edible']:,} / {r[f'test_{c}_total']:,}"
               if r["reached"] else "-" for c in HARMFUL)] for r in rows]
    tables.append("### Test: inedible photos called edible\n\n" + markdown(
        ident + ["Deadly", "Poisonous", "Conditionally edible"], body))
    return ("## Operating points, 4-class model\n\nThresholds on P(edible), chosen on validation "
            "only: highest recall with precision at or above the target and at least "
            f"{te.MIN_PREDICTED} photos predicted edible. The 0.95 row is the main result. "
            "\"argmax\" calls a photo edible when edible is the most probable of the 4 classes. "
            "Full-precision thresholds are in operating_points.csv.\n\n"
            + "\n\n".join(tables) + "\n")


def evaluate(args, run_dir, data, device):
    """Choose thresholds on validation, then score the test set once."""
    checkpoint = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
    model = build_model(checkpoint["dropout"], device)
    model.load_state_dict(checkpoint["model"])
    log.info("Loaded best.pt (epoch %d)", checkpoint["epoch"])

    splits, points = {}, None
    for split in ("val", "test"):
        idx, df = data[f"{split}_idx"], data[f"{split}_df"]
        loader = te.make_loader(FourClassImages(split, df, idx, te.EVAL_TRANSFORM), args,
                                shuffle=False)
        probs, labels4, losses = predict(model, loader, device, f"full {split}")
        s = {"p": probs, "y4": labels4, "y": (labels4 == 0).astype(int),
             "categories": df["category"].to_numpy()[idx], "loss": float(losses.mean()),
             "matrix": confusion4(labels4, probs)}
        splits[split] = s
        if split == "val":
            points = choose_points(s["y"], probs[:, 0])
            log.info("Thresholds fixed on validation: %s", points)
        np.savez_compressed(run_dir / f"{split}_predictions.npz", probs=probs,
                            p_edible=probs[:, 0], label=s["y"], label4=labels4, index=idx)

    rows, table = [], []
    for name, t, reached in points:
        row = {"precision_target": name, "threshold": t, "reached": reached}
        for split, s in splits.items():
            if not reached:
                continue
            pred = called_edible(s["p"], name, t)
            m = te.metrics_at(s["y"], pred.astype(float), 0.5)
            row.update({f"{split}_{k}": m[k] for k in (*METRICS, "tp", "fp", "fn", "tn")})
            for category in CLASSES:
                mask = s["categories"] == category
                called, total = int(pred[mask].sum()), int(mask.sum())
                table.append({"split": split, "threshold_name": name, "threshold": t,
                              "category": category, "images": total, "called_edible": called,
                              "called_not_edible": total - called,
                              "fraction_called_edible": called / max(1, total)})
                if split == "test" and category in HARMFUL:
                    row[f"test_{category}_called_edible"] = called
                    row[f"test_{category}_total"] = total
            log.info("%s @ %s: P %.4f R %.4f F1 %.4f BA %.4f acc %.4f (%d called edible)",
                     split, name, m["precision"], m["recall"], m["f1"], m["balanced_accuracy"],
                     m["accuracy"], m["predicted_edible"])
        rows.append(row)

    pd.DataFrame(table).to_csv(run_dir / "per_category.csv", index=False)
    pd.DataFrame(rows).to_csv(run_dir / "operating_points.csv", index=False)
    (run_dir / "operating_points.md").write_text(operating_markdown(rows), encoding="utf-8")

    by_name = {r["precision_target"]: r for r in rows}
    for file, name in (("confusion_chosen.png", "0.95"), ("confusion_default.png", ARGMAX)):
        r = by_name[name]
        # An unreached target (possible in a smoke test) is drawn as "nothing called edible".
        if r["reached"]:
            m, title = {k: r[f"test_{k}"] for k in ("tp", "fp", "fn", "tn")}, ""
        else:
            y = splits["test"]["y"]
            m = {"tp": 0, "fp": 0, "fn": int(y.sum()), "tn": int((1 - y).sum())}
            title = " (target not reached)"
        te.plot_confusion(m, f"Test set, {name}{title}", run_dir / file)
    text = "## 4-class confusion matrices (argmax), counts and row percentages\n"
    for split, s in splits.items():
        title = {"val": "Validation", "test": "Test"}[split]
        plot_confusion4(s["matrix"], f"{title} set, 4-class argmax",
                        run_dir / f"confusion_4class_{split}.png")
        text += f"\n### {title}\n\n{confusion4_markdown(s['matrix'])}\n"
    (run_dir / "confusion_4class.md").write_text(text, encoding="utf-8")
    plot_pr(splits["val"], rows, run_dir / "pr_curve.png", with_test=False)
    plot_pr(splits["val"], rows, run_dir / "pr_curve_operating_points.png", with_test=True)

    summary = {"operating_points": rows, "min_predicted_edible": te.MIN_PREDICTED}
    for split, s in splits.items():
        ap = float(average_precision_score(s["y"], s["p"][:, 0]))
        log.info("%s edible-vs-rest average precision %.4f, 4-class macro recall %.4f",
                 split, ap, macro_recall(s["matrix"]))
        log.info("%s 4x4 confusion (rows actual %s):\n%s", split, CLASSES, s["matrix"])
        summary[split] = {"loss": s["loss"], "average_precision": ap,
                          "macro_recall_4class": macro_recall(s["matrix"]),
                          "confusion_4class": s["matrix"].tolist()}
    return summary


def write_comparison(metrics, run_dir, path):
    """Baseline (2 classes, saved files only) next to this run."""
    base = pd.read_csv(BASELINE / "operating_points.csv", dtype={"precision_target": str})
    base_metrics = json.loads((BASELINE / "metrics.json").read_text())
    body = []
    for b, r in zip(base.to_dict("records"), metrics["operating_points"]):
        name = "0.5 (2-class) / argmax (4-class)" if r["precision_target"] == ARGMAX \
            else r["precision_target"]
        assert r["precision_target"] == ARGMAX or float(b["precision_target"]) == float(name)

        def pair(key, fmt):
            return [fmt(b, key), fmt(r, key) if r["reached"] else "not reached"]

        def number(row, key):
            return f"{row[key]:.3f}"

        def count(row, key):
            return f"{int(row[key + '_called_edible'])} / {int(row[key + '_total']):,}"

        body.append([name, *pair("test_recall", number), *pair("test_precision", number),
                     *(v for c in HARMFUL for v in pair(f"test_{c}", count))])
    header = ["Precision target",
              *(f"{what}, {k}-class" for what in ("Test recall", "Test precision",
                                                  "Deadly called edible",
                                                  "Poisonous called edible",
                                                  "Cond. edible called edible")
                for k in (2, 4))]
    ap = markdown(["Average precision (edible vs. rest)", "2-class", "4-class"],
                  [[title, f"{base_metrics[s]['average_precision']:.3f}",
                    f"{metrics[s]['average_precision']:.3f}"]
                   for s, title in (("val", "Validation"), ("test", "Test"))])
    path.write_text(
        "# 2-class vs. 4-class EfficientNet-B0\n\n"
        f"2-class: `{BASELINE.relative_to(te.REPO).as_posix()}`. "
        f"4-class: `{run_dir.relative_to(te.REPO).as_posix()}`. Same images and training "
        "settings. Each model's thresholds were chosen on its own validation scores. These are "
        "single runs: a few points of recall is not a real difference.\n\n"
        + markdown(header, body) + "\n\n" + ap + "\n", encoding="utf-8")


def append_run_row(args, run_dir, metrics):
    points = {r["precision_target"]: r for r in metrics["operating_points"]}
    chosen = points["0.95"]
    row = {"run_folder": run_dir.relative_to(te.REPO).as_posix(), "smoke": args.smoke,
           "num_classes": N, "batch_size": args.batch_size, "dropout": args.dropout,
           "phase1_epochs": args.phase1_epochs,
           "phase2_epochs_run": sum(r["phase"] == 2 for r in metrics["history"]),
           "backbone_lr": args.backbone_lr, "head_lr": args.head_lr,
           "weight_decay": args.weight_decay, "seed": args.seed,
           "best_epoch": metrics["best_epoch"],
           "val_monitor_balanced_accuracy": metrics["best_val_monitor_balanced_accuracy"],
           "chosen_threshold": chosen["threshold"],
           "threshold_rule": "max recall with precision >= 0.95" if chosen["reached"]
           else "0.95 not reached",
           "minutes_trained": round(metrics["minutes_trained"], 2)}
    for name, suffix in ((ARGMAX, ARGMAX), ("0.95", "chosen")):
        for key in ("precision", "recall", "f1"):
            row[f"test_{key}_{suffix}"] = points[name].get(f"test_{key}")
    path = te.RESULTS / "runs.csv"
    old = pd.read_csv(path, dtype=str)
    if "num_classes" not in old:
        old.insert(2, "num_classes", "2")
    old["num_classes"] = old["num_classes"].fillna("2")
    pd.concat([old, pd.DataFrame([row])]).to_csv(path, index=False)


def main():
    args = te.parse_args()  # same options and defaults as the baseline
    args.name = "smoke_4class" if args.smoke else "4class"
    stamp = f"{datetime.now():%Y%m%d-%H%M}_{args.name}"
    run_dir = te.RESULTS / "efficientnet_4class" / stamp
    k = 2
    while run_dir.exists():
        run_dir = run_dir.with_name(f"{stamp}-{k}")
        k += 1
    run_dir.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(run_dir / "train.log", encoding="utf-8")])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    gpu = torch.cuda.get_device_name() if device.type == "cuda" else "none"
    log.info("Run folder: %s", run_dir)
    log.info("Device: %s (%s), torch %s", device, gpu, torch.__version__)
    log.info("Config: %s", vars(args))

    data = {}
    for split in ("train", "val", "test"):
        data[f"{split}_df"] = te.load_split(split)
        data[f"{split}_idx"] = np.arange(len(data[f"{split}_df"]))
    data["monitor_idx"] = np.load(te.CACHE / "val_monitor_idx.npy")
    if args.smoke:
        for key, df_key, n in (("train_idx", "train_df", 500), ("monitor_idx", "val_df", 200),
                               ("val_idx", "val_df", 500), ("test_idx", "test_df", 500)):
            data[key] = te.stratified_slice(data[df_key], data[key], n, args.seed)

    counts = {}
    for name, df_key in (("train", "train_df"), ("monitor", "val_df"), ("val", "val_df"),
                         ("test", "test_df")):
        ids = class_ids(data[df_key])[data[f"{name}_idx"]]
        counts[name] = np.bincount(ids, minlength=N).tolist()
        log.info("%s class counts (%d images): %s", name, len(ids),
                 dict(zip(CLASSES, counts[name])))
    if not args.smoke:
        assert counts["train"] == EXPECTED_TRAIN, f"unexpected train counts {counts['train']}"
    inverse = 1 / np.array(counts["train"])
    weights = (inverse / inverse.mean()).tolist()
    log.info("Loss class weights (1/train count, mean 1): %s",
             {c: round(w, 4) for c, w in zip(CLASSES, weights)})

    while True:
        try:
            trained = train(args, run_dir, data, weights, device)
            break
        except torch.cuda.OutOfMemoryError:
            if args.batch_size <= 8:
                raise
            args.batch_size //= 2
            log.warning("CUDA out of memory: restarting with batch size %d", args.batch_size)
        torch.cuda.empty_cache()

    plot_curves(trained["history"], run_dir / "training_curves.png")
    config = {**vars(args), "num_classes": N, "classes": list(CLASSES),
              "model": "efficientnet_b0 IMAGENET1K_V1, 4-output head",
              "loss": "class-weighted cross-entropy", "class_weights": weights,
              "selection_metric": "edible-vs-rest balanced accuracy, argmax, val monitor",
              "optimizer": "AdamW (both phases)", "schedule": "phase 2 cosine, per batch",
              "train_transform": str(te.TRAIN_TRANSFORM),
              "eval_transform": str(te.EVAL_TRANSFORM),
              "normalize_mean": te.IMAGENET_MEAN, "normalize_std": te.IMAGENET_STD,
              "class_counts": counts, "device": gpu, "torch": torch.__version__}
    metrics = {"config": config, **trained, **evaluate(args, run_dir, data, device)}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    append_run_row(args, run_dir, metrics)
    # A smoke test must not create the project-level comparison file.
    comparison = (run_dir if args.smoke else te.RESULTS) / "comparison_2class_vs_4class.md"
    if comparison.exists():  # never overwrite an earlier comparison
        comparison = run_dir / comparison.name
    write_comparison(metrics, run_dir, comparison)
    log.info("Comparison: %s", comparison)
    log.info("Done. Trained %.1f minutes; outputs in %s", trained["minutes_trained"], run_dir)


if __name__ == "__main__":
    main()
