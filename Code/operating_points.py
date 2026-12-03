"""Operating-points table from a run's saved predictions (no model, no retraining).

    python Code/operating_points.py results/efficientnet_finetuned/20261203-1533_baseline

Each threshold is chosen on validation with the rule of train_efficientnet.py and then
applied to test. Existing files are never overwritten.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

import train_efficientnet as te  # also selects the Agg backend

plt = te.plt
TARGETS = (0.95, 0.90, 0.85, 0.80)
METRICS = ("precision", "recall", "f1", "balanced_accuracy", "accuracy", "predicted_edible")
HARMFUL = ("deadly", "poisonous", "conditionally_edible")


def load(run, split):
    saved = np.load(run / f"{split}_predictions.npz")
    df = te.load_split(split).iloc[saved["index"]]
    assert (df["label"].to_numpy() == saved["label"]).all(), f"{split}: labels do not match"
    return saved["p_edible"], saved["label"], df["category"].to_numpy()


def short(t):
    """At least 4 decimals, and enough that it does not read as 1."""
    digits = 4
    while t < 1 and float(f"{t:.{digits}f}") >= 1:
        digits += 1
    return f"{t:.{digits}f}"


def markdown(header, rows):
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in lines)


def main():
    run = Path(sys.argv[1])
    outputs = [run / n for n in ("operating_points.csv", "operating_points.md",
                                 "pr_curve_operating_points.png")]
    if existing := [p.name for p in outputs if p.exists()]:
        sys.exit(f"Refusing to overwrite: {existing}")

    val_p, val_y, _ = load(run, "val")
    test_p, test_y, test_cat = load(run, "test")

    points = []
    for target in TARGETS:
        te.PRECISION_TARGETS = (target,)
        threshold, _, used = te.choose_threshold(val_y, val_p)
        if used is None:
            sys.exit(f"No threshold reaches validation precision {target}")
        points.append((f"{target:.2f}", threshold))
    points.append(("none (0.5)", 0.5))

    rows = []
    for name, t in points:
        row = {"precision_target": name, "threshold": t}
        for split, y, p in (("val", val_y, val_p), ("test", test_y, test_p)):
            m = te.metrics_at(y, p, t)
            row.update({f"{split}_{k}": m[k] for k in METRICS})
        for category in HARMFUL:
            mask = test_cat == category
            row[f"test_{category}_called_edible"] = int((test_p[mask] >= t).sum())
            row[f"test_{category}_total"] = int(mask.sum())
        rows.append(row)

    # The 0.95 row must reproduce the main run exactly.
    main_run = json.loads((run / "metrics.json").read_text())
    for split in ("val", "test"):
        for k in METRICS:
            got, want = rows[0][f"{split}_{k}"], main_run[split]["at"]["chosen"][k]
            if not np.isclose(got, want, rtol=0, atol=1e-9):
                sys.exit(f"MISMATCH {split} {k}: {got} here, {want} in metrics.json")
    if not np.isclose(rows[0]["threshold"], main_run["chosen_threshold"], rtol=0, atol=1e-9):
        sys.exit(f"MISMATCH threshold: {rows[0]['threshold']} vs {main_run['chosen_threshold']}")

    ident = ["Precision target", "Threshold"]
    tables = []
    for split, title in (("val", "Validation"), ("test", "Test")):
        body = [[r["precision_target"], short(r["threshold"]),
                 *(f"{r[f'{split}_{k}']:.3f}" for k in METRICS[:-1]),
                 f"{r[f'{split}_predicted_edible']:,}"] for r in rows]
        tables.append(f"### {title}\n\n" + markdown(
            ident + ["Precision", "Recall", "F1", "Balanced acc.", "Accuracy",
                     "Predicted edible"], body))
    body = [[r["precision_target"], short(r["threshold"]),
             *(f"{r[f'test_{c}_called_edible']:,} / {r[f'test_{c}_total']:,}" for c in HARMFUL)]
            for r in rows]
    tables.append("### Test: inedible photos called edible\n\n" + markdown(
        ident + ["Deadly", "Poisonous", "Conditionally edible"], body))
    text = ("## Operating points\n\nThresholds chosen on validation only: highest recall with "
            f"precision at or above the target and at least {te.MIN_PREDICTED} photos predicted "
            "edible. Full-precision thresholds are in operating_points.csv.\n\n"
            + "\n\n".join(tables) + "\n")

    blue, orange, ink = "#2a78d6", "#eb6834", "#52514e"
    precision, recall, _ = precision_recall_curve(val_y, val_p)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(recall, precision, color=blue, linewidth=2, label="validation PR curve")
    for split, color, marker, label in (("val", blue, "o", "validation operating point"),
                                        ("test", orange, "D", "test, same threshold")):
        ax.plot([r[f"{split}_recall"] for r in rows], [r[f"{split}_precision"] for r in rows],
                marker, color=color, markersize=9 if split == "val" else 7,
                markeredgecolor="white", linestyle="none", label=label, zorder=3)
    for r in rows:
        name = r["precision_target"]
        ax.annotate("threshold 0.5" if r["threshold"] == 0.5 else f"target {name}",
                    (r["val_recall"], r["val_precision"]), xytext=(8, 8),
                    textcoords="offset points", fontsize=9, color=ink)
    ax.set(xlabel="Recall (edible)", ylabel="Precision (edible)", xlim=(0, 1), ylim=(0, 1.02),
           title="Edible precision vs. recall: operating points")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, loc="lower left")
    fig.tight_layout()

    pd.DataFrame(rows).to_csv(outputs[0], index=False)
    outputs[1].write_text(text, encoding="utf-8")
    fig.savefig(outputs[2], dpi=150)
    print("0.95 row matches metrics.json\n")
    print(text)


if __name__ == "__main__":
    main()
