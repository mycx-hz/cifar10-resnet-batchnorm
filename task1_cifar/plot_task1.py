"""Aggregate all Task-1 runs into comparison figures + a results table.

Reads runs/*/metrics.json and runs/*/config.json (written by train.py) and emits:
  * t1_main_curve.png        - main model train-loss + test-acc curves
  * t1_ablation_width.png    - width ablation
  * t1_ablation_loss.png     - loss/regularization ablation
  * t1_ablation_act.png      - activation ablation
  * t1_ablation_opt.png      - optimizer ablation (incl. hand-written ones)
  * t1_results.csv / .md     - final accuracy / params / speed table
Everything is driven by saved files, so it can run anytime after training.
"""
import os
import json
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")
FIG_DIR = os.path.join(HERE, "..", "reports_task1", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def load_all():
    out = {}
    for d in glob.glob(os.path.join(RUNS, "*")):
        if not os.path.isdir(d):
            continue
        mj = os.path.join(d, "metrics.json")
        cj = os.path.join(d, "config.json")
        if os.path.exists(mj) and os.path.exists(cj):
            with open(mj) as f:
                m = json.load(f)
            with open(cj) as f:
                c = json.load(f)
            out[os.path.basename(d)] = (m, c)
    return out


def curve_group(runs, names, title, fname, label_key=None):
    present = [n for n in names if n in runs]
    if not present:
        print("skip (no runs):", title)
        return
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for n in present:
        m, c = runs[n]
        lbl = str(c.get(label_key, n)) if label_key else n
        ax[0].plot(m["train_loss"], label=lbl)
        ax[1].plot([a * 100 for a in m["test_acc"]], label=lbl)
    ax[0].set_title(f"{title} - train loss"); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss")
    ax[1].set_title(f"{title} - test acc"); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("acc (%)")
    ax[0].legend(); ax[1].legend(); ax[0].grid(alpha=0.3); ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, fname), dpi=150); plt.close(fig)
    print("saved", fname)


def main():
    runs = load_all()
    if not runs:
        print("no runs found in", RUNS)
        return

    curve_group(runs, ["main_resnet18"], "Main ResNet-18", "t1_main_curve.png")
    curve_group(runs, ["width_w32", "width_w64"], "Width (#filters)",
                "t1_ablation_width.png", label_key="width")
    curve_group(runs, ["loss_ce", "loss_labelsmooth", "loss_mse", "reg_wd0"],
                "Loss / regularization", "t1_ablation_loss.png")
    curve_group(runs, ["act_relu", "act_leakyrelu", "act_gelu"], "Activation",
                "t1_ablation_act.png", label_key="activation")
    curve_group(runs, ["opt_sgd", "opt_adam", "opt_adamw",
                        "opt_custom_sgd", "opt_custom_adam"], "Optimizer",
                "t1_ablation_opt.png", label_key="optimizer")

    # results table
    rows = []
    for name, (m, c) in sorted(runs.items()):
        mean_epoch_t = float(np.mean(m["epoch_time"])) if m["epoch_time"] else float("nan")
        rows.append({
            "run": name,
            "model": c.get("model"),
            "params_M": round(c.get("n_params", 0) / 1e6, 2),
            "best_acc": round(m["best_acc"] * 100, 2),
            "final_acc": round(m["test_acc"][-1] * 100, 2) if m["test_acc"] else None,
            "epochs": len(m["test_acc"]),
            "sec_per_epoch": round(mean_epoch_t, 1),
            "optimizer": c.get("optimizer"),
            "activation": c.get("activation"),
            "loss": c.get("loss"),
        })
    # csv
    import csv
    keys = list(rows[0].keys())
    with open(os.path.join(FIG_DIR, "t1_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    # markdown
    with open(os.path.join(FIG_DIR, "t1_results.md"), "w") as f:
        f.write("| " + " | ".join(keys) + " |\n")
        f.write("|" + "|".join("---" for _ in keys) + "|\n")
        for r in rows:
            f.write("| " + " | ".join(str(r[k]) for k in keys) + " |\n")
    print("saved t1_results.csv / t1_results.md")
    print("\nBest run:", max(rows, key=lambda r: r["best_acc"]))


if __name__ == "__main__":
    main()
