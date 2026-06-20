"""Build all Task-2 figures from the saved metrics.

  * t2_bn_vs_nobn.png        - 2.2: train-loss & test-acc, VGG-A vs VGG-A+BN
  * t2_loss_landscape.png    - 2.3.1: max/min loss envelope across LRs (fill_between)
  * t2_grad_predictiveness.png - 2.3: ||g_t - g_{t-1}|| envelope across LRs
  * t2_beta_smoothness.png   - 2.3: effective beta-smoothness envelope
Reads reports/runs/*/metrics.json. Safe to run anytime after training.
"""
import os
import json
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "reports", "runs")
FIG = os.path.join(HERE, "reports", "figures")
os.makedirs(FIG, exist_ok=True)


def load(name):
    path = os.path.join(RUNS, name, "metrics.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def group(prefix):
    """Return list of metrics dicts for all runs starting with prefix."""
    out = []
    for d in sorted(glob.glob(os.path.join(RUNS, prefix + "*"))):
        m = load(os.path.basename(d))
        if m:
            out.append(m)
    return out


def envelope(series_list, key, smooth=1):
    """Stack a per-step series across runs and return (steps, min, max)."""
    arrs = [np.asarray(m[key], dtype=float) for m in series_list if m.get(key)]
    arrs = [a[~np.isnan(a)] for a in arrs]
    if not arrs:
        return None
    L = min(len(a) for a in arrs)
    arrs = [a[:L] for a in arrs]
    M = np.stack(arrs, 0)
    smooth = max(1, min(smooth, L))   # never smooth wider than the series
    if smooth > 1:
        k = np.ones(smooth) / smooth
        M = np.stack([np.convolve(row, k, mode="valid") for row in M], 0)
    return np.arange(M.shape[1]), M.min(0), M.max(0)


# ---------------------------------------------------------------------------
# 2.2  BN vs no-BN at lr=1e-3
# ---------------------------------------------------------------------------
def plot_bn_vs_nobn():
    nobn = load("nobn_lr1e-3")
    bn = load("bn_lr1e-3")
    if nobn is None or bn is None:
        print("skip 2.2 (missing runs)")
        return
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(nobn["train_loss"], label="VGG-A (no BN)", color="tab:green")
    ax[0].plot(bn["train_loss"], label="VGG-A + BN", color="tab:red")
    ax[0].set_title("Training loss"); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss")
    ax[1].plot([a * 100 for a in nobn["test_acc"]], label="VGG-A (no BN)", color="tab:green")
    ax[1].plot([a * 100 for a in bn["test_acc"]], label="VGG-A + BN", color="tab:red")
    ax[1].set_title("Test accuracy"); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("acc (%)")
    for a in ax:
        a.legend(); a.grid(alpha=0.3)
    fig.suptitle("VGG-A with and without Batch Normalization (lr=1e-3)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "t2_bn_vs_nobn.png"), dpi=150)
    plt.close(fig); print("saved t2_bn_vs_nobn.png "
                          f"(noBN best {max(nobn['test_acc'])*100:.2f}%, "
                          f"BN best {max(bn['test_acc'])*100:.2f}%)")


# ---------------------------------------------------------------------------
# 2.3.1 loss landscape + gradient predictiveness + beta smoothness
# ---------------------------------------------------------------------------
def plot_envelope_fig(key, ylabel, title, fname, smooth=25, logy=False):
    nobn = group("nobn_lr")
    bn = group("bn_lr")
    en = envelope(nobn, key, smooth)
    eb = envelope(bn, key, smooth)
    if en is None or eb is None:
        print("skip", fname, "(missing runs)")
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    xs, lo, hi = en
    ax.fill_between(xs, lo, hi, color="tab:green", alpha=0.35, label="Standard VGG")
    ax.plot(xs, (lo + hi) / 2, color="tab:green", lw=0.8)
    xs, lo, hi = eb
    ax.fill_between(xs, lo, hi, color="tab:red", alpha=0.35, label="Standard VGG + BatchNorm")
    ax.plot(xs, (lo + hi) / 2, color="tab:red", lw=0.8)
    ax.set_xlabel("Steps"); ax.set_ylabel(ylabel); ax.set_title(title)
    if logy:
        ax.set_yscale("log")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, fname), dpi=150)
    plt.close(fig); print("saved", fname)


def main():
    plot_bn_vs_nobn()
    plot_envelope_fig("step_loss", "Loss Landscape", "Loss Landscape",
                      "t2_loss_landscape.png", smooth=25)
    plot_envelope_fig("step_gdiff", "Gradient difference  ||g_t - g_{t-1}||",
                      "Gradient Predictiveness", "t2_grad_predictiveness.png", smooth=25)
    plot_envelope_fig("step_beta", "Effective beta-smoothness",
                      "Maximum difference in gradient over distance",
                      "t2_beta_smoothness.png", smooth=25, logy=True)


if __name__ == "__main__":
    main()
