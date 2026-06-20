"""Network-insight visualizations for Task 1 (assignment item 1.6, 8%).

Loads the best checkpoint of a trained run and produces:
  1. conv1 filter grid              -> what the first layer learned
  2. confusion matrix               -> where the model confuses classes
  3. per-class accuracy bar chart
  4. t-SNE of penultimate features  -> class separability in feature space
  5. Grad-CAM overlays              -> spatial evidence for predictions

Run (after training) e.g.:
    python visualize.py --run main_resnet18
Figures are written to ../reports_task1/figures/.
"""
import argparse
import os
import json
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import get_loaders, CIFAR_MEAN, CIFAR_STD
from cifar_dataset import CLASSES
from models import build_model

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "..", "reports_task1", "figures")


def load_run(run_name, runs_dir, device):
    exp = os.path.join(runs_dir, run_name)
    with open(os.path.join(exp, "config.json")) as f:
        cfg = json.load(f)
    model = build_model(cfg["model"], width=cfg["width"], activation=cfg["activation"],
                        norm=cfg["norm"], dropout=cfg.get("dropout", 0.5)).to(device)
    ckpt = torch.load(os.path.join(exp, "ckpt_best.pth"), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg, ckpt["metrics"]


def denorm(t):
    mean = torch.tensor(CIFAR_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR_STD).view(3, 1, 1)
    return (t * std + mean).clamp(0, 1)


def plot_filters(model, out):
    # first conv layer weights
    conv = None
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            conv = m
            break
    w = conv.weight.detach().cpu()                      # (out,in,k,k)
    w = w[:64]
    n = w.shape[0]
    cols = 8
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols, rows))
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i < n:
            f = w[i]
            f = (f - f.min()) / (f.max() - f.min() + 1e-8)
            ax.imshow(f.permute(1, 2, 0).numpy())
    fig.suptitle("Conv1 filters")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


@torch.no_grad()
def collect_features(model, loader, device, max_n=4000):
    feats, labels, preds = [], [], []
    for x, y in loader:
        x = x.to(device)
        logits, f = model(x, return_features=True)
        feats.append(f.cpu().numpy())
        labels.append(y.numpy())
        preds.append(logits.argmax(1).cpu().numpy())
        if sum(len(a) for a in labels) >= max_n:
            break
    return (np.concatenate(feats)[:max_n], np.concatenate(labels)[:max_n],
            np.concatenate(preds)[:max_n])


def plot_confusion(labels, preds, out):
    import seaborn as sns
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(labels, preds)
    cm_norm = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES, ax=ax, cbar=True)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Confusion matrix (row-normalized)")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    print("saved", out)


def plot_per_class_acc(metrics, out):
    pca = metrics.get("per_class_acc")
    if pca is None:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(CLASSES, [p * 100 for p in pca], color="steelblue")
    ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 100)
    ax.set_title("Per-class test accuracy")
    for i, p in enumerate(pca):
        ax.text(i, p * 100 + 1, f"{p*100:.1f}", ha="center", fontsize=8)
    plt.xticks(rotation=30); fig.tight_layout()
    fig.savefig(out, dpi=150); plt.close(fig); print("saved", out)


def plot_tsne(feats, labels, out):
    from sklearn.manifold import TSNE
    emb = TSNE(n_components=2, init="pca", perplexity=30,
              max_iter=1000, random_state=0).fit_transform(feats)
    fig, ax = plt.subplots(figsize=(8, 7))
    for c in range(10):
        m = labels == c
        ax.scatter(emb[m, 0], emb[m, 1], s=5, label=CLASSES[c], alpha=0.6)
    ax.legend(markerscale=2, bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.set_title("t-SNE of penultimate features")
    ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig); print("saved", out)


def grad_cam(model, loader, device, out, n_images=8):
    """Grad-CAM on the last conv layer of the model."""
    # find last conv
    last_conv = None
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            last_conv = m
    acts, grads = {}, {}

    def fwd_hook(_, __, output): acts["v"] = output.detach()
    def bwd_hook(_, gin, gout): grads["v"] = gout[0].detach()
    h1 = last_conv.register_forward_hook(fwd_hook)
    h2 = last_conv.register_full_backward_hook(bwd_hook)

    x, y = next(iter(loader))
    x, y = x[:n_images].to(device), y[:n_images]
    model.zero_grad()
    logits = model(x)
    pred = logits.argmax(1)
    score = logits.gather(1, pred.view(-1, 1)).sum()
    score.backward()

    a = acts["v"]; g = grads["v"]
    weights = g.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * a).sum(1))                 # (N,h,w)
    cam = F.interpolate(cam.unsqueeze(1), size=(32, 32), mode="bilinear",
                        align_corners=False).squeeze(1)
    cam = cam.cpu().numpy()
    imgs = denorm(x.cpu())

    fig, axes = plt.subplots(2, n_images, figsize=(2 * n_images, 4))
    for i in range(n_images):
        im = imgs[i].permute(1, 2, 0).numpy()
        c = cam[i]; c = (c - c.min()) / (c.max() - c.min() + 1e-8)
        axes[0, i].imshow(im); axes[0, i].axis("off")
        axes[0, i].set_title(f"{CLASSES[pred[i]]}", fontsize=8)
        axes[1, i].imshow(im); axes[1, i].imshow(c, cmap="jet", alpha=0.5)
        axes[1, i].axis("off")
    axes[0, 0].set_ylabel("input"); axes[1, 0].set_ylabel("Grad-CAM")
    fig.suptitle("Grad-CAM (top: input, bottom: overlay)")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    h1.remove(); h2.remove(); print("saved", out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="main_resnet18")
    p.add_argument("--runs-dir", default=os.path.join(HERE, "runs"))
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"
    os.makedirs(FIG_DIR, exist_ok=True)

    model, cfg, metrics = load_run(args.run, args.runs_dir, device)
    print(f"loaded {args.run}: best_acc={metrics['best_acc']*100:.2f}%")
    _, test_loader = get_loaders(batch_size=256, num_workers=4)

    plot_filters(model, os.path.join(FIG_DIR, "t1_conv1_filters.png"))
    feats, labels, preds = collect_features(model, test_loader, device)
    plot_confusion(labels, preds, os.path.join(FIG_DIR, "t1_confusion.png"))
    plot_per_class_acc(metrics, os.path.join(FIG_DIR, "t1_per_class_acc.png"))
    plot_tsne(feats, labels, os.path.join(FIG_DIR, "t1_tsne.png"))
    grad_cam(model, test_loader, device, os.path.join(FIG_DIR, "t1_gradcam.png"))
    print("visualizations done ->", FIG_DIR)


if __name__ == "__main__":
    main()
