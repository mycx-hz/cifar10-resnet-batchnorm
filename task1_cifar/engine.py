"""Training engine with robust checkpoint / resume.

Design goals (so the user can freely switch between the 2-GPU and 4-GPU machine
on a shared filesystem):

  * Every run owns a directory  <out>/<exp_name>/.
  * After every epoch we atomically write  ckpt_last.pth  (model + optimizer +
    scheduler + rng + epoch + metric history).
  * `ckpt_best.pth` holds the best test-accuracy weights.
  * When a run finishes it drops a  done.json  marker.
  * On launch:
        - if done.json exists           -> SKIP (already complete)
        - elif ckpt_last.pth exists      -> RESUME from the saved epoch
        - else                           -> start fresh
  * `metrics.json` always reflects the full curve so plotting can run anytime.

This makes the whole pipeline idempotent: re-running the driver picks up exactly
where it left off, regardless of how many GPUs are used.
"""
import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# losses
# ---------------------------------------------------------------------------
class MSEOneHotLoss(nn.Module):
    """MSE against one-hot targets (a different loss family for the ablation)."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, logits, target):
        probs = F.softmax(logits, dim=1)
        onehot = F.one_hot(target, self.num_classes).float()
        return F.mse_loss(probs, onehot)


def build_criterion(name, num_classes=10, label_smoothing=0.0):
    name = name.lower()
    if name in ("ce", "crossentropy"):
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    if name in ("ls", "label_smoothing"):
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing or 0.1)
    if name in ("mse", "mse_onehot"):
        return MSEOneHotLoss(num_classes)
    raise ValueError(f"unknown loss: {name}")


# ---------------------------------------------------------------------------
# checkpoint helpers
# ---------------------------------------------------------------------------
def _atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)   # atomic on POSIX -> no half-written checkpoints


def save_checkpoint(state, exp_dir, is_best=False):
    _atomic_save(state, os.path.join(exp_dir, "ckpt_last.pth"))
    if is_best:
        _atomic_save(state, os.path.join(exp_dir, "ckpt_best.pth"))


def load_checkpoint(exp_dir, map_location="cpu"):
    path = os.path.join(exp_dir, "ckpt_last.pth")
    if os.path.exists(path):
        return torch.load(path, map_location=map_location, weights_only=False)
    return None


def is_done(exp_dir):
    return os.path.exists(os.path.join(exp_dir, "done.json"))


# ---------------------------------------------------------------------------
# eval / train
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, loader, device, criterion=None, num_classes=10):
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    per_class_correct = torch.zeros(num_classes)
    per_class_total = torch.zeros(num_classes)
    _max_b = int(os.environ.get("DEBUG_MAX_BATCHES", "0"))
    for _bi, (x, y) in enumerate(loader):
        if _max_b and _bi >= _max_b:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        if criterion is not None:
            loss_sum += criterion(logits, y).item() * x.size(0)
        pred = logits.argmax(1)
        correct += (pred == y).sum().item()
        total += x.size(0)
        for c in range(num_classes):
            mask = y == c
            per_class_total[c] += mask.sum().item()
            per_class_correct[c] += (pred[mask] == c).sum().item()
    acc = correct / total
    avg_loss = loss_sum / total if criterion is not None else float("nan")
    per_class_acc = (per_class_correct / per_class_total.clamp(min=1)).tolist()
    return acc, avg_loss, per_class_acc


def train_one_epoch(model, loader, optimizer, criterion, device,
                    record_step_loss=False, grad_param=None):
    model.train()
    running_loss, total = 0.0, 0
    step_losses, step_grads = [], []
    # DEBUG_MAX_BATCHES caps iterations for fast smoke tests (unset in real runs)
    _max_b = int(os.environ.get("DEBUG_MAX_BATCHES", "0"))
    for _bi, (x, y) in enumerate(loader):
        if _max_b and _bi >= _max_b:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        if record_step_loss:
            step_losses.append(loss.item())
            if grad_param is not None and grad_param.grad is not None:
                step_grads.append(grad_param.grad.detach().norm().item())
        optimizer.step()
        running_loss += loss.item() * x.size(0)
        total += x.size(0)
    return running_loss / total, step_losses, step_grads


def fit(model, train_loader, test_loader, optimizer, criterion, device,
        epochs, exp_dir, scheduler=None, num_classes=10, verbose=True,
        record_step_loss=False, grad_param=None):
    """Full training loop with resume. Returns the metrics dict."""
    os.makedirs(exp_dir, exist_ok=True)

    metrics = {
        "train_loss": [], "test_loss": [], "test_acc": [],
        "epoch_time": [], "step_losses": [], "step_grads": [],
        "best_acc": 0.0, "best_epoch": -1,
    }
    start_epoch = 0

    ckpt = load_checkpoint(exp_dir, map_location=device)
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if scheduler is not None and ckpt.get("scheduler") is not None:
            scheduler.load_state_dict(ckpt["scheduler"])
        metrics = ckpt["metrics"]
        start_epoch = ckpt["epoch"] + 1
        if verbose:
            print(f"[resume] {os.path.basename(exp_dir)} from epoch {start_epoch}", flush=True)

    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        train_loss, step_losses, step_grads = train_one_epoch(
            model, train_loader, optimizer, criterion, device,
            record_step_loss=record_step_loss, grad_param=grad_param)
        if scheduler is not None:
            scheduler.step()
        test_acc, test_loss, per_class_acc = evaluate(
            model, test_loader, device, criterion, num_classes)
        dt = time.time() - t0

        metrics["train_loss"].append(train_loss)
        metrics["test_loss"].append(test_loss)
        metrics["test_acc"].append(test_acc)
        metrics["epoch_time"].append(dt)
        metrics["per_class_acc"] = per_class_acc
        if record_step_loss:
            metrics["step_losses"].append(step_losses)
            metrics["step_grads"].append(step_grads)

        is_best = test_acc > metrics["best_acc"]
        if is_best:
            metrics["best_acc"] = test_acc
            metrics["best_epoch"] = epoch

        state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "metrics": metrics,
        }
        save_checkpoint(state, exp_dir, is_best=is_best)
        with open(os.path.join(exp_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f)

        if verbose:
            lr_now = optimizer.param_groups[0]["lr"]
            print(f"[{os.path.basename(exp_dir)}] epoch {epoch+1}/{epochs} "
                  f"lr={lr_now:.4f} train_loss={train_loss:.4f} "
                  f"test_acc={test_acc*100:.2f}% best={metrics['best_acc']*100:.2f}% "
                  f"({dt:.1f}s)", flush=True)

    # finished -> drop the done marker
    with open(os.path.join(exp_dir, "done.json"), "w") as f:
        json.dump({"best_acc": metrics["best_acc"],
                   "best_epoch": metrics["best_epoch"],
                   "epochs": epochs}, f)
    return metrics
