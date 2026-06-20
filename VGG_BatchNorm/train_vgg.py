"""Single VGG-A (with/without BN) training run for Task 2.

Records, in addition to per-epoch train-loss / test-acc:
  * step_loss   : training loss at every optimization step   (-> loss landscape)
  * step_gdiff  : ||g_t - g_{t-1}|| of the last linear layer  (-> gradient predictiveness)
  * step_beta   : step_gdiff / ||w_t - w_{t-1}||              (-> effective beta-smoothness)

These per-step series are exactly what the handout's section 2.3 needs to build
the max/min envelope across learning rates. Runs are checkpointed every epoch
and auto-resume, so the 2->4 GPU switch loses no progress.

Example:
    python train_vgg.py --model vgg_a_bn --lr 1e-3 --epochs 20 --exp-name bn_lr1e-3
"""
import argparse
import json
import os
import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.multiprocessing as _mp
# Avoid "/dev/shm" exhaustion with many concurrent DataLoader workers.
_mp.set_sharing_strategy("file_system")

from models.vgg import VGG_A, VGG_A_BatchNorm, get_number_of_parameters
from data.loaders import get_cifar_loader

HERE = os.path.dirname(os.path.abspath(__file__))


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(name):
    name = name.lower()
    if name in ("vgg_a", "vgga", "vgg"):
        return VGG_A()
    if name in ("vgg_a_bn", "vgg_a_batchnorm", "bn"):
        return VGG_A_BatchNorm()
    raise ValueError(name)


def last_linear(model):
    last = None
    for m in model.modules():
        if isinstance(m, nn.Linear):
            last = m
    return last


def _atomic_save(obj, path):
    tmp = path + ".tmp"; torch.save(obj, tmp); os.replace(tmp, path)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval(); correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item(); total += x.size(0)
    return correct / total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--exp-name", required=True)
    p.add_argument("--out-dir", default=os.path.join(HERE, "reports", "runs"))
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--n-items", type=int, default=-1)
    p.add_argument("--seed", type=int, default=2020)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    exp_dir = os.path.join(args.out_dir, args.exp_name)
    os.makedirs(exp_dir, exist_ok=True)
    done_path = os.path.join(exp_dir, "done.json")
    if os.path.exists(done_path):
        print(f"[skip] {args.exp_name} already complete."); return

    set_seed(args.seed)
    device = args.device if torch.cuda.is_available() else "cpu"

    train_loader = get_cifar_loader(batch_size=args.batch_size, train=True,
                                    num_workers=args.num_workers, n_items=args.n_items)
    val_loader = get_cifar_loader(batch_size=256, train=False, shuffle=False,
                                  num_workers=args.num_workers)

    model = build_model(args.model).to(device)
    n_params = get_number_of_parameters(model)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    proxy = last_linear(model)

    metrics = {"train_loss": [], "test_acc": [], "epoch_time": [],
               "step_loss": [], "step_gdiff": [], "step_beta": [],
               "lr": args.lr, "model": args.model, "n_params": n_params}
    start_epoch = 0

    ckpt_path = os.path.join(exp_dir, "ckpt_last.pth")
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"])
        metrics = ck["metrics"]; start_epoch = ck["epoch"] + 1
        print(f"[resume] {args.exp_name} from epoch {start_epoch}", flush=True)

    with open(os.path.join(exp_dir, "config.json"), "w") as f:
        json.dump(vars(args) | {"n_params": n_params}, f, indent=2)

    prev_g = None
    prev_w = None
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time(); model.train(); run_loss = 0.0; n = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()

            g = proxy.weight.grad.detach().flatten().clone()
            w_before = proxy.weight.detach().flatten().clone()
            metrics["step_loss"].append(float(loss.item()))
            if prev_g is not None:
                gdiff = float((g - prev_g).norm().item())
                wdiff = float((w_before - prev_w).norm().item()) if prev_w is not None else float("nan")
                metrics["step_gdiff"].append(gdiff)
                metrics["step_beta"].append(gdiff / (wdiff + 1e-12) if wdiff == wdiff else float("nan"))
            prev_g = g; prev_w = w_before

            optimizer.step()
            run_loss += loss.item() * x.size(0); n += x.size(0)

        acc = evaluate(model, val_loader, device)
        dt = time.time() - t0
        metrics["train_loss"].append(run_loss / n)
        metrics["test_acc"].append(acc)
        metrics["epoch_time"].append(dt)

        _atomic_save({"epoch": epoch, "model": model.state_dict(),
                      "optimizer": optimizer.state_dict(), "metrics": metrics}, ckpt_path)
        with open(os.path.join(exp_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f)
        print(f"[{args.exp_name}] epoch {epoch+1}/{args.epochs} "
              f"train_loss={run_loss/n:.4f} test_acc={acc*100:.2f}% ({dt:.1f}s)", flush=True)

    with open(done_path, "w") as f:
        json.dump({"final_acc": metrics["test_acc"][-1] if metrics["test_acc"] else None,
                   "epochs": args.epochs}, f)


if __name__ == "__main__":
    main()
