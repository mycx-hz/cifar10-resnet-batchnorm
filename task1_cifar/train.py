"""Single CIFAR-10 training run (Task 1). Arg-driven so one script powers every
ablation. Safe to interrupt and re-run: it resumes from the last checkpoint and
skips runs that already produced a done.json marker.

Example:
    python train.py --exp-name main_resnet18 --model resnet18 --epochs 60 \
        --optimizer sgd --lr 0.1 --weight-decay 5e-4
"""
import argparse
import os
import random
import numpy as np
import torch
import torch.multiprocessing as _mp
# Use file-system sharing to avoid "/dev/shm" exhaustion when many DataLoader
# workers run concurrently (multiple jobs per machine).
_mp.set_sharing_strategy("file_system")

from data import get_loaders
from models import build_model, count_parameters
from optimizers import build_optimizer
from engine import build_criterion, fit, is_done

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(HERE, "runs")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp-name", required=True)
    p.add_argument("--out-dir", default=DEFAULT_OUT)
    p.add_argument("--model", default="resnet18")
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--activation", default="relu")
    p.add_argument("--norm", default="batchnorm")
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--loss", default="ce")
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--optimizer", default="sgd")
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--scheduler", default="cosine", choices=["cosine", "none"])
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    exp_dir = os.path.join(args.out_dir, args.exp_name)
    if is_done(exp_dir):
        print(f"[skip] {args.exp_name} already complete (done.json present).", flush=True)
        return

    set_seed(args.seed)
    device = args.device if torch.cuda.is_available() else "cpu"

    train_loader, test_loader = get_loaders(
        batch_size=args.batch_size, num_workers=args.num_workers,
        augment=not args.no_augment)

    model = build_model(args.model, width=args.width, activation=args.activation,
                        norm=args.norm, dropout=args.dropout).to(device)
    n_params = count_parameters(model)
    print(f"[{args.exp_name}] model={args.model} params={n_params:,} device={device}", flush=True)

    criterion = build_criterion(args.loss, label_smoothing=args.label_smoothing)
    optimizer = build_optimizer(args.optimizer, model.parameters(), lr=args.lr,
                                weight_decay=args.weight_decay, momentum=args.momentum)
    scheduler = None
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # persist config for later analysis
    os.makedirs(exp_dir, exist_ok=True)
    import json
    with open(os.path.join(exp_dir, "config.json"), "w") as f:
        cfg = vars(args).copy()
        cfg["n_params"] = n_params
        json.dump(cfg, f, indent=2)

    fit(model, train_loader, test_loader, optimizer, criterion, device,
        epochs=args.epochs, exp_dir=exp_dir, scheduler=scheduler)


if __name__ == "__main__":
    main()
