"""Section 2.3 loss-landscape pipeline (handout-named entry point).

This is the working rewrite of the provided skeleton. The heavy lifting lives in
the modular scripts so it can also run multi-GPU:
    train_vgg.py   - one VGG-A (+/-BN) run, records per-step loss & gradients
    run_task2.py   - distributes all (model x lr) runs over GPUs (resume-safe)
    plot_task2.py  - builds the BN-vs-noBN comparison and the loss-landscape /
                     gradient-predictiveness / beta-smoothness envelopes

Running THIS file trains the full grid on a single GPU (sequentially) and then
produces every figure -- convenient for a quick one-command reproduction.

    python VGG_Loss_Landscape.py --epochs 20            # full data, 1 GPU
    python VGG_Loss_Landscape.py --epochs 20 --n-items 5000   # faster subset
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable

LRS = ["1e-3", "2e-3", "1e-4", "5e-4"]
MODELS = [("vgg_a", "nobn"), ("vgg_a_bn", "bn")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--n-items", type=int, default=-1)
    args = ap.parse_args()

    # train every (model, lr) pair sequentially (each is resume-safe / skip-safe)
    for model, tag in MODELS:
        for lr in LRS:
            name = f"{tag}_lr{lr}"
            print(f"\n==== train {name} ====", flush=True)
            subprocess.check_call([
                PY, os.path.join(HERE, "train_vgg.py"),
                "--model", model, "--exp-name", name,
                "--lr", lr, "--epochs", str(args.epochs),
                "--n-items", str(args.n_items)])

    # build all figures
    print("\n==== plotting ====", flush=True)
    subprocess.check_call([PY, os.path.join(HERE, "plot_task2.py")])
    print("done. figures in reports/figures/")


if __name__ == "__main__":
    main()
