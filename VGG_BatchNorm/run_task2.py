"""Driver for all Task-2 (Batch Normalization) experiments.

Trains VGG-A and VGG-A+BN across the handout's learning rates so we can build
both the 2.2 accuracy/loss comparison (the lr=1e-3 pair) and the 2.3 loss
landscape (max/min envelope across all lrs). Distributes runs over GPUs and is
fully re-runnable (skip/resume), so switching from 2 to 4 GPUs just spreads the
remaining runs further:

    python run_task2.py --gpus 0,1
    python run_task2.py --gpus 0,1,2,3      # later, resumes the rest
"""
import argparse
import os
import sys

# reuse the tiny job queue from the task1 folder
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "task1_cifar"))
from jobqueue import run_queue

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable

# learning rates from the handout (section 2.3.1)
LRS = [1e-3, 2e-3, 1e-4, 5e-4]
LR_TAG = {1e-3: "1e-3", 2e-3: "2e-3", 1e-4: "1e-4", 5e-4: "5e-4"}


def build_jobs(epochs, n_items, out_dir=None):
    jobs = []
    for model, tag in [("vgg_a", "nobn"), ("vgg_a_bn", "bn")]:
        for lr in LRS:
            name = f"{tag}_lr{LR_TAG[lr]}"
            argv = [PY, os.path.join(HERE, "train_vgg.py"),
                    "--model", model, "--exp-name", name,
                    "--lr", str(lr), "--epochs", str(epochs),
                    "--n-items", str(n_items)]
            if out_dir is not None:
                argv += ["--out-dir", out_dir]
            jobs.append((name, argv))
    return jobs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpus", default="0")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--n-items", type=int, default=-1,
                   help="subset size for speed; -1 = full 50k")
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()

    gpus = [int(x) for x in args.gpus.split(",") if x != ""]
    if args.quick:
        jobs = build_jobs(epochs=1, n_items=512,
                          out_dir=os.path.join(HERE, "reports", "runs_quick"))
    else:
        jobs = build_jobs(args.epochs, args.n_items)

    print(f"Task-2: {len(jobs)} jobs over GPUs {gpus}", flush=True)
    run_queue(jobs, gpus, cwd=HERE)


if __name__ == "__main__":
    main()
