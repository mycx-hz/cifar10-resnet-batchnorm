"""Driver for all Task-1 experiments. Distributes runs across the available GPUs.

Re-runnable: completed runs are skipped, interrupted runs resume. Switch GPU
count anytime, e.g.:
    python run_task1.py --gpus 0,1            # 2-card machine
    python run_task1.py --gpus 0,1,2,3        # later, on the 4-card machine

Pass --quick to shrink epochs for a smoke test.
"""
import argparse
import os
import sys

from jobqueue import run_queue

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def build_jobs(epochs_main, epochs_ablation, out_dir=None):
    """Return list of (name, argv). Each argv runs train.py with a config."""
    jobs = []

    def add(name, **kw):
        argv = [PY, os.path.join(HERE, "train.py"), "--exp-name", name]
        if out_dir is not None:
            argv += ["--out-dir", out_dir]
        for k, v in kw.items():
            flag = "--" + k.replace("_", "-")
            if isinstance(v, bool):
                if v:
                    argv.append(flag)
            else:
                argv += [flag, str(v)]
        jobs.append((name, argv))

    # ---- main high-accuracy model (ResNet-18, full schedule) ----
    add("main_resnet18", model="resnet18", epochs=epochs_main,
        optimizer="sgd", lr=0.1, weight_decay=5e-4, label_smoothing=0.1)

    # ---- (4a) width / number of filters ----
    add("width_w32", model="resnet18", width=32, epochs=epochs_ablation,
        optimizer="sgd", lr=0.1, weight_decay=5e-4)
    add("width_w64", model="resnet18", width=64, epochs=epochs_ablation,
        optimizer="sgd", lr=0.1, weight_decay=5e-4)

    # ---- (4b) loss / regularization ----
    add("loss_ce", model="resnet18", loss="ce", epochs=epochs_ablation,
        optimizer="sgd", lr=0.1, weight_decay=5e-4)
    add("loss_labelsmooth", model="resnet18", loss="ce", label_smoothing=0.1,
        epochs=epochs_ablation, optimizer="sgd", lr=0.1, weight_decay=5e-4)
    add("loss_mse", model="resnet18", loss="mse", epochs=epochs_ablation,
        optimizer="sgd", lr=0.1, weight_decay=5e-4)
    add("reg_wd0", model="resnet18", loss="ce", epochs=epochs_ablation,
        optimizer="sgd", lr=0.1, weight_decay=0.0)

    # ---- (4c) activation ----
    add("act_relu", model="resnet18", activation="relu", epochs=epochs_ablation,
        optimizer="sgd", lr=0.1, weight_decay=5e-4)
    add("act_leakyrelu", model="resnet18", activation="leakyrelu",
        epochs=epochs_ablation, optimizer="sgd", lr=0.1, weight_decay=5e-4)
    add("act_gelu", model="resnet18", activation="gelu", epochs=epochs_ablation,
        optimizer="sgd", lr=0.1, weight_decay=5e-4)

    # ---- (5a) built-in optimizers + (5c) hand-written optimizers ----
    add("opt_sgd", model="resnet18", optimizer="sgd", lr=0.1,
        epochs=epochs_ablation, weight_decay=5e-4)
    add("opt_adam", model="resnet18", optimizer="adam", lr=1e-3,
        epochs=epochs_ablation, weight_decay=5e-4)
    add("opt_adamw", model="resnet18", optimizer="adamw", lr=1e-3,
        epochs=epochs_ablation, weight_decay=5e-2)
    add("opt_custom_sgd", model="resnet18", optimizer="custom_sgd", lr=0.1,
        epochs=epochs_ablation, weight_decay=5e-4)
    add("opt_custom_adam", model="resnet18", optimizer="custom_adam", lr=1e-3,
        epochs=epochs_ablation, weight_decay=5e-2)

    return jobs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gpus", default="0", help="comma-separated GPU ids, e.g. 0,1")
    p.add_argument("--epochs-main", type=int, default=80)
    p.add_argument("--epochs-ablation", type=int, default=40)
    p.add_argument("--quick", action="store_true", help="tiny epochs for smoke test")
    args = p.parse_args()

    gpus = [int(x) for x in args.gpus.split(",") if x != ""]
    if args.quick:
        # separate dir so a quick smoke test never blocks the real run via done.json
        jobs = build_jobs(epochs_main=2, epochs_ablation=1,
                          out_dir=os.path.join(HERE, "runs_quick"))
    else:
        jobs = build_jobs(args.epochs_main, args.epochs_ablation)

    print(f"Task-1: {len(jobs)} jobs over GPUs {gpus}", flush=True)
    run_queue(jobs, gpus, cwd=HERE)


if __name__ == "__main__":
    main()
