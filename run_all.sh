#!/usr/bin/env bash
# One-command driver for the whole PJ2 experiment.
#
# Usage (in an environment with PyTorch installed):
#   pip install matplotlib seaborn scikit-learn pandas      # for plotting/visualization
#   bash run_all.sh "0"              # single GPU
#   bash run_all.sh "0,1,2,3"        # multiple GPUs (work is spread across them)
#
# Everything is checkpoint/resume safe: re-running skips finished work and
# continues interrupted runs, so it can be stopped and resumed anytime.
set -e

GPUS="${1:-0}"
EPOCHS_MAIN="${2:-80}"
EPOCHS_ABL="${3:-40}"
EPOCHS_T2="${4:-20}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "GPUs=$GPUS  main=$EPOCHS_MAIN  ablation=$EPOCHS_ABL  task2=$EPOCHS_T2"

echo "==================== TASK 1: CIFAR-10 ===================="
cd "$HERE/task1_cifar"
python run_task1.py --gpus "$GPUS" --epochs-main "$EPOCHS_MAIN" --epochs-ablation "$EPOCHS_ABL"
python plot_task1.py
python visualize.py --run main_resnet18 --device cuda

echo "==================== TASK 2: BatchNorm ===================="
cd "$HERE/VGG_BatchNorm"
python run_task2.py --gpus "$GPUS" --epochs "$EPOCHS_T2"
python plot_task2.py

echo "==================== DONE ===================="
echo "Task1 figures: $HERE/reports_task1/figures/"
echo "Task2 figures: $HERE/VGG_BatchNorm/reports/figures/"
