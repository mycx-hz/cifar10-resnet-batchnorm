# CIFAR-10 Classification & Batch Normalization Analysis

PyTorch experiments on CIFAR-10:

1. **Image classification** — a CIFAR-style ResNet-18 (plus a SimpleCNN baseline),
   with ablations over network width, loss/regularization, activation functions
   and optimizers (including hand-written SGD-momentum and Adam), and insight
   visualizations (conv filters, confusion matrix, t-SNE, Grad-CAM).
2. **Batch Normalization** — VGG-A with vs. without BN, plus an optimization-
   landscape analysis (loss landscape, gradient predictiveness, beta-smoothness).

## Structure
```
.
├── task1_cifar/        CIFAR-10 classification
│   ├── models.py           ResNet / SimpleCNN (configurable width/activation/norm)
│   ├── optimizers.py       hand-written SGD-momentum & Adam + builtin factory
│   ├── engine.py           train/eval loop with checkpoint & resume
│   ├── data.py / cifar_dataset.py   data pipeline (local cifar10.npz)
│   ├── train.py            single training run (CLI)
│   ├── run_task1.py        multi-GPU experiment driver
│   ├── jobqueue.py         simple multi-GPU job queue
│   ├── visualize.py        filters / confusion / t-SNE / Grad-CAM
│   └── plot_task1.py       aggregate curves + results table
├── VGG_BatchNorm/      Batch Normalization study
│   ├── models/vgg.py       VGG_A and VGG_A_BatchNorm
│   ├── train_vgg.py        records per-step loss & gradients
│   ├── run_task2.py        experiment driver
│   ├── plot_task2.py       BN comparison + loss-landscape figures
│   └── VGG_Loss_Landscape.py   single-GPU one-shot entry
├── data/               cifar10.npz + reconstruct_cifar.py
├── checkpoints/        pretrained weights (model state_dict)
├── figures/            generated figures (task1 / task2)
├── results/            results table + per-run metrics (json)
└── run_all.sh          run everything
```

## Environment
```bash
pip install torch torchvision matplotlib seaborn scikit-learn pandas
```

## Data
`data/cifar10.npz` holds the full CIFAR-10 (50k train / 10k test) as numpy
arrays. To regenerate it from source, see `data/reconstruct_cifar.py`.

## Run
```bash
# train everything (use --gpus to list available GPU ids; single or multi-GPU)
python task1_cifar/run_task1.py --gpus 0 --epochs-main 80 --epochs-ablation 40
python VGG_BatchNorm/run_task2.py --gpus 0 --epochs 20
# figures
python task1_cifar/plot_task1.py
python task1_cifar/visualize.py --run main_resnet18
python VGG_BatchNorm/plot_task2.py
```
Training is checkpoint/resume safe (`ckpt_last.pth` + `done.json`): it can be
stopped and resumed, and scales across any number of GPUs.

## Results (highlights)
- ResNet-18 on CIFAR-10: **95.07%** test accuracy (11.17M params).
- BatchNorm improves VGG-A across learning rates (e.g. 82.96% vs 77.59% at lr=1e-3)
  and yields a markedly smoother loss landscape.

## Pretrained checkpoints
| file | model |
|------|-------|
| `checkpoints/resnet18_cifar10.pth` | ResNet-18, 95.07% |
| `checkpoints/vgg_a_bn.pth` | VGG-A + BatchNorm |
| `checkpoints/vgg_a.pth` | VGG-A (no BN) |

Load with `model.load_state_dict(torch.load(path))`.
