"""CIFAR-10 data loaders with standard augmentation.

Mean/std are the canonical CIFAR-10 channel statistics. We keep a separate
`get_eval_loader` with no augmentation for clean test-time evaluation.
"""
import os
import shutil
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from cifar_dataset import CIFAR10Local, CLASSES


def safe_num_workers(requested, min_free_mb=256):
    """DataLoader workers transfer batches through /dev/shm on Linux. Some
    containers ship a tiny 64MB /dev/shm, which makes multi-worker loading crash
    with 'unable to allocate shared memory'. Since our dataset is fully in RAM,
    num_workers=0 has no IO penalty, so we fall back to it when /dev/shm is small.
    Set env CIFAR_FORCE_WORKERS to override the auto-detection."""
    forced = os.environ.get("CIFAR_FORCE_WORKERS")
    if forced is not None:
        return int(forced)
    try:
        free_mb = shutil.disk_usage("/dev/shm").free / 1e6
        if free_mb < min_free_mb:
            print(f"[data] /dev/shm only {free_mb:.0f} MB free -> num_workers=0 "
                  f"(set CIFAR_FORCE_WORKERS to override)", flush=True)
            return 0
    except Exception:
        pass
    return requested

# Canonical CIFAR-10 statistics (computed over the 50k training images).
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

# Shared data root (downloaded once, reused across machines via shared FS).
DEFAULT_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "data")
DEFAULT_ROOT = os.path.abspath(DEFAULT_ROOT)


def build_transforms(train: bool, augment: bool = True):
    norm = transforms.Normalize(CIFAR_MEAN, CIFAR_STD)
    if train and augment:
        return transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            norm,
        ])
    return transforms.Compose([transforms.ToTensor(), norm])


def get_loaders(root=DEFAULT_ROOT, batch_size=128, num_workers=4, augment=True, download=True):
    """Return (train_loader, test_loader). `download` is kept for API
    compatibility but ignored: data is served from the local cifar10.npz."""
    num_workers = safe_num_workers(num_workers)
    train_set = CIFAR10Local(root=root, train=True,
                             transform=build_transforms(True, augment))
    test_set = CIFAR10Local(root=root, train=False,
                            transform=build_transforms(False))
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True, drop_last=False)
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False,
                             num_workers=num_workers, pin_memory=True)
    return train_loader, test_loader
