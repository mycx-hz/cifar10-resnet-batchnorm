"""Data loaders for the BN experiments.

Serves CIFAR-10 from the local data/cifar10.npz (fetched from the HuggingFace
mirror; the cs.toronto download is throttled on this cluster). The public API
`get_cifar_loader(train=...)` is unchanged so the rest of the provided code and
VGG_Loss_Landscape driver keep working. n_items lets you train on a subset for
faster turnaround, as the handout suggests.
"""
import os
import shutil
import numpy as np
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


def safe_num_workers(requested, min_free_mb=256):
    """Fall back to num_workers=0 when /dev/shm is too small (data is in RAM,
    so there is no IO penalty). Avoids 'unable to allocate shared memory' on
    containers with a tiny 64MB /dev/shm. Override via CIFAR_FORCE_WORKERS."""
    forced = os.environ.get("CIFAR_FORCE_WORKERS")
    if forced is not None:
        return int(forced)
    try:
        free_mb = shutil.disk_usage("/dev/shm").free / 1e6
        if free_mb < min_free_mb:
            print(f"[data] /dev/shm only {free_mb:.0f} MB free -> num_workers=0", flush=True)
            return 0
    except Exception:
        pass
    return requested
# NOTE: matplotlib is imported lazily only in the __main__ demo below, so that
# training on a machine without matplotlib (e.g. the offline GPU node) works.

# normalization matching the original handout setup (mean/std = 0.5)
_NORM = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
_TRANSFORM = transforms.Compose([transforms.ToTensor(), _NORM])

_CACHE = {}


def _npz_path():
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [
        os.path.join(here, '..', '..', '..', 'data', 'cifar10.npz'),  # PJ2_2026/data
        os.path.join(here, '..', '..', 'data', 'cifar10.npz'),
        os.path.join(here, '..', 'data', 'cifar10.npz'),
    ]
    for c in cands:
        c = os.path.abspath(c)
        if os.path.exists(c):
            return c
    raise FileNotFoundError(f'cifar10.npz not found, looked in: {cands}')


def _load():
    p = _npz_path()
    if p not in _CACHE:
        _CACHE[p] = np.load(p)
    return _CACHE[p]


class CIFAR10Npz(Dataset):
    def __init__(self, train=True, transform=_TRANSFORM, n_items=-1):
        z = _load()
        if train:
            self.images, self.labels = z['train_data'], z['train_labels']
        else:
            self.images, self.labels = z['test_data'], z['test_labels']
        if n_items > 0:
            self.images = self.images[:n_items]
            self.labels = self.labels[:n_items]
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = Image.fromarray(self.images[idx])
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[idx])


def get_cifar_loader(root='../data/', batch_size=128, train=True, shuffle=True,
                     num_workers=4, n_items=-1):
    num_workers = safe_num_workers(num_workers)
    dataset = CIFAR10Npz(train=train, transform=_TRANSFORM, n_items=n_items)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=True)


if __name__ == '__main__':
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    train_loader = get_cifar_loader()
    for X, y in train_loader:
        print(X[0].shape, 'label', int(y[0]), 'min', float(X[0].min()), 'max', float(X[0].max()))
        img = np.transpose(X[0].numpy(), [1, 2, 0])
        plt.imshow(img * 0.5 + 0.5)
        plt.savefig('sample.png')
        break
    print('loader OK, train size', len(train_loader.dataset))
