"""Self-contained CIFAR-10 dataset backed by a local cifar10.npz.

We avoid torchvision.datasets.CIFAR10 because this cluster's proxy throttles the
cs.toronto download and torchvision verifies official md5s (so a reconstructed
copy is rejected). Instead the data was fetched from the HuggingFace mirror and
stored as data/cifar10.npz; this class wraps it and returns (PIL.Image, label)
so the standard torchvision transform pipeline works unchanged.
"""
import os
import numpy as np
from PIL import Image
from torch.utils.data import Dataset

_CACHE = {}

CLASSES = ('airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck')


def _find_npz(root):
    cands = [
        os.path.join(root, "cifar10.npz"),
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "data", "cifar10.npz"),
    ]
    for c in cands:
        c = os.path.abspath(c)
        if os.path.exists(c):
            return c
    raise FileNotFoundError(f"cifar10.npz not found in {cands}")


def _load(root):
    path = _find_npz(root)
    if path not in _CACHE:
        z = np.load(path)
        _CACHE[path] = {
            "train_data": z["train_data"], "train_labels": z["train_labels"],
            "test_data": z["test_data"], "test_labels": z["test_labels"],
        }
    return _CACHE[path]


class CIFAR10Local(Dataset):
    def __init__(self, root, train=True, transform=None):
        data = _load(root)
        if train:
            self.images = data["train_data"]
            self.labels = data["train_labels"]
        else:
            self.images = data["test_data"]
            self.labels = data["test_labels"]
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = Image.fromarray(self.images[idx])
        label = int(self.labels[idx])
        if self.transform is not None:
            img = self.transform(img)
        return img, label
