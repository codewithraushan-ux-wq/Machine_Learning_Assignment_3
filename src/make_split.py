import os

import numpy as np
import torchvision

from common import DATA_DIR, SPLIT_DIR, SPLIT_PATH, SEED


def main():
    os.makedirs(SPLIT_DIR, exist_ok=True)
    train_set = torchvision.datasets.CIFAR10(root=DATA_DIR, train=True, download=True)
    y = np.array(train_set.targets)
    rng = np.random.default_rng(SEED)
    val_parts = []
    for c in range(10):
        cls_idx = np.where(y == c)[0]
        perm = rng.permutation(cls_idx)
        val_parts.append(perm[:500])
    val_idx = np.concatenate(val_parts)
    mask = np.ones(len(y), dtype=bool)
    mask[val_idx] = False
    train_idx = np.where(mask)[0]
    np.savez(SPLIT_PATH, train_idx=train_idx, val_idx=val_idx)
    print(f"seed {SEED}  (numeric characters of roll number p26cs0006, in order)")
    print(f"train {len(train_idx)}  val {len(val_idx)}")
    print("train per class", np.bincount(y[train_idx], minlength=10))
    print("val   per class", np.bincount(y[val_idx], minlength=10))


if __name__ == "__main__":
    main()
