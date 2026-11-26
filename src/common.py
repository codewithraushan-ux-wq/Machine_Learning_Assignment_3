import csv
import json
import os
import time

import numpy as np
import torch
import torchvision

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
SPLIT_DIR = os.path.join(ROOT, "splits")
LOG_DIR = os.path.join(ROOT, "logs")
MODEL_DIR = os.path.join(ROOT, "models")
SPLIT_PATH = os.path.join(SPLIT_DIR, "cifar10_split_seed260006.npz")

SEED = 260006
BATCH_SIZE = 128
MEAN = None
STD = None


def set_seed(seed=SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)


def norm_stats(x_train):
    n = x_train.shape[0]
    s1 = np.zeros(3)
    s2 = np.zeros(3)
    for i in range(0, n, 5000):
        c = x_train[i:i + 5000].reshape(-1, 3).astype(np.float64) / 255.0
        s1 += c.sum(axis=0)
        s2 += (c ** 2).sum(axis=0)
    mean = s1 / (n * 32 * 32)
    std = np.sqrt(s2 / (n * 32 * 32) - mean ** 2)
    return mean.astype(np.float32), std.astype(np.float32)


def split_arrays():
    train_set = torchvision.datasets.CIFAR10(root=DATA_DIR, train=True, download=True)
    test_set = torchvision.datasets.CIFAR10(root=DATA_DIR, train=False, download=True)
    x = train_set.data
    y = np.array(train_set.targets)
    split = np.load(SPLIT_PATH)
    x_tr, y_tr = x[split["train_idx"]], y[split["train_idx"]]
    x_va, y_va = x[split["val_idx"]], y[split["val_idx"]]
    return x_tr, y_tr, x_va, y_va, test_set.data, np.array(test_set.targets)


def setup():
    global MEAN, STD
    torch.set_num_threads(2)
    set_seed()
    x_tr, y_tr, x_va, y_va, x_te, y_te = split_arrays()
    mean, std = norm_stats(x_tr)
    MEAN = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
    STD = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
    print(f"train {x_tr.shape}  val {x_va.shape}  test {x_te.shape}")
    print(f"norm mean {mean}  std {std}")
    return x_tr, y_tr, x_va, y_va, x_te, y_te


def to_tensor(x_uint8):
    x = torch.from_numpy(np.ascontiguousarray(x_uint8.transpose(0, 3, 1, 2))).float().div_(255.0)
    return (x - MEAN) / STD


def batches(x, y, batch_size=BATCH_SIZE, shuffle=False, rng=None):
    n = len(x)
    idx = np.arange(n)
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, n, batch_size):
        sel = idx[i:i + batch_size]
        yield x[sel], y[sel]


def log_row(log_path, row):
    new = not os.path.exists(log_path)
    with open(log_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            writer.writeheader()
        writer.writerow(row)


def save_result(name, data):
    with open(os.path.join(LOG_DIR, name + ".json"), "w") as f:
        json.dump(data, f, indent=2)
    print(f"saved {LOG_DIR}/{name}.json")


def count_params(model):
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def evaluate(model, x, y, batch_size=1000):
    model.eval()
    loss_fn = torch.nn.CrossEntropyLoss()
    probs_all = []
    loss_sum, correct, n = 0.0, 0, 0
    for xb_raw, yb in batches(x, y, batch_size):
        xb = to_tensor(xb_raw)
        yb_t = torch.from_numpy(yb).long()
        out = model(xb)
        loss_sum += loss_fn(out, yb_t).item() * len(yb)
        probs = torch.softmax(out, dim=1)
        probs_all.append(probs.numpy())
        correct += (out.argmax(1) == yb_t).sum().item()
        n += len(yb)
    probs_all = np.concatenate(probs_all)
    return {"loss": loss_sum / n, "acc": correct / n,
            "probs": probs_all, "preds": probs_all.argmax(1), "labels": y}


def train_classifier(model, x_tr, y_tr, x_va, y_va, epochs, lr=1e-3,
                     batch_size=BATCH_SIZE, log_name=None):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.CrossEntropyLoss()
    rng = np.random.default_rng(SEED)
    log_path = os.path.join(LOG_DIR, log_name + ".csv") if log_name else None
    history = []
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        run_loss, run_correct, run_n = 0.0, 0, 0
        for xb_raw, yb in batches(x_tr, y_tr, batch_size, True, rng):
            xb = to_tensor(xb_raw)
            yb_t = torch.from_numpy(yb).long()
            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb_t)
            loss.backward()
            opt.step()
            run_loss += loss.item() * len(yb)
            run_correct += (out.argmax(1) == yb_t).sum().item()
            run_n += len(yb)
        val = evaluate(model, x_va, y_va)
        row = {"epoch": epoch,
               "train_loss": round(run_loss / run_n, 4),
               "train_acc": round(run_correct / run_n, 4),
               "val_loss": round(val["loss"], 4),
               "val_acc": round(val["acc"], 4),
               "seconds": round(time.time() - t0, 1)}
        history.append(row)
        print(f"epoch {epoch:3d}  train_loss {row['train_loss']:.4f}  train_acc {row['train_acc']:.4f}  "
              f"val_loss {row['val_loss']:.4f}  val_acc {row['val_acc']:.4f}  {row['seconds']}s", flush=True)
        if log_path:
            log_row(log_path, row)
    return history
