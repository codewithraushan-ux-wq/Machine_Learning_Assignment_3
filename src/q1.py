import os
import time

import numpy as np
import torch
import torch.nn as nn

from common import (LOG_DIR, MODEL_DIR, ROOT, SEED, batches, count_params,
                    evaluate, log_row, save_result, setup, to_tensor,
                    train_classifier)
from models import MLPBig, MLPDense, MLPLocal, MLPPixelPermute


def train_memorisation(model, x_tr, y_noisy, noise_mask, x_va, y_va, epochs,
                       lr=1e-3, batch_size=128, log_name="q1_memorisation"):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    rng = np.random.default_rng(SEED)
    clean_idx = np.where(~noise_mask)[0]
    noisy_idx = np.where(noise_mask)[0]
    log_path = os.path.join(LOG_DIR, log_name + ".csv")
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        run_loss, run_correct, run_n = 0.0, 0, 0
        for xb_raw, yb in batches(x_tr, y_noisy, batch_size, True, rng):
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
        clean_acc = evaluate(model, x_tr[clean_idx], y_noisy[clean_idx])["acc"]
        noisy_acc = evaluate(model, x_tr[noisy_idx], y_noisy[noisy_idx])["acc"]
        val = evaluate(model, x_va, y_va)
        row = {"epoch": epoch,
               "train_loss": round(run_loss / run_n, 4),
               "train_acc": round(run_correct / run_n, 4),
               "train_acc_clean": round(clean_acc, 4),
               "train_acc_noisy": round(noisy_acc, 4),
               "val_acc": round(val["acc"], 4),
               "val_loss": round(val["loss"], 4),
               "seconds": round(time.time() - t0, 1)}
        print(f"epoch {epoch:3d}  train_loss {row['train_loss']:.4f}  train_acc {row['train_acc']:.4f}  "
              f"clean {row['train_acc_clean']:.4f}  noisy {row['train_acc_noisy']:.4f}  "
              f"val_acc {row['val_acc']:.4f}  {row['seconds']}s", flush=True)
        log_row(log_path, row)


def main():
    x_tr, y_tr, x_va, y_va, x_te, y_te = setup()
    os.makedirs(MODEL_DIR, exist_ok=True)
    perm = np.random.default_rng(SEED).permutation(3072)
    np.save(os.path.join(ROOT, "configs", "pixel_permutation.npy"), perm)

    runs = [("q1_mlp_dense", MLPDense()),
            ("q1_mlp_local", MLPLocal()),
            ("q1_mlp_big", MLPBig()),
            ("q1_mlp_permuted", MLPPixelPermute(perm))]
    for name, model in runs:
        print(f"\n=== {name}: {count_params(model):,} params, 20 epochs ===", flush=True)
        train_classifier(model, x_tr, y_tr, x_va, y_va, epochs=20, log_name=name)
        torch.save(model.state_dict(), os.path.join(MODEL_DIR, name + ".pt"))

    rng = np.random.default_rng(SEED)
    noise_mask = rng.random(len(y_tr)) < 0.25
    y_noisy = y_tr.copy()
    y_noisy[noise_mask] = rng.integers(0, 10, size=int(noise_mask.sum()))
    changed = float((y_noisy != y_tr).mean())
    print(f"\n=== q1_memorisation: {noise_mask.mean():.3f} noisy labels ({changed:.3f} actually changed) ===", flush=True)
    mem_model = MLPDense()
    train_memorisation(mem_model, x_tr, y_noisy, noise_mask, x_va, y_va, epochs=40)
    torch.save(mem_model.state_dict(), os.path.join(MODEL_DIR, "q1_mlp_memorisation.pt"))

    test_results = {}
    for name, model in runs:
        test_results[name] = {"params": count_params(model),
                              "test_acc": evaluate(model, x_te, y_te)["acc"]}
    test_results["q1_mlp_memorisation"] = {"params": count_params(mem_model),
                                           "test_acc": evaluate(mem_model, x_te, y_te)["acc"],
                                           "label_noise_rate": round(changed, 4)}
    save_result("q1_test", test_results)
    print(test_results, flush=True)


if __name__ == "__main__":
    main()
