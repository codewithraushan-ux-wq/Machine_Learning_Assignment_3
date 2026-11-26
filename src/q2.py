import numpy as np
import torch

from common import (MODEL_DIR, ROOT, count_params, evaluate, save_result,
                    setup, train_classifier)
from models import CNNPixelPermute, MLPDense, MLPPixelPermute, SimpleCNN


def shift_images(x, k):
    if k == 0:
        return x
    out = np.zeros_like(x)
    out[:, k:, k:] = x[:, :32 - k, :32 - k]
    return out


def conf_stats(ev):
    conf = ev["probs"].max(1)
    correct = ev["preds"] == ev["labels"]
    return {"acc": round(float(ev["acc"]), 4),
            "mean_conf": round(float(conf.mean()), 4),
            "mean_conf_correct": round(float(conf[correct].mean()), 4),
            "mean_conf_error": round(float(conf[~correct].mean()), 4),
            "n_errors": int((~correct).sum()),
            "n": int(len(conf))}


def main():
    x_tr, y_tr, x_va, y_va, x_te, y_te = setup()
    perm = np.load(ROOT + "/configs/pixel_permutation.npy")

    cnn = SimpleCNN()
    print(f"\n=== q2_cnn_clean: {count_params(cnn):,} params, 20 epochs ===", flush=True)
    train_classifier(cnn, x_tr, y_tr, x_va, y_va, epochs=20, log_name="q2_cnn_clean")
    torch.save(cnn.state_dict(), MODEL_DIR + "/q2_cnn_clean.pt")

    cnn_perm = CNNPixelPermute(perm)
    print(f"\n=== q2_cnn_permuted: {count_params(cnn_perm):,} params, 20 epochs ===", flush=True)
    train_classifier(cnn_perm, x_tr, y_tr, x_va, y_va, epochs=20, log_name="q2_cnn_permuted")
    torch.save(cnn_perm.state_dict(), MODEL_DIR + "/q2_cnn_permuted.pt")

    mlp = MLPDense()
    mlp.load_state_dict(torch.load(MODEL_DIR + "/q1_mlp_dense.pt"))
    mlp_perm = MLPPixelPermute(perm)
    mlp_perm.load_state_dict(torch.load(MODEL_DIR + "/q1_mlp_permuted.pt"))

    results = {"params": {"cnn": count_params(cnn), "mlp": count_params(mlp),
                          "cnn_permuted": count_params(cnn_perm),
                          "mlp_permuted": count_params(mlp_perm)}}
    results["test"] = {"cnn_clean": conf_stats(evaluate(cnn, x_te, y_te)),
                       "cnn_permuted": conf_stats(evaluate(cnn_perm, x_te, y_te)),
                       "mlp_clean": conf_stats(evaluate(mlp, x_te, y_te)),
                       "mlp_permuted": conf_stats(evaluate(mlp_perm, x_te, y_te))}

    shift_table = {}
    for k in [0, 2, 4, 6]:
        xs = shift_images(x_te, k)
        shift_table[f"shift_{k}"] = {"cnn": conf_stats(evaluate(cnn, xs, y_te)),
                                     "mlp": conf_stats(evaluate(mlp, xs, y_te))}
        print(f"shift {k}px done", flush=True)
    results["translation"] = shift_table
    save_result("q2_test", results)
    print(results, flush=True)


if __name__ == "__main__":
    main()
