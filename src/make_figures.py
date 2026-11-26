import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import common

FIG_DIR = common.ROOT + "/figures"
LOG_DIR = common.LOG_DIR
CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]


def read_log(name):
    rows = {}
    with open(LOG_DIR + "/" + name + ".csv") as f:
        header = f.readline().strip().split(",")
        for line in f:
            vals = line.strip().split(",")
            for h, v in zip(header, vals):
                try:
                    val = float(v)
                except ValueError:
                    val = v
                rows.setdefault(h, []).append(val)
    return rows


def save(fig, name):
    fig.savefig(FIG_DIR + "/" + name, dpi=150)
    plt.close(fig)
    print("saved", name)


def q1_curves():
    runs = ["q1_mlp_dense", "q1_mlp_local", "q1_mlp_big", "q1_mlp_permuted"]
    labels = ["dense (1.71M)", "local (1.71M)", "big (3.68M)", "dense permuted (1.71M)"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), constrained_layout=True)
    for run, lab in zip(runs, labels):
        rows = read_log(run)
        axes[0].plot(rows["epoch"], rows["train_acc"], label=lab)
        axes[1].plot(rows["epoch"], rows["val_acc"], label=lab)
    axes[0].set_title("train accuracy")
    axes[1].set_title("validation accuracy")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.set_ylabel("accuracy")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    save(fig, "q1_curves.png")


def q1_memorisation():
    rows = read_log("q1_memorisation")
    fig, ax = plt.subplots(figsize=(6.4, 3.4), constrained_layout=True)
    ax.plot(rows["epoch"], rows["train_acc_clean"], label="train acc (clean labels)")
    ax.plot(rows["epoch"], rows["train_acc_noisy"], label="train acc (noisy labels)")
    ax.plot(rows["epoch"], rows["val_acc"], label="val acc")
    ax.set_xlabel("epoch")
    ax.set_ylabel("accuracy")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    save(fig, "q1_memorisation.png")


def q2_shift():
    with open(LOG_DIR + "/q2_test.json") as f:
        res = json.load(f)
    shifts = [0, 2, 4, 6]
    fig, ax = plt.subplots(figsize=(6.4, 3.4), constrained_layout=True)
    for tag, marker in [("cnn", "o"), ("mlp", "s")]:
        accs = [res["translation"][f"shift_{k}"][tag]["acc"] for k in shifts]
        confs = [res["translation"][f"shift_{k}"][tag]["mean_conf"] for k in shifts]
        line, = ax.plot(shifts, accs, marker + "-", label=f"{tag} accuracy")
        ax.plot(shifts, confs, marker + ":", color=line.get_color(), alpha=0.7,
                label=f"{tag} mean confidence")
    ax.set_xlabel("shift (pixels, down-right)")
    ax.set_ylabel("accuracy / confidence")
    ax.set_xticks(shifts)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    save(fig, "q2_shift.png")


def image_grid(imgs, ax, title=""):
    ax.imshow(imgs)
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=8)


def q3_recon_grid():
    data = np.load(LOG_DIR + "/q3_recon_grid.npz")
    rows = [("original", data["orig"]), ("noisy input", data["noisy"]),
            ("clean AE recon", data["clean_ae"]), ("DAE recon", data["dae"])]
    fig, axes = plt.subplots(4, 8, figsize=(9.6, 5.0), constrained_layout=True)
    for r, (name, imgs) in enumerate(rows):
        for c in range(8):
            image_grid(imgs[c], axes[r, c], name if c == 0 else "")
    save(fig, "q3_recon_grid.png")


def q3_probe_vs_mse():
    with open(LOG_DIR + "/q3_results.json") as f:
        res = json.load(f)
    ae = res["ae_stats"]
    fig, ax = plt.subplots(figsize=(5.6, 3.6), constrained_layout=True)
    labels = {"ae_bn16": "AE bn=16", "ae_bn64": "AE bn=64", "ae_bn256": "AE bn=256"}
    for tag in ["ae_bn16", "ae_bn64", "ae_bn256"]:
        if tag not in res["probes"]:
            continue
        bn = tag.replace("ae_bn", "")
        mse = ae[bn]["val_mse_final"]
        acc = res["probes"][tag]["test_acc"]
        ax.scatter(mse, acc, s=60, color="tab:blue",
                   label="clean AE" if tag == "ae_bn16" else None)
        ax.annotate(f"{labels[tag]}\n{acc:.3f}", (mse, acc),
                    textcoords="offset points", xytext=(6, -12), fontsize=8)
    with open(LOG_DIR + "/q3_dae.csv") as f:
        dae_mse = float(f.read().strip().split("\n")[-1].split(",")[2])
    acc = res["probes"]["dae"]["test_acc"]
    ax.scatter(dae_mse, acc, s=60, color="tab:orange", marker="D", label="denoising AE")
    ax.annotate(f"DAE\n{acc:.3f}", (dae_mse, acc),
                textcoords="offset points", xytext=(6, 8), fontsize=8)
    ax.set_xlabel("final validation reconstruction MSE")
    ax.set_ylabel("linear-probe test accuracy")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, bbox_to_anchor=(1.02, 0.98), loc="upper left")
    save(fig, "q3_probe_vs_mse.png")


def q4_sweep():
    rows = read_log("q4_svm_sweep")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), constrained_layout=True)
    for kernel, style in [("linear", "o-"), ("poly", "s--"), ("rbf", "^-.")]:
        cs, va, sv = [], [], []
        for k, c, v, s in zip(rows["kernel"], rows["C"], rows["val_acc"], rows["sv_frac"]):
            if k == kernel:
                cs.append(c)
                va.append(v)
                sv.append(s)
        order = np.argsort(cs)
        cs = np.array(cs)[order]
        axes[0].plot(cs, np.array(va)[order], style, label=kernel)
        axes[1].plot(cs, np.array(sv)[order], style, label=kernel)
    for ax, ylab in zip(axes, ["validation accuracy", "support-vector fraction"]):
        ax.set_xscale("log")
        ax.set_xlabel("C")
        ax.set_ylabel(ylab)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    save(fig, "q4_sweep.png")


def q4_sv_grid():
    with open(LOG_DIR + "/q4_results.json") as f:
        res = json.load(f)
    fig, axes = plt.subplots(3, 12, figsize=(13.2, 3.8), constrained_layout=True)
    for r, p in enumerate(res["pairs"]):
        i, j = p["pair"]
        data = np.load(LOG_DIR + f"/q4_pair_{i}_{j}.npz")
        for c in range(12):
            axes[r, c].imshow(data["sv_images"][c])
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            if c == 0:
                axes[r, c].set_ylabel(f"{p['names'][0]}\n{p['names'][1]}", fontsize=8)
            axes[r, c].set_title(CLASS_NAMES[data["sv_labels"][c]], fontsize=6)
    fig.suptitle("training support vectors decoded through the autoencoder", fontsize=10)
    save(fig, "q4_sv_grid.png")


def q4_boundary_grid():
    with open(LOG_DIR + "/q4_results.json") as f:
        res = json.load(f)
    fig, axes = plt.subplots(3, 8, figsize=(10.4, 4.2), constrained_layout=True)
    for r, p in enumerate(res["pairs"]):
        i, j = p["pair"]
        data = np.load(LOG_DIR + f"/q4_pair_{i}_{j}.npz")
        for c in range(8):
            axes[r, c].imshow(data["boundary_images"][c])
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            axes[r, c].set_title(f"{data['boundary_scores'][c, i]:.2f}/{data['boundary_scores'][c, j]:.2f} "
                                 f"{CLASS_NAMES[data['boundary_true'][c]][:2]}"
                                 f"->{CLASS_NAMES[data['boundary_pred'][c]][:2]}", fontsize=6)
        axes[r, 0].set_ylabel(f"{p['names'][0]}\n{p['names'][1]}", fontsize=8)
    fig.suptitle("test images closest to the decision boundary (pairwise score, true->pred)", fontsize=10)
    save(fig, "q4_boundary_grid.png")


def q4_contingency():
    with open(LOG_DIR + "/q4_results.json") as f:
        res = json.load(f)
    k = res["clustering"]["best_k"]
    cont = []
    with open(LOG_DIR + "/q4_contingency.csv") as f:
        f.readline()
        for line in f:
            cont.append([int(v) for v in line.strip().split(",")[1:]])
    cont = np.array(cont)
    fig, ax = plt.subplots(figsize=(6.4, 0.34 * k + 1.0), constrained_layout=True)
    ax.imshow(cont, cmap="Blues")
    ax.set_xticks(range(10), CLASS_NAMES, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(k), [f"c{c}" for c in range(k)], fontsize=8)
    for r in range(k):
        for c in range(10):
            if cont[r, c] > 0:
                ax.text(c, r, str(cont[r, c]), ha="center", va="center", fontsize=6,
                        color="white" if cont[r, c] > cont.max() / 2 else "black")
    ax.set_xlabel("true class")
    ax.set_ylabel("cluster")
    save(fig, "q4_contingency.png")


def main():
    import os
    os.makedirs(FIG_DIR, exist_ok=True)
    q1_curves()
    q1_memorisation()
    q2_shift()
    q3_recon_grid()
    q3_probe_vs_mse()
    q4_sweep()
    q4_sv_grid()
    q4_boundary_grid()
    q4_contingency()


if __name__ == "__main__":
    main()
