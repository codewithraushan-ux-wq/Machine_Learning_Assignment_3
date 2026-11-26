import csv
import itertools
import json
import os
import time

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, confusion_matrix,
                             normalized_mutual_info_score, silhouette_score)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

import common
from common import LOG_DIR, MODEL_DIR, SEED, log_row, save_result, setup
from models import ConvAE
from q3 import encode

CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]


def stratified_subset(y, per_class, rng):
    parts = []
    for c in np.unique(y):
        cls_idx = np.where(y == c)[0]
        parts.append(rng.permutation(cls_idx)[:per_class])
    return np.concatenate(parts)


@torch.no_grad()
def decode(ae, z):
    ae.eval()
    out = []
    for i in range(0, len(z), 1000):
        out.append(ae.dec(torch.from_numpy(z[i:i + 1000]).float()))
    return torch.cat(out)


def denorm_uint8(t, mean, std):
    x = t * std + mean
    x = x.clamp(0, 1).mul(255).byte().numpy()
    return x.transpose(0, 2, 3, 1)


def main():
    x_tr, y_tr, x_va, y_va, x_te, y_te = setup()
    with open(LOG_DIR + "/q3_results.json") as f:
        q3 = json.load(f)
    sel_bn = q3["selected_bottleneck"]
    ae = ConvAE(sel_bn)
    ae.load_state_dict(torch.load(MODEL_DIR + f"/q3_ae_bn{sel_bn}.pt"))
    print(f"fixed representation: encoder latents of clean AE bn{sel_bn}", flush=True)

    rng = np.random.default_rng(SEED)
    svm_tr_idx = stratified_subset(y_tr, 1000, rng)
    np.savez(LOG_DIR + "/q4_svm_subset.npz", train_idx=svm_tr_idx)
    x_svm, y_svm = x_tr[svm_tr_idx], y_tr[svm_tr_idx]
    print(f"svm train subset: {len(y_svm)} ({[int((y_svm == c).sum()) for c in range(10)]})", flush=True)

    z_svm = encode(ae, x_svm)
    z_va = encode(ae, x_va)
    z_te = encode(ae, x_te)
    scaler = StandardScaler().fit(z_svm)
    z_svm_s, z_va_s, z_te_s = scaler.transform(z_svm), scaler.transform(z_va), scaler.transform(z_te)

    sweep = []
    fitted = {}
    csv_path = os.path.join(LOG_DIR, "q4_svm_sweep.csv")
    done_rows = {}
    if os.path.exists(csv_path):
        with open(csv_path) as f:
            for r in csv.DictReader(f):
                done_rows[(r["kernel"], float(r["C"]))] = {
                    "kernel": r["kernel"], "C": float(r["C"]),
                    "train_acc": float(r["train_acc"]), "val_acc": float(r["val_acc"]),
                    "sv_frac": float(r["sv_frac"]), "fit_seconds": float(r["fit_seconds"])}
    for kernel in ["linear", "poly", "rbf"]:
        for C in [0.01, 0.1, 1.0, 10.0, 100.0]:
            if (kernel, C) in done_rows:
                print(f"skip recorded fit: {kernel} C={C}", flush=True)
                sweep.append(done_rows[(kernel, C)])
                continue
            if kernel == "linear":
                # libsvm SVC scales badly at C >= 10 here; liblinear fits the
                # same hinge objective in seconds. Documented in the report.
                clf = LinearSVC(C=C, max_iter=50000)
            else:
                clf = SVC(kernel=kernel, C=C)
            t0 = time.time()
            clf.fit(z_svm_s, y_svm)
            dt = round(time.time() - t0, 1)
            if hasattr(clf, "support_"):
                sv_frac = len(clf.support_) / len(y_svm)
            else:
                dv = clf.decision_function(z_svm_s)
                sv_frac = float((np.abs(dv) < 1).mean())
            row = {"kernel": kernel, "C": C,
                   "train_acc": round(float(clf.score(z_svm_s, y_svm)), 4),
                   "val_acc": round(float(clf.score(z_va_s, y_va)), 4),
                   "sv_frac": round(sv_frac, 4),
                   "fit_seconds": dt}
            sweep.append(row)
            fitted[(kernel, C)] = clf
            log_row(csv_path, row)
            print(row, flush=True)

    best = max(sweep, key=lambda r: (r["val_acc"], -r["sv_frac"]))
    print(f"\nselected: kernel {best['kernel']} C {best['C']} (val {best['val_acc']})", flush=True)
    if (best["kernel"], best["C"]) in fitted:
        sel_clf = fitted[(best["kernel"], best["C"])]
    else:
        sel_clf = SVC(kernel=best["kernel"], C=best["C"]).fit(z_svm_s, y_svm)
    test_acc = round(float(sel_clf.score(z_te_s, y_te)), 4)
    preds = sel_clf.predict(z_te_s)
    cm = confusion_matrix(y_te, preds)
    print(f"test accuracy: {test_acc}", flush=True)

    pair_list = list(itertools.combinations(range(10), 2))
    pair_stats = []
    for i in range(10):
        for j in range(i + 1, 10):
            err = int(cm[i, j] + cm[j, i])
            pair_stats.append((err, i, j))
    pair_stats.sort(reverse=True)
    top_pairs = [(i, j) for err, i, j in pair_stats[:3]]
    print(f"difficult pairs: {top_pairs}", flush=True)

    dec_all = sel_clf.decision_function(z_te_s)
    np.savez(LOG_DIR + "/q4_confusion.npz", cm=cm)
    for (i, j) in top_pairs:
        pidx = pair_list.index((i, j))
        sub = np.where(np.isin(y_te, [i, j]))[0]
        # decision_function_shape='ovr': per-class scores; pair margin = gap between them
        pair_margin = np.abs(dec_all[sub, i] - dec_all[sub, j])
        order = sub[np.argsort(pair_margin)[:8]]
        sv = sel_clf.support_
        sv_pair = sv[np.isin(y_svm[sv], [i, j])][:12]
        sv_imgs = denorm_uint8(decode(ae, z_svm[sv_pair]), common.MEAN, common.STD)
        bd_imgs = x_te[order]
        np.savez(LOG_DIR + f"/q4_pair_{i}_{j}.npz",
                 sv_images=sv_imgs, sv_labels=y_svm[sv_pair],
                 boundary_images=bd_imgs, boundary_scores=dec_all[order],
                 boundary_true=y_te[order], boundary_pred=preds[order])
        pair_acc = round(float((cm[i, i] + cm[j, j]) / (cm[i].sum() + cm[j].sum())), 4)
        print(f"pair ({i},{j}) {CLASS_NAMES[i]}/{CLASS_NAMES[j]}: "
              f"{int(cm[i, j] + cm[j, i])} test errors, pair accuracy {pair_acc}", flush=True)

    ks = [10, 15, 20, 25, 30]
    sil = {}
    km_models = {}
    for k in ks:
        km = KMeans(n_clusters=k, random_state=SEED, n_init=10)
        km.fit(z_svm_s)
        s = float(silhouette_score(z_va_s, km.predict(z_va_s)))
        sil[k] = round(s, 4)
        km_models[k] = km
        print(f"kmeans k={k}: val silhouette {s:.4f}", flush=True)
    best_k = max(sil, key=lambda k: sil[k])
    km = km_models[best_k]
    test_clusters = km.predict(z_te_s)
    ari = round(float(adjusted_rand_score(y_te, test_clusters)), 4)
    nmi = round(float(normalized_mutual_info_score(y_te, test_clusters)), 4)
    cont = np.zeros((best_k, 10), dtype=int)
    for c, lab in zip(test_clusters, y_te):
        cont[c, lab] += 1
    row_ind, col_ind = linear_sum_assignment(-cont)
    hung_acc = round(float(cont[row_ind, col_ind].sum() / len(y_te)), 4)
    with open(LOG_DIR + "/q4_contingency.csv", "w") as f:
        f.write("cluster," + ",".join(CLASS_NAMES) + "\n")
        for c in range(best_k):
            f.write(str(c) + "," + ",".join(str(v) for v in cont[c]) + "\n")
    print(f"clustering k={best_k}: ARI {ari} NMI {nmi} hungarian {hung_acc}", flush=True)

    per_cluster = []
    for c in range(best_k):
        counts = cont[c]
        top = np.argsort(-counts)[:2]
        per_cluster.append({"cluster": int(c),
                            "top": [[CLASS_NAMES[t], int(counts[t])] for t in top],
                            "total": int(counts.sum()),
                            "purity": round(float(counts.max() / counts.sum()), 4)})
    per_class_split = []
    for c in range(10):
        col = cont[:, c]
        per_class_split.append({"class": CLASS_NAMES[c],
                                "max_cluster_frac": round(float(col.max() / col.sum()), 4),
                                "n_clusters_over_15pct": int((col / col.sum() > 0.15).sum())})

    pair_details = []
    for (i, j) in top_pairs:
        pidx = pair_list.index((i, j))
        pair_acc = round(float((cm[i, i] + cm[j, j]) / (cm[i].sum() + cm[j].sum())), 4)
        pair_details.append({"pair": [i, j], "names": [CLASS_NAMES[i], CLASS_NAMES[j]],
                             "test_errors": int(cm[i, j] + cm[j, i]),
                             "pair_accuracy": pair_acc,
                             "n_support_vectors_pair": int(np.isin(y_svm[sel_clf.support_], [i, j]).sum())})

    results = {"representation": f"ae_bn{sel_bn}_latents",
               "svm_subset_size": int(len(y_svm)),
               "sweep": sweep,
               "selected": {"kernel": best["kernel"], "C": best["C"], "val_acc": best["val_acc"]},
               "test_acc": test_acc,
               "pairs": pair_details,
               "clustering": {"silhouette_by_k": sil, "best_k": best_k, "test_ari": ari,
                              "test_nmi": nmi, "hungarian_acc": hung_acc,
                              "per_cluster": per_cluster, "per_class_split": per_class_split}}
    save_result("q4_results", results)
    print(results, flush=True)


if __name__ == "__main__":
    main()
