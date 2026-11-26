import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import common
from common import (LOG_DIR, MODEL_DIR, SEED, batches, count_params,
                    log_row, save_result, setup, to_tensor)
from models import ConvAE, SimpleCNN

SIGMA = 0.5
EPOCHS = 20


def train_ae(model, x_tr, x_va, epochs, lr=1e-3, log_name=None, sigma=0.0,
             seed=SEED, ckpt_name=None):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    g = torch.Generator().manual_seed(seed)
    x_va_t = to_tensor(x_va)
    if sigma > 0:
        x_va_in = x_va_t + sigma * torch.randn(x_va_t.shape, generator=g)
    else:
        x_va_in = x_va_t
    log_path = os.path.join(LOG_DIR, log_name + ".csv") if log_name else None
    ckpt_path = os.path.join(MODEL_DIR, ckpt_name + "_ckpt.pt") if ckpt_name else None
    start_epoch = 1
    if ckpt_path and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_epoch = ck["epoch"] + 1
        print(f"resumed from epoch checkpoint {ck['epoch']}/{epochs}", flush=True)
    history = []
    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        model.train()
        run_loss, run_n = 0.0, 0
        for xb_raw, _ in batches(x_tr, np.zeros(len(x_tr)), 128, True, rng):
            xb = to_tensor(xb_raw)
            if sigma > 0:
                inp = xb + sigma * torch.randn(xb.shape, generator=g)
            else:
                inp = xb
            opt.zero_grad()
            loss = mse_loss_fn(model(inp), xb)
            loss.backward()
            opt.step()
            run_loss += loss.item() * len(xb)
            run_n += len(xb)
        model.eval()
        ssum, scount = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(x_va_in), 1000):
                out = model(x_va_in[i:i + 1000])
                diff = out - x_va_t[i:i + 1000]
                ssum += float((diff * diff).sum())
                scount += diff.numel()
        val_mse = ssum / scount
        row = {"epoch": epoch,
               "train_mse": round(run_loss / run_n, 5),
               "val_mse": round(val_mse, 5),
               "seconds": round(time.time() - t0, 1)}
        print(f"epoch {epoch:3d}  train_mse {row['train_mse']:.5f}  val_mse {row['val_mse']:.5f}  "
              f"{row['seconds']}s", flush=True)
        if log_path:
            log_row(log_path, row)
        history.append(row)
        if ckpt_path:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "epoch": epoch}, ckpt_path)
    if ckpt_path and os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    return history


def mse_loss_fn(pred, target):
    diff = pred - target
    return (diff * diff).mean()


@torch.no_grad()
def encode(model, x, batch_size=1000):
    model.eval()
    zs = []
    for i in range(0, len(x), batch_size):
        zs.append(model.enc(to_tensor(x[i:i + batch_size])).numpy())
    return np.concatenate(zs)


@torch.no_grad()
def eval_tensor(model, x_t, y, batch_size=1000):
    model.eval()
    correct = 0
    for i in range(0, len(x_t), batch_size):
        out = model(x_t[i:i + batch_size])
        correct += (out.argmax(1) == torch.from_numpy(y[i:i + batch_size]).long()).sum().item()
    return round(correct / len(x_t), 4)


@torch.no_grad()
def recon_tensor(model, x_t, batch_size=1000):
    model.eval()
    out = []
    for i in range(0, len(x_t), batch_size):
        out.append(model(x_t[i:i + batch_size]))
    return torch.cat(out)


def denorm_uint8(t):
    x = t * common.STD + common.MEAN
    x = x.clamp(0, 1).mul(255).byte().numpy()
    return x.transpose(0, 2, 3, 1)


def csv_rows(name):
    path = os.path.join(LOG_DIR, name + ".csv")
    if not os.path.exists(path):
        return 0
    with open(path) as f:
        return max(0, sum(1 for _ in f) - 1)


def csv_last_val(name):
    with open(os.path.join(LOG_DIR, name + ".csv")) as f:
        lines = [line for line in f if line.strip()]
    return float(lines[-1].strip().split(",")[2])


def select_bn():
    vals = {bn: csv_last_val(f"q3_ae_bn{bn}") for bn in [16, 64, 256]}
    sel = min(vals, key=vals.get)
    return sel, vals


def phase_ae():
    x_tr, y_tr, x_va, y_va, x_te, y_te = setup()
    os.makedirs(MODEL_DIR, exist_ok=True)
    for bn in [16, 64, 256]:
        name = f"q3_ae_bn{bn}"
        model = ConvAE(bn)
        model_path = os.path.join(MODEL_DIR, name + ".pt")
        csv_path = os.path.join(LOG_DIR, name + ".csv")
        ckpt_path = os.path.join(MODEL_DIR, name + "_ckpt.pt")
        print(f"\n=== {name}: {count_params(model):,} params, {EPOCHS} epochs ===", flush=True)
        if os.path.exists(model_path) and csv_rows(name) >= EPOCHS:
            model.load_state_dict(torch.load(model_path))
            print(f"final model present, val_mse {csv_last_val(name)}", flush=True)
            continue
        if not os.path.exists(ckpt_path) and os.path.exists(csv_path):
            os.remove(csv_path)
        train_ae(model, x_tr, x_va, EPOCHS, log_name=name, ckpt_name=name)
        torch.save(model.state_dict(), model_path)
        print(f"final val_mse {csv_last_val(name)}", flush=True)


def phase_dae():
    x_tr, y_tr, x_va, y_va, x_te, y_te = setup()
    os.makedirs(MODEL_DIR, exist_ok=True)
    sel_bn, vals = select_bn()
    print(f"clean AE val MSE: {vals} -> selected bottleneck {sel_bn}", flush=True)
    dae = ConvAE(sel_bn)
    print(f"\n=== q3_dae: {count_params(dae):,} params, {EPOCHS} epochs, gaussian sigma {SIGMA} ===", flush=True)
    dae_path = os.path.join(MODEL_DIR, "q3_dae.pt")
    csv_path = os.path.join(LOG_DIR, "q3_dae.csv")
    ckpt_path = os.path.join(MODEL_DIR, "q3_dae_ckpt.pt")
    if os.path.exists(dae_path) and csv_rows("q3_dae") >= EPOCHS:
        print("final DAE model present", flush=True)
        return
    if not os.path.exists(ckpt_path) and os.path.exists(csv_path):
        os.remove(csv_path)
    train_ae(dae, x_tr, x_va, EPOCHS, log_name="q3_dae", sigma=SIGMA, ckpt_name="q3_dae")
    torch.save(dae.state_dict(), dae_path)
    print("DAE done", flush=True)


def phase_eval():
    x_tr, y_tr, x_va, y_va, x_te, y_te = setup()
    sel_bn, vals = select_bn()
    print(f"clean AE val MSE: {vals} -> selected bottleneck {sel_bn}", flush=True)
    ae_models = {}
    for bn in [16, 64, 256]:
        m = ConvAE(bn)
        m.load_state_dict(torch.load(os.path.join(MODEL_DIR, f"q3_ae_bn{bn}.pt")))
        ae_models[bn] = m
    sel_ae = ae_models[sel_bn]
    dae = ConvAE(sel_bn)
    dae.load_state_dict(torch.load(os.path.join(MODEL_DIR, "q3_dae.pt")))

    mse_sum, n_el = 0.0, 0
    x_te_t = to_tensor(x_te)
    with torch.no_grad():
        for i in range(0, len(x_te_t), 1000):
            diff = sel_ae(x_te_t[i:i + 1000]) - x_te_t[i:i + 1000]
            mse_sum += float((diff * diff).sum())
            n_el += diff.numel()
    test_mse_sel = mse_sum / n_el
    print(f"test MSE selected clean AE: {test_mse_sel:.5f}", flush=True)

    cnn = SimpleCNN()
    cnn.load_state_dict(torch.load(os.path.join(MODEL_DIR, "q2_cnn_clean.pt")))
    g2 = torch.Generator().manual_seed(SEED + 2)
    x_te_noisy = x_te_t + SIGMA * torch.randn(x_te_t.shape, generator=g2)
    rec_clean = recon_tensor(sel_ae, x_te_noisy)
    rec_dae = recon_tensor(dae, x_te_noisy)
    clf_results = {"clean_test": eval_tensor(cnn, x_te_t, y_te),
                   "corrupted_test": eval_tensor(cnn, x_te_noisy, y_te),
                   "clean_ae_recon": eval_tensor(cnn, rec_clean, y_te),
                   "dae_recon": eval_tensor(cnn, rec_dae, y_te)}
    print("classification comparison:", clf_results, flush=True)
    del rec_clean, rec_dae

    probes = {}
    for tag, enc_model in [("ae_bn16", ae_models[16]), ("ae_bn64", ae_models[64]),
                           ("ae_bn256", ae_models[256]), ("dae", dae)]:
        print(f"\nlinear probe on {tag} latents", flush=True)
        ztr = encode(enc_model, x_tr)
        zva = encode(enc_model, x_va)
        zte = encode(enc_model, x_te)
        probes[tag] = linear_probe(ztr, y_tr, zva, y_va, zte, y_te)
        del ztr, zva, zte
        print(f"  best C {probes[tag]['best_C']}  val {probes[tag]['val_acc']}  test {probes[tag]['test_acc']}", flush=True)

    g3 = torch.Generator().manual_seed(SEED + 2)
    x_noisy8 = x_te_t[:8] + SIGMA * torch.randn((8, 3, 32, 32), generator=g3)
    with torch.no_grad():
        rec_clean8 = recon_tensor(sel_ae, x_noisy8)
        rec_dae8 = recon_tensor(dae, x_noisy8)
    np.savez(LOG_DIR + "/q3_recon_grid.npz",
             orig=denorm_uint8(x_te_t[:8]),
             noisy=denorm_uint8(x_noisy8),
             clean_ae=denorm_uint8(rec_clean8),
             dae=denorm_uint8(rec_dae8))

    results = {"sigma": SIGMA,
               "ae_stats": {str(bn): {"params": count_params(ConvAE(bn)),
                                      "val_mse_final": vals[bn]} for bn in [16, 64, 256]},
               "selected_bottleneck": sel_bn,
               "test_mse_selected": round(test_mse_sel, 5),
               "dae_params": count_params(dae),
               "classification": clf_results,
               "probes": probes}
    save_result("q3_results", results)
    print(results, flush=True)


def linear_probe(ztr, ytr, zva, yva, zte, yte):
    scaler = StandardScaler().fit(ztr)
    ztr_s = scaler.transform(ztr)
    zva_s = scaler.transform(zva)
    zte_s = scaler.transform(zte)
    best = None
    for C in [0.1, 1.0, 10.0]:
        clf = LogisticRegression(C=C, max_iter=300)
        clf.fit(ztr_s, ytr)
        va = float(clf.score(zva_s, yva))
        print(f"    C={C}: val {va:.4f}", flush=True)
        if best is None or va > best[1]:
            best = (C, va, clf)
    te = float(best[2].score(zte_s, yte))
    return {"best_C": best[0], "val_acc": round(best[1], 4), "test_acc": round(te, 4)}


def main():
    phase = sys.argv[1] if len(sys.argv) > 1 else "all"
    if phase == "ae":
        phase_ae()
    elif phase == "dae":
        phase_dae()
    elif phase == "eval":
        phase_eval()
    else:
        phase_ae()
        phase_dae()
        phase_eval()


if __name__ == "__main__":
    main()
