from common import setup, train_classifier, count_params, save_result
from models import MLPDense, MLPBig, MLPLocal, SimpleCNN


def main():
    x_tr, y_tr, x_va, y_va, _, _ = setup()
    results = {}
    for name, model in [("mlp_dense", MLPDense()), ("mlp_big", MLPBig()),
                        ("mlp_local", MLPLocal()), ("cnn", SimpleCNN())]:
        params = count_params(model)
        print(f"\n=== {name}: {params:,} parameters, timing 1 epoch ===")
        history = train_classifier(model, x_tr, y_tr, x_va, y_va, epochs=1,
                                   log_name="bench_" + name)
        results[name] = {"params": params, "epoch_seconds": history[0]["seconds"],
                         "val_acc_epoch1": history[0]["val_acc"]}
    save_result("bench_times", results)
    for name, r in results.items():
        print(f"{name:10s} params {r['params']:>9,}  {r['epoch_seconds']:>6.1f}s/epoch  "
              f"val_acc {r['val_acc_epoch1']:.4f}")


if __name__ == "__main__":
    main()
