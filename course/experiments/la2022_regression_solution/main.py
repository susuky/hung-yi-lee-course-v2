from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lg import Linear_Regression, MSE, read_train_csv, read_test_csv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA = PROJECT_ROOT / "sources/code/la2022-regression-official/data"
OUTPUT = PROJECT_ROOT / "experiments/output/la-regression2022/official-completed"
OUTPUT.mkdir(parents=True, exist_ok=True)

def run_train_test(N, f1, f2):
    X, y = read_train_csv(str(f1), N)
    model = Linear_Regression()
    model.train(X, y)
    train_loss = MSE(model.predict(X), y)
    V, vy = read_test_csv(str(f2), N, "val" in str(f2))
    other_loss = MSE(model.predict(V), vy)
    return train_loss, other_loss

def plot_N_loss():
    values = list(range(1, 31))
    pairs = [run_train_test(N, DATA / "train.csv", DATA / "validation.csv")
             for N in values]
    all_train_losses, all_val_losses = zip(*pairs)
    N = min(zip(values, all_val_losses), key=lambda pair: (pair[1], pair[0]))[0]
    plt.figure(figsize=(8, 4.8))
    plt.plot(values, all_train_losses, label="train")
    plt.plot(values, all_val_losses, label="validation")
    plt.scatter([N], [all_val_losses[N - 1]], color="black", zorder=3)
    plt.xlabel("History length N (hours)")
    plt.ylabel("MSE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT / "result.png", dpi=140)
    plt.close()
    return N

if __name__ == "__main__":
    N = plot_N_loss()
    train_loss, test_loss = run_train_test(N, DATA / "train.csv", DATA / "test.csv")
    (OUTPUT / "ans.txt").write_text(f"{N}\n{test_loss}\n", encoding="utf-8")
    print(f"N={N}, train MSE={train_loss}, test MSE={test_loss}", flush=True)
