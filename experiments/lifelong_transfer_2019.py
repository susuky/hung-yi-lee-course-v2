"""2019 Life Long Learning (5/7): an explicit two-task transfer experiment.

The lecture supplies the question. This synthetic regression experiment makes
its consequences measurable. A and B arrive sequentially; test data are used
only for evaluation. The scalar predictor is y_hat = w*x.
"""
from pathlib import Path
import inspect
import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def normalized_error(w, x, y):
    """sum squared prediction errors / sum squared inputs."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return float(np.sum((w * x - y) ** 2) / np.sum(x ** 2))


def step(w, x, y, learning_rate):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    error = normalized_error(w, x, y)
    gradient = float(2 * np.sum(x * (w * x - y)) / np.sum(x ** 2))
    after = float(w - learning_rate * gradient)
    return {"before": float(w), "error": error, "gradient": gradient,
            "after": after, "error_after": normalized_error(after, x, y)}


def fit(w, x, y, learning_rate, steps):
    trace = []
    for index in range(steps):
        row = step(w, x, y, learning_rate)
        row["step"] = index + 1
        trace.append(row)
        w = row["after"]
    return {"weight": float(w), "trace": trace}


def scores(a_weight, b_weight, a_test, b_test):
    # Use a larger-is-better score, q = -normalized prediction error.
    return [-normalized_error(a_weight, *a_test),
            -normalized_error(b_weight, *b_test)]


def transfer_metrics(matrix):
    # matrix includes initialization, after A, and after B.
    return {
        "forward_score_gain": float(matrix[1][1] - matrix[0][1]),
        "backward_score_gain": float(matrix[2][0] - matrix[1][0]),
        "mean_final_score": float(np.mean(matrix[2])),
    }


def run_case(a_train_slope=1.6, a_test_slope=2.0, b_slope=2.0,
             initial_weight=0.0, a_lr=0.5, a_steps=1, b_lr=0.25, b_steps=3,
             a_x=(1.0, 2.0), b_x=(3.0, 4.0)):
    a_x = np.asarray(a_x, dtype=float)
    b_x = np.asarray(b_x, dtype=float)
    a_train = (a_x, a_train_slope * a_x)
    b_train = (b_x, b_slope * b_x)
    # Separate held-out inputs; the clean A rule is never used to update w.
    a_test_x = np.array([1.5, 2.5])
    b_test_x = np.array([3.5, 4.5])
    a_test = (a_test_x, a_test_slope * a_test_x)
    b_test = (b_test_x, b_slope * b_test_x)
    trained_a = fit(initial_weight, *a_train, a_lr, a_steps)
    a_weight = trained_a["weight"]
    fresh_b = fit(initial_weight, *b_train, b_lr, b_steps)
    copied_b = fit(a_weight, *b_train, b_lr, b_steps)
    # copy and shared see identical B batches/updates; only the retained A state differs.
    baseline = scores(initial_weight, initial_weight, a_test, b_test)
    strategies = {}
    for name in ("independent", "copy_then_keep", "shared"):
        b_start = initial_weight if name == "independent" else a_weight
        trained_b = fresh_b if name == "independent" else copied_b
        a_final = trained_b["weight"] if name == "shared" else a_weight
        matrix = [
            baseline,
            scores(a_weight, b_start, a_test, b_test),
            scores(a_final, trained_b["weight"], a_test, b_test),
        ]
        b_weights = [b_start] + [row["after"] for row in trained_b["trace"]]
        a_weights = b_weights if name == "shared" else [a_weight] * len(b_weights)
        strategies[name] = {
            "a_final_weight": a_final, "b_final_weight": trained_b["weight"],
            "stored_scalar_weights": 1 if name == "shared" else 2,
            "score_matrix": matrix, "metrics": transfer_metrics(matrix),
            "b_trace": trained_b["trace"],
            "a_errors_during_b": [normalized_error(w, *a_test) for w in a_weights],
            "b_errors_during_b": [normalized_error(w, *b_test) for w in b_weights],
        }
    return {
        "parameters": {
            "a_train_slope": a_train_slope, "a_test_slope": a_test_slope,
            "b_slope": b_slope, "initial_weight": initial_weight,
            "a_lr": a_lr, "a_steps": a_steps, "b_lr": b_lr, "b_steps": b_steps,
            "a_x": a_x.tolist(), "b_x": b_x.tolist(),
        },
        "data": {
            "a_train_x": a_x.tolist(), "a_train_y": a_train[1].tolist(),
            "b_train_x": b_x.tolist(), "b_train_y": b_train[1].tolist(),
            "a_test_x": a_test_x.tolist(), "a_test_y": a_test[1].tolist(),
            "b_test_x": b_test_x.tolist(), "b_test_y": b_test[1].tolist(),
        },
        "a_training": trained_a, "strategies": strategies,
    }


def memory_budget(task_count=1000, trunk_parameters=1152, head_parameters=66,
                  bytes_per_parameter=4):
    per_model = trunk_parameters + head_parameters
    independent = task_count * per_model
    shared_heads = trunk_parameters + task_count * head_parameters
    return {
        "task_count": task_count,
        "single_model_parameters": per_model,
        "single_model_bytes": per_model * bytes_per_parameter,
        "independent_parameters": independent,
        "independent_bytes": independent * bytes_per_parameter,
        "independent_mib": independent * bytes_per_parameter / 2 ** 20,
        "shared_trunk_heads_parameters": shared_heads,
        "shared_trunk_heads_bytes": shared_heads * bytes_per_parameter,
        "shared_trunk_heads_mib": shared_heads * bytes_per_parameter / 2 ** 20,
        "parameter_ratio": independent / shared_heads,
        "scope": "inference weights; trunk reused once; one selected head per task",
    }


def plot_curves(case, title):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), constrained_layout=True)
    names = [
        ("independent", "Separate / fresh B", "#64748b", "--"),
        ("copy_then_keep", "Copy A to B / keep A", "#2563eb", "-."),
        ("shared", "Shared parameter", "#d97706", "-"),
    ]
    for ax, key, heading in zip(
        axes, ("a_errors_during_b", "b_errors_during_b"), ("Old task A", "New task B")
    ):
        for name, label, color, line in names:
            values = case["strategies"][name][key]
            ax.plot(range(len(values)), values, marker="o", color=color,
                    linestyle=line, label=label, linewidth=2, alpha=0.9)
        ax.set_title(heading)
        ax.set_xlabel("B updates (0 = before B training)")
        ax.set_ylabel("Normalized test error")
        ax.set_xticks(range(case["parameters"]["b_steps"] + 1))
        ax.grid(alpha=0.2)
        ax.set_ylim(bottom=0)
    # The overlaps are exact: A stays fixed for both separated strategies;
    # copied B and shared B receive identical B updates.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle(title)
    return fig


def make_notebook(path, project_root):
    import nbformat
    from nbclient import NotebookClient
    nb = nbformat.v4.new_notebook()
    cells = []
    def md(s): cells.append(nbformat.v4.new_markdown_cell(s))
    def code(s): cells.append(nbformat.v4.new_code_cell(s))
    md("# 學完 B，A 會更好嗎？\n\n"
       "配合 2019 Life Long Learning (5/7)。這裡的二任務回歸資料、數字和程式是講義自訂實算。"
       "每格的函式與參數都在本 Notebook，從資料、梯度更新到逐階段測試可以直接改。\n\n"
       "A 的訓練標籤刻意偏低：y=1.6x；乾淨測試規則是 y=2x。B 在另一段 x 範圍觀察 y=2x。"
       "測試資料只用來算分數。")
    code("import json\nimport numpy as np\nimport matplotlib.pyplot as plt\n"
         "def show(value):\n    print(json.dumps(value, ensure_ascii=False, indent=2))\n")
    md("## 1. 算誤差與梯度\n\n"
       "使用 sum((wx-y)^2)/sum(x^2)。當 y=sx 時，這個值等於 (w-s)^2；"
       "兩個任務的 x 大小不同，仍可用同一單位看參數偏差。")
    code("\n\n".join(inspect.getsource(fn) for fn in (normalized_error, step, fit)) +
         "\nshow(step(0.0, [1,2], [1.6,3.2], learning_rate=0.5))")
    md("## 2. 改這一格的參數\n\n"
       "先保留 b_slope=2。A 更新 1 步；B 的三種策略都更新 3 步。"
       "a_test_slope 是合成測試真值，訓練函式接收的是 a_train_slope。")
    code("parameters = dict(a_train_slope=1.6, a_test_slope=2.0, b_slope=2.0,\n"
         "                  initial_weight=0.0, a_lr=0.5, a_steps=1,\n"
         "                  b_lr=0.25, b_steps=3, a_x=(1.,2.), b_x=(3.,4.))\n"
         "show(parameters)")
    md("## 3. 同樣三步，三種知識通道\n\n"
       "independent：A、B 各從 0 開始。copy_then_keep：把學完 A 的參數複製給 B，保留 A 的原副本。"
       "shared：同一份參數先學 A，再學 B。\n\n"
       "矩陣三列依序是初始化、A 結束、B 結束；兩欄是 A、B。分數 q=−正規化測試誤差，越大越好。"
       "forward_score_gain 是開始學 B 之前的分數差；backward_score_gain 是 B 結束後 A 的分數差。")
    code("\n\n".join(inspect.getsource(fn) for fn in (scores, transfer_metrics, run_case)) +
         "\ncompatible = run_case(**parameters)\nshow(compatible)")
    md("## 4. 從兩條任務曲線讀出變化\n\n"
       "A 圖裡兩種分開保存的線重合；B 圖裡複製與共享的線重合。"
       "對照上格的完整數字，就能看出共享後 A 也獲得了 B 的更新。")
    code(inspect.getsource(plot_curves) +
         "\nfig = plot_curves(compatible, 'Compatible rules: A test and B use slope 2')\n"
         "plt.show()\nplt.close(fig)")
    md("## 5. 只把 B 規則改成 −2\n\n"
       "這次 A 的測試仍要 2x，B 要 −2x。先預測 A→B 的起點是否有利，再執行。"
       "共享模型 y_hat=wx 沒有 task input；要依任務切換規則，可接回講義的任務 head／參數隔離。")
    code("conflict_parameters = dict(parameters, b_slope=-2.0)\n"
         "conflicting = run_case(**conflict_parameters)\nshow(conflicting)\n"
         "fig = plot_curves(conflicting, 'Conflicting rules: A test slope 2, B slope -2')\n"
         "plt.show()\nplt.close(fig)")
    md("## 6. 重新算一千個任務要放多少權重\n\n"
       "既有 2→32→32→2 網路的骨幹有 1,152 個參數，head 有 66 個。"
       "以下只計推論權重；float32 每個參數 4 bytes。共享骨幹的方案依 task 選 head。")
    code(inspect.getsource(memory_budget) + "\nshow(memory_budget(task_count=1000))")
    md("## 7. 換一個起點，再看遷移方向\n\n"
       "把 initial_weight 改成 1.9，A 的偏低標籤會把參數拉回 1.6。"
       "觀察開始 B 之前的分數差，解釋為何它由正轉負。")
    code("near_good_start = run_case(**dict(parameters, initial_weight=1.9))\n"
         "show({name: record['metrics'] for name, record in near_good_start['strategies'].items()})")
    md("## 來源與講義\n\n"
       "- [原片 Life Long Learning (5/7)](https://www.youtube.com/watch?v=W37WANBMUTM)，全片 198.321633 秒。\n"
       "- 2019 官方 Lifelong Learning (v9)，本片第 21–23 頁；相鄰第 24–25 頁給評測矩陣。\n"
       "- [GEM 原文](https://arxiv.org/abs/1706.08840)，第 2 節、PDF 第 2–3 頁的 BWT／FWT 與學習曲線。\n"
       "- 本 Notebook 用回歸分數 q=−正規化誤差套用差值方法；原論文的 R 是分類正確率。\n"
       "- 完整講義：continual-learning-mechanisms。")
    nb.cells = cells
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python", "version": "3"}
    NotebookClient(nb, timeout=120, kernel_name="python3",
                   resources={"metadata": {"path": str(project_root)}}).execute()
    nbformat.write(nb, path)
    return {"cells": len(nb.cells), "code_cells": sum(c.cell_type == "code" for c in nb.cells),
            "execution_counts": [c.execution_count for c in nb.cells if c.cell_type == "code"],
            "errors": sum(o.output_type == "error" for c in nb.cells if c.cell_type == "code" for o in c.outputs)}


def main():
    root = Path(__file__).resolve().parents[1]
    out = root / "experiments/output/lifelong-transfer-2019"
    figs = root / "assets/figures/lifelong-transfer-2019"
    out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    compatible = run_case()
    conflicting = run_case(b_slope=-2.0)
    results = {
        "definition": "Synthetic two-task regression; scores are negative normalized test errors.",
        "compatible": compatible, "conflicting": conflicting,
        "memory_budget": memory_budget(),
        "near_good_start": run_case(initial_weight=1.9),
    }
    for case, name, title in [
        (compatible, "compatible.png", "Compatible rules: A test and B use slope 2"),
        (conflicting, "conflicting.png", "Conflicting rules: A test slope 2, B slope -2"),
    ]:
        fig = plot_curves(case, title)
        fig.savefig(figs / name, dpi=160)
        plt.close(fig)
    notebook = root / "notebooks/lifelong-transfer-2019.ipynb"
    notebook.parent.mkdir(exist_ok=True)
    results["notebook"] = make_notebook(notebook, root)
    (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "compatible": {n: r["metrics"] for n, r in compatible["strategies"].items()},
        "conflicting": {n: r["metrics"] for n, r in conflicting["strategies"].items()},
        "memory_budget": results["memory_budget"], "notebook": results["notebook"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
