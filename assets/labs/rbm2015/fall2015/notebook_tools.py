"""Tables and figures for the three fall-2015 teaching examples.

The numerical model lives in ../fall2015_examples.py. This file presents its
results and saves the same tables used by the two notebooks.
"""
from fractions import Fraction
from html import escape
import importlib.util
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "rbm_fall_original_examples", HERE.parent / "fall2015_examples.py"
)
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)

DEFAULT = {
    "case": "default",
    "F02": {
        "theta": ["3/4", "1/4"],
        "beta": [["3/5", "1/10", "3/10"], ["1/10", "7/10", "1/5"]],
        "words": [0, 1, 0],
    },
    "F03": {
        "W": [[1, 1, -1, -1], [-1, -1, 1, 1]],
        "b": [0, 0],
        "c": [0, 0, 0, 0],
    },
}

CUSTOM = {
    "case": "custom",
    "F02": {
        "theta": ["2/5", "3/5"],
        "beta": [["1/2", "1/3", "1/6"], ["1/5", "2/5", "2/5"]],
        "words": [1, 0, 2, 1],
    },
    "F03": {
        "W": [[0.8, -0.4, 0.7, -0.2], [-0.3, 0.9, -0.6, 0.5]],
        "b": [0.1, -0.2],
        "c": [0.2, 0, -0.1, 0.3],
    },
}


def calculate(config):
    """Keep F01 fixed; pass the displayed F02/F03 parameters to the source core."""
    return {
        "case": config["case"],
        "inputs": config,
        "F01_boundary": core.boundary_example(),
        "F02_topics": core.topic_example(**config["F02"]),
        "F03_missing_rbm": core.rbm_missing_example(**config["F03"]),
    }


def number(value):
    if isinstance(value, dict) and "fraction" in value:
        return f'{value["fraction"]} = {value["value"]:.12g}'
    if isinstance(value, float):
        return f"{value:.12g}"
    return str(value)


def bits(values):
    return "".join(map(str, values))


def table(title, headers, rows):
    head = "".join(f"<th>{escape(str(h))}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(number(v))}</td>" for v in row) + "</tr>"
        for row in rows
    )
    return (
        f"<h3>{escape(title)}</h3><div style='overflow-x:auto'>"
        "<table style='border-collapse:collapse;font-variant-numeric:tabular-nums'>"
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"
    )


def boundary_tables(result):
    d = result["F01_boundary"]
    points = d["points"]
    return [
        table("六個點與兩條分界線的分數", [
            "點", "x", "y", "標記來源", "第一輪類別",
            "x/2", "(x+y)/2",
        ], [[r["id"], r["x"], r["y"],
             "已給標記" if r["role"] == "given" else "第一輪預測",
             r["first_pseudo_label"], r["vertical_score"], r["diagonal_score"]]
            for r in points]),
        table("每個點離分界線多遠", [
            "點", "垂直線功能間隔", "斜線功能間隔",
            "垂直線距離平方", "斜線距離平方", "垂直線距離", "斜線距離",
        ], [[r["id"], r["vertical_functional_margin"],
             r["diagonal_functional_margin"], r["vertical_distance_squared"],
             r["diagonal_distance_squared"], r["vertical_distance"],
             r["diagonal_distance"]] for r in points]),
        table("加入假標記後，最大間隔的幾何改變了", [
            "訓練資料", "w", "b", "||w||", "訓練間隔 1/||w||",
            "六點中最近距離",
        ], [
            ["原有兩點", d["labeled_only_svm"]["w"], 0,
             d["labeled_only_svm"]["norm"], d["labeled_only_svm"]["margin"],
             d["all_point_min_distances"]["vertical"]],
            ["兩點＋四個假標記", d["pseudo_labeled_svm"]["w"], 0,
             d["pseudo_labeled_svm"]["norm"], d["pseudo_labeled_svm"]["margin"],
             d["all_point_min_distances"]["diagonal"]],
        ]),
        table("用兩類凸包的最近點核對最大間隔", [
            "類別", "凸組合", "組合後座標", "兩凸包距離",
        ], [
            ["正類", "8/11 × u3 + 3/11 × u4", [1, 1],
             d["convex_hull_certificate"]["hull_distance"]],
            ["負類", "8/11 × u2 + 3/11 × u1", [-1, -1],
             d["convex_hull_certificate"]["hull_distance"]],
        ]),
    ]


def topic_tables(result):
    d = result["F02_topics"]
    rows = []
    for index, row in enumerate(d["paths"], 1):
        rows.append([
            index, "".join(row["topics"]),
            " × ".join(f["fraction"] for f in row["factors"]),
            row["joint"], row["posterior"],
        ])
    return [
        table("固定的主題比例與詞彙分布", [
            "主題", "theta", "P(gene|主題)", "P(data|主題)", "P(other|主題)",
        ], [[name, d["theta"][k], *d["beta"][k]]
            for k, name in enumerate(["G", "D"])]),
        table("先把每個詞的兩個主題加起來", [
            "詞", "theta_G × beta_G", "theta_D × beta_D", "P(詞)",
        ], [[word,
             str(Fraction(d["theta"][0]["fraction"]) *
                 Fraction(d["beta"][0][j]["fraction"])),
             str(Fraction(d["theta"][1]["fraction"]) *
                 Fraction(d["beta"][1][j]["fraction"])),
             d["word_probabilities"][j]]
            for j, word in enumerate(d["vocabulary"])]),
        table(f'全部 {len(rows)} 條主題路徑', [
            "編號", "主題路徑", "逐詞因子 theta_z × beta_z,w",
            "P(詞序列, 主題路徑)", "P(主題路徑 | 詞序列)",
        ], rows),
        table("把所有路徑加起來，得到句子的機率", [
            "計算方式", "結果",
        ], [
            ["全部 joint 相加", d["likelihood"]],
            ["逐詞邊際機率相乘", d["product_of_word_marginals"]],
            ["全部路徑 posterior 相加",
             str(sum(Fraction(r["posterior"]["fraction"]) for r in d["paths"]))],
        ]),
        table("每個位置的主題後驗", [
            "位置", "觀察到的詞", "P(G|這個詞)", "P(D|這個詞)",
        ], [[i, word, *post]
            for i, (word, post) in enumerate(
                zip(d["observed_words"], d["token_posteriors"]), 1)]),
        table("把位置後驗加起來，得到預期主題詞數", [
            "主題", "預期詞數",
        ], [[name, d["expected_topic_counts"][k]]
            for k, name in enumerate(["G", "D"])]),
    ]


def rbm_tables(result):
    d = result["F03_missing_rbm"]
    joint_rows = []
    for row in d["states"]:
        x, h = row["x"], row["h"]
        visible_bias = math.fsum(c * v for c, v in zip(d["c"], x))
        hidden_bias = math.fsum(b * v for b, v in zip(d["b"], h))
        interaction = math.fsum(
            d["W"][i][j] * h[i] * x[j] for i in range(2) for j in range(4)
        )
        joint_rows.append([
            bits(x), bits(h), visible_bias, hidden_bias, interaction,
            row["score"], row["weight"], row["joint_probability"],
        ])
    marginal_rows = []
    for row in d["visible_marginals"]:
        weights = [r["weight"] for r in d["states"] if r["x"] == row["x"]]
        marginal_rows.append([bits(row["x"]), *weights, row["F"], row["visible_probability"]])
    conditional_rows, group_rows = [], []
    for group in d["partial_input_groups"]:
        for row in group["visible_rows"]:
            conditional_rows.append([
                bits(row["x"]), group["x2"], row["F"], row["visible_probability"],
                row["F"] / d["partial_total_mass"],
            ])
        group_rows.append([
            group["x2"], ", ".join(bits(r["x"]) for r in group["visible_rows"]),
            group["unnormalized_mass"], d["partial_total_mass"],
            group["conditional_probability"],
        ])
    return [
        table("這一版 RBM 的參數", ["參數", "值"], [
            ["W，第 1 列", d["W"][0]], ["W，第 2 列", d["W"][1]],
            ["隱藏偏置 b", d["b"]], ["可見偏置 c", d["c"]],
        ]),
        table("64 個 (x,h)：先算分數，再取 exp", [
            "x1x2x3x4", "h1h2", "cᵀx", "bᵀh", "hᵀWx",
            "s(x,h)", "exp(s)", "P(x,h)",
        ], joint_rows),
        table("16 個 x：把四種 h 的權重相加", [
            "x", "h=00", "h=01", "h=10", "h=11", "F(x)", "P(x)=F/Z",
        ], marginal_rows),
        table("總權重與機率加總", ["量", "值"], [
            ["Z = 全部 64 個 exp(s) 相加", d["Z"]],
            ["sum P(x,h)", math.fsum(r["joint_probability"] for r in d["states"])],
            ["sum P(x)", math.fsum(r["visible_probability"] for r in d["visible_marginals"])],
            ["只保留 x1=1 的權重", d["partial_total_mass"]],
            ["P(x1=1)", d["p_x1_one"]],
        ]),
        table("只知道 x1=1：保留全部八個可見狀態", [
            "x1x2x3x4", "x2 分組", "F(x)", "原本 P(x)",
            "P(x2,x3,x4 | x1=1)",
        ], conditional_rows),
        table("再按 x2 分組，各自加總四個狀態", [
            "x2", "組內可見狀態", "組內權重和", "八個狀態總權重",
            "P(x2 | x1=1)",
        ], group_rows),
        table("觀察條件改變，答案也跟著改變", ["問題", "機率"], [
            ["P(x2=1 | x1=1)", d["p_x2_one_given_x1_one"]],
            ["P(x3=1 | x1=1)", d["p_x3_one_given_x1_one"]],
            ["P(x2=1 | x1=1, x3=0, x4=0)",
             d["p_x2_one_given_x1_one_x3_zero_x4_zero"]],
        ]),
        table("同一個 x=1100，兩種隱藏解釋的權重", [
            "x", "h", "s(x,h)", "exp(s)", "P(x,h)",
        ], [[bits(r["x"]), bits(r["h"]), r["score"], r["weight"],
             r["joint_probability"]] for r in [d["fall_high"], d["fall_low"]]]),
        table("兩種解釋的比值", ["量", "值"], [
            ["exp(s(1100,10)) / exp(s(1100,01))", d["fall_joint_probability_ratio"]],
        ]),
    ]


TABLE_FUNCTIONS = {
    "F01": boundary_tables, "F02": topic_tables, "F03": rbm_tables,
}


def make_plots(result, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 120})
    blue, red, green, purple = "#2166ac", "#b2182b", "#15845c", "#7450a2"
    paths = {}

    # F01: the shaded band always uses the nearest of all six points.
    d = result["F01_boundary"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), layout="constrained")
    limits = np.linspace(-3.9, 3.9, 300)
    for ax, mode in zip(axes, ["vertical", "diagonal"]):
        if mode == "vertical":
            ax.axvspan(-0.25, 0.25, color="#cbd5df", alpha=0.6)
            ax.axvline(0, color="#222222", lw=2)
            ax.axvline(-0.25, color="#64748b", ls="--", lw=1)
            ax.axvline(0.25, color="#64748b", ls="--", lw=1)
            ax.set_title("Fit the two labeled points\nnearest of all six = 0.25", pad=10)
        else:
            ax.fill_between(limits, -limits - 2, -limits + 2, color="#cbd5df", alpha=0.6)
            ax.plot(limits, -limits, color="#222222", lw=2)
            ax.plot(limits, -limits - 2, color="#64748b", ls="--", lw=1)
            ax.plot(limits, -limits + 2, color="#64748b", ls="--", lw=1)
            ax.set_title("Fit all six with pseudo-labels\nnearest of all six = sqrt(2)", pad=10)
        for row in d["points"]:
            given = row["role"] == "given"
            color = blue if row["first_pseudo_label"] == -1 else red
            x, y = row["x"]["value"], row["y"]["value"]
            ax.scatter(x, y, marker="*" if given else "o",
                       s=210 if given else 90, color=color,
                       edgecolor="white", linewidth=0.8, zorder=5)
            label = row["id"].replace("-label", "")
            offset = (-7, -19) if row["id"] in ["u2", "u4"] else (7, 9)
            ax.annotate(label, (x, y), xytext=offset, textcoords="offset points", fontsize=10)
        ax.set(xlim=(-3.9, 3.9), ylim=(-3.0, 3.0), xlabel="x", ylabel="y")
        ax.set_aspect("equal")
        ax.grid(alpha=0.18)
    fig.suptitle("F01 | Same predicted labels, different maximum-margin geometry", fontsize=15)
    paths["F01"] = directory / "boundary.png"
    fig.savefig(paths["F01"], dpi=150)
    plt.close(fig)

    # F02: preserve the enumeration order in both bars.
    d = result["F02_topics"]
    labels = ["".join(r["topics"]) for r in d["paths"]]
    positions = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(12, max(4.7, len(labels) * 0.35 + 1.4)),
                             sharey=True, layout="constrained")
    for ax, key, title, color in zip(
        axes, ["joint", "posterior"], ["Joint probability P(words, z)", "Posterior P(z | words)"], [blue, green]
    ):
        values = [r[key]["value"] for r in d["paths"]]
        ax.barh(positions, values, color=color, height=0.68)
        ax.set_yticks(positions, labels)
        ax.set_xlabel(title)
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
        ax.set_xlim(0, max(values) * 1.3)
        for y, value in zip(positions, values):
            ax.text(value + max(values) * 0.025, y, f"{value:.5g}",
                    va="center", fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_ylabel("Topic path (G or D at each position)")
    fig.suptitle(
        "F02 | " + " / ".join(d["observed_words"])
        + f' | P(words) = {d["likelihood"]["value"]:.8g}', fontsize=14
    )
    paths["F02"] = directory / "topic-paths.png"
    fig.savefig(paths["F02"], dpi=150)
    plt.close(fig)

    d = result["F03_missing_rbm"]
    fig = plt.figure(figsize=(12, 8.3), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[2, 1])
    ax1, ax2, ax3 = fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    rows = d["visible_marginals"]
    ax1.bar([bits(r["x"]) for r in rows], [r["visible_probability"] for r in rows],
            color=[blue if r["x"][0] == 0 else green for r in rows])
    ax1.set_title("All 16 visible states")
    ax1.set(xlabel="x1 x2 x3 x4", ylabel="P(x)")
    known = sorted([r for g in d["partial_input_groups"] for r in g["visible_rows"]], key=lambda r: r["x"])
    colors = [green if r["x"][1] == 0 else purple for r in known]
    ax2.bar([bits(r["x"][1:]) for r in known],
            [r["F"] / d["partial_total_mass"] for r in known], color=colors)
    ax2.set_title("Observe x1=1; keep all 8 possibilities")
    ax2.set(xlabel="x2 x3 x4", ylabel="P(x2,x3,x4 | x1=1)")
    probabilities = [g["conditional_probability"] for g in d["partial_input_groups"]]
    bars = ax3.bar(["x2=0", "x2=1"], probabilities, color=[green, purple])
    ax3.bar_label(bars, labels=[f"{p:.6f}" for p in probabilities], padding=5, fontsize=10)
    ax3.set(ylim=(0, max(probabilities) * 1.2), ylabel="P(x2 | x1=1)")
    ax3.set_title("Sum four states per group")
    for ax in [ax1, ax2, ax3]:
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
    fig.suptitle(f'F03 | Enumerate, sum, then condition | Z = {d["Z"]:.8g}', fontsize=15)
    paths["F03"] = directory / "visible-and-partial.png"
    fig.savefig(paths["F03"], dpi=150)
    plt.close(fig)
    return paths


def write_case(config, output_dir=None):
    result = calculate(config)
    output = Path(output_dir) if output_dir else HERE / "results" / config["case"]
    output.mkdir(parents=True, exist_ok=True)
    (output / "inputs.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    plots = make_plots(result, output)
    sections = []
    for key, function in TABLE_FUNCTIONS.items():
        sections.append(f"<section><h2>{key}</h2>")
        sections.extend(function(result))
        sections.append(f'<figure><img src="{plots[key].name}" alt="{key} calculation plot" style="max-width:100%"></figure></section>')
    html = (
        "<!doctype html><html lang='zh-Hant'><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        "<title>2015 秋季 RBM：三個完整算例</title>"
        "<style>body{font:16px/1.65 system-ui,sans-serif;max-width:1200px;margin:36px auto;padding:0 20px}"
        "td,th{padding:6px 9px;border:1px solid #d9dfe5;text-align:right}th{background:#eef2f5}"
        "td:first-child,th:first-child{text-align:left}h2{margin-top:2.5em}figure{margin:28px 0}</style>"
        f"<h1>2015 秋季 RBM：{escape(config['case'])} 三個完整算例</h1>"
        "<p>F01 的六點固定；F02 完整列出每條主題路徑；F03 從 64 個 joint 算到缺值條件機率。"
        "精確分數保留在表格中，浮點數顯示 12 位有效數字。</p>"
        + "\n".join(sections) + "</html>"
    )
    (output / "tables-and-plots.html").write_text(html, encoding="utf-8")
    return result, plots, output


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = json.loads(args.input.read_text(encoding="utf-8"))
    result, plots, output = write_case(config, args.output)
    print(json.dumps({
        "case": config["case"], "output": str(output),
        "topic_paths": len(result["F02_topics"]["paths"]),
        "joint_states": len(result["F03_missing_rbm"]["states"]),
        "visible_states": len(result["F03_missing_rbm"]["visible_marginals"]),
        "plots": {k: str(v) for k, v in plots.items()},
    }, ensure_ascii=False))
