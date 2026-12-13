"""Figures driven by the results of morning_imagefamilies2024_mechanics.py."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib import font_manager

FONT = "Microsoft JhengHei" if any(f.name == "Microsoft JhengHei" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
plt.rcParams.update({"font.family": [FONT, "DejaVu Sans"], "font.size": 11, "axes.unicode_minus": False,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white", "axes.facecolor": "white",
                     "savefig.facecolor": "white"})
BLUE, ORANGE, GREEN, PURPLE = "#245d8d", "#b85b20", "#26745e", "#72558b"


def finish(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return Path(path)


def make_figures(result, directory):
    directory = Path(directory)
    paths = {}
    codes = result["learned_codes"]
    c = result["config"]
    from morning_imagefamilies2024_mechanics import sprite

    fig = plt.figure(figsize=(12.4, 6.0), layout="constrained")
    grid = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.65])
    for row, pair in enumerate(codes["pairs"][:2]):
        for col, key in enumerate(["before", "after"]):
            ax = fig.add_subplot(grid[row, col])
            ax.imshow(sprite(pair[key], codes["image_side"]), origin="lower",
                      cmap="Blues", vmin=0, vmax=4, interpolation="nearest")
            xy = pair[key]
            ax.set_title(f"{'前一格' if col == 0 else '後一格'}：({xy[0]:g}, {xy[1]:g})", fontsize=11)
            ax.set_xticks([]); ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(f"配對 {row + 1}", rotation=0, labelpad=24)
    ax = fig.add_subplot(grid[:, 2])
    deltas = np.unique(np.array([p["measured_delta"] for p in codes["pairs"]]), axis=0)
    ax.scatter(deltas[:, 0], deltas[:, 1], color="#c6d2dc", s=220, label="量出的位移")
    for item in codes["codebook"]:
        x, y = item["vector"]
        ax.arrow(0, 0, x, y, length_includes_head=True, head_width=.06 * c["step"],
                 color=BLUE, alpha=.45)
        ax.scatter([x], [y], marker="*", s=160, color=BLUE, zorder=3)
        dx = 7 if x >= 0 else -7
        ax.annotate(f"碼 {item['id']}\n({x:g}, {y:g})", (x, y), xytext=(dx, 7),
                    textcoords="offset points", ha="left" if x >= 0 else "right", fontsize=10)
    bound = max(abs(deltas).max(), 1) * 1.55
    ax.set(xlim=(-bound, bound), ylim=(-bound, bound), xlabel="橫向位移 Δx", ylabel="縱向位移 Δy")
    ax.set_aspect("equal")
    ax.axhline(0, color="#d8dce0", linewidth=.8); ax.axvline(0, color="#d8dce0", linewidth=.8)
    ax.grid(alpha=.15)
    ax.set_title(f"{codes['pair_count']} 組畫面 → {len(codes['codebook'])} 個學得的碼", fontsize=13)
    fig.suptitle("先從畫面量出變化，再用變化學碼本", fontsize=16)
    fig.supxlabel(f"平均平方位移誤差 = {codes['mean_squared_displacement_error']:.6g} 像素²／配對", fontsize=12)
    paths["learned_codes"] = finish(fig, directory / "learned-codes.png")

    rows = len(codes["rollouts"])
    cols = c["rollout_steps"] + 1
    fig, axes = plt.subplots(rows, cols, figsize=(2.25 * cols, 2.45 * rows + .55),
                             squeeze=False, layout="constrained")
    for row, rollout in enumerate(codes["rollouts"]):
        for t, position in enumerate(rollout["positions"]):
            ax = axes[row, t]
            ax.scatter([position[0]], [position[1]], s=160, marker="s", color=BLUE)
            ax.set(xlim=(0, c["image_side"] - 1), ylim=(0, c["image_side"] - 1), aspect="equal")
            ax.set_xticks([0, c["image_side"] - 1]); ax.set_yticks([0, c["image_side"] - 1])
            ax.grid(alpha=.15)
            ax.set_title(f"t={t}\n({position[0]:g}, {position[1]:g})", fontsize=11)
            if t == 0: ax.set_ylabel(f"起點 {row + 1}", fontsize=11)
    v = codes["chosen_vector"]
    fig.suptitle(f"重複選碼 {codes['chosen_code']}：每步加上 ({v[0]:g}, {v[1]:g})", fontsize=16)
    paths["code_rollouts"] = finish(fig, directory / "code-rollouts.png")

    ring = result["ring"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.4), width_ratios=[1, 1.3], layout="constrained")
    names = [("global", "全域固定碼義"), ("context", "奇偶位置交換碼義")]
    for row, (name, title) in enumerate(names):
        table = np.array(ring["directions_by_state_and_code"][name]).T
        ax = axes[row, 0]
        ax.imshow(table, vmin=-1, vmax=1, cmap=ListedColormap(["#eadbcf", "#d6e6f1"]), aspect="auto")
        for j in range(2):
            for state in range(ring["states"]):
                ax.text(state, j, "右 +1" if table[j, state] == 1 else "左 −1",
                        ha="center", va="center", fontsize=10)
        ax.set_xticks(range(ring["states"]), [str(i) for i in range(ring["states"])])
        ax.set_yticks([0, 1], ["碼 0", "碼 1"])
        ax.set_xlabel("目前狀態"); ax.set_title(title)
        positions = ring["repeat_code_zero"][name]["positions"]
        ax = axes[row, 1]
        ax.plot(range(len(positions)), positions, marker="o", color=BLUE if row == 0 else ORANGE)
        ax.set(xlabel="連續選碼 0 的次數", ylabel="狀態編號", ylim=(-.4, ring["states"] - .6))
        ax.set_xticks(range(len(positions))); ax.set_yticks(range(ring["states"]))
        ax.grid(alpha=.2)
        ax.set_title(" → ".join(map(str, positions)), fontsize=12)
    accuracy = 100 * ring["global_reconstruction_accuracy"]
    fig.suptitle(f"兩套方法的 {ring['transition_count']} 個一步重建皆為 {accuracy:g}%；連續操作走出不同路線", fontsize=15)
    paths["context_codes"] = finish(fig, directory / "context-codes.png")

    cases = result["control_metric"]["cases"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    x = np.arange(len(cases))
    for offset, key, label, color in [(-.18, "psnr_inferred_db", "影片推回的動作", BLUE),
                                      (.18, "psnr_random_db", "隨機動作", ORANGE)]:
        bars = axes[0].bar(x + offset, [p[key] for p in cases], width=.34, color=color, label=label)
        axes[0].bar_label(bars, fmt="%.2f", padding=3, fontsize=10)
    axes[0].set_xticks(x, [p["name"].replace("都乘 ", "都乘\n") for p in cases])
    axes[0].set_ylabel("PSNR（dB）"); axes[0].legend(frameon=False, loc="upper right", fontsize=10)
    axes[0].set_ylim(top=max(p["psnr_inferred_db"] for p in cases) + 6)
    axes[0].set_title("兩個絕對分數")
    bars = axes[1].bar(x, [p["delta_psnr_db"] for p in cases], color=GREEN, width=.55)
    axes[1].bar_label(bars, fmt="%.4f", padding=4)
    axes[1].set_xticks(x, [p["name"].replace("都乘 ", "都乘\n") for p in cases])
    axes[1].set_ylabel("ΔPSNR（dB）")
    axes[1].set_ylim(bottom=min(0, min(p["delta_psnr_db"] for p in cases) - 2),
                      top=max(p["delta_psnr_db"] for p in cases) + 2)
    axes[1].set_title("推回動作分數 − 隨機動作分數")
    for ax in axes: ax.grid(axis="y", alpha=.2); ax.set_axisbelow(True)
    fig.suptitle("動作帶來的改善，和影像誤差一起讀", fontsize=16)
    paths["control_psnr"] = finish(fig, directory / "control-psnr.png")

    mask = result["gaia"]["reduced_mask"]
    a = np.array(mask["visible"])
    fig, ax = plt.subplots(figsize=(13, 6.1), layout="constrained")
    ax.imshow(a, vmin=0, vmax=1, cmap=ListedColormap(["#f2f3f4", BLUE]), aspect="auto")
    ax.set_xticks(range(len(mask["labels"])), mask["labels"], rotation=60, ha="right", fontsize=9)
    ax.set_yticks(range(len(mask["target_labels"])), mask["target_labels"], fontsize=10)
    ax.set_xlabel("已出現在序列中的條件與影像碼（藍色可讀）")
    ax.set_ylabel("這一列要預測的影像碼")
    size = c["mask_text"] + c["mask_images"] + c["mask_actions"]
    for boundary in range(1, c["mask_frames"]):
        ax.axvline(boundary * size - .5, color=ORANGE, linewidth=1.5)
        ax.axhline(boundary * c["mask_images"] - .5, color=ORANGE, linewidth=1.5)
    for label, kind in zip(ax.get_xticklabels(), mask["types"]):
        label.set_color({"text": PURPLE, "image": BLUE, "action": ORANGE}[kind])
    ax.set_title("每個時間點依序放文字 c、影像 z、動作 a；動作在後續影格生效", pad=12, fontsize=15)
    paths["gaia_causal_mask"] = finish(fig, directory / "gaia-causal-mask.png")

    stages = result["clock"]["stages"]
    fig, axes = plt.subplots(3, 1, figsize=(12, 5.5), layout="constrained")
    zoom_end = min(stages[0]["endpoint_span_seconds"], 2 / c["gaia_fps"])
    for row, (ax, stage) in enumerate(zip(axes, stages)):
        visible = [t for t in stage["times"] if t <= zoom_end + 1e-12]
        ax.plot(visible, np.zeros(len(visible)), "o-", color=[BLUE, GREEN, ORANGE][row], markersize=8)
        for i, t in enumerate(visible):
            ax.annotate(f"{t:.2f}", (t, 0), xytext=(0, 10), textcoords="offset points",
                        ha="center", fontsize=10)
        ax.set(ylim=(-.25, .4), xlim=(-.02, zoom_end + .02), yticks=[])
        ax.set_xticks([])
        ax.set_ylabel(f"{stage['frames']} 格\n{stage['fps']:g} fps", rotation=0, ha="right", va="center", labelpad=15)
        for spine in ax.spines.values(): spine.set_visible(False)
    span = stages[0]["endpoint_span_seconds"]
    fig.suptitle(f"首尾時刻都保留：{stages[0]['frames']} → {stages[1]['frames']} → {stages[2]['frames']} 格，跨度都是 {span:g} 秒", fontsize=15)
    fig.supxlabel(f"橫軸：秒；放大前 {zoom_end:g} 秒。每次只在相鄰兩格之間插入新格。", fontsize=12)
    paths["gaia_frame_clock"] = finish(fig, directory / "gaia-frame-clock.png")
    return paths
