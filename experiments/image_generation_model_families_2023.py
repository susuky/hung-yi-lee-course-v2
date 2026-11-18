"""2023 圖像生成家族：可以逐項手算的小實驗。
執行：python experiments/image_generation_model_families_2023.py
依賴 NumPy、Matplotlib；固定數值例子與圖，未訓練大型影像模型。
"""
from pathlib import Path
from math import log, pi, sqrt, exp
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/image-generation-model-families-2023"
FIG = ROOT / "assets/experiments/image-generation-model-families-2023"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    "font.family": "Microsoft JhengHei", "axes.unicode_minus": False,
    "font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "#faf9f5", "axes.facecolor": "#faf9f5",
    "savefig.facecolor": "#faf9f5", "figure.dpi": 140,
})
BLUE, ORANGE, GREEN = "#246a85", "#b85d2b", "#49714e"

def joint_examples():
    states = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    truth = np.array([.5, 0, 0, .5])
    independent = np.full(4, .25)
    shared = truth.copy()
    marginal_first = float(truth[states[:, 0] == 1].sum())
    p_second_given_first = {"0": [1., 0.], "1": [0., 1.]}
    optimal_d = truth / (truth + independent)
    bayes_accuracy = .5 * np.maximum(truth, independent).sum()
    expected_mse = {}
    for name, prediction in [("constant_gray", np.array([.5, .5])),
                             ("constant_black", np.array([0., 0.]))]:
        expected_mse[name] = float((truth * ((states - prediction)**2).mean(1)).sum())
    expected_mse["independent_valid_sample"] = float(
        sum(truth[i] * truth[j] * np.mean((states[i] - states[j])**2)
            for i in range(4) for j in range(4)))
    return {
        "states": states.tolist(), "truth": truth.tolist(),
        "independent_pixels": independent.tolist(), "shared_latent": shared.tolist(),
        "first_pixel_p_one": marginal_first, "p_second_given_first": p_second_given_first,
        "valid_probability_independent": .5,
        "eight_equal_bits_valid_probability": 2**(1-8),
        "optimal_discriminator": optimal_d.tolist(),
        "optimal_accuracy_equal_prior": float(bayes_accuracy),
        "constant_half_discriminator_accuracy_equal_prior": .5,
        "expected_per_pixel_mse": expected_mse,
    }

def vae_example(mu=.8, std=.5):
    eps = np.array([-1., 0., 1.])
    return {
        "mu": mu, "std": std, "variance": std**2, "epsilon": eps.tolist(),
        "z": (mu + std * eps).tolist(),
        "kl_to_standard_normal": .5*(mu**2 + std**2 - 1 - log(std**2)),
    }

def flow_forward(z):
    z = np.asarray(z, dtype=float)
    return np.stack([z[..., 0], 2*z[..., 0] + .5*z[..., 1]], axis=-1)

def flow_inverse(x):
    x = np.asarray(x, dtype=float)
    return np.stack([x[..., 0], 2*x[..., 1] - 4*x[..., 0]], axis=-1)

def flow_example():
    z = np.array([1., 0.])
    x = flow_forward(z)
    J = np.array([[1., 0.], [2., .5]])
    pz = exp(-.5*float(z@z))/(2*pi)
    return {
        "z": z.tolist(), "x": x.tolist(), "inverse_x": flow_inverse(x).tolist(),
        "J_G": J.tolist(), "det_J_G": float(np.linalg.det(J)),
        "J_transpose_J": (J.T@J).tolist(),
        "covariance_x": (J@J.T).tolist(),
        "density_z": pz, "density_x": pz/abs(np.linalg.det(J)),
        "log_density_x": log(pz)-log(abs(np.linalg.det(J))),
    }

def diffusion_example(x0=.8, abar=.64, eps=.5, eps_hat=.4):
    signal, noise = sqrt(abar), sqrt(1-abar)
    xt = signal*x0 + noise*eps
    return {
        "x0": x0, "abar": abar, "epsilon": eps,
        "signal_coefficient": signal, "noise_coefficient": noise,
        "xt": xt, "oracle_x0": (xt-noise*eps)/signal,
        "predicted_epsilon": eps_hat,
        "predicted_x0": (xt-noise*eps_hat)/signal,
        "x0_error": -noise/signal*(eps_hat-eps),
        "noise_mse": (eps_hat-eps)**2,
    }

def codec_example():
    x = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    z = x.mean(1)
    reconstruction = np.repeat(z[:, None], 2, axis=1)
    return {"images": x.tolist(), "latent": z.tolist(),
            "reconstruction": reconstruction.tolist(),
            "per_image_mse": ((reconstruction-x)**2).mean(1).tolist()}

def plot_joint(data):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True)
    labels = ["00", "01", "10", "11"]
    for ax, vals, title, color in zip(
        axes, [data["truth"], data["independent_pixels"], data["shared_latent"]],
        ["資料：整張全黑或全白", "兩格各抽各的", "同一個 z 決定兩格"],
        [BLUE, ORANGE, GREEN]):
        bars = ax.bar(labels, vals, color=color, width=.6)
        ax.set_ylim(0, .62)
        ax.set_title(title, fontsize=13)
        ax.set_xlabel("完整圖樣")
        for b, v in zip(bars, vals):
            ax.text(b.get_x()+b.get_width()/2, v+.018, f"{v:.2f}", ha="center")
    axes[0].set_ylabel("圖樣機率")
    fig.suptitle("每一格都各半黑白，整張圖的分布卻不同", fontsize=16)
    fig.tight_layout()
    fig.savefig(FIG/"01-joint-distribution.png")
    plt.close(fig)

def plot_mse():
    m = np.linspace(0, 1, 201)
    loss = .5*m**2 + .5*(1-m)**2
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.plot(m, loss, color=BLUE, linewidth=3,
            label="每次輸出同一張 (m, m)")
    ax.axhline(.5, color=ORANGE, linestyle="--",
               label="各半抽 00 / 11，與答案獨立配對")
    ax.scatter([.5], [.25], color=GREEN, s=80, zorder=4)
    ax.annotate("灰色平均：MSE = 0.25", (.5, .25), (.35, .32),
                arrowprops={"arrowstyle": "->", "color": GREEN})
    ax.set(xlabel="輸出亮度 m", ylabel="每像素期望平方誤差", ylim=(.2, .56))
    ax.set_title("用隨機配對的逐像素誤差評分，最低點落在平均圖")
    ax.legend(frameon=False, loc="upper center")
    fig.tight_layout()
    fig.savefig(FIG/"02-pixel-mse.png")
    plt.close(fig)

def plot_flow():
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5))
    grid = np.linspace(-2, 2, 9)
    line = np.linspace(-2, 2, 100)
    for i, ax in enumerate(axes):
        for g in grid:
            for pts in (np.column_stack([line, np.full_like(line, g)]),
                        np.column_stack([np.full_like(line, g), line])):
                out = pts if i == 0 else flow_forward(pts)
                ax.plot(out[:, 0], out[:, 1], color=BLUE, alpha=.55, linewidth=.8)
        square = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], dtype=float)
        transformed = square if i == 0 else flow_forward(square)
        ax.fill(transformed[:, 0], transformed[:, 1], color=ORANGE, alpha=.38)
        pt = np.array([1., 0.]) if i == 0 else flow_forward([1., 0.])
        ax.scatter(*pt, color=ORANGE, s=60, zorder=5)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("z1" if i == 0 else "x1")
        ax.set_ylabel("z2" if i == 0 else "x2")
    axes[0].set_title("z 平面：橘色面積 1")
    axes[1].set_title("x = (z1, 2z1 + 0.5z2)：面積 0.5")
    fig.suptitle("斜切與壓縮仍然可逆；同一份機率擠進一半面積", fontsize=15)
    fig.tight_layout()
    fig.savefig(FIG/"03-flow-geometry.png")
    plt.close(fig)

def plot_codec(data):
    originals = np.asarray(data["images"])
    recon = np.asarray(data["reconstruction"])
    fig, axes = plt.subplots(4, 3, figsize=(8, 6.3))
    for i in range(4):
        for j, image in [(0, originals[i]), (2, recon[i])]:
            axes[i, j].imshow(image[None, :], cmap="gray", vmin=0, vmax=1,
                              extent=[0, 2, 0, 1], interpolation="nearest")
            axes[i, j].axvline(1, color="#999999", linewidth=.6)
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
        axes[i, 1].axis("off")
        axes[i, 1].text(.5, .55, f"z = {data['latent'][i]:.1f}",
                       ha="center", va="center", fontsize=15)
        axes[i, 1].text(.5, .15, f"MSE = {data['per_image_mse'][i]:.2f}",
                       ha="center", fontsize=12)
    for ax, title in zip(axes[0], ["原圖 x", "E：兩格平均", "D：把 z 複製兩次"]):
        ax.set_title(title)
    fig.suptitle("先讓原圖走一次 E → D，就能看到 codec 丟了哪些變化", fontsize=15)
    fig.tight_layout()
    fig.savefig(FIG/"04-codec-reconstruction.png")
    plt.close(fig)

def main():
    joint = joint_examples()
    data = {
        "setting": {"kind": "exact constructed examples", "dtype": "float64",
                    "image_black": 0, "image_white": 1,
                    "mse_reduction": "mean across both pixels, then expectation over examples"},
        "image_counts": {"height": 256, "width": 256, "pixel_positions": 256**2,
                         "rgb_scalar_values": 3*256**2, "colors_per_8bit_rgb_pixel": 256**3,
                         "imagegpt_palette": 512},
        "joint": joint, "vae": vae_example(), "flow": flow_example(),
        "diffusion": diffusion_example(), "codec": codec_example(),
    }
    plot_joint(joint)
    plot_mse()
    plot_flow()
    plot_codec(data["codec"])
    (OUT/"results.json").write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n",
                                    encoding="utf-8")
    print(json.dumps(data, ensure_ascii=False, indent=2))
    print("Figures:", FIG)

if __name__ == "__main__":
    main()
