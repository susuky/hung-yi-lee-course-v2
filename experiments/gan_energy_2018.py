"""Small editable examples for the 2018 WGAN / EBGAN lecture."""
from __future__ import annotations

import contextlib
import inspect
import io
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/gan-energy-2018"
FIG = ROOT / "assets/figures/gan-energy-2018"


def lsgan_step(real=2.0, fake=0.5, weight=0.4, bias=0.1,
               lr_d=0.1, lr_g=0.1, fake_target=0.0,
               real_target=1.0, generator_target=1.0):
    """One D step, then one G step; G directly controls one scalar sample."""
    sr, sf = weight * real + bias, weight * fake + bias
    d_before = 0.5 * (sr-real_target)**2 + 0.5 * (sf-fake_target)**2
    dw = (sr-real_target) * real + (sf-fake_target) * fake
    db = (sr-real_target) + (sf-fake_target)
    new_w, new_b = weight-lr_d*dw, bias-lr_d*db
    sr_new, sf_new = new_w*real+new_b, new_w*fake+new_b
    d_after = 0.5*(sr_new-real_target)**2 + 0.5*(sf_new-fake_target)**2
    g_before = 0.5 * (sf_new-generator_target)**2
    dg = (sf_new-generator_target) * new_w
    new_fake = fake-lr_g*dg
    sf_final = new_w*new_fake+new_b
    g_after = 0.5*(sf_final-generator_target)**2
    return {
        "real": real, "fake_before": fake, "fake_after": new_fake,
        "D_score_before": [sr, sf], "D_gradient": [dw, db],
        "D_parameters_before": [weight, bias],
        "D_parameters_after": [new_w, new_b],
        "D_loss_before": d_before, "D_loss_after": d_after,
        "D_score_after": [sr_new, sf_new],
        "G_score_after": sf_final, "G_gradient": dg,
        "G_loss_before": g_before, "G_loss_after": g_after,
    }


def penalty_values(norms=(0.5, 1.0, 1.5, 2.0)):
    """The lecture's unsquared hinge, squared LP, and two-sided squared GP."""
    r = np.asarray(norms, dtype=float)
    return {
        "norm": r.tolist(),
        "lecture_hinge": np.maximum(0.0, r-1).tolist(),
        "squared_LP": np.maximum(0.0, r-1).__pow__(2).tolist(),
        "squared_GP": ((r-1)**2).tolist(),
        "hinge_derivative": np.where(r > 1, 1.0, 0.0).tolist(),
        "LP_derivative": (2*np.maximum(0.0, r-1)).tolist(),
        "GP_derivative": (2*(r-1)).tolist(),
        "hinge_at_one": "This code chooses the zero subgradient at the kink.",
    }


def linear_penalty_optimum(distance=2.0, lam=10.0):
    """Maximize distance*a-lam*penalty(a), for a>=0 and distance>0."""
    if lam > distance:
        hinge = {"case": "unique_maximum", "slope": 1.0, "value": distance}
    elif lam == distance:
        hinge = {"case": "all_slopes_at_least_one", "value": distance}
    else:
        hinge = {"case": "unbounded_above", "tail_slope": distance-lam}
    squared_slope = 1.0 + distance/(2*lam)
    return {
        "distance": distance, "lambda": lam, "unsquared_hinge": hinge,
        "squared_LP_and_GP_slope": squared_slope,
        "squared_LP_and_GP_value":
            distance*squared_slope-lam*(squared_slope-1)**2,
    }


def sampling_locations(seed=18, n=24, noise_std=0.15):
    """An illustrative choice of data points and local Gaussian perturbations."""
    rng = np.random.default_rng(seed)
    real = np.array([[-1.0, 0.0], [1.0, 0.0]])
    fake = np.array([[-0.6, 1.5], [0.8, 1.8]])
    real_idx = rng.integers(0, len(real), n)
    fake_idx = rng.integers(0, len(fake), n)
    alpha = rng.uniform(0, 1, (n, 1))
    interpolated = alpha*real[real_idx] + (1-alpha)*fake[fake_idx]
    local = real[real_idx] + rng.normal(0, noise_std, (n, 2))
    return {
        "seed": seed, "noise_std": noise_std,
        "real": real.tolist(), "fake": fake.tolist(),
        "interpolated": interpolated.tolist(),
        "near_real": local.tolist(),
    }


def transport_pairing(real=(0.0, 10.0), fake=(1.0, 2.0)):
    """Two real and two fake points, each carrying mass 0.5."""
    real, fake = np.asarray(real, dtype=float), np.asarray(fake, dtype=float)
    costs = np.abs(real[:, None]-fake[None, :])
    c0 = float(0.5*(costs[0, 1]+costs[1, 0]))
    ct = float(costs[0, 0]-costs[0, 1]-costs[1, 0]+costs[1, 1])
    t = 0.5 if ct < 0.0 else 0.0
    optimal = np.array([[t, 0.5-t], [0.5-t, t]])
    independent = np.full((2, 2), 0.25)
    nearest = np.zeros((2, 2))
    nearest[np.argmin(costs, axis=0), np.arange(2)] = 0.5
    return {
        "real": real.tolist(), "fake": fake.tolist(),
        "cost_matrix": costs.tolist(),
        "optimal_plan": optimal.tolist(),
        "optimal_cost": float((optimal*costs).sum()),
        "optimal_t": t,
        "independent_plan": independent.tolist(),
        "independent_cost": float((independent*costs).sum()),
        "nearest_plan": nearest.tolist(),
        "nearest_row_mass": nearest.sum(axis=1).tolist(),
        "required_row_mass": [0.5, 0.5],
        "feasible_cost_intercept": c0,
        "feasible_cost_slope": ct,
        "all_feasible_plan_cost": f"{c0:g} {'+' if ct >= 0 else '-'} {abs(ct):g}*t, 0 <= t <= 0.5",
    }


def ebgan_step(real=1.0, fake=1.5, center=1.0, margin=0.5,
               lr_d=0.1, lr_g=0.1):
    """Toy AE reconstructs every input as center; energy is squared error."""
    er, ef = (real-center)**2, (fake-center)**2
    active = ef < margin
    d_before = er + max(0.0, margin-ef)
    dc = 2*(center-real) - (2*(center-fake) if active else 0.0)
    new_center = center-lr_d*dc
    er_new, ef_new = (real-new_center)**2, (fake-new_center)**2
    d_after = er_new+max(0.0, margin-ef_new)
    dg = 2*(fake-new_center)
    new_fake = fake-lr_g*dg
    return {
        "energy_definition": "(x-center)^2",
        "real": real, "fake_before": fake, "fake_after": new_fake,
        "margin": margin, "center_before": center, "center_after": new_center,
        "energy_before": [er, ef], "fake_hinge_active": bool(active),
        "D_gradient": dc, "D_loss_before": d_before, "D_loss_after": d_after,
        "energy_after_D": [er_new, ef_new],
        "G_gradient": dg, "G_loss_before": ef_new,
        "G_loss_after": (new_fake-new_center)**2,
        "score_before": [-er, -ef],
    }


def pretraining_step(real=1.0, center=0.3, learning_rate=0.1):
    gradient = 2*(center-real)
    updated = center-learning_rate*gradient
    return {
        "real": real, "center_before": center, "center_after": updated,
        "gradient": gradient, "loss_before": (real-center)**2,
        "loss_after": (real-updated)**2,
    }


def reconstruction_paths(fake=1.5, ae_weight=0.2, ae_bias=0.8, lr=0.1):
    """Differentiate both AE(fake) and the direct -fake reconstruction path."""
    reconstructed = ae_weight*fake+ae_bias
    residual = reconstructed-fake
    correct = 2*residual*(ae_weight-1)
    target_detached = 2*residual*ae_weight
    next_correct = fake-lr*correct
    next_wrong = fake-lr*target_detached
    energy = lambda x: (ae_weight*x+ae_bias-x)**2
    return {
        "fake": fake, "reconstructed": reconstructed, "residual": residual,
        "gradient_both_paths": correct,
        "gradient_if_target_is_detached": target_detached,
        "fake_after_correct_step": next_correct,
        "fake_after_detached_target_step": next_wrong,
        "energy_before": energy(fake),
        "energy_after_correct_step": energy(next_correct),
        "energy_after_detached_target_step": energy(next_wrong),
    }


def loss_sensitive_step(real=1.0, fake=1.5, center=0.9, lam=2.0,
                        metric_scale=1.0, lr_d=0.1, lr_g=0.1):
    """Toy learned energy with the pairwise distance margin of Loss-Sensitive GAN."""
    er, ef = (real-center)**2, (fake-center)**2
    delta = metric_scale*abs(real-fake)
    gap = delta+er-ef
    active = gap > 0
    d_before = er+lam*max(0.0, gap)
    dc = 2*(center-real)
    if active:
        dc += lam*(2*(center-real)-2*(center-fake))
    new_center = center-lr_d*dc
    er_new, ef_new = (real-new_center)**2, (fake-new_center)**2
    d_after = er_new+lam*max(0.0, delta+er_new-ef_new)
    dg = 2*(fake-new_center)
    new_fake = fake-lr_g*dg
    ef_final = (new_fake-new_center)**2
    new_delta = metric_scale*abs(real-new_fake)
    return {
        "real": real, "fake_before": fake, "fake_after": new_fake,
        "center_before": center, "center_after": new_center,
        "lambda": lam, "metric_scale": metric_scale,
        "pair_margin_before": delta, "energy_before": [er, ef],
        "hinge_before": max(0.0, gap), "hinge_active": bool(active),
        "D_gradient": dc, "D_loss_before": d_before, "D_loss_after": d_after,
        "energy_after_D": [er_new, ef_new], "G_gradient": dg,
        "G_loss_before": ef_new, "G_loss_after": ef_final,
        "pair_margin_after_G": new_delta,
        "hinge_after_G": max(0.0, new_delta+er_new-ef_final),
    }


def adaptive_margin_table(real=1.0, center=0.9, fakes=(1.1, 1.5, 3.0),
                          metric_scale=1.0):
    rows = []
    er = (real-center)**2
    for fake in fakes:
        ef = (fake-center)**2
        delta = metric_scale*abs(real-fake)
        rows.append({
            "fake": fake, "real_energy": er, "fake_energy": ef,
            "required_gap": delta, "actual_gap": ef-er,
            "hinge": max(0.0, delta+er-ef),
        })
    return rows


def calculations():
    return {
        "lsgan": lsgan_step(),
        "score_derivatives": {
            "score": [0.0, 1.0, 2.0],
            "least_squares_G": [-1.0, 0.0, 1.0],
            "WGAN_G": [-1.0, -1.0, -1.0],
        },
        "penalties": penalty_values(),
        "linear_penalty_optima": [linear_penalty_optimum(lam=x) for x in [10.0, 2.0, 1.0]],
        "sampling": sampling_locations(),
        "transport_pairing": transport_pairing(),
        "ebgan": ebgan_step(),
        "ebgan_margin_0_2": ebgan_step(margin=0.2),
        "ebgan_far_sample": ebgan_step(fake=3.0),
        "pretraining": pretraining_step(),
        "reconstruction_paths": reconstruction_paths(),
        "loss_sensitive": loss_sensitive_step(),
        "adaptive_margins": adaptive_margin_table(),
    }


def make_figures(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft JhengHei", "DejaVu Sans"],
        "axes.unicode_minus": False, "font.size": 12,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    FIG.mkdir(parents=True, exist_ok=True)
    blue, orange, green = "#276583", "#ce6333", "#4b917a"

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
    xs = np.linspace(-0.4, 2.4, 200)
    r = results["lsgan"]
    w, b = r["D_parameters_after"]
    axes[0].plot(xs, 0.4*xs+0.1, "--", color="#888888", label="D 更新前")
    axes[0].plot(xs, w*xs+b, color=blue, label="D 更新後")
    axes[0].scatter([2.0, 0.5], [0.9, 0.3], color=[green, orange], zorder=4)
    axes[0].scatter([r["fake_after"]], [r["G_score_after"]], marker="s", color=orange, zorder=5)
    axes[0].axhline(1, color="#cccccc", linewidth=1)
    axes[0].set(xlabel="一維輸入 x", ylabel="D(x)", title="D 更新後，G 沿斜率移動")
    axes[0].legend()
    scores = np.linspace(-1, 3, 200)
    axes[1].plot(scores, scores-1, label="Least-squares：$s-1$", color=blue)
    axes[1].plot(scores, -np.ones_like(scores), label="WGAN：$-1$", color=orange)
    axes[1].axhline(0, color="#cccccc", linewidth=1)
    axes[1].set(xlabel="假圖分數 s", ylabel="生成器 loss 對 s 的導數", title="平方回歸把分數拉向 1")
    axes[1].legend()
    fig.savefig(FIG/"lsgan-step.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
    x = np.linspace(0, 2.5, 400)
    axes[0].plot(x, np.maximum(0, x-1), label="課堂未平方單側", color=orange)
    axes[0].plot(x, np.maximum(0, x-1)**2, label="平方 LP", color=green)
    axes[0].plot(x, (x-1)**2, "--", label="雙側 GP", color=blue)
    axes[0].set(xlabel="梯度長度 r", ylabel="未乘 λ 的懲罰", title="先看函數的形狀")
    axes[0].legend()
    for lam, style in [(10.0, "-"), (2.0, "--"), (1.0, ":")]:
        axes[1].plot(x, 2*x-lam*np.maximum(0, x-1), style, label=f"λ={lam:g}")
    axes[1].set(xlabel=r"線性 critic 的斜率 $a\geq0$", ylabel=r"$2a-\lambda\max(0,a-1)$", title=r"未平方懲罰的尾端斜率是 $2-\lambda$")
    axes[1].legend()
    fig.savefig(FIG/"penalty-forms.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
    samp = results["sampling"]
    real, fake = np.array(samp["real"]), np.array(samp["fake"])
    for ax in axes:
        ax.scatter(*real.T, color=green, s=90, label="真資料", zorder=3)
        ax.scatter(*fake.T, color=orange, s=90, label="生成資料", zorder=3)
        ax.set(xlim=(-1.6, 1.6), ylim=(-0.6, 2.1), xlabel="座標 1", ylabel="座標 2")
        ax.set_aspect("equal")
    for a in real:
        for b in fake:
            axes[0].plot([a[0], b[0]], [a[1], b[1]], color="#cccccc", zorder=0)
    axes[0].scatter(*np.array(samp["interpolated"]).T, color=blue, s=18, label="插值取樣")
    axes[1].scatter(*np.array(samp["near_real"]).T, color=blue, s=18, label="真資料附近的擾動")
    axes[0].set_title("WGAN-GP：真假樣本連線")
    axes[1].set_title("DRAGAN 取樣示意：真資料附近")
    for ax in axes: ax.legend(fontsize=10, loc="upper left")
    fig.savefig(FIG/"penalty-locations.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
    x = np.linspace(0.1, 2.2, 300)
    e = results["ebgan"]
    axes[0].plot(x, (x-1)**2, "--", color="#888888", label="D 更新前：c=1")
    axes[0].plot(x, (x-e["center_after"])**2, color=blue, label="D 更新後：c=0.9")
    axes[0].scatter([1.0, 1.5, e["fake_after"]], [0.01, 0.36, e["G_loss_after"]],
                    color=[green, orange, orange], marker="o", zorder=3)
    axes[0].annotate("G 的一步", xy=(e["fake_after"], e["G_loss_after"]),
                     xytext=(1.65, 0.7), arrowprops={"arrowstyle": "->", "color": orange})
    axes[0].set(xlabel="一維樣本 x", ylabel="平方重建能量 E_c(x)", title="D 改重建中心，G 改樣本位置")
    axes[0].legend(fontsize=10)
    energy = np.linspace(0, 1, 200)
    axes[1].plot(energy, np.maximum(0, 0.5-energy), label="D 的假樣本項", color=blue)
    axes[1].plot(energy, energy, label="G 的目標", color=orange)
    axes[1].axvline(0.5, color="#aaaaaa", linestyle=":")
    axes[1].set(xlabel="假圖能量 E(fake)", ylabel="loss", title="m=0.5：D 停推後，G 仍要降低能量")
    axes[1].legend()
    fig.savefig(FIG/"ebgan-margin-step.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
    p = results["reconstruction_paths"]
    x = np.linspace(1.25, 1.65, 250)
    axes[0].plot(x, (0.2*x+0.8-x)**2, color=blue)
    px = [1.5, p["fake_after_correct_step"], p["fake_after_detached_target_step"]]
    py = [p["energy_before"], p["energy_after_correct_step"], p["energy_after_detached_target_step"]]
    axes[0].scatter(px, py, color=["#555555", green, orange], zorder=3)
    axes[0].annotate("保留兩條路徑", (px[1], py[1]), xytext=(1.26, 0.105),
                     arrowprops={"arrowstyle": "->", "color": green}, color=green)
    axes[0].annotate("把目標 detach", (px[2], py[2]), xytext=(1.42, 0.245),
                     arrowprops={"arrowstyle": "->", "color": orange}, color=orange)
    axes[0].set(xlabel="G 產生的 x", ylabel="E(x)", title="同一個重建誤差，漏一條路徑就反向")
    rows = results["adaptive_margins"]
    idx = np.arange(len(rows))
    axes[1].bar(idx-0.18, [r["required_gap"] for r in rows], width=0.36, color=orange, label="要求的 Δ")
    axes[1].bar(idx+0.18, [r["actual_gap"] for r in rows], width=0.36, color=blue, label="目前 E(fake) - E(real)")
    axes[1].set_xticks(idx, [f"x={r['fake']:g}" for r in rows])
    axes[1].set(ylabel="能量差／距離 margin", title="Loss-Sensitive：逐對比較所需差距")
    axes[1].legend()
    fig.savefig(FIG/"reconstruction-and-adaptive-margin.png", dpi=160); plt.close(fig)


def make_notebook():
    cells = []
    def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.splitlines(keepends=True)})
    def code(s): cells.append({"cell_type": "code", "metadata": {}, "source": s.splitlines(keepends=True),
                               "execution_count": None, "outputs": []})
    def source(fn): return inspect.getsource(fn)

    md("# WGAN／EBGAN 2018：把 loss、margin 與梯度改給自己看\n\n"
       "所有算例在這本 Notebook 直接計算。修改每格最下方的參數，再執行即可。"
       "一維 AE 算例採平方重建能量；原片、原論文、手算與原幀見配套講義。")
    code("import json\nimport numpy as np\nnp.set_printoptions(precision=8, suppress=True)\n"
         "def show(value):\n    print(json.dumps(value, ensure_ascii=False, indent=2))\n")
    md("## 1. Least-squares：D 一步，再用更新後的 D 算 G\n\n"
       "試著改 weight、bias 或 generator_target。D 的假樣本 target 與 G 的 target 各有自己的位置。")
    code(source(lsgan_step)+"\nshow(lsgan_step(real=2.0, fake=0.5, weight=0.4, bias=0.1, lr_d=0.1, lr_g=0.1))\n")
    code("scores = np.array([0.0, 1.0, 2.0])\ngenerator_target = 1.0\n"
         "print('scores:', scores)\nprint('least-squares dL/ds:', scores-generator_target)\n"
         "print('WGAN dL/ds:', -np.ones_like(scores))\n")
    md("## 2. 三種懲罰，逐個數字比較\n\n"
       "未平方單側、平方單側 LP、雙側 GP 分開計算；未平方 hinge 在折點取 0 這個次梯度。")
    code(source(penalty_values)+"\nshow(penalty_values(norms=(0.5, 1.0, 1.5, 2.0)))\n")
    code(source(linear_penalty_optimum)+"\nfor lam in (10.0, 2.0, 1.0):\n    show(linear_penalty_optimum(distance=2.0, lam=lam))\n")
    md("## 3. 懲罰在哪裡量：插值與真資料附近\n\n"
       "改 seed 或 noise_std，就能看到取樣位置如何改變；這是兩維座標的取樣示意。")
    code(source(sampling_locations)+"\nsampling = sampling_locations(seed=18, n=8, noise_std=0.15)\nshow(sampling)\n")
    code(source(transport_pairing)+"\nshow(transport_pairing(real=(0.0, 10.0), fake=(1.0, 2.0)))\n")
    md("## 4. EBGAN：能量是 E_c(x)=(x-c)²\n\n"
       "c 是 AE 的重建中心，G 直接控制 fake 的位置。固定 fake 更新 c，再固定 c 更新 fake。")
    code(source(ebgan_step)+"\nshow(ebgan_step(real=1.0, fake=1.5, center=1.0, margin=0.5, lr_d=0.1, lr_g=0.1))\n")
    code("for margin in (0.2, 0.5, 1.0):\n"
         "    show(ebgan_step(margin=margin))\n"
         "print('較遠的假樣本：')\nshow(ebgan_step(fake=3.0, margin=0.5))\n")
    md("## 5. 預訓練與重建誤差的兩條梯度路徑\n\n"
       "預訓練先只用真資料調整 c。下一格讓 AE(x)=0.2x+0.8，"
       "把完整梯度與目標被 detach 後的梯度並排重算。")
    code(source(pretraining_step)+"\nshow(pretraining_step(real=1.0, center=0.3, learning_rate=0.1))\n"
         "points = np.array([-2.0, 0.0, 1.0, 3.0])\n"
         "print('identity AE 的能量：', (points-points)**2)\n")
    code(source(reconstruction_paths)+"\nshow(reconstruction_paths(fake=1.5, ae_weight=0.2, ae_bias=0.8, lr=0.1))\n")
    md("## 6. Loss-Sensitive GAN：margin 隨這一對樣本的距離改變\n\n"
       "Δ 使用 metric_scale×|real-fake|。D step 期間這兩個樣本固定；"
       "G step 最小化 fake 的能量。G 改變後，再次算 D 時重算 Δ。")
    code(source(loss_sensitive_step)+"\nshow(loss_sensitive_step(real=1.0, fake=1.5, center=0.9, lam=2.0, metric_scale=1.0))\n")
    code(source(adaptive_margin_table)+"\nshow(adaptive_margin_table(real=1.0, center=0.9, fakes=(1.1, 1.5, 3.0)))\n")
    code("for scale in (0.1, 1.0, 2.0):\n"
         "    r = loss_sensitive_step(metric_scale=scale)\n"
         "    show({k: r[k] for k in ['metric_scale', 'pair_margin_before', 'hinge_before', "
         "'D_gradient', 'center_after', 'fake_after', 'pair_margin_after_G', 'hinge_after_G']})\n")
    md("## 自己改完，讀這些欄位\n\n"
       "LSGAN 先讀兩個 target 與 score；EBGAN 先讀 fake_hinge_active，再讀 D_gradient 與 G_gradient；"
       "Loss-Sensitive 讀 actual_gap 和 required_gap。修改輸入尺度或重建 loss 的聚合方式時，margin 的數值尺度也跟著重算。")

    namespace = {"__name__": "__main__"}
    count = 0
    for c in cells:
        if c["cell_type"] != "code":
            continue
        count += 1
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            exec(compile("".join(c["source"]), f"gan-energy-notebook-cell-{count}", "exec"), namespace)
        c["execution_count"] = count
        output = stream.getvalue()
        if output:
            c["outputs"] = [{"output_type": "stream", "name": "stdout", "text": output.splitlines(keepends=True)}]
    notebook = {
        "cells": cells, "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        }, "nbformat": 4, "nbformat_minor": 5,
    }
    path = ROOT/"experiments/gan_energy_2018_follow_along.ipynb"
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return {"path": str(path.relative_to(ROOT)), "cells": len(cells), "executed_code_cells": count}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = calculations()
    (OUT/"results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    make_figures(results)
    info = make_notebook()
    print(json.dumps({
        "notebook": info, "lsgan": results["lsgan"], "ebgan": results["ebgan"],
        "reconstruction_paths": results["reconstruction_paths"],
        "loss_sensitive": results["loss_sensitive"],
        "figures": [str(p.relative_to(ROOT)).replace("\\", "/") for p in sorted(FIG.glob("*.png"))],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
