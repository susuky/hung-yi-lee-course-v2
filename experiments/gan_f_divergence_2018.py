"""Numerical companion for the 2018 f-GAN lecture.

All discrete examples below are authored teaching examples.  They use exact
finite sums, so the density ratio, variational bound, and gradients are visible.
Run with the project's existing CPU environment.
"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/gan-f-divergence-2018"
FIG = ROOT / "assets/figures/gan-f-divergence-2018"
P = np.array([.2, .5, .3], dtype=float)
Q = np.array([.6, .1, .3], dtype=float)

def kl(p, q):
    return float(np.sum(p * np.log(p / q)))

def js(p, q):
    m = (p + q) / 2
    return .5 * (kl(p, m) + kl(q, m))

def softmax(a):
    e = np.exp(a - np.max(a))
    return e / e.sum()

def kl_bound(p, q, t):
    return float(p @ t - q @ np.exp(t - 1))

def finite_gradient(fun, x, h=1e-6):
    result = np.zeros_like(x)
    for i in range(len(x)):
        step = np.zeros_like(x)
        step[i] = h
        result[i] = (fun(x + step) - fun(x - step)) / (2 * h)
    return result

def critic_trace(p, q, steps=500, rate=.5):
    t = np.zeros(len(p))
    history = []
    for step in range(steps + 1):
        history.append({"step": step, "t": t.tolist(),
                        "bound": kl_bound(p, q, t)})
        if step < steps:
            t += rate * (p - q * np.exp(t - 1))
    return history

def alternating_trace(p, q, rounds=120, critic_steps=20,
                      critic_rate=.5, generator_rate=.2):
    eta, t = np.log(q), np.zeros(len(p))
    records = []
    for n in range(rounds + 1):
        q = softmax(eta)
        for _ in range(critic_steps):
            t += critic_rate * (p - q * np.exp(t - 1))
        penalty = np.exp(t - 1)
        gradient = -q * (penalty - q @ penalty)
        records.append({"round": n, "q": q.tolist(), "t": t.tolist(),
                        "kl": kl(p, q), "bound": kl_bound(p, q, t),
                        "generator_gradient": gradient.tolist()})
        if n < rounds:
            eta -= generator_rate * gradient
    return records

def compute():
    ratio = P / Q
    t_star = 1 + np.log(ratio)
    f_star = np.exp(t_star - 1)
    t_zero, t_one = np.zeros(3), np.ones(3)
    critic = critic_trace(P, Q)
    tied = critic_trace(np.array([.7, .3]), np.array([.7, .3]))
    eta = np.log(Q)
    g = -Q * (f_star - Q @ f_star)
    eta_new = eta - .5 * g
    q_new = softmax(eta_new)
    t_mid = np.array([.2, .8, 1.3])
    critic_gradient = P - Q * np.exp(t_mid - 1)
    fd_critic = finite_gradient(lambda t: kl_bound(P, Q, t), t_mid)
    fd_generator = finite_gradient(
        lambda a: kl_bound(P, softmax(a), t_star), eta)
    candidates = np.array([.1, 1., 10.])
    envelope = []
    for t in [1., 2., 3.]:
        values = candidates * t - candidates * np.log(candidates)
        envelope.append({"t": t, "u_candidates": candidates.tolist(),
                         "values": values.tolist(), "finite_max": float(values.max()),
                         "u_star": float(np.exp(t - 1)),
                         "exact_conjugate": float(np.exp(t - 1))})
    batches = []
    for real_count, fake_count in [([8, 18, 6], [22, 2, 8]),
                                   ([4, 14, 14], [16, 7, 9])]:
        pr, qr = np.array(real_count) / 32, np.array(fake_count) / 32
        batches.append({"real_counts": real_count, "fake_counts": fake_count,
                        "n_real": 32, "n_fake": 32,
                        "estimate": kl_bound(pr, qr, t_star)})
    reference = np.array([.49, .02, .49])
    restricted = []
    for label, candidate in [("wide", [.33, .34, .33]),
                             ("left", [.96, .02, .02])]:
        candidate = np.array(candidate)
        restricted.append({"label": label, "q": candidate.tolist(),
                           "forward_kl": kl(reference, candidate),
                           "reverse_kl": kl(candidate, reference),
                           "js": js(reference, candidate)})
    raw = np.array([-2., 0., 2.])
    reverse_t = -np.exp(-raw)
    normalized_gan_t = np.log(2.) - np.logaddexp(0., -raw)
    normalized_gan_fstar = np.logaddexp(0., raw) - np.log(2.)
    d_star = P / (P + Q)
    gan_value = float(P @ np.log(d_star) + Q @ np.log1p(-d_star))
    normalized_t_star = np.log(2 * d_star)
    normalized_bound = float(
        P @ normalized_t_star
        - Q @ (-np.log(2 - np.exp(normalized_t_star))))
    shifted_t = t_star - 1
    shifted_bound = float(P @ shifted_t - Q @ (np.exp(shifted_t) - 1))
    mu, target, rate = -1., 1., .2
    slope = target - mu
    gaussian_gradient = -slope
    mu_after = mu - rate * gaussian_gradient
    out = {
        "example_type": "authored finite distributions; natural logarithms",
        "p": P.tolist(), "q": Q.tolist(), "ratio": ratio.tolist(),
        "divergences": {"kl": kl(P, Q), "reverse_kl": kl(Q, P),
            "pearson_denominator_q": float(np.sum((P-Q)**2/Q)),
            "chi_square_denominator_p": float(np.sum((P-Q)**2/P)),
            "js": js(P,Q), "twice_js": 2*js(P,Q), "classic_gan": gan_value},
        "jensen": {"weighted_ratio": float(Q @ ratio),
            "affine_f_value": float(Q @ (ratio - 1))},
        "conjugate_envelope": envelope,
        "optimal_critic": {"t": t_star.tolist(), "fstar_t": f_star.tolist(),
            "real_terms": (P*t_star).tolist(),
            "fake_terms": (Q*f_star).tolist(), "real_mean": float(P@t_star),
            "fake_mean": float(Q@f_star), "bound": kl_bound(P,Q,t_star)},
        "constant_critics": {"t_zero_bound": kl_bound(P,Q,t_zero),
            "t_one_bound": kl_bound(P,Q,t_one)},
        "critic_training": {"rate": .5, "steps": 500, "trace": critic,
            "tied_groups": ["A+B", "C"], "tied_trace": tied},
        "one_generator_step": {"eta": eta.tolist(), "rate": .5,
            "gradient": g.tolist(), "q_minus_p": (Q-P).tolist(),
            "eta_after": eta_new.tolist(), "q_after": q_new.tolist(),
            "kl_before": kl(P,Q), "kl_after": kl(P,q_new),
            "fixed_critic_bound_after": kl_bound(P,q_new,t_star)},
        "derivatives": {"critic_at": t_mid.tolist(),
            "critic_analytic": critic_gradient.tolist(),
            "critic_finite_difference": fd_critic.tolist(),
            "generator_finite_difference": fd_generator.tolist()},
        "hand_chosen_batches": batches,
        "restricted_family": {"p": reference.tolist(), "candidates": restricted},
        "output_domains": {"raw": raw.tolist(), "reverse_kl_t": reverse_t.tolist(),
            "reverse_kl_fstar_direct": (-1-np.log(-reverse_t)).tolist(),
            "reverse_kl_fstar_composed": (raw-1).tolist(),
            "twice_js_t": normalized_gan_t.tolist(),
            "twice_js_fstar_composed": normalized_gan_fstar.tolist()},
        "gan_recovery": {"d_star": d_star.tolist(), "classic_value": gan_value,
            "normalized_t_star": normalized_t_star.tolist(),
            "normalized_bound": normalized_bound,
            "classic_plus_log4": gan_value+np.log(4)},
        "affine_shift": {"t_bar_star": shifted_t.tolist(),
                         "bound": shifted_bound},
        "gaussian_pathwise": {"p_mean": target, "q_mean": mu, "variance": 1.,
            "critic_slope": slope, "critic_intercept": 1+(mu*mu-target*target)/2,
            "gradient": gaussian_gradient, "rate": rate, "q_mean_after": mu_after,
            "kl_before": (target-mu)**2/2, "kl_after": (target-mu_after)**2/2},
        "ensemble": {"component_distributions": np.eye(3).tolist(),
            "uniform_weights": [1/3]*3, "weighted_weights": P.tolist(),
            "uniform_kl": kl(P,np.ones(3)/3), "weighted_kl": 0.},
        "alternating": {"rounds": 120, "critic_steps": 20,
            "critic_rate": .5, "generator_rate": .2,
            "trace": alternating_trace(P,Q)}
    }
    return out

def plot_all(r):
    font = Path("C:/Windows/Fonts/msjh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = [font_manager.FontProperties(fname=str(font)).get_name(), "DejaVu Sans"]
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.unicode_minus": False})
    FIG.mkdir(parents=True, exist_ok=True)
    def save(fig, name):
        fig.savefig(FIG/name, dpi=150, facecolor="white", bbox_inches="tight")
        plt.close(fig)
    t = np.linspace(-1,3.4,500)
    fig, ax = plt.subplots(figsize=(9,5.3), constrained_layout=True)
    values=[]
    for u, color in zip([.1,1,10], ["#a5764d","#668fa5","#999999"]):
        y=u*t-u*np.log(u);values.append(y)
        ax.plot(t,y,lw=1.5,color=color,label=f"u = {u:g}")
    ax.plot(t,np.max(values,axis=0),lw=3,color="#d98229",label="只挑三條線的最高值")
    ax.plot(t,np.exp(t-1),lw=2.5,color="#225c7d",label="所有 u > 0：exp(t−1)")
    ax.scatter([2],[np.e],color="#225c7d",s=45)
    ax.scatter([2],[2],color="#d98229",s=45)
    ax.annotate("t = 2：2.718282 vs 2",xy=(2,np.e),xytext=(.55,6),
                arrowprops={"arrowstyle":"->","color":"#225c7d"})
    ax.set(xlim=(-1,3.4),ylim=(-1,12),xlabel="t",ylabel="ut − u log u",
           title="三條候選直線，逐步接近共軛的上包絡")
    ax.legend(loc="upper left",fontsize=10);ax.grid(alpha=.18)
    save(fig,"01-conjugate-envelope.png")
    fig, axes = plt.subplots(2,1,figsize=(9,7.1),constrained_layout=True)
    a=np.arange(3);w=.32
    axes[0].bar(a-w/2,P,w,label="資料 P",color="#225c7d")
    axes[0].bar(a+w/2,Q,w,label="模型 Q",color="#d98229")
    axes[0].set(xticks=a,xticklabels=["A","B","C"],ylabel="機率",ylim=(0,.7),
                title="A 多產生、B 少產生；合併 A+B 後都是 0.7")
    axes[0].legend(ncol=2)
    trace=r["critic_training"]["trace"];tied=r["critic_training"]["tied_trace"]
    axes[1].plot([v["step"] for v in trace],[v["bound"] for v in trace],
                 color="#225c7d",label="A、B、C 各一個分數")
    axes[1].plot([v["step"] for v in tied],[v["bound"] for v in tied],
                 color="#d98229",label="A、B 共用分數")
    axes[1].axhline(r["divergences"]["kl"],color="#555",ls="--",label="真正 KL = 0.584996")
    axes[1].set(xlim=(0,70),xlabel="判別器更新次數",ylabel="J(T)",title="判別器能區分哪些位置，決定下界能拉多高")
    axes[1].legend(fontsize=10);axes[1].grid(alpha=.18)
    save(fig,"02-critic-capacity.png")
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),constrained_layout=True)
    qnew=np.array(r["one_generator_step"]["q_after"]);a=np.arange(3);w=.24
    for off,v,l,c in [(-w,P,"P","#225c7d"),(0,Q,"更新前 Q","#a9afb5"),
                       (w,qnew,"更新後 Q","#d98229")]:
        axes[0].bar(a+off,v,w,label=l,color=c)
    axes[0].set(xticks=a,xticklabels=["A","B","C"],ylabel="機率",title="先用最佳 T，對三個 logits 更新一次")
    axes[0].legend(fontsize=10)
    tr=r["alternating"]["trace"]
    axes[1].plot([x["round"] for x in tr],[x["kl"] for x in tr],color="#225c7d",label="真正 KL")
    axes[1].plot([x["round"] for x in tr],[x["bound"] for x in tr],color="#d98229",ls="--",label="已訓練 T 的下界")
    axes[1].set(xlabel="生成器更新次數",ylabel="數值",title="每輪先更新 T 20 次，再更新 Q")
    axes[1].legend(fontsize=10);axes[1].grid(alpha=.18)
    save(fig,"03-generator-updates.png")
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),constrained_layout=True)
    ref=np.array(r["restricted_family"]["p"]);a=np.arange(3)
    for ax,item in zip(axes,r["restricted_family"]["candidates"]):
        cand=np.array(item["q"])
        ax.bar(a-.16,ref,.32,color="#225c7d",label="P")
        ax.bar(a+.16,cand,.32,color="#d98229",label="候選 Q")
        name="分散到三格" if item["label"]=="wide" else "集中在左側"
        ax.set(xticks=a,xticklabels=["左群","中間","右群"],ylim=(0,1.1),
               title=f"{name}\nKL {item['forward_kl']:.6f} ｜ reverse KL {item['reverse_kl']:.6f}")
        ax.legend(fontsize=10)
    axes[0].set_ylabel("機率")
    save(fig,"04-kl-directions.png")
    fig,ax=plt.subplots(figsize=(8.2,4.8),constrained_layout=True)
    vals=[r["divergences"]["kl"]]+[b["estimate"] for b in r["hand_chosen_batches"]]
    bars=ax.bar(["母體期望","手設 batch A","手設 batch B"],vals,
                color=["#225c7d","#d98229","#70998b"],width=.55)
    for b,v in zip(bars,vals):
        ax.text(b.get_x()+b.get_width()/2,v+.02,f"{v:.6f}",ha="center")
    ax.axhline(vals[0],color="#225c7d",ls="--",alpha=.6)
    ax.set(ylim=(0,max(vals)+.13),ylabel="相同 T* 的目標值",
           title="下界關係比較母體期望；32 筆平均會隨樣本比例變動")
    save(fig,"05-expectation-and-batches.png")

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    result=compute()
    (OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    plot_all(result)
    print(json.dumps({"divergences": result["divergences"],
        "optimal_critic": result["optimal_critic"],
        "one_generator_step": result["one_generator_step"],
        "restricted_family": result["restricted_family"],
        "final_alternating": result["alternating"]["trace"][-1],
        "figures": 5},ensure_ascii=False,indent=2))

if __name__ == "__main__":
    main()
