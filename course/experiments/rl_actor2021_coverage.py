"""Actor-Critic: unseen branches under a fixed downstream critic.
Run from the project root. The program samples transitions, not a trained model.
"""
from pathlib import Path
import argparse, json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Microsoft JhengHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DEFAULT = dict(branch_probability=0.1, value_b=0.75, value_c=-5.0,
               visits=20, reach_probability=0.2, episodes=100,
               trials=5000, seed=2023, target_seen_probability=0.95)

def minimum_trials(event_probability, target_seen_probability):
    p, target = event_probability, target_seen_probability
    return math.ceil(math.log1p(-target) / math.log1p(-p))

def calculate(config):
    c = dict(config)
    p, vb, vc, n = c["branch_probability"], c["value_b"], c["value_c"], c["visits"]
    q, episodes, trials = c["reach_probability"], c["episodes"], c["trials"]
    k = np.arange(n + 1)
    pmf = np.array([math.comb(n, int(i)) * p**int(i) * (1-p)**(n-int(i)) for i in k])
    values = vb + (vc-vb)*k/n
    truth = (1-p)*vb + p*vc
    rng = np.random.default_rng(c["seed"])
    transitions = rng.random((trials, n)) < p
    observed_k = transitions.sum(axis=1)
    observed_values = vb + (vc-vb)*observed_k/n
    # Each episode reaches A with probability q. Then the environment selects C with p.
    reaches = rng.random((trials, episodes)) < q
    environment_c = rng.random((trials, episodes)) < p
    seen_c = reaches & environment_c
    hist = np.bincount(observed_k, minlength=n+1)
    result = {
        "config": c,
        "scope": "Known V(B), V(C); independent A-to-next-state transitions; gamma=1 and r(A)=0.",
        "exact": {
            "true_value_a": truth,
            "only_b_estimate": vb,
            "only_b_error": vb-truth,
            "count_c": k.tolist(), "probability": pmf.tolist(), "value_estimate": values.tolist(),
            "distribution_sum": float(pmf.sum()),
            "estimate_mean": float(pmf @ values),
            "estimate_variance": float(pmf @ ((values-truth)**2)),
            "closed_form_variance": (vc-vb)**2*p*(1-p)/n,
            "miss_c_after_visits": (1-p)**n,
            "required_a_visits": minimum_trials(p, c["target_seen_probability"]),
            "episode_c_probability": q*p,
            "miss_c_after_episodes": (1-q*p)**episodes,
            "required_episodes": minimum_trials(q*p, c["target_seen_probability"])
        },
        "sampled": {
            "count_histogram": hist.tolist(),
            "miss_c_count": int(hist[0]), "miss_c_fraction": float(hist[0]/trials),
            "value_mean": float(observed_values.mean()),
            "value_variance_ddof0": float(observed_values.var()),
            "first_batch_c_mask": transitions[0].astype(int).tolist(),
            "first_batch_c_count": int(observed_k[0]),
            "first_batch_value_estimate": float(observed_values[0]),
            "episode_miss_c_count": int((seen_c.sum(axis=1)==0).sum()),
            "episode_miss_c_fraction": float((seen_c.sum(axis=1)==0).mean()),
            "mean_a_visits_per_episode_batch": float(reaches.sum(axis=1).mean())
        }
    }
    return result

def plots(result, directory):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    c, e, s = result["config"], result["exact"], result["sampled"]
    k, pmf, values = np.array(e["count_c"]), np.array(e["probability"]), np.array(e["value_estimate"])
    n, p, q = c["visits"], c["branch_probability"], c["reach_probability"]
    paths = []
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.3), constrained_layout=True)
    ax[0].bar(k-0.18, pmf, width=0.36, label="二項分布精確機率", color="#167da1")
    ax[0].bar(k+0.18, np.array(s["count_histogram"])/c["trials"], width=0.36, label=f'{c["trials"]:,} 批實際抽樣比例', color="#d58535")
    ax[0].set(xlabel=f'每批 {n} 次 A 造訪中，走到 C 的次數', ylabel="機率／比例",
              title=f'P(C | A) = {p:g}；完全沒看見 C 的機率 {e["miss_c_after_visits"]:.4f}')
    ax[0].set_xticks(np.unique(np.linspace(0, n, min(11,n+1), dtype=int)))
    ax[0].legend(loc="upper right", fontsize=9)
    ax[1].plot(k, values, "o-", color="#167da1", markersize=4, label="以這批轉移比例估 V(A)")
    ax[1].axhline(e["true_value_a"], color="#b44141", ls="--", label=f'真實 V(A) = {e["true_value_a"]:.3f}')
    ax[1].scatter([0], [c["value_b"]], s=90, facecolors="none", edgecolors="#d58535", linewidths=2)
    ax[1].set(xlabel="這批觀察到的 C 次數", ylabel="估計值", title=f'零次 C 時，估值 {c["value_b"]:g}；誤差 {e["only_b_error"]:+.3f}')
    ax[1].set_xticks(np.unique(np.linspace(0, n, min(11,n+1), dtype=int)))
    ax[1].legend(loc="lower left", fontsize=9)
    for a in ax: a.grid(axis="y", alpha=.2)
    path=directory/"01-unseen-branch-values.png"; fig.savefig(path,dpi=130);plt.close(fig);paths.append(path.as_posix())

    fig, ax = plt.subplots(1, 2, figsize=(13,5.2), constrained_layout=True)
    specifications = [
        (p, n, e["required_a_visits"], "實際到達 A 的次數", e["miss_c_after_visits"]),
        (p*q, c["episodes"], e["required_episodes"], "從環境起點開始的總局數", e["miss_c_after_episodes"])
    ]
    for axis,(prob,current,required,label,miss) in zip(ax,specifications):
        end=max(current+1, required*3)
        x=np.arange(end+1);y=(1-prob)**x
        axis.plot(x,y,color="#167da1",label=f"每次遇到 C 的機率 {prob:g}")
        axis.axhline(1-c["target_seen_probability"],color="#777777",ls=":")
        axis.axvline(required,color="#d58535",ls="--",label=f'至少 {required} 次：看過 C 的機率達 {c["target_seen_probability"]:.0%}')
        axis.scatter([current],[miss],color="#b44141",zorder=5)
        axis.annotate(f'{current} 次：漏看 {miss:.4f}',(current,miss),xytext=(8,18),textcoords="offset points",fontsize=10)
        axis.set(xlabel=label,ylabel="一直沒遇到 C 的機率",ylim=(-.02,1.03))
        axis.legend(loc="upper right",fontsize=9);axis.grid(alpha=.2)
    ax[0].set_title(f'已經到 A：分支機率 {p:g}')
    ax[1].set_title(f'先由策略以 {q:g} 到 A，再由環境以 {p:g} 到 C')
    path=directory/"02-visits-and-episodes.png";fig.savefig(path,dpi=130);plt.close(fig);paths.append(path.as_posix())
    return paths

def save(result, output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    (output/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",default="experiments/output/rl-actor2021-coverage/default")
    parser.add_argument("--figures",default="assets/experiments/rl-actor2021")
    parser.add_argument("--branch-probability",type=float,default=DEFAULT["branch_probability"])
    args=parser.parse_args()
    config=dict(DEFAULT);config["branch_probability"]=args.branch_probability
    result=calculate(config);save(result,args.output)
    paths=plots(result,args.figures)
    print(json.dumps({"exact":result["exact"],"sampled":result["sampled"],"figures":paths},ensure_ascii=False))
if __name__ == "__main__":main()
