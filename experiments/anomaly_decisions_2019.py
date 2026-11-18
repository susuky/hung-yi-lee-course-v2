"""2019 Anomaly Detection: source reconstruction and small worked examples.

Run from the project root with the existing CPU Python environment.
Original Twitch rows are archived in sources/data. Every synthetic example
declares its data and parameters below; original lecture values stay separate.
"""
from pathlib import Path
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/anomaly-decisions-2019"
FIG = ROOT / "assets/figures/anomaly-decisions-2019"
CSV = ROOT / "sources/data/anomaly2019-twitch-full-features-active.csv"

def softmax(z):
    z = np.asarray(z, dtype=float)
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def entropy(p):
    p = np.asarray(p, dtype=float)
    return -np.sum(p * np.log(p), axis=-1)

def fit_gaussian(x):
    x = np.asarray(x, dtype=float)
    mu = x.mean(axis=0)
    centered = x - mu
    return mu, centered.T @ centered / len(x)

def gaussian_scores(x, mu, covariance):
    x = np.atleast_2d(np.asarray(x, dtype=float))
    delta = x - np.asarray(mu)
    _, logdet = np.linalg.slogdet(covariance)
    solved = np.linalg.solve(covariance, delta.T).T
    q = np.sum(delta * solved, axis=1)
    log_density = -0.5 * (len(mu) * np.log(2 * np.pi) + logdet + q)
    return {"q": q.tolist(), "log_density": log_density.tolist(),
            "density": np.exp(log_density).tolist()}

def confidence_loss(c, p, penalty):
    return -np.log(1 - c * (1 - p)) - penalty * np.log(c)

def normal_density_1d(x, mu, variance):
    return np.exp(-0.5 * (np.asarray(x) - mu) ** 2 / variance) / np.sqrt(2 * np.pi * variance)

def path_normalizer(n):
    if n <= 1:
        return 0.0
    return 2 * sum(1 / k for k in range(1, n)) - 2 * (n - 1) / n

def tree_path(x, tree, depth=0):
    # An integer is the number of training rows remaining in a leaf.
    if isinstance(tree, int):
        return depth + path_normalizer(tree)
    split, left, right = tree
    return tree_path(x, left if x < split else right, depth + 1)

def build_results():
    lecture_p = [[.97, .01, .01, .01], [.24, .26, .25, .25]]
    rank_p = [[.6, .2, .2], [.55, .449, .001]]
    probabilities = {
        "lecture": [{"p": p, "max": max(p), "entropy": float(entropy(p)),
                     "negative_entropy": -float(entropy(p))} for p in lecture_p],
        "ranking_counterexample": [
            {"p": p, "max": max(p), "entropy": float(entropy(p))} for p in rank_p]
    }
    points = np.array([[1., 0.], [5., 0.], [1., 5.], [0., 0.]])
    cls = softmax(np.column_stack([points[:, 0], -points[:, 0]]))
    left = gaussian_scores(points, [-1., 0.], np.eye(2) * .25)
    right = gaussian_scores(points, [1., 0.], np.eye(2) * .25)
    mixture_density = .5 * np.array(left["density"]) + .5 * np.array(right["density"])
    scores = {
        "classifier_logits": "[u, -u]", "normal_component_means": [[-1, 0], [1, 0]],
        "normal_component_covariance": [[.25, 0], [0, .25]], "weights": [.5, .5],
        "reconstruction": "D(E(u,v))=(u,0); mean over two coordinates",
        "rows": [{"point": p.tolist(), "max_softmax": float(cls[i].max()),
                  "density": float(mixture_density[i]),
                  "negative_log_density": float(-np.log(mixture_density[i])),
                  "reconstruction_mse": float(p[1] ** 2 / 2)}
                 for i, p in enumerate(points)]
    }
    penalty = .1
    head_rows = []
    for p in [.2, .8, .95]:
        c = min(1., penalty / ((1 + penalty) * (1 - p)))
        head_rows.append({"true_class_probability": p, "conditional_c_star": c,
                          "loss_at_star": float(confidence_loss(c, p, penalty)),
                          "loss_at_half": float(confidence_loss(.5, p, penalty)),
                          "hinted_true_probability_at_half": .5 * p + .5})
    prior_p = np.array([.9, .05, .05])
    logits = np.log(prior_p)
    uniform = np.ones(3) / 3
    grad = prior_p - uniform
    eta = .5
    updated = softmax(logits - eta * grad)
    uniform_step = {"prior_probabilities": prior_p.tolist(), "uniform_target": uniform.tolist(),
                    "gradient_wrt_logits": grad.tolist(), "step_size": eta,
                    "updated_probabilities": updated.tolist(),
                    "kl_before": float(np.sum(uniform * np.log(uniform / prior_p))),
                    "kl_after": float(np.sum(uniform * np.log(uniform / updated)))}
    operating_points = [
        {"name": "all_normal", "tp": 0, "fp": 0, "fn": 5, "tn": 100},
        {"name": "lecture_low_threshold", "tp": 1, "fp": 1, "fn": 4, "tn": 99},
        {"name": "lecture_high_threshold", "tp": 2, "fp": 6, "fn": 3, "tn": 94},
        {"name": "all_anomaly", "tp": 5, "fp": 100, "fn": 0, "tn": 0}]
    for row in operating_points:
        row["accuracy"] = (row["tp"] + row["tn"]) / 105
        row["tpr"] = row["tp"] / 5
        row["fpr"] = row["fp"] / 100
        row["cost_A"] = 100 * row["fp"] + row["fn"]
        row["cost_B"] = row["fp"] + 100 * row["fn"]
    prevalence = []
    for fraction in [.01, .001]:
        n = 100000
        anomalies = int(n * fraction)
        normal = n - anomalies
        tp, fp = int(.9 * anomalies), int(.01 * normal)
        prevalence.append({"population": n, "anomaly_fraction": fraction, "tpr": .9,
                           "fpr": .01, "tp": tp, "fp": fp, "precision": tp / (tp + fp)})
    raw = np.loadtxt(CSV, delimiter=",")
    twitch = {"rows": len(raw), "columns": raw.shape[1], "has_header": False,
              "column_zero": "total messages", "original_source": "ahaque/twitch-troll-detection",
              "two_feature_columns": [4, 5], "five_feature_columns": [4, 5, 6, 1, 8]}
    queries_two = np.array([[.6, .8], [.5, .2]])
    queries_five = np.array([[.1, .9, .1, 1., 0.], [.1, .9, .1, 0., .3],
                            [.1, .9, .1, .7, 0.]])
    for key, columns, queries in [
            ("two_features", [4, 5], queries_two),
            ("five_features", [4, 5, 6, 1, 8], queries_five)]:
        mu, cov = fit_gaussian(raw[:, columns])
        twitch[key] = {"mean": mu.tolist(), "covariance": cov.tolist(),
                       "queries": queries.tolist(),
                       "full": gaussian_scores(queries, mu, cov),
                       "diagonal": gaussian_scores(queries, mu, np.diag(np.diag(cov)))}
    rounded_mu = np.array([.29, .73])
    rounded_cov = np.diag([.04, .03])
    peak = gaussian_scores([rounded_mu], rounded_mu, rounded_cov)["density"][0]
    density_threshold = .5
    rounded = {"mean": rounded_mu.tolist(), "covariance": rounded_cov.tolist(),
               "queries": queries_two.tolist(),
               "scores": gaussian_scores(queries_two, rounded_mu, rounded_cov),
               "peak_density": peak, "density_threshold": density_threshold,
               "normal_rule": "density > threshold, equivalently q < q_threshold",
               "q_threshold": 2 * math.log(peak / density_threshold)}
    correlated_data = np.array([[-1, -1], [-.8, -1.2], [.8, 1.2], [1, 1]])
    cmu, ccov = fit_gaussian(correlated_data)
    cq = np.array([[1, 1], [1, -1]])
    correlation = {"data": correlated_data.tolist(), "mean": cmu.tolist(),
                   "covariance": ccov.tolist(), "determinant": float(np.linalg.det(ccov)),
                   "queries": cq.tolist(), "squared_euclidean": np.sum(cq ** 2, axis=1).tolist(),
                   "full": gaussian_scores(cq, cmu, ccov),
                   "diagonal": gaussian_scores(cq, cmu, np.diag(np.diag(ccov)))}
    clean = np.repeat([-1., 0., 1.], 33)
    polluted = np.append(clean, 10.)
    pollution = {"clean_rows": len(clean), "polluted_rows": len(polluted),
                 "added_values": [10.], "query": 3.5, "q_threshold": 9., "normal_rule": "q < 9"}
    for key, data in [("clean", clean), ("polluted", polluted)]:
        mu, var = float(data.mean()), float(data.var())
        q = (3.5 - mu) ** 2 / var
        pollution[key] = {"mean": mu, "variance_ml": var, "query_q": q, "anomaly": q >= 9}
    two_mode_data = np.array([-3.3, -2.7, 2.7, 3.3])
    pooled_mean, pooled_variance = float(two_mode_data.mean()), float(two_mode_data.var())
    queries = np.array([0., 3.])
    density_pooled = normal_density_1d(queries, pooled_mean, pooled_variance)
    density_two_modes = .5 * normal_density_1d(queries, -3, .09) + .5 * normal_density_1d(queries, 3, .09)
    two_modes = {"data": two_mode_data.tolist(), "pooled_mean": pooled_mean,
                 "pooled_variance_ml": pooled_variance, "component_means": [-3, 3],
                 "component_variances_ml": [.09, .09], "weights": [.5, .5],
                 "groups": [[-3.3, -2.7], [2.7, 3.3]], "fit_method": "given two groups; no EM",
                 "queries": queries.tolist(), "pooled_density": density_pooled.tolist(),
                 "mixture_density": density_two_modes.tolist()}
    tree_a = (6.5, (1.5, (.5, 1, 1), (2.5, 1, 1)), 1)
    tree_b = (.5, 1, (6.5, (1.5, 1, 2), 1))
    isolation_x = [0, 1, 2, 3, 10]
    h = np.array([[tree_path(x, tree_a), tree_path(x, tree_b)] for x in isolation_x])
    c5 = path_normalizer(5)
    isolation = {"points": isolation_x, "height_limit": 3,
                 "construction": "two specified trees; full sample of five points in each",
                 "tree_a": tree_a, "tree_b": tree_b, "path_normalizer_5": c5,
                 "leaf_size_two_correction": path_normalizer(2),
                 "paths": h.tolist(), "average_paths": h.mean(axis=1).tolist(),
                 "scores": (2 ** (-h.mean(axis=1) / c5)).tolist()}
    return {"probabilities": probabilities, "confidence_vs_density": scores,
            "confidence_head": {"penalty": penalty, "rows": head_rows},
            "uniform_ood_step": uniform_step, "operating_points": operating_points,
            "prevalence": prevalence, "twitch": twitch, "rounded_lecture_gaussian": rounded,
            "correlation": correlation, "pollution": pollution, "two_modes": two_modes,
            "isolation": isolation}

def make_figures(r):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    plt.rcParams.update({"font.family": "Microsoft JhengHei", "axes.unicode_minus": False,
                         "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    FIG.mkdir(parents=True, exist_ok=True)
    paths = []
    def save(fig, name):
        path = FIG / name
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        paths.append(str(path.relative_to(ROOT)).replace("\\", "/"))
    u, v = np.meshgrid(np.linspace(-6, 6, 240), np.linspace(-1.5, 6, 180))
    grid = np.column_stack([u.ravel(), v.ravel()])
    confidence = softmax(np.column_stack([grid[:, 0], -grid[:, 0]])).max(axis=1)
    ld = np.array(gaussian_scores(grid, [-1, 0], np.eye(2)*.25)["density"])
    rd = np.array(gaussian_scores(grid, [1, 0], np.eye(2)*.25)["density"])
    values = [confidence, -np.log(.5*(ld+rd)), grid[:, 1]**2/2]
    titles = ["分類信心：只看 u", "負對數密度：看 u、v", "重建 MSE：只剩 v 的誤差"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, values_one, title in zip(axes, values, titles):
        im = ax.pcolormesh(u, v, values_one.reshape(u.shape), shading="auto", cmap="viridis")
        fig.colorbar(im, ax=ax, fraction=.046, pad=.04)
        for label, row in zip("ABCD", r["confidence_vs_density"]["rows"]):
            x, y = row["point"]; ax.scatter(x, y, c="white", edgecolors="black", s=40)
            ax.annotate(label, (x, y), xytext=(5, 6), textcoords="offset points", color="white")
        ax.set(title=title, xlabel="u", ylabel="v", xlim=(-6,6), ylim=(-1.5,6))
    fig.tight_layout(); save(fig, "01-confidence-density.png")
    fig, ax = plt.subplots(figsize=(8, 4.4))
    c = np.linspace(.005, 1, 400)
    for row in r["confidence_head"]["rows"]:
        p = row["true_class_probability"]
        line, = ax.plot(c, confidence_loss(c, p, .1), label=f"正確類別 p={p}")
        ax.scatter(row["conditional_c_star"], row["loss_at_star"], color=line.get_color(), zorder=5)
    ax.set(xlabel="confidence c", ylabel="L(c)，固定 p 與 λ=0.1",
           title="能多靠自己的答案，最小值就越往右")
    ax.legend(); fig.tight_layout(); save(fig, "02-confidence-head.png")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    labels = ["全判正常", "原課低門檻", "原課高門檻", "全判異常"]
    for ax, key, title in zip(axes, ["cost_A", "cost_B"], ["誤報成本 100、漏報成本 1", "誤報成本 1、漏報成本 100"]):
        values = [row[key] for row in r["operating_points"]]
        ax.bar(range(4), values, color=["#a5b4c5","#2563eb","#0d9488","#a5b4c5"])
        ax.set_xticks(range(4), labels, rotation=15); ax.set(title=title, ylabel="總成本（對數刻度）", yscale="log")
        for i, val in enumerate(values): ax.text(i, val*1.12, str(val), ha="center")
        ax.set_ylim(1, max(values)*2)
    fig.tight_layout(); save(fig, "03-cost-operating-points.png")
    raw = np.loadtxt(CSV, delimiter=",")
    x = raw[:, [4,5]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(x[:,0], x[:,1], s=3, alpha=.2, color="#236a95")
    xx, yy = np.meshgrid(np.linspace(0,1,150), np.linspace(0,1,150))
    t = r["twitch"]["two_features"]
    den = np.array(gaussian_scores(np.column_stack([xx.ravel(),yy.ravel()]), t["mean"], t["covariance"])["density"]).reshape(xx.shape)
    axes[0].contour(xx,yy,den,levels=[.1,.5,1,2,3],colors="#c0392b",linewidths=1)
    axes[0].scatter([.6,.5],[.8,.2],c=["#f59e0b","#111827"],s=70,edgecolors="white")
    axes[0].set(xlabel="spam／全部訊息",ylabel="anarchy 非 START 按鍵／全部按鍵",title="公開 CSV：9,011 位玩家")
    axes[1].hist(x[:,0],bins=30,alpha=.65,label="spam",color="#2563eb")
    axes[1].hist(x[:,1],bins=30,alpha=.55,label="anarchy",color="#0d9488")
    axes[1].set(xlabel="特徵比例",ylabel="玩家數",title="比例 0.1 就是 10%");axes[1].legend()
    fig.tight_layout();save(fig,"04-twitch-two-features.png")
    fig, ax=plt.subplots(figsize=(8,4.5))
    t=r["twitch"]["five_features"]; xx=np.arange(3)
    for offset, name, color in [(-.18,"full","#2563eb"),(.18,"diagonal","#f59e0b")]:
        vals=t[name]["log_density"]
        ax.bar(xx+offset, vals, width=.36,label="完整協方差" if name=="full" else "只留對角線",color=color)
        for pos,val in zip(xx+offset,vals):ax.text(pos,val-.6 if val<0 else val+.2,f"{val:.2f}",ha="center",va="top" if val<0 else "bottom")
    ax.set_xticks(xx,["A：100% 跟多數","B：30% 最少數","C：70% 跟多數"])
    ax.set(ylabel="log density，越高越常見",title="相同五個特徵，保留相關性後的分數");ax.axhline(0,color="#94a3b8",lw=.7);ax.legend()
    ax.set_ylim(-27,4);fig.tight_layout();save(fig,"05-twitch-five-features.png")
    fig, axes=plt.subplots(1,2,figsize=(10,4.3))
    xx,yy=np.meshgrid(np.linspace(-2,2,220),np.linspace(-2,2,220)); grid=np.column_stack([xx.ravel(),yy.ravel()])
    cov=np.array(r["correlation"]["covariance"])
    for ax, matrix, title in zip(axes,[np.diag(np.diag(cov)),cov],["只留各自變異數","保留兩軸一起變動的方向"]):
        q=np.array(gaussian_scores(grid,[0,0],matrix)["q"]).reshape(xx.shape)
        ax.contour(xx,yy,q,levels=[1,2,5,10,25,100],colors="#2563eb")
        data=np.array(r["correlation"]["data"]);ax.scatter(data[:,0],data[:,1],c="#0d9488",s=35)
        ax.scatter([1,1],[1,-1],c=["#f59e0b","#dc2626"],s=65,marker="x")
        ax.set(xlabel="x1",ylabel="x2",title=title,xlim=(-2,2),ylim=(-2,2),aspect="equal")
    fig.tight_layout();save(fig,"06-correlation.png")
    fig, axes=plt.subplots(1,2,figsize=(11,4.2))
    xx=np.linspace(-4,11,500)
    for key,label,color in [("clean","99 筆乾淨資料","#2563eb"),("polluted","加一筆 10","#dc2626")]:
        p=r["pollution"][key];axes[0].plot(xx,normal_density_1d(xx,p["mean"],p["variance_ml"]),label=label,color=color)
        upper=p["mean"]+3*np.sqrt(p["variance_ml"]);axes[0].axvline(upper,color=color,ls="--",alpha=.8)
    axes[0].axvline(3.5,color="#111827",lw=1);axes[0].set(xlabel="x",ylabel="密度",title="1% 污染把三倍標準差邊界推遠");axes[0].legend()
    xx=np.linspace(-6,6,500);m=r["two_modes"]
    axes[1].plot(xx,normal_density_1d(xx,0,m["pooled_variance_ml"]),label="單一高斯",color="#f59e0b")
    axes[1].plot(xx,.5*normal_density_1d(xx,-3,.09)+.5*normal_density_1d(xx,3,.09),label="已知兩群的混合",color="#2563eb")
    axes[1].scatter(m["data"],np.zeros(4),marker="|",s=120,c="#111827")
    axes[1].set(xlabel="x",ylabel="密度",title="兩個常見群，中間卻沒有資料");axes[1].legend()
    fig.tight_layout();save(fig,"07-pollution-two-modes.png")
    fig,axes=plt.subplots(1,2,figsize=(10,4.2))
    iso=r["isolation"];xx=np.arange(5);h=np.array(iso["paths"])
    axes[0].bar(xx-.18,h[:,0],width=.36,label="樹 A");axes[0].bar(xx+.18,h[:,1],width=.36,label="樹 B")
    axes[0].set_xticks(xx,[str(v) for v in iso["points"]]);axes[0].set(xlabel="資料值",ylabel="路徑長度（含葉節點補償）",title="10 很快就被切開");axes[0].legend()
    axes[1].bar(xx,iso["scores"],color=["#94a3b8"]*4+["#dc2626"])
    axes[1].set_xticks(xx,[str(v) for v in iso["points"]]);axes[1].set(xlabel="資料值",ylabel="2^(-平均路徑／c(5))",title="兩棵指定樹的異常分數",ylim=(0,1))
    for i,val in enumerate(iso["scores"]):axes[1].text(i,val+.02,f"{val:.3f}",ha="center")
    fig.tight_layout();save(fig,"08-isolation-paths.png")
    return paths

def main():
    r=build_results()
    r["figures"]=make_figures(r)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"results.json").write_text(json.dumps(r,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"output":str(OUT/"results.json"),"twitch_rows":r["twitch"]["rows"],
                      "twitch_five_log_density":r["twitch"]["five_features"]["full"]["log_density"],
                      "figures":r["figures"]},ensure_ascii=False,indent=2))

if __name__=="__main__":
    main()
