"""2025 評估課：規則順序、ARC、Bradley–Terry 與風格控制的可重算例子。"""
from pathlib import Path
from dataclasses import dataclass, asdict
from collections import Counter
from itertools import permutations
import argparse
import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": ["Microsoft JhengHei", "DejaVu Sans"],
                     "font.size": 12, "axes.unicode_minus": False})
COLORS = ["#000000", "#0074D9", "#FF4136", "#2ECC40", "#FFDC00",
          "#AAAAAA", "#F012BE", "#FF851B", "#7FDBFF", "#870C25"]
CMAP = ListedColormap(COLORS)
NORM = BoundaryNorm(np.arange(-.5, 10.5, 1), CMAP.N)

@dataclass
class Config:
    rule_count: int = 4
    counts: tuple = (800, 200, 200, 200)
    wins: tuple = (600, 100, 50, 20)
    lengths: tuple = (300, 100)
    error_cell: tuple = (0, 0)
    seed: int = 25
    bootstrap_rounds: int = 300

def save(fig, folder, name):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / (name + ".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

def grid(ax, values, title="", digits=True):
    a = np.array(values, dtype=int)
    ax.imshow(a, cmap=CMAP, norm=NORM, interpolation="nearest")
    ax.set_title(title, pad=12)
    ax.set_xticks(np.arange(-.5, a.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-.5, a.shape[0], 1), minor=True)
    ax.grid(which="minor", color="#555555", linewidth=.65)
    ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
    if digits and max(a.shape) <= 12:
        for (r, c), v in np.ndenumerate(a):
            ax.text(c, r, str(v), ha="center", va="center",
                    color="white" if v in [0, 1, 9] else "black", fontsize=12)

def apply_rules(order, repeat):
    known = {0}; trace = [sorted(known)]; scans = 0
    while True:
        old = set(known)
        for rule in order:
            if rule in known:
                known.add(rule + 1)
        scans += 1; trace.append(sorted(known))
        if not repeat or known == old or len(known) == len(order) + 1:
            break
    return known, scans, trace

def rules_example(cfg, figdir):
    orders = list(permutations(range(cfg.rule_count)))
    single = []; closure = []; scans = []
    for order in orders:
        a, _, _ = apply_rules(order, False)
        b, k, _ = apply_rules(order, True)
        single.append(cfg.rule_count in a); closure.append(cfg.rule_count in b); scans.append(k)
    forward = apply_rules(tuple(range(cfg.rule_count)), True)
    backward = apply_rules(tuple(reversed(range(cfg.rule_count))), True)
    counts = dict(sorted(Counter(scans).items()))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(["只掃一遍", "反覆套用規則"], [sum(single), sum(closure)], color=["#d36a43", "#187f87"])
    axes[0].set_ylabel(f"成功的排列數／{len(orders)}")
    axes[0].set_ylim(0, len(orders)*1.16)
    for i, value in enumerate([sum(single), sum(closure)]):
        axes[0].text(i, value+len(orders)*.025, str(value), ha="center")
    axes[1].bar([str(k) for k in counts], list(counts.values()), color="#486d9b")
    axes[1].set_xlabel("推出最後一個結論需要掃幾遍")
    axes[1].set_ylabel("排列數")
    fig.suptitle(f"{cfg.rule_count} 條連鎖規則的全部 {len(orders)} 種排列")
    fig.tight_layout()
    save(fig, figdir, "rule-pass-order")
    return {"rule_count": cfg.rule_count, "permutations": len(orders),
            "single_pass_success": sum(single), "repeated_success": sum(closure),
            "successful_scan_histogram": counts, "forward_trace": forward[2],
            "backward_trace": backward[2]}

def components(values, connectivity=8):
    a = np.array(values, dtype=int); seen = set(); groups = []
    offsets = [(dr,dc) for dr in [-1,0,1] for dc in [-1,0,1]
               if (dr or dc) and (connectivity == 8 or abs(dr)+abs(dc) == 1)]
    for r in range(a.shape[0]):
        for c in range(a.shape[1]):
            if a[r,c] == 0 or (r,c) in seen: continue
            color = int(a[r,c]); todo = [(r,c)]; seen.add((r,c)); cells = []
            while todo:
                u,v = todo.pop(); cells.append((u,v))
                for dr,dc in offsets:
                    q = (u+dr,v+dc)
                    if 0 <= q[0] < a.shape[0] and 0 <= q[1] < a.shape[1] and q not in seen and a[q] == color:
                        seen.add(q); todo.append(q)
            lo = np.min(cells, axis=0); hi = np.max(cells, axis=0)
            crop = np.zeros(tuple(hi-lo+1), dtype=int)
            for u,v in cells: crop[u-lo[0],v-lo[1]] = color
            groups.append({"color":color, "box":[int(lo[0]),int(lo[1]),int(hi[0]),int(hi[1])],
                           "shape":crop.tolist()})
    return groups

def common_shape(values):
    groups = components(values, 8)
    keys = [tuple(map(tuple, g["shape"])) for g in groups]
    counts = Counter(keys)
    pattern = counts.most_common(1)[0][0]
    return np.array(pattern, dtype=int), groups, counts

def arc_common_example(cfg, figdir):
    task = json.loads((ROOT/"sources/code/eval-pitfalls2025/39a8645d.json").read_text(encoding="utf-8"))
    pairs = task["train"] + task["test"]
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.7))
    rows = []
    for i, pair in enumerate(pairs):
        pred, groups, counts = common_shape(pair["input"])
        title = f"示範 {i+1}" if i < 3 else "官方檔的 test"
        grid(axes[0,i], pair["input"], title+"：輸入", False)
        grid(axes[1,i], pred, "取出出現最多的小圖樣")
        rows.append({"split":"train" if i<3 else "test",
                     "index":i if i<3 else 0,
                     "components":groups,
                     "frequencies":[{"shape":[list(r) for r in k],"count":v} for k,v in counts.items()],
                     "predicted":pred.tolist(),"expected":pair["output"],
                     "exact":pred.tolist()==pair["output"],
                     "components_4":len(components(pair["input"],4)),
                     "components_8":len(groups)})
    fig.tight_layout()
    save(fig, figdir, "arc-most-common")
    return {"task_id":"39a8645d","rows":rows}

def diagonal_expand(values):
    a = np.array(values,dtype=int); h,w = a.shape
    out = np.zeros((2*h,2*w),dtype=int)
    diagonals = {c-r for r,c in np.argwhere(a!=0)}
    for r in range(h):
        for c in range(w):
            if a[r,c] != 0:
                out[2*r:2*r+2,2*c:2*c+2] = a[r,c]
            elif c-r in diagonals:
                out[2*r,2*c] = 1; out[2*r+1,2*c+1] = 1
    return out

def arc_expand_example(cfg, figdir):
    task = json.loads((ROOT/"sources/code/eval-pitfalls2025/f0afb749.json").read_text(encoding="utf-8"))
    rows=[]
    for split in ["train","test"]:
        for i,pair in enumerate(task[split]):
            out = diagonal_expand(pair["input"])
            rows.append({"split":split,"index":i,"input":pair["input"],
                         "predicted":out.tolist(),"exact":out.tolist()==pair["output"]})
    inp=np.array(task["test"][0]["input"]); out=diagonal_expand(inp)
    expanded=np.repeat(np.repeat(inp,2,axis=0),2,axis=1)
    fig,axes=plt.subplots(1,3,figsize=(11,4))
    grid(axes[0],inp,"原提示的 3×3 輸入")
    grid(axes[1],expanded,"有色格先放大成 2×2")
    grid(axes[2],out,"沿相同 c−r 的對角線補 1")
    fig.tight_layout();save(fig,figdir,"arc-diagonal-expand")
    return {"task_id":"f0afb749","rows":rows,
            "test_input":inp.tolist(),"test_output":out.tolist(),
            "diagonal_offsets":sorted({int(c-r) for r,c in np.argwhere(inp!=0)})}

def exact(pred,target):
    return np.array(pred).shape==np.array(target).shape and np.array_equal(pred,target)

def scoring_example(cfg, figdir):
    task=json.loads((ROOT/"sources/code/eval-pitfalls2025/f0afb749.json").read_text(encoding="utf-8"))
    target=np.array(task["test"][0]["output"])
    wrong=target.copy();r,c=cfg.error_cell;wrong[r,c]=(int(wrong[r,c])+1)%10
    black=np.zeros_like(target)
    preds=[target,wrong,black]
    cells=[float((p==target).mean()) for p in preds]
    full=[int(exact(p,target)) for p in preds]
    # 教學用三題、每題兩個 test grid；每格序列依序代表第 1、2、3 次嘗試。
    attempts=[
        [[False,True,False],[True,False,False]],
        [[True,False,False],[False,False,False]],
        [[False,False,True],[False,True,False]],
    ]
    per_k={}
    for k in [1,2,3]:
        solved=[[any(test[:k]) for test in task] for task in attempts]
        per_k[str(k)]={"test_grids_solved":sum(map(sum,solved)),
                       "test_grids_total":6,"tasks_solved":sum(all(t) for t in solved),
                       "tasks_total":3}
    fig,axes=plt.subplots(2,3,figsize=(11,7))
    names=["完整正解","改錯一格","全部填 0"]
    for i in range(3):
        grid(axes[0,i],preds[i],names[i])
        axes[1,i].bar(["逐格吻合","整張答對"],[cells[i],full[i]],color=["#387d9b","#b85637"])
        axes[1,i].set_ylim(0,1.16)
        for j,v in enumerate([cells[i],full[i]]):axes[1,i].text(j,v+.03,f"{v:.2%}",ha="center")
    fig.tight_layout();save(fig,figdir,"grid-scoring")
    return {"target":target.tolist(),"wrong":wrong.tolist(),"error_cell":list(cfg.error_cell),
            "cell_accuracies":cells,"whole_grid":[int(x) for x in full],
            "wrong_dimensions_exact":exact(target[:-1],target),"attempts":attempts,"by_attempt_limit":per_k}

def sigmoid(x):
    return 1/(1+np.exp(-np.array(x,dtype=float)))

def rating_example(cfg,figdir):
    probs=np.array([.5,.75,.9])
    log_odds=np.log(probs/(1-probs))
    native=400*log_odds;elo=400/math.log(10)*log_odds
    d=np.linspace(-600,600,241)
    fig,ax=plt.subplots(figsize=(8,4.5))
    ax.plot(d,sigmoid(d/400),label="投影片：sigmoid(分差 / 400)",lw=2)
    ax.plot(d,sigmoid(math.log(10)*d/400),label="base 10：sigmoid(ln 10 × 分差 / 400)",lw=2)
    ax.axhline(.5,color="#888",ls=":");ax.axvline(0,color="#888",ls=":")
    ax.set(xlabel="各自刻度中的分差",ylabel="預測勝率",ylim=(0,1))
    ax.legend(fontsize=10);fig.tight_layout();save(fig,figdir,"ratings-scale")
    return {"probabilities":probs.tolist(),"slide_exp400_differences":native.tolist(),
            "base10_400_differences":elo.tolist(),"delta400_slide":float(sigmoid(1)),
            "delta400_base10":float(sigmoid(math.log(10)))}

def style_table(cfg):
    a,b=cfg.lengths;ratio=(a-b)/(a+b)
    X=np.array([[1,ratio,1],[1,ratio,-1],[1,-ratio,1],[1,-ratio,-1]],dtype=float)
    n=np.array(cfg.counts,dtype=float);wins=np.array(cfg.wins,dtype=float)
    return X,n,wins

def fit_binomial(X,n,wins,steps=100):
    theta=np.zeros(X.shape[1]);history=[]
    for _ in range(steps):
        logits=X@theta;p=sigmoid(logits)
        loss=float(np.sum(n*np.logaddexp(0,logits)-wins*logits)/n.sum())
        history.append(loss)
        gradient=X.T@(n*p-wins)
        hessian=X.T@((n*p*(1-p))[:,None]*X)
        step=np.linalg.solve(hessian,gradient)
        theta-=step
        if np.max(np.abs(step))<1e-11:break
    return theta,history

def style_example(cfg,figdir):
    X,n,wins=style_table(cfg);theta,history=fit_binomial(X,n,wins)
    raw=float(wins.sum()/n.sum());adjusted=float(sigmoid(theta[0]))
    probs=sigmoid(X@theta)
    fig,axes=plt.subplots(1,2,figsize=(11,4.6))
    labels=["長、多標題","長、少標題","短、多標題","短、少標題"]
    observed = wins / n
    axes[0].bar(labels,observed,color="#347f8b")
    for i,(w,nn) in enumerate(zip(wins,n)):axes[0].text(i,observed[i]+.02,f"{int(w)}/{int(nn)}",ha="center",fontsize=11)
    axes[0].set(ylim=(0,1),ylabel="A 的票表勝率")
    axes[0].tick_params(axis="x",labelrotation=15)
    axes[1].bar(["依票數加總","指定兩項差值皆 0"],[raw,adjusted],color=["#b8633b","#4e6ea3"])
    for i,v in enumerate([raw,adjusted]):axes[1].text(i,v+.025,f"{v:.2%}",ha="center")
    axes[1].axhline(.5,color="#777",ls=":")
    axes[1].set(ylim=(0,1),ylabel="A 勝率")
    fig.tight_layout();save(fig,figdir,"style-votes")
    return {"feature_columns":["model_A_minus_B","length_ratio","header_ratio"],
            "X":X.tolist(),"counts":n.astype(int).tolist(),"wins":wins.astype(int).tolist(),
            "observed_rates":(wins/n).tolist(),"fitted_rates":probs.tolist(),
            "theta":theta.tolist(),"loss_history":history,"raw_win_rate":raw,
            "equal_style_win_rate":adjusted,"elo_delta":float(400/math.log(10)*theta[0]),
            "rank":int(np.linalg.matrix_rank(X))}

def identifiability_example(cfg,figdir):
    X,n,wins=style_table(cfg);theta,_=fit_binomial(X,n,wins)
    second=theta.copy();second[0]+=1;second[1]-=1/X[0,1]
    logits1=X@theta;logits2=X@second
    fig,ax=plt.subplots(figsize=(9,4.4));idx=np.arange(4)
    ax.plot(idx,sigmoid(logits1),"o-",label="一組係數",lw=2)
    ax.plot(idx,sigmoid(logits2),"s--",label="模型項 +1、長度項相應改動",lw=2)
    ax.set_xticks(idx,["長、多標題","長、少標題","短、多標題","短、少標題"])
    ax.axvspan(-.1,.1,color="#a7c4ce",alpha=.25)
    ax.set(ylim=(0,1),ylabel="預測 A 勝率",title="在第一組，兩套係數給出相同預測")
    ax.legend(fontsize=10);fig.tight_layout();save(fig,figdir,"style-identifiability")
    return {"theta_one":theta.tolist(),"theta_two":second.tolist(),
            "predictions_one":sigmoid(logits1).tolist(),"predictions_two":sigmoid(logits2).tolist(),
            "one_group_rank":int(np.linalg.matrix_rank(X[:1])),
            "all_groups_rank":int(np.linalg.matrix_rank(X)),
            "equal_style_two":float(sigmoid(second[0]))}

def bootstrap_example(cfg,figdir):
    X,n,wins=style_table(cfg);theta,_=fit_binomial(X,n,wins)
    rng=np.random.default_rng(cfg.seed)
    # 固定四組樣本數，按各組觀測勝率重抽二項票數。
    draws=[]
    for _ in range(cfg.bootstrap_rounds):
        sampled=rng.binomial(n.astype(int),wins/n)
        t,_=fit_binomial(X,n,sampled)
        draws.append(float(sigmoid(t[0])))
    ci=np.quantile(draws,[.025,.975]).tolist()
    fig,ax=plt.subplots(figsize=(8,4))
    ax.hist(draws,bins=25,color="#4e7d94",edgecolor="white")
    ax.axvline(float(sigmoid(theta[0])),color="#b84b31",lw=2,label="原票表的估計")
    for v in ci:ax.axvline(v,color="#555",ls="--")
    ax.set(xlabel="同風格條件下 A 的預測勝率",ylabel="重抽次數",
           title=f"固定組別的 {cfg.bootstrap_rounds} 次二項重抽樣")
    ax.legend();fig.tight_layout();save(fig,figdir,"style-bootstrap")
    return {"seed":cfg.seed,"rounds":cfg.bootstrap_rounds,"ci_025_975":ci,"values":draws,
            "method":"fixed-stratum binomial parametric bootstrap at observed group rates"}

def proxy_example(cfg,figdir):
    q=np.array([1,.8,.1]);style=np.array([0,.3,1])
    X,n,wins=style_table(cfg);theta,_=fit_binomial(X,n,wins)
    alpha=np.linspace(0,1,101)
    scores=q[None,:]+alpha[:,None]*theta[1]*style[None,:]
    chosen=scores.argmax(1)
    thresholds=[float((q[0]-q[1])/(theta[1]*(style[1]-style[0]))),
                float((q[1]-q[2])/(theta[1]*(style[2]-style[1])))]
    fig,axes=plt.subplots(1,2,figsize=(11,4.4))
    for i,name in enumerate(["答案 A","答案 B","答案 C"]):axes[0].plot(alpha,scores[:,i],label=name)
    axes[0].set(xlabel="風格項的權重 α",ylabel="示範選擇分數");axes[0].legend()
    axes[1].plot(alpha,q[chosen],lw=2,color="#b35c3b")
    axes[1].set(xlabel="風格項的權重 α",ylabel="被選答案的內容分",ylim=(0,1.1))
    fig.tight_layout();save(fig,figdir,"proxy-objective")
    return {"content_quality":q.tolist(),"style_feature":style.tolist(),"style_coefficient":float(theta[1]),
            "alpha":alpha.tolist(),"scores":scores.tolist(),"chosen":chosen.tolist(),"switches":thresholds,
            "chosen_at_0":int(chosen[0]),"chosen_at_1":int(chosen[-1])}

def run_all(cfg=None,outdir=None,figdir=None):
    cfg=cfg or Config()
    outdir=Path(outdir or ROOT/"experiments/eval_pitfalls2025")
    figdir=Path(figdir or ROOT/"assets/experiments/eval-pitfalls2025")
    result={"parameters":asdict(cfg)}
    jobs=[("rule_order",rules_example),("arc_common",arc_common_example),
          ("arc_expand",arc_expand_example),("grid_scoring",scoring_example),
          ("rating_scale",rating_example),("style",style_example),
          ("identifiability",identifiability_example),("bootstrap",bootstrap_example),("proxy",proxy_example)]
    for key,fn in jobs:result[key]=fn(cfg,figdir)
    outdir.mkdir(parents=True,exist_ok=True)
    (outdir/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--outdir");p.add_argument("--figdir");p.add_argument("--variant",action="store_true")
    args=p.parse_args()
    cfg=Config(rule_count=5,counts=(400,400,400,400),wins=(300,200,100,40),
               lengths=(500,100),error_cell=(0,1),seed=31,bootstrap_rounds=200) if args.variant else Config()
    r=run_all(cfg,args.outdir,args.figdir)
    print(json.dumps({"rules":r["rule_order"],"style":r["style"],"ci":r["bootstrap"]["ci_025_975"],
                      "arc_exact":[x["exact"] for x in r["arc_common"]["rows"]],
                      "expand_exact":[x["exact"] for x in r["arc_expand"]["rows"]],
                      "grid":r["grid_scoring"]["cell_accuracies"],"proxy_switches":r["proxy"]["switches"]},ensure_ascii=False))
