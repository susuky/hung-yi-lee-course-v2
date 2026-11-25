"""Lifelong Learning (6/7), 2019: evaluation, GEM and A-GEM.
All numerical examples are teaching experiments. The notebook contains the
function definitions, runs on CPU, and draws figures from its own parameters.
"""
from pathlib import Path
from itertools import combinations
import inspect
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]

def evaluation(matrix):
    """Rows: initialization then after tasks 1..T; columns: test tasks 1..T."""
    r = np.asarray(matrix, dtype=float)
    t = r.shape[1]
    bwt_terms = r[t, :t-1] - np.array([r[j, j-1] for j in range(1, t)])
    fwt_terms = np.array([r[j-1, j-1] - r[0, j-1] for j in range(2, t+1)])
    return {"ACC": float(r[-1].mean()), "BWT": float(bwt_terms.mean()),
            "FWT": float(fwt_terms.mean()), "BWT_terms": bwt_terms.tolist(),
            "FWT_terms": fwt_terms.tolist()}

def project_gem(g, old_gradients):
    """Exact Euclidean projection for this three-task experiment (<=2 rows).
    The candidate vector and all rows use the same sign convention.
    Solve min_z .5||z-g||² subject to H z >= 0, with gamma=0.
    """
    g = np.asarray(g, dtype=float)
    h = np.asarray(old_gradients, dtype=float).reshape(-1, len(g))
    if len(h) == 0 or np.min(h @ g) >= -1e-12:
        return g.copy()
    candidates = [np.zeros_like(g)]
    for size in range(1, len(h)+1):
        for subset in combinations(range(len(h)), size):
            a = h[list(subset)]
            v = np.linalg.lstsq(a @ a.T, -(a @ g), rcond=None)[0]
            z = g + a.T @ v
            if np.min(v) >= -1e-10 and np.min(h @ z) >= -1e-10:
                candidates.append(z)
    return min(candidates, key=lambda z: float(np.sum((z-g)**2)))

def project_agem(g, reference):
    g, reference = np.asarray(g, float), np.asarray(reference, float)
    dot = float(g @ reference)
    return g.copy() if dot >= 0 else g - dot / (reference @ reference) * reference

def hand_losses(theta):
    x, y = np.asarray(theta, float)
    return np.array([.5*(x-1)**2, .5*(x-y-1)**2,
                     .5*((x+1)**2+(y-2)**2)])

def hand_projection(lr=.1):
    theta = np.zeros(2)
    direction = np.array([-1., 2.])
    old_directions = np.array([[1., 0.], [1., -1.]])
    projected = project_gem(direction, old_directions)
    first = project_gem(direction, old_directions[:1])
    sequential = project_gem(first, old_directions[1:])
    return {
        "theta": theta.tolist(), "new_negative_gradient": direction.tolist(),
        "old_negative_gradients": old_directions.tolist(),
        "projected": projected.tolist(), "dot_before": (old_directions @ direction).tolist(),
        "dot_after": (old_directions @ projected).tolist(),
        "half_squared_distance": float(.5*np.sum((projected-direction)**2)),
        "project_first_only": first.tolist(), "one_sweep": sequential.tolist(),
        "one_sweep_half_squared_distance": float(.5*np.sum((sequential-direction)**2)),
        "lr": lr, "loss_before": hand_losses(theta).tolist(),
        "unprojected_theta": (lr*direction).tolist(),
        "unprojected_loss": hand_losses(lr*direction).tolist(),
        "projected_theta": (lr*projected).tolist(),
        "projected_loss": hand_losses(lr*projected).tolist(),
        "old1_direction_after_step": [float(1-lr*projected[0]), 0.],
    }

def agem_example():
    g = np.array([-1., 1.])
    h = np.array([[1., 0.], [-1., 2.]])
    ref = h.mean(axis=0)
    a, exact = project_agem(g, ref), project_gem(g, h)
    return {"direction": g.tolist(), "old_directions": h.tolist(),
            "reference": ref.tolist(), "reference_dot": float(ref@g),
            "agem": a.tolist(), "agem_old_dots": (h@a).tolist(),
            "gem": exact.tolist(), "gem_old_dots": (h@exact).tolist()}

def make_tasks(seed=19, train_per_task=128, test_per_task=200, noise=.65):
    """Balanced two-class Gaussian domains; a shared three-parameter logit."""
    rng = np.random.default_rng(seed)
    centers = np.array([[1., 2.], [1., -2.], [2., 0.]])
    tasks = []
    for center in centers:
        parts = []
        for count in (train_per_task, test_per_task):
            y = np.tile([0., 1.], count//2)
            x = (2*y-1)[:, None] * center + rng.normal(0., noise, (count, 2))
            order = rng.permutation(count)
            parts.append((np.column_stack([x[order], np.ones(count)]), y[order]))
        tasks.append({"center": center.tolist(), "train_x": parts[0][0],
                      "train_y": parts[0][1], "test_x": parts[1][0], "test_y": parts[1][1]})
    return tasks

def logistic_loss_gradient(theta, x, y):
    logit = x @ theta
    p = 1/(1+np.exp(-logit))
    loss = np.mean(np.logaddexp(0, logit)-y*logit)
    return float(loss), x.T @ (p-y)/len(y)

def accuracy(theta, task):
    return float(np.mean((task["test_x"] @ theta >= 0) == task["test_y"]))

def run_stream(tasks, method="gem", memory_per_task=16, reference_batch=16, lr=.2, seed=23):
    rng = np.random.default_rng(seed)
    theta = np.random.default_rng(7).normal(0, .05, 3)
    r = [[accuracy(theta, task) for task in tasks]]
    memories, trace = [], []
    gradient_calls = 0
    old_sample_presentations = 0
    for task_index, task in enumerate(tasks):
        x, y = task["train_x"], task["train_y"]
        for offset in range(0, len(y), 8):
            loss, g = logistic_loss_gradient(theta, x[offset:offset+8], y[offset:offset+8])
            gradient_calls += 1
            old_losses, old_gradients = [], []
            # Full-memory diagnostics; training gradient calls are counted below.
            for mx, my in memories:
                old_loss, old_g = logistic_loss_gradient(theta, mx, my)
                old_losses.append(old_loss)
                old_gradients.append(old_g)
            if method == "gem" and memories:
                h = np.array(old_gradients)
                used = project_gem(g, h)
                gradient_calls += len(memories)
                old_sample_presentations += sum(len(my) for _, my in memories)
                reference = None
            elif method == "agem" and memories:
                mx = np.concatenate([a for a, _ in memories])
                my = np.concatenate([b for _, b in memories])
                chosen = rng.choice(len(my), min(reference_batch, len(my)), replace=False)
                _, reference = logistic_loss_gradient(theta, mx[chosen], my[chosen])
                used = project_agem(g, reference)
                gradient_calls += 1
                old_sample_presentations += len(chosen)
            else:
                used, reference = g.copy(), None
            theta_before = theta.copy()
            theta -= lr*used
            trace.append({
                "task": task_index+1, "batch": offset//8+1, "new_loss_before": loss,
                "theta_before": theta_before.tolist(), "theta_after": theta.tolist(),
                "gradient": g.tolist(), "used_gradient": used.tolist(),
                "old_gradients": [v.tolist() for v in old_gradients],
                "reference_gradient": None if reference is None else reference.tolist(),
                "old_dots_before": [float(v@g) for v in old_gradients],
                "old_dots_after": [float(v@used) for v in old_gradients],
                "old_loss_before": old_losses,
                "old_loss_after": [logistic_loss_gradient(theta, mx, my)[0] for mx,my in memories],
                "new_loss_after": logistic_loss_gradient(theta, x[offset:offset+8], y[offset:offset+8])[0],
                "projected": bool(np.max(np.abs(used-g)) > 1e-10),
            })
        memories.append((x[-memory_per_task:].copy(), y[-memory_per_task:].copy()))
        r.append([accuracy(theta, t) for t in tasks])
    return {"matrix": r, "metrics": evaluation(r), "theta": theta.tolist(), "trace": trace,
            "memory_per_task": memory_per_task, "stored_examples": sum(len(y) for _,y in memories),
            "training_gradient_calls": gradient_calls,
            "current_sample_presentations": sum(len(t["train_y"]) for t in tasks),
            "old_sample_presentations": old_sample_presentations,
            "projection_count": sum(t["projected"] for t in trace)}

def gradient_check(tasks, eps=1e-6):
    theta = np.array([.2, -.3, .1])
    x, y = tasks[0]["train_x"][:8], tasks[0]["train_y"][:8]
    loss, analytic = logistic_loss_gradient(theta, x, y)
    numeric = []
    for j in range(3):
        e = np.eye(3)[j]*eps
        numeric.append((logistic_loss_gradient(theta+e, x, y)[0] -
                        logistic_loss_gradient(theta-e, x, y)[0])/(2*eps))
    return {"loss": loss, "analytic": analytic.tolist(), "finite_difference": numeric,
            "max_error": float(np.max(np.abs(analytic-numeric)))}

def plot_matrix(matrix):
    r = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(6.4, 4.8), constrained_layout=True)
    ax.imshow(r, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    for i in range(r.shape[0]):
        for j in range(r.shape[1]):
            ax.text(j, i, f"{100*r[i,j]:.1f}%", ha="center", va="center",
                    color="white" if r[i,j]>.7 else "#17212b")
    ax.set(xticks=range(r.shape[1]), xticklabels=[f"Test {j+1}" for j in range(r.shape[1])],
           yticks=range(r.shape[0]), yticklabels=["Init"]+[f"After {j+1}" for j in range(r.shape[1])])
    m = evaluation(r)
    if abs(m['BWT']) < 1e-12: m['BWT'] = 0.
    ax.set_title(f"ACC {100*m['ACC']:.2f}% | BWT {100*m['BWT']:+.2f} pp | FWT {100*m['FWT']:+.2f} pp")
    return fig

def plot_projection(hand):
    fig, ax = plt.subplots(figsize=(6.7, 5.5), constrained_layout=True)
    xx, yy = np.meshgrid(np.linspace(-2,3,200), np.linspace(-1.8,3,200))
    ax.contourf(xx, yy, ((xx>=0)&(xx-yy>=0)).astype(int),
                levels=[-.5,.5,1.5], colors=["#f5f5f5","#d6efe0"])
    ax.axvline(0, color="#567", lw=1); ax.plot([-1.8,3],[-1.8,3], color="#567", lw=1)
    for value, color, label, delta in [
        (hand["new_negative_gradient"],"#c94343","new d",(-.2,.1)),
        (hand["old_negative_gradients"][0],"#317bc3","old d1",(.07,-.23)),
        (hand["old_negative_gradients"][1],"#427a41","old d2",(.07,-.2)),
        (hand["projected"],"#7b38a6","GEM d'",(.08,.05)),
        (hand["one_sweep"],"#cc8b1d","one sweep",(.08,.05))]:
        ax.annotate("",xy=value,xytext=(0,0),arrowprops={"arrowstyle":"->","lw":2.6,"color":color})
        ax.text(value[0]+delta[0],value[1]+delta[1],label,color=color)
    a,b=hand["new_negative_gradient"],hand["projected"]
    ax.plot([a[0],b[0]],[a[1],b[1]],":",color="#7b38a6")
    ax.scatter([b[0]],[b[1]],s=75,color="#7b38a6",edgecolors="white",zorder=8)
    ax.text(1.5,-1.4,"feasible: dx >= 0, dx >= dy",fontsize=9,ha="center")
    ax.set(xlim=(-1.6,2.6),ylim=(-1.8,2.6),xlabel="parameter 1 direction",ylabel="parameter 2 direction",
           title="GEM selects the nearest point in the feasible region",aspect="equal")
    return fig

def plot_agem(case):
    fig, ax = plt.subplots(figsize=(6.3,4.5),constrained_layout=True)
    values=np.array([case["agem_old_dots"],case["gem_old_dots"]])
    x=np.arange(2)
    ax.bar(x-.18,values[0],.36,label="A-GEM",color="#c46e45")
    ax.bar(x+.18,values[1],.36,label="GEM",color="#4678b5")
    ax.axhline(0,color="#333",lw=1)
    ax.set(xticks=x,xticklabels=["old task 1","old task 2"],ylabel="old direction dot chosen direction",
           title="A nonnegative average can contain a negative task")
    ax.legend()
    return fig

def plot_domains(tasks, arms, memory_per_task):
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),sharex=True,sharey=True,constrained_layout=True)
    colors={"naive":"#c56c3a","gem":"#347c60","agem":"#5657a5"}
    for i,(ax,task) in enumerate(zip(axes,tasks)):
        x,y=task["train_x"],task["train_y"]
        ax.scatter(x[:,0],x[:,1],c=y,cmap="coolwarm",s=13,alpha=.45,vmin=0,vmax=1)
        ax.scatter(x[-memory_per_task:,0],x[-memory_per_task:,1],s=75,facecolors="none",
                   edgecolors="#111",linewidths=.8,label="saved memory")
        for method,arm in arms.items():
            w=np.array(arm["theta"]); xx=np.linspace(-4,4,80)
            if abs(w[1])>1e-8:
                ax.plot(xx,-(w[0]*xx+w[2])/w[1],color=colors[method],label=method.upper(),
                        linewidth=2.6 if method=="gem" else 1.7,linestyle="--" if method=="agem" else "-")
        ax.set(xlim=(-4,4),ylim=(-4,4),title=f"Task {i+1}: {memory_per_task} saved examples",
               xlabel="x1",ylabel="x2")
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=4)
    return fig

def plot_stream_matrices(arms):
    fig,axes=plt.subplots(1,3,figsize=(11,4),constrained_layout=True)
    for ax,(method,arm) in zip(axes,arms.items()):
        r=np.array(arm["matrix"]);ax.imshow(r,vmin=0,vmax=1,cmap="Blues",aspect="auto")
        for i in range(4):
            for j in range(3):
                ax.text(j,i,f"{r[i,j]*100:.1f}",ha="center",va="center",
                        color="white" if r[i,j]>.7 else "#17212b")
        ax.set(xticks=range(3),xticklabels=["T1","T2","T3"],yticks=range(4),
               yticklabels=["Init","After 1","After 2","After 3"])
        m=arm["metrics"]
        ax.set_title(f"{method.upper()}\nACC {m['ACC']*100:.2f}%  BWT {m['BWT']*100:+.2f} pp")
    return fig

def plot_task_curves(arms):
    fig,axes=plt.subplots(1,3,figsize=(11,3.7),sharey=True,constrained_layout=True)
    for j,ax in enumerate(axes):
        for method,arm in arms.items():
            ax.plot(range(4),100*np.array(arm["matrix"])[:,j],
                    color={"naive":"#c56c3a","gem":"#347c60","agem":"#5657a5"}[method],
                    marker={"naive":"o","gem":"s","agem":"x"}[method],
                    linestyle="--" if method=="agem" else "-",label=method.upper())
        ax.set(xticks=range(4),xticklabels=["Init","After 1","After 2","After 3"],
               ylim=(0,103),title=f"One fixed test task: {j+1}",ylabel="accuracy (%)")
    axes[-1].legend(loc="lower right")
    return fig

def make_notebook():
    import nbformat as nbf
    cells=[]
    def md(text):cells.append(nbf.v4.new_markdown_cell(text))
    def code(text):cells.append(nbf.v4.new_code_cell(text))
    def defs(*functions):return "\n\n".join(inspect.getsource(f) for f in functions)+"\n"
    md("""# 把終身學習的成績表接到 GEM 的一步更新
2019 Life Long Learning (6/7)。先算評測矩陣，再真的跑三個任務。
每一張圖都使用這次執行的參數與結果。讀完手算可以改 LR 或 MEMORY_PER_TASK，觀察舊任務的成績與投影次數。
""")
    code("""from pathlib import Path
from itertools import combinations
import json
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display
ROOT = Path.cwd()
OUT = ROOT / "experiments/output/lifelong-evaluation-2019/notebook"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
MEMORY_PER_TASK = 16
REFERENCE_BATCH = 16
LR = .2
HAND_LR = .1
SEED = 19
NOISE = .65
MATRIX = [[.50,.40,.55],[.90,.55,.60],[.85,.92,.70],[.88,.94,.95]]
figure_paths = []
def save_show(fig, name):
    path = FIG / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    display(fig)
    plt.close(fig)
    figure_paths.append(path.as_posix())
print({"memory": MEMORY_PER_TASK, "lr": LR, "seed": SEED, "output": OUT.as_posix()})
""")
    md("""## 同一張表，三種問題
第 0 列是實際初始化成績；第 i 列是學完第 i 個任務的 checkpoint。
ACC 看最後一列，BWT 比較「最後」與「剛學完」，FWT 比較「學這個任務前」與「初始化」。
這張是手算矩陣，後面另列真實訓練得到的完整矩陣。""")
    code(defs(evaluation,plot_matrix)+"""matrix_metrics = evaluation(MATRIX)
print(matrix_metrics)
save_show(plot_matrix(MATRIX), "matrix-metrics.png")""")
    md("""## 用兩個舊任務畫出 GEM 的可行區域
以下箭頭沿投影片使用負梯度，直接與學習率相乘加到參數上。
d=(-1,2)，舊方向分別為 (1,0) 與 (1,-1)。
解 min .5||d'-d||²，同時滿足兩個內積非負；這裡的投影使用 gamma=0。""")
    code(defs(project_gem,hand_losses,hand_projection,plot_projection)+"""hand = hand_projection(HAND_LR)
print(json.dumps(hand, indent=2))
save_show(plot_projection(hand), "gem-projection.png")""")
    md("""## 舊資料留著，每一步重新求梯度
L1=.5(theta1-1)²，L2=.5(theta1-theta2-1)²。
本例投影後的更新方向是 (.5,.5)。直接比較三個 loss 的前後值，也看看舊任務 1 的負梯度如何隨參數改變。
只依序投影每個限制一次會落在 (1,1)；它可行，但到原向量的距離較遠。""")
    code("""print("loss before, [old1, old2, new]:", hand["loss_before"])
print("after original direction:", hand["unprojected_loss"])
print("after GEM:", hand["projected_loss"])
print("old task 1 direction now:", hand["old1_direction_after_step"])
print("distance objective, GEM vs one sweep:",
      hand["half_squared_distance"], hand["one_sweep_half_squared_distance"])""")
    md("""## A-GEM 把哪個限制換成了平均？
這格讓兩個舊任務各有相同權重。平均方向是 (0,1)，新方向 (-1,1) 與它內積為正，
所以 A-GEM 原樣採用。下面的兩根柱子會分別顯示每個舊任務的內積。""")
    code(defs(project_agem,agem_example,plot_agem)+"""agem_case = agem_example()
print(agem_case)
save_show(plot_agem(agem_case), "agem-task-dots.png")""")
    md("""## 三個資料域，共用一個三參數分類器
logit=w1*x1+w2*x2+b；藍色類別 0、紅色類別 1。每任務 128 訓練、200 測試，各類各半。
三任務依序到來、每份資料只走一輪，batch=8。訓練知道任務邊界；測試只送座標。
記憶體取當前隨機排列訓練集的最後 m 筆；三方法共用資料、初始化與新資料順序。
""")
    code(defs(make_tasks,logistic_loss_gradient,accuracy)+"""tasks = make_tasks(seed=SEED, noise=NOISE)
print({"centers": [t["center"] for t in tasks], "train": [len(t["train_y"]) for t in tasks],
       "test": [len(t["test_y"]) for t in tasks], "parameters": 3})""")
    md("""## 交叉熵的解析梯度，和中央差分對照
每批 loss=mean(log(1+exp(logit))-y*logit)，gradient=X.T@(sigmoid(logit)-y)/batch_size。
X 的最後一欄為 1，讓第三個分量直接更新 bias。""")
    code(defs(gradient_check)+"""gradient_verification = gradient_check(tasks)
print(gradient_verification)""")
    md("""## 逐步實跑 naive、GEM 與 A-GEM
GEM 在目前 theta 上重算每份舊 memory 的梯度。
A-GEM 從合併的 memory pool 均勻抽一批，求一次 reference gradient。
為了看懂差異，三組也都量測各舊任務的完整 memory loss；下列 training_gradient_calls 只統計訓練所需的梯度。
""")
    code(defs(run_stream)+"""arms = {method: run_stream(tasks, method, MEMORY_PER_TASK, REFERENCE_BATCH, LR)
        for method in ["naive", "gem", "agem"]}
for method, arm in arms.items():
    print(method, arm["metrics"], "projections", arm["projection_count"],
          "training_gradient_calls", arm["training_gradient_calls"])
""")
    md("""## 把保留的樣本和最後的分類界線畫在同一張圖
空心圈是保存進 memory 的真實訓練樣本；三條線使用各方法最後的 w、b。
改 MEMORY_PER_TASK 後，圈選樣本、訓練、所有成績與圖都會一起重算。""")
    code(defs(plot_domains)+"""save_show(plot_domains(tasks, arms, MEMORY_PER_TASK), "domains-and-memory.png")""")
    md("""## 完整 checkpoint 矩陣
包括尚未學過任務的成績，所以可以直接從上三角取 FWT 所需的兩格。數字單位是百分比。""")
    code(defs(plot_stream_matrices)+"""for method, arm in arms.items():
    print(method, np.array(arm["matrix"]))
save_show(plot_stream_matrices(arms), "trained-matrices.png")""")
    md("""## 固定一張考卷，看每次學新任務後的變化
每個小圖固定一個測試任務。原論文 Figure 1 右欄畫的是第一任務的這種曲線。
這裡把三個任務都列出來。""")
    code(defs(plot_task_curves)+"""save_show(plot_task_curves(arms), "fixed-task-curves.png")""")
    md("""## 讀一次真正發生衝突的更新
梯度採程式常用的正梯度，實際更新是 theta -= LR*used_gradient。
舊、新兩個梯度一起換號，內積條件不變。先看 before 的負內積，再看 GEM 修正後的內積與有限步 loss。""")
    code("""first_conflict = next((t for t in arms["gem"]["trace"] if t["projected"]), None)
print(json.dumps(first_conflict, indent=2))
print("training sample presentations", {
    k: {"current": v["current_sample_presentations"], "old": v["old_sample_presentations"]}
    for k,v in arms.items()})""")
    md("""## 改一個參數，再讀同一套輸出
建議先把 MEMORY_PER_TASK=16 改為 4，並把 OUT 改成另一個資料夾，再從第一格執行。
資料量、模型與新資料步數保持相同，變化來自保存樣本與其梯度。
本程式的三任務至多形成兩個舊限制；投影逐一列舉 active set，直接解小型二次問題。
""")
    code("""diagnostics = {}
for method, arm in arms.items():
    dots = [d for step in arm["trace"] for d in step["old_dots_after"]]
    increases = [after-before for step in arm["trace"]
                 for before,after in zip(step["old_loss_before"],step["old_loss_after"])]
    diagnostics[method] = {
        "minimum_full_memory_dot": min(dots),
        "old_memory_loss_increases": sum(x>1e-10 for x in increases),
        "largest_finite_step_increase": max(increases)}
print(diagnostics)""")
    md("""## 保存本次結果與來源
- [2019 原片 6/7](https://www.youtube.com/watch?v=D4aN7urRp3E)：00:00–14:14.447891；官方投影片第 24–27 頁。
- [GEM v5](https://arxiv.org/abs/1706.08840v5)：第 3–4 頁評測、梯度限制、投影；第 5–6 頁原實驗。
- [A-GEM v2](https://arxiv.org/abs/1812.00420v2)：第 5 頁平均 reference gradient 與閉式投影。
- [GEM 官方程式](https://github.com/facebookresearch/GradientEpisodicMemory/blob/master/model/gem.py)：project2cone2。
此處的三參數資料域、手算矩陣與雙限制例子是本講義的可重算例子。""")
    code("""results = {"settings": {"memory_per_task": MEMORY_PER_TASK, "reference_batch": REFERENCE_BATCH,
    "lr": LR, "hand_lr": HAND_LR, "seed": SEED, "noise": NOISE, "batch_size": 8,
    "task_count": 3, "train_per_task": 128, "test_per_task": 200, "passes": 1},
    "hand_matrix": MATRIX, "hand_metrics": matrix_metrics, "projection": hand,
    "agem_example": agem_case, "gradient_verification": gradient_verification,
    "arms": arms, "diagnostics": diagnostics, "figures": figure_paths,
    "source_map": {"video": "D4aN7urRp3E", "video_seconds": [0,854.447891],
       "official_pdf_pages": [24,25,26,27], "gem": "v5 pp3-6", "agem": "v2 p5"}}
(OUT/"results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2)+"\\n", encoding="utf-8")
print({"saved": (OUT/"results.json").as_posix(), "figures": len(figure_paths)})""")
    nb=nbf.v4.new_notebook(cells=cells)
    nb.metadata.kernelspec={"display_name":"Python 3","language":"python","name":"python3"}
    return nb

def main():
    import sys, shutil, nbformat
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    nb=make_notebook()
    km=KernelManager(kernel_name="python3")
    km.kernel_spec.argv=[sys.executable,"-m","ipykernel_launcher","-f","{connection_file}"]
    NotebookClient(nb,km=km,timeout=240,resources={"metadata":{"path":str(ROOT)}}).execute()
    path=ROOT/"notebooks/lifelong-evaluation-2019.ipynb";path.parent.mkdir(exist_ok=True)
    nbformat.write(nb,path)
    out=ROOT/"experiments/output/lifelong-evaluation-2019"
    results=json.loads((out/"notebook/results.json").read_text(encoding="utf-8"))
    (out/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    dest=ROOT/"assets/figures/lifelong-evaluation-2019";dest.mkdir(parents=True,exist_ok=True)
    for p in (out/"notebook/figures").glob("*.png"):shutil.copyfile(p,dest/p.name)
    print(json.dumps({"notebook":path.relative_to(ROOT).as_posix(),"cells":len(nb.cells),
        "code_cells":sum(c.cell_type=="code" for c in nb.cells),
        "execution_counts":[c.execution_count for c in nb.cells if c.cell_type=="code"],
        "errors":sum(o.output_type=="error" for c in nb.cells for o in c.get("outputs",[])),
        "inline_pngs":sum("image/png" in o.get("data",{}) for c in nb.cells for o in c.get("outputs",[])),
        "metrics":{k:v["metrics"] for k,v in results["arms"].items()},
        "diagnostics":results["diagnostics"]},ensure_ascii=False))

if __name__=="__main__":
    main()
