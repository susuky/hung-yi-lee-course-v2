"""Life Long Learning 2/7–3/7：用同一個兩參數模型實算 EWC、SI、MAS。
執行此檔會產生並完整執行獨立 Notebook，保存當次結果和七張圖。
"""
from pathlib import Path
import json
import sys
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def make_notebook():
    cells = []
    def md(text):
        cells.append(nbf.v4.new_markdown_cell(text.strip()))
    def code(text):
        cells.append(nbf.v4.new_code_cell(text.strip()))

    md("""# 留下舊本領，還剩多少空間學新事物？
對應李弘毅 2019 Life Long Learning [2/7](https://www.youtube.com/watch?v=X7aWP6LngEs) 與
[3/7](https://www.youtube.com/watch?v=8uo3kJ509hA)。

把原片兩張 error surface 換成可計算的線性回歸：先學 A，再學 B，逐步記下參數、新舊損失與重要性。
這裡的四筆資料、曲率與數值由講義設定；原片的 Permuted MNIST 成績保留在講義原圖中。
每一格都包含所需函式，從第一格執行到最後即可重算全部結果。""")
    code(r"""from pathlib import Path
import json
import math
import numpy as np
import torch
import matplotlib.pyplot as plt
from IPython.display import display
get_ipython().run_line_magic("matplotlib", "inline")
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
OUT = ROOT / "experiments/output/lifelong-regularization-2019"
OUT.mkdir(parents=True, exist_ok=True)
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
LAMBDA = 0.5
OLD_LR = 0.01
NEW_LR = 0.05
NEW_STEPS = 3000
SI_XI = 0.1
MAS_X1_SCALE = 1.0
SEED = 7
HA = torch.tensor([0.1, 10.0])
HB = torch.tensor([4.0, 0.1])
A_TARGET = torch.tensor([-1.0, 1.0])
B_TARGET = torch.tensor([1.0, 3.0])
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 140, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "Microsoft JhengHei", "axes.unicode_minus": False})
figure_paths = []
def show(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))
def savefig(fig, name):
    fig.tight_layout()
    path = FIG / (name + ".png")
    fig.savefig(path, bbox_inches="tight")
    figure_paths.append(path.relative_to(ROOT).as_posix())
    plt.show()
print({"lambda": LAMBDA, "old_lr": OLD_LR, "new_lr": NEW_LR,
       "new_steps": NEW_STEPS, "dtype": str(torch.get_default_dtype())})""")

    md("""## 1. 四筆資料就能做出原片的兩個方向
模型預測是 x₁θ₁+x₂θ₂，損失為每筆 ½(預測−答案)² 的平均。
A 的曲率為 (0.1,10)，B 為 (4,0.1)。A 很在意 θ₂；B 很在意 θ₁。
以下資料真的送入模型，Hessian 由 autograd 對資料損失求出。""")
    code(r"""def make_data(curvature, target):
    x = torch.zeros((4, 2))
    x[0, 0] = torch.sqrt(2 * curvature[0])
    x[1, 0] = -x[0, 0]
    x[2, 1] = torch.sqrt(2 * curvature[1])
    x[3, 1] = -x[2, 1]
    return x, x @ target
XA, YA = make_data(HA, A_TARGET)
XB, YB = make_data(HB, B_TARGET)
def data_loss(theta, x, y):
    return 0.5 * (x @ theta - y).square().mean()
def la(theta):
    return data_loss(theta, XA, YA)
def lb(theta):
    return data_loss(theta, XB, YB)
hessian_a = torch.autograd.functional.hessian(la, A_TARGET)
hessian_b = torch.autograd.functional.hessian(lb, B_TARGET)
show({"XA": XA.tolist(), "YA": YA.tolist(), "XB": XB.tolist(), "YB": YB.tolist(),
      "autograd_HA": hessian_a.tolist(), "autograd_HB": hessian_b.tolist(),
      "loss_A_at_A": la(A_TARGET).item(), "loss_A_at_B": la(B_TARGET).item(),
      "loss_B_at_A": lb(A_TARGET).item(), "loss_B_at_B": lb(B_TARGET).item()})""")

    md("""## 2. 先學 A，同時記下 SI 需要的訓練路徑
從 (−1,3) 開始，θ₁ 已在舊任務的最佳位置。每一步先算舊 loss 的梯度 g，
再記錄這步位移 Δθ，累加 ωᵢ←ωᵢ−gᵢΔθᵢ。
第 1 步 θ₂ 從 3 到 2.8：ω₂ 增加 4，實際 loss 下降 3.8。
差額 0.2 是這個二次函數的有限步長二階項。""")
    code(r"""theta = torch.tensor([-1.0, 3.0])
old_start = theta.clone()
old_path = [theta.clone()]
omega = torch.zeros(2)
old_step_rows = []
for step in range(500):
    theta = theta.detach().requires_grad_(True)
    before = la(theta)
    grad, = torch.autograd.grad(before, theta)
    change = -OLD_LR * grad
    next_theta = (theta + change).detach()
    contribution = -grad.detach() * change.detach()
    omega += contribution
    if step < 3:
        old_step_rows.append({"step": step+1, "before": theta.detach().tolist(),
            "gradient": grad.tolist(), "change": change.tolist(),
            "omega_increment": contribution.tolist(),
            "loss_before": before.item(), "loss_after": la(next_theta).item()})
    theta = next_theta
    old_path.append(theta.clone())
anchor = theta.detach().clone()
old_path = torch.stack(old_path)
si_importance = omega / ((anchor-old_start).square() + SI_XI)
show({"first_steps": old_step_rows, "learned_anchor": anchor.tolist(),
      "max_error_from_exact_optimum": (anchor-A_TARGET).abs().max().item(),
      "omega": omega.tolist(), "si_importance": si_importance.tolist(),
      "loss_decrease": (la(old_start)-la(anchor)).item()})""")

    md("""## 3. 換成 B：三種保護方式用同一批資料、同一起點
EWC 沿用投影片的係數：J=L_B+λΣbᵢ(θᵢ−θᵇᵢ)²。
三組分別是 b=(0,0)、b=(5.05,5.05)、b=(0.1,10)。
後兩組的 b 總和都為 10.1，方便比較把保護力放在哪裡。
每組跑 3,000 次真正 autograd 更新，另用閉式最小值對照收斂位置。""")
    code(r"""def exact_optimum(importance, lam, center):
    return (HB * B_TARGET + 2 * lam * importance * center) / (HB + 2 * lam * importance)

def train_b(importance, lam=LAMBDA, center=None):
    if center is None:
        center = anchor
    point = anchor.clone()
    path = [point.clone()]
    first = []
    for step in range(NEW_STEPS):
        point = point.detach().requires_grad_(True)
        current = lb(point)
        penalty = lam * (importance * (point-center).square()).sum()
        grad, = torch.autograd.grad(current+penalty, point)
        if step < 3:
            first.append({"step": step+1, "theta": point.detach().tolist(),
                "current_gradient": (HB*(point.detach()-B_TARGET)).tolist(),
                "penalty_gradient": (2*lam*importance*(point.detach()-center)).tolist(),
                "total_gradient": grad.tolist()})
        point = (point-NEW_LR*grad).detach()
        path.append(point.clone())
    path = torch.stack(path)
    exact = exact_optimum(importance, lam, center)
    return {"path": path, "importance": importance.clone(), "exact": exact,
        "first_steps": first, "last": path[-1],
        "old_losses": torch.stack([la(p) for p in path]),
        "new_losses": torch.stack([lb(p) for p in path])}

importances = {"SGD": torch.zeros(2), "Uniform old anchor": torch.full((2,), float(HA.mean())),
               "EWC": HA.clone()}
arms = {name: train_b(b) for name,b in importances.items()}
arm_summary = {name: {"importance": r["importance"].tolist(), "theta": r["last"].tolist(),
    "closed_form_theta": r["exact"].tolist(),
    "max_closed_form_difference": (r["last"]-r["exact"]).abs().max().item(),
    "old_loss": la(r["last"]).item(), "new_loss": lb(r["last"]).item(),
    "first_steps": r["first_steps"]} for name,r in arms.items()}
show(arm_summary)""")

    md("""## 4. 同一條路，放回兩張地圖各看一次
背景標示 log(1+loss)，顏色越深代表 loss 越低。兩張圖上的同色軌跡使用同一組參數座標。
菱形是學完 A 的舊模型位置，也是開始學 B 時的起點；星形是 B 單獨訓練的最佳位置。
先沿著藍線看 B 變好時 A 發生什麼，再比較橘線與綠線。""")
    code(r"""colors = {"SGD":"#2468b4", "Uniform old anchor":"#df8a28", "EWC":"#178568"}
plot_points = np.vstack([A_TARGET.numpy(), B_TARGET.numpy(),
                         *[r["path"].numpy() for r in arms.values()]])
lower, upper = plot_points.min(axis=0), plot_points.max(axis=0)
padding = np.maximum(0.3, 0.15*(upper-lower))
grid1 = np.linspace(lower[0]-padding[0],upper[0]+padding[0],220)
grid2 = np.linspace(lower[1]-padding[1],upper[1]+padding[1],220)
xx, yy = np.meshgrid(grid1,grid2)
za = 0.5*(float(HA[0])*(xx-float(A_TARGET[0]))**2
          + float(HA[1])*(yy-float(A_TARGET[1]))**2)
zb = 0.5*(float(HB[0])*(xx-float(B_TARGET[0]))**2
          + float(HB[1])*(yy-float(B_TARGET[1]))**2)
fig, axes = plt.subplots(1,2,figsize=(10.5,4.5),sharex=True,sharey=True)
for ax,z,title in zip(axes,[za,zb],["舊任務 A","新任務 B"]):
    ax.contourf(xx,yy,np.log1p(z),levels=18,cmap="Blues_r",alpha=.8)
    for name,r in arms.items():
        p = r["path"].numpy()
        ax.plot(p[:,0],p[:,1],color=colors[name],lw=2.3,label={"Uniform old anchor":"均勻保護舊位置"}.get(name,name))
        ax.scatter(*p[-1],color=colors[name],s=45,edgecolor="white",zorder=5)
    ax.scatter(*anchor.tolist(),marker="D",s=65,c="#282828",label="舊模型位置",zorder=6)
    ax.scatter(*B_TARGET.tolist(),marker="*",s=140,c="#c43c55",label="B 的單獨最小值",zorder=6)
    ax.set(title=title,xlabel=r"$\theta_1$",ylabel=r"$\theta_2$")
axes[1].legend(fontsize=8,loc="lower right")
fig.suptitle("同一條參數路徑，放回兩張損失地圖",y=1.02)
savefig(fig,"01-two-loss-maps")""")

    md("""## 5. 第一個更新相同，第二個開始分岔
從舊 anchor 出發，(θ−θᵇ)=0，三組的第一步都是 (−0.6,1.01)。
預設 λ=0.5 時，EWC 在第二步多出 (0.04,0.1) 的 penalty gradient；均勻保護則是 (2.02,0.0505)。
前者主要拉住 θ₂，後者花很多力氣把 θ₁ 拉回去。
下圖完整保留 3,000 步的新、舊 loss。""")
    code(r"""fig, axes = plt.subplots(1,2,figsize=(10.5,4))
for name,r in arms.items():
    axes[0].plot(r["old_losses"].numpy(),color=colors[name],label={"Uniform old anchor":"均勻保護舊位置"}.get(name,name),lw=2)
    axes[1].plot(r["new_losses"].numpy(),color=colors[name],label={"Uniform old anchor":"均勻保護舊位置"}.get(name,name),lw=2)
for ax,title in zip(axes,["學 B 時，舊任務的損失","學 B 時，新任務的損失"]):
    ax.set(xlabel="更新次數",ylabel="平均平方誤差損失",title=title)
    ax.grid(alpha=.15)
axes[1].legend(fontsize=8)
savefig(fig,"02-old-new-loss-curves")
show({name: {"step1": r["path"][1].tolist(),"step2":r["path"][2].tolist(),
             "step3":r["path"][3].tolist()} for name,r in arms.items()})""")

    md("""## 6. λ 控制讓步程度；目標位置決定往哪裡拉
每個座標的位移比例為 H_Bᵢ/(H_Bᵢ+2λbᵢ)。
這格直接解二次目標的最小值，畫出 λ 改變時的取捨。
另外把同一個均勻 penalty 的中心改成零，看看 θ₂ 會被拉到哪裡。""")
    code(r"""lambda_values = [0.1,0.5,2.0]
sweep_rows = []
for value in lambda_values:
    for name in ["Uniform old anchor","EWC"]:
        p = exact_optimum(importances[name],value,anchor)
        sweep_rows.append({"lambda":value,"method":name,"theta":p.tolist(),
                          "old_loss":la(p).item(),"new_loss":lb(p).item()})
zero_point = exact_optimum(importances["Uniform old anchor"],LAMBDA,torch.zeros(2))
zero_comparison = {"center":[0,0],"theta":zero_point.tolist(),
                   "old_loss":la(zero_point).item(),"new_loss":lb(zero_point).item()}
fig, axes = plt.subplots(1,2,figsize=(10.5,4))
for name in ["Uniform old anchor","EWC"]:
    points = [exact_optimum(importances[name],float(v),anchor) for v in np.logspace(-3,3,160)]
    axes[0].plot([la(p).item() for p in points],[lb(p).item() for p in points],
                 label={"Uniform old anchor":"均勻保護舊位置"}.get(name,name),color=colors[name],lw=2)
for row in sweep_rows:
    axes[0].scatter(row["old_loss"],row["new_loss"],color=colors[row["method"]],s=30)
for i in range(2):
    vals = np.logspace(-3,3,160)
    ratio = float(HB[i])/(float(HB[i])+2*vals*float(HA[i]))
    axes[1].semilogx(vals,ratio,lw=2,label="θ"+str(i+1))
axes[0].set(xlabel="終點的舊任務損失",ylabel="終點的新任務損失",title="閉式解的取捨")
axes[1].set(xlabel="λ",ylabel="B 原本想移動的距離，保留多少比例",title="EWC 各座標的移動比例")
axes[1].set_xticks([.001,.01,.1,1,10,100,1000], labels=["0.001","0.01","0.1","1","10","100","1000"])
for ax in axes:
    ax.grid(alpha=.15);ax.legend(fontsize=8)
savefig(fig,"03-lambda-and-movement")
show({"lambda_sweep":sweep_rows,"zero_centered_uniform":zero_comparison})""")

    md("""## 7. Fisher 的平方放在哪裡？
設定 y|x,θ ~ Normal(x·θ,1)。log probability 的梯度是 (y−x·θ)x。
對模型可能產生的 y 平均，殘差平方期望為 1，因此 F=E[xxᵀ]=H_A。
若改用這四筆恰好被擬合的訓練答案，每筆 empirical gradient 都為零。
下面同時列 exact model Fisher、取樣 model Fisher 與 empirical Fisher。""")
    code(r"""model_fisher = (XA.square()).mean(0)
generator = torch.Generator().manual_seed(SEED)
noise = torch.randn((4096,len(XA)),generator=generator)
score_samples = noise[:,:,None] * XA[None,:,:]
mc_fisher = score_samples.square().mean((0,1))
empirical_scores = (YA-XA@anchor)[:,None]*XA
empirical_fisher = empirical_scores.square().mean(0)
square_of_mean = empirical_scores.mean(0).square()
cancel_gradients = torch.tensor([1.0,-1.0])
fisher_values = {"model_exact":model_fisher.tolist(),"model_sampled":mc_fisher.tolist(),
    "empirical":empirical_fisher.tolist(),"square_of_mean_gradient":square_of_mean.tolist(),
    "two_opposite_gradients":{"mean_of_squares":cancel_gradients.square().mean().item(),
        "square_of_mean":cancel_gradients.mean().square().item()},
    "monte_carlo_y_per_input":4096}
show(fisher_values)""")

    md("""## 8. SI 看走過的路，MAS 看目前輸出的敏感度
SI 的 Ωᵢ=ωᵢ/(總位移ᵢ²+ξ)。這次 θ₁ 沒走過，所以 SI 給它 0；Fisher 仍為 0.1。
MAS 採原論文第 6 頁的 squared-output-norm 版本：
逐筆計算 |∂‖fθ(x)‖²/∂θᵢ|，再平均。只把輸入 x 傳入函式。
把輸入第一欄放大兩倍，MAS 對 θ₁ 的敏感度會放大四倍。""")
    code(r"""def mas_estimate(x, theta):
    rows = []
    for sample in x:
        point = theta.detach().clone().requires_grad_(True)
        scalar = (sample@point).square()
        grad, = torch.autograd.grad(scalar,point)
        rows.append(grad.abs().detach())
    return torch.stack(rows).mean(0)
unlabelled = XA.clone()
unlabelled[:,0] *= MAS_X1_SCALE
mas_importance = mas_estimate(unlabelled,anchor)
changed_unlabelled = unlabelled.clone()
changed_unlabelled[:,0] *= 2
mas_changed = mas_estimate(changed_unlabelled,anchor)
importance_summary = {"Fisher":model_fisher.tolist(),"Empirical":empirical_fisher.tolist(),
    "SI":si_importance.tolist(),"MAS":mas_importance.tolist(),
    "MAS_x1_times_two":mas_changed.tolist(),"omega":omega.tolist(),"xi":SI_XI,
    "total_old_displacement":(anchor-old_start).tolist()}
fig,axes = plt.subplots(1,2,figsize=(10.5,4))
names = ["Fisher","Empirical","SI","MAS"]
for i,ax in enumerate(axes):
    vals = [importance_summary[name][i] for name in names]
    ax.bar(names,vals,color=["#2468b4","#aaa","#df8a28","#178568"])
    for j,v in enumerate(vals):
        ax.text(j,v+max(vals)*.025,format(v,".4g"),ha="center",fontsize=9)
    ax.set(title="參數 θ"+str(i+1)+" 的重要性",ylabel="原始重要性係數")
    ax.set_ylim(0,max(vals)*1.2)
savefig(fig,"04-importance-estimates")
show(importance_summary)""")

    md("""## 9. 保護力用在哪裡，也要看係數本身的尺度
把四組原始重要性都接到同一個 λ，列出各自的閉式最小值。
這張表讓你看到每種估計在此資料上的作用；係數總量也會一起改變。
想只比較方向分配時，可在自己的延伸實驗另設相同的總保護量，並記下所用縮放。""")
    code(r"""importance_optima = {}
for name,b in {"Fisher":model_fisher,"Empirical":empirical_fisher,
               "SI":si_importance,"MAS":mas_importance}.items():
    point = exact_optimum(b,LAMBDA,anchor)
    importance_optima[name] = {"importance":b.tolist(),"sum":b.sum().item(),
        "theta":point.tolist(),"old_loss":la(point).item(),"new_loss":lb(point).item()}
show(importance_optima)""")

    md("""## 10. 課堂提問：訓練梯度為零，輸入梯度會怎樣？
模型 fθ(x)=θx。訓練資料為 (1,1)、(1,3)，平均 loss 在 θ=2 時的參數梯度為零。
固定 θ=2，拿第一筆 (x=1,y=1) 對 x 求梯度，結果為 2。
把 x 增加 0.1，這一筆 loss 從 0.5 變成 0.72。
左圖沿 θ 移動，右圖沿 x 移動。""")
    code(r"""weight = torch.tensor(2.0,requires_grad=True)
train_x = torch.tensor([1.0,1.0])
train_y = torch.tensor([1.0,3.0])
train_loss = 0.5*(weight*train_x-train_y).square().mean()
parameter_grad, = torch.autograd.grad(train_loss,weight)
attack_input = torch.tensor(1.0,requires_grad=True)
individual_loss = 0.5*(weight.detach()*attack_input-1).square()
input_grad, = torch.autograd.grad(individual_loss,attack_input)
perturbed_loss = 0.5*(weight.detach()*(attack_input.detach()+.1)-1).square()
gradient_qa = {"theta":2.0,"training_parameter_gradient":parameter_grad.item(),
    "first_example_input_gradient":input_grad.item(),"before_loss":individual_loss.item(),
    "input_change":.1,"after_loss":perturbed_loss.item(),
    "first_order_loss_change":(.1*input_grad).item(),
    "actual_loss_change":(perturbed_loss-individual_loss).item()}
fig,axes = plt.subplots(1,2,figsize=(10.5,4))
w = np.linspace(.5,3.5,180);x=np.linspace(.5,1.5,180)
axes[0].plot(w,((w-1)**2+(w-3)**2)/4,color="#2468b4",lw=2)
axes[0].scatter([2],[.5],c="#2468b4");axes[0].axhline(.5,color="#888",ls=":",lw=1)
axes[0].set(title="訓練平均損失：對參數 θ 微分",xlabel="參數 θ",ylabel="平均訓練損失")
axes[1].plot(x,.5*(2*x-1)**2,color="#c43c55",lw=2)
axes[1].scatter([1,1.1],[.5,float(perturbed_loss)],c="#c43c55")
axes[1].plot([.8,1.2],[.1,.9],color="#888",ls=":",label="切線斜率為 2")
axes[1].set(title="單筆資料的損失：對輸入 x 微分",xlabel="輸入 x",ylabel="第一筆資料的損失")
axes[1].legend(fontsize=8)
savefig(fig,"05-parameter-and-input-gradients")
show(gradient_qa)""")

    md("""## 11. 對角近似省下什麼，丟掉什麼？
若舊 loss 為 ½(θ₁+θ₂)²，完整 Hessian 的四個元素都為 1。
沿 (1,−1) 移動，兩個參數互相補償，舊 loss 仍為零。
只保留對角線後，二次近似會給這個位移 1 的代價。""")
    code(r"""full_h = torch.ones((2,2))
diagonal_h = torch.diag(torch.diag(full_h))
move = torch.tensor([1.0,-1.0])
coupling = {"hessian":full_h.tolist(),"move":move.tolist(),
    "full_quadratic_loss":(.5*move@full_h@move).item(),
    "diagonal_quadratic_loss":(.5*move@diagonal_h@move).item()}
g = np.linspace(-2,2,180);u,v=np.meshgrid(g,g)
fig,axes=plt.subplots(1,2,figsize=(9,4))
for ax,z,title in zip(axes,[.5*(u+v)**2,.5*(u*u+v*v)],
                      ["保留完整 Hessian","只保留對角線"]):
    ax.contour(u,v,z,levels=[.05,.2,.5,1,2,4],cmap="Blues")
    ax.arrow(0,0,1,-1,width=.025,head_width=.13,color="#c43c55",length_includes_head=True)
    ax.scatter([1],[-1],c="#c43c55",s=35)
    ax.set(title=title,xlabel="θ1",ylabel="θ2",aspect="equal")
savefig(fig,"06-diagonal-and-compensation")
show(coupling)""")

    md("""## 12. Permuted MNIST 的 permutation 固定在哪裡？
用兩張帶位置編號的小圖示範。B 對兩張圖都使用同一個順序，
C 再使用另一個固定順序；樣本原來的答案跟著保留。
原片把完整 MNIST 的 784 個像素用同樣方式重排。""")
    code(r"""samples = np.array([np.arange(9).reshape(3,3),np.arange(10,19).reshape(3,3)])
permutations = {"Task A":np.arange(9),"Task B":np.array([8,0,4,3,2,6,1,5,7]),
                "Task C":np.arange(8,-1,-1)}
permutation_rows={}
fig,axes = plt.subplots(2,3,figsize=(9,5))
for col,(name,pi) in enumerate(permutations.items()):
    values = samples.reshape(2,-1)[:,pi].reshape(2,3,3)
    permutation_rows[name]={"order":pi.tolist(),"two_images":values.tolist(),"labels":[7,2]}
    for row in range(2):
        ax=axes[row,col];ax.imshow(values[row],cmap="Blues",vmin=0,vmax=18)
        for i in range(3):
            for j in range(3):
                ax.text(j,i,str(values[row,i,j]),ha="center",va="center",
                        color="white" if values[row,i,j]>9 else "#222",fontsize=12)
        ax.set_xticks([]);ax.set_yticks([])
        ax.set_title(name.replace("Task","任務") if row==0 else "")
        ax.set_ylabel("第 "+str(row+1)+" 筆，y="+str([7,2][row]))
savefig(fig,"07-fixed-per-task-permutations")
show(permutation_rows)""")

    md("""## 13. 只改 λ，完整重跑一次
把第一格 LAMBDA 從 0.5 改成 0.2，OUT 指向另一個輸出資料夾，再 Restart and Run All。
先預測 θ₁、θ₂ 各會離舊位置多遠，再讀閉式解、實際更新與兩種 loss。
NEW_LR 與曲率的關係可由二次目標直接算出：
每個座標需滿足 0<η(H_Bᵢ+2λbᵢ)<2，梯度下降才會收斂。
預設三組與 λ=0.2 都落在此範圍內。""")
    code(r"""stability = {name: {"eta_times_curvature":
    (NEW_LR*(HB+2*LAMBDA*b)).tolist()} for name,b in importances.items()}
results = {"settings":{"lambda":LAMBDA,"old_lr":OLD_LR,"new_lr":NEW_LR,
    "new_steps":NEW_STEPS,"si_xi":SI_XI,"mas_x1_scale":MAS_X1_SCALE,"seed":SEED,
    "HA":HA.tolist(),"HB":HB.tolist(),"a":A_TARGET.tolist(),"b":B_TARGET.tolist()},
    "dataset":{"XA":XA.tolist(),"YA":YA.tolist(),"XB":XB.tolist(),"YB":YB.tolist()},
    "hessian":{"A":hessian_a.tolist(),"B":hessian_b.tolist()},
    "old_training":{"start":old_start.tolist(),"anchor":anchor.tolist(),"steps":500,
        "first_steps":old_step_rows,"omega":omega.tolist(),
        "actual_loss_decrease":(la(old_start)-la(anchor)).item()},
    "arms":arm_summary,"lambda_sweep":sweep_rows,"zero_centered":zero_comparison,
    "fisher":fisher_values,"importance":importance_summary,
    "importance_optima":importance_optima,"gradient_qa":gradient_qa,
    "coupling":coupling,"permutations":permutation_rows,"stability":stability,
    "figures":figure_paths,
    "sources":{"videos":["X7aWP6LngEs","8uo3kJ509hA"],"official_slides":[11,12,13,14,15,16,17,18],
        "ewc":"https://arxiv.org/abs/1612.00796v2",
        "si":"https://proceedings.mlr.press/v70/zenke17a.html",
        "mas":"https://arxiv.org/abs/1711.09601v4"}}
(OUT/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
show({"saved":(OUT/"results.json").relative_to(ROOT).as_posix(),
      "figure_count":len(figure_paths),"step_stability":stability})""")

    md("""## 對回原片與論文
- [2019 第 2 集](https://www.youtube.com/watch?v=X7aWP6LngEs)：聯合訓練的資料／計算需求、EWC 公式、b=0 與 b→∞、舊位置正則化。
- [2019 第 3 集](https://www.youtube.com/watch?v=8uo3kJ509hA)：兩張損失地圖、二階敏感度、參數／輸入梯度 Q&A、MNIST 曲線、SI／MAS。
- [EWC 原文 v2](https://arxiv.org/abs/1612.00796v2)：第 2–4 頁 Bayes／Laplace／Fisher、Eq.3、Figure 2。
- [SI 原文](https://proceedings.mlr.press/v70/zenke17a/zenke17a.pdf)：第 2–4 頁路徑積分、有限步長估計、重要性正規化。
- [MAS 原文 v4](https://arxiv.org/abs/1711.09601v4)：第 5–7 頁輸出敏感度、squared-output-norm 與新任務 penalty。""")
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata.kernelspec={"display_name":"Python 3","language":"python","name":"python3"}
    return nb


def main():
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    from PIL import Image
    nb = make_notebook()
    km=KernelManager(kernel_name="python3")
    km.kernel_spec.argv=[sys.executable,"-m","ipykernel_launcher","-f","{connection_file}"]
    NotebookClient(nb,km=km,timeout=240,resources={"metadata":{"path":str(ROOT)}}).execute()
    path=ROOT/"notebooks/lifelong-regularization-2019.ipynb"
    path.parent.mkdir(exist_ok=True)
    nbf.write(nb,path)
    output=ROOT/"experiments/output/lifelong-regularization-2019"
    dest=ROOT/"assets/figures/lifelong-regularization-2019"
    dest.mkdir(parents=True,exist_ok=True)
    for source in (output/"figures").glob("*.png"):
        with Image.open(source) as im:
            im.convert("RGB").save(dest/(source.stem+".webp"),"WEBP",quality=92)
    result=json.loads((output/"results.json").read_text(encoding="utf-8"))
    print(json.dumps({"notebook":path.relative_to(ROOT).as_posix(),"cells":len(nb.cells),
        "code_cells":sum(c.cell_type=="code" for c in nb.cells),
        "execution_counts":[c.execution_count for c in nb.cells if c.cell_type=="code"],
        "errors":sum(o.output_type=="error" for c in nb.cells for o in c.get("outputs",[])),
        "inline_pngs":sum("image/png" in o.get("data",{}) for c in nb.cells for o in c.get("outputs",[])),
        "arms":{k:{x:v[x] for x in ("theta","old_loss","new_loss","max_closed_form_difference")}
                for k,v in result["arms"].items()},
        "importance":result["importance"]},ensure_ascii=False))


if __name__=="__main__":
    main()
