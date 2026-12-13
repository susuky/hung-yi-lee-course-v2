"""Lifelong Learning (7/7): PNN, Expert Gate, Net2Wider, task order."""
from pathlib import Path
import inspect, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]

def pnn_budget(tasks=5, input_dim=2, width=2, output_dim=1):
    """Two hidden layers; bias on core layers; bias-free laterals to h2 and output."""
    core=width*(input_dim+1)+width*(width+1)+output_dim*(width+1)
    lateral=width*width+output_dim*width
    return {"core_per_column":core,"lateral_per_pair":lateral,
            "rows":[{"tasks":t,"independent":t*core,
                     "progressive":t*core+t*(t-1)//2*lateral} for t in range(1,tasks+1)]}

def pnn_step(lr=.05):
    torch.manual_seed(5)
    old=nn.ModuleList([nn.Linear(2,2),nn.Linear(2,2),nn.Linear(2,1)])
    new=nn.ModuleList([nn.Linear(2,2),nn.Linear(2,2),nn.Linear(2,1)])
    lateral2=nn.Linear(2,2,bias=False)
    lateral_out=nn.Linear(2,1,bias=False)
    with torch.no_grad():
        for layer,w,b in zip(old, [[[1,0],[0,1]],[[1,.5],[.2,1]],[[1,-1]]],
                            [[0,0],[0,0],[0]]):
            layer.weight.copy_(torch.tensor(w));layer.bias.copy_(torch.tensor(b))
        for layer,w,b in zip(new, [[[.5,.1],[.2,.4]],[[.3,.2],[.1,.5]],[[.4,-.3]]],
                            [[.1,.1],[.05,.05],[.1]]):
            layer.weight.copy_(torch.tensor(w));layer.bias.copy_(torch.tensor(b))
        lateral2.weight.copy_(torch.eye(2)*.2)
        lateral_out.weight.copy_(torch.tensor([[.1,.1]]))
    for p in old.parameters():p.requires_grad_(False)
    x=torch.tensor([[1.,2.],[2.,1.]])
    target=torch.tensor([[1.],[0.]])
    old_before=[p.detach().clone() for p in old.parameters()]
    def forward():
        old_h1=F.relu(old[0](x));old_h2=F.relu(old[1](old_h1))
        h1=F.relu(new[0](x))
        h2=F.relu(new[1](h1)+lateral2(old_h1))
        out=new[2](h2)+lateral_out(old_h2)
        return old_h1,old_h2,h1,h2,out
    before=forward()
    loss=.5*torch.mean((before[-1]-target)**2)
    parameters=list(new.parameters())+list(lateral2.parameters())+list(lateral_out.parameters())
    opt=torch.optim.SGD(parameters,lr=lr);opt.zero_grad();loss.backward()
    gradients={"new_core":float(torch.sqrt(sum((p.grad**2).sum() for p in new.parameters()))),
               "lateral_to_h2":float(lateral2.weight.grad.norm()),
               "lateral_to_output":float(lateral_out.weight.grad.norm())}
    opt.step();after=forward()
    return {"input":x.tolist(),"target":target.tolist(),"lr":lr,
            "old_h1":before[0].detach().tolist(),"old_h2":before[1].detach().tolist(),
            "new_h1":before[2].detach().tolist(),"new_h2":before[3].detach().tolist(),
            "prediction_before":before[4].detach().flatten().tolist(),
            "prediction_after":after[4].detach().flatten().tolist(),
            "loss_before":float(loss.detach()),
            "loss_after":float((.5*(after[-1]-target)**2).mean().detach()),
            "gradient_norms":gradients,
            "old_parameters_max_change":max(float((a-b).abs().max()) for a,b in zip(old_before,old.parameters())),
            "old_parameter_has_grad":any(p.grad is not None for p in old.parameters()),
            "old_parameter_count":sum(p.numel() for p in old.parameters()),
            "trainable_parameter_count":sum(p.numel() for p in parameters)}

class TinyGateAE(nn.Module):
    def __init__(self, axis):
        super().__init__()
        self.encoder=nn.Linear(2,1)
        self.decoder=nn.Linear(1,2)
        with torch.no_grad():
            self.encoder.weight.copy_(torch.tensor([[1.,0.]]) if axis==0 else torch.tensor([[0.,1.]]))
            self.encoder.bias.fill_(.1)
    def forward(self,x):
        return torch.sigmoid(self.decoder(F.relu(self.encoder(x))))

def train_gate_demo(seed=29, steps=600, temperature=2.):
    """Two-dimensional input features already in [0,1]; BCE-trained tiny AEs."""
    rng=np.random.default_rng(seed)
    datasets=[]
    for axis in range(2):
        varying=rng.uniform(.15,.85,128)
        fixed=rng.normal(.25 if axis==0 else .75,.018,128)
        data=np.column_stack([varying,fixed] if axis==0 else [fixed,varying])
        datasets.append(torch.tensor(data))
    models,curves=[],[]
    for axis,data in enumerate(datasets):
        torch.manual_seed(seed+axis)
        model=TinyGateAE(axis)
        opt=torch.optim.Adam(model.parameters(),lr=.03)
        curve=[]
        for _ in range(steps):
            opt.zero_grad();loss=F.binary_cross_entropy(model(data),data)
            loss.backward();opt.step();curve.append(float(loss.detach()))
        models.append(model);curves.append(curve)
    query=torch.tensor([[.30,.26],[.74,.65],[.70,.30]])
    with torch.no_grad():
        recon=torch.stack([m(query) for m in models],dim=1)
        errors=torch.linalg.vector_norm(recon-query[:,None,:],dim=2)
        probability=torch.softmax(-errors/temperature,dim=1)
    return {"datasets":[d.tolist() for d in datasets],"query":query.tolist(),
            "reconstruction":recon.tolist(),"euclidean_errors":errors.tolist(),
            "gate_probabilities":probability.tolist(),"selected_expert":errors.argmin(1).tolist(),
            "temperature":temperature,"steps":steps,"training_BCE_curves":curves,
            "parameters_per_AE":sum(p.numel() for p in models[0].parameters())}

def relatedness_example(new_error=.2, old_errors=(.22,.50), threshold=.85):
    rel=2-np.asarray(old_errors)/new_error
    best=int(np.argmax(rel))
    return {"new_error":new_error,"old_errors":list(old_errors),"relatedness":rel.tolist(),
            "best_old_expert":best,"threshold":threshold,
            "adaptation":"LwF" if rel[best]>threshold else "fine-tuning"}

def relu_prediction(x, params):
    w,b,v,c=params
    return F.relu(x@w.T+b)@v+c

def widen_relu(params, copy_index=1, epsilon=.0):
    """Copy one hidden unit; split its outgoing weight by +/- epsilon."""
    w,b,v,c=[p.detach().clone() for p in params]
    mapping=list(range(len(v)))+[copy_index]
    counts=torch.bincount(torch.tensor(mapping),minlength=len(v))
    ww=w[mapping].clone();bb=b[mapping].clone()
    vv=v[mapping]/counts[mapping]
    vv[copy_index]+=epsilon;vv[-1]-=epsilon
    return [a.requires_grad_() for a in [ww,bb,vv,c.clone()]]

def net2wider_step(epsilon=.1, lr=.01):
    old=[torch.tensor([[1.,-1.],[.5,1.]]),torch.zeros(2),torch.tensor([2.,3.]),torch.tensor(0.)]
    x=torch.tensor([[2.,1.]])
    grid=torch.cartesian_prod(torch.linspace(-2,3,21),torch.linspace(-2,3,21))
    reference=relu_prediction(grid,old)
    arms={}
    for label,eps in [("equal_split",0.),("zero_sum_split",epsilon)]:
        params=widen_relu(old,1,eps)
        before=float(relu_prediction(x,params).detach()[0])
        delta=float((relu_prediction(grid,params)-reference).abs().max().detach())
        loss=.5*(relu_prediction(x,params)-10.).pow(2).mean()
        loss.backward()
        grads=[p.grad.detach().clone() for p in params]
        before_values=[p.detach().clone() for p in params]
        with torch.no_grad():
            for p in params:p-=lr*p.grad
        after=float(relu_prediction(x,params).detach()[0])
        arms[label]={"epsilon":eps,"parameters_before":[p.tolist() for p in before_values],
            "gradients":[g.tolist() for g in grads],"parameters_after":[p.detach().tolist() for p in params],
            "prediction_before":before,"prediction_after":after,
            "loss_before":float(loss.detach()),"loss_after":.5*(after-10)**2,
            "initial_grid_max_difference":delta,
            "copied_incoming_max_difference_after":float((params[0][1]-params[0][2]).abs().max().detach())}
    return {"input":x.tolist(),"target":10.,"lr":lr,
            "old_parameters":[p.tolist() for p in old],"old_count":sum(p.numel() for p in old),
            "wide_count":sum(np.asarray(p).size for p in arms["equal_split"]["parameters_before"]),
            "grid_points":len(grid),"arms":arms}

def regression_target(x, extra_slope=1.5):
    return .5*F.relu(x[:,0]+1)+F.relu(x[:,0])+extra_slope*F.relu(x[:,0]-1)

def fit_relu(params, x, y, steps, lr):
    params=[p.detach().clone().requires_grad_() for p in params]
    opt=torch.optim.Adam(params,lr=lr)
    curve=[]
    for _ in range(steps):
        opt.zero_grad();loss=(relu_prediction(x,params)-y).pow(2).mean()
        loss.backward();opt.step()
        curve.append(float((relu_prediction(x,params)-y).pow(2).mean().detach()))
    return params,curve

def expansion_study(epsilon=.10, pilot_steps=250, steps=800, lr=.01, extra_slope=1.5, threshold=.0001):
    """A two-unit checkpoint is widened after a fixed current-task pilot."""
    x=torch.linspace(-2,2,201)[:,None]
    y=regression_target(x,extra_slope)
    old=[torch.tensor([[1.],[1.]]),torch.tensor([1.,0.]),torch.tensor([.5,1.]),torch.tensor(0.)]
    pilot,pilot_curve=fit_relu(old,x,y,pilot_steps,lr)
    initial_pred=relu_prediction(x,pilot).detach()
    variants={"thin":pilot,"wide_equal":widen_relu(pilot,0,0.),
              "wide_split":widen_relu(pilot,0,epsilon)}
    arms={}
    old_mask=x[:,0]<=1
    for name,start in variants.items():
        initial_difference=float((relu_prediction(x,start)-initial_pred).abs().max().detach())
        trained,curve=fit_relu(start,x,y,steps,lr)
        prediction=relu_prediction(x,trained).detach()
        w,b,v,c=trained
        arms[name]={"parameters":sum(p.numel() for p in trained),
                    "initial_function_max_difference":initial_difference,
                    "loss_curve":curve,"final_train_MSE":curve[-1],
                    "old_interval_MSE":float(((prediction[old_mask]-y[old_mask])**2).mean()),
                    "new_interval_MSE":float(((prediction[~old_mask]-y[~old_mask])**2).mean()),
                    "prediction":prediction.tolist(),
                    "hidden_breakpoints":(-b/w[:,0]).detach().tolist(),
                    "hidden_weights":w.detach().flatten().tolist(),
                    "outgoing_weights":v.detach().tolist(),
                    "copies_equal_after":None if name=="thin" else
                        float((w[0]-w[-1]).abs().max().detach()+abs(float((b[0]-b[-1]).detach())))}
    return {"x":x.flatten().tolist(),"target":y.tolist(),"settings":{"epsilon":epsilon,
            "pilot_steps":pilot_steps,"continuation_steps":steps,"lr":lr,
            "extra_slope":extra_slope,"MSE_threshold":threshold},
            "pilot_curve":pilot_curve,"pilot_MSE":pilot_curve[-1],
            "expansion_triggered":bool(pilot_curve[-1]>threshold),"arms":arms}

def task_order_example():
    # Columns stay [noisy task1, clean task2]; rows follow each learning order.
    forward=np.array([[.90,.96],[.80,.97]])
    reverse=np.array([[.62,.97],[.90,.97]])
    return {"columns":["noisy task 1","clean task 2"],
            "noisy_then_clean":{"matrix":forward.tolist(),"ACC":float(forward[-1].mean()),
                                "BWT":float(forward[-1,0]-forward[0,0])},
            "clean_then_noisy":{"matrix":reverse.tolist(),"ACC":float(reverse[-1].mean()),
                                "BWT":float(reverse[-1,1]-reverse[0,1])},
            "FWT":"R0 is not supplied in the lecture figure"}

def plot_pnn(budget,step):
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    rows=budget["rows"];x=[r["tasks"] for r in rows]
    axes[0].plot(x,[r["independent"] for r in rows],"o-",label="independent columns")
    axes[0].plot(x,[r["progressive"] for r in rows],"o-",label="dense PNN laterals")
    axes[0].set(xlabel="tasks",ylabel="stored parameters",xticks=x,title="Two hidden layers, width 2")
    axes[0].legend()
    labels=["new core","lateral to h2","lateral to output"]
    values=list(step["gradient_norms"].values())
    axes[1].bar(labels,values,color=["#417eab","#b57d3c","#548d66"])
    axes[1].set(ylabel="gradient norm",title=f"Old parameter change = {step['old_parameters_max_change']:.0f}")
    axes[1].tick_params(axis="x",rotation=16)
    return fig

def plot_gate(gate):
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharex=True,sharey=True,constrained_layout=True)
    query=np.array(gate["query"]);recon=np.array(gate["reconstruction"])
    for i,ax in enumerate(axes):
        d=np.array(gate["datasets"][i]);ax.scatter(d[:,0],d[:,1],s=10,color="#a7bacb",label="training features")
        ax.scatter(query[:,0],query[:,1],s=70,marker="x",color="#b64735",label="query")
        ax.scatter(recon[:,i,0],recon[:,i,1],s=40,color="#305e8e",label="reconstruction")
        for j in range(len(query)):
            ax.annotate("",xy=recon[j,i],xytext=query[j],arrowprops={"arrowstyle":"->","color":"#555"})
            ax.text(query[j,0]+.015,query[j,1]+.018,f"q{j+1}",fontsize=9)
        ax.set(xlim=(0,1),ylim=(0,1),xlabel="feature 1",ylabel="feature 2",title=f"AE {i+1}: BCE train, L2 gate")
    axes[0].legend(loc="upper left",fontsize=8)
    return fig

def plot_wider(example):
    fig,axes=plt.subplots(1,2,figsize=(10,4.3),constrained_layout=True)
    x=torch.column_stack([torch.linspace(-1,3,101),torch.ones(101)])
    old=[torch.tensor(p) for p in example["old_parameters"]]
    axes[0].plot(x[:,0],relu_prediction(x,old),color="#333",lw=3,label="before: all models overlap")
    for name,a in example["arms"].items():
        params=[torch.tensor(p) for p in a["parameters_after"]]
        axes[0].plot(x[:,0],relu_prediction(x,params),label=f"after one step: {name}")
    axes[0].set(xlabel="x1 (x2 = 1)",ylabel="prediction",title="An exact copy starts with the same function")
    axes[0].legend(fontsize=8)
    positions=np.arange(2)
    for shift,(name,a) in zip([-.18,.18],example["arms"].items()):
        gradients=np.array(a["gradients"][0])[[1,2],0]
        axes[1].bar(positions+shift,gradients,.36,label=name)
    axes[1].set(xticks=positions,xticklabels=["original copied unit","new copy"],
                ylabel="gradient of incoming x1 weight",title="Split outgoing weights to separate gradients")
    axes[1].legend(fontsize=8)
    return fig

def plot_capacity_loss(study):
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    axes[0].semilogy(np.arange(1,len(study["pilot_curve"])+1),study["pilot_curve"],color="#777")
    axes[0].axhline(study["settings"]["MSE_threshold"],color="#a24",ls="--",label="expansion threshold")
    axes[0].set(xlabel="pilot updates",ylabel="training MSE",title="Same thin checkpoint for all continuations")
    axes[0].legend(fontsize=8)
    for name,arm in study["arms"].items():
        axes[1].semilogy(np.arange(1,len(arm["loss_curve"])+1),arm["loss_curve"],label=name)
    axes[1].set(xlabel="continuation updates",ylabel="training MSE",title="Fresh Adam state for each continuation")
    axes[1].legend()
    return fig

def plot_capacity_functions(study):
    fig,axes=plt.subplots(1,3,figsize=(11.5,3.7),sharey=True,constrained_layout=True)
    x=np.array(study["x"])
    for ax,(name,arm) in zip(axes,study["arms"].items()):
        ax.plot(x,study["target"],color="#333",lw=3,label="target")
        ax.plot(x,arm["prediction"],color="#c76940",lw=1.6,label="trained model")
        ax.axvline(1,color="#888",ls=":",lw=1)
        ax.set(xlabel="input x",ylabel="output",title=f"{name}: {arm['parameters']} parameters\nMSE {arm['final_train_MSE']:.6g}")
    axes[0].legend()
    return fig

def plot_order(order):
    fig,axes=plt.subplots(1,2,figsize=(9,4),constrained_layout=True)
    for ax,key,labels in zip(axes,["noisy_then_clean","clean_then_noisy"],
                            [["after noisy","after clean"],["after clean","after noisy"]]):
        arm=order[key];r=np.array(arm["matrix"])
        ax.imshow(r,vmin=.5,vmax=1,cmap="Blues",aspect="auto")
        for i in range(2):
            for j in range(2):
                ax.text(j,i,f"{100*r[i,j]:.0f}%",ha="center",va="center",color="white" if r[i,j]>.8 else "#222",fontsize=16)
        ax.set(xticks=[0,1],xticklabels=["noisy task 1","clean task 2"],yticks=[0,1],yticklabels=labels,
               title=f"ACC {100*arm['ACC']:.1f}% | BWT {100*arm['BWT']:+.0f} pp")
    return fig

def make_notebook():
    import nbformat as nbf
    cells=[]
    def md(text):cells.append(nbf.v4.new_markdown_cell(text))
    def code(text):cells.append(nbf.v4.new_code_cell(text))
    def defs(*functions):return "\n\n".join(inspect.getsource(f) for f in functions)+"\n"
    md("""# 舊本領留下來，新空間怎麼長出來？
2019 Life Long Learning (7/7)：真正走一次 PNN 的 forward/backward、Expert Gate 的重建與選模，
再把兩個 hidden units 擴成三個。所有函式都在本頁，可以直接改值並重畫這次的圖。""")
    code("""from pathlib import Path
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from IPython.display import display
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
ROOT=Path.cwd()
OUT=ROOT/"experiments/output/lifelong-expansion-2019/notebook"
FIG=OUT/"figures"
FIG.mkdir(parents=True,exist_ok=True)
PNN_LR=.05
EPSILON=.10
WIDER_LR=.01
PILOT_STEPS=250
CONTINUATION_STEPS=800
REGRESSION_LR=.01
EXTRA_SLOPE=1.5
GATE_STEPS=600
GATE_TEMPERATURE=2.
figure_paths=[]
def save_show(fig,name):
    path=FIG/name;fig.savefig(path,dpi=150,bbox_inches="tight")
    display(fig);plt.close(fig);figure_paths.append(path.as_posix())
print({"torch":torch.__version__,"device":"cpu","dtype":"float64","epsilon":EPSILON})""")
    md("""## PNN：同一筆輸入，也經過固定的舊 column
這個兩 hidden-layer 的例子讓新 h2 接到舊 h1，新 output 接到舊 h2。
固定舊參數後，新核心與兩組 lateral 仍會收到梯度。兩筆輸入與 target 都直接列在函式裡。""")
    code(defs(pnn_budget,pnn_step)+"""pnn=pnn_step(PNN_LR)
budget=pnn_budget()
print(json.dumps(pnn,indent=2))
print(budget)""")
    md("""## 把參數量算到 lateral
每個核心有 15 個參數；每一對舊、新 column 增加 2×2+1×2=6 個 lateral weights。
T 個任務的本例共有 15T+6T(T-1)/2 個參數。原論文還有帶 bottleneck 的 adapter。""")
    code(defs(plot_pnn)+"""save_show(plot_pnn(budget,pnn),"pnn-budget-and-gradients.png")""")
    md("""## Expert Gate：兩個真的訓練過的小 autoencoders
把原論文的高維固定特徵換成兩個 [0,1] 特徵，保留 encoder ReLU、decoder sigmoid、BCE 訓練與 Euclidean 推論距離。
每個 AE 只看自己的資料。共同查詢送進兩個 AE，比較重建誤差，再以 softmax(-error/temperature) 選 expert。
這裡只有 7 個參數的 AE，全部直接在 CPU 訓練。""")
    code(defs(TinyGateAE,train_gate_demo,relatedness_example)+"""gate=train_gate_demo(steps=GATE_STEPS,temperature=GATE_TEMPERATURE)
print("query",gate["query"])
print("errors",gate["euclidean_errors"])
print("probabilities",gate["gate_probabilities"])
print("selected expert, zero-based",gate["selected_expert"])
print("BCE first/last",[[c[0],c[-1]] for c in gate["training_BCE_curves"]])""")
    md("""## 重建箭頭指出 gate 選擇的依據
紅叉是 query，藍點是當前 AE 的 reconstruction，箭頭長度就是用來路由的 Euclidean distance。""")
    code(defs(plot_gate)+"""save_show(plot_gate(gate),"expert-gate-reconstruction.png")""")
    md("""## 新任務要從哪一個 expert 接著學？
原論文在同一份新任務 validation data 上比較舊 AE 的 E_a 與新 AE 的 E_k。
relatedness=2-E_a/E_k。這格用明定的手算誤差 .22/.50 與 .20，最高 .90 大於 .85，選 LwF。""")
    code("""relatedness=relatedness_example()
print(relatedness)""")
    md("""## Net2Wider：複製輸入權重，分攤輸出權重
x=(2,1) 時，兩個 ReLU hidden 值是 1、2，輸出 2×1+3×2=8。
複製第二個 unit，將 3 分成 1.5+1.5。含 bias 的參數量由 9 變 13。
另一組分成 1.5+EPSILON 與 1.5-EPSILON：總和仍為 3，所以起點函數完全相同。""")
    code(defs(relu_prediction,widen_relu,net2wider_step)+"""wider=net2wider_step(EPSILON,WIDER_LR)
print(json.dumps(wider,indent=2))""")
    md("""## 相同輸出，為什麼下一步可以長出不同的功能？
把 target 設成 10。兩份 incoming gradient 都乘各自 outgoing weight；
等分時兩個梯度相同，零和拆分時開始不同。下圖同時畫出改值後的梯度與一步更新後的函數。""")
    code(defs(plot_wider)+"""save_show(plot_wider(wider),"net2wider-one-step.png")""")
    md("""## 真的遇到多一個轉折點
舊模型精確表示 .5*ReLU(x+1)+ReLU(x)，舊範圍 x≤1。
新範圍擴到 2，target 另加 EXTRA_SLOPE*ReLU(x-1)。先讓兩 unit 模型更新 250 步，
記下它的 MSE；三組 continuation 共用這個 checkpoint。接著各用全新 Adam state 訓練 800 步。
這裡將 [-2,2] 的 201 個點全部納入訓練，舊範圍與新增範圍一起提供；用來觀察容量與 copies 對稱性。
""")
    code(defs(regression_target,fit_relu,expansion_study)+"""study=expansion_study(EPSILON,PILOT_STEPS,CONTINUATION_STEPS,REGRESSION_LR,EXTRA_SLOPE)
print("pilot MSE / threshold / expand",study["pilot_MSE"],study["settings"]["MSE_threshold"],study["expansion_triggered"])
for name,arm in study["arms"].items():
    print(name,{k:arm[k] for k in ["parameters","initial_function_max_difference","final_train_MSE",
                                  "old_interval_MSE","new_interval_MSE","hidden_breakpoints","copies_equal_after"]})""")
    md("""## 逐步 loss 是本次執行的資料
thin 保持兩個 unit；wide_equal 把一個 unit 等分複製；wide_split 使用 EPSILON 的零和拆分。
兩個寬模型在擴張瞬間都和同一個 thin checkpoint 輸出相等。""")
    code(defs(plot_capacity_loss)+"""save_show(plot_capacity_loss(study),"capacity-loss-curves.png")""")
    md("""## 把最後的函數和 target 疊起來
x=1 的虛線分開舊範圍和新增範圍。表格也分別保存兩邊 MSE。
EPSILON 改成 0 後，wide_split 和 wide_equal 的兩份 copies 會以相同梯度往前走。""")
    code(defs(plot_capacity_functions)+"""save_show(plot_capacity_functions(study),"capacity-functions.png")""")
    md("""## 課堂的順序對照：固定兩欄，逐列讀
兩欄始終是雜訊 task1、乾淨 task2；第二組的訓練順序是 task2→task1。
乾淨任務先學時，舊任務成績從 97% 保持在 97%，新雜訊任務從 62% 升到 90%。
原圖沒有初始化列 R0，所以這格直接算有資料支持的 ACC 與 BWT。""")
    code(defs(task_order_example,plot_order)+"""order=task_order_example()
print(order)
save_show(plot_order(order),"lecture-task-order.png")""")
    md("""## 改值與來源
先把 EPSILON=.10 改成 0，再更換 OUT 重新執行，圖表會直接顯示對稱 copies 的訓練路徑。
也可以改 EXTRA_SLOPE，觀察新轉折需要的函數變化。
- [2019 原片 7/7](https://www.youtube.com/watch?v=CubL463rhsQ)，官方投影片第 28–34 頁。
- [Progressive Neural Networks](https://arxiv.org/abs/1606.04671v3)，第 2–4 頁。
- [Expert Gate](https://arxiv.org/abs/1611.06194v2)，第 3–5 頁。
- [Net2Net](https://arxiv.org/abs/1511.05641v4)，第 3–5 頁。
- [Training RNNs for Lifelong Learning](https://arxiv.org/abs/1811.07017v2)，第 9、15–16 頁。
- [Taskonomy](https://arxiv.org/abs/1804.08328v1)，第 3–6 頁；正文配合官方圖讀任務關係。
""")
    code("""results={"settings":{"epsilon":EPSILON,"pnn_lr":PNN_LR,"wider_lr":WIDER_LR,
    "pilot_steps":PILOT_STEPS,"continuation_steps":CONTINUATION_STEPS,
    "regression_lr":REGRESSION_LR,"extra_slope":EXTRA_SLOPE,"gate_steps":GATE_STEPS,
    "gate_temperature":GATE_TEMPERATURE},"pnn":pnn,"pnn_budget":budget,"gate":gate,
    "relatedness":relatedness,"net2wider":wider,"expansion":study,"task_order":order,
    "figures":figure_paths,"runtime":{"torch":torch.__version__,"device":"cpu","dtype":"float64"},
    "source_map":{"video":"CubL463rhsQ","video_seconds":[0,693.928345],
        "official_pdf_pages":[28,29,30,31,32,33,34]}}
(OUT/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\\n",encoding="utf-8")
print({"saved":(OUT/"results.json").as_posix(),"figures":len(figure_paths)})""")
    nb=nbf.v4.new_notebook(cells=cells)
    nb.metadata.kernelspec={"display_name":"Python 3","language":"python","name":"python3"}
    return nb

def main():
    import sys,shutil,nbformat
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    nb=make_notebook();km=KernelManager(kernel_name="python3")
    km.kernel_spec.argv=[sys.executable,"-m","ipykernel_launcher","-f","{connection_file}"]
    NotebookClient(nb,km=km,timeout=300,resources={"metadata":{"path":str(ROOT)}}).execute()
    path=ROOT/"notebooks/lifelong-expansion-2019.ipynb";path.parent.mkdir(exist_ok=True)
    nbformat.write(nb,path)
    out=ROOT/"experiments/output/lifelong-expansion-2019"
    result=json.loads((out/"notebook/results.json").read_text(encoding="utf-8"))
    (out/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    dest=ROOT/"assets/figures/lifelong-expansion-2019";dest.mkdir(parents=True,exist_ok=True)
    for p in (out/"notebook/figures").glob("*.png"):shutil.copyfile(p,dest/p.name)
    print(json.dumps({"notebook":path.relative_to(ROOT).as_posix(),"cells":len(nb.cells),
        "code_cells":sum(c.cell_type=="code" for c in nb.cells),
        "execution_counts":[c.execution_count for c in nb.cells if c.cell_type=="code"],
        "errors":sum(o.output_type=="error" for c in nb.cells for o in c.get("outputs",[])),
        "inline_pngs":sum("image/png" in o.get("data",{}) for c in nb.cells for o in c.get("outputs",[])),
        "pnn":{k:result["pnn"][k] for k in ["loss_before","loss_after","old_parameters_max_change"]},
        "pilot":result["expansion"]["pilot_MSE"],
        "expansion":{k:{j:v[j] for j in ["final_train_MSE","old_interval_MSE","new_interval_MSE","copies_equal_after"]}
                     for k,v in result["expansion"]["arms"].items()}},ensure_ascii=False))
if __name__=="__main__":
    main()
