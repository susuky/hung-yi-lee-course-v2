"""Continuous-action Q-learning: runnable examples and executed notebook."""
from pathlib import Path
import base64, contextlib, io, json, os, platform, textwrap, time

CELLS = [
("準備同一組數字與繪圖環境", r'''
from pathlib import Path
import copy, json, math, time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
SEED = 20180618
torch.manual_seed(SEED)
rng = np.random.default_rng(SEED)
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/"content/lessons").is_dir())
OUT = ROOT/"experiments/output/qlearning-continuous-2018"
FIG = ROOT/"assets/figures/qlearning-continuous-2018"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
PLOTS, RESULTS = [], {"seed":SEED, "dtype":"float64", "device":"cpu"}
plt.rcParams.update({"font.size":11, "axes.spines.top":False, "axes.spines.right":False,
                     "figure.dpi":120, "savefig.dpi":150, "axes.grid":True, "grid.alpha":.18})
def save_plot(fig, name):
    path = FIG/name
    fig.savefig(path, facecolor="white")
    PLOTS.append(path)
    plt.close(fig)
    return path
def aslist(x):
    return x.detach().cpu().tolist() if torch.is_tensor(x) else np.asarray(x).tolist()
print("Seed",SEED,"PyTorch",torch.__version__,"NumPy",np.__version__)
'''),
("手算一個二維 Q 函數", r'''
mu = np.array([.5,-.5])
L = np.array([[2.,0.],[1.,1.]])
P = L@L.T
V = 3.
def q_fixed(actions):
    delta = np.asarray(actions)-mu
    return V-.5*np.einsum("...i,ij,...j->...",delta,P,delta)
candidates = np.array([[0.,0.],[1.,0.],[.5,-.5],[-1.,1.],[.5,.5]])
values = q_fixed(candidates)
RESULTS["fixed_q"] = {"mu":mu.tolist(),"L":L.tolist(),"P":P.tolist(),
    "lecture_sigma":(P/2).tolist(),"V":V,"actions":candidates.tolist(),"q":values.tolist(),
    "eigenvalues":np.linalg.eigvalsh(P).tolist()}
print(json.dumps(RESULTS["fixed_q"],indent=2))
'''),
("把抽樣數從 4 增加到 1024", r'''
sampled = rng.uniform(-1,1,(1024,2))
sample_values = q_fixed(sampled)
sample_rows = []
for n in [4,16,64,256,1024]:
    best = int(np.argmax(sample_values[:n]))
    sample_rows.append({"N":n,"index":best,"action":sampled[best].tolist(),
                        "q":float(sample_values[best]),"gap":float(V-sample_values[best])})
coverage = []
for dimension in [1,2,6,12]:
    single = .2**dimension
    coverage.append({"dimension":dimension,"one_draw":single,
                     "at_least_one_in_256":float(-np.expm1(256*np.log1p(-single)))})
RESULTS["sampling"]={"nested_prefixes":sample_rows,"toy_box_coverage":coverage,
                     "toy_box_definition":"each coordinate within 0.2 of an interior center in [-1,1]"}
xx,yy=np.meshgrid(np.linspace(-1,1,220),np.linspace(-1,1,220))
grid=np.stack([xx,yy],axis=-1)
fig,ax=plt.subplots(figsize=(7.5,6),layout="constrained")
cs=ax.contour(xx,yy,q_fixed(grid),levels=12,colors="#b6ccc7",linewidths=1)
ax.scatter(sampled[:64,0],sampled[:64,1],s=22,color="#1d746c",alpha=.65,label="First 64 sampled actions")
best64=sample_rows[2]
ax.scatter(*best64["action"],s=110,marker="D",color="#c45a3c",label=f'Best of 64: Q={best64["q"]:.4f}')
ax.scatter(*mu,s=190,marker="*",color="#202f3c",label="Analytic maximum: Q=3")
ax.set(xlabel="Action 1",ylabel="Action 2",title="Sample actions, then score the whole batch",aspect="equal")
ax.legend(loc="lower left",fontsize=9)
save_plot(fig,"01-sampling.png")
print(json.dumps(RESULTS["sampling"],indent=2))
'''),
("梯度上升的步長與起點", r'''
gradient_traces=[]
for rate in [.1,.3,.5]:
    action=np.zeros(2)
    trace=[{"step":0,"action":action.tolist(),"q":float(q_fixed(action))}]
    for step in range(1,31):
        action=action-rate*(P@(action-mu))
        trace.append({"step":step,"action":action.tolist(),"q":float(q_fixed(action))})
    gradient_traces.append({"rate":rate,"trace":trace})
def q_two_peaks(a): return -(np.asarray(a)**2-1)**2+.2*np.asarray(a)
def grad_two_peaks(a): return -4*a*(a*a-1)+.2
local_traces=[]
for initial in [-1.5,.5]:
    a=initial; trace=[float(a)]
    for _ in range(80):
        a=float(np.clip(a+.05*grad_two_peaks(a),-2,2));trace.append(a)
    local_traces.append({"initial":initial,"action":a,"q":float(q_two_peaks(a)),"trace":trace})
stationary=np.sort(np.roots([4.,0.,-4.,-.2]).real)
stability_limit=float(2/np.linalg.eigvalsh(P).max())
RESULTS["gradient_search"]={"stability_limit":stability_limit,"quadratic":gradient_traces,
    "two_peak_stationary":stationary.tolist(),"two_peak_runs":local_traces}
fig,axs=plt.subplots(1,2,figsize=(11,4.7),layout="constrained")
for row in gradient_traces:
    axs[0].semilogy([r["step"] for r in row["trace"]],
                   [max(1e-16,V-r["q"]) for r in row["trace"]],label=f'Step size {row["rate"]}')
axs[0].set(xlabel="Action updates",ylabel="Q gap from 3 (log scale)",title="Same quadratic, different step sizes")
axs[0].legend()
line=np.linspace(-1.7,1.7,500)
axs[1].plot(line,q_two_peaks(line),color="#202f3c")
for row,color in zip(local_traces,["#c45a3c","#1d746c"]):
    axs[1].scatter(row["initial"],q_two_peaks(row["initial"]),s=50,color=color,marker="o")
    axs[1].scatter(row["action"],row["q"],s=110,color=color,marker="*",label=f'Start {row["initial"]}: Q={row["q"]:.4f}')
axs[1].set(xlabel="Action",ylabel="Q",ylim=(-2,1),title="Two peaks: the initial action matters")
axs[1].legend(fontsize=9)
save_plot(fig,"02-gradient-search.png")
print("Stability limit",stability_limit)
print("First two updates",gradient_traces[0]["trace"][1:3])
print("Local solutions",[{k:v for k,v in r.items() if k!="trace"} for r in local_traces])
'''),
("正定、半正定與錯誤曲率", r'''
curvatures={"Positive definite":P,"Positive semidefinite":np.diag([1.,0.]),
            "Indefinite":np.diag([1.,-1.])}
RESULTS["curvature"]={k:{"matrix":v.tolist(),"eigenvalues":np.linalg.eigvalsh(v).tolist()}
                      for k,v in curvatures.items()}
RESULTS["head_sizes"]=[{"action_dimension":d,"mu":d,"packed_L":d*(d+1)//2,
                       "V":1,"total":d+d*(d+1)//2+1} for d in [2,6,50]]
t=np.linspace(-2,2,300); delta=np.stack([np.zeros_like(t),t],axis=-1)
fig,ax=plt.subplots(figsize=(8,4.8),layout="constrained")
for (name,matrix),color in zip(curvatures.items(),["#1d746c","#9a751c","#c45a3c"]):
    y=V-.5*np.einsum("...i,ij,...j->...",delta,matrix,delta)
    ax.plot(t,y,label=name,color=color,linewidth=2)
ax.axvline(0,color="#71808c",linestyle=":",linewidth=1)
ax.set(xlabel="Offset along the second action coordinate",ylabel="Q",title="Follow one direction through the proposed maximum")
ax.legend()
save_plot(fig,"03-curvature.png")
print(json.dumps({"curvature":RESULTS["curvature"],"head_sizes":RESULTS["head_sizes"]},indent=2))
'''),
("動作範圍會改變最佳點", r'''
bounded_mu=np.array([2.,0.]);bounded_P=np.array([[2.,1.],[1.,2.]])
def q_bounded(a):
    d=np.asarray(a)-bounded_mu
    return 3-.5*np.einsum("...i,ij,...j->...",d,bounded_P,d)
clipped=np.clip(bounded_mu,-1,1)
constrained=np.array([1.,.5])
RESULTS["action_bounds"]={"mu":bounded_mu.tolist(),"P":bounded_P.tolist(),
    "clip":clipped.tolist(),"clip_q":float(q_bounded(clipped)),
    "constrained_best":constrained.tolist(),"constrained_q":float(q_bounded(constrained)),
    "bounds":[-1,1]}
xx2,yy2=np.meshgrid(np.linspace(-1.3,2.4,250),np.linspace(-1.5,1.5,200))
fig,ax=plt.subplots(figsize=(8,5.2),layout="constrained")
ax.contour(xx2,yy2,q_bounded(np.stack([xx2,yy2],axis=-1)),levels=14,colors="#b6ccc7")
ax.fill([-1,1,1,-1],[-1,-1,1,1],facecolor="#1d746c",alpha=.07)
ax.plot([-1,1,1,-1,-1],[-1,-1,1,1,-1],color="#202f3c",linewidth=1.5)
for point,marker,color,label in [(bounded_mu,"*","#71808c","Unconstrained maximum: (2, 0)"),
    (clipped,"x","#c45a3c","Coordinate clipping: Q=2"),
    (constrained,"D","#1d746c","Constrained maximum: Q=2.25")]:
    ax.scatter(*point,marker=marker,s=130,color=color,label=label)
ax.set(xlabel="Action 1",ylabel="Action 2",title="Correlated curvature makes clipping suboptimal",aspect="equal")
ax.legend(loc="lower left",fontsize=9)
save_plot(fig,"04-action-bounds.png")
print(json.dumps(RESULTS["action_bounds"],indent=2))
'''),
("12 個參數的 NAF 模型", r'''
class TinyNAF(nn.Module):
    def __init__(self):
        super().__init__()
        self.head=nn.Linear(2,6,bias=False)
        nn.init.zeros_(self.head.weight)
    def parts(self,state):
        raw=self.head(state)
        mean=torch.tanh(raw[...,:2])
        zero=torch.zeros_like(raw[...,2])
        lower=torch.stack([torch.stack([raw[...,2].exp(),zero],dim=-1),
                           torch.stack([raw[...,3],raw[...,4].exp()],dim=-1)],dim=-2)
        precision=lower@lower.transpose(-1,-2)
        return mean,precision,raw[...,5]
    def forward(self,state,action):
        mean,precision,value=self.parts(state)
        delta=action-mean
        advantage=-.5*torch.einsum("...i,...ij,...j->...",delta,precision,delta)
        return value+advantage
model=TinyNAF()
RESULTS["model"]={"parameters":sum(p.numel() for p in model.parameters()),
    "raw_output_order":["mu1_raw","mu2_raw","log_L11","L21","log_L22","V"],
    "mu_activation":"tanh","L_diagonal":"exp","state_encoding":"one-hot A=[1,0], B=[0,1]"}
print(model)
print(json.dumps(RESULTS["model"],indent=2))
print("Initial heads", [aslist(x) for x in model.parts(torch.eye(2))])
'''),
("建立兩個狀態與 512 筆實際轉移", r'''
gamma=.9
true_mu=torch.tensor([[.5,-.5],[-.5,.5]])
true_P=torch.tensor([[[4.,2.],[2.,2.]],[[2.,0.],[0.,4.]]])
reward_peak=torch.tensor([1.,2.])
def environment_reward(state_ids,actions):
    d=actions-true_mu[state_ids]
    return reward_peak[state_ids]-.5*torch.einsum("bi,bij,bj->b",d,true_P[state_ids],d)
def environment_step(state_id,action):
    reward=float(environment_reward(torch.tensor([state_id]),action.reshape(1,2))[0])
    return (1 if state_id==0 else 0),reward,bool(state_id==1)
state_ids=torch.arange(2).repeat_interleave(256)
actions=torch.tensor(rng.uniform(-1,1,(512,2)))
transitions=[environment_step(int(s),a) for s,a in zip(state_ids,actions)]
next_ids=torch.tensor([row[0] for row in transitions])
rewards=torch.tensor([row[1] for row in transitions])
done=torch.tensor([row[2] for row in transitions])
states=F.one_hot(state_ids,2).to(torch.float64)
next_states=F.one_hot(next_ids,2).to(torch.float64)
def true_policy_return(network):
    with torch.no_grad():
        chosen=network.parts(torch.eye(2))[0]
        rr=environment_reward(torch.arange(2),chosen)
        return float(rr[0]+gamma*rr[1])
RESULTS["environment"]={"gamma":gamma,"state_path":"A -> B -> terminal",
    "true_mu":aslist(true_mu),"true_P":aslist(true_P),"reward_peaks":aslist(reward_peak),
    "true_optimal_V":[float(reward_peak[0]+gamma*reward_peak[1]),float(reward_peak[1])],"transitions":len(transitions),"per_state":256,
    "initial_policy_return":true_policy_return(model),"optimal_policy_return":float(reward_peak[0]+gamma*reward_peak[1]),
    "collection_policy":"fixed uniform actions in [-1,1]^2, 256 per state"}
print(json.dumps(RESULTS["environment"],indent=2))
print("First transition",{"s":"A","a":aslist(actions[0]),"r":float(rewards[0]),"next":"B"})
'''),
("手算一次更新，再讓 autograd 算給我們看", r'''
one_step=[]
for chosen in [torch.tensor([0.,0.]),torch.tensor([1.,0.])]:
    trial=TinyNAF()
    state=torch.tensor([[1.,0.]])
    action=chosen.reshape(1,2)
    reward=float(environment_reward(torch.tensor([0]),action)[0])
    fixed_target=torch.tensor([reward+gamma*2.])
    q_before=trial(state,action)
    loss=F.mse_loss(q_before,fixed_target)
    trial.zero_grad();loss.backward()
    gradients=trial.head.weight.grad[:,0].clone()
    with torch.no_grad():
        trial.head.weight-=.05*trial.head.weight.grad
    one_step.append({"action":aslist(chosen),"reward":reward,"target":float(fixed_target[0]),
        "q_before":float(q_before.detach()[0]),"loss_before":float(loss.detach()),
        "raw_gradient":aslist(gradients),"step_size":.05,
        "new_raw_state_A":aslist(trial.head.weight[:,0]),"new_mu":aslist(trial.parts(state)[0][0]),
        "q_after":float(trial(state,action).detach()[0])})
RESULTS["one_step"]=one_step
print(json.dumps(one_step,indent=2))
'''),
("從 replay 訓練 Q，並逐步更新 target", r'''
target=copy.deepcopy(model)
optimizer=torch.optim.Adam(model.parameters(),lr=.03)
batch_size,updates,tau=64,1000,.05
generator=torch.Generator().manual_seed(SEED+1)
checkpoints=[]
def record_checkpoint(step):
    with torch.no_grad():
        means,precisions,values=model.parts(torch.eye(2))
        targets=rewards+gamma*(~done).to(torch.float64)*target.parts(next_states)[2]
        full_loss=F.mse_loss(model(states,actions),targets)
        checkpoints.append({"step":step,"V":aslist(values),"mu":aslist(means),"P":aslist(precisions),
                            "replay_td_mse":float(full_loss),"true_policy_return":true_policy_return(model)})
record_checkpoint(0)
started=time.perf_counter()
for step in range(1,updates+1):
    batch=torch.randint(len(states),(batch_size,),generator=generator)
    with torch.no_grad():
        y=rewards[batch]+gamma*(~done[batch]).to(torch.float64)*target.parts(next_states[batch])[2]
    prediction=model(states[batch],actions[batch])
    loss=F.mse_loss(prediction,y)
    optimizer.zero_grad();loss.backward();optimizer.step()
    with torch.no_grad():
        for target_parameter,parameter in zip(target.parameters(),model.parameters()):
            target_parameter.lerp_(parameter,tau)
    if step%20==0:record_checkpoint(step)
elapsed=time.perf_counter()-started
RESULTS["training"]={"updates":updates,"batch_size":batch_size,"sampled_replay_rows":updates*batch_size,
    "environment_transitions":len(states),"learning_rate":.03,"tau":tau,"elapsed_seconds":elapsed,
    "checkpoints":checkpoints,"final_raw_weights":aslist(model.head.weight),"target_gradients":"disabled"}
print("Initial",json.dumps(checkpoints[0],indent=2))
print("Final",json.dumps(checkpoints[-1],indent=2))
print("Elapsed seconds",elapsed)
'''),
("把學到的價值和實際回報放在同一張圖", r'''
steps=[r["step"] for r in checkpoints]
fig,axs=plt.subplots(2,1,figsize=(9,8.1),layout="constrained")
for j,label,color in [(0,"Estimated V(A)","#c45a3c"),(1,"Estimated V(B)","#71808c")]:
    axs[0].plot(steps,[r["V"][j] for r in checkpoints],label=label,color=color)
axs[0].plot(steps,[r["true_policy_return"] for r in checkpoints],label="Actual return of greedy policy",color="#1d746c",linewidth=2.3)
optimal_return=RESULTS["environment"]["optimal_policy_return"]
axs[0].axhline(optimal_return,color="#202f3c",linestyle=":",label=f"Optimal return = {optimal_return:g}")
axs[0].set(xlabel="Replay updates",ylabel="Value / return",title="512 transitions, 12 trainable parameters")
axs[0].legend(fontsize=9,ncol=2)
axs[1].semilogy(steps,[max(r["replay_td_mse"],1e-18) for r in checkpoints],color="#1d746c")
axs[1].set(xlabel="Replay updates",ylabel="Replay TD MSE (log scale)",title="Learning the curved Q surface")
save_plot(fig,"05-naf-training.png")
print("Learned actions:",checkpoints[-1]["mu"])
print("True policy return:",checkpoints[-1]["true_policy_return"])
print("Learned V:",checkpoints[-1]["V"])
'''),
("雙峰的真實 Q，硬塞進單峰會發生什麼事", r'''
fit_actions=np.linspace(-2,2,201)
fit_targets=q_two_peaks(fit_actions)
design=np.stack([fit_actions**2,fit_actions,np.ones_like(fit_actions)],axis=-1)
coefficient=np.linalg.lstsq(design,fit_targets,rcond=None)[0]
qa,qb,qc=coefficient
fit_mu=float(-qb/(2*qa))
fit_P=float(-2*qa)
fit_V=float(qc-qa*fit_mu**2)
global_candidates=np.r_[stationary,[-2.,2.]]
global_action=float(global_candidates[np.argmax(q_two_peaks(global_candidates))])
shape_result={"fit_points":len(fit_actions),"quadratic_coefficients":coefficient.tolist(),
    "fit_mu":fit_mu,"fit_P":fit_P,"fit_V":fit_V,"true_q_at_fit_mu":float(q_two_peaks(fit_mu)),
    "true_best_action":global_action,"true_best_q":float(q_two_peaks(global_action)),
    "fit_mse":float(np.mean((design@coefficient-fit_targets)**2))}
RESULTS["shape_constraint"]=shape_result
line=np.linspace(-2,2,600)
fig,ax=plt.subplots(figsize=(8.5,5.5),layout="constrained")
ax.plot(line,q_two_peaks(line),color="#202f3c",label="True two-peak Q",linewidth=2)
ax.plot(line,qa*line**2+qb*line+qc,color="#c45a3c",label="Least-squares quadratic Q",linewidth=2)
ax.axvline(fit_mu,color="#c45a3c",linestyle=":",label=f'Quadratic argmax = {fit_mu:.3f}')
ax.scatter([fit_mu,global_action],[q_two_peaks(fit_mu),q_two_peaks(global_action)],
           color=["#c45a3c","#1d746c"],s=100,marker="*")
ax.set(xlabel="Action",ylabel="Q",ylim=(-3,2),title="An easy argmax can point between the real peaks")
ax.legend(fontsize=9)
save_plot(fig,"06-shape-constraint.png")
print(json.dumps(shape_result,indent=2))
'''),
("讀一次更新的資料流", r'''
with torch.no_grad():
    state_A=torch.tensor([[1.,0.]])
    action_zero=torch.zeros(1,2)
    mean_A,precision_A,value_A=model.parts(state_A)
    q_zero=float(model(state_A,action_zero)[0])
    max_next=float(target.parts(torch.tensor([[0.,1.]]))[2][0])
RESULTS["final_example"]={"state":"A","action":[0.,0.],"immediate_reward":.75,
    "target_V_B":max_next,"bootstrap_target":.75+gamma*max_next,"current_Q":q_zero,
    "greedy_action":aslist(mean_A[0]),"maximum_Q":float(value_A[0])}
RESULTS["cost_examples"]={"grid_levels_per_joint":10,"joints":50,
    "grid_action_count":"10^50","sampling_q_evaluations":1024,
    "gradient_steps_illustrated":30,"naf_argmax":"one state-network pass, read mu",
    "training_replay_draws":64000,"training_distinct_transitions":512}
print(json.dumps(RESULTS["final_example"],indent=2))
print(json.dumps(RESULTS["cost_examples"],indent=2))
'''),
("保存實驗結果", r'''
RESULTS["figures"]=[p.relative_to(ROOT).as_posix() for p in PLOTS]
(OUT/"results.json").write_text(json.dumps(RESULTS,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print("Saved", (OUT/"results.json").relative_to(ROOT))
print("Figures",len(PLOTS))
print("Final policy return",checkpoints[-1]["true_policy_return"])
''')
]

def main():
    os.environ["MPLBACKEND"]="Agg"
    root=Path.cwd()
    ns={"__name__":"__lesson__"}
    notebook_cells=[{"cell_type":"markdown","metadata":{},"source":[
        "# 連續動作 Q-learning 實算\n",
        "\n先比較抽樣、梯度搜尋與解析 argmax，再從 512 筆兩狀態環境轉移訓練 12 參數 NAF。\n",
        "\n每個模型、資料點、動作界線與 target 更新都在下方定義。圖表由實際輸出產生。\n"]}]
    timings=[]
    for number,(title,source) in enumerate(CELLS,1):
        source=textwrap.dedent(source).strip()+"\n"
        notebook_cells.append({"cell_type":"markdown","metadata":{},"source":[f"## {number}. {title}\n"]})
        output=io.StringIO()
        before_plots=len(ns.get("PLOTS",[])); started=time.perf_counter()
        with contextlib.redirect_stdout(output):
            exec(compile(source,f"<qcontinuous-cell-{number}>","exec"),ns)
        outputs=[]
        if output.getvalue():
            outputs.append({"output_type":"stream","name":"stdout","text":output.getvalue().splitlines(keepends=True)})
        for path in ns.get("PLOTS",[])[before_plots:]:
            outputs.append({"output_type":"display_data","metadata":{},"data":{
                "image/png":base64.b64encode(path.read_bytes()).decode("ascii"),"text/plain":[path.name]}})
        notebook_cells.append({"cell_type":"code","metadata":{},"source":source.splitlines(keepends=True),
                               "execution_count":number,"outputs":outputs})
        timings.append({"cell":number,"title":title,"seconds":round(time.perf_counter()-started,4),
                        "outputs":len(outputs),"errors":0})
    notebook={"cells":notebook_cells,"metadata":{
        "kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
        "language_info":{"name":"python","version":platform.python_version()}},"nbformat":4,"nbformat_minor":4}
    destination=root/"notebooks/20261114-qlearning-continuous2018.ipynb"
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+"\n",encoding="utf-8")
    record={"status":"executed","notebook":destination.relative_to(root).as_posix(),
            "script":"experiments/qlearning_continuous_2018.py","code_cells":len(CELLS),"error_count":0,
            "plots":len(ns["PLOTS"]),"cells":timings}
    (root/"sources/notes/20261114-fifth-qlearning-continuous2018-execution.json").write_text(
        json.dumps(record,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(record,ensure_ascii=False))
    print(json.dumps({"sampling":ns["RESULTS"]["sampling"]["nested_prefixes"],
        "one_step":ns["RESULTS"]["one_step"],"training_final":ns["RESULTS"]["training"]["checkpoints"][-1],
        "shape_constraint":ns["RESULTS"]["shape_constraint"]},ensure_ascii=False))
if __name__=="__main__":
    main()
