"""HW12 2021 English: one five-episode update and saved official outputs."""
from pathlib import Path
import ast
import copy
import inspect
import json
import re
import sys
import shutil
import numpy as np
import torch
from torch import nn, optim
from torch.nn import functional as F
from torch.distributions import Categorical
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SLUG = "reinforcement-learning-hw12-english2021"

def source_text(cell):
    return "".join(cell.get("source", []))

def stream_text(cell):
    return "".join("".join(o.get("text", [])) for o in cell.get("outputs", []) if o.get("output_type") == "stream")

def read_official():
    nb = json.loads((ROOT/"sources/code/ml2021-hw12-en.ipynb").read_text(encoding="utf-8"))
    cells = nb["cells"]
    shape_text = stream_text(cells[32])
    patterns = [
        r"^rewards looks like\s+\((\d+),\)",
        r"^log_probs looks like\s+\((\d+),\)",
        r"^logs prob looks like\s+torch.Size\(\[(\d+)\]\)",
        r"^torch.from_numpy\(rewards\) looks like\s+torch.Size\(\[(\d+)\]\)",
    ]
    shape_rows = [[int(n) for n in re.findall(p, shape_text, re.M)] for p in patterns]
    literal = stream_text(cells[41]).split("Action list looks like", 1)[1].split("Action list's shape", 1)[0].strip()
    action_lists = ast.literal_eval(literal)
    rounded_scores = [float(x) for x in re.findall(r"Your reward is :\s*([-0-9.]+)", stream_text(cells[49]))]
    saved_mean = float(stream_text(cells[39]).strip())
    saved = {
        "video_id": "EnllW6UjYtI",
        "notebook_url": "https://colab.research.google.com/github/ga642381/ML2021-Spring/blob/main/HW12/HW12_EN.ipynb",
        "batch_steps": shape_rows[0],
        "all_four_shape_rows_equal": all(v == shape_rows[0] for v in shape_rows),
        "action_lists": action_lists,
        "server_rounded_returns": rounded_scores,
        "saved_full_precision_mean": saved_mean,
        "cells": {"network":26,"agent":28,"training":32,"test":38,"mean":39,"actions":41,"server":49},
    }
    return saved, source_text(cells[26]), source_text(cells[28])

def discounted_returns(rewards, gamma):
    out = np.empty(len(rewards), dtype=np.float64)
    carry = 0.0
    for t in reversed(range(len(rewards))):
        carry = float(rewards[t]) + gamma*carry
        out[t] = carry
    return out

def normalize_batch(values):
    values = np.asarray(values, dtype=np.float64)
    return (values-values.mean())/(values.std(ddof=0)+1e-9)

def toy_inputs(gamma):
    episodes = [[-.3,0.,100.],[1.,2.],[-.3,-100.],[.5,0.,100.],[-1.,3.,4.]]
    actions = [[2,2,0],[1,3],[2,2],[3,2,0],[1,0,2]]
    # Teaching inputs. These five short sequences are constructed, not environment rollouts.
    first_state = np.array([.00396109,1.4083536,.40119505,-.11407257,-.00458307,-.09087662,0.,0.])
    states = []
    for episode, seq in enumerate(episodes):
        for step in range(len(seq)):
            s = first_state.copy()
            s[0] += .08*(episode-2)
            s[1] -= .12*step
            s[4] += .03*(step-1)
            states.append(s)
    raw = np.concatenate(episodes)
    returns = np.concatenate([discounted_returns(seq, gamma) for seq in episodes])
    return {
        "episodes": episodes, "episode_actions": actions,
        "lengths": [len(x) for x in episodes],
        "states": torch.tensor(np.asarray(states), dtype=torch.float32),
        "actions": torch.tensor(np.concatenate(actions), dtype=torch.long),
        "immediate": raw, "returns": returns,
        "normalized_immediate": normalize_batch(raw),
        "normalized_returns": normalize_batch(returns),
        "episode_totals": [sum(x) for x in episodes],
        "last_rewards": [x[-1] for x in episodes],
    }

def one_update(base_network, inputs, weights, learning_rate):
    network = copy.deepcopy(base_network)
    agent = PolicyGradientAgent(network)
    agent.optimizer.param_groups[0]["lr"] = learning_rate
    before = network(inputs["states"])
    # Same states and selected actions in both comparisons; retain the live graph.
    log_probs = [Categorical(p).log_prob(a) for p,a in zip(before,inputs["actions"])]
    log_probs = torch.stack(log_probs)
    weight_tensor = torch.from_numpy(np.asarray(weights,dtype=np.float64))
    loss_value = float((-log_probs*weight_tensor).sum().detach())
    initial = [p.detach().clone() for p in network.parameters()]
    agent.learn(log_probs, weight_tensor)
    gradient_norm = float(torch.sqrt(sum((p.grad*p.grad).sum() for p in network.parameters())))
    with torch.no_grad():
        after = network(inputs["states"])
    return {
        "loss_before_update": loss_value,
        "output_bias_gradient": network.fc3.bias.grad.detach().tolist(),
        "gradient_norm": gradient_norm,
        "first_state_probabilities_before": before[0].detach().tolist(),
        "first_state_probabilities_after": after[0].tolist(),
        "parameter_max_change": max(float((p.detach()-p0).abs().max()) for p,p0 in zip(network.parameters(),initial)),
        "log_probs_shape": list(log_probs.shape), "weights_shape": list(weight_tensor.shape),
    }

def official_summary(saved):
    actions = saved["action_lists"]
    counts = np.bincount(np.concatenate(actions), minlength=4)
    steps = np.array(saved["batch_steps"])
    lengths = np.array([len(a) for a in actions])
    return {
        "training_batches": int(len(steps)),
        "training_episodes": int(len(steps)*5),
        "training_environment_steps": int(steps.sum()),
        "batch_steps_first_five": steps[:5].tolist(),
        "batch_steps_max": int(steps.max()),
        "max_batch_number_one_based": int(steps.argmax()+1),
        "batch_steps_last": int(steps[-1]),
        "video_17m18s_steps": steps[222:225].tolist(),
        "all_four_shape_rows_equal": saved["all_four_shape_rows_equal"],
        "test_lengths": lengths.tolist(),
        "test_total_actions": int(lengths.sum()),
        "test_action_counts": {str(i):int(n) for i,n in enumerate(counts)},
        "test_step_shares": (lengths/lengths.sum()).tolist(),
        "test_episode_score_weights": [0.2]*5,
        "server_rounded_returns": saved["server_rounded_returns"],
        "mean_of_rounded_returns": float(np.mean(saved["server_rounded_returns"])),
        "saved_full_precision_mean": saved["saved_full_precision_mean"],
    }

def plot_weights(inputs, gamma):
    n = len(inputs["immediate"])
    x = np.arange(1,n+1)
    fig,ax = plt.subplots(figsize=(12,4.8),constrained_layout=True)
    ax.bar(x-.19,inputs["normalized_immediate"],width=.36,color="#0b7285",label="Immediate reward")
    ax.bar(x+.19,inputs["normalized_returns"],width=.36,color="#d9480f",label=f"Discounted return, gamma={gamma:g}")
    ends = np.cumsum(inputs["lengths"])
    start = 1
    for i,end in enumerate(ends):
        if i<4: ax.axvline(end+.5,color="#9ca3af",ls="--",lw=1)
        ax.text((start+end)/2,1.01,f"Episode {i+1}",transform=ax.get_xaxis_transform(),ha="center",fontsize=10)
        start=end+1
    ax.axhline(0,color="#334155",lw=.8)
    ax.set(xticks=x,xlabel="Step in the concatenated batch",ylabel="Normalized weight",
           title="Five constructed episodes, 13 log-probabilities, one update")
    ax.set_title("")
    fig.suptitle("Five constructed episodes, 13 log-probabilities, one update",fontsize=14)
    ax.legend(loc="lower left",ncols=2,frameon=False)
    return fig

def plot_update(updates):
    fig,axes = plt.subplots(1,2,figsize=(12,4.6),constrained_layout=True)
    x=np.arange(4)
    colors=["#0b7285","#d9480f"]
    for j,(name,r) in enumerate(updates.items()):
        axes[0].bar(x+(j-.5)*.34,r["output_bias_gradient"],width=.32,label=name,color=colors[j])
        change=np.asarray(r["first_state_probabilities_after"])-np.asarray(r["first_state_probabilities_before"])
        axes[1].bar(x+(j-.5)*.34,change,width=.32,label=name,color=colors[j])
    axes[1].axhline(0,color="#334155",lw=.8)
    axes[0].axhline(0,color="#334155",lw=.8)
    axes[0].set(title="Gradient of the four output biases",xlabel="Action",ylabel="Gradient",xticks=x)
    axes[1].set(title="Probability change at the first state",xlabel="Action",ylabel="After - before",xticks=x)
    for ax in axes:ax.legend(frameon=False,fontsize=9)
    return fig

def plot_saved_batches(saved):
    steps=np.asarray(saved["batch_steps"]);x=np.arange(1,len(steps)+1)
    fig,ax=plt.subplots(figsize=(12,4.4),constrained_layout=True)
    ax.plot(x,steps,color="#0b7285",lw=1.1)
    imax=int(steps.argmax());ax.plot(x[imax],steps[imax],"o",color="#d9480f")
    ax.annotate(f"Batch {x[imax]}: {steps[imax]:,} steps",xy=(x[imax],steps[imax]),xytext=(12,-18),
                textcoords="offset points",va="top",fontsize=10)
    ax.scatter([223,224,225],steps[222:225],color="#7c3aed",s=20,zorder=3,label="Video 17:18: 1,060 / 1,994 / 1,118")
    ax.set(title="Official English Notebook: all 400 saved batch lengths",
           xlabel="Batch / update number (five episodes each)",ylabel="Environment steps")
    ax.legend(frameon=False,loc="upper left")
    return fig

def plot_saved_test(saved):
    lengths=np.asarray([len(a) for a in saved["action_lists"]])
    scores=np.asarray(saved["server_rounded_returns"]);x=np.arange(1,6)
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),constrained_layout=True)
    axes[0].bar(x,scores,color="#0b7285")
    axes[0].axhline(saved["saved_full_precision_mean"],color="#d9480f",ls="--",label="Saved mean: -147.262045")
    for xi,v in zip(x,scores):axes[0].text(xi,v-9,f"{v:.2f}",ha="center",va="top",fontsize=10)
    axes[0].set(title="Five episode returns (displayed to two decimals)",xlabel="Episode",ylabel="Undiscounted total reward",
                xticks=x,ylim=(-330,20))
    axes[0].legend(frameon=False,loc="lower left")
    axes[1].bar(x,lengths,color="#7c3aed")
    for xi,v in zip(x,lengths):axes[1].text(xi,v+12,f"{v:,}",ha="center",fontsize=10)
    axes[1].set(title="Lengths of the saved action lists",xlabel="Episode",ylabel="Actions / environment steps",
                xticks=x,ylim=(0,1100))
    return fig

def make_notebook(gamma=.99, output_name="notebook"):
    import nbformat as nbf
    saved,network_source,agent_source=read_official()
    cells=[]
    def md(s):cells.append(nbf.v4.new_markdown_cell(s.strip()))
    def code(s):cells.append(nbf.v4.new_code_cell(s.strip()))
    def defs(*functions):return "\n\n".join(inspect.getsource(f) for f in functions)+"\n\n"
    md("""# HW12 英文實作：把五局放進一次更新
這份 Notebook 接續講義的 2021 作業。你會看到同一批 13 步資料，換成折扣 return 後，哪些梯度與動作機率改變。

第一部分使用五條特別縮短的教學序列，讓每一步都能列出來。第二部分直接帶入官方英文 Notebook 保存的 400 批長度與五局 action list，重算原片裡的數字。

依序執行。試著把下一格 GAMMA 從 0.99 改成 0，重新執行全部：return 會退回立即 reward，兩條更新路徑也會重合。""")
    code("""from pathlib import Path
import copy, json
import numpy as np
import torch
from torch import nn, optim
from torch.nn import functional as F
from torch.distributions import Categorical
import matplotlib.pyplot as plt
from IPython.display import display

GAMMA = %r
LEARNING_RATE = 0.001
MODEL_SEED = 543
OUT = Path("experiments/output/%s/%s")
OUT.mkdir(parents=True, exist_ok=True)
FIGURES = OUT/"figures"
FIGURES.mkdir(exist_ok=True)
figure_paths = []
def save_show(fig, name):
    path = FIGURES/name
    fig.savefig(path,dpi=160,facecolor="white")
    figure_paths.append(path.as_posix())
    display(fig)
    plt.close(fig)
print({"torch":torch.__version__,"numpy":np.__version__,"gamma":GAMMA,"learning_rate":LEARNING_RATE})"""%(gamma,SLUG,output_name))
    md("""## 先保留原作業的網路與 learn
以下兩個類別取自官方英文 Notebook 第 26、28 格（從 0 開始數）。網路走 8→16→16→4，兩層 tanh，最後 softmax；一共 484 個可訓練參數。

learn 將每一步的 log-probability 乘上一個權重，全部加總，再做一次 SGD。後面只更換這組權重。""")
    code(network_source+"\n\n"+agent_source+"""
torch.manual_seed(MODEL_SEED)
base_network=PolicyGradientNetwork()
print("parameters:",sum(p.numel() for p in base_network.parameters()))""")
    md("""## 五局、13 步，每一局先各自算 return
五組 rewards 與 actions 都是本講義建構的教學資料。輸入 state 以官方初始 state 為起點，加入明列的小幅變化；它們用來觀察更新計算。

當 GAMMA=0.99，第一局 [-0.3,0,100] 對應 [97.71,99,100]。到局尾就把累加器歸零，再算下一局。""")
    code(defs(discounted_returns,normalize_batch,toy_inputs)+"""
inputs=toy_inputs(GAMMA)
print("episode lengths:",inputs["lengths"])
for i,(r,g) in enumerate(zip(inputs["episodes"],[discounted_returns(r,GAMMA) for r in inputs["episodes"]]),1):
    print(i,"reward",r,"return",np.round(g,6).tolist())
print("raw total reward per episode:",inputs["episode_totals"])
print("average total:",np.mean(inputs["episode_totals"]))
print("last reward per episode:",inputs["last_rewards"])
print("average last-step reward:",np.mean(inputs["last_rewards"]))""")
    md("""## 接成一批，沿用 NumPy 的母體標準差
把五局的 return 依原順序接起來，再做 (w-mean)/(std+1e-9)。NumPy 的 ddof=0，分母使用本批全部 13 個值。

一局提早結束，就有較少 log-probability 項；每一項仍對著自己的 state、action 與權重。""")
    code("""for name in ["immediate","returns"]:
    raw=inputs[name]
    normalized=inputs["normalized_"+name]
    print(name,{"shape":raw.shape,"mean":float(raw.mean()),"population_std":float(raw.std(ddof=0)),
                "normalized":np.round(normalized,6).tolist()})
"""+defs(plot_weights)+"""save_show(plot_weights(inputs,GAMMA),"five-episode-weights.png")""")
    md("""## 用同一個起點，實際各更新一次
兩個網路從同一份權重複製，使用相同 state 與已選定的 action。log-probability 重新由各自網路計算，torch.stack 保留梯度。

第一路沿 starter 的立即 reward；第二路用逐局折扣 return。兩路都先做整批標準化，再呼叫原 learn。""")
    code(defs(one_update)+"""
updates={
 "Immediate reward":one_update(base_network,inputs,inputs["normalized_immediate"],LEARNING_RATE),
 "Discounted return":one_update(base_network,inputs,inputs["normalized_returns"],LEARNING_RATE),
}
for name,r in updates.items():
    print(name,json.dumps(r,indent=2))
print("largest difference in output-bias gradient:",
      float(np.max(np.abs(np.asarray(updates["Immediate reward"]["output_bias_gradient"])-
                          np.asarray(updates["Discounted return"]["output_bias_gradient"])))))""")
    md("""## 從梯度接回動作機率
左邊列出最後一層四個 bias 的梯度。SGD 把參數往負梯度方向移動。
右邊畫出第一個 state「更新後減去更新前」的四個機率變化。網路其他權重也同時更新，所以觀察整個 forward 的結果。""")
    code(defs(plot_update)+"""save_show(plot_update(updates),"one-update-gradients-and-probabilities.png")""")
    md("""## sample 究竟回傳什麼？
原 sample 先算四個機率，建立 Categorical 分布，再抽一個 action。回傳的整數交給環境；log_prob 留在計算圖裡等更新。

這一格直接呼叫原方法，列出 action、選到的機率及 exp(log_prob)。""")
    code("""torch.manual_seed(MODEL_SEED)
probe_agent=PolicyGradientAgent(copy.deepcopy(base_network))
action,log_prob=probe_agent.sample(inputs["states"][0].tolist())
with torch.no_grad():
    probabilities=probe_agent.network(inputs["states"][0])
print({"action":action,"probabilities":probabilities.tolist(),
       "selected_probability":float(probabilities[action]),
       "exp_log_prob":float(log_prob.detach().exp()),
       "log_prob_requires_grad":log_prob.requires_grad})""")
    md("""## 讀原片那批輸出：每五局才更新一次
下格附上從官方英文 Notebook 保存輸出取出的資料。400 個 batch_steps 對應 400 次更新、2,000 局；五組 action_lists 則來自訓練後測試。

影片 17:18 可見 1,060、1,994、1,118。它們對應保存輸出的第 223、224、225 批（由 1 開始數）。""")
    code("saved = "+repr(saved)+"\n\n"+defs(official_summary)+"""
official=official_summary(saved)
print(json.dumps(official,indent=2))""")
    md("""## 五局的長短不同，batch 的長度也會跟著動
這張圖使用官方保存的全部 400 個長度。每一點是當次五局的總步數；橫軸是一批，也就是一次 optimizer 更新。""")
    code(defs(plot_saved_batches)+"""save_show(plot_saved_batches(saved),"official-400-batch-steps.png")""")
    md("""## 重算 −147.26，順便看看五局各有多長
server 顯示的五個分數已四捨五入到小數兩位，用它們平均得到 −147.262。
官方第 39 格另外保存原精度平均 −147.2620449863271，兩者印到小數兩位都是 −147.26。

分數平均讓每局各占 20%。action 計數則逐步累積，第 2 局的 1,000 步占全部 2,191 步約 45.64%。""")
    code(defs(plot_saved_test)+"""
for i,(actions,score) in enumerate(zip(saved["action_lists"],saved["server_rounded_returns"]),1):
    print(i,{"actions":len(actions),"displayed_return":score,"weight_in_mean_score":.2})
print("action counts:",official["test_action_counts"])
print("step shares:",np.round(official["test_step_shares"],6).tolist())
save_show(plot_saved_test(saved),"official-five-test-episodes.png")""")
    md("""## 交件的陣列保留五條不同長度的序列
原作業把 action list 存成 .npy。每一局是一串 0–3 的整數，外層共有五局。原片的 np.array(action_list) 會顯示 ragged-array 警告；這裡明寫 dtype=object。

完成條件在官方投影片第 8 頁：每一局的最後一個 action 恰好使 done 成立。講義正文把它接到實際環境重播範例。""")
    code("""ragged=np.array(saved["action_lists"],dtype=object)
action_path=OUT/"official-english-saved-action-list.npy"
np.save(action_path,ragged)
print({"shape":ragged.shape,"dtype":str(ragged.dtype),
       "episode_lengths":[len(a) for a in ragged],"saved":action_path.as_posix()})""")
    md("""## 帶走結果，再改一次 gamma
將 GAMMA 改成 0，再從頭執行，兩種權重、梯度與更新後機率會重合。改回 0.99 後，第一局的早期動作也會收到後面 +100 的權重。

接著可改 LEARNING_RATE，觀察相同梯度下的一步機率移動。完整 LunarLander 環境訓練與五局重播在講義連結的 reinforcement_learning_workshop.py。

來源：[英文原片](https://www.youtube.com/watch?v=EnllW6UjYtI)、
[官方英文 Notebook](https://colab.research.google.com/github/ga642381/ML2021-Spring/blob/main/HW12/HW12_EN.ipynb)、
[11 頁作業投影片](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2021-course-data/hw/HW12/HW12_EN.pdf)。""")
    code("""result={
 "settings":{"gamma":GAMMA,"learning_rate":LEARNING_RATE,"model_seed":MODEL_SEED},
 "toy":{"episode_rewards":inputs["episodes"],"lengths":inputs["lengths"],
        "immediate":inputs["immediate"].tolist(),"returns":inputs["returns"].tolist(),
        "normalized_immediate":inputs["normalized_immediate"].tolist(),
        "normalized_returns":inputs["normalized_returns"].tolist(),
        "episode_totals":inputs["episode_totals"],"last_rewards":inputs["last_rewards"],
        "mean_total":float(np.mean(inputs["episode_totals"])),
        "mean_last":float(np.mean(inputs["last_rewards"]))},
 "updates":updates,"official":official,"figures":figure_paths,
 "source":{"video":"EnllW6UjYtI","notebook":saved["notebook_url"],"cells":saved["cells"]},
 "runtime":{"torch":torch.__version__,"numpy":np.__version__,"device":"cpu",
            "network_dtype":"float32","weight_dtype":"float64"},
}
(OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\\n",encoding="utf-8")
print("saved", (OUT/"results.json").as_posix())""")
    nb=nbf.v4.new_notebook(cells=cells)
    nb.metadata.kernelspec={"display_name":"Python 3","language":"python","name":"python3"}
    return nb

def main():
    import nbformat
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    gamma = float(sys.argv[1]) if len(sys.argv)>1 else .99
    output_name="notebook" if gamma==.99 else "gamma0"
    nb=make_notebook(gamma,output_name)
    km=KernelManager(kernel_name="python3")
    km.kernel_spec.argv=[sys.executable,"-m","ipykernel_launcher","-f","{connection_file}"]
    NotebookClient(nb,km=km,timeout=180,resources={"metadata":{"path":str(ROOT)}}).execute()
    target=(ROOT/"notebooks"/(SLUG+".ipynb")) if gamma==.99 else ROOT/".qa"/"hw12-english-gamma0.ipynb"
    target.parent.mkdir(parents=True,exist_ok=True)
    nbformat.write(nb,target)
    out=ROOT/"experiments/output"/SLUG/output_name
    result=json.loads((out/"results.json").read_text(encoding="utf-8"))
    if gamma==.99:
        dest=ROOT/"assets/figures"/SLUG
        dest.mkdir(parents=True,exist_ok=True)
        for p in (out/"figures").glob("*.png"):shutil.copyfile(p,dest/p.name)
        (out.parent/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"notebook":target.relative_to(ROOT).as_posix(),"cells":len(nb.cells),
       "code_cells":sum(c.cell_type=="code" for c in nb.cells),
       "execution_counts":[c.execution_count for c in nb.cells if c.cell_type=="code"],
       "errors":sum(o.output_type=="error" for c in nb.cells for o in c.get("outputs",[])),
       "inline_pngs":sum("image/png" in o.get("data",{}) for c in nb.cells for o in c.get("outputs",[])),
       "gamma":gamma,"updates":result["updates"],"official":result["official"]},ensure_ascii=False))
if __name__=="__main__":
    main()
