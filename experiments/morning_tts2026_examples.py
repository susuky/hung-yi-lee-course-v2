"""Reproduce HW8 parsing, voting and confidence arithmetic using the official source.
Run from the project with .qa/torch-env/Scripts/python.exe.
"""
from pathlib import Path
import argparse, ast, json, math, re, importlib.util
from collections import Counter, defaultdict
from typing import List, Dict, Any, Optional, Tuple
from types import SimpleNamespace
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
SELF_CERT_BORDA_POWER = 0.3
def load_course_functions():
    notebook = json.loads((ROOT / "sources/code/morning-tts2026-hw8.ipynb").read_text(encoding="utf-8"))
    names = {"extract_final_answer","normalize_answer","is_correct","majority_vote",
             "_get_logprob_value","self_certainty_score_from_logprobs","borda_vote_by_certainty"}
    nodes = []
    for c in notebook["cells"]:
        if c["cell_type"] != "code": continue
        s = "".join(c["source"])
        if s.startswith(("!","%")): continue
        for node in ast.parse(s).body:
            if isinstance(node,ast.FunctionDef) and node.name in names: nodes.append(node)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(ROOT/"sources/code/morning-tts2026-hw8.ipynb"),"exec"),globals())
    path = ROOT / "sources/code/morning-tts2026-deepconf-0.1.0/deepconf/utils.py"
    spec = importlib.util.spec_from_file_location("course_deepconf_utils",path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module

def plain(value):
    if isinstance(value,dict):return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [plain(v) for v in value]
    if isinstance(value,np.generic):return value.item()
    return value

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=ROOT/"experiments/output/morning-tts2026")
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    plots=out/"plots";plots.mkdir(exist_ok=True)
    dc=load_course_functions()
    for font in ["C:/Windows/Fonts/msjh.ttc","C:/Windows/Fonts/msjhbd.ttc"]:
        if Path(font).exists():
            font_manager.fontManager.addfont(font)
            plt.rcParams["font.family"]=font_manager.FontProperties(fname=font).get_name()
            break
    plt.rcParams.update({"axes.unicode_minus":False,"font.size":12,"figure.dpi":150})
    result={"source_notebook":"sources/code/morning-tts2026-hw8.ipynb",
            "source_package":"deepconf==0.1.0","model_generation":False}
    cases=[r"\boxed{1,000.0}","#### 10","##!!10","成本 10 元，另有 2 個人",
           r"\boxed{\frac{1}{2}}","無法算出答案"]
    result["parser"]=[{"response":t,"extracted":extract_final_answer(t),
                      "normalized":normalize_answer(extract_final_answer(t))} for t in cases]
    result["normalization_vote"]=majority_vote(["10","10.0","1,000","","1000.0","10"])
    answers=["A","A","B","B","B"];weights=[.96,.94,.55,.52,.50]
    sums=defaultdict(float)
    for a,w in zip(answers,weights):sums[a]+=w
    result["weighted"]={"answers":answers,"weights":weights,"count":dict(Counter(answers)),
                        "weight_sums":dict(sums),"majority":dc.simple_majority_vote(answers),
                        "weighted":dc.weighted_majority_vote(answers,weights)}
    borda_answers=["12.5","64","64","50","50","50"]
    scores=[17.13,16.94,16.36,16.21,16.13,15.87]
    borda=[]
    for p in [0,.3,1,4]:
        winner,votes=borda_vote_by_certainty(borda_answers,scores,p)
        borda.append({"power":p,"weights":[(6-r+1)**p for r in range(1,7)],
                      "winner":winner,"votes":votes})
    result["borda"]={"answers":borda_answers,"scores":scores,"runs":borda}
    first={"A":-.1,"B":-.3,"C":-1.5}
    after={"A":{"A":-2.0,"B":-.4,"C":-.5},"B":{"A":-.2,"B":-.3,"C":-2.0}}
    candidates=sorted([{"sequence":a+b,"prefix_score":first[a],"next_score":v,"score":first[a]+v}
                       for a,branch in after.items() for b,v in branch.items()],
                      key=lambda x:(-x["score"],x["sequence"]))
    result["beam_given_scores"]={"expanded":candidates,"retained":candidates[:2]}
    distributions={"均勻":[.25]*4,"集中在第一個":[.7,.1,.1,.1],
                   "選中機率 0.4，尾端平順":[.4,.3,.2,.1],
                   "選中機率 0.4，尾端很小":[.4,.58,.01,.01]}
    metrics=[]
    for name,probs in distributions.items():
        logs=[math.log(p) for p in probs]
        sc=self_certainty_score_from_logprobs([dict(enumerate(logs))],4)
        h=-sum(p*lp for p,lp in zip(probs,logs))
        metrics.append({"name":name,"probabilities":probs,"picked_logprob":logs[0],
                        "self_certainty":sc,"cross_entropy_uniform":-sum(logs)/4,
                        "entropy":h,"normalized_entropy_confidence":1-h/math.log(4),
                        "deepconf_full_returned":dc.compute_confidence(
                            [{i:SimpleNamespace(logprob=lp) for i,lp in enumerate(logs)}])[0]})
    result["distribution_metrics"]=metrics
    probs=[.7,.2,.09,.01]
    full=dict(enumerate(map(math.log,probs)))
    top2={i:full[i] for i in [0,1]}
    result["tail_approximation"]={"actual":probs,"filled_tail":[.7,.2,.05,.05],
         "full":self_certainty_score_from_logprobs([full],4),
         "top2_uniform_tail":self_certainty_score_from_logprobs([top2],4)}
    confs=[8.]*8+[2.]*4+[8.]*12
    short_trace={"confs":confs,"extracted_answer":"10"}
    short_stats={"mean":dc.calculate_mean_confidence(short_trace),
                 "tail4":dc.calculate_tail_confidence(short_trace,tail_tokens=4),
                 "bottom10_window4":dc.calculate_bottom_window_confidence(short_trace,window_size=4),
                 "lowest_window4":dc.calculate_bottom_window_confidence(short_trace,window_size=4,bottom_percent=-1)}
    result["local_window"]={"confs":confs,"windows":dc.compute_least_grouped(confs,4),"scores":short_stats}
    conf384=[8.]*160+[2.]*64+[8.]*160
    trace384={"confs":conf384,"extracted_answer":"10"}
    result["window384"]={"length":len(conf384),"mean":dc.calculate_mean_confidence(trace384),
                        "tail_default2048":dc.calculate_tail_confidence(trace384),
                        "bottom_default2048":dc.calculate_bottom_window_confidence(trace384),
                        "bottom_window32":dc.calculate_bottom_window_confidence(trace384,window_size=32)}
    minima=np.arange(1.,11.)
    result["warmup"]={"minima":minima.tolist(),"keep_top10_threshold":float(np.percentile(minima,90)),
                      "keep_top90_threshold":float(np.percentile(minima,10))}
    result["budget"]={"questions":100,"direct_traces":100,"each_multi_method_traces":1600,
                      "four_methods_total_traces":4900,"max_generated_tokens":4900*384,
                      "max_tokens_per_question":49*384}
    (out/"results.json").write_text(json.dumps(plain(result),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    labels=list(sums);x=np.arange(2)
    ax[0].bar(labels,[Counter(answers)[a] for a in labels],color=["#277da1","#d77b32"])
    ax[0].set(title="每條一票：B 勝出",ylabel="票數",ylim=(0,3.6))
    ax[1].bar(labels,[sums[a] for a in labels],color=["#277da1","#d77b32"])
    ax[1].set(title="依給定信心加權：A 勝出",ylabel="權重加總",ylim=(0,2.2))
    for a in ax:
        for bar in a.patches:a.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.04,f"{bar.get_height():g}",ha="center")
    fig.savefig(plots/"majority-weighted.png");plt.close(fig)
    fig,axes=plt.subplots(1,4,figsize=(13,4),layout="constrained")
    for ax,run in zip(axes,borda):
        keys=["12.5","64","50"];vals=[run["votes"][k] for k in keys]
        ax.bar(keys,vals,color=["#8d99ae","#277da1","#d77b32"])
        ax.set_title(f"p = {run['power']}\n選到 {run['winner']}");ax.set_xlabel("候選答案")
        for j,v in enumerate(vals):ax.text(j,v+max(vals)*.025,f"{v:.2f}",ha="center",fontsize=10)
        ax.set_ylim(0,max(vals)*1.18)
    axes[0].set_ylabel("Borda 票重");fig.suptitle("同六條回應：只改排名的權重")
    fig.savefig(plots/"borda-power.png");plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout="constrained")
    for j,row in enumerate(metrics[2:]):
        axes[0].bar(np.arange(4)+(j-.5)*.35,row["probabilities"],width=.35,label=row["name"])
    axes[0].set(xticks=range(4),xticklabels=["選中","候選2","候選3","候選4"],ylabel="機率")
    axes[0].legend(fontsize=9)
    for j,row in enumerate(metrics[2:]):
        axes[1].bar(np.arange(2)+(j-.5)*.35,[row["picked_logprob"],row["self_certainty"]],width=.35)
    axes[1].set(xticks=range(2),xticklabels=["選中 token 的 log p","完整 Self-Certainty"],ylabel="分數")
    axes[1].axhline(0,color="#888",linewidth=.8);fig.suptitle("選中 token 都是 0.4，整個分布的分數仍會不同")
    fig.savefig(plots/"distribution-metrics.png");plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(10,6),layout="constrained")
    axes[0].plot(range(1,25),confs,"o-",label="逐 token 信心",color="#277da1")
    windows=result["local_window"]["windows"]
    axes[0].plot(range(4,25),windows,"o-",label="4-token 窗口平均",color="#d77b32")
    axes[0].axhline(short_stats["mean"],color="#888",linestyle="--",label="整段平均 7")
    axes[0].set(ylabel="分數",xlabel="token 位置",title="短算例：局部低谷出現在中間");axes[0].legend(fontsize=10)
    vals=result["window384"];names=["整段平均","尾端 2048","最低 10%／窗口 2048","最低 10%／窗口 32"]
    axes[1].bar(names,[vals["mean"],vals["tail_default2048"],vals["bottom_default2048"],vals["bottom_window32"]],color=["#8d99ae"]*3+["#d77b32"])
    axes[1].set(ylabel="分數",ylim=(0,9),title="384-token 算例：窗口比全文長時，前三種全都取平均")
    fig.savefig(plots/"confidence-windows.png");plt.close(fig)
    print(json.dumps(plain(result),ensure_ascii=False,indent=2))
if __name__=="__main__":main()
