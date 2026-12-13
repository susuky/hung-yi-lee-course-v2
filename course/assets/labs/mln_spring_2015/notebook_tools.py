"""Spring 2015 MLN notebook tables and figures; recomputed results are passed explicitly."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import display, Markdown, Image
import mln_examples

plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.unicode_minus":False})
COLORS=["#245f9b","#da8643","#3a8a74","#9363a4"]

def bitstring(row):return "".join(str(int(x)) for x in row)
def frame(values,columns=None):return pd.DataFrame(values,columns=columns)
def show(name,df,out):
    df.to_csv(Path(out)/"csv"/(name+".csv"),index=False,float_format="%.17g")
    display(Markdown("#### "+name.replace("_"," ")))
    display(df)
    return df

def scalar_paths(v,path=""):
    if isinstance(v,dict):
        for k,x in v.items():yield from scalar_paths(x,path+"."+str(k) if path else str(k))
    elif isinstance(v,list):
        for i,x in enumerate(v):yield from scalar_paths(x,path+f"[{i}]")
    else:yield {"path":path,"value":v}

def run_part(data,part,out):
    out=Path(out);(out/"csv").mkdir(parents=True,exist_ok=True);(out/"figures").mkdir(exist_ok=True)
    all_result=json.loads(json.dumps(mln_examples.run(data),default=lambda x:x.tolist()))
    lo,hi={"foundations":(1,6),"inference":(7,16),"discovery":(17,24)}[part]
    groups={k:v for k,v in all_result["groups"].items() if lo<=int(k[:2])<=hi}
    result={"part":part,"inputs":data,"groups":groups}
    (out/"run-results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    for key,value in groups.items():
        pd.DataFrame(scalar_paths(value)).to_csv(out/"csv"/(key+"-all-values.csv"),index=False,float_format="%.17g")
    return result

def world_table(d,atoms):
    rows=[]
    for i,s in enumerate(d["states"]):
        row={"world":bitstring(s),**dict(zip(atoms,s))}
        row.update({f"ground_truth_{j}":x for j,x in enumerate(d["ground_truth"][i])})
        row.update({f"count_{j+1}":x for j,x in enumerate(d["counts"][i])})
        row.update(score=d["scores"][i],probability=d["p"][i])
        rows.append(row)
    return pd.DataFrame(rows)

def foundation_tables(G):
    a,b,c,d,e,f=[G[k] for k in sorted(G)]
    tables={}
    tables["01_implication_truth"]=frame(a["implication"])
    tables["01_friend_truth"]=frame(a["friend_formula"])
    tables["01_world_counts"]=frame([
       ["five atoms",a["all_world_count"]],["two evidence values",a["conditional_world_count"]],
       ["three people: six unary + three friend atoms",a["three_people_world_count"]]],["setting","worlds"])
    tables["02_single_person"]=frame([{"H":s[0],"R":s[1],"truth":t,"score":v,"exp_score":np.exp(v),"p":q} for s,t,v,q in zip(b["states"],b["truth"],b["scores"],b["p"])])
    tables["02_normalizers"]=frame([{"Z":b["Z"],"P_R_given_H":b["P_R_given_H"],"P_R_given_not_H":b["P_R_given_not_H"]}])
    tables["02_fixed_weight_comparison"]=frame([{"weight":x["weight"],**{f"p_{bitstring(s)}":v for s,v in zip(b["states"],x["p"])},"satisfied_mass":x["satisfied_mass"],"P_R_given_H":x["P_R_given_H"]} for x in b["weight_comparison"]])
    atoms=c["inputs"]["atoms"]
    tables["03_full_worlds"]=world_table(c["full"],atoms)
    tables["03_evidence_worlds"]=world_table(c["conditioned"],atoms)
    tables["03_normalizers"]=frame([{"set":name,**{k:x[k] for k in ["Z","logZ"]}} for name,x in [("full",c["full"]),("given evidence",c["conditioned"])]])
    tables["03_queries"]=frame([{"query":n,"marginal":p,"MAP_value":v} for n,p,v in zip(c["query_order"],c["query_marginals"],c["MAP_query"])])
    tables["03_evidence_probability"]=frame([{"P_evidence":c["P_evidence"]}])
    tables["03_count_means"]=frame([{"set":name,**{f"mean_{i+1}":v for i,v in enumerate(x["mean"])}} for name,x in [("full",c["full"]),("given evidence",c["conditioned"])]])
    for name,key in [("full","full"),("conditional","conditioned")]:
        tables["03_"+name+"_covariance"]=frame(c[key]["covariance"],["count_1","count_2"]).assign(row_count=[1,2])[["row_count","count_1","count_2"]]
    inp=d["inputs"]
    tables["04_contributions"]=frame([{"term":f"F{i}","feature":x,"weight":w,"contribution":x*w} for i,(x,w) in enumerate(zip(inp["features"],inp["weights"]))]+[{"term":"bias","feature":1,"weight":inp["bias"],"contribution":inp["bias"]}])
    for name,feature,score,prob in [
       ("conjunction","feature_rows","scores","probabilities"),
       ("forward_implication","implication_feature_rows","implication_scores","implication_p"),
       ("reverse_implication","reverse_implication_feature_rows",None,"reverse_implication_p")]:
        rows=[]
        for i,label in enumerate(d["class_order"]):
            row={"H":label,**{f"feature_{j}":x for j,x in enumerate(d[feature][i])},"p":d[prob][i]}
            if score:row["score"]=d[score][i]
            rows.append(row)
        tables["04_"+name]=frame(rows)
    tables["04_score_offsets"]=frame([{"H":h,"implication_minus_conjunction":v} for h,v in zip(d["class_order"],d["implication_minus_conjunction_constant"])])
    tables["04_logistic_summary"]=frame([{"logZ":d["logZ"],"sigmoid":d["sigmoid"]}])
    tables["05_cnf"]=frame([{"world":bitstring(s),"whole":e["whole"][i],"clause1":e["clause1"][i],"clause2":e["clause2"][i],"sum":e["clause_sum"][i],"sum_minus_whole":e["constant_difference"][i],"whole_p":e["whole_p"][i],"same_weight_p":e["same_weight_p"][i],"half_weight_p":e["half_weight_p"][i]} for i,s in enumerate(e["states"])])
    tables["06_negative"]=frame([{"world":bitstring(s),"formula":f["formula_truth"][i],"complement":f["complement_truth"][i],"original_score":f["original_scores"][i],"complement_score":f["complement_scores"][i],"score_difference":f["constant_difference"][i],"original_p":f["original_p"][i],"complement_p":f["complement_p"][i]} for i,s in enumerate(f["states"])])
    return tables

def finish(fig,out,name,title,group):
    path=Path(out)/"figures"/name
    fig.savefig(path,dpi=160,bbox_inches="tight",facecolor="white");plt.close(fig)
    from PIL import Image as PILImage
    w,h=PILImage.open(path).size
    return {"file":name,"path":str(path),"title":title,"group":group,"width":w,"height":h}

def foundations_figures(G,out):
    b,c,d,e,f=[G[k] for k in sorted(G)[1:]];manifest=[]
    fig,ax=plt.subplots(figsize=(6.6,3.4),layout="constrained")
    ax.bar([bitstring(x) for x in b["states"]],b["p"],color=[COLORS[0] if v else COLORS[1] for v in b["truth"]])
    ax.set(xlabel="World (H, R)",ylabel="Probability",ylim=(0,1),title=f"One implication, weight = {b['inputs']['weight']:g}")
    for i,v in enumerate(b["p"]):ax.text(i,v+.018,f"{v:.6g}",ha="center")
    manifest.append(finish(fig,out,"01-one-person-probabilities.png","單人四世界的機率",2))
    q=c["conditioned"]; labels=[bitstring([s[3],s[2],s[4]]) for s in q["states"]]
    fig,axs=plt.subplots(1,2,figsize=(9,3.5),layout="constrained")
    for ax,values,ylabel,col in zip(axs,[q["scores"],q["p"]],["Log score","Conditional probability"],COLORS):
        ax.bar(labels,values,color=col);ax.set(xlabel="Query (R_A, H_B, R_B)",ylabel=ylabel);ax.tick_params(axis="x",rotation=50)
    axs[1].set_ylim(0,max(q["p"])*1.25);fig.suptitle("Eight worlds after fixing the evidence")
    manifest.append(finish(fig,out,"02-conditional-worlds.png","八個條件世界的分數與機率",3))
    q=c["full"];fig,ax=plt.subplots(figsize=(10,3.8),layout="constrained")
    ax.bar(range(32),q["p"],color=COLORS[0]);ax.set(xticks=range(32),xticklabels=[bitstring(s) for s in q["states"]],xlabel="World (F_AB, H_A, H_B, R_A, R_B)",ylabel="Joint probability",title="All 32 worlds")
    ax.tick_params(axis="x",rotation=90,labelsize=8)
    manifest.append(finish(fig,out,"03-full-worlds.png","完整三十二世界機率",3))
    vals=np.array(d["inputs"]["features"])*np.array(d["inputs"]["weights"]);vals=np.r_[vals,d["inputs"]["bias"]]
    fig,axs=plt.subplots(1,2,figsize=(8.5,3.5),layout="constrained")
    axs[0].bar(["F0","F1","F2","bias"],vals,color=[COLORS[0] if v>=0 else COLORS[1] for v in vals]);axs[0].axhline(0,color="#444444",lw=.7);axs[0].set(ylabel="Contribution to class-1 score",title="Feature-weight products")
    x=np.arange(2);names=["H=1","H=0"]
    for j,(key,label) in enumerate([("probabilities","Conjunction"),("implication_p","F implies H"),("reverse_implication_p","H implies F")]):
        axs[1].bar(x+(j-1)*.23,d[key],width=.23,label=label,color=COLORS[j])
    axs[1].set(xticks=x,xticklabels=names,ylim=(0,1),ylabel="Probability");axs[1].legend(fontsize=8,loc="upper center",bbox_to_anchor=(.5,1.22),ncol=1)
    manifest.append(finish(fig,out,"04-logistic-rules.png","特徵貢獻與三種規則方向",4))
    fig,ax=plt.subplots(figsize=(8.5,3.6),layout="constrained");x=np.arange(8)
    for j,(key,label) in enumerate([("whole_p","Whole formula"),("same_weight_p","Two clauses: same weight"),("half_weight_p","Two clauses: half weight")]):
        ax.bar(x+(j-1)*.24,e[key],width=.24,label=label,color=COLORS[j])
    ax.set(xticks=x,xticklabels=[bitstring(s) for s in e["states"]],xlabel="World (F, H_A, H_B)",ylabel="Probability",title=f"CNF comparison, whole-formula weight = {e['inputs']['weight']:g}")
    ax.legend(fontsize=8,loc="upper center",bbox_to_anchor=(.5,1.0));ax.set_ylim(0,max(max(e[k]) for k in ["whole_p","same_weight_p","half_weight_p"])*1.55)
    manifest.append(finish(fig,out,"05-cnf-probabilities.png","CNF拆句後的機率比較",5))
    fig,ax=plt.subplots(figsize=(6.6,3.5),layout="constrained");x=np.arange(4)
    ax.bar(x-.16,f["original_p"],width=.32,label="Original negative weight",color=COLORS[0]);ax.bar(x+.16,f["complement_p"],width=.32,label="Complement, positive weight",color=COLORS[1])
    ax.set(xticks=x,xticklabels=[bitstring(s) for s in f["states"]],xlabel="World (H, R)",ylabel="Probability",title=f"Whole-formula complement, original w = {f['inputs']['weight']:g}",ylim=(0,1));ax.legend(fontsize=8)
    manifest.append(finish(fig,out,"06-negative-weight.png","整個公式取反後的相同機率",6))
    (Path(out)/"figures"/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    return manifest
