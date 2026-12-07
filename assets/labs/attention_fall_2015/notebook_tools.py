"""Tables and figures for the 48 explicit Fall2015 attention examples."""
from pathlib import Path
from html import escape
import json,re,math,csv
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Patch
from matplotlib.lines import Line2D
from IPython.display import display,HTML,Image,Markdown
import attention_core as C

ROOT=Path(__file__).resolve().parents[3]
LAB=Path(__file__).resolve().parent
BLUE="#2463a0";ORANGE="#e0843b";GREEN="#348f7c";GRAY="#9aabb9";RED="#b74649"
COLORS=[BLUE,ORANGE,GREEN,RED,"#7b5da8","#8b704a"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.titlesize":13,
 "axes.labelsize":11,"legend.fontsize":9,"figure.dpi":130,"savefig.dpi":150,
 "axes.spines.top":False,"axes.spines.right":False})

def read(path):return json.loads(Path(path).read_text(encoding="utf-8"))
def write_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(C.jsonable(data),ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def flatten(value,path=""):
    if isinstance(value,dict):
        for key,item in value.items():yield from flatten(item,(path+"."+str(key)).lstrip("."))
    elif isinstance(value,(list,tuple,np.ndarray)):
        for i,item in enumerate(value):yield from flatten(item,path+f"[{i}]")
    else:
        v=C.jsonable(value)
        yield {"path":path,"type":type(v).__name__,"value":v}

def scalar(value):return not isinstance(value,(dict,list,tuple,np.ndarray))
def table_name(path):return re.sub(r"[^A-Za-z0-9_-]+","__",path).strip("_")

def tables(value,path):
    if isinstance(value,dict):
        rows=[{"field":str(k),"value":C.jsonable(v)} for k,v in value.items() if scalar(v)]
        if rows:yield path,pd.DataFrame(rows)
        for k,v in value.items():
            if not scalar(v):yield from tables(v,path+"."+str(k))
    elif isinstance(value,(list,tuple,np.ndarray)):
        value=C.jsonable(value)
        if not value:return
        if all(scalar(x) for x in value):
            yield path,pd.DataFrame({"index":range(len(value)),"value":value})
        elif all(isinstance(x,dict) for x in value):
            keys=list(dict.fromkeys(k for row in value for k,v in row.items() if scalar(v)))
            if keys:yield path,pd.DataFrame([{"index":i,**{k:row.get(k) for k in keys}} for i,row in enumerate(value)])
            for i,row in enumerate(value):
                for k,v in row.items():
                    if not scalar(v):yield from tables(v,path+f"[{i}]."+k)
        elif all(isinstance(x,list) and all(scalar(y) for y in x) for x in value) and len({len(x) for x in value})==1:
            df=pd.DataFrame(value,columns=[f"column_{i}" for i in range(len(value[0]))]);df.insert(0,"row",range(len(df)))
            yield path,df
        else:
            for i,v in enumerate(value):yield from tables(v,path+f"[{i}]")

def save_table(out,name,df):
    out=Path(out);(out/"csv").mkdir(parents=True,exist_ok=True)
    path=out/"csv"/(table_name(name)+".csv");df.to_csv(path,index=False,float_format="%.17g",encoding="utf-8")
    return path

def show(df,title=None):
    if title:display(Markdown("**"+str(title)+"**"))
    html=df.to_html(index=False,border=0,float_format=lambda x:format(x,".9g"),escape=True)
    html='<div style="max-width:100%;overflow-x:auto">'+html+"</div>"
    if len(df)>35:html=f"<details><summary>完整表格（{len(df)}列）</summary>"+html+"</details>"
    display(HTML(html))

def prepare(data,result,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    write_json(out/"input-data.json",data);write_json(out/"run-results.json",result)
    inventory=[]
    for key,group in result["groups"].items():
        all_values=pd.DataFrame(list(flatten(group)))
        p=save_table(out,key+"__all_values",all_values)
        inventory.append({"group":key,"file":p.relative_to(out).as_posix(),"rows":len(all_values),"kind":"all scalar values"})
        for name,df in tables({"inputs":group["inputs"],"outputs":group["outputs"]},key):
            p=save_table(out,name,df);inventory.append({"group":key,"file":p.relative_to(out).as_posix(),"rows":len(df),"columns":list(df.columns),"kind":"displayed table"})
    write_json(out/"table-manifest.json",inventory)
    return inventory

def show_group(result,key,out):
    g=result["groups"][key]
    for area,label in [("inputs","輸入"),("outputs","計算結果")]:
        display(Markdown("### "+label))
        for name,df in tables(g[area],key+"."+area):
            show(df,name.removeprefix(key+"."))
    p=Path(out)/"csv"/(key+"__all_values.csv")
    print("全部欄位：",p.relative_to(ROOT).as_posix())

def show_figures(manifest,numbers):
    for f in manifest:
        if f["number"] in numbers:
            display(Image(filename=str(ROOT/f["path"])))
            display(Markdown(f["caption"]))

def array(x):return np.asarray(x,dtype=float)
def heat(ax,values,title,xlabels=None,ylabels=None,vmin=0,vmax=1,cmap="Blues",digits=".3g"):
    a=array(values);im=ax.imshow(a,cmap=cmap,vmin=vmin,vmax=vmax,aspect="auto")
    ax.set_title(title)
    ax.set_xticks(range(a.shape[1]),xlabels if xlabels is not None else [str(i) for i in range(a.shape[1])])
    ax.set_yticks(range(a.shape[0]),ylabels if ylabels is not None else [str(i) for i in range(a.shape[0])])
    if a.size<=60:
        middle=(vmin+vmax)/2
        for i in range(a.shape[0]):
            for j in range(a.shape[1]):
                red,green,blue,_=im.cmap(im.norm(a[i,j]))
                light=.2126*red+.7152*green+.0722*blue
                ax.text(j,i,format(a[i,j],digits),ha="center",va="center",color="white" if light<.52 else "#173142",fontsize=9 if a.shape[1]>=6 else 11)
    return im

def save_fig(fig,out,number,slug,groups,caption,manifest):
    folder=Path(out)/"figures";folder.mkdir(parents=True,exist_ok=True)
    path=folder/f"{number:02d}-{slug}.png"
    fig.tight_layout();fig.savefig(path,bbox_inches="tight");plt.close(fig)
    from PIL import Image as PILImage
    with PILImage.open(path) as im:w,h=im.size
    manifest.append({"number":number,"file":path.name,"path":path.relative_to(ROOT).as_posix(),"width":w,"height":h,"groups":groups,"caption":caption})

def extra_data(out,name,columns):
    return save_table(out,"figure_data__"+name,pd.DataFrame(columns))


def signed_heat(ax,values,title,xlabels=None,ylabels=None):
    a=np.atleast_2d(array(values));m=max(float(np.max(np.abs(a))),1e-15)
    return heat(ax,a,title,xlabels,ylabels,-m,m,"RdBu_r")

def positive_heat(ax,values,title,xlabels=None,ylabels=None,unit=False):
    a=np.atleast_2d(array(values))
    return heat(ax,a,title,xlabels,ylabels,0,1 if unit else max(float(np.max(a)),1e-15),"Blues")

def bars(ax,values,title,labels=None,ylabel=None,color=BLUE):
    values=array(values).reshape(-1)
    x=np.arange(len(values))
    ax.bar(x,values,color=color,width=.68)
    ax.axhline(0,color="#72818b",linewidth=.7)
    ax.set_xticks(x,labels if labels is not None else [str(i) for i in x])
    ax.set_title(title)
    if ylabel:ax.set_ylabel(ylabel)
    if len(values)<=10:
        span=max(np.ptp(values),np.max(np.abs(values)),.01)
        for i,v in enumerate(values):
            ax.text(i,v+(.035*span if v>=0 else -.035*span),format(v,".4g"),ha="center",va="bottom" if v>=0 else "top",fontsize=9)
        ax.margins(y=.22)

def grouped(ax,rows,title,labels=None,ylabel=None):
    names=list(rows);values=[array(rows[k]).reshape(-1) for k in names]
    x=np.arange(len(values[0]));width=.78/len(names)
    for j,(name,v) in enumerate(zip(names,values)):
        ax.bar(x+(j-(len(names)-1)/2)*width,v,width=width,label=name,color=COLORS[j%len(COLORS)])
    ax.set_xticks(x,labels if labels is not None else [str(i) for i in x])
    ax.set_title(title);ax.axhline(0,color="#72818b",linewidth=.7)
    if ylabel:ax.set_ylabel(ylabel)
    ax.margins(y=.25)
    ax.legend(frameon=False,fontsize=8,ncol=2 if len(names)>2 else 1)

def sequence_labels(tokens,labels):
    return " ".join(str(labels[t] if isinstance(labels,list) else labels[str(t)]) for t in tokens)

def make_figures(result,out):
    manifest=[]
    for key,g in result["groups"].items():
        if g["number"] in [16,32,47]:continue
        fig,caption=plot_group(g)
        save_fig(fig,out,g["number"],g["id"],[key],caption,manifest)
    write_json(Path(out)/"figure-manifest.json",manifest)
    return manifest

def plot_group(g):
    n=g["number"];p=g["inputs"];o=g["outputs"]
    if n==1:
        fig,a=plt.subplots(1,2,figsize=(10.2,4.2))
        names=["dot","cosine","bilinear","additive"]
        signed_heat(a[0],[o[k] if k!="additive" else o[k]["scores"] for k in names],"Scores",ylabels=names)
        positive_heat(a[1],[o["weight_vectors"][k] for k in names],"After softmax",ylabels=names,unit=True)
        caption="同一個 query、同一組 keys，四種打分會產生不同的權重。左圖保留原始分數，右圖把各列分別送進 softmax；色塊中的數字可直接對照下方矩陣乘法。"
    elif n==2:
        fig,a=plt.subplots(1,2,figsize=(10,4))
        rows=o["rows"];grouped(a[0],{f"T={r['temperature']:g}":r["weights"] for r in rows},"Attention by temperature",ylabel="Probability")
        bars(a[1],[r["entropy"] for r in rows],"Entropy",[f"T={r['temperature']:g}" for r in rows],"nats")
        caption="溫度控制分數差距在 softmax 裡被放大多少。右圖用熵量出分布有多分散；梯度表另列對「未除以溫度的分數」求導，因此 Jacobian 含有 1/T。"
    elif n==3:
        fig,a=plt.subplots(1,3,figsize=(11.5,3.6))
        bars(a[0],o["alpha"],"Read weights",ylabel="Probability")
        signed_heat(a[1],o["gradients"]["dK"],"Gradient to keys")
        signed_heat(a[2],o["gradients"]["dV"],"Gradient to values")
        caption=f"這輪交叉熵為 {o['loss']:.9g}。value 直接參與加權和，key 則經由分數與 softmax 改變權重；兩條梯度路徑分別列在右邊。"
    elif n==4:
        fig,a=plt.subplots(1,2,figsize=(10.3,4))
        steps=o["steps"]
        positive_heat(a[0],[s["attention"]["alpha"] for s in steps],"Attention at each output",ylabels=[f"t={s['time']}" for s in steps],unit=True)
        positive_heat(a[1],[s["probabilities"] for s in steps],"Output probabilities",ylabels=[f"gold={s['target']}" for s in steps],unit=True)
        caption="每產生一個輸出，就用當時的 hidden state 重算注意力。右圖每列標出目標 token；反傳表從最後一步往前，累加分類、hidden state 與注意力三條路徑。"
    elif n==5:
        fig,a=plt.subplots(figsize=(9.4,4.6))
        finals=[(k,b["final"][0]) for k,b in o["beams"].items()]
        vals=[math.exp(r["score"]) for _,r in finals]
        labels=[f"beam {k}: "+sequence_labels(r["tokens"],p["labels"]) for k,r in finals]
        bars(a,vals,"Best retained sequence",labels,"Sequence probability")
        a.tick_params(axis="x",labelsize=9)
        caption="長條把 beam search 最後保留的首名序列還原成連乘機率。第一步被丟掉的分支無法在下一步補回來；完整 trace 列出每輪候選、累積 log 分數與 EOS 的處理。"
    elif n==6:
        fig,a=plt.subplots(1,2,figsize=(10,4))
        signed_heat(a[0],o["annotations"],"Forward | backward annotations",xlabels=[f"f{i}" for i in range(len(o["annotations"][0])//2)]+[f"b{i}" for i in range(len(o["annotations"][0])//2)])
        bars(a[1],o["attention"]["alpha"],"Attention over positions",ylabel="Probability")
        caption="反向 RNN 的輸出先排回原句位置，再和正向向量接在一起。每一列因此同時帶著前文與後文；注意力仍然對原來的輸入位置分配權重。"
    elif n==7:
        layers=o["layers"];fig,a=plt.subplots(1,2,figsize=(10.2,4))
        bars(a[0],[len(x["annotations"]) for x in layers],"Listener time positions",[f"layer {x['layer']}" for x in layers],"Positions")
        signed_heat(a[1],o["annotations"],"Final listener annotations")
        caption="底層先跑雙向 LSTM，後續各層把相鄰兩個時間點接成較寬的輸入。左圖逐層數出剩下的時間位置；右圖是最後供 Speller 查詢的 annotation。每層門值與 cell state 都保留在表格裡。"
    elif n==8:
        fig,a=plt.subplots(1,3,figsize=(11.4,3.7))
        signed_heat(a[0],o["projected_state"],"Projected decoder state")
        signed_heat(a[1],o["projected_annotations"],"Projected annotations")
        bars(a[2],o["attention"]["alpha"],"Projected-dot attention",ylabel="Probability")
        caption="decoder state 與 annotations 各自投影後才做內積。此算例用兩維 tanh cell 讓更新順序能逐項算出；原 LAS Speller 的兩層 LSTM 架構另見講義。"
    elif n==9:
        fig,a=plt.subplots(1,2,figsize=(11,4.5))
        positive_heat(a[0],[p["previous_alpha"],o["softmax"],o["sigmoid_renormalized"],o["sharpened"],o["top_k_weights"],o["window_weights"]],"Location-aware weights",ylabels=["previous","softmax","sigmoid / sum","sharpened","top-k","window"],unit=True)
        signed_heat(a[1],o["location_features"],"Convolution of previous attention")
        caption="前一步的注意力經一維卷積，提供「剛剛看到哪裡」的線索。左圖把 sharpening、top-k 與移動視窗放在同一組分數上比較；視窗中心由前一步權重的中位位置決定。"
    elif n==10:
        fig,a=plt.subplots(1,2,figsize=(11,4))
        rows=o["layers"];x=np.arange(len(rows))
        a[0].plot(x,[r["receptive_field"] for r in rows],"-o",label="receptive field",color=BLUE)
        a[0].plot(x,[r["jump"] for r in rows],"-s",label="center spacing",color=ORANGE)
        a[0].set_xticks(x,[r["layer"] for r in rows],rotation=65,ha="right",fontsize=7)
        a[0].set_ylabel("Input pixels");a[0].set_title("Feature geometry");a[0].legend(frameon=False)
        side=p["input_side"];rf=o["final_receptive_field"];jump=o["final_stride"];center=rows[-1]["first_center"]
        a[1].add_patch(Rectangle((0,0),side,side,fill=False,color="#333",linewidth=1.5))
        for i,c in enumerate([BLUE,ORANGE]):
            a[1].add_patch(Rectangle((center-rf/2+i*jump,center-rf/2),rf,rf,facecolor=c,edgecolor=c,alpha=.25))
        a[1].set_xlim(center-rf/2-10,max(side,center+rf/2+jump)+10);a[1].set_ylim(max(side,center+rf/2)+10,center-rf/2-10);a[1].set_aspect("equal");a[1].set_title("Adjacent receptive fields")
        caption=f"最後一層的理論感受野邊長是 {rf:g}，相鄰中心只移動 {jump:g} 個輸入像素，單軸重疊 {o['neighbor_overlap_pixels']:g} 像素。右圖黑框是輸入範圍，彩框包含卷積 padding；一格 feature 所看的範圍跨過許多相鄰格。"
    elif n==11:
        fig,a=plt.subplots(1,3,figsize=(11.5,3.8))
        positive_heat(a[0],[o["lstm"][k] for k in ["i","f","o"]],"LSTM gates",ylabels=["input","forget","output"],unit=True)
        signed_heat(a[1],[o["lstm"][k] for k in ["g","cell","hidden"]],"Candidate, cell, hidden",ylabels=["candidate","cell","hidden"])
        bars(a[2],o["probabilities"],"Caption next token",ylabel="Probability")
        caption="先讀出影像 context，再和上一個字、上一個 hidden state 一起送進 LSTM。門值決定寫入、保留與輸出多少；中間的 cell state 和真正拿來分類的 hidden state 都列出來。"
    elif n==12:
        fig,a=plt.subplots(1,2,figsize=(10.5,4.1))
        bars(a[0],[o["prediction_at_mean"],o["mean_prediction"]],"Order of averaging",["f(E[value])","E[f(value)]"],"Positive-class probability")
        bars(a[1],[o["expected_log_likelihood"],o["log_mean_likelihood"]],"Jensen comparison",["E[log p]","log E[p]"],"Log likelihood")
        caption=f"左圖比較先平均 context 再過非線性輸出，和先逐位置預測再平均。右圖比較兩種 log likelihood，本輪差距為 {o['jensen_gap']:.9g}；硬式注意力的下界從這裡出現。"
    elif n==13:
        fig,a=plt.subplots(1,2,figsize=(10.5,4.2))
        rows=o["baselines"];labels=["zero","mean reward","min variance"]
        bars(a[0],[r["expected_estimate"] for r in rows],"Expected gradient",labels)
        grouped(a[1],{"one draw":[r["single_sample_variance"] for r in rows],"mean of two":[r["two_sample_variance"] for r in rows]},"Estimator variance",labels)
        caption="三種 baseline 的期望梯度相同，抽一次時的變異數卻不同。完整表格列出兩次獨立抽樣的所有配對與機率，右圖用這些結果算出平均估計量的變異數。"
    elif n==14:
        fig,a=plt.subplots(1,2,figsize=(10.4,4))
        bars(a[0],o["cumulative_attention"],"Attention accumulated over outputs",ylabel="Column sum")
        a[0].axhline(1,color=ORANGE,linestyle="--",label="coverage target");a[0].legend(frameon=False)
        signed_heat(a[1],np.concatenate([array(o["contexts"]),array(o["gated_contexts"])],axis=1),"Context | gated context")
        caption=f"coverage penalty 檢查各位置跨輸出步的權重總和；本輪加權 penalty 為 {o['penalty']:.9g}，此矩陣尺寸下的最小值為 {o['minimum_weighted_penalty']:.9g}。右圖再看 beta gate 如何縮放讀出的向量。"
    elif n==15:
        fig,a=plt.subplots(1,2,figsize=(10.4,4))
        grouped(a[0],{"original":o["original"]["context"],"permuted":o["permuted"]["context"]},"Frames permuted together",ylabel="Read coordinate")
        grouped(a[1],{"original":o["with_position"]["context"],"permuted":o["permuted_with_fixed_positions"]["context"]},"Position stays at each slot",ylabel="Read coordinate")
        caption="左圖把內容向量與它的配分一起換位，加權和保持相同。右圖把時間位置留在原來的格子，只交換影像內容；這時分數與讀出的向量就會改變。"

    elif n==17:
        fig,a=plt.subplots(1,2,figsize=(10.2,4))
        positive_heat(a[0],[r["attention"]["alpha"] for r in o["steps"]],"Attention across hops",ylabels=[f"hop {i+1}" for i in range(len(o["steps"]))],unit=True)
        signed_heat(a[1],[p["q"]]+[r["next_query"] for r in o["steps"]],"Query after each read",ylabels=["initial"]+[f"after {i+1}" for i in range(len(o["steps"]))])
        caption="每次讀取都先用 query 和 keys 配對，再把加權 values 加回 query。第二跳拿到的問題向量已含第一跳的線索，兩跳的權重因此會不同。"
    elif n==18:
        fig,a=plt.subplots(1,2,figsize=(10.2,4.1))
        grads=o["gradients"]
        signed_heat(a[0],array(grads["keys"]).reshape(-1,len(p["q"])),"Key gradients: hop 1 then hop 2")
        signed_heat(a[1],array(grads["values"]).reshape(-1,len(p["q"])),"Value gradients: hop 1 then hop 2")
        caption="答案的誤差先傳回第二跳，再沿著更新後的 query 回到第一跳。兩側圖把各 hop 的 key/value 梯度逐列排開；下方 backward_steps 保留各次讀取內部的 softmax 導數。"
    elif n==19:
        fig,a=plt.subplots(1,2,figsize=(10.4,4))
        positive_heat(a[0],o["one_based_position_weights"],"Position coefficients")
        grouped(a[1],{"bag of words":o["bow"],"BOW permuted":o["permuted_bow"],"position encoded":o["positioned_vector"],"PE permuted":o["permuted_positioned_vector"]},"Sentence vectors",ylabel="Coordinate")
        caption="位置係數逐座標乘到每個詞，再把詞向量加總。右圖沿用同一批詞、只換順序，能直接看出哪些資訊被加總消掉，哪些由位置係數留下。公式裡的位置 j 與座標 k 都從 1 開始。"
    elif n==20:
        fig,a=plt.subplots(1,2,figsize=(10.1,4))
        signed_heat(a[0],o["keys_with_time"],"Keys after temporal encoding")
        grouped(a[1],{"content only":o["without_time"]["alpha"],"content + time":o["with_time"]["alpha"]},"Attention over memory slots",ylabel="Probability")
        caption="內容相同的記憶在左邊加入不同時間向量。右圖顯示 query 如何因此區分各格；資料中的 facts_newest_first 明列哪一格代表較新的事件。"
    elif n==21:
        fig,a=plt.subplots(1,2,figsize=(10.5,4))
        paths=o["embedding_gradient_paths"]
        signed_heat(a[0],np.concatenate([array(paths["C1_from_hop1_values"]),array(paths["C1_from_hop2_keys"]),array(o["embedding_gradients"]["C1"])],axis=1),"C1: value path | key path | sum")
        counts=o["parameter_counts"]
        bars(a[1],[counts["shared_with_output_bias"],counts["untied_two_hops_plus_query_plus_output"]],"Embedding + output parameter count",["adjacent tying","untied"],"Parameters")
        caption="C1 同時是第一跳的 value embedding 與第二跳的 key embedding，更新時把兩條梯度相加。左圖將兩項與總和排在同一列；右圖按此例的詞彙量、維度及 output bias 計算參數數量。"
    elif n==22:
        fig,a=plt.subplots(1,2,figsize=(10.3,4))
        steps=o["steps"]
        positive_heat(a[0],[s["attention"]["alpha"] for s in steps],"Shared memory, changing query",ylabels=[f"hop {i+1}" for i in range(len(steps))],unit=True)
        signed_heat(a[1],o["shared_gradients"]["H"],"Sum of gradients to shared H")
        caption="每一跳共用 K、V 與 H，query 仍逐跳改變。反傳先算每次使用的貢獻，再加到同一個參數；右圖是所有 hop 對 H 的梯度總和。"
    elif n==23:
        fig,a=plt.subplots(1,2,figsize=(10.2,5.1))
        positive_heat(a[0],o["full_weights"],"Original table: all 8 facts",xlabels=["hop 1","hop 2","hop 3"],ylabels=[f"fact {i+1}" for i in range(len(o["full_weights"]))],unit=True)
        grouped(a[1],{"all facts":o["full_column_sums"],"lecture excerpt":o["lecture_column_sums"]},"Mass retained in each column",["hop 1","hop 2","hop 3"],"Sum")
        caption="原論文完整表格有八句事件，課堂投影片節錄其中五句。逐欄加總後，第一跳節錄值合計 0.96；其餘 0.04 位於未列入投影片的事件。完整句子、問題與答案都保留在下面的原表。"
    elif n==24:
        trace=o["state_trace"];places=list(dict.fromkeys(x["state"][k] for x in trace for k in ["Bilbo","Frodo","ring_place"] if x["state"][k] is not None))
        fig,a=plt.subplots(figsize=(10.6,4.6))
        for j,(k,label) in enumerate([("Bilbo","Bilbo"),("Frodo","Frodo"),("ring_place","ring")]):
            y=[np.nan if x["state"][k] is None else places.index(x["state"][k])+.045*(j-1) for x in trace]
            a.step(range(len(trace)),y,where="post",label=label,color=COLORS[j],marker=["o","s","^"][j],markersize=5)
        a.set_yticks(range(len(places)),places);a.set_xticks(range(len(trace)));a.set_xlabel("Resolved event index");a.set_title("Locations after each event");a.legend(frameon=False,loc="upper left",bbox_to_anchor=(1,1))
        caption="沿著已解析的故事事件追蹤人與戒指的位置：人帶著戒指移動時，兩條線一起移動；放下後，人物可以離開，戒指留在原地。下方列出影片的三個問題、支持句與程式重建的答案。"
    elif n==25:
        fig,a=plt.subplots(1,2,figsize=(10.2,4.1))
        passes=o["passes"]
        positive_heat(a[0],[[f["gate"] for f in x["facts"]] for x in passes],"Fact gates per episode",ylabels=[f"pass {i+1}" for i in range(len(passes))],unit=True)
        signed_heat(a[1],[p["m0"]]+[x["memory_gru"]["hidden"] for x in passes],"Memory after each episode",ylabels=["initial"]+[f"pass {i+1}" for i in range(len(passes))])
        caption="DMN 每輪先重新評估各句與問題、舊記憶的關係，再依序讀過句子形成 episode。左圖每個 gate 獨立控制句子的寫入程度；右圖顯示 episode 再經 memory GRU 更新後的記憶。"
    elif n==26:
        fig,a=plt.subplots(1,2,figsize=(10.2,4))
        bars(a[0],o["attention"]["alpha"],"Attention over document positions",ylabel="Probability")
        bars(a[1],o["probabilities"],"Output vocabulary",ylabel="Probability")
        caption="Attentive Reader 用整個問題的向量對文章位置打分，讀出的文章向量再和問題合併來預測答案。左圖橫軸是文章位置，右圖橫軸是輸出詞彙；兩者的索引各有自己的意義。"
    elif n==27:
        fig,a=plt.subplots(1,2,figsize=(10.2,4.1))
        positive_heat(a[0],[s["alpha"] for s in o["steps"]],"Attention at each query position",ylabels=[f"query {s['query_index']}" for s in o["steps"]],unit=True)
        signed_heat(a[1],[s["read"] for s in o["steps"]],"Accumulated document read")
        caption="Impatient Reader 每讀到問題的一個位置，就重新看文章並更新 read vector。計算表把本輪內容加權和與上一輪經轉換的 read 分開，最後再相加；右圖保留累積後的結果。"
    elif n==28:
        fig,a=plt.subplots(1,2,figsize=(10.3,4))
        grouped(a[0],{"original":o["original_probabilities"],"renamed":o["permuted_probabilities"]},"Probabilities by vocabulary ID")
        bars(a[1],[o["old_gold_probability"],o["new_gold_probability"],o["entity_mass"]],"Answer and entity mass",["gold before","gold after","all entities"],"Probability")
        caption="entity ID 換名時，答案索引與對應 logits 一起換位，所以正確答案的機率保持不變。原模型 softmax 的分母包含一般詞與 entity IDs；表格另算只保留 entities 再正規化時會得到的數值。"
    elif n==29:
        fig,a=plt.subplots(1,3,figsize=(11.6,3.8))
        positive_heat(a[0],o["pooling_matrix"],"Local averaging matrix")
        signed_heat(a[1],o["pooled_values"],"Smoothed value embeddings")
        bars(a[2],o["attention"]["alpha"],"Attention from output context",ylabel="Probability")
        caption="最近幾個輸出詞先投影成 query，來源詞以 match embedding 配對，再讀取平滑過的 value embedding。此算例的平滑用固定平均與零填補，每個邊界係數都列在左圖；原 NAMAS 的學習式平滑設定見正文。"
    elif n==30:
        beams=o["beams"];fig,a=plt.subplots(1,2,figsize=(11.2,4.4))
        for j,(k,b) in enumerate(beams.items()):
            a[0].plot([s["time"] for s in b["trace"]],[s["kept"][0]["score"] for s in b["trace"]],"-o",label=f"beam {k}",color=COLORS[j])
        a[0].set_xlabel("Output step");a[0].set_ylabel("Accumulated log probability");a[0].set_title("Best retained prefix");a[0].legend(frameon=False)
        finals=[(k,b["final"][0]) for k,b in beams.items()]
        bars(a[1],[math.exp(x["score"]) for _,x in finals],"Final sequence probability",[f"beam {k}" for k,_ in finals])
        caption="每次展開候選都會依新的輸出前綴重算 query、注意力與下一詞分布。固定長度設定先產生指定詞數再接 EOS；累積分數使用原完整詞彙 softmax 的機率，逐輪前綴與最終文字列在表格。"
    elif n==31:
        fig,a=plt.subplots(1,2,figsize=(10.5,4))
        bars(a[0],o["retrieval_cosines"],"Image-caption cosine similarity",ylabel="Cosine")
        grouped(a[1],{"retrieved mean":o["selected_vector_mean"],"style shift":o["style_displacement"],"decoder input":o["decoder_condition"]},"Changing the sentence condition",ylabel="Coordinate")
        caption="先用共同 embedding 空間挑出相近的 captions，再平均它們的 skip-thought vectors。右圖把來源風格移往目標風格的位移加到平均向量上，得到送進 decoder 的條件。"

    elif n==33:
        fig,a=plt.subplots(1,2,figsize=(10.4,4.2))
        signed_heat(a[0],p["U"],"Input image and sampling grid")
        xy=array(o["sampling"]["pixel_xy"]);grid=xy.reshape(p["out_h"],p["out_w"],2)
        for row in grid:a[0].plot(row[:,0],row[:,1],"o-",color="#f4bb40",markeredgecolor="#333")
        for col in grid.transpose(1,0,2):a[0].plot(col[:,0],col[:,1],"-",color="#f4bb40")
        for j,(x,y) in enumerate(xy):a[0].annotate(str(j),(x,y),xytext=(5,5),textcoords="offset points",color="#111",fontsize=9)
        signed_heat(a[1],array(o["sampling"]["values"]).reshape(p["out_h"],p["out_w"]),"Bilinearly sampled output")
        caption="輸出網格的每一點先經 theta 映到來源座標，再讀取附近像素的加權和。左圖黃線連起實際取樣點，右圖依輸出位置排回影像；normalized coordinate 轉像素時採 align-corners。"
    elif n==34:
        fig,a=plt.subplots(1,2,figsize=(10.3,4))
        signed_heat(a[0],o["input_gradient"],"Gradient to input pixels")
        signed_heat(a[1],o["theta_gradient"],"Gradient to affine theta",xlabels=["x coefficient","y coefficient","translation"],ylabels=["source x","source y"])
        caption="同一個上游訊號有兩條回傳路徑：取樣係數把梯度分給像素，係數對座標的導數則改變 theta。每個 sample 的四角係數與 source-coordinate gradients 都保留在下方。"
    elif n==35:
        fig,a=plt.subplots(1,3,figsize=(11.5,3.9))
        before=o["before"];after=o["after"]
        values=[array(x["sampling"]["values"]).reshape(p["out_h"],p["out_w"]) for x in [before,after]]
        bound=max(np.max(np.abs(x)) for x in values)
        for ax,v,title in zip(a[:2],values,["Crop before update","Crop after update"]):heat(ax,v,title,vmin=-bound,vmax=bound,cmap="RdBu_r")
        grouped(a[2],{"before":before["probabilities"],"after":after["probabilities"]},"Class probabilities")
        caption=f"固定輸入 U，以學習率 {p['eta']:g} 同時更新 theta、輸出權重與 bias。交叉熵從 {before['loss']:.9g} 變成 {after['loss']:.9g}；兩張 crop 共用色階，可以直接看出取樣位置改動後的像素變化。"
    elif n==36:
        fig,a=plt.subplots(1,2,figsize=(11.5,5.8))
        signed_heat(a[0],p["U"],"Boundary and knot sample locations")
        xy=array(o["sampling"]["pixel_xy"]);a[0].scatter(xy[:,0],xy[:,1],facecolors="none",edgecolors=ORANGE,s=130,linewidths=2)
        for i,(x,y) in enumerate(xy):a[0].annotate(str(i),(x,y),xytext=(6,6),textcoords="offset points",color="#111")
        a[0].set_xlim(min(-.5,xy[:,0].min()-.3),max(len(p["U"][0])-.5,xy[:,0].max()+.3))
        a[0].set_ylim(max(len(p["U"])-.5,xy[:,1].max()+.3),min(-.5,xy[:,1].min()-.3))
        rows=[];labels=[]
        for i,d in enumerate(o["derivatives"]):
            for dim in range(2):
                s=d["one_sided"][dim];rows.append([d["chosen_derivative"][dim],s["left_slope"],s["right_slope"]]);labels.append(f"point {i} / {'xy'[dim]}")
        signed_heat(a[1],rows,"Chosen derivative and one-sided slopes",xlabels=["chosen","left","right"],ylabels=labels)
        caption="圖中把整數像素、邊界與格點間的位置放在一起。三角核在折點處採導數 0；左右單側斜率可能不同，所以表格把兩邊的數值分開保留，格點間則可直接對上一般導數。"
    elif n==37:
        fig,a=plt.subplots(1,2,figsize=(10.4,4))
        bars(a[0],o["cosine"],"Key-memory cosine",ylabel="Cosine")
        positive_heat(a[1],[p["previous"],o["content"],o["gated"]],"Interpolation of probability vectors",ylabels=["previous","content softmax","gated"],unit=True)
        caption=f"先用 beta={p['beta']:g} 放大 cosine 分數並做 softmax，再用 gate={p['gate']:g} 混合內容權重與前一步位置。右圖把機率空間中的三組向量並列。"
    elif n==38:
        fig,a=plt.subplots(1,2,figsize=(10.6,4.5))
        forward=o["forward"]
        positive_heat(a[0],[forward[k] for k in ["content","gated","shifted","weights"]],"Addressing stages",ylabels=["content","gate","circular shift","sharpen"],unit=True)
        b=o["backward"];bars(a[1],[b["beta"],b["gate"],b["gamma"]],"Gradient to scalar controls",["beta","gate","gamma"])
        caption="位址依序經過內容查詢、位置混合、環狀位移與 sharpening。shift 的正 offset 把舊格 j 的權重移到 j+offset；右圖追蹤給定 read objective 對三個控制量的梯度。"
    elif n==39:
        fig,a=plt.subplots(2,2,figsize=(9.4,6.7))
        panels=[(p["M"],"Old memory"),(o["write"]["erased"],"After erase"),(o["write"]["addition"],"Added values"),(o["write"]["memory"],"New memory")]
        bound=max(np.max(np.abs(array(v))) for v,_ in panels)
        for ax,(v,t) in zip(a.flat,panels):heat(ax,v,t,vmin=-bound,vmax=bound,cmap="RdBu_r")
        caption="先把每格舊內容乘上 1−weight×erase，再加上 weight×add。四張圖使用相同色階；新記憶寫好後，以另一組 read weights 讀取，所有像素式的乘加與梯度都列在表格。"
    elif n==40:
        fig,a=plt.subplots(1,3,figsize=(12,4.3))
        steps=o["steps"]
        positive_heat(a[0],[s["address"]["weights"] for s in steps],"Address at each step",unit=True)
        signed_heat(a[1],[array(s["write"]["memory"]).reshape(-1) for s in steps],"Memory after each write")
        positive_heat(a[2],[s["probabilities"] for s in steps],"Output probabilities",unit=True)
        caption="controller 先讀上一個 read vector，產生本輪的 key、gate、shift、erase 與 add；本例依舊記憶定址，寫入後再讀新記憶。中圖每列攤平成 slot 0 的各維、slot 1 的各維，依此類推。"
    elif n==41:
        fig,a=plt.subplots(1,3,figsize=(11.5,4))
        panels=[(o["memory"],"Erase all, then add all"),(o["sequential_erase_add_variant"][-1],"Sequential: head 1 then 2"),(o["reversed_head_order"]["sequential_erase_add_variant"][-1],"Sequential: head 2 then 1")]
        bound=max(np.max(np.abs(array(v))) for v,_ in panels)
        for ax,(v,t) in zip(a,panels):heat(ax,v,t,vmin=-bound,vmax=bound,cmap="RdBu_r")
        caption="原 NTM 多頭寫入先共同完成 erase，再把各頭 add 相加。若改成一個頭 erase/add 完才換下一個頭，後面的 erase 會碰到前面剛加的內容；右兩圖呈現這種順序差異。"
    elif n==42:
        fig,a=plt.subplots(1,3,figsize=(11.5,4))
        vals=[o["NTM1_hidden"],o["NTM2_lower"]];bound=max(np.max(np.abs(array(v))) for v in vals)
        for ax,v,t in zip(a[:2],vals,["NTM1 mixed hidden memory","NTM2 mixed lower memory"]):heat(ax,v,t,vmin=-bound,vmax=bound,cmap="RdBu_r")
        grouped(a[2],{"NTM1":o["NTM1_read"],"NTM2":o["NTM2_read"]},"Read vectors")
        caption="NTM1 混合舊 hidden memory 與本輪 content memory；NTM2 先讓上下層各自寫入，再把上層資訊混入下層。相同讀取權重套到兩個結果，便得到右邊不同的 read vectors。"
    elif n==43:
        fig,a=plt.subplots(1,2,figsize=(10.5,4.5))
        signed_heat(a[0],[p["previous"],o["push"],o["pop"],o["noop"],o["stack"]],"Candidate stacks and weighted result",ylabels=["previous","push","pop","noop","result"])
        bars(a[1],p["probabilities"],"Action probabilities",["push","pop","noop"],"Probability")
        caption="push、pop 與 noop 各自先產生一個完整候選 stack，再依操作機率逐格相加。左圖第一欄是頂端；超出有效堆疊範圍的格子使用資料指定的 empty 值。"
    elif n==44:
        fig,a=plt.subplots(1,2,figsize=(10.5,4.7))
        steps=o["steps"]
        positive_heat(a[0],[s["actions"] for s in steps],"Action probabilities over time",xlabels=["push","pop","noop"],unit=True)
        signed_heat(a[1],[s["stack_update"]["stack"] for s in steps],"Stack after each input")
        caption="每一步先讀舊 stack 的頂端 k 格，再用 sigmoid hidden state 決定操作機率與新值。輸出分類使用當步 hidden state；stack 對後續預測的影響沿時間反傳，所以最後一步操作的梯度要按這個計算順序解讀。"
    elif n==45:
        fig,a=plt.subplots(1,2,figsize=(10.8,4.3))
        positive_heat(a[0],[o[k] for k in ["lecture_simplified_weights","paper_content","paper_after_probability_gate","paper_after_shift","paper_after_sharpen"]],"Two addressing constructions",ylabels=["lecture weights","paper content","paper gate","paper shift","paper sharpen"],unit=True)
        grouped(a[1],{"lecture":o["lecture_read"],"paper":o["paper_read"]},"Resulting read vector")
        caption="課堂簡圖先混合 raw cosine 與前一步權重，再做 softmax；原論文先把內容分數變成機率，才做 gate、shift 與 sharpening。沿用同一批輸入重算，右圖顯示兩種構造各自讀到的結果。"
    elif n==46:
        fig,a=plt.subplots(1,2,figsize=(10.5,4.4))
        recurrent=o["recurrent"];memory=o["memory"]
        grouped(a[0],{"H x H":[r["simple_recurrent_matrix_weights"] for r in recurrent],"LSTM cell":[r["LSTM_cell_weights_and_bias"] for r in recurrent]},"Recurrent parameter counts",[f"H={r['H']}" for r in recurrent],"Parameters")
        grouped(a[1],{"stored scalars":[r["stored_scalars"] for r in memory],"match MACs":[r["dot_match_MACs"] for r in memory],"read MACs":[r["weighted_read_MACs"] for r in memory]},"External-memory size and work",[f"N={r['slots']}" for r in memory],"Count")
        caption="左圖依 hidden size 計算 recurrent matrix 與完整 LSTM cell 的參數；右圖固定每格寬度，增加格數。儲存量、一次 dot match 與 weighted read 都隨格數成長，erase/add 的乘加次數另列在表格。"
    elif n==48:
        fig,a=plt.subplots(1,2,figsize=(10.6,5))
        steps=o["steps"];labels=[f"{i}: {s['token']}" for i,s in enumerate(steps)]
        vals=[array([s[k]["stack"] for s in steps]) for k in ["soft_update","rounded_update"]];bound=max(np.max(np.abs(v)) for v in vals)
        for ax,v,t in zip(a,vals,["Soft action mixture","Argmax action"]):heat(ax,v,t,ylabels=labels,vmin=-bound,vmax=bound,cmap="RdBu_r")
        caption="同一串輸入，左邊依三種操作的機率混合，右邊每步只保留最大機率的操作。逐列看 push/pop 後的 stack，就能看到軟式插值如何留下殘值；此例的操作機率由輸入資料明確給定。"
    else:
        raise ValueError(f"No figure is needed for group {n}")
    return fig,caption
