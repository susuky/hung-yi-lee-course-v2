"""Small numerical examples for the 2024 vision-language primer."""
from pathlib import Path
import contextlib
import io
import itertools
import json
import math
import types
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "experiments/output/vlm-intro2024"
FIGURES = ROOT / "assets/figures/vlm-intro2024"
plt.rcParams.update({"font.sans-serif":["Microsoft JhengHei","Arial","DejaVu Sans"],
                     "axes.unicode_minus":False, "font.size":12, "figure.dpi":130})
COLORS = ["#2368a2","#dd7419","#238c6d","#8b5fb3"]

def save(fig, directory, name):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    path = directory / (name + ".png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(path)

def softmax(x, axis=-1):
    x = np.asarray(x, dtype=float)
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)

def pairing(figdir=FIGURES, positive_logit=2.0, batches=(2,4,16,64)):
    logits = np.array([[positive_logit,0.0],[0.0,positive_logit]])
    labels = 2*np.eye(2)-1
    clip_loss = float(-np.log(np.diag(softmax(logits))).mean())
    terms = np.logaddexp(0, -labels*logits)
    siglip_loss = float(terms.sum()/len(logits))
    b = np.array(batches, dtype=int)
    row_probs = np.exp(positive_logit)/(np.exp(positive_logit)+b-1)
    pair_prob = 1/(1+np.exp(-positive_logit))
    fig, ax = plt.subplots(figsize=(8.6,4.6))
    ax.plot(b,row_probs,"o-",label="Softmax：同列的候選一起正規化",color=COLORS[0])
    ax.plot(b,np.full(len(b),pair_prob),"s--",label="Sigmoid：固定這一對的 logit",color=COLORS[1])
    ax.set_xscale("log",base=2); ax.set_xticks(b,labels=[str(v) for v in b])
    ax.set(xlabel="批次 B（1 個正配對、B-1 個負配對）",ylabel="正配對的函數輸出",
           ylim=(0,1.03),title=f"固定正配對 logit={positive_logit:g}，其餘 logit=0")
    ax.grid(alpha=.2);ax.legend(fontsize=10)
    result={"positive_logit":positive_logit,"logits":logits.tolist(),
            "clip_symmetric_loss":clip_loss,"siglip_terms":terms.tolist(),
            "siglip_loss_sum_divided_by_B":siglip_loss,
            "siglip_mean_over_all_pairs":float(terms.mean()),"batches":b.tolist(),
            "softmax_positive":row_probs.tolist(),"sigmoid_positive":float(pair_prob),
            "zero_similarity_balancing_bias":{str(int(n)):float(-np.log(n-1)) for n in b}}
    result["figure"]=save(fig,figdir,"pairing");return result

def projection(figdir=FIGURES):
    z=np.array([[1.,2.,0.],[0.,1.,3.]])
    w=np.array([[1.,0.,1.,0.],[0.,1.,1.,0.],[0.,0.,0.,2.]])
    h=z@w
    fig,axes=plt.subplots(1,3,figsize=(10,3.5),gridspec_kw={"width_ratios":[3,4,4]})
    for ax,m,title in zip(axes,[z,w,h],["視覺特徵 Z（2×3）","投影 W（3×4）","送入語言模型 H（2×4）"]):
        ax.imshow(m,cmap="Blues",vmin=0,vmax=max(1,float(m.max())))
        for (r,c),v in np.ndenumerate(m):ax.text(c,r,f"{v:g}",ha="center",va="center",color="white" if v>m.max()*.6 else "#17232d")
        ax.set_title(title,fontsize=11);ax.set_xticks(range(m.shape[1]));ax.set_yticks(range(m.shape[0]))
    return {"Z":z.tolist(),"W":w.tolist(),"H":h.tolist(),"linear_1024_to_4096_with_bias":1024*4096+4096,
            "two_layer_1024_4096_4096_with_bias":1024*4096+4096+4096*4096+4096,
            "figure":save(fig,figdir,"projection")}

def query_attention(figdir=FIGURES):
    # Toy Q-Former self-attention masks: 2 query positions + 3 text positions.
    q,t=2,3;n=q+t
    itc=np.zeros((n,n),dtype=int);itc[:q,:q]=1;itc[q:,q:]=1
    itg=np.zeros((n,n),dtype=int);itg[:q,:q]=1;itg[q:,:q]=1;itg[q:,q:]=np.tril(np.ones((t,t),dtype=int))
    itm=np.ones((n,n),dtype=int)
    fig,axes=plt.subplots(1,3,figsize=(9.5,4))
    names=["Q0","Q1","T0","T1","T2"]
    for ax,m,title in zip(axes,[itc,itg,itm],["ITC：各讀各的","ITG：文字讀圖與前文","ITM：雙向比對"]):
        ax.imshow(m,vmin=0,vmax=1,cmap="Blues");ax.set_xticks(range(n),names,rotation=45);ax.set_yticks(range(n),names)
        ax.set_title(title,fontsize=11);ax.set_xlabel("被讀取的位置（key）")
        for (r,c),v in np.ndenumerate(m):ax.text(c,r,str(v),ha="center",va="center",color="white" if v else "#333")
    axes[0].set_ylabel("正在更新的位置（query）")
    queries=np.array([[1.,0.],[0.,1.]])
    keys=np.array([[1.,0.],[0.,1.],[1.,1.],[0.,0.]])
    values=np.array([[1.,0.],[0.,1.],[1.,1.],[.5,.5]])
    weights=softmax(queries@keys.T/math.sqrt(2));readout=weights@values
    return {"ITC":itc.tolist(),"ITG":itg.tolist(),"ITM":itm.tolist(),
            "Q":queries.tolist(),"K":keys.tolist(),"V":values.tolist(),
            "cross_attention_weights":weights.tolist(),"cross_attention_output":readout.tolist(),
            "figure":save(fig,figdir,"query-masks")}

def token_budget(figdir=FIGURES,text_tokens=256,resolution=336,patch=14,queries=32,views=5):
    per_view=(resolution//patch)**2
    visual=[per_view,queries,views*per_view]
    total=[text_tokens+x for x in visual]
    pairs=[x*(x+1)//2 for x in total]
    labels=[f"逐 patch\n{resolution}×{resolution}",f"固定 {queries} queries",f"{views} 個視角\n各保留 {per_view} 格"]
    fig,axes=plt.subplots(1,2,figsize=(10,4.7))
    for ax,vals,title in zip(axes,[total,pairs],["送進 decoder 的總位置數","一層、一個 head 的因果可見配對"]):
        bars=ax.bar(range(3),vals,color=COLORS[:3])
        ax.set_xticks(range(3),labels,fontsize=10);ax.set_title(title,fontsize=12)
        ax.set_ylim(0,max(vals)*1.2)
        for rect,v in zip(bars,vals):ax.text(rect.get_x()+rect.get_width()/2,v,f"{v:,}",ha="center",va="bottom",fontsize=10)
    axes[0].set_ylabel("文字＋視覺位置");axes[1].set_ylabel("L(L+1)/2")
    return {"text_tokens":text_tokens,"resolution":resolution,"patch":patch,"queries":queries,"views":views,
            "patches_per_view":per_view,"visual_tokens":visual,"total_positions":total,
            "causal_pairs":pairs,"dense_L_squared":[x*x for x in total],
            "five_view_to_single_causal_ratio":pairs[2]/pairs[0],
            "figure":save(fig,figdir,"token-budget")}

def grounding(figdir=FIGURES,pred=(40,50,90,100)):
    truth=np.array([10.,20.,70.,80.]);pred=np.array(pred,dtype=float)
    wh=np.maximum(0,np.minimum(truth[2:],pred[2:])-np.maximum(truth[:2],pred[:2]))
    inter=float(np.prod(wh));areas=[float(np.prod(b[2:]-b[:2])) for b in [truth,pred]]
    union=sum(areas)-inter;iou=inter/union
    fig,ax=plt.subplots(figsize=(6,5.6))
    for b,c,label in zip([truth,pred],COLORS,["標註框","預測框"]):
        ax.add_patch(Rectangle(b[:2],*(b[2:]-b[:2]),fill=False,linewidth=3,color=c,label=label))
        ax.text(b[0]+1,b[1]+3,f"{label} {b.astype(int).tolist()}",fontsize=9,color=c,va="top")
    ax.set(xlim=(0,110),ylim=(110,0),xlabel="x",ylabel="y",title=f"交集 {inter:g} ÷ 聯集 {union:g} = IoU {iou:.4f}")
    ax.set_aspect("equal");ax.grid(alpha=.2);ax.legend(loc="lower left")
    return {"truth":truth.tolist(),"prediction":pred.tolist(),"intersection":inter,"areas":areas,
            "union":union,"iou":iou,"figure":save(fig,figdir,"grounding-iou")}

def winoground_flags(scores):
    s=np.asarray(scores,dtype=float) # row=image; column=caption
    text=bool(s[0,0]>s[0,1] and s[1,1]>s[1,0])
    image=bool(s[0,0]>s[1,0] and s[1,1]>s[0,1])
    return {"text":int(text),"image":int(image),"group":int(text and image)}

def composition(figdir=FIGURES):
    cases={"四個比較都過":[[.9,.2],[.3,.8]],"選對文字，挑圖失敗":[[.9,.8],[.1,.6]],"只偏好文字 C0":[[.8,.2],[.8,.2]]}
    fig,axes=plt.subplots(1,3,figsize=(10,3.9))
    result={}
    for ax,(name,s) in zip(axes,cases.items()):
        f=winoground_flags(s);result[name]={"scores":s,**f}
        ax.imshow(s,vmin=0,vmax=1,cmap="Blues")
        for (r,c),v in np.ndenumerate(s):ax.text(c,r,f"{v:.1f}",ha="center",va="center",color="white" if v>.6 else "#222")
        ax.set_xticks([0,1],["C0","C1"]);ax.set_yticks([0,1],["I0","I1"])
        ax.set_title(name,fontsize=11);ax.set_xlabel(f"Text {f['text']} / Image {f['image']} / Group {f['group']}",fontsize=10)
    result["figure"]=save(fig,figdir,"winoground")
    flags=[];ranks=[]
    for order in itertools.permutations(range(4)):
        s=np.array(order).reshape(2,2);ranks.append(s.tolist());flags.append(list(winoground_flags(s).values()))
    a=np.array(flags);fig,ax=plt.subplots(figsize=(6.2,7.7))
    ax.imshow(a,cmap="Blues",vmin=0,vmax=1,aspect="auto")
    ax.set_xticks([0,1,2],["Text","Image","Group"]);ax.set_yticks(range(24),[str(i+1) for i in range(24)],fontsize=8)
    ax.set(ylabel="四個分數的 24 種不同高低順序",title="嚴格排序：Text 6/24、Image 6/24、Group 4/24")
    for (r,c),v in np.ndenumerate(a):ax.text(c,r,str(v),ha="center",va="center",fontsize=8,color="white" if v else "#222")
    result["random_ranking"]={"all_score_rankings":ranks,"pass_counts":a.sum(axis=0).tolist(),"denominator":24,
                              "rates":a.mean(axis=0).tolist(),"figure":save(fig,figdir,"random-ranking")}
    result["ties"]={"all_equal":winoground_flags([[.5,.5],[.5,.5]]),
                    "argmax_positive_always_first":float(np.mean(np.argmax(np.full((4,2),.5),axis=1)==0))}
    return result

def official_vqa_class():
    p=ROOT/"sources/code/vlm-intro2024/vqaEval.py"
    code=p.read_text(encoding="utf-8")
    # Python 3 syntax: print calls and raw regex literals; metric and normalization stay verbatim.
    code=code.replace('print "computing accuracy"','print("computing accuracy")')
    code=code.replace('print "Done computing accuracy"','print("Done computing accuracy")')
    code=code.replace('re.compile("', 're.compile(r"')
    ns={};exec(compile(code,str(p),"exec"),ns);return ns["VQAEval"]

def vqa_consensus(figdir=FIGURES):
    def consensus(k):
        return (k*min(1,max(0,k-1)/3)+(10-k)*min(1,k/3))/10
    qa={k:{"question_type":"color","answer_type":"other","answers":[{"answer_id":i+1,"answer":"red" if i<k else "blue"} for i in range(10)]} for k in range(11)}
    qa[11]={"question_type":"number","answer_type":"number","answers":[{"answer_id":i+1,"answer":"2" if i<3 else "3"} for i in range(10)]}
    qa[12]={"question_type":"number","answer_type":"number","answers":[{"answer_id":i+1,"answer":"2" if i<3 else "3"} for i in range(10)]}
    vqa=types.SimpleNamespace(qa=qa,getQuesIds=lambda:list(qa))
    preds=types.SimpleNamespace(qa={k:{"answer":"red" if k<11 else ("Two!" if k==11 else "There are two cats.")} for k in qa})
    evaluator=official_vqa_class()(vqa,preds)
    with contextlib.redirect_stdout(io.StringIO()):evaluator.evaluate()
    expected=[consensus(k) for k in range(11)]
    actual=[evaluator.evalQA[k]/100 for k in range(11)]
    fig,ax=plt.subplots(figsize=(8,4.6))
    ax.bar(range(11),actual,color=COLORS[0]);ax.plot(range(11),[min(1,k/3) for k in range(11)],"o--",color=COLORS[1],label="直接 min(k/3,1)")
    for k,x in enumerate(actual):ax.text(k,x+.02,f"{x:g}",ha="center",fontsize=10)
    ax.set(xlabel="10 位標註者中，與答案相同的人數 k",ylabel="逐人留一法得分",ylim=(0,1.15),
           title="VQA：三人同意時，10 個子集合平均為 0.9")
    ax.set_xticks(range(11));ax.legend()
    return {"human_count":10,"matching_counts":list(range(11)),"formula_scores":expected,
            "official_scores":actual,"normalization_Two_exclamation":evaluator.evalQA[11]/100,
            "full_sentence_answer":evaluator.evalQA[12]/100,
            "official_file":"sources/code/vlm-intro2024/vqaEval.py",
            "syntax_only_changes":["two Python2 print statements converted to print(...)", "two regex string literals given r prefixes; compiled patterns unchanged"],
            "figure":save(fig,figdir,"vqa-consensus")}

def binary_metrics(labels,predictions):
    y=np.array(labels,dtype=int);p=np.array(predictions,dtype=int)
    tp=int(((y==1)&(p==1)).sum());fp=int(((y==0)&(p==1)).sum())
    tn=int(((y==0)&(p==0)).sum());fn=int(((y==1)&(p==0)).sum())
    precision=tp/(tp+fp) if tp+fp else 0.;recall=tp/(tp+fn) if tp+fn else 0.
    f1=2*precision*recall/(precision+recall) if precision+recall else 0.
    return {"TP":tp,"FP":fp,"TN":tn,"FN":fn,"accuracy":(tp+tn)/len(y),
            "precision":precision,"recall":recall,"F1":f1,"yes_ratio":float(p.mean())}

def object_metrics(figdir=FIGURES,outdir=OUTPUT):
    truths=[{"dog","person"},{"bus"},{"cat"}]
    mentions=[["dog","person","cat"],["bus","traffic light"],["cat"]]
    wrong=[[x for x in words if x not in truth] for truth,words in zip(truths,mentions)]
    chair_i=sum(map(len,wrong))/sum(map(len,mentions));chair_s=sum(bool(x) for x in wrong)/len(wrong)
    labels=[1,1,1,0,0,0];pred=[1,1,0,1,1,0]
    mixed=binary_metrics(labels,pred);always=binary_metrics(labels,[1]*6)
    # Replay the official POPE evaluator on six explicit, hand-written answers.
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    ansfile=outdir/"pope-answers.jsonl";labfile=outdir/"pope-labels.jsonl"
    ansfile.write_text("\n".join(json.dumps({"answer":"Yes." if x else "No."}) for x in pred)+"\n",encoding="utf-8")
    labfile.write_text("\n".join(json.dumps({"label":"yes" if x else "no"}) for x in labels)+"\n",encoding="utf-8")
    source=ROOT/"sources/code/vlm-intro2024/pope-evaluate.py";code=source.read_text(encoding="utf-8")
    code=code.replace("ans_file = ''",f"ans_file = {str(ansfile)!r}").replace("label_file = ''",f"label_file = {str(labfile)!r}")
    ns={};capture=io.StringIO()
    with contextlib.redirect_stdout(capture):exec(compile(code,str(source),"exec"),ns)
    official={k:ns[k] for k in ["TP","FP","TN","FN","precision","recall","f1","acc","yes_ratio"]}
    parser_texts=["No.", "No, there is no dog.", "NO.", "No!", "I do not see a dog.", "Yes. There is no dog.", "I cannot tell.", "There is a dog."]
    parser_ans=outdir/"pope-parser-answers.jsonl";parser_lab=outdir/"pope-parser-labels.jsonl"
    parser_ans.write_text("\n".join(json.dumps({"answer":text}) for text in parser_texts)+"\n",encoding="utf-8")
    parser_lab.write_text("\n".join(json.dumps({"label":"yes" if i==7 else "no"}) for i in range(len(parser_texts)))+"\n",encoding="utf-8")
    parser_code=source.read_text(encoding="utf-8").replace("ans_file = ''",f"ans_file = {str(parser_ans)!r}").replace("label_file = ''",f"label_file = {str(parser_lab)!r}")
    parser_ns={}
    with contextlib.redirect_stdout(io.StringIO()):exec(compile(parser_code,str(source),"exec"),parser_ns)
    parser_examples=[{"input":text,"parsed":item["answer"]} for text,item in zip(parser_texts,parser_ns["answers"])]
    fig,axes=plt.subplots(1,2,figsize=(10,4.7))
    axes[0].bar(["CHAIR_i\n2/6 個物件","CHAIR_s\n2/3 句"],[chair_i,chair_s],color=COLORS[:2])
    axes[0].set(title="同一組三句描述，兩種分母",ylim=(0,1),ylabel="比例")
    x=np.arange(4);fields=["accuracy","precision","recall","F1"]
    axes[1].bar(x-.18,[mixed[k] for k in fields],.36,label="6 題明列回答",color=COLORS[0])
    axes[1].bar(x+.18,[always[k] for k in fields],.36,label="全部回答 Yes",color=COLORS[1])
    axes[1].set_xticks(x,["Accuracy","Precision","Recall","F1"],rotation=15);axes[1].set(ylim=(0,1.15),title="POPE：以 Yes 為正類");axes[1].legend(fontsize=9)
    return {"truth_objects":[sorted(x) for x in truths],"mentioned_objects":mentions,"hallucinated_objects":wrong,
            "CHAIR_i":chair_i,"CHAIR_s":chair_s,"labels":labels,"predictions":pred,
            "mixed":mixed,"always_yes":always,"official_pope":official,"parser_examples":parser_examples,
            "official_stdout":capture.getvalue(),"figure":save(fig,figdir,"object-metrics")}

def selective(figdir=FIGURES,threshold=.8):
    confidence=np.array([.95,.9,.85,.8,.7,.6]);correct=np.array([1,1,0,1,0,0])
    n=len(correct);coverage=np.arange(1,n+1)/n;risk=np.cumsum(1-correct)/np.arange(1,n+1)
    kept=confidence>=threshold;k=int(kept.sum());selected_risk=float((1-correct[kept]).mean()) if k else None
    fig,ax=plt.subplots(figsize=(8,4.6));ax.plot(coverage,risk,"o-",color=COLORS[0])
    for i,(x,y) in enumerate(zip(coverage,risk)):ax.annotate(f"{i+1} 題", (x,y),xytext=(0,8),textcoords="offset points",ha="center",fontsize=10)
    if k:ax.scatter([k/n],[selected_risk],s=140,facecolors="none",edgecolors=COLORS[1],linewidths=2,label=f"門檻 {threshold:g}：留 {k} 題")
    ax.set(xlabel="Coverage：回答的題數 / 全部 6 題",ylabel="Risk：已回答題目中的錯誤比例",
           title="門檻往下降，逐步納入信心較低的回答",ylim=(-.04,.6));ax.grid(alpha=.2);ax.legend()
    return {"confidence":confidence.tolist(),"correct":correct.tolist(),"coverage":coverage.tolist(),"risk":risk.tolist(),
            "threshold":threshold,"kept":k,"selected_coverage":k/n,"selected_risk":selected_risk,
            "figure":save(fig,figdir,"selective")}

def run_all(outdir=OUTPUT,figdir=FIGURES,positive_logit=2.,text_tokens=256,resolution=336,queries=32,threshold=.8):
    result={"pairing":pairing(figdir,positive_logit),"projection":projection(figdir),"queries":query_attention(figdir),
            "budget":token_budget(figdir,text_tokens,resolution,queries=queries),"grounding":grounding(figdir),
            "composition":composition(figdir),"vqa":vqa_consensus(figdir),
            "objects":object_metrics(figdir,outdir),"selective":selective(figdir,threshold)}
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    (outdir/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return result

if __name__=="__main__":
    r=run_all()
    print(json.dumps({"results":str(OUTPUT/"results.json"),"figures":10,
                      "winoground":r["composition"]["random_ranking"]["pass_counts"],
                      "vqa":r["vqa"]["official_scores"]},ensure_ascii=False))
