"""Worked calculations and publication figures for MLDS 2018 Seq2seq."""
from pathlib import Path
import json,math,itertools,collections,io
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image
from experiments import seq2seq2018 as lab
OUT=lab.OUT
ASSET=Path("assets/diagrams/seq2seq-2018");ASSET.mkdir(parents=True,exist_ok=True)
font=Path("C:/Windows/Fonts/msjh.ttc")
if font.exists():font_manager.fontManager.addfont(str(font));plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams.update({"font.size":12,"axes.spines.top":False,"axes.spines.right":False,"axes.unicode_minus":False,"figure.facecolor":"white"})
COLORS=["#357579","#b96530","#705795"]
def save(fig,name):
    fig.tight_layout();bio=io.BytesIO();fig.savefig(bio,format="png",dpi=150,bbox_inches="tight");plt.close(fig);bio.seek(0)
    im=Image.open(bio).convert("RGB");p=ASSET/(name+".webp");im.save(p,quality=94)
    return {"path":p.as_posix(),"width":im.width,"height":im.height,"kind":"computed","native_reviewed":False}
def softmax(a):
    x=np.asarray(a,dtype=float);e=np.exp(x-x.max());return e/e.sum()
def mechanisms():
    c0=np.array([2.,-1.]);f=np.array([.9,.2]);i=np.array([.1,.8]);g=np.array([.5,-.25]);o=np.array([.7,.4])
    c=f*c0+i*g;h=o*np.tanh(c)
    old=np.array([.8,-.4]);candidate=np.array([-.2,.6]);z=np.array([.9,.25])
    r=np.array([.2,.8]);rh=np.array([1.,2.]);U=np.array([[1.,2.],[3.,4.]])
    H=np.array([[2.,0.],[0.,2.],[1.,1.]]);q=np.array([1.,0.]);scores=H@q;a=softmax(scores);ctx=a@H;target=np.ones(2);diff=ctx-target
    gradient=a*((H-ctx)@diff)
    fd=[]
    for k in range(3):
        plus=scores.copy();minus=scores.copy();plus[k]+=1e-5;minus[k]-=1e-5
        fd.append((np.square(softmax(plus)@H-target).sum()/2-np.square(softmax(minus)@H-target).sum()/2)/(2e-5))
    bad=np.tile([.05,.85,.05,.05],(4,1));good=.1*np.ones((4,4))+.6*np.eye(4)
    transitions={"":(.6,.4),"A":(.4,.6),"B":(.1,.9),"AA":(.4,.6),"AB":(.4,.6),"BA":(.5,.5),"BB":(.1,.9)}
    paths=[]
    for seq in itertools.product("AB",repeat=3):
        prefix="";prob=1.
        for token in seq:prob*=transitions[prefix]["AB".index(token)];prefix+=token
        paths.append({"tokens":prefix,"probability":prob})
    def beam(width):
        live=[("",1.)];history=[]
        for _ in range(3):
            live=sorted([(s+t,p*transitions[s]["AB".index(t)]) for s,p in live for t in "AB"],key=lambda a:(-a[1],a[0]))[:width]
            history.append([{"tokens":s,"probability":p} for s,p in live])
        return history
    branch=softmax([4.,0.]);joint=np.array([[.5*branch[0],.5*branch[1]],[.5*branch[1],.5*branch[0]]])
    theta=np.log(np.array([.4,.3,.7])/np.array([.6,.7,.3]))
    def policy(th):
        p,a,b=1/(1+np.exp(-th));ps=np.array([p*a,p*(1-a),(1-p)*b,(1-p)*(1-b)]);reward=np.array([1.,.5,.5,0.])
        score=np.array([[1-p,1-a,0.],[1-p,-a,0.],[-p,0.,1-b],[-p,0.,-b]])
        er=ps@reward;grad=(ps[:,None]*(reward-er)[:,None]*score).sum(0)
        return ps,reward,er,grad
    pi,reward,er,grad=policy(theta);hist=[];current=theta.copy()
    for t in range(41):
        ps,rr,e,gg=policy(current);hist.append({"step":t,"expected_reward":float(e),"probabilities":ps.tolist(),"theta":current.tolist()})
        if t<40:current+=.8*gg
    scorer={
        "ta_example":lab.score_caption("a man is riding a man on a woman is riding a motorcycle",["a man is mowing a lawn"]),
        "role_swap":lab.score_caption("a man bites a dog",["a dog bites a man"]),
        "tie_six_first":lab.score_caption("a b c d e",["a b c d e f","a b c d"]),
        "tie_four_first":lab.score_caption("a b c d e",["a b c d","a b c d e f"]),
        "macro_micro":{"sentence_scores":[1.,0.],"macro":.5,"corpus":.1,"lengths":[1,9],"matches":[1,0]},
    }
    result={
        "lstm":{"c_previous":c0.tolist(),"forget":f.tolist(),"input":i.tolist(),"candidate":g.tolist(),"output":o.tolist(),"c":c.tolist(),"h":h.tolist(),"retention_100":{str(v):v**100 for v in [.9,.99,.999]}},
        "gru":{"old":old.tolist(),"candidate":candidate.tolist(),"z_retention":z.tolist(),"new":(z*old+(1-z)*candidate).tolist(),"z_update":(1-z).tolist(),"reset_before":(U@(r*rh)).tolist(),"reset_after":(r*(U@rh)).tolist(),"tanh_before":np.tanh(U@(r*rh)).tolist(),"tanh_after":np.tanh(r*(U@rh)).tolist()},
        "attention":{"H":H.tolist(),"query":q.tolist(),"scores":scores.tolist(),"weights":a.tolist(),"context":ctx.tolist(),"target":target.tolist(),"loss":float(diff@diff/2),"score_gradient":gradient.tolist(),"finite_difference":fd,"max_gradient_error":float(np.max(np.abs(gradient-fd)))},
        "coverage":{"bad":bad.tolist(),"good":good.tolist(),"bad_total":bad.sum(0).tolist(),"good_total":good.sum(0).tolist(),"bad_penalty":float(((bad.sum(0)-1)**2).sum()),"good_penalty":float(((good.sum(0)-1)**2).sum()),"T3_N4_tau1_lower_bound":.25,"balanced_tau":.75},
        "beam":{"all_paths":paths,"greedy":beam(1),"width2":beam(2),"sum":sum(r["probability"] for r in paths)},
        "soft_feedback":{"separate_joint":joint.tolist(),"collapsed_joint":np.full((2,2),.25).tolist(),"separate_agreement":float(np.trace(joint)),"collapsed_agreement":.5},
        "sequence_reward":{"tokens":["dog runs","dog sleeps","cat runs","cat sleeps"],"probabilities":pi.tolist(),"rewards":reward.tolist(),"expected_reward":float(er),"gradient":grad.tolist(),"learning_rate":.8,"history":hist},
        "bleu":scorer
    }
    lab.write_json(OUT/"mechanisms.json",result);return result
def metrics_figures():
    metrics=json.loads((OUT/"metrics.json").read_text(encoding="utf-8"))
    assets=[];labels=["固定向量","Attention","Attention + scheduled"]
    fig,ax=plt.subplots(figsize=(10,4.5))
    for j,route in enumerate(lab.ROUTES):
        hs=json.loads((OUT/route/"history.json").read_text(encoding="utf-8"))
        ax.plot([r["step"] for r in hs],[r["dev"]["ce"] for r in hs],color=COLORS[j],label=labels[j],lw=2)
        best=min(hs,key=lambda r:r["dev"]["ce"]);ax.scatter([best["step"]],[best["dev"]["ce"]],color=COLORS[j],s=65,zorder=4)
    ax.set(xlabel="更新次數",ylabel="Dev 每個 token 的交叉熵",ylim=(2.85,3.7),title="看完整標準前文：三條訓練曲線");ax.legend();ax.grid(alpha=.15)
    assets.append(save(fig,"training-curves"))
    fig,axes=plt.subplots(1,2,figsize=(10,4.5))
    xs=np.arange(3)
    for ax,key,title in [(axes[0],"ta_bleu1","自己生成後：TA BLEU@1"),(axes[1],"ce","看標準前文：Test 交叉熵")]:
        vals=[metrics[r]["test"]["teacher"]["ce"] if key=="ce" else metrics[r]["test"][key] for r in lab.ROUTES]
        ax.bar(xs,vals,color=COLORS,width=.65);ax.set_xticks(xs,["固定","注意力","排程"]);ax.set_title(title)
        ax.set_ylim((0,.75) if key!="ce" else (0,3.3))
        for j,v in enumerate(vals):ax.text(j,v+.02,f"{v:.4f}",ha="center",fontsize=12)
    assets.append(save(fig,"metric-rankings"))
    fig,ax=plt.subplots(figsize=(10,4.5));w=.24
    for j,r in enumerate(lab.ROUTES):
        vals=[metrics[r]["test"][k]["ta_bleu1"] for k in ["source_new","source_seen"]]
        ax.bar(np.arange(2)+(j-1)*w,vals,width=w,label=labels[j],color=COLORS[j])
        for k,v in enumerate(vals):ax.text(k+(j-1)*w,v+.008,f"{v:.3f}",ha="center",fontsize=11)
    ax.set_xticks([0,1],["原始來源影片未在訓練出現\n74 支片段","原始來源影片曾在訓練出現\n26 支片段"]);ax.set(ylabel="TA BLEU@1",ylim=(0,.85),title="把官方 test 依來源影片分開看");ax.legend(loc="upper left",ncol=3,fontsize=10)
    assets.append(save(fig,"source-groups"))
    bm=json.loads((OUT/"beam-metrics.json").read_text(encoding="utf-8"));fig,axes=plt.subplots(1,3,figsize=(13,4.2))
    for a,color in [(0.,COLORS[0]),(.6,COLORS[1])]:
        rows=sorted([r for r in bm if r["length_alpha"]==a],key=lambda r:r["width"])
        for ax,key,title in zip(axes,["ta_bleu1","mean_length","mean_log_probability"],["TA BLEU@1","平均字幕詞數","平均 log P（含 EOS）"]):
            ax.plot([r["width"] for r in rows],[r[key] for r in rows],"o-",color=color,label=f"長度係數 {a:g}",lw=2);ax.set(title=title,xlabel="Beam width");ax.set_xticks([1,2,4]);ax.grid(alpha=.15)
    axes[0].legend(fontsize=10);assets.append(save(fig,"beam-tradeoffs"))
    generic=json.loads((OUT/"generic-metrics.json").read_text(encoding="utf-8"))
    fig,ax=plt.subplots(figsize=(10,4));vals=[generic["ta_bleu1"]]+[metrics[r]["test"]["ta_bleu1"] for r in lab.ROUTES]
    ax.barh(range(4),vals,color=["#a5a5a5"]+COLORS)
    ax.set_yticks(range(4),['每支都寫 "a man is doing something"']+labels);ax.invert_yaxis();ax.set(xlim=(0,.75),xlabel="TA BLEU@1",title="先看一句固定答案能拿多少分")
    for k,v in enumerate(vals):ax.text(v+.01,k,f"{v:.4f}",va="center")
    assets.append(save(fig,"generic-baseline"));return assets
def mechanism_figures(m):
    assets=[]
    fig,axes=plt.subplots(1,2,figsize=(11,4.2));x=np.arange(101)
    for v in [.9,.99,.999]:axes[0].plot(x,v**x,label=f"f = {v}")
    axes[0].set(xlabel="經過步數",ylabel="舊記憶直接路徑的係數",title="固定忘記門，且沒有新寫入");axes[0].legend()
    z=np.array(m["gru"]["z_retention"]);old=np.array(m["gru"]["old"]);new=np.array(m["gru"]["candidate"])
    xs=np.arange(2);axes[1].bar(xs-.23,z*old,width=.23,label="z × 舊狀態",color=COLORS[0]);axes[1].bar(xs,(1-z)*new,width=.23,label="(1-z) × 候選",color=COLORS[1]);axes[1].bar(xs+.23,m["gru"]["new"],width=.23,label="相加後",color=COLORS[2]);axes[1].set_xticks(xs,["維度 1","維度 2"]);axes[1].set_title("GRU 每個維度自己決定保留比例");axes[1].legend(fontsize=10)
    assets.append(save(fig,"gate-calculations"))
    a=m["attention"];fig,axes=plt.subplots(1,2,figsize=(10,4.2));axes[0].bar(range(3),a["weights"],color=COLORS);axes[0].set_xticks(range(3),["h1=(2,0)","h2=(0,2)","h3=(1,1)"]);axes[0].set(ylim=(0,1),ylabel="Softmax 權重",title="分數 (2,0,1) → 權重")
    for j,v in enumerate(a["weights"]):axes[0].text(j,v+.02,f"{v:.3f}",ha="center")
    H=np.array(a["H"]);ctx=np.array(a["context"]);axes[1].scatter(H[:,0],H[:,1],s=70,c=COLORS)
    for j,v in enumerate(H):axes[1].annotate(f"h{j+1}",v,xytext=(6,7),textcoords="offset points")
    axes[1].scatter(*ctx,s=130,c="#222222",marker="x");axes[1].annotate(f"c=({ctx[0]:.3f},{ctx[1]:.3f})",ctx,xytext=(-65,-30),textcoords="offset points");axes[1].set(xlim=(-.2,2.3),ylim=(-.2,2.3),xlabel="特徵 1",ylabel="特徵 2",title="讀出的是向量的加權和");axes[1].grid(alpha=.15)
    assets.append(save(fig,"attention-numbers"))
    fig,axes=plt.subplots(1,2,figsize=(10,4.4))
    for ax,key,title in [(axes[0],"bad","四次都偏向位置 2"),(axes[1],"good","每個位置累積都等於 1")]:
        mat=np.array(m["coverage"][key]);im=ax.imshow(mat,vmin=0,vmax=1,cmap="Blues",aspect="auto")
        for r in range(4):
            for c in range(4):ax.text(c,r,f"{mat[r,c]:.2f}",ha="center",va="center",color="white" if mat[r,c]>.6 else "black")
        ax.set_xticks(range(4),["1","2","3","4"]);ax.set_yticks(range(4),["字 1","字 2","字 3","EOS"]);ax.set(xlabel="輸入位置",title=title)
    assets.append(save(fig,"coverage-matrices"))
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for ax,key,title in [(axes[0],"separate_joint","保留 I / You 兩條路徑"),(axes[1],"collapsed_joint","先平均前文，再獨立接動詞")]:
        mat=np.array(m["soft_feedback"][key]);ax.imshow(mat,cmap="Blues",vmin=0,vmax=.5)
        for r in range(2):
            for c in range(2):ax.text(c,r,f"{mat[r,c]:.3f}",ha="center",va="center",color="white" if mat[r,c]>.35 else "black")
        ax.set_xticks([0,1],["am","are"]);ax.set_yticks([0,1],["I","You"]);ax.set_title(title)
    assets.append(save(fig,"soft-feedback"))
    fig,ax=plt.subplots(figsize=(9,4));hs=m["sequence_reward"]["history"];ax.plot([r["step"] for r in hs],[r["expected_reward"] for r in hs],lw=2,color=COLORS[0]);ax.set(xlabel="精確期望梯度更新次數",ylabel="期望整句 reward",title="四句都列出來：直接算序列 reward 的梯度");ax.grid(alpha=.15)
    assets.append(save(fig,"sequence-reward"));return assets
def choose_cases(data):
    pred={r:json.loads((OUT/r/"test-predictions.json").read_text(encoding="utf-8")) for r in lab.ROUTES}
    choices=[
        (94,"matched_scene","三組都辨識出貓與鋼琴，先看能成功的例子"),
        (34,"object_improved","Attention 把 carrot 改成 tofu"),
        (68,"unigram_high","frying a pan 得到 BLEU@1 1.0，逐字計數與動作角色對照"),
        (54,"missing_eos","固定向量唯一未產生 EOS 的 test 片段"),
        (58,"scheduled_regression","Scheduled 相對 Attention 的最大單片分數下降"),
        (86,"scheduled_gain","Scheduled 相對 Attention 的最大單片分數上升"),
        (0,"first_test","官方 test 第一支，不依模型成績挑選"),
    ]
    cases=[]
    for number,name,reason in choices:
        row=pred["fixed_teacher"][number];meta=data.rows[row["index"]]
        cases.append({"name":name,"test_position":number,"index":row["index"],"id":row["id"],"reason":reason,"references":meta["references"],"source_seen_in_train":row["source_seen_in_train"],"models":{r:pred[r][number] for r in lab.ROUTES}})
    lab.write_json(OUT/"selected-cases.json",cases);return cases
def case_attention_figures(cases,data):
    assets=[]
    names={"object_improved":"切豆腐：兩種讀取分布","unigram_high":"料理片段：句子與讀取分布","scheduled_regression":"切食材：scheduled 出現重複詞","scheduled_gain":"北極熊片段：生成句子改變"}
    for c in cases:
        if c["name"] not in names:continue
        fig,axes=plt.subplots(1,3,figsize=(13,5.2),gridspec_kw={"width_ratios":[1,1,.035]})
        for ax,route,title in zip(axes[:2],["attention_teacher","attention_scheduled"],["Attention","Attention + scheduled"]):
            row=c["models"][route];a=np.array(row["attention"]);im=ax.imshow(a,cmap="YlGnBu",aspect="auto",vmin=0,vmax=1)
            words=[data.vocab[t] for t in row["tokens"]];ax.set_yticks(range(len(words)),words);ax.set_xticks([0,4,9,14,19],[str(data.meta["feature_indices"][j]) for j in [0,4,9,14,19]])
            ax.set(title=title,xlabel="原作業特徵位置（0–79 中抽取 20 個）")
        fig.colorbar(im,cax=axes[2],label="注意力權重")
        fig.suptitle(names[c["name"]],fontsize=13);assets.append(save(fig,"attention-"+c["name"]))
    return assets

def main():
    data=lab.Data();m=mechanisms();assets=metrics_figures()+mechanism_figures(m);cases=choose_cases(data);assets+=case_attention_figures(cases,data)
    lab.write_json(OUT/"figures.json",assets);print(json.dumps({"figures":assets,"mechanisms":"output/seq2seq-2018/mechanisms.json","cases":len(cases)},ensure_ascii=False))
if __name__=="__main__":main()
