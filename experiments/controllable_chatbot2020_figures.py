"""Figures drawn directly from the saved fixed experiment."""
import json, textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from PIL import Image
import torch
import controllable_chatbot2020 as lab

COLORS = ["#235b8c","#dc6848","#2c8c74","#8b65a5","#c99b38","#5f7e91","#a94962","#548b45"]
LABELS = {"base":"Base","conditional":"Conditional","finetune":"Fine-tune",
          "pplm-0p0":"PPLM 0","pplm-0p2":"PPLM 0.2","pplm-1p0":"PPLM 1","pplm-4p0":"PPLM 4","bow-1p0":"BoW 1"}
def read(name):
    return json.loads((lab.OUT/name).read_text(encoding="utf-8"))
def save(fig,name):
    lab.FIG.mkdir(parents=True,exist_ok=True)
    path=lab.FIG/(name+".png")
    fig.savefig(path,dpi=140,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    with Image.open(path) as im:
        im.convert("RGB").save(lab.FIG/(name+".webp"),quality=90)
def style():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10.5,"axes.titlesize":13,
                         "axes.spines.top":False,"axes.spines.right":False})

def run():
    style()
    r=read("results.json");data=read("dataset.json");generation=r["generation"]["routes"]
    rows=read("generated-responses.json")
    routes=list(generation)
    grid=np.zeros((len(lab.ITEMS),len(lab.PLACES)),int)
    for value,split in enumerate(["train","dev","test"]):
        for pair_id in data["pair_ids"][split]:
            i,p=data["pairs"][pair_id]
            grid[lab.ITEMS.index(i),lab.PLACES.index(p)]=value
    fig,ax=plt.subplots(figsize=(10,6))
    ax.imshow(grid,cmap=ListedColormap(["#bfd7e7","#f4d597","#d99489"]),vmin=0,vmax=2)
    ax.set_xticks(range(len(lab.PLACES)),lab.PLACES,rotation=35,ha="right",fontsize=9)
    ax.set_yticks(range(len(lab.ITEMS)),lab.ITEMS)
    for i in range(len(lab.ITEMS)):
        for j in range(len(lab.PLACES)):
            ax.text(j,i,["Tr","Dev","Te"][grid[i,j]],ha="center",va="center",fontsize=9)
    ax.set_title("Split by item-place pair: 72 train / 12 dev / 12 test",pad=14)
    ax.set_xlabel("Every pair has 3 questions and 8 adjective answers")
    save(fig,"01-pair-split")
    fig,axs=plt.subplots(1,2,figsize=(11.2,4.6))
    for c,(route,label) in zip(COLORS, [("base","Base"),("conditional","Conditional")]):
        h=r["lm_training"][route]
        axs[0].plot([x["step"] for x in h],[x["train_nll"] for x in h],label=label+" train",color=c)
        axs[0].plot([x["step"] for x in h],[x["dev_nll"] for x in h],"--",label=label+" dev",color=c)
    axs[0].set_yscale("log");axs[0].set_xlabel("Updates");axs[0].set_ylabel("NLL / response token")
    axs[0].set_title("Same initialization and batch order")
    axs[0].legend(fontsize=8.5)
    hh=r["head_training"]
    for c,s in zip(COLORS,["train","dev","test"]):
        axs[1].plot([x["step"] for x in hh],[x[s+"_correct"]/x[s+"_count"] for x in hh],label=s,color=c)
    axs[1].set_title("66-parameter attribute head, fixed base")
    axs[1].set_xlabel("Updates");axs[1].set_ylabel("Accuracy");axs[1].set_ylim(.45,1.01)
    axs[1].legend()
    fig.tight_layout(w_pad=3)
    save(fig,"02-training")
    fig,axs=plt.subplots(1,3,figsize=(11.6,5.6),sharey=True)
    for ax,key,title in zip(axs,["style_correct","content_correct","joint_correct"],["Requested style","Item + place","Style + content + form + EOS"]):
        values=[generation[n][key] for n in routes]
        bars=ax.barh(range(len(routes)),values,color=COLORS)
        for bar,v in zip(bars,values):
            ax.text(v+.9,bar.get_y()+bar.get_height()/2,str(v),va="center",fontsize=9)
        ax.set_xlim(0,80);ax.set_xticks([0,24,48,72]);ax.set_title(title,fontsize=11)
        ax.set_xlabel("Correct / 72 requests");ax.grid(axis="x",alpha=.15);ax.set_axisbelow(True)
    axs[0].set_yticks(range(len(routes)),[LABELS[x] for x in routes]);axs[0].invert_yaxis()
    fig.tight_layout(w_pad=2)
    save(fig,"03-control-results")
    case=r["case"]
    chosen=[z for z in case["rows"] if z["route"] not in ["pplm-0p0","pplm-0p2"]]
    fig,ax=plt.subplots(figsize=(11.8,6.5));ax.axis("off")
    question=chosen[0]["question"];target="positive" if chosen[0]["requested_style"] else "negative"
    ax.text(0,1.0,question,fontsize=16,weight="bold",transform=ax.transAxes)
    ax.text(0,.935,"Requested: "+target+" | first strong-control style-correct, joint-incorrect case",
            fontsize=10.5,transform=ax.transAxes)
    y=.85
    for z in chosen:
        text="\n".join(textwrap.wrap(z["generated"],width=67))
        ax.text(0,y,LABELS[z["route"]],weight="bold",va="top",transform=ax.transAxes,
                color=COLORS[routes.index(z["route"])] if z["route"] in routes else "black")
        ax.text(.18,y,text,va="top",family="DejaVu Sans Mono",fontsize=10.5,transform=ax.transAxes)
        ax.text(.98,y,"PASS" if z["joint_correct"] else "FAIL",ha="right",va="top",
                color="#23745e" if z["joint_correct"] else "#a8433e",transform=ax.transAxes,fontsize=9.5)
        y-=.14 if "\n" in text else .12
    save(fig,"04-same-question")
    fig,axs=plt.subplots(1,2,figsize=(11.2,4.5))
    for c,route in zip(COLORS[1:4],["pplm-0p2","pplm-1p0","pplm-4p0"]):
        trace=read(route+"-trace.json");points=[]
        for step in trace:
            points += [(step["step"]*8+it["iteration"],it["first_attr"],it["first_kl"]) for it in step["iterations"]]
            if step["first_token"]=="<eos>":break
        a=np.asarray(points)
        axs[0].plot(a[:,0],a[:,1],label=LABELS[route],color=c)
        axs[1].plot(a[:,0],a[:,2],label=LABELS[route],color=c)
    axs[0].set_ylabel("Look-ahead attribute probability");axs[0].set_ylim(0,1.02)
    axs[1].set_ylabel("KL(perturbed || original)")
    for ax in axs:
        ax.set_xlabel("Word step x 8 + inner update");ax.legend();ax.grid(alpha=.15)
    axs[0].set_title("Optimization score, first test request")
    axs[1].set_title("Distribution moves away from the base")
    fig.tight_layout(w_pad=3)
    save(fig,"05-inner-control")
    fig,axs=plt.subplots(2,2,figsize=(11,6.5))
    caches={route:torch.load(lab.OUT/(route+"-cache-case.pt"),weights_only=False,map_location="cpu")
            for route in ["pplm-1p0","pplm-4p0"]}
    mats=[]
    for route in caches:
        for part in [0,1]:
            a=caches[route]["final_delta"][0][part][0].transpose(0,1).reshape(-1,lab.D_MODEL).numpy()
            mats.append(a)
    vmax=max(np.abs(a).max() for a in mats)
    labels=[lab.VOCAB[i] for i in caches["pplm-1p0"]["prefix"][0,:-1].tolist()]
    for ax,a,title in zip(axs.flat,mats,["PPLM 1: first-layer K","PPLM 1: first-layer V","PPLM 4: first-layer K","PPLM 4: first-layer V"]):
        im=ax.imshow(a,aspect="auto",cmap="RdBu_r",vmin=-vmax,vmax=vmax)
        ax.set_title(title);ax.set_yticks(range(len(labels)),labels,fontsize=8)
        ax.set_xlabel("4 heads x 8 coordinates")
    fig.tight_layout(rect=[0,0,.92,1],h_pad=2,w_pad=3)
    cax=fig.add_axes([.94,.14,.016,.70]);fig.colorbar(im,cax=cax,label="Cache change")
    save(fig,"06-cache-deltas")
    z=np.load(lab.OUT/"pplm-1p0-decoding.npz")
    k=5
    def probs(logits):
        t=logits-logits.max();t=np.exp(t);return t/t.sum()
    vocab_ids=[lab.V2I[w] for w in sum(lab.ADJECTIVES.values(),[])]
    ps=[probs(z["base_logits"][0,k]),probs(z["pert_logits"][0,k]),np.exp(z["mixed_logprobs"][0,k])]
    selected=[np.r_[p[vocab_ids],1-p[vocab_ids].sum()] for p in ps]
    fig,ax=plt.subplots(figsize=(11,4.8));x=np.arange(len(vocab_ids)+1)
    for n,(p,name,c) in enumerate(zip(selected,["Original on current prefix","Perturbed cache","Geometric mixture"],COLORS)):
        ax.bar(x+(n-1)*.26,p,width=.25,label=name,color=c)
    ax.set_xticks(x,sum(lab.ADJECTIVES.values(),[])+["other"],rotation=25,ha="right")
    ax.set_ylabel("Next-token probability");ax.set_title("Adjective decision, first request, PPLM strength 1")
    ax.legend(fontsize=9);ax.set_ylim(0,max(float(v.max()) for v in selected)*1.25);fig.tight_layout()
    save(fig,"07-next-word-distribution")
    cm=np.array(r["head_confusion"]["test"])
    generated_cm=np.zeros((2,2),int)
    for z in rows:
        if z["route"]=="conditional":
            y=z["requested_style"];pred=y if z["head_requested_correct"] else 1-y
            generated_cm[y,pred]+=1
    fig,axs=plt.subplots(1,2,figsize=(10.5,4.4))
    for ax,m,title in zip(axs,[cm,generated_cm],["Labeled test replies (288)","Conditional generations (72)"]):
        ax.imshow(m,cmap="Blues",vmin=0,vmax=m.max())
        for i in range(2):
            for j in range(2):
                ax.text(j,i,str(m[i,j]),ha="center",va="center",fontsize=21,
                        color="white" if m[i,j]>.5*m.max() else "#172a3a")
        ax.set_xticks([0,1],["negative","positive"]);ax.set_yticks([0,1],["negative","positive"])
        ax.set_xlabel("Head prediction");ax.set_ylabel("Known style");ax.set_title(title)
    fig.tight_layout(w_pad=4)
    save(fig,"08-head-confusion")
    m=r["mechanisms"]
    fig,axs=plt.subplots(1,2,figsize=(11,4.5))
    x=np.arange(3)
    for i,(key,label,c) in enumerate(zip(["dialogue","style","normalized"],["Dialogue model","Style model","Normalized product"],COLORS)):
        axs[0].bar(x+(i-1)*.25,m["multiply"][key],width=.24,label=label,color=c)
    axs[0].set_xticks(x,["candidate A","candidate B","candidate C"]);axs[0].legend(fontsize=8.5)
    axs[0].set_ylabel("Probability");axs[0].set_title("Multiply two next-token distributions")
    memories=np.array([m["ecm_memory"][0]["before"]]+[z["after"] for z in m["ecm_memory"]])
    for i,c in enumerate(COLORS[:2]):
        axs[1].plot(range(len(memories)),memories[:,i],marker="o",label=f"coordinate {i}",color=c)
    axs[1].set_xticks(range(4));axs[1].set_xlabel("Number of write gates applied");axs[1].set_ylabel("Internal memory value")
    axs[1].set_title("ECM: repeated elementwise write gates");axs[1].legend()
    fig.tight_layout(w_pad=3)
    save(fig,"09-mechanisms")
    follow=read("followup-kl1p0-results.json")
    fig,axs=plt.subplots(1,2,figsize=(11.5,4.8),gridspec_kw={"width_ratios":[1,1.3]})
    keys=["style_correct","content_correct","joint_correct"];x=np.arange(3)
    for off,vals,label,c in [(-.18,generation["pplm-4p0"],"KL coefficient 0.1",COLORS[1]),(.18,follow["summary"],"KL coefficient 1.0",COLORS[2])]:
        vv=[vals[k] for k in keys];bars=axs[0].bar(x+off,vv,width=.34,label=label,color=c)
        for b,v in zip(bars,vv):
            axs[0].text(b.get_x()+b.get_width()/2,v+1,str(v),ha="center",fontsize=9)
    axs[0].set_xticks(x,["style","content","joint"]);axs[0].set_ylim(0,96);axs[0].set_ylabel("Correct / 72");axs[0].legend(fontsize=8.5)
    axs[0].set_title("Same strength 4, stronger KL term")
    axs[1].axis("off")
    ident=case["rows"][0]["id"]
    before=next(z for z in case["rows"] if z["route"]=="pplm-4p0")
    after=next(z for z in follow["rows"] if z["id"]==ident)
    for y,z,label in [(.86,before,"KL 0.1"),(.42,after,"KL 1.0")]:
        axs[1].text(0,y,label,weight="bold",transform=axs[1].transAxes)
        axs[1].text(0,y-.10,"\n".join(textwrap.wrap(z["generated"],width=45)),va="top",
                    family="DejaVu Sans Mono",fontsize=10.5,transform=axs[1].transAxes)
    axs[1].set_title("Same selected request")
    fig.tight_layout(w_pad=3)
    save(fig,"10-kl-followup")
    manifest=[]
    for p in sorted(lab.FIG.glob("*.webp")):
        with Image.open(p) as im:
            manifest.append({"path":str(p.relative_to(lab.ROOT)).replace("\\","/"),"width":im.width,"height":im.height})
    lab.write_json("figures.json",manifest)
    return manifest

if __name__=="__main__":
    run()
