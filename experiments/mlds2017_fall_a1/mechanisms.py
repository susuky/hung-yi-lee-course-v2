"""Small computations and real-recording plots used in the A1 lesson."""
from pathlib import Path
import collections,csv,json,math,shutil,wave
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from core import ROOT,IGNORE,read_maps,clean_phones,mode_filter,levenshtein,PhoneModel
plt.rcParams.update({"font.family":"DejaVu Sans","figure.facecolor":"#f8fafc","axes.facecolor":"#ffffff",
                     "axes.spines.top":False,"axes.spines.right":False,"font.size":10})
COLORS=["#2563eb","#d97706","#16a34a","#9333ea"]
NAMES=["rnn-mfcc","cnn-rnn-mfcc","rnn-fbank","cnn-rnn-fbank"]

def run(output=ROOT/"figures"):
    output=Path(output);output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    meta=json.loads((ROOT/"data/data.json").read_text());phones,reduction,char=read_maps()
    with np.load(ROOT/"data/features.npz") as z:arrays={k:z[k] for k in z.files}
    results={n:json.loads((ROOT/"results"/n/"training.json").read_text()) for n in NAMES}
    chosen=min(NAMES,key=lambda n:(results[n]["results"]["dev"]["mean_edit_distance"],results[n]["results"]["dev"]["cross_entropy"]))
    result={"selected_model":chosen,"model_selection":"dev mean edit distance, then dev CE",
            "model_results":results,"phone_map_examples":{p:reduction[p] for p in ["ao","ax","ix","zh","cl","vcl","epi"]}}
    digits_ref=list("57341163208");digits_hyp=list("557134193268")
    distance,alignment,d=levenshtein(digits_ref,digits_hyp,True)
    result["original_edit_example"]={"reference":"".join(digits_ref),"hypothesis":"".join(digits_hyp),"distance":distance,
          "operations":dict(collections.Counter(a[0] for a in alignment)),"alignment":alignment,"table":d.tolist()}
    fig,axes=plt.subplots(1,2,figsize=(13,5.4),gridspec_kw={"width_ratios":[1.6,1]})
    axes[0].imshow(d,cmap="Blues",alpha=.55)
    axes[0].set_xticks(range(len(digits_hyp)+1),["∅"]+digits_hyp);axes[0].set_yticks(range(len(digits_ref)+1),["∅"]+digits_ref)
    for i in range(d.shape[0]):
        for j in range(d.shape[1]):axes[0].text(j,i,str(d[i,j]),ha="center",va="center",fontsize=8)
    axes[0].set(xlabel="Hypothesis prefix",ylabel="Reference prefix",title="Original slide example: distance = 5")
    axes[1].axis("off")
    table=axes[1].table(cellText=[[a[1] or "—",a[2] or "—",a[0]] for a in alignment],
        colLabels=["Reference","Hypothesis","Operation"],cellLoc="center",loc="center")
    table.auto_set_font_size(False);table.set_fontsize(10);table.scale(1,1.4)
    axes[1].set_title("One optimal alignment")
    fig.tight_layout();fig.savefig(output/"edit-distance.png",dpi=160);plt.close(fig)
    toy_ref=["aa"]*10;toy_one=toy_ref.copy();toy_one[4]="b";toy_two=toy_ref.copy();toy_two[2]=toy_two[6]="b"
    boundary_ref=["aa"]*5+["b"]*5;boundary_hyp=["aa"]*7+["b"]*3
    result["frame_vs_sequence"]=[]
    for name,ref,hyp in [("one-jump",toy_ref,toy_one),("two-jumps",toy_ref,toy_two),("boundary-shift",boundary_ref,boundary_hyp)]:
        rr=clean_phones(ref,reduction);hh=clean_phones(hyp,reduction)
        result["frame_vs_sequence"].append({"name":name,"frame_accuracy":float(np.mean(np.array(ref)==np.array(hyp))),
            "reference":rr,"hypothesis":hh,"distance":levenshtein(rr,hh),"smoothed":clean_phones(mode_filter(hyp,5),reduction)})
    logits=torch.tensor([[2.,0.],[0.,2.],[2.,0.]],requires_grad=True);targets=torch.tensor([0,1,IGNORE])
    masked=torch.nn.functional.cross_entropy(logits,targets,ignore_index=IGNORE);masked.backward()
    wrong=torch.nn.functional.cross_entropy(logits.detach(),torch.tensor([0,1,1]))
    cell=torch.tensor(.6,requires_grad=True);c=.8*cell+.2*.5;h=.7*c.tanh();h.backward()
    result["masked_loss"]={"masked":float(masked.detach()),"padding_mislabelled_as_class1":float(wrong),"gradients":logits.grad.tolist()}
    result["lstm_scalar"]={"previous":.6,"forget":.8,"input":.2,"candidate":.5,"output":.7,"cell":float(c.detach()),"hidden":float(h.detach()),"dh_dprevious_cell":float(cell.grad)}
    checkpoint=torch.load(ROOT/"results/rnn-mfcc/best.pt",map_location="cpu",weights_only=True);cfg=checkpoint["config"]
    model=PhoneModel(cfg["feature_dim"],cfg["architecture"],cfg["hidden"],cfg["classes"]);model.load_state_dict(checkpoint["state_dict"]);model.eval()
    train_records=[r for r in meta["records"] if r["split"]=="train"]
    mean=np.asarray(checkpoint["normalization"]["mean"],np.float32);std=np.asarray(checkpoint["normalization"]["std"],np.float32)
    short=[torch.from_numpy((arrays[train_records[i]["key"]+"_mfcc"][:n]-mean)/std) for i,n in enumerate([7,3])]
    padded=torch.nn.utils.rnn.pad_sequence(short,batch_first=True);lengths=torch.tensor([7,3])
    with torch.no_grad():
        packed=model(padded,lengths)
        alone=model(short[1][None],torch.tensor([3]))
        plain,_=model.rnn(padded);plain_logits=model.classifier(plain)
    result["padding_effect"]={"packed_vs_alone_max_difference":float((packed[1,:3]-alone[0]).abs().max()),
            "unpacked_vs_alone_max_difference":float((plain_logits[1,:3]-alone[0]).abs().max())}
    fig,ax=plt.subplots(2,2,figsize=(13,8))
    for color,name in zip(COLORS,NAMES):
        hist=json.loads((ROOT/"results"/name/"history.json").read_text());x=[r["epoch"] for r in hist[1:]]
        ax[0,0].plot(x,[r["train_cross_entropy"] for r in hist[1:]],color=color,label=name)
        ax[0,1].plot(x,[r["dev_frame_accuracy39"] for r in hist[1:]],color=color,label=name)
        ax[1,1].plot(x,[r["dev_mean_edit_distance"] for r in hist[1:]],color=color,label=name)
    hist=json.loads((ROOT/"results"/chosen/"history.json").read_text())[1:];x=[r["epoch"] for r in hist]
    ax[1,0].plot(x,[r["dev_raw_mean_edit_distance"] for r in hist],color="#64748b",label="raw argmax + collapse")
    ax[1,0].plot(x,[r["dev_mean_edit_distance"] for r in hist],color="#9333ea",label="5-frame mode + collapse")
    for a,title,ylabel in zip(ax.flat,["Training loss","Dev frame accuracy (39 phones)",chosen+": full decoding","Dev mean edit distance"],["Cross entropy","Accuracy","Edits / utterance","Edits / utterance"]):
        a.set(xlabel="Epoch",ylabel=ylabel,title=title);a.grid(alpha=.15);a.legend(fontsize=8)
    fig.tight_layout();fig.savefig(output/"learning-curves.png",dpi=160);plt.close(fig)
    # The very same example ID appears on original slide 10.
    example=next(r for r in meta["records"] if r["id"]=="faem0_si1392");key=example["key"]
    wav_path=ROOT/"data/example-faem0-si1392.wav"
    with wave.open(str(wav_path),"rb") as wav:waveform=np.frombuffer(wav.readframes(wav.getnframes()),dtype="<i2").astype(float)/32768
    fig=plt.figure(figsize=(13,6),layout="constrained")
    grid=fig.add_gridspec(2,2,height_ratios=[1,2],width_ratios=[30,1])
    ax=[fig.add_subplot(grid[0,0]),fig.add_subplot(grid[1,0])]
    colorbar_axis=fig.add_subplot(grid[1,1])
    ax[0].plot(np.arange(len(waveform))/16000,waveform,color="#0f766e",lw=.5)
    ax[0].axvline(.3725,color="#dc2626",label="Frame 37 center: 0.3725 s")
    ax[0].set(xlabel="Seconds",ylabel="Waveform",title="faem0_si1392 — real recording from the slide example");ax[0].legend()
    mm=np.asarray(meta["normalization"]["mfcc"]["mean"]);ss=np.asarray(meta["normalization"]["mfcc"]["std"])
    normalized=(arrays[key+"_mfcc"]-mm)/ss
    im=ax[1].imshow(normalized.T,origin="lower",aspect="auto",extent=[.0075,.0075+.01*len(normalized),-.5,38.5],cmap="RdBu_r",vmin=-4,vmax=4)
    ax[1].axhline(12.5,color="k",lw=.7);ax[1].axhline(25.5,color="k",lw=.7)
    ax[1].set(xlabel="Frame center time (seconds)",ylabel="Feature index",yticks=[6,19,32],yticklabels=["13 static","13 delta","13 delta-delta"])
    fig.colorbar(im,cax=colorbar_axis,label="Training-standardized value")
    for a in ax:a.set_xlim(0,len(waveform)/16000)
    fig.savefig(output/"waveform-features.png",dpi=160);plt.close(fig)
    dev=json.loads((ROOT/"results"/chosen/"dev.json").read_text());row=next(r for r in dev["rows"] if r["id"]==example["id"])
    true48=arrays[key+"_y"];truth=[reduction[phones[int(i)]] if i>=0 else "unscored" for i in true48]
    raw=[reduction[phones[i]] for i in row["frame_predictions"]];smoothed=mode_filter(raw,5)
    order=sorted(set(reduction.values()))+["unscored"];index={p:i for i,p in enumerate(order)}
    view_n=150;fig,axes=plt.subplots(3,1,figsize=(13,6),sharex=True)
    cmap=plt.get_cmap("tab20",len(order))
    for a,seq,label in zip(axes,[truth,raw,smoothed],["Manual labels","Raw 39-phone argmax","5-frame categorical mode"]):
        a.imshow(np.array([index[p] for p in seq[:view_n]])[None],aspect="auto",extent=[0,view_n/100,0,1],cmap=cmap,vmin=0,vmax=len(order)-1)
        runs=[];start=0
        for i in range(1,view_n+1):
            if i==view_n or seq[i]!=seq[start]:
                if i-start>=3:a.text((start+i)/200,.5,seq[start],ha="center",va="center",fontsize=8,bbox=dict(facecolor="white",alpha=.7,edgecolor="none",pad=1))
                start=i
        a.set(yticks=[]);a.set_title(label,loc="left",fontsize=10,pad=5)
    axes[-1].set_xlabel("Seconds from first frame (first 150 frames)")
    fig.suptitle("faem0_si1392: follow one sound across adjacent frames");fig.tight_layout(rect=[0,0,1,.95]);fig.savefig(output/"phone-timeline.png",dpi=170);plt.close(fig)
    test=json.loads((ROOT/"results"/chosen/"test.json").read_text());cm=np.array(test["confusion39"])
    proportions=cm/np.maximum(cm.sum(1,keepdims=True),1)
    fig,ax=plt.subplots(figsize=(10,9));im=ax.imshow(proportions,cmap="Blues",vmin=0,vmax=1)
    ax.set_xticks(range(39),test["phone_order39"],rotation=90,fontsize=7);ax.set_yticks(range(39),test["phone_order39"],fontsize=7)
    ax.set(xlabel="Raw predicted phone",ylabel="True phone",title=chosen+" — test confusion, each true-phone row normalized")
    fig.colorbar(im,ax=ax,label="Fraction within true phone");fig.tight_layout();fig.savefig(output/"confusion.png",dpi=160);plt.close(fig)
    rows=test["rows"];xx=np.arange(len(rows));fig,ax=plt.subplots(figsize=(13,5))
    ax.bar(xx-.19,[r["raw_distance"] for r in rows],.38,color="#94a3b8",label="Raw decode")
    ax.bar(xx+.19,[r["distance"] for r in rows],.38,color="#7c3aed",label="5-frame mode")
    ax.set_xticks(xx,[r["id"] for r in rows],rotation=65,ha="right",fontsize=8)
    ax.set(ylabel="Edit distance",title="Every held-out test utterance");ax.legend();ax.grid(axis="y",alpha=.15)
    fig.tight_layout();fig.savefig(output/"all-test-utterances.png",dpi=160);plt.close(fig)
    result["example"]={"metadata":example,"prediction":row}
    result["test_aggregate"]={"raw_edits":sum(r["raw_distance"] for r in rows),"smoothed_edits":sum(r["distance"] for r in rows),
                             "utterances":len(rows),"reference_phones":test["reference_phones"]}
    (ROOT/"results/mechanisms.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"chosen":chosen,"edit_example":result["original_edit_example"]["operations"],"mask":result["masked_loss"],
                      "lstm":result["lstm_scalar"],"padding":result["padding_effect"],"test":result["test_aggregate"]}),flush=True)

if __name__=="__main__":run()
