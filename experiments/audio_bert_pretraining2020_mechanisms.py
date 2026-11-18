"""Measured mechanisms and figures for Audio BERT 1. No training in this module."""
from pathlib import Path
import importlib.util, json, math, sys
import numpy as np
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from experiments import audio_bert_pretraining2020 as core
OUT,FIG=core.OUT,core.FIG

def arithmetic():
    spec=importlib.util.spec_from_file_location("legacy_mam",ROOT/"sources/code/audio-bert1-2020-mockingjay/utility/mam.py")
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    original=torch.arange(1,481,dtype=torch.float32).reshape(1,240,2)
    cfg=dict(downsample_rate=3,hidden_size=8,mask_proportion=.15,mask_consecutive=3)
    torch.manual_seed(1337)
    corrupted,pos,label,attention,target=old.process_train_MAM_data((original.clone(),),cfg)
    selected=torch.where(label[0].bool().any(-1))[0]
    expanded=torch.unique((selected[:,None]+torch.arange(3)[None,:]).flatten())
    changed=torch.where((corrupted[0]!=target[0]).any(-1))[0]
    old_pred=(target+1).detach().requires_grad_(True)
    old_loss=(old_pred[label.bool()]-target[label.bool()]).abs().mean();old_loss.backward()
    stack_in=torch.arange(20,dtype=torch.float32).reshape(1,10,2)
    stacked=old.down_sample_frames(stack_in,3)
    pred=torch.tensor([[1.,2.],[3.,-1.],[5.,6.],[0.,0.]],requires_grad=True)
    truth=torch.tensor([[1.,0.],[2.,1.],[4.,6.],[3.,-2.]])
    mask=torch.tensor([False,True,False,True])
    loss=(pred[mask]-truth[mask]).abs().mean();loss.backward()
    s=torch.tensor([2.,1.,-1.],dtype=torch.float64,requires_grad=True)
    nce=torch.logsumexp(s,0)-s[0];nce.backward();ng=s.grad.clone();s.grad=None
    binary=F.softplus(-s[0])+F.softplus(s[1:]).sum();binary.backward()
    model,_=core.restore_model("pretrained-model.pt")
    params={k:sum(p.numel() for p in m.parameters()) for k,m in model.named_children() if k!="dropout"}
    cache=torch.load(OUT/"probe-cache.pt",map_location="cpu",weights_only=False)
    picks=torch.arange(0,len(cache["x"]),24)
    gradients={}
    for route in ["pretrained_last","pretrained_weighted","pretrained_finetune"]:
        encoder,probe=core.restore_probe(route,12)
        encoder.zero_grad(set_to_none=True);probe.zero_grad(set_to_none=True)
        for name,p in encoder.named_parameters():
            if name.startswith("prediction."):p.requires_grad_(False)
        if route.endswith("finetune"):
            layers=encoder.encode(cache["x"][picks],cache["valid"][picks])
        else:
            with torch.no_grad():layers=encoder.encode(cache["x"][picks],cache["valid"][picks])
        ce=F.cross_entropy(probe(layers,cache["valid"][picks]),cache["labels"][picks])
        ce.backward()
        en=[p.grad for n,p in encoder.named_parameters() if not n.startswith("prediction.") and p.grad is not None]
        head=[p.grad for p in probe.parameters() if p.grad is not None]
        gradients[route]=dict(loss=float(ce.detach()),encoder_gradient_tensors=len(en),
             encoder_gradient_norm=math.sqrt(sum(float(g.square().sum()) for g in en)),
             classifier_gradient_norm=math.sqrt(sum(float(g.square().sum()) for g in head)),
             prediction_head_gradient_tensors=sum(p.grad is not None for p in encoder.prediction.parameters()),
             mixture_gradient=None if probe.mix_logits is None else probe.mix_logits.grad,
             layer_weights=None if probe.mix_logits is None else probe.mix_logits.softmax(0))
    h=torch.tensor([3.,4.],dtype=torch.float64);delta=torch.tensor([.3,.4],dtype=torch.float64)
    result=dict(
       legacy_mask=dict(config=cfg,seed=1337,original_shape=list(original.shape),
          stacked_shape=list(target.shape),chosen_start_indices=selected,changed_indices=changed,
          expanded_indices=expanded,changed_count=len(changed),loss_position_count=len(selected),
          input_branch="zero",label_dtype=str(label.dtype),attention_sum=float(attention.sum()),
          valid_start_count_legacy=80-3-1,valid_start_count_full=80-3+1,
          never_corrupted_tail=[78,79],direct_gradient_nonzero_positions=torch.where(old_pred.grad[0].abs().sum(-1)>0)[0],
          unit_error_loss=float(old_loss.detach()),direct_gradient_at_start=old_pred.grad[0,selected[0],0]),
       overlap=dict(starts=[2,4],span=3,union=[2,3,4,5,6],nominal_positions=6,unique_positions=5),
       stack=dict(input=stack_in,output=stacked,discarded_input=stack_in[:,-1],
                  attention_pairs_before=9*9,attention_pairs_after=3*3),
       selected_l1=dict(prediction=pred,truth=truth,selected=mask,loss=loss,
                       all_positions_loss=(pred-truth).abs().mean(),gradient=pred.grad),
       objectives=dict(scores=s,nce_loss=nce,nce_gradient=ng,binary_loss=binary,binary_gradient=s.grad),
       median=dict(targets=[0,0,10],l1_at_median=10.,l1_at_mean=40/3),
       timeline=dict(main_t=6,main_future_target=7,aux_seed_hidden=6,
                     aux_inputs=[2,3,4],aux_targets=[3,4,5],
                     decoar_left_endpoint=3,decoar_right_endpoint=7,
                     decoar_visible_endpoints=[3,7],decoar_hidden_interior=[4,5,6]),
       parameters=dict(parts=params,encoder=sum(p.numel() for n,p in model.named_parameters() if not n.startswith("prediction.")),
                       total=sum(p.numel() for p in model.parameters()),
                       mel_probe=sum(p.numel() for p in core.Probe("mel_statistics").parameters()),
                       last_probe=sum(p.numel() for p in core.Probe("pretrained_last").parameters()),
                       weighted_probe=sum(p.numel() for p in core.Probe("pretrained_weighted").parameters())),
       gradient_routes=gradients,
       ratio_geometry=dict(base=h,delta=delta,base_ratio=delta.norm()/h.norm(),
                           scaled_ratio=(2*delta).norm()/(2*h).norm(),
                           translated_ratio=delta.norm()/(h+torch.tensor([30.,40.])).norm()))
    core.write_json("arithmetic.json",result)
    torch.save(dict(original=original,corrupted=corrupted,target=target,label=label,
                    attention=attention,gradient=old_pred.grad),OUT/"legacy-mask-example.pt")
    return core.plain(result)

def make_figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from PIL import Image
    FIG.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":11,"axes.titlesize":13,"axes.labelsize":11,
                         "figure.facecolor":"white","axes.spines.top":False,
                         "axes.spines.right":False,"savefig.facecolor":"white"})
    colors=["#334155","#6d28d9","#0e7490","#d97706","#be123c","#15803d"]
    saved=[]
    def save(fig,name):
        fig.savefig(FIG/(name+".png"),dpi=150,bbox_inches="tight")
        with Image.open(FIG/(name+".png")) as im:
            im.convert("RGB").save(FIG/(name+".webp"),quality=94)
        saved.append((FIG/(name+".webp")).relative_to(ROOT).as_posix());plt.close(fig)
    a=json.loads((OUT/"arithmetic.json").read_text(encoding="utf-8"))
    p=json.loads((OUT/"pretraining.json").read_text(encoding="utf-8"))
    d=json.loads((OUT/"downstream.json").read_text(encoding="utf-8"))["results"]
    n=json.loads((OUT/"perturbation.json").read_text(encoding="utf-8"))["records"]
    # Exact original-function mask and direct L1 gradients.
    lm=a["legacy_mask"];grid=np.zeros((3,80))
    grid[0,lm["changed_indices"]]=1
    grid[1,lm["chosen_start_indices"]]=1
    grid[2,lm["expanded_indices"]]=1
    fig,ax=plt.subplots(figsize=(12,3.4))
    ax.imshow(grid,aspect="auto",cmap=ListedColormap(["#e2e8f0","#0e7490"]),vmin=0,vmax=1)
    ax.set_yticks(range(3),["Original input corruption","Original loss targets","All expanded span targets"])
    ax.set_xticks(np.arange(0,80,5));ax.set_xlabel("Stacked position (zero-based)")
    ax.set_title(f"Original function: {lm['changed_count']} corrupted positions, {lm['loss_position_count']} direct-loss positions")
    ax.text(.01,-.37,"Seed 1337 | 80 positions | span 3 | 4 sampled starts | original code unchanged",transform=ax.transAxes,fontsize=10)
    fig.tight_layout();save(fig,"01-mask-positions")
    fig,axs=plt.subplots(1,2,figsize=(10,4.0),gridspec_kw={"width_ratios":[1.2,1]})
    grad=np.array(a["selected_l1"]["gradient"])
    im=axs[0].imshow(grad,cmap="RdBu_r",vmin=-.25,vmax=.25,aspect="auto")
    for i in range(4):
        for j in range(2):axs[0].text(j,i,f"{grad[i,j]:+.2f}",ha="center",va="center",color="white" if grad[i,j] else "#111827")
    axs[0].set_xticks([0,1],["Feature 0","Feature 1"]);axs[0].set_yticks(range(4),["0: visible","1: selected","2: visible","3: selected"])
    axs[0].set_title("L1 = 2.00, gradient on selected outputs")
    scores=np.array(a["objectives"]["scores"]);xx=np.arange(3)
    axs[1].bar(xx-.18,a["objectives"]["nce_gradient"],.36,label="InfoNCE",color="#0e7490")
    axs[1].bar(xx+.18,a["objectives"]["binary_gradient"],.36,label="Binary contrastive",color="#d97706")
    axs[1].axhline(0,color="#64748b",lw=1);axs[1].set_xticks(xx,["Positive\ns=2","Negative\ns=1","Negative\ns=-1"])
    axs[1].set_ylabel("Derivative with respect to score");axs[1].legend(fontsize=9)
    axs[1].set_title("Same scores, different objectives")
    fig.tight_layout();save(fig,"02-direct-gradients")
    # First fixed monitoring example; same colour scale, complete time axis.
    m=torch.load(OUT/"reconstruction-monitor.pt",map_location="cpu",weights_only=False)
    j=0;valid_frames=int(m["valid"][j].sum())*3
    masked=m["x"][j].masked_fill(m["mask"][j,:,None],0)
    arrays=[m["x"][j],masked,m["final_predictions"][j],m["interpolation"][j]]
    titles=["Original normalized Mel","Zeroed selected spans","Final model prediction","Linear interpolation"]
    fig,axs=plt.subplots(4,1,figsize=(11,8),sharex=True,constrained_layout=True)
    for ax,z,title in zip(axs,arrays,titles):
        z=z.reshape(-1,40)[:valid_frames].T.numpy()
        im=ax.imshow(z,origin="lower",aspect="auto",vmin=-2.5,vmax=2.5,cmap="RdBu_r")
        ax.set_title(title,loc="left");ax.set_ylabel("Mel bin")
        for t in torch.where(m["mask"][j])[0].tolist():
            ax.axvspan(t*3-.5,t*3+2.5,color="#eab308",alpha=.13)
    axs[-1].set_xlabel("Original frame (zero-based); yellow shading = reconstruction targets")
    fig.colorbar(im,ax=axs,label="Training-set standardized value",shrink=.75)
    save(fig,"03-real-reconstruction")
    fig,axs=plt.subplots(1,2,figsize=(11,4.2))
    trace=p["trace"];axs[0].plot([r["step"] for r in trace],[r["validation_masked_mae"] for r in trace],color="#0e7490",marker="o")
    axs[0].axhline(p["interpolation_mae"],color="#d97706",linestyle="--",label="Interpolation")
    axs[0].axhline(p["zero_mae"],color="#64748b",linestyle=":",label="Zero prediction")
    axs[0].set_xlabel("Pretraining step");axs[0].set_ylabel("Fixed-monitor masked MAE")
    axs[0].set_title("Same 120 utterances and fixed zero masks");axs[0].legend()
    vals=[p["initial_mae"],p["zero_mae"],p["final_mae"],p["interpolation_mae"]]
    bars=axs[1].bar(["Initial\nmodel","Zero","Final\nmodel","Linear\ninterpolation"],vals,color=["#64748b","#94a3b8","#0e7490","#d97706"])
    for b,v in zip(bars,vals):axs[1].text(b.get_x()+b.get_width()/2,v+.015,f"{v:.4f}",ha="center")
    axs[1].set_ylim(0,1.1);axs[1].set_ylabel("Mean absolute error");axs[1].set_title("All methods score the same selected values")
    fig.tight_layout();save(fig,"04-reconstruction-loss")
    route_names=["Mel statistics","Initial frozen","Pretrained last","Pretrained weighted","Initial fine-tune","Pretrained fine-tune"]
    fig,axs=plt.subplots(1,3,figsize=(13,4.5),sharey=True)
    for ax,count in zip(axs,[1,4,12]):
        rows={r["route"]:r for r in d if r["labels_per_class"]==count}
        values=[rows[r]["test"]["correct"] for r in core.ROUTES]
        bars=ax.bar(np.arange(6),np.array(values)/96*100,color=colors)
        for b,v in zip(bars,values):ax.text(b.get_x()+b.get_width()/2,b.get_height()+1.3,str(v),ha="center",fontsize=10)
        ax.set_xticks(range(6),["Mel","Init\nfrozen","Pre\nlast","Pre\nWS","Init\nFT","Pre\nFT"])
        ax.set_title(f"{count} labeled utterance(s) per speaker")
        ax.set_ylim(0,64);ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
    axs[0].set_ylabel("Test accuracy (%)")
    fig.suptitle("24 known speakers | same 96 held-out utterances | labels above bars = correct count",y=1.03)
    fig.tight_layout();save(fig,"05-downstream-labels")
    fig,axs=plt.subplots(1,2,figsize=(11,4.2))
    ws=[next(r for r in d if r["route"]=="pretrained_weighted" and r["labels_per_class"]==k) for k in [1,4,12]]
    w=np.array([r["layer_weights"] for r in ws])
    axs[0].bar([0,1,2],w[:,0],label="Layer 1",color="#0e7490");axs[0].bar([0,1,2],w[:,1],bottom=w[:,0],label="Layer 2",color="#d97706")
    for i in range(3):
        axs[0].text(i,w[i,0]/2,f"{w[i,0]:.3f}",ha="center",color="white")
        axs[0].text(i,w[i,0]+w[i,1]/2,f"{w[i,1]:.3f}",ha="center",fontsize=10)
    axs[0].set_xticks([0,1,2],["1 label","4 labels","12 labels"]);axs[0].set_ylim(0,1.17)
    axs[0].set_ylabel("Softmax layer weight");axs[0].legend(loc="upper right",ncol=2,fontsize=9)
    axs[0].set_title("Learned frozen-layer mixture")
    rows={r["route"]:r for r in d if r["labels_per_class"]==12}
    for route,name,c in zip(core.ROUTES,route_names,colors):
        r=rows[route];axs[1].plot([0,1],[r["train"]["correct"]/288*100,r["test"]["correct"]/96*100],marker="o",color=c,label=name)
    axs[1].set_xticks([0,1],["Training: 288","Test: 96"]);axs[1].set_ylabel("Accuracy (%)")
    axs[1].set_ylim(0,105);axs[1].set_title("12 labels per speaker, fixed final step")
    axs[1].legend(fontsize=8.5,loc="lower left",ncol=2);fig.tight_layout();save(fig,"06-layer-mixture-and-fit")
    fig,axs=plt.subplots(1,2,figsize=(11,4.2))
    for name,c,ls in [("pretrained","#0e7490","-"),("initial","#64748b","--")]:
        for l in range(2):
            axs[0].plot([r["sigma"] for r in n],[r[name]["mean_ratio"][l] for r in n],
                         marker="o" if l==0 else "s",color=c,linestyle=ls,label=f"{name}, layer {l+1}")
    axs[0].plot([r["sigma"] for r in n],[r["input_mean_ratio"] for r in n],color="#d97706",label="Input")
    axs[0].set_xlabel("Gaussian noise standard deviation");axs[0].set_ylabel("Mean relative representation change")
    axs[0].set_title("Same 96 test utterances, fixed noise direction");axs[0].legend(fontsize=8)
    axs[1].plot([r["sigma"] for r in n],[r["classification_correct"] for r in n],marker="o",color="#0e7490",label="Correct")
    axs[1].plot([r["sigma"] for r in n],[r["prediction_changes"] for r in n],marker="s",color="#d97706",label="Changed prediction")
    for r in n:axs[1].annotate(str(r["classification_correct"]),(r["sigma"],r["classification_correct"]),xytext=(0,7),textcoords="offset points",ha="center")
    axs[1].set_ylim(0,36);axs[1].set_xlabel("Gaussian noise standard deviation");axs[1].set_ylabel("Utterances (out of 96)")
    axs[1].set_title("Frozen pretrained weighted classifier");axs[1].legend(loc="center right")
    fig.tight_layout();save(fig,"07-perturbation")
    # Two complete, comparable confusion matrices.
    fig,axs=plt.subplots(1,2,figsize=(11,5),constrained_layout=True)
    for ax,route,title in zip(axs,["pretrained_last","initial_finetune"],["Pretrained frozen last","Initial model + fine-tune"]):
        r=next(z for z in d if z["route"]==route and z["labels_per_class"]==12)
        c=np.array(r["test"]["confusion"])
        im=ax.imshow(c,vmin=0,vmax=4,cmap="Blues",origin="upper")
        ax.set_xticks([0,5,10,15,20,23]);ax.set_yticks([0,5,10,15,20,23])
        ax.set_xlabel("Predicted speaker index");ax.set_ylabel("True speaker index")
        ax.set_title(f"{title}: {r['test']['correct']}/96")
        for y in range(24):
            for x in range(24):
                if c[y,x]:ax.text(x,y,str(c[y,x]),ha="center",va="center",fontsize=7,color="white" if c[y,x]>=3 else "#172554")
    fig.colorbar(im,ax=axs,shrink=.72,ticks=range(5),label="Utterances per cell")
    save(fig,"08-confusion")
    core.write_json("figures.json",saved);return saved

def assemble_results():
    names=["config","pretraining","downstream","perturbation","arithmetic","figures"]
    result={k:json.loads((OUT/(k+".json")).read_text(encoding="utf-8")) for k in names}
    core.write_json("results.json",result);return result

if __name__=="__main__":
    r=arithmetic()
    print(json.dumps({k:r[k] for k in ["legacy_mask","selected_l1","objectives","parameters","gradient_routes","ratio_geometry"]},ensure_ascii=False),flush=True)
    print(json.dumps(make_figures()),flush=True)
    assemble_results()
