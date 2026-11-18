"""Small numerical mechanisms accompanying the actual speaker-verification training."""
from pathlib import Path
import json, math
import numpy as np
import torch
from torch.nn import functional as F
from experiments import speaker_verification2020 as core
OUT, FIG = core.OUT, core.FIG

class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, strength):
        ctx.strength = strength
        return x.view_as(x)
    @staticmethod
    def backward(ctx, gradient):
        return -ctx.strength * gradient, None

def arithmetic():
    dtype=torch.float64
    threshold=np.array([1.,.8,.6,.4,.2,0.])
    tp=np.array([0,30,50,78,84,100]);fp=np.array([0,23,34,52,76,100])
    classroom=dict(threshold=threshold,tp=tp,fp=fp,fn=100-tp,tn=100-fp,
                   fpr=fp/100,fnr=(100-tp)/100)
    classroom["eer"]=core.describe_eer(classroom)
    classroom["original_typo"]={"threshold":.6,"FP":34,"printed_TN":67,"corrected_TN_for_100_negatives":66}
    small_scores=np.array([.91,.80,.70,.60,.45,.85,.65,.55,.40,.20])
    small_y=np.array([True]*5+[False]*5)
    ties_scores=np.array([.8,.5,.5,.2]);ties_y=np.array([True,True,False,False])
    ties_curve=core.error_curve(ties_scores,ties_y)
    eer=dict(classroom=classroom,small_scores=small_scores,small_targets=small_y,
             small_at_065=core.rates_at(small_scores,small_y,.65),
             small_curve=core.error_curve(small_scores,small_y),
             tied_scores=ties_scores,tied_targets=ties_y,tied_curve=ties_curve,
             tied_eer=core.describe_eer(ties_curve))
    vectors=torch.tensor([[3.,0.],[0.,1.]],dtype=dtype)
    query=F.normalize(torch.tensor([1.,1.],dtype=dtype),dim=0)
    raw_center=F.normalize(vectors.mean(0),dim=0)
    unit_center=F.normalize(F.normalize(vectors,dim=-1).mean(0),dim=0)
    a=torch.tensor([[1.,0.],[3.,2.]],dtype=dtype)
    b=torch.tensor([[0.,1.],[4.,1.]],dtype=dtype)
    hidden=torch.tensor([[1.,0.],[0.,2.],[-1.,0.]],dtype=dtype)
    energy=torch.tensor([0.,math.log(2.),0.],dtype=dtype);attention=energy.softmax(0)
    pooling=dict(raw_enrollment=vectors,query=query,raw_average_center=raw_center,
                 normalized_then_average_center=unit_center,
                 raw_average_cosine=raw_center@query,normalized_first_cosine=unit_center@query,
                 frames_a=a,frames_b=b,mean_a=a.mean(0),mean_b=b.mean(0),
                 std_a=a.std(0,correction=0),std_b=b.std(0,correction=0),
                 attention_hidden=hidden,attention_energies=energy,
                 attention_weights=attention,attention_embedding=(attention[:,None]*hidden).sum(0))
    raw=torch.tensor([[[1.,0.],[.6,.8]],[[0.,1.],[.1,.9]],[[-1.,0.],[-.8,-.6]]],dtype=dtype,requires_grad=True)
    w=torch.tensor(10.,dtype=dtype,requires_grad=True);bias=torch.tensor(-5.,dtype=dtype,requires_grad=True)
    scores,cosines,centroids,excluded=core.ge2e_scores(raw,w,bias)
    loss=core.ge2e_loss(raw,w,bias);grad=torch.autograd.grad(loss,(raw,w,bias))
    e=F.normalize(raw,dim=-1)
    included_cos=torch.einsum("jmd,kd->jmk",e,F.normalize(e.mean(1),dim=-1))
    targets=torch.arange(3)[:,None].expand(3,2).flatten()
    included_loss=F.cross_entropy((w*included_cos+bias).reshape(-1,3),targets)
    finite=np.zeros(raw.numel()+2);flat=raw.detach().flatten()
    def value(v,ww,bb): return float(core.ge2e_loss(v.reshape_as(raw),ww,bb))
    eps=1e-6
    for i in range(len(flat)):
        plus=flat.clone();minus=flat.clone();plus[i]+=eps;minus[i]-=eps
        finite[i]=(value(plus,w.detach(),bias.detach())-value(minus,w.detach(),bias.detach()))/(2*eps)
    finite[-2]=(value(flat,w.detach()+eps,bias.detach())-value(flat,w.detach()-eps,bias.detach()))/(2*eps)
    finite[-1]=(value(flat,w.detach(),bias.detach()+eps)-value(flat,w.detach(),bias.detach()-eps))/(2*eps)
    ge2e=dict(raw=raw,normalized=e,centroids=centroids,excluded_centroids=excluded,
              correct_cosines=cosines,incorrect_including_query_cosines=included_cos,
              scores=scores,weight=w,bias=bias,mean_loss=loss,sum_loss=loss*6,
              incorrect_including_query_mean_loss=included_loss,
              raw_gradient=grad[0],weight_gradient=grad[1],bias_gradient=grad[2],
              finite_difference=finite,
              max_finite_difference_error=np.max(np.abs(finite-np.r_[core.plain(grad[0].flatten()),float(grad[1]),float(grad[2])])))
    enroll=torch.tensor([[1.,0.],[.6,.8]],dtype=dtype)
    queries=torch.tensor([[.8,.6],[-.8,.6]],dtype=dtype)
    center=enroll.mean(0);cos=F.cosine_similarity(queries,center[None],dim=-1)
    ww=torch.tensor(4.,dtype=dtype,requires_grad=True);bb=torch.tensor(-1.,dtype=dtype,requires_grad=True)
    logits=ww*cos+bb;labels=torch.tensor([1.,0.],dtype=dtype)
    tuple_loss=F.binary_cross_entropy_with_logits(logits,labels)
    tuple_grad=torch.autograd.grad(tuple_loss,(ww,bb))
    tuples=dict(enrollment=enroll,queries=queries,center=center,cosines=cos,
                logits=logits,probabilities=logits.sigmoid(),labels=labels,
                mean_bce=tuple_loss,weight_gradient=tuple_grad[0],bias_gradient=tuple_grad[1],
                accept_at_half_cosine_threshold=.25)
    frames=np.array([[.8,.2],[1.2,.1],[-1.,3.]])
    real=np.array([[1.,0.],[0.,1.]])
    centers=np.vstack([real,[-1.,3.]])
    def vlad(c):
        logits=-2*((frames[:,None]-c[None])**2).sum(-1)
        probs=np.exp(logits-logits.max(1,keepdims=True));probs/=probs.sum(1,keepdims=True)
        contributions=probs[:,:,None]*(frames[:,None]-c[None])
        return dict(centers=c,logits=logits,assignments=probs,contributions=contributions,
                    residuals=contributions.sum(0),retained_residuals=contributions.sum(0)[:2])
    netvlad=dict(frames=frames,ordinary=vlad(real),ghost=vlad(centers),
                 affine_weights=4*centers,affine_bias=-2*(centers**2).sum(1),
                 interpretation="Fixed illustrative centers; all clusters compete, then the ghost residual row is discarded.")
    inp=torch.tensor([[1.,1.],[1.,-1.],[-1.,1.],[-1.,-1.]],dtype=dtype)
    W=torch.tensor([[1.,.8],[.2,1.]],dtype=dtype,requires_grad=True)
    D=torch.tensor([[.7,-.2],[-.3,.6]],dtype=dtype,requires_grad=True)
    keyword=torch.tensor([0,1,0,1])
    z=inp@W.T;unit=F.normalize(z,dim=-1)
    positive=(unit[0]*unit[1]).sum();negative=(unit[0]*unit[2]).sum()
    triplet=F.relu(.3-positive+negative)
    word_ce=F.cross_entropy(z@D.T,keyword)
    gt=torch.autograd.grad(triplet,W,retain_graph=True)[0]
    gw=torch.autograd.grad(word_ce,W,retain_graph=True)[0]
    gd=torch.autograd.grad(word_ce,D,retain_graph=True)[0]
    composite=triplet+F.cross_entropy(Reverse.apply(z,.4)@D.T,keyword)
    gc,dc=torch.autograd.grad(composite,(W,D))
    adversarial=dict(input=inp,encoder=W,word_head=D,keywords=keyword,embedding=z,
                     positive_cosine=positive,negative_cosine=negative,margin=.3,
                     triplet_hinge=triplet,keyword_ce=word_ce,strength=.4,
                     triplet_encoder_gradient=gt,keyword_encoder_gradient=gw,
                     expected_encoder_gradient=gt-.4*gw,grl_encoder_gradient=gc,
                     keyword_head_gradient=gd,grl_keyword_head_gradient=dc,
                     encoder_gradient_error=(gc-(gt-.4*gw)).abs().max(),
                     head_gradient_error=(dc-gd).abs().max())
    N=np.array([2.,1.]);Fbar=np.array([[.8,.2],[-.2,.6]])
    T=np.array([[1.,0.],[.5,.5],[0.,1.],[-.5,.5]])
    sigma=np.array([.5,.25,.5,1.])
    counts=np.repeat(N,2);precision=np.eye(2)+T.T@np.diag(counts/sigma)@T
    covariance=np.linalg.inv(precision);rhs=T.T@(Fbar.ravel()/sigma)
    ivec=dict(counts=N,centralized_first_order=Fbar,total_variability=T,
              residual_diagonal=sigma,posterior_precision=precision,
              posterior_covariance=covariance,posterior_mean=covariance@rhs,
              normal_equation_residual=precision@(covariance@rhs)-rhs,
              interpretation="Extraction with a fixed UBM/total-variability matrix; this calculation does not fit those parameters.")
    report=dict(eer=eer,pooling=pooling,ge2e=ge2e,tuple_bce=tuples,
                netvlad=netvlad,adversarial=adversarial,ivector=ivec)
    core.save("arithmetic.json",report)
    return core.plain(report)

def summarize(data,manifest,training,evaluation,case,mechanisms):
    record=dict(seed=core.SEED,source_video="z3yvxvyP-lE",
        selected_utterances=len(manifest["records"]),
        speaker_split={k:len(v) for k,v in manifest["speakers"].items()},
        training_frames=manifest["training_normalization_frames"],
        parameter_count=training["parameter_count"],
        embedding_parameter_count=training["embedding_parameter_count"],
        actual_updates=training["config"]["shared_ce_steps"]+2*training["config"]["branch_steps"],
        calibration_pairs={"genuine":320,"impostor":12480},
        test_pairs={"genuine":320,"impostor":12480},
        evaluation=evaluation,case_study=case,
        arithmetic_file="experiments/output/speaker-verification-2020/arithmetic.json",
        training_file="experiments/output/speaker-verification-2020/training.json")
    core.save("results.json",record)
    return record

def figures(mechanisms,training,evaluation,case,data,manifest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,
                         "axes.spines.top":False,"axes.spines.right":False})
    FIG.mkdir(parents=True,exist_ok=True)
    paths=[]
    def finish(fig,name):
        fig.savefig(FIG/name,dpi=145,bbox_inches="tight",facecolor="white")
        plt.close(fig)
        if name == "07-impostor-case.png":
            from PIL import Image
            name_webp=Path(name).with_suffix(".webp").name
            with Image.open(FIG/name) as im: im.save(FIG/name_webp,quality=90)
            name=name_webp
        paths.append((FIG/name).relative_to(core.ROOT).as_posix())
    fig,ax=plt.subplots(1,2,figsize=(12,4.8))
    c=mechanisms["eer"]["classroom"]
    ax[0].plot(np.array(c["fpr"])*100,np.array(c["fnr"])*100,"o-",label="Corrected classroom counts")
    ax[0].plot([0,100],[0,100],"--",color=".6")
    for x,y,t in zip(c["fpr"],c["fnr"],c["threshold"]):
        ax[0].annotate(f"t={t:g}",(100*x,100*y),xytext=(5,6),textcoords="offset points",fontsize=9)
    v=c["eer"]["eer"]*100;ax[0].scatter([v],[v],s=80,color="#bc3f2b",zorder=5)
    ax[0].set(xlabel="False acceptance (%)",ylabel="False rejection (%)",title=f"Classroom interpolation: EER = {v:.3f}%")
    tc=mechanisms["eer"]["tied_curve"]
    ax[1].plot(np.array(tc["fpr"])*100,np.array(tc["fnr"])*100,"o-",color="#237c83")
    ax[1].plot([0,100],[0,100],"--",color=".6")
    ax[1].scatter([25],[25],marker="x",s=100,color="#bc3f2b",label="Interpolated 25%")
    ax[1].set(xlabel="False acceptance (%)",ylabel="False rejection (%)",title="Tied scores move together")
    ax[1].legend(loc="upper right");fig.tight_layout();finish(fig,"01-eer-and-ties.png")
    p=mechanisms["pooling"]
    fig,ax=plt.subplots(1,2,figsize=(12,4.6))
    for frames,color,label in [(p["frames_a"],"#237c83","A: std = (1, 1)"),(p["frames_b"],"#bc3f2b","B: std = (2, 0)")]:
        z=np.array(frames);ax[0].scatter(z[:,0],z[:,1],s=85,color=color,label=label)
    ax[0].scatter([2],[1],marker="x",s=120,color="black",label="Shared mean = (2, 1)")
    ax[0].set(xlim=(-.4,4.4),ylim=(-.4,2.5),xlabel="Hidden feature 1",ylabel="Hidden feature 2",title="Equal means, different variation");ax[0].legend(fontsize=9)
    names=["Raw mean\nthen normalize","Normalize each\nthen mean"]
    ax[1].bar(names,[p["raw_average_cosine"],p["normalized_first_cosine"]],color=["#bc3f2b","#237c83"])
    ax[1].set(ylim=(0,1.12),ylabel="Cosine to query",title="Enrollment normalization changes direction")
    for i,v in enumerate([p["raw_average_cosine"],p["normalized_first_cosine"]]):ax[1].text(i,v+.025,f"{v:.6f}",ha="center")
    fig.tight_layout();finish(fig,"02-pooling-and-normalization.png")
    g=mechanisms["ge2e"];fig,ax=plt.subplots(1,2,figsize=(11,5))
    for a,key,title in zip(ax,["correct_cosines","incorrect_including_query_cosines"],["Exclude the query","Include the query"]):
        mat=np.array(g[key]).reshape(6,3);a.imshow(mat,vmin=-1,vmax=1,cmap="RdBu_r")
        for i in range(6):
            for j in range(3):a.text(j,i,f"{mat[i,j]:.3f}",ha="center",va="center",color="white" if abs(mat[i,j])>.6 else "black")
        a.set(xticks=range(3),xticklabels=["1","2","3"],yticks=range(6),yticklabels=["1a","1b","2a","2b","3a","3b"],title=title)
    ax[0].set_xlabel(f"Center ID\nMean GE2E loss = {g['mean_loss']:.6f}");ax[1].set_xlabel(f"Center ID\nMean loss = {g['incorrect_including_query_mean_loss']:.6f}")
    fig.tight_layout();finish(fig,"03-ge2e-leave-query-out.png")
    trace=training["trace"];fig,ax=plt.subplots(1,2,figsize=(12,4.7))
    for mode,color,label in [("ce","#237c83","120-speaker cross entropy"),("ge2e","#bc3f2b","8-speaker GE2E")]:
        rows=[r for r in trace if r["phase"]==mode]
        axis=ax[0] if mode=="ce" else ax[1]
        axis.plot([r["total_step"] for r in rows],[r["mean_training_loss"] for r in rows],"o-",color=color,label="Mean loss")
        axis.set(xlabel="Updates along this route",ylabel="Loss (mean)",title=label)
        aa=axis.twinx();aa.plot([r["total_step"] for r in rows],[100*r["mean_training_accuracy"] for r in rows],"s--",color=".45")
        aa.set_ylabel("Batch accuracy (%)",color=".4");aa.set_ylim(0,105)
        axis.axvline(training["config"]["shared_ce_steps"],ls=":",color=".5")
    fig.tight_layout();finish(fig,"04-training-two-routes.png")
    arrays=np.load(OUT/"trials.npz");curves=json.loads((OUT/"curves.json").read_text())
    y=arrays["test_targets"];fig,ax=plt.subplots(1,2,figsize=(12,4.8))
    for name,color,label in [("final_ce","#237c83","CE"),("final_ge2e","#bc3f2b","GE2E")]:
        scores=arrays[name+"_test_scores"]
        ax[0].hist(scores[y],bins=32,density=True,histtype="step",lw=2,color=color,label=label+" genuine")
        ax[0].hist(scores[~y],bins=50,density=True,histtype="step",ls="--",lw=1.6,color=color,label=label+" impostor")
        c=curves[name]["test"];ax[1].plot(np.array(c["fpr"])*100,np.array(c["fnr"])*100,color=color,label=label)
    ax[0].set(xlabel="Cosine score",ylabel="Density within each trial class",title="New speakers, K = 3");ax[0].legend(fontsize=9)
    ax[1].plot([0,100],[0,100],":",color=".6");ax[1].set(xlabel="False acceptance (%)",ylabel="False rejection (%)",xlim=(0,55),ylim=(0,55),title="Test error-rate curves");ax[1].legend()
    fig.tight_layout();finish(fig,"05-new-speaker-scores.png")
    fig,ax=plt.subplots(1,2,figsize=(12,4.7));ks=[1,3,5]
    for name,color,label in [("mel_statistics","#777777","Mel mean + std"),("final_ce","#237c83","CE"),("final_ge2e","#bc3f2b","GE2E")]:
        ax[0].plot(ks,[100*evaluation[name][str(k)]["test_eer"]["eer"] for k in ks],"o-",label=label,color=color)
    ax[0].set(xticks=ks,xlabel="Enrollment utterances (same eight queries)",ylabel="Test EER (%)",title="Change enrollment size");ax[0].legend(fontsize=9)
    v=evaluation["final_ge2e"]["3"];labels=["Calibration EER\nboundary","Calibration FPR\nat most 1%"]
    for j,(key,color) in enumerate([("fpr","#237c83"),("fnr","#bc3f2b")]):
        vals=[100*v[x][key] for x in ["test_at_calibration_threshold","test_at_calibration_strict"]]
        ax[1].bar(np.arange(2)+(j-.5)*.32,vals,width=.32,label="Test "+key.upper(),color=color)
        for i,value in enumerate(vals):ax[1].text(i+(j-.5)*.32,value+.7,f"{value:.2f}",ha="center",fontsize=9)
    ax[1].set(xticks=range(2),xticklabels=labels,ylabel="Test error (%)",title="Freeze the calibration threshold");ax[1].legend(fontsize=9)
    fig.tight_layout();finish(fig,"06-enrollment-and-threshold.png")
    fig,ax=plt.subplots(2,2,figsize=(12,7.8))
    show=[case["query_index"],case["true_enrollment_indices"][0],case["claimed_enrollment_indices"][0]]
    vmin=min(float(data["raw"][idx,:,:int(data["lengths"][idx])].min()) for idx in show)
    vmax=max(float(data["raw"][idx,:,:int(data["lengths"][idx])].max()) for idx in show)
    for a,idx,title in zip(ax.flat[:3],show,["Query","First true enrollment","First impostor enrollment"]):
        n=int(data["lengths"][idx]);im=a.imshow(data["raw"][idx,:,:n].numpy(),origin="lower",aspect="auto",cmap="magma",vmin=vmin,vmax=vmax)
        fig.colorbar(im,ax=a,fraction=.035,pad=.02,label="Provided Mel value")
        a.set(xlabel="Cached frame",ylabel="Mel bin",title=f"{title}: index {idx}")
    a=ax[1,1];values=[case["genuine_score"],case["impostor_score"]]
    a.bar(["True speaker","Impostor speaker"],values,color=["#237c83","#bc3f2b"])
    a.axhline(case["threshold"],color="black",ls="--",label=f"Calibration threshold {case['threshold']:.3f}")
    for i,v in enumerate(values):a.text(i,v+.03,f"{v:.6f}",ha="center")
    a.set(ylim=(min(-.1,min(values)-.15),1.13),ylabel="Cosine to K = 3 center",title="Highest-scoring impostor trial");a.legend(loc="lower right",fontsize=9)
    fig.tight_layout();finish(fig,"07-impostor-case.png")
    n=mechanisms["netvlad"];fig,ax=plt.subplots(1,2,figsize=(11,4.8))
    for a,key,title in zip(ax,["ordinary","ghost"],["Two real clusters","Two real + one ghost cluster"]):
        mat=np.array(n[key]["assignments"]);a.imshow(mat,cmap="Blues",vmin=0,vmax=1)
        for i in range(3):
            for j in range(mat.shape[1]):a.text(j,i,f"{mat[i,j]:.4f}",ha="center",va="center",color="white" if mat[i,j]>.55 else "black")
        a.set(xticks=range(mat.shape[1]),xticklabels=["Real 1","Real 2","Ghost"][:mat.shape[1]],yticks=range(3),yticklabels=["Frame 1","Frame 2","Frame 3"],title=title)
    fig.tight_layout();finish(fig,"08-ghost-assignment.png")
    a=mechanisms["adversarial"];fig,ax=plt.subplots(1,3,figsize=(12,4))
    mats=[a["triplet_encoder_gradient"],np.array(a["keyword_encoder_gradient"])*(-.4),a["grl_encoder_gradient"]]
    lim=max(float(np.abs(m).max()) for m in map(np.array,mats))
    for axis,mat,title in zip(ax,mats,["Speaker triplet gradient","Minus 0.4 x keyword gradient","Combined encoder gradient"]):
        mat=np.array(mat);axis.imshow(mat,cmap="RdBu_r",vmin=-lim,vmax=lim)
        for i in range(2):
            for j in range(2):axis.text(j,i,f"{mat[i,j]:.4f}",ha="center",va="center",color="white" if abs(mat[i,j])>.6*lim else "black")
        axis.set(xticks=[0,1],yticks=[0,1],xlabel="Input coordinate",ylabel="Embedding coordinate",title=title,aspect="equal")
    fig.tight_layout();finish(fig,"09-adversarial-gradients.png")
    core.save("figures.json",paths)
    return paths
