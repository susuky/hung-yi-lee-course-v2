"""Figures for the 2017 introduction, drawn from saved real-data experiments."""
from pathlib import Path
import os
for k in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"]:os.environ[k]="1"
import json,math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];O=ROOT/"experiments/output/machine-learning-introduction-2017";D=ROOT/"assets/diagrams/20261115-ml-introduction2017";D.mkdir(parents=True,exist_ok=True)
R=json.loads((O/"results.json").read_text(encoding="utf-8"));A=np.load(O/"data.npz");B=json.loads((O/"baselines.json").read_text(encoding="utf-8"));BN=np.load(O/"baselines.npz");M=json.loads((O/"mechanisms.json").read_text(encoding="utf-8"))
models={r["id"]:r for r in R["models"]};winner=R["selection"]["winner"]
blue="#245aa6";orange="#c85f1f";green="#23775b";red="#b53040";grey="#68727d";light="#e9eef4"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":14,"axes.titlesize":19,"axes.labelsize":14,"xtick.labelsize":12,"ytick.labelsize":12,"legend.fontsize":11,"axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"white","axes.grid":True,"grid.alpha":.16})
records=[]
def n(mid):return np.load(O/(mid+".npz"))
def finish(i,slug,fig,title,source):
    fig.suptitle(title,fontsize=21,y=1.015)
    fig.tight_layout()
    p=D/f"{i:02d}-{slug}.png";fig.savefig(p,dpi=150,bbox_inches="tight",facecolor="white");plt.close(fig)
    with Image.open(p)as im:w,h=im.size
    records.append({"path":p.relative_to(ROOT).as_posix(),"width":w,"height":h,"title":title,"kind":"computed","source":source})
def axes(size=(11,6),**kw):return plt.subplots(figsize=size,**kw)
# 01: partition first.
fig,ax=axes((12,4.4));ax.set_xlim(.4,12.6);ax.set_ylim(-1.6,1.8);ax.axis("off")
for month in range(1,13):
    col=blue if month<=8 else orange if month<=10 else green
    ax.add_patch(Rectangle((month-.43,.2),.86,.8,facecolor=col,alpha=.92))
    ax.text(month,.62,str(month),ha="center",va="center",color="white",fontsize=18,fontweight="bold")
    ax.text(month,1.2,"2014"if month==1 else "",ha="center",fontsize=12)
for x,txt,col in [(4.5,"TRAIN\nJan-Aug: 3,768 windows",blue),(9.5,"VALIDATION\nSep-Oct: 942",orange),(11.5,"TEST\nNov-Dec: 942",green)]:
    ax.text(x,-.15,txt,ha="center",va="top",color=col,fontsize=14,fontweight="bold")
ax.text(6.5,-1.25,"Inside every month: 20 observed days = 480 hours; 471 nine-to-one windows.",ha="center",fontsize=13)
finish(1,"time-split",fig,"Choose months before constructing windows",["data-info.json"])
# 02: exact first example.
fig,ax=axes();values=A["monthly"][0,9,:10];t=np.arange(10);ax.axvspan(-.4,8.45,color=blue,alpha=.07);ax.plot(t,values,color=grey,lw=2);ax.scatter(t[:9],values[:9],s=85,color=blue);ax.scatter([9],values[9:],s=140,color=orange,marker="D")
for i,v in enumerate(values):ax.annotate(f"{v:g}",(i,v),xytext=(0,10),textcoords="offset points",ha="center",fontsize=13)
ax.set_xticks(t,[f"{h:02d}:00"for h in t],rotation=30);ax.set_ylabel("PM2.5");ax.set_xlabel("2014-01-01, Fengyuan");ax.text(.03,.94,"9 observed inputs",transform=ax.transAxes,color=blue,va="top");ax.text(.79,.94,"1 target",transform=ax.transAxes,color=orange,va="top")
finish(2,"one-window",fig,"One real example: use 00:00-08:00 to predict 09:00",["data.npz"])
# 03: candidate affine functions.
fig,ax=axes();xx=np.linspace(0,4,120);tx=np.array(M["toy_gradient"]["x"]);ty=np.array(M["toy_gradient"]["y"]);after=np.array(M["toy_gradient"]["after"])
ax.scatter(tx,ty,s=105,color="black",zorder=5,label="observed pairs")
ax.plot(xx,xx,color=grey,label="b = 0, w = 1");ax.plot(xx,after[0]+after[1]*xx,color=blue,label="one GD update");coef=np.linalg.lstsq(np.column_stack([np.ones(3),tx]),ty,rcond=None)[0];ax.plot(xx,coef[0]+coef[1]*xx,color=orange,ls="--",label="least-squares reference")
ax.set(xlabel="x",ylabel="f(x)",ylim=(-.3,7));ax.legend()
finish(3,"function-family",fig,"Change two coefficients, choose a different function",["mechanisms.json"])
# 04: numerical gradient step.
bb=np.linspace(-.8,1.2,160);ww=np.linspace(.5,2.1,160);W,BI=np.meshgrid(ww,bb);loss=np.mean((BI[:,:,None]+W[:,:,None]*tx-ty)**2,axis=2)
fig,ax=axes((10,6));cs=ax.contour(W,BI,loss,levels=[.06,.08,.15,.3,.6,1,2,4,7],colors=blue,linewidths=1.2);ax.clabel(cs,inline=True,fontsize=10);ax.scatter([1,after[1]],[0,after[0]],c=[red,green],s=100,zorder=8);ax.annotate("",xy=(after[1],after[0]),xytext=(1,0),arrowprops={"arrowstyle":"->","lw":3,"color":red});ax.annotate("MSE = 2.00",(1,0),xytext=(-70,-28),textcoords="offset points");ax.annotate("MSE = 0.08",(after[1],after[0]),xytext=(12,18),textcoords="offset points");ax.set(xlabel="weight w",ylabel="bias b")
finish(4,"one-gradient-step",fig,"A hand-calculable gradient update",["mechanisms.json"])
# 05: coordinate scale.
fig,ax=axes()
for key,col in [("raw",red),("standardized",blue)]:
    q=M["scale_same_learning_rate"][key];ax.plot([x["step"]for x in q],[x["mse"]for x in q],"o-",label=key,color=col)
ax.set_yscale("log");ax.set(xlabel="gradient updates",ylabel="training MSE (log scale)");ax.legend(title="Same step size: 0.05")
finish(5,"coordinate-scale",fig,"The same learning rate behaves differently after rescaling",["mechanisms.json"])
# 06: linear curves.
fig,axs=axes((13,5.4),ncols=2)
for ax,mid,label in zip(axs,["linear-pm9-lambda0",winner],["9 PM2.5 values","18 channels x 9 hours"]):
    z=n(mid);ax.plot(z["checkpoint_steps"],np.sqrt(z["checkpoint_train_mse"]),label="train",color=blue);ax.plot(z["checkpoint_steps"],np.sqrt(z["checkpoint_validation_mse"]),label="validation",color=orange);ax.axvline(models[mid]["selected_step"],color=grey,ls="--",label="selected checkpoint");ax.set(title=label,xlabel="GD updates",ylabel="RMSE");ax.legend()
finish(6,"linear-learning",fig,"Fitting the coefficients and choosing a checkpoint",["linear-pm9-lambda0.npz",winner+".npz"])
# 07: model comparisons.
ids=["training-mean","nine-hour-mean","nearest-neighbor","last-hour","linear-pm9-lambda0",winner,"mlp-all9-seed17","mlp-all9-seed29","mlp-all9-seed43"]
labels=["Training mean","9-hour mean","1-nearest neighbor","Last hour","Linear: PM9","Linear: all9, lambda .01","MLP seed 17","MLP seed 29","MLP seed 43"]
fig,ax=axes((12,8));yy=np.arange(len(ids))
for off,split,col in [(-.18,"validation",orange),(.18,"test",green)]:
    vals=[(B[k]if k in B else models[k])["metrics"][split]["rmse"]for k in ids];ax.barh(yy+off,vals,height=.34,color=col,label=split)
    for y,v in zip(yy+off,vals):ax.text(v+.1,y,f"{v:.2f}",va="center",fontsize=11)
ax.set_yticks(yy,labels);ax.invert_yaxis();ax.set_xlim(0,19);ax.set_xlabel("RMSE");ax.legend(loc="lower right")
finish(7,"model-comparison",fig,"Measured errors on validation and future-month test data",["results.json","baselines.json"])
# 08: forecast segment.
fig,ax=axes((13,5.5));length=96;x=np.arange(length);y=A["test_y"][:length]
ax.plot(x,y,color="black",lw=2,label="observed");ax.plot(x,BN["last-hour_test"][:length],color=grey,alpha=.7,label="last hour");ax.plot(x,n(winner)["pred_test"][:length],color=blue,label="selected linear model")
ax.set(xlabel="hours since 2014-11-01 09:00",ylabel="PM2.5");ax.legend(ncols=3)
finish(8,"forecast-segment",fig,"The first 96 future-month predictions",["data.npz","baselines.npz",winner+".npz"])
# 09: error scatter.
fig,axs=axes((12,5.7),ncols=2);target=A["test_y"]
for ax,p,label in zip(axs,[BN["last-hour_test"],n(winner)["pred_test"]],["Last hour","Selected linear model"]):
    lo=min(0,float(p.min()),float(target.min()));hi=max(float(p.max()),float(target.max()))+3
    ax.scatter(target,p,s=15,alpha=.4,color=blue);ax.plot([lo,hi],[lo,hi],"--",color=grey);ax.set(xlabel="observed",ylabel="predicted",title=label,xlim=(lo,hi),ylim=(lo,hi));ax.set_aspect("equal",adjustable="box")
finish(9,"prediction-scatter",fig,"Where do the largest forecast errors occur?",["data.npz","baselines.npz",winner+".npz"])
# 10: monthly data distributions.
fig,ax=axes((12,5.8));box=ax.boxplot([A["monthly"][i,9]for i in range(12)],patch_artist=True,showfliers=False)
for i,b in enumerate(box["boxes"]):b.set_facecolor(blue if i<8 else orange if i<10 else green);b.set_alpha(.6)
ax.set(xlabel="2014 month (first 20 days only)",ylabel="PM2.5");ax.set_xticks(range(1,13));ax.axvline(8.5,color=grey,ls="--");ax.axvline(10.5,color=grey,ls="--")
finish(10,"monthly-distributions",fig,"Each split contains different months",["data.npz"])
# 11: raw PM lag coefficients.
fig,ax=axes((11,6));pm=n("linear-pm9-lambda0")["selected_raw"][1:];allpm=n(winner)["selected_raw"][1:].reshape(18,9)[9]
ax.bar(np.arange(9)-.18,pm,.36,label="PM9 only",color=blue);ax.bar(np.arange(9)+.18,allpm,.36,label="PM part of all9",color=orange);ax.axhline(0,color="black",lw=.8)
ax.set_xticks(range(9),[f"t-{k}"for k in range(9,0,-1)]);ax.set(xlabel="lag relative to target hour t",ylabel="coefficient in original PM2.5 units");ax.legend()
finish(11,"lag-coefficients",fig,"The learned forecast combines several past hours",["linear-pm9-lambda0.npz",winner+".npz"])
# 12: explicitly mean-loss lambda grid.
fig,axs=axes((13,9),nrows=2,ncols=2);lam=[0,.0001,.001,.01,.1]
for ax,(kind,lag)in zip(axs.ravel(),[("pm",9),("all",9),("pm",5),("all",5)]):
    rr=[models[f"linear-{kind}{lag}-lambda{v:g}"]for v in lam]
    for split,col in [("train",blue),("validation",orange),("test",green)]:ax.plot(range(5),[q["metrics"][split]["rmse"]for q in rr],"o-",color=col,label=split)
    ax.set_xticks(range(5),["0","1e-4","1e-3","1e-2","0.1"]);ax.set(title=f"{kind.upper()} / {lag} hours",xlabel="lambda in MSE + lambda ||raw coefficients||²",ylabel="RMSE",ylim=(4,7.2));ax.legend()
finish(12,"mean-loss-regularization",fig,"Regularization sweep: fixed 5,000-update budgets",["results.json"])
# 13: optimization gaps.
fig,ax=axes((11,6))
for lam,col in [(0,blue),(.01,orange),(.1,red)]:
    mid=f"linear-all9-lambda{lam:g}";zz=n(mid);gap=np.append(zz["objective_trace"],models[mid]["final_objective"])-models[mid]["exact_objective"];ax.plot(np.arange(len(gap)),np.maximum(gap,1e-12),label=f"lambda={lam:g}",color=col)
ax.set_yscale("log");ax.set(xlabel="GD updates",ylabel="objective minus least-squares reference (log)");ax.legend()
finish(13,"optimization-gap",fig,"A stronger raw-unit penalty also changes convergence speed",["linear-all9-lambda0.npz","linear-all9-lambda0.01.npz","linear-all9-lambda0.1.npz"])
# 14: MLP training curves.
fig,axs=axes((14,5),ncols=3)
for ax,seed in zip(axs,[17,29,43]):
    mid=f"mlp-all9-seed{seed}";zz=n(mid);ax.plot(zz["checkpoint_steps"],np.sqrt(zz["checkpoint_train_metric"]),label="train",color=blue);ax.plot(zz["checkpoint_steps"],np.sqrt(zz["checkpoint_validation_metric"]),label="validation",color=orange);ax.axvline(models[mid]["selected_step"],color=grey,ls="--");ax.set(title=f"Seed {seed}",xlabel="Adam updates",ylabel="RMSE");ax.legend()
finish(14,"mlp-learning",fig,"Three trained neural networks, with validation-selected checkpoints",["mlp-all9-seed17.npz","mlp-all9-seed29.npz","mlp-all9-seed43.npz"])
# 15: memorization.
fig,ax=axes((10,6));names=["nearest-neighbor","last-hour",winner];x=np.arange(3)
for off,split,col in [(-.25,"train",blue),(0,"validation",orange),(.25,"test",green)]:
    vals=[(B[k]if k in B else models[k])["metrics"][split]["rmse"]for k in names];ax.bar(x+off,vals,.23,label=split,color=col)
    for j,v in enumerate(vals):ax.text(j+off,v+.12,f"{v:.2f}",ha="center",fontsize=11)
ax.set_xticks(x,["1-nearest neighbor","Last hour","Selected linear"]);ax.set(ylabel="RMSE",ylim=(0,11.5));ax.legend()
finish(15,"training-versus-new-months",fig,"The training score and future-month score can tell different stories",["baselines.json","results.json"])
# 16: random-window diagnostic.
sd=np.load(O/"split-diagnostic.npz");fig,axs=axes((12,7.2),nrows=2,gridspec_kw={"height_ratios":[1,2]});assign=np.zeros(5652,dtype=int);assign[sd["validation_indices"]]=1;assign[sd["test_indices"]]=2
from matplotlib.colors import ListedColormap
axs[0].imshow(assign[:100][None,:],aspect="auto",cmap=ListedColormap([blue,orange,green]),vmin=0,vmax=2);axs[0].set_yticks([]);axs[0].set_xlabel("The first 100 overlapping windows in January");axs[0].set_title("Random split: neighboring windows receive different roles",fontsize=16)
vals=[B["nearest-neighbor"]["metrics"]["test"]["rmse"],R["split_diagnostic"]["random_test_nearest_metrics"]["rmse"]]
axs[1].bar([0,1],vals,color=[green,grey],width=.55);axs[1].set_xticks([0,1],["Future months\nNov-Dec","Random windows\nacross Jan-Dec"]);axs[1].set(ylabel="1-nearest-neighbor RMSE",ylim=(0,12))
for i,v in enumerate(vals):axs[1].text(i,v+.2,f"{v:.3f}",ha="center",fontweight="bold")
finish(16,"split-diagnostic",fig,"Changing the split changes the question being evaluated",["split-diagnostic.npz","split-diagnostic.json","baselines.json"])
# 17: same inputs, two targets.
fig,axs=axes((12,7.5),nrows=2,sharex=True);length=144;ix=np.arange(length);logn=n("logistic-all9-seed17")
axs[0].plot(ix,A["test_y"][:length],label="observed PM2.5",color="black");axs[0].plot(ix,n(winner)["pred_test"][:length],label="regression prediction",color=blue);axs[0].axhline(30,color=red,ls="--",label="chosen cutoff: 30");axs[0].set_ylabel("PM2.5");axs[0].legend(ncols=3)
axs[1].plot(ix,logn["pred_test"][:length],label="P(target >= 30)",color=orange);axs[1].scatter(ix,(A["test_y"][:length]>=30).astype(int),s=13,color="black",alpha=.6,label="binary target");axs[1].axhline(.5,color=grey,ls="--");axs[1].set(ylabel="probability / label",xlabel="hours since 2014-11-01 09:00",ylim=(-.08,1.08));axs[1].legend(ncols=2)
finish(17,"two-targets",fig,"A numerical forecast and a binary decision use the same history",["data.npz",winner+".npz","logistic-all9-seed17.npz"])
# 18: confusion matrix.
bm=models["logistic-all9-seed17"]["metrics"]["test"];cm=np.array([[bm["true_negative"],bm["false_positive"]],[bm["false_negative"],bm["true_positive"]]])
fig,ax=axes((7.8,6));ax.imshow(cm,cmap="Blues",vmin=0,vmax=cm.max());ax.grid(False);ax.set_xticks([0,1],["below 30","30 or above"]);ax.set_yticks([0,1],["below 30","30 or above"]);ax.set(xlabel="predicted class at probability >= 0.5",ylabel="observed class")
for (i,j),v in np.ndenumerate(cm):ax.text(j,i,str(v),ha="center",va="center",fontsize=32,color="white"if v>cm.max()/2 else"black")
finish(18,"binary-confusion",fig,f"Future-month classification: {bm['accuracy']:.2%} accuracy",["logistic-all9-seed17.json"])
# 19: cross entropy.
fig,ax=axes();p=np.linspace(.01,1,300);ax.plot(p,-np.log(p),color=blue,lw=2.5)
for q,col in [(.8,green),(.4,orange)]:
    ax.scatter([q],[-np.log(q)],s=110,color=col);ax.annotate(f"p={q:.1f}; loss={-np.log(q):.3f}",(q,-np.log(q)),xytext=(0,18),textcoords="offset points",ha="center")
ax.set(xlabel="probability assigned to the correct class",ylabel="-log(probability)",ylim=(-.1,4.8))
finish(19,"classification-loss",fig,"Correct labels also teach the model how confident to be",["mechanisms.json"])
# 20: two explanations for the same unlabeled inputs.
fig,axs=axes((12,6.5),nrows=3,sharex=True);xs=np.array([-2.,-.5,.5,2.])
axs[0].scatter(xs,[.5]*4,c=[blue,grey,grey,orange],s=140);axs[0].set_title("Observed inputs: only the two endpoints are labeled",fontsize=16)
for x,txt in zip(xs,["0","?","?","1"]):axs[0].text(x,.68,txt,ha="center",fontsize=18)
for ax,cut,title in zip(axs[1:],[0.,1.2],["Rule A: split at 0","Rule B: split at 1.2"]):
    ax.axvspan(-2.5,cut,color=blue,alpha=.12);ax.axvspan(cut,2.5,color=orange,alpha=.12);ys=(xs>cut).astype(int);ax.scatter(xs,[.5]*4,c=[blue if v==0 else orange for v in ys],s=140);ax.axvline(cut,color=grey,ls="--");ax.set_title(title,fontsize=16)
    for x,v in zip(xs,ys):ax.text(x,.68,str(v),ha="center",fontsize=18)
for ax in axs:ax.set_ylim(.15,1.05);ax.set_yticks([]);ax.set_xlim(-2.5,2.5);ax.grid(False)
axs[-1].set_xlabel("the same input coordinate x")
finish(20,"unlabeled-inputs",fig,"Unlabeled data is used together with a modeling assumption",["didactic_examples.json"])
# 21: transferring the input convention.
fig,ax=axes();fahrenheit=np.linspace(45,90,100);naive=2*fahrenheit+1;correct=2*(fahrenheit-32)/1.8+1
ax.plot(fahrenheit,naive,color=red,label="apply f(x)=2x+1 directly to Fahrenheit");ax.plot(fahrenheit,correct,color=blue,label="convert Fahrenheit to Celsius first");ax.scatter([50],[21],s=110,color=blue);ax.annotate("10 C = 50 F; desired output = 21",(50,21),xytext=(12,28),textcoords="offset points");ax.set(xlabel="temperature value supplied in Fahrenheit",ylabel="toy model output");ax.legend(loc="upper left",fontsize=10)
finish(21,"transfer-input-convention",fig,"A reused model must receive the input meaning it learned",["didactic_examples.json"])
# 22: context counts from raw sentences.
sentences=["cat drinks milk","dog drinks water","cat eats fish","dog eats meat","cow eats grass","cow drinks water","cat drinks water","dog drinks milk"];vocab=sorted(set(" ".join(sentences).split()));counts=np.zeros((len(vocab),len(vocab)),int)
for line in sentences:
    tokens=line.split()
    for j in range(len(tokens)-1):
        a,b=vocab.index(tokens[j]),vocab.index(tokens[j+1]);counts[a,b]+=1;counts[b,a]+=1
fig,axs=axes((14,6),ncols=2,gridspec_kw={"width_ratios":[1.55,1]});axs[0].imshow(counts,cmap="Blues",vmin=0,vmax=counts.max());axs[0].grid(False);axs[0].set_xticks(range(len(vocab)),vocab,rotation=50,ha="right");axs[0].set_yticks(range(len(vocab)),vocab);axs[0].set_title("Adjacent-word counts",fontsize=17)
for (i,j),v in np.ndenumerate(counts):
    if v:axs[0].text(j,i,str(v),ha="center",va="center",fontsize=11,color="white"if v>counts.max()/2 else"black")
vv=np.array([[counts[vocab.index(w),vocab.index(c)]for c in ["drinks","eats"]]for w in ["cat","dog","cow"]]);axs[1].imshow(vv,cmap="Blues",vmin=0,vmax=2,aspect="auto");axs[1].grid(False);axs[1].set_xticks([0,1],["drinks","eats"]);axs[1].set_yticks([0,1,2],["cat","dog","cow"]);axs[1].set_title("A small word representation",fontsize=17)
for(i,j),v in np.ndenumerate(vv):axs[1].text(j,i,str(v),ha="center",va="center",fontsize=25,color="white"if v>1 else"black")
finish(22,"word-context",fig,"The text itself supplies word-context pairs",["didactic_examples.json"])
# 23: joint output.
joint=np.array([[.30,.35],[.34,.01]]);fig,ax=axes((8.3,6.4));ax.imshow(joint,cmap="Blues",vmin=0,vmax=.4);ax.grid(False);ax.set_xticks([0,1],["A","B"]);ax.set_yticks([0,1],["A","B"]);ax.set(xlabel="second symbol",ylabel="first symbol")
for(i,j),v in np.ndenumerate(joint):ax.text(j,i,f"{v:.0%}",ha="center",va="center",fontsize=30,color="white"if v>.2 else"black")
ax.add_patch(Rectangle((.5,-.5),1,1,fill=False,edgecolor=orange,lw=5));ax.text(1.5,.6,"Joint winner: AB = 35%\nSeparate marginal modes:\nA then A = 30%",transform=ax.transData,fontsize=12,va="center");ax.set_xlim(-.5,2.9)
finish(23,"joint-output",fig,"Predicting a pair can use relationships between its parts",["didactic_examples.json"])
# 24: delayed reward.
rp=M["reward_paths"];prob=np.array(rp["probabilities"]);p,q=rp["p_first_A"],rp["p_second_B"];grad=np.array(rp["logit_gradients"]);logits=np.log(np.array([p,q])/(1-np.array([p,q])));updated=1/(1+np.exp(-(logits+.5*grad)));Jnew=float(np.prod(updated))
fig,axs=axes((12,5.4),ncols=2);cols=[grey,orange,grey,grey];axs[0].bar(range(4),prob,color=cols);axs[0].set_xticks(range(4),rp["order"]);axs[0].set(xlabel="two-action sequence",ylabel="probability",ylim=(0,.52))
for i,v in enumerate(prob):axs[0].text(i,v+.015,f"{v:.4f}",ha="center",fontsize=12)
axs[0].text(1,.49,"reward = 1",ha="center",color=orange,fontsize=13)
axs[1].bar([0,1],[rp["expected_reward"],Jnew],color=[blue,green],width=.5);axs[1].set_xticks([0,1],["before","one logit update"]);axs[1].set(ylabel="expected final reward",ylim=(0,.32))
for i,v in enumerate([rp["expected_reward"],Jnew]):axs[1].text(i,v+.008,f"{v:.5f}",ha="center",fontsize=14)
finish(24,"delayed-reward",fig,"A final reward can change earlier action probabilities",["mechanisms.json","didactic_examples.json"])
examples={"toy_function_reference_coefficients":coef.tolist(),"unlabeled_counterexample":{"x":xs.tolist(),"known_indices":[0,3],"known_labels":[0,1],"thresholds":[0,1.2]},"temperature_transfer":{"source_function":"2 * Celsius + 1","target_function":"2 * (Fahrenheit - 32)/1.8 + 1","source_input":10,"target_input":50,"correct_output":21,"naive_output":101},"corpus":sentences,"vocabulary":vocab,"adjacent_context_counts":counts.tolist(),"small_word_vectors":{"contexts":["drinks","eats"],"words":["cat","dog","cow"],"vectors":vv.tolist()},"joint_output":{"matrix":joint.tolist(),"row_marginals":joint.sum(1).tolist(),"column_marginals":joint.sum(0).tolist(),"joint_mode":"AB","marginal_modes":"AA"},"reward_logit_update":{"before":[p,q],"gradient":grad.tolist(),"step_size":.5,"after":updated.tolist(),"reward_before":rp["expected_reward"],"reward_after":Jnew}}
(O/"didactic_examples.json").write_text(json.dumps(examples,ensure_ascii=False,indent=2),encoding="utf-8");np.savez_compressed(O/"didactic_examples.npz",context_counts=counts,small_word_vectors=vv,joint_output=joint,reward_probability_before=np.array([p,q]),reward_gradient=grad,reward_probability_after=updated)
(O/"figures.json").write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({"figures":len(records),"records":records,"nearest_training_rmse":B["nearest-neighbor"]["metrics"]["train"]["rmse"],"didactic_examples":examples},ensure_ascii=False),flush=True)
