"""Small, reproducible calculations for speech-model-evolution.
Authored sequences and layer representations are marked as teaching examples.
The masking experiment reads the saved six-second lecture WAV; it trains no encoder.
Run from project: .venv/Scripts/python.exe experiments/speech_evolution_examples.py
"""
from pathlib import Path
import json, math, wave, itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/speech-evolution"
FIG=ROOT/"assets/experiments/speech-evolution"
OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"white","axes.facecolor":"white"})
COLORS=["#126c91","#dc773a","#418760"]
result={"kind":"authored numerical examples plus measured feature-prediction baselines on a real WAV"}
def savefig(fig,name):
    fig.savefig(FIG/(name+".png"),dpi=150,bbox_inches="tight")
    plt.close(fig)
def dtw(a,b):
    costs=(a[:,None]-b[None,:])**2
    D=np.full((len(a)+1,len(b)+1),np.inf);D[0,0]=0
    prev={}
    for i in range(1,len(a)+1):
        for j in range(1,len(b)+1):
            parent=min([(i-1,j-1),(i-1,j),(i,j-1)],key=lambda ij:D[ij])
            D[i,j]=costs[i-1,j-1]+D[parent];prev[i,j]=parent
    path=[];i,j=len(a),len(b)
    while i and j:
        path.append([i-1,j-1]);i,j=prev[i,j]
    return costs,D[1:,1:],list(reversed(path))
qa=np.array([0.,1.,0.]);da=np.array([0.,0.,1.,1.,0.])
costs,acc,path=dtw(qa,da)
other=np.array([0.,0.,1.])
_,otheracc,_=dtw(qa,other)
result["dtw"]={"kind":"authored sequences","query":qa.tolist(),"time_stretched_match":da.tolist(),"accumulated_cost":float(acc[-1,-1]),"path":path,"permuted_sequence":other.tolist(),"permuted_cost":float(otheracc[-1,-1]),"equal_mean":float(qa.mean())}
x=np.array([0.,.2,0.,3.,3.2,3.,0.,.2,0.])
partitions=[]
for bits in itertools.product([0,1],repeat=len(x)-1):
    bounds=[0]+[i+1 for i,b in enumerate(bits) if b]+[len(x)]
    recon=np.empty_like(x)
    for a,b in zip(bounds[:-1],bounds[1:]):recon[a:b]=x[a:b].mean()
    partitions.append({"bounds":bounds,"segments":len(bounds)-1,"R":float(np.sum((x-recon)**2)),"reconstruction":recon.tolist()})
seg_runs=[]
for lam in [0.,3.,90.]:
    best=min(partitions,key=lambda r:(max(r["R"],lam*r["segments"]/len(x)),r["segments"],r["bounds"]))
    seg_runs.append({**best,"lambda":lam,"segment_penalty":lam*best["segments"]/len(x),"objective":max(best["R"],lam*best["segments"]/len(x)),"reward":-max(best["R"],lam*best["segments"]/len(x))})
result["segmentation"]={"kind":"authored scalar segment-mean decoder; enumerate all 256 boundary patterns","sequence":x.tolist(),"objective":"max(R, lambda*K/T), with R=sum squared reconstruction errors","runs":seg_runs}
prob=.4;adv=.5;lr=.1
logit=math.log(prob/(1-prob));grad=adv*(1-prob)
result["policy_gradient"]={"kind":"single authored Bernoulli action example","sampled_action":1,"old_probability":prob,"reward":-1.,"baseline":-1.5,"advantage":adv,"dlogpi_dlogit":1-prob,"reward_gradient_estimate":grad,"learning_rate":lr,"new_logit":logit+lr*grad,"new_probability":1/(1+math.exp(-(logit+lr*grad)))}
def softmax(a):
    e=np.exp(a-np.max(a));return e/e.sum()
def layer_training(features,steps=300):
    a=np.zeros(3);trace=[]
    for step in range(steps+1):
        w=softmax(a);z=float(w@features);loss=.5*(z-1)**2
        g=(z-1)*w*(features-z)
        trace.append({"step":step,"weights":w.tolist(),"prediction":z,"loss":loss,"gradient":g.tolist()})
        if step<steps:a-=g
    return trace
phonetic=layer_training(np.array([.2,1.,.3]))
speaker=layer_training(np.array([1.,.2,.3]))
result["layer_mixture"]={"kind":"authored 3-layer, 2-dimensional representation of one input; fixed first/second-coordinate head, target 1, only 3 softmax logits trained","representation_coefficients":{"phonetic":[.2,1.,.3],"speaker":[1.,.2,.3]},"learning_rate":1.,"updates":300,"phonetic":phonetic,"speaker":speaker}
audio_path=ROOT/"assets/audio/speech-codec/source-24k-mono.wav"
with wave.open(str(audio_path),"rb") as wf:
    sr=wf.getframerate();channels=wf.getnchannels();width=wf.getsampwidth()
    samples=np.frombuffer(wf.readframes(wf.getnframes()),dtype="<i2").astype(np.float64)/32768.
if channels!=1 or width!=2:raise ValueError("This experiment expects the saved mono PCM16 source.")
win=int(round(.025*sr));hop=int(round(.010*sr));n_fft=1024;n_mels=80
frames=np.lib.stride_tricks.sliding_window_view(samples,win)[::hop].copy()
power=np.abs(np.fft.rfft(frames*np.hanning(win),n=n_fft,axis=1))**2
hz_to_mel=lambda f:2595*np.log10(1+np.asarray(f)/700)
mel_to_hz=lambda m:700*(10**(np.asarray(m)/2595)-1)
edges=mel_to_hz(np.linspace(hz_to_mel(0),hz_to_mel(sr/2),n_mels+2))
freq=np.fft.rfftfreq(n_fft,1/sr)
filters=[]
for a,b,c in zip(edges[:-2],edges[1:-1],edges[2:]):
    filt=np.maximum(0,np.minimum((freq-a)/(b-a),(c-freq)/(c-b)))
    filters.append(filt/filt.sum())
filters=np.array(filters)
energy=power@filters.T
reference=float(energy.max())
logmel=10*np.log10(np.maximum(energy/reference,1e-8))
times=(np.arange(len(frames))*hop+(win-1)/2)/sr
centers=np.arange(11,len(frames)-11)
mask_runs=[];mask_errors=[];predictions=[]
for span in [1,7,21]:
    offset=span//2+1
    pred=(logmel[centers-offset]+logmel[centers+offset])/2
    per_center=np.mean(np.abs(pred-logmel[centers]),axis=1)
    mask_runs.append({"masked_positions":span,"anchor_offset_frames":offset,"anchor_distance_ms":offset*hop/sr*1000,"masked_feature_union_support_ms":((span-1)*hop+win)/sr*1000,"mean_absolute_db_error":float(per_center.mean()),"median_center_absolute_db_error":float(np.median(per_center))})
    mask_errors.append(per_center);predictions.append(pred)
targets=np.arange(11,len(frames))
persist=[]
for n in [1,4,11]:
    errors=np.mean(np.abs(logmel[targets-n]-logmel[targets]),axis=1)
    persist.append({"offset_frames":n,"offset_ms":n*hop/sr*1000,"mean_absolute_db_error":float(errors.mean())})
result["audio_masking"]={"kind":"measured on a real lecture WAV; simple interpolation and copying baselines, no encoder training","source":audio_path.relative_to(ROOT).as_posix(),"source_video":"gkAyqoQkOSk","source_interval_seconds":[425,431],"sample_rate":sr,"sample_count":len(samples),"channels":channels,"pcm_bits":8*width,"window_samples":win,"window":"symmetric Hann","hop_samples":hop,"fft_length":n_fft,"mel_definition":"80 triangular HTK mel filters, 0–Nyquist, each normalized to unit sum","db_reference":"maximum filter energy over this clip","db_floor":-80,"feature_shape":list(logmel.shape),"center_count":len(centers),"center_indices_inclusive":[int(centers[0]),int(centers[-1])],"interpolation_runs":mask_runs,"span21_error_greater_than_span1_fraction":float(np.mean(mask_errors[-1]>mask_errors[0])),"persistence_target_count":len(targets),"persistence_runs":persist}
result["layer_mixture"]["kind"]="authored 3-layer, 2-dimensional representation of one input; fixed first/second-coordinate head, target 1, only 3 softmax logits trained"
np.savez(OUT/"arrays.npz",source=samples,logmel=logmel,times=times,centers=centers,mask_errors=np.array(mask_errors),mask_predictions=np.array(predictions),dtw_costs=costs,dtw_accumulated=acc)
(OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print("SEGMENTATION",json.dumps(seg_runs),flush=True)
print("MASK",json.dumps(result["audio_masking"]),flush=True)
print("LAYER FIRST STEP",json.dumps(phonetic[1]),flush=True)
print("LAYER FINAL",json.dumps(phonetic[-1]),flush=True)
print("POLICY",json.dumps(result["policy_gradient"]),flush=True)
fig,ax=plt.subplots(figsize=(8,4))
im=ax.imshow(acc,origin="lower",cmap="Blues",aspect="equal")
for i in range(len(qa)):
    for j in range(len(da)):ax.text(j,i,f"{acc[i,j]:.0f}",ha="center",va="center",color="#27343b")
p=np.array(path);ax.plot(p[:,1],p[:,0],"o-",color=COLORS[1],lw=2,ms=7)
ax.set_xticks(range(len(da)),[str(int(v)) for v in da]);ax.set_yticks(range(len(qa)),[str(int(v)) for v in qa])
ax.set_xlabel("Time-stretched candidate: [0, 0, 1, 1, 0]");ax.set_ylabel("Query [0, 1, 0]")
ax.set_title("DTW accumulated squared cost; selected path totals 0")
fig.colorbar(im,ax=ax,label="Accumulated cost");savefig(fig,"dtw-alignment")
fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True,constrained_layout=True)
for ax,r,color in zip(axes,seg_runs,COLORS):
    ax.plot(np.arange(len(x))+.5,x,"o",color="#27343b",label="Input")
    ax.stairs(r["reconstruction"],np.arange(len(x)+1),baseline=None,color=color,lw=2,label="Segment mean")
    for bound in r["bounds"][1:-1]:ax.axvline(bound,color=color,ls=":",alpha=.6)
    ax.set_title(f"lambda={r['lambda']:g} | K={r['segments']} | R={r['R']:.3f} | max(R, lambda K/T)={r['objective']:.3f}")
    ax.set_ylabel("Scalar value");ax.set_ylim(-.5,3.7)
axes[0].legend(loc="upper right",ncol=2);axes[-1].set_xlabel("Frame boundary index")
savefig(fig,"segmentation-tradeoff")
center=200;left=center-45;right=center+46
fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True,constrained_layout=True)
cmap=plt.get_cmap("magma").copy();cmap.set_bad("#b9c1c5")
for ax,span in zip(axes,[0,1,21]):
    shown=logmel[left:right].copy()
    if span:shown[center-left-span//2:center-left+span//2+1]=np.nan
    im=ax.imshow(shown.T,origin="lower",aspect="auto",cmap=cmap,vmin=-70,vmax=0,extent=[times[left]-.005,times[right-1]+.005,0,n_mels])
    ax.set_title("Original log-Mel features" if not span else f"Hide {span} feature position(s), predict the same central position")
    ax.set_ylabel("Mel bin")
axes[-1].set_xlabel("Time in the six-second clip (s)")
fig.colorbar(im,ax=axes,label="Energy (dB, clip reference)",shrink=.8)
savefig(fig,"mask-geometry")
fig,(ax1,ax2)=plt.subplots(1,2,figsize=(12,4),gridspec_kw={"width_ratios":[2,1]},constrained_layout=True)
for e,r,color in zip(mask_errors,mask_runs,COLORS):ax1.plot(times[centers],e,lw=1,alpha=.85,color=color,label=f"{r['masked_positions']} positions")
ax1.set_xlabel("Target frame center (s)");ax1.set_ylabel("Mean absolute error over 80 bins (dB)");ax1.set_title("Same 576 target frames, different visible neighbors");ax1.legend()
vals=[r["mean_absolute_db_error"] for r in mask_runs]
ax2.bar(["1","7","21"],vals,color=COLORS);ax2.set_xlabel("Masked positions per trial");ax2.set_ylabel("Mean absolute error (dB)");ax2.set_title("Clip average")
for i,v in enumerate(vals):ax2.text(i,v+.06,f"{v:.3f}",ha="center")
ax2.set_ylim(0,max(vals)*1.2);savefig(fig,"mask-errors")
fig,ax=plt.subplots(figsize=(8,4),constrained_layout=True)
vals=[r["mean_absolute_db_error"] for r in persist]
ax.bar([str(r["offset_ms"]) for r in persist],vals,color=COLORS)
for i,v in enumerate(vals):ax.text(i,v+.05,f"{v:.3f}",ha="center")
ax.set_xlabel("Copied frame is this much earlier (ms)")
ax.set_ylabel("Mean absolute prediction error (dB)")
ax.set_title("Copy the past feature to predict each of the same 587 targets")
ax.set_ylim(0,max(vals)*1.2);savefig(fig,"future-copy")
fig,(ax1,ax2)=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
locations=np.arange(3);width=.24
for offset,label,weights,color in [(-width,"Initial",phonetic[0]["weights"],"#9caab1"),(0,"Phonetic coordinate",phonetic[-1]["weights"],COLORS[0]),(width,"Speaker coordinate",speaker[-1]["weights"],COLORS[1])]:
    ax1.bar(locations+offset,weights,width,label=label,color=color)
ax1.set_xticks(locations,["Layer 1","Layer 2","Layer 3"]);ax1.set_ylim(0,1);ax1.set_ylabel("Softmax weight");ax1.legend(fontsize=9);ax1.set_title("Authored representations; 300 gradient steps")
ax2.plot([t["step"] for t in phonetic],[t["loss"] for t in phonetic],color=COLORS[0],label="Phonetic coordinate")
ax2.plot([t["step"] for t in speaker],[t["loss"] for t in speaker],"--",color=COLORS[1],label="Speaker coordinate (same loss)")
ax2.set_xlabel("Gradient step");ax2.set_ylabel("Half squared error");ax2.set_title("Fixed coordinate head; learn only three logits");ax2.legend(fontsize=9)
savefig(fig,"layer-weights")
print("Six plots written to "+FIG.relative_to(ROOT).as_posix(),flush=True)
