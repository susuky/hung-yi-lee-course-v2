"""Speech separation lab: exact metrics, oracle masks, PIT, DC and a small Conv-TasNet.
Run from the project root with the torch environment. All generated signals and
split seeds are declared here. Real speech is FSDD v1.0.10, CC BY-SA 4.0.
"""
from pathlib import Path
import json, math, time, wave, itertools
import numpy as np
import scipy.signal as signal
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/speech-separation-2020"
FIG = ROOT / "assets/diagrams/speech-separation-2020"
AUDIO = ROOT / "assets/audio/speech-separation-2020"
EPS = 1e-8
LAB_X = 3
COLORS = ["#096d8b", "#dc6842", "#7560a8", "#2b9274"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white", "axes.facecolor": "white"})
FIGURES = []

def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

def savefig(name, fig):
    fig.savefig(FIG / (name + ".png"), dpi=140, bbox_inches="tight")
    plt.close(fig)
    FIGURES.append("assets/diagrams/speech-separation-2020/" + name + ".png")

def snr(estimate, reference):
    e, s = np.asarray(estimate, float), np.asarray(reference, float)
    return float(10 * np.log10(np.sum(s*s) / max(np.sum((e-s)**2), 1e-30)))

def si_sdr(estimate, reference, zero_mean=True):
    e, s = np.asarray(estimate, float), np.asarray(reference, float)
    if zero_mean:
        e, s = e - e.mean(), s - s.mean()
    alpha = float(e @ s / (s @ s))
    target = alpha*s
    return float(10*np.log10(max(target @ target, 1e-30) /
                            max(np.sum((e-target)**2), 1e-30)))

def pairwise_si(estimate, reference):
    """B x output x reference; zero-mean SI-SNR, epsilon only for finite precision."""
    e = estimate - estimate.mean(dim=-1, keepdim=True)
    s = reference - reference.mean(dim=-1, keepdim=True)
    e, s = e.unsqueeze(2), s.unsqueeze(1)
    target = (e*s).sum(-1, keepdim=True) * s / ((s*s).sum(-1, keepdim=True) + EPS)
    return 10*torch.log10(((target*target).sum(-1)+EPS) /
                         (((e-target)**2).sum(-1)+EPS))

def pit_score(estimate, reference):
    scores = pairwise_si(estimate, reference)
    choices = torch.stack(((scores[:,0,0]+scores[:,1,1])/2,
                           (scores[:,0,1]+scores[:,1,0])/2), dim=-1)
    return choices.max(dim=-1)

def write_wav(name, value, sample_rate, gain):
    data = np.rint(np.clip(value*gain, -.999, .999)*32767).astype("<i2")
    with wave.open(str(AUDIO / name), "wb") as stream:
        stream.setnchannels(1); stream.setsampwidth(2)
        stream.setframerate(sample_rate); stream.writeframes(data.tobytes())
    return {"path": "assets/audio/speech-separation-2020/"+name,
            "sample_rate": sample_rate, "sample_count": len(data),
            "seconds": len(data)/sample_rate, "gain": float(gain)}

def metric_lab():
    s = np.array([1., -1., 1., -1.])
    n = np.array([1., 1., -1., -1.])
    x = s+n
    scales = np.geomspace(.1, 3, 101)
    rows = [{"gain": float(g), "snr": snr(g*x, s), "si_sdr": si_sdr(g*x, s)}
            for g in scales]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].semilogx(scales, [r["snr"] for r in rows], label="SNR", color=COLORS[1])
    ax[0].semilogx(scales, [r["si_sdr"] for r in rows], label="SI-SDR", color=COLORS[0])
    ax[0].scatter([.5,1], [snr(.5*x,s),snr(x,s)], color=COLORS[1], zorder=4)
    ax[0].set(xlabel="Gain applied to the same mixture", ylabel="dB",
              title="Turning the volume down changes SNR")
    ax[0].legend(); ax[0].grid(alpha=.2)
    ax[1].quiver([0,0,0], [0,0,0], [1,0,1], [0,1,1],
                 angles="xy", scale_units="xy", scale=1, color=[COLORS[0],COLORS[1],"#444"])
    ax[1].plot([1,1], [0,1], "--", color="#888")
    ax[1].text(1.03,.03,"projection"); ax[1].text(.08,1.02,"error")
    ax[1].text(.98,1.07,"estimate")
    ax[1].set(xlim=(-.1,1.5), ylim=(-.1,1.3), aspect="equal",
              xlabel="Reference direction", ylabel="Orthogonal direction",
              title="SI-SDR measures a ratio after projection")
    savefig("01-scale-and-projection", fig)
    return {"reference":s.tolist(), "interference":n.tolist(), "mixture":x.tolist(),
            "scale_rows":rows, "mixture_snr":snr(x,s), "half_snr":snr(.5*x,s),
            "mixture_si":si_sdr(x,s), "half_si":si_sdr(.5*x,s),
            "offset_zero_mean_si":si_sdr(x+3,s),
            "offset_without_centering_si":si_sdr(x+3,s,False)}

def phase_lab():
    s1, s2 = complex(1,0), complex(-.8,0)
    x = s1+s2
    irm = abs(s1)/(abs(s1)+abs(s2))
    iam = abs(s1)/abs(x)
    psm = (s1*x.conjugate()).real/(abs(x)**2)
    # A second bin has a phase-sensitive mask below zero.
    a, b = complex(1,0), complex(-2,1)
    z = a+b
    negative_psm = (a*z.conjugate()).real/(abs(z)**2)
    fig, ax = plt.subplots(1, 2, figsize=(11,4.2))
    ax[0].bar(["|S1|","|S2|","|S1+S2|","|S1|+|S2|"],
              [abs(s1),abs(s2),abs(x),abs(s1)+abs(s2)], color=COLORS)
    ax[0].set(ylabel="Magnitude", title="Opposite phases cancel in the mixture")
    ax[1].bar(["IBM","IRM","IAM / PSM","PSM (bin 2)"],
              [1,irm,iam,negative_psm], color=COLORS)
    ax[1].axhline(0,color="#555",lw=.8); ax[1].axhline(1,color="#aaa",ls="--")
    ax[1].set(ylabel="Mask value", title="Useful masks can exceed 1 or be negative")
    savefig("02-phase-and-masks", fig)
    return {"s1":[1,0], "s2":[-.8,0], "mixture":[float(x.real),float(x.imag)],
            "ibm":1., "irm":irm, "iam":iam, "psm":psm,
            "complex_ratio_mask":[float((s1/x).real),float((s1/x).imag)],
            "second_bin":{"s1":[1,0],"s2":[-2,1],"mixture":[-1,1],
                          "psm":negative_psm,"crm":[-.5,-.5]}}

def real_masks():
    names = ["0_jackson_0.wav","1_nicolas_0.wav"]
    raw = []
    for name in names:
        with wave.open(str(ROOT/"sources/datasets/fsdd-v1.0.10/recordings"/name),"rb") as w:
            assert w.getframerate()==8000 and w.getnchannels()==1 and w.getsampwidth()==2
            raw.append(np.frombuffer(w.readframes(w.getnframes()),"<i2").astype(float)/32768)
    length = 6400
    source = np.stack([np.pad(x,(0,length-len(x))) for x in raw])
    # Equal whole-clip RMS, then one shared physical gain for every waveform.
    source *= .1/np.sqrt(np.mean(source**2,axis=1,keepdims=True))
    mixture = source.sum(axis=0)
    f,t,X = signal.stft(mixture, fs=8000, nperseg=256, noverlap=128)
    S = np.stack([signal.stft(s,fs=8000,nperseg=256,noverlap=128)[2] for s in source])
    magnitude = np.abs(S); denominator = magnitude.sum(axis=0)
    winner = np.argmax(magnitude,axis=0)
    masks = {"IBM":np.stack([winner==i for i in range(2)]).astype(float),
             "IRM":magnitude/np.maximum(denominator,1e-12),
             "PSM":np.real(S*np.conj(X)[None])/np.maximum(np.abs(X)[None]**2,1e-12)}
    estimates = {name:np.stack([signal.istft(mask[i]*X,fs=8000,nperseg=256,
                                          noverlap=128)[1][:length] for i in range(2)])
                 for name,mask in masks.items()}
    scores = {}
    for name, value in {"mixture":np.stack([mixture,mixture]),**estimates}.items():
        scores[name] = [{"si_sdr":si_sdr(value[i],source[i]),
                         "snr":snr(value[i],source[i])} for i in range(2)]
        for i in range(2):
            scores[name][i]["si_sdri"] = scores[name][i]["si_sdr"]-si_sdr(mixture,source[i])
    audio_values = {"real-mixture.wav":mixture,
                    "real-reference-1.wav":source[0],"real-reference-2.wav":source[1],
                    "real-ibm-1.wav":estimates["IBM"][0],"real-ibm-2.wav":estimates["IBM"][1],
                    "real-irm-1.wav":estimates["IRM"][0],"real-irm-2.wav":estimates["IRM"][1],
                    "real-psm-1.wav":estimates["PSM"][0],"real-psm-2.wav":estimates["PSM"][1]}
    gain = .92 / max(np.max(np.abs(a)) for a in audio_values.values())
    audio = [write_wav(k,v,8000,gain) for k,v in audio_values.items()]
    np.savez(OUT/"real-mask-data.npz",source=source,mixture=mixture,stft=X,
             source_stft=S,frequencies=f,times=t,
             **{name.lower()+"_mask":m for name,m in masks.items()},
             **{name.lower()+"_estimate":v for name,v in estimates.items()})
    fig, ax = plt.subplots(2, 3, figsize=(12,6.6), sharex=True, sharey=True)
    images = [("Mixture",np.abs(X)),("Speaker 1",magnitude[0]),("Speaker 2",magnitude[1]),
              ("IBM for speaker 1",masks["IBM"][0]),
              ("IRM for speaker 1",masks["IRM"][0]),
              ("PSM for speaker 1",np.clip(masks["PSM"][0],-1,2))]
    for i,(title,img) in enumerate(images):
        a=ax.flat[i]
        if i<3:
            img=20*np.log10(np.maximum(img,1e-6))
            mesh=a.pcolormesh(t,f,img,shading="auto",cmap="magma",vmin=-75,vmax=-20)
        else:
            mesh=a.pcolormesh(t,f,img,shading="auto",cmap="viridis",
                         vmin=(-1 if i==5 else 0),vmax=(2 if i==5 else 1))
        bar=fig.colorbar(mesh,ax=a,fraction=.045,pad=.025)
        bar.set_label("dB" if i<3 else "Mask")
        a.set(title=title,ylim=(0,3500),xlabel="Seconds")
    ax[0,0].set_ylabel("Hz");ax[1,0].set_ylabel("Hz")
    fig.tight_layout();savefig("03-real-speech-oracle-masks",fig)
    return {"dataset":"FSDD v1.0.10","license":"CC BY-SA 4.0",
            "url":"https://github.com/Jakobovski/free-spoken-digit-dataset/tree/v1.0.10",
            "original_files":names,"original_samples":[len(x) for x in raw],
            "sample_rate":8000,"length":length,"source_rms":[.1,.1],
            "stft":{"window":"periodic Hann","nperseg":256,"hop":128,"boundary":"zeros"},
            "scores":scores,"audio":audio,
            "mask_maxima":{k:float(v.max()) for k,v in masks.items()},
            "mask_minima":{k:float(v.min()) for k,v in masks.items()},
            "mixture_stft_additivity_max_abs":float(np.max(np.abs(X-S.sum(0))))}

def pit_lab():
    reference = torch.tensor([[[1.,0.],[0.,1.]],[[0.,1.],[1.,0.]]])
    initial = torch.tensor([[.8,.2],[.2,.8]])
    records={}
    for name in ["fixed","PIT"]:
        value=nn.Parameter(initial.clone()); optimizer=torch.optim.SGD([value],lr=.25)
        history=[]
        for step in range(81):
            prediction=value.unsqueeze(0).expand(2,-1,-1)
            ordinary=((prediction-reference)**2).mean(dim=(1,2))
            swapped=((prediction-reference.flip(1))**2).mean(dim=(1,2))
            loss=ordinary.mean() if name=="fixed" else torch.minimum(ordinary,swapped).mean()
            history.append(float(loss.detach()))
            if step<80:
                optimizer.zero_grad();loss.backward();optimizer.step()
        records[name]={"output":value.detach().tolist(),"loss_history":history}
    # Two constant sources; estimates swap their identities halfway through.
    refs=np.array([[1,1,1,1],[-1,-1,-1,-1]],float)
    est=np.array([[1,1,-1,-1],[-1,-1,1,1]],float)
    frame_loss=np.minimum(np.mean((est-refs)**2,axis=0),
                          np.mean((est-refs[::-1])**2,axis=0))
    utterance=[float(np.mean((est-refs[p,:])**2)) for p in [[0,1],[1,0]]]
    fig,ax=plt.subplots(1,2,figsize=(11,4.3))
    for i,name in enumerate(records):
        ax[0].plot(records[name]["loss_history"],label=name,color=COLORS[i])
    ax[0].set(xlabel="SGD update",ylabel="MSE",title="One mixture, two label orders")
    ax[0].legend();ax[0].grid(alpha=.2)
    ax[1].imshow(est,vmin=-1,vmax=1,cmap="coolwarm",aspect="auto")
    ax[1].set(xticks=range(4),xticklabels=["t1","t2","t3","t4"],
              yticks=[0,1],yticklabels=["Output 1","Output 2"],
              title="Frame PIT: 0   |   Utterance PIT: 2")
    ax[1].axvline(1.5,color="white",lw=3)
    fig.tight_layout();savefig("04-fixed-pit-and-channel-switch",fig)
    return {"initial":initial.tolist(),"reference_batches":reference.tolist(),
            "optimization":records,"switching":{"reference":refs.tolist(),"estimate":est.tolist(),
            "frame_losses":frame_loss.tolist(),"frame_pit":float(frame_loss.mean()),
            "utterance_assignment_losses":utterance,"utterance_pit":min(utterance)}}

def deep_clustering_lab():
    torch.manual_seed(2501)
    labels=torch.tensor([0,0,0,1,1,1])
    Y=F.one_hot(labels,2).double()
    V0=torch.randn(6,2,dtype=torch.double)
    V=F.normalize(V0,dim=1)
    full=((V@V.T-Y@Y.T)**2).sum()
    efficient=((V.T@V)**2).sum()-2*((V.T@Y)**2).sum()+((Y.T@Y)**2).sum()
    v=V.detach().clone().requires_grad_()
    ((v@v.T-Y@Y.T)**2).sum().backward()
    formula=4*v.detach()@(v.detach().T@v.detach())-4*Y@(Y.T@v.detach())
    raw=nn.Parameter(V0.clone()); optimizer=torch.optim.Adam([raw],lr=.06)
    history=[]
    for step in range(241):
        embedding=F.normalize(raw,dim=1)
        loss=((embedding@embedding.T-Y@Y.T)**2).sum()
        history.append(float(loss.detach()))
        if step<240:
            optimizer.zero_grad();loss.backward();optimizer.step()
    final=embedding.detach().numpy()
    centers=final[[0,3]].copy()
    for _ in range(8):
        assignment=((final[:,None]-centers[None])**2).sum(-1).argmin(-1)
        centers=np.stack([final[assignment==c].mean(0) for c in range(2)])
    fig,ax=plt.subplots(1,3,figsize=(12,3.8))
    ax[0].imshow((Y@Y.T).numpy(),vmin=0,vmax=1,cmap="Blues")
    ax[0].set(title="Target affinity YYᵀ",xlabel="Bin",ylabel="Bin")
    for c in range(2):
        select=labels.numpy()==c
        ax[1].scatter(V.numpy()[select,0],V.numpy()[select,1],marker="x",
                      color=COLORS[c],label=f"Initial group {c+1}")
        ax[1].scatter(final[select,0],final[select,1],color=COLORS[c],s=55)
    theta=np.linspace(0,2*np.pi,100);ax[1].plot(np.cos(theta),np.sin(theta),color="#ddd")
    ax[1].set(xlim=(-1.2,1.2),ylim=(-1.2,1.2),aspect="equal",title="Unit-norm embeddings")
    ax[2].semilogy(np.maximum(history,1e-12),color=COLORS[0])
    ax[2].set(title="Optimize 6 embeddings",xlabel="Adam update",ylabel="Affinity loss")
    fig.tight_layout();savefig("05-deep-clustering",fig)
    result={"labels":labels.tolist(),"initial":V.tolist(),"final":final.tolist(),
            "full_loss":float(full),"efficient_loss":float(efficient),
            "permuted_Y_loss":float(((V@V.T-Y.flip(1)@Y.flip(1).T)**2).sum()),
            "gradient_max_abs_difference":float((v.grad-formula).abs().max()),
            "loss_history":history,"kmeans_assignments":assignment.tolist(),
            "centers":centers.tolist()}
    dump(OUT/"deep-clustering.json",result)
    return result

class GlobalNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.scale=nn.Parameter(torch.ones(1,channels,1))
        self.offset=nn.Parameter(torch.zeros(1,channels,1))
    def forward(self,x):
        mean=x.mean((1,2),keepdim=True)
        var=(x-mean).square().mean((1,2),keepdim=True)
        return (x-mean)/torch.sqrt(var+1e-8)*self.scale+self.offset

class TemporalBlock(nn.Module):
    def __init__(self,b,h,d):
        super().__init__()
        self.in_proj=nn.Conv1d(b,h,1,bias=False)
        self.act1=nn.PReLU(h);self.norm1=GlobalNorm(h)
        self.depthwise=nn.Conv1d(h,h,3,dilation=d,padding=d,groups=h,bias=False)
        self.act2=nn.PReLU(h);self.norm2=GlobalNorm(h)
        self.residual=nn.Conv1d(h,b,1,bias=False)
        self.skip=nn.Conv1d(h,b,1,bias=False)
    def forward(self,x):
        y=self.norm1(self.act1(self.in_proj(x)))
        y=self.norm2(self.act2(self.depthwise(y)))
        return x+self.residual(y),self.skip(y)

class TinyTasNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Conv1d(1,32,16,stride=8,bias=False)
        self.norm=GlobalNorm(32);self.bottleneck=nn.Conv1d(32,16,1,bias=False)
        self.blocks=nn.ModuleList([TemporalBlock(16,32,2**i) for _ in range(2) for i in range(LAB_X)])
        self.activation=nn.PReLU(16);self.mask=nn.Conv1d(16,64,1)
        self.decoder=nn.ConvTranspose1d(32,1,16,stride=8,bias=False)
    def forward(self,x,return_latent=False):
        length=x.shape[-1];padding=(-length)%8
        encoded=self.encoder(F.pad(x.unsqueeze(1),(0,padding)))
        z=self.bottleneck(self.norm(encoded));skips=0
        for block in self.blocks:
            z,s=block(z);skips=skips+s
        masks=torch.sigmoid(self.mask(self.activation(skips)))
        masks=masks.reshape(x.shape[0],2,32,encoded.shape[-1])
        masked=masks*encoded.unsqueeze(1)
        output=self.decoder(masked.reshape(-1,32,encoded.shape[-1]))
        output=output.reshape(x.shape[0],2,-1)[...,:length]
        return (output,encoded,masks) if return_latent else output

def synthetic_set(seed,count,ood=False):
    rng=np.random.default_rng(seed);sr=4000;length=2048;t=np.arange(length)/sr
    sources=[];params=[]
    bands=[(230,300),(320,410)] if ood else [(90,170),(270,410)]
    for index in range(count):
        pair=[];row=[]
        for band in bands:
            f0=rng.uniform(*band);phase=rng.uniform(-np.pi,np.pi,3)
            amp=rng.uniform(.7,1.3,3)*np.array([1,.35,.18])
            env=(.65+.35*np.sin(2*np.pi*rng.uniform(1,4)*t+rng.uniform(-np.pi,np.pi)))
            y=sum(amp[h-1]*np.sin(2*np.pi*f0*h*t+phase[h-1]) for h in range(1,4))*env
            y*=rng.uniform(.07,.13)/np.sqrt(np.mean(y*y))
            pair.append(y);row.append(float(f0))
        swap=bool(rng.integers(2))
        if swap:pair=pair[::-1];row=row[::-1]
        sources.append(pair);params.append({"f0":row,"swapped":swap})
    sources=np.asarray(sources,np.float32)
    return sources.sum(1),sources,params

def evaluate(model,x,y):
    model.eval()
    with torch.no_grad():
        estimate=torch.cat([model(x[i:i+24]) for i in range(0,len(x),24)]).numpy()
    reference=y.numpy();mixture=x.numpy()
    rows=[]
    for e,s,m in zip(estimate,reference,mixture):
        score=np.array([[si_sdr(e[a],s[b]) for b in range(2)] for a in range(2)])
        direct=(score[0,0]+score[1,1])/2;reverse=(score[0,1]+score[1,0])/2
        perm=[0,1] if direct>=reverse else [1,0]
        baseline=float(np.mean([si_sdr(m,s[c]) for c in range(2)]))
        rows.append({"si_sdr":float(max(direct,reverse)),"baseline":baseline,
                     "si_sdri":float(max(direct,reverse)-baseline),"reference_for_output":perm})
    return {"mean_si_sdr":float(np.mean([r["si_sdr"] for r in rows])),
            "mean_baseline":float(np.mean([r["baseline"] for r in rows])),
            "mean_si_sdri":float(np.mean([r["si_sdri"] for r in rows])),
            "median_si_sdri":float(np.median([r["si_sdri"] for r in rows])),
            "positive_improvement":sum(r["si_sdri"]>0 for r in rows),"count":len(rows),
            "rows":rows},estimate

def tasnet_lab():
    torch.set_num_threads(4);torch.manual_seed(2031)
    sets={}
    arrays={};parameters={}
    for name,seed,count,ood in [("train",3101,320,False),("validation",3102,64,False),
                                ("test",3103,96,False),("ood",3104,96,True)]:
        x,y,p=synthetic_set(seed,count,ood)
        arrays[name+"_mixture"]=x;arrays[name+"_sources"]=y;parameters[name]=p
        sets[name]=(torch.from_numpy(x),torch.from_numpy(y))
    np.savez(OUT/"synthetic-data.npz",**arrays)
    dump(OUT/"synthetic-parameters.json",parameters)
    model=TinyTasNet();optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    generator=torch.Generator().manual_seed(3105);history=[]
    before,_=evaluate(model,*sets["validation"])
    x,y=sets["train"];started=time.perf_counter()
    for step in range(1,601):
        model.train()
        idx=torch.randint(len(x),(24,),generator=generator)
        loss=-pit_score(model(x[idx]),y[idx]).values.mean()
        optimizer.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        optimizer.step()
        if step==1 or step%25==0:
            validation,_=evaluate(model,*sets["validation"])
            record={"step":step,"batch_negative_si_snr":float(loss.detach()),
                    "validation_si_sdr":validation["mean_si_sdr"],
                    "validation_si_sdri":validation["mean_si_sdri"]}
            history.append(record)
            print("TASNET",json.dumps(record),flush=True)
    elapsed=time.perf_counter()-started
    torch.save(model.state_dict(),OUT/"tiny-tasnet.pt")
    results={};predictions={}
    for name,xy in sets.items():
        results[name],predictions[name]=evaluate(model,*xy)
    np.savez(OUT/"synthetic-estimates.npz",**predictions)
    dump(OUT/"training-trace.json",history)
    fig,ax=plt.subplots(1,2,figsize=(11,4.3))
    ax[0].plot([r["step"] for r in history],[r["validation_si_sdr"] for r in history],
                color=COLORS[0],label="Validation SI-SDR")
    ax[0].scatter([0],[before["mean_si_sdr"]],color=COLORS[1],label="Before training")
    ax[0].set(xlabel="Update",ylabel="dB",title="600 predetermined updates")
    ax[0].legend();ax[0].grid(alpha=.2)
    names=list(results)
    ax[1].bar(names,[results[n]["mean_si_sdri"] for n in names],color=COLORS)
    ax[1].axhline(0,color="#555",lw=.8)
    ax[1].set(ylabel="Mean SI-SDR improvement (dB)",title="New mixtures and shifted frequencies")
    fig.tight_layout();savefig("06-tasnet-training-and-splits",fig)
    # First test example is fixed in advance.
    first_x=arrays["test_mixture"][0];first_s=arrays["test_sources"][0]
    first_e=predictions["test"][0]
    perm=results["test"]["rows"][0]["reference_for_output"]
    ordered=first_e[np.argsort(perm)]
    audio_values={"synthetic-mixture.wav":first_x,"synthetic-reference-1.wav":first_s[0],
                  "synthetic-reference-2.wav":first_s[1],"synthetic-output-1.wav":ordered[0],
                  "synthetic-output-2.wav":ordered[1]}
    gain=.92/max(np.max(np.abs(v)) for v in audio_values.values())
    audio=[write_wav(n,v,4000,gain) for n,v in audio_values.items()]
    fig,ax=plt.subplots(3,1,figsize=(11,6.2),sharex=True)
    times=np.arange(512)/4000
    ax[0].plot(times,first_x[:512],color="#555",lw=1);ax[0].set_title("Test example 0: mixture")
    for i in range(2):
        scale=float(np.dot(ordered[i],first_s[i])/np.dot(ordered[i],ordered[i]))
        ax[i+1].plot(times,first_s[i,:512],label=f"Reference {i+1}",color=COLORS[i])
        ax[i+1].plot(times,ordered[i,:512]*scale,label="Output, least-squares display gain",
                      color="#333",lw=.8,alpha=.7)
        ax[i+1].legend(loc="upper right",fontsize=9)
    ax[-1].set_xlabel("Seconds");fig.tight_layout();savefig("07-trained-waveforms",fig)
    fig,ax=plt.subplots(4,4,figsize=(11,7),sharex=True,sharey=True)
    bases=model.encoder.weight.detach().numpy()[:,0]
    for i,a in enumerate(ax.flat):
        a.plot(np.arange(16)/4000*1000,bases[i],color=COLORS[i%4])
        a.set_title(f"Encoder basis {i}",fontsize=10)
        if i>=12:a.set_xlabel("ms")
    fig.tight_layout();savefig("08-learned-encoder-bases",fig)
    shift_rows=[]
    for cut in range(33):
        score,_=evaluate(model,torch.from_numpy(first_x[cut:]).unsqueeze(0),
                          torch.from_numpy(first_s[:,cut:]).unsqueeze(0))
        shift_rows.append({"cut_samples":cut,"si_sdr":score["mean_si_sdr"],
                           "baseline":score["mean_baseline"],"si_sdri":score["mean_si_sdri"]})
    fig,ax=plt.subplots(figsize=(10,4))
    ax.plot([r["cut_samples"] for r in shift_rows],[r["si_sdri"] for r in shift_rows],
            marker="o",ms=3,color=COLORS[0])
    for k in range(0,33,8):ax.axvline(k,color="#bbb",ls="--",lw=.8)
    ax.set(xlabel="Samples removed from the start",ylabel="SI-SDR improvement (dB)",
            title="Same trained model; 8-sample encoder stride")
    ax.grid(alpha=.2);savefig("09-starting-point-sensitivity",fig)
    model.eval()
    with torch.no_grad():
        output,encoded,masks=model(torch.from_numpy(first_x).unsqueeze(0),True)
        reconstructed=model.decoder(encoded)[0,0].numpy()
    diagnostic={"mask_sum_min":float(masks.sum(1).min()),
                "mask_sum_max":float(masks.sum(1).max()),
                "encoder_decoder_mixture_relative_l2":
                    float(np.linalg.norm(reconstructed-first_x)/np.linalg.norm(first_x)),
                "sum_outputs_mixture_relative_l2":
                    float(np.linalg.norm(output.numpy()[0].sum(0)-first_x)/np.linalg.norm(first_x))}
    return {"configuration":{"sr":4000,"samples":2048,"N":32,"L":16,"stride":8,"B":16,
                              "H":32,"P":3,"X":LAB_X,"R":2,"sources":2,"normalization":"gLN",
                              "encoder":"linear","mask":"sigmoid","updates":600,"batch":24,
                              "learning_rate":.001,"optimizer":"Adam","epsilon":EPS,
                              "model_seed":2031,"batch_seed":3105,"checkpoint":"last update"},
            "split_seeds":{"train":3101,"validation":3102,"test":3103,"ood":3104},
            "id_f0_bands":[[90,170],[270,410]],"ood_f0_bands":[[230,300],[320,410]],
            "parameters":sum(p.numel() for p in model.parameters()),
            "validation_before":before,"training_seconds":elapsed,"trace":history,
            "splits":results,"example_index":0,"audio":audio,
            "starting_cuts":shift_rows,"diagnostic":diagnostic}

def receptive_field_lab():
    rows=[]
    for name,sr,L,stride,X,R in [("Paper",8000,16,8,8,3),("This lab",4000,16,8,LAB_X,2)]:
        rf=1+2*R*(2**X-1);span=L+(rf-1)*stride
        rows.append({"name":name,"sample_rate":sr,"kernel":3,"blocks_per_repeat":X,
                     "repeats":R,"latent_positions":rf,"raw_samples":span,
                     "seconds":span/sr,"nominal_convolution_only":True})
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    ds=np.array([1,2,4])
    for level,d in enumerate(ds):
        ax[0].scatter([-d,0,d],[level]*3,s=70,color=COLORS[level])
        ax[0].text(4.5,level,f"d = {d}")
    ax[0].set(xlim=(-5,6),ylim=(-.6,2.6),yticks=range(3),yticklabels=["Block 1","Block 2","Block 3"],
              xlabel="Offset in latent positions",title="Three taps with growing dilation")
    ax[1].bar(["Paper TCN","Lab TCN"],[r["seconds"] for r in rows],color=COLORS[:2])
    ax[1].set(ylabel="Seconds",title="Nominal convolution receptive field")
    for i,r in enumerate(rows):ax[1].text(i,r["seconds"]+.03,f'{r["raw_samples"]} samples',ha="center")
    ax[1].set_ylim(0,1.8)
    fig.tight_layout();savefig("10-receptive-field",fig)
    return {"rows":rows,"depthwise_example":{"input_channels":512,"output_channels":128,
            "kernel":3,"ordinary_parameters":512*128*3,
            "depthwise_plus_pointwise_parameters":512*3+512*128},
            "gln_context":"Global normalization uses all time positions in an utterance."}

def run():
    started=time.perf_counter()
    for p in [OUT,FIG,AUDIO]:p.mkdir(parents=True,exist_ok=True)
    FIGURES.clear();torch.set_num_threads(4)
    result={"lesson_id":"speech-separation-2020","created":"2026-11-14",
            "torch":torch.__version__,"numpy":np.__version__,
            "metric":metric_lab(),"phase":phase_lab(),"real_masks":real_masks(),
            "pit":pit_lab(),"deep_clustering":deep_clustering_lab(),
            "receptive_field":receptive_field_lab()}
    dump(OUT/"analytic-results.json",result)
    print("Analytic experiments complete",flush=True)
    result["tasnet"]=tasnet_lab()
    result["figures"]=FIGURES.copy()
    result["elapsed_seconds"]=time.perf_counter()-started
    dump(OUT/"results.json",result)
    print(json.dumps({"elapsed_seconds":result["elapsed_seconds"],"figures":len(FIGURES),
                      "audio":len(result["real_masks"]["audio"])+len(result["tasnet"]["audio"]),
                      "test":result["tasnet"]["splits"]["test"]["mean_si_sdri"],
                      "ood":result["tasnet"]["splits"]["ood"]["mean_si_sdri"]}),flush=True)
    return result

if __name__=="__main__":
    run()
