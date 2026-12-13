"""DLHLP 2020 Vocoder: executable worked examples and notebook."""
from pathlib import Path
import os, io, json, base64, contextlib, textwrap, time, platform

CELLS = [
("建立實驗環境", r'''
from pathlib import Path
import json, math, time, wave
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib
import matplotlib.pyplot as plt
ROOT=Path.cwd()
if not (ROOT/"content").exists() and (ROOT.parent/"content").exists():
    ROOT=ROOT.parent
OUT=ROOT/"experiments/output/vocoder-2020"
FIG=ROOT/"assets/figures/vocoder-2020"
AUDIO=ROOT/"assets/audio/vocoder-2020"
for p in [OUT,FIG,AUDIO]: p.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(1)
torch.manual_seed(20200422)
rng=np.random.default_rng(20200422)
PLOTS=[]
RESULTS={"seed":20200422,"python":__import__("platform").python_version(),
         "torch":torch.__version__,"numpy":np.__version__,
         "source":"DLHLP 2020 Vocoder, 6g2aPc0ol2Y; worked examples authored for this lesson"}
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,
                     "figure.facecolor":"#fcfbf7","axes.facecolor":"#fcfbf7",
                     "axes.grid":True,"grid.alpha":.2})
def save_plot(fig,name):
    path=FIG/name
    fig.savefig(path,dpi=145,bbox_inches="tight")
    PLOTS.append(path)
    if "agg" not in matplotlib.get_backend().lower(): plt.show()
    plt.close(fig)
def save_audio(name,signal,sr):
    path=AUDIO/name
    pcm=np.round(np.clip(np.asarray(signal),-1,1)*32767).astype("<i2")
    with wave.open(str(path),"wb") as w:
        w.setnchannels(1);w.setsampwidth(2);w.setframerate(sr);w.writeframes(pcm.tobytes())
    return path.relative_to(ROOT).as_posix()
print(json.dumps({k:RESULTS[k] for k in ["seed","python","torch","numpy"]},indent=2))
'''),
("同一份 STFT 振幅，換相位會得到什麼", r'''
sr=8000
t=np.arange(int(1.2*sr))/sr
envelope=np.sin(np.pi*np.clip(t/.4,0,1))**2
envelope+=.75*np.sin(np.pi*np.clip((t-.4)/.4,0,1))**2
envelope+=.55*np.sin(np.pi*np.clip((t-.8)/.4,0,1))**2
phase=2*np.pi*(150*t+25*t*t)
original=.55*envelope*(np.sin(phase)+.35*np.sin(2*phase)+.15*np.sin(3*phase))
original=torch.tensor(original,dtype=torch.float32)
win=torch.hann_window(512)
def stft(x): return torch.stft(x,n_fft=512,hop_length=128,window=win,return_complex=True)
def istft(z): return torch.istft(z,n_fft=512,hop_length=128,window=win,length=len(original))
spec=stft(original);magnitude=spec.abs()
random_phase=torch.tensor(rng.uniform(-np.pi,np.pi,size=tuple(spec.shape)),dtype=torch.float32)
zero=istft(torch.complex(magnitude,torch.zeros_like(magnitude)))
random=istft(magnitude*torch.exp(1j*random_phase))
candidate=magnitude*torch.exp(1j*random_phase)
gl_trace=[]
for iteration in range(33):
    wave_now=istft(candidate)
    estimated=stft(wave_now)
    error=float(torch.linalg.vector_norm(estimated.abs()-magnitude)/torch.linalg.vector_norm(magnitude))
    gl_trace.append({"iteration":iteration,"relative_magnitude_error":error})
    if iteration<32:
        candidate=magnitude*torch.exp(1j*torch.angle(estimated))
gl=wave_now
phase_signals={"original":original,"zero-phase":zero,"random-phase":random,"griffin-lim-32":gl}
phase_results={}
for name,y in phase_signals.items():
    phase_results[name]={"path":save_audio("phase-"+name+".wav",y.numpy(),sr),
                        "rms":float(torch.sqrt(torch.mean(y*y))),
                        "relative_magnitude_error":float(torch.linalg.vector_norm(stft(y).abs()-magnitude)/torch.linalg.vector_norm(magnitude)),
                        "waveform_mse":float(torch.mean((y-original)**2))}
RESULTS["phase"]={"sample_rate":sr,"duration_seconds":len(original)/sr,"n_fft":512,
                  "hop_length":128,"iterations":gl_trace,"signals":phase_results,
                  "audio_scaling":"All four files use the same PCM scale; no per-file normalization."}
fig,axes=plt.subplots(3,1,figsize=(9.2,8.1),layout="constrained")
for name,color in [("original","#1d746c"),("zero-phase","#b6593d"),("random-phase","#7076a8")]:
    axes[0].plot(t[800:1120]*1000,phase_signals[name].numpy()[800:1120],label=name,color=color,lw=1)
axes[0].set(title="Equal target STFT magnitudes, different waveforms",xlabel="Time (ms)",ylabel="Amplitude")
axes[0].legend(ncol=3)
axes[1].imshow(torch.log10(magnitude+1e-4).numpy(),origin="lower",aspect="auto",
               extent=[0,len(original)/sr,0,sr/2],cmap="magma")
axes[1].set(title="Target STFT magnitude",xlabel="Time (s)",ylabel="Frequency (Hz)",ylim=(0,1400))
axes[2].plot([r["iteration"] for r in gl_trace],[r["relative_magnitude_error"] for r in gl_trace],color="#1d746c")
axes[2].set(title="Griffin-Lim: enforce magnitude, then STFT consistency",xlabel="Iteration",ylabel="Relative magnitude error")
save_plot(fig,"01-phase-reconstruction.png")
print(json.dumps(phase_results,indent=2))
print("Griffin-Lim first and last:",gl_trace[0],gl_trace[-1])
'''),
("把 16-bit 振幅壓成 256 類", r'''
def mu_encode(x,mu=255):
    y=np.sign(x)*np.log1p(mu*np.abs(x))/np.log1p(mu)
    return np.floor((y+1)*mu/2+.5).astype(np.int64).clip(0,mu)
def mu_decode(q,mu=255):
    y=2*np.asarray(q,dtype=np.float64)/mu-1
    return np.sign(y)*np.expm1(np.abs(y)*np.log1p(mu))/mu
def linear_encode(x): return np.floor((np.asarray(x)+1)*255/2+.5).astype(np.int64).clip(0,255)
def linear_decode(q): return 2*np.asarray(q,dtype=np.float64)/255-1
points=np.array([-1,-.5,-.1,-.01,0,.01,.1,.5,1.])
rows=[{"x":float(x),"mu_code":int(q),"mu_reconstruction":float(y)}
      for x,q,y in zip(points,mu_encode(points),mu_decode(mu_encode(points)))]
errors={}
for name,lo,hi in [("quiet",-.05,.05),("positive_loud",.5,1.)]:
    xx=np.linspace(lo,hi,20001)
    errors[name]={"range":[lo,hi],"linear_mse":float(np.mean((linear_decode(linear_encode(xx))-xx)**2)),
                  "mu_law_mse":float(np.mean((mu_decode(mu_encode(xx))-xx)**2))}
RESULTS["quantization"]={"points":rows,"errors":errors,"classes":256,"mu":255}
fig,axes=plt.subplots(1,2,figsize=(10,4.4),layout="constrained")
xx=np.linspace(-1,1,2001)
axes[0].plot(xx,np.sign(xx)*np.log1p(255*np.abs(xx))/np.log(256),color="#1d746c",label="mu-law")
axes[0].plot(xx,xx,color="#a2a8a2",ls="--",label="linear")
axes[0].set(title="Allocate more levels near zero",xlabel="Waveform amplitude",ylabel="Companded value")
axes[0].legend()
xx=np.linspace(-.035,.035,1001)
axes[1].plot(xx,linear_decode(linear_encode(xx)),color="#b6593d",label="linear 8-bit",lw=1.3)
axes[1].plot(xx,mu_decode(mu_encode(xx)),color="#1d746c",label="mu-law 8-bit",lw=1.3)
axes[1].set(title="Reconstruction around quiet samples",xlabel="Original amplitude",ylabel="Decoded amplitude")
axes[1].legend()
save_plot(fig,"02-mu-law.png")
print(json.dumps(RESULTS["quantization"],indent=2))
'''),
("一個 waveform sample 的交叉熵", r'''
logits=torch.tensor([0.,1.,2.],dtype=torch.float64,requires_grad=True)
target=torch.tensor([1])
loss=F.cross_entropy(logits.unsqueeze(0),target)
loss.backward()
RESULTS["categorical_loss"]={"logits":logits.detach().tolist(),"probabilities":logits.detach().softmax(0).tolist(),
                             "target":1,"loss":float(loss.detach()),"gradient":logits.grad.tolist()}
print(json.dumps(RESULTS["categorical_loss"],indent=2))
'''),
("四層 causal convolution 的感受野", r'''
def influence(dilations,n=32):
    x=torch.zeros(1,1,n,dtype=torch.float64,requires_grad=True)
    y=x
    for dilation in dilations:
        y=F.conv1d(F.pad(y,(dilation,0)),torch.ones(1,1,2,dtype=torch.float64),dilation=dilation)
    y[0,0,-1].backward()
    return np.flatnonzero(x.grad.numpy().ravel()).tolist()
rf={}
for name,ds in [("plain",[1,1,1,1]),("dilated",[1,2,4,8])]:
    ids=influence(ds)
    rf[name]={"dilations":ds,"input_indices":ids,"count":len(ids),"formula":1+sum(ds)}
RESULTS["receptive_field"]=rf
fig,axes=plt.subplots(2,1,figsize=(9.6,4.7),layout="constrained")
for ax,(name,r) in zip(axes,rf.items()):
    colors=["#1d746c" if j in r["input_indices"] else "#d7dcd6" for j in range(32)]
    ax.scatter(range(32),np.zeros(32),s=130,c=colors)
    ax.set(title=f'{name}: {r["count"]} input samples influence the last output',yticks=[],xticks=range(0,32,4),
           xlabel="Input sample index",ylim=(-.4,.4))
save_plot(fig,"03-causal-receptive-field.png")
print(json.dumps(rf,indent=2))
'''),
("建立 32 類、四層的小型條件 WaveNet", r'''
class GatedBlock(nn.Module):
    def __init__(self,width,dilation):
        super().__init__()
        self.dilation=dilation
        self.filter_gate=nn.Conv1d(width,2*width,2,dilation=dilation)
        self.condition=nn.Embedding(2,2*width)
        self.residual=nn.Conv1d(width,width,1)
        self.skip=nn.Conv1d(width,width,1)
    def forward(self,x,condition):
        fg=self.filter_gate(F.pad(x,(self.dilation,0)))+self.condition(condition).unsqueeze(-1)
        a,b=fg.chunk(2,dim=1)
        z=torch.tanh(a)*torch.sigmoid(b)
        return x+self.residual(z),self.skip(z)
class TinyWaveNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Embedding(32,16)
        self.blocks=nn.ModuleList([GatedBlock(16,d) for d in [1,2,4,8]])
        self.output=nn.Sequential(nn.ReLU(),nn.Conv1d(16,16,1),nn.ReLU(),nn.Conv1d(16,32,1))
    def forward(self,codes,condition):
        h=self.input(codes).transpose(1,2)
        skip=0
        for block in self.blocks:
            h,s=block(h,condition);skip=skip+s
        return self.output(skip)
def make_batch(batch,length,generator):
    condition=generator.integers(0,2,size=batch)
    freq=np.where(condition==0,200.,400.)
    angle=generator.uniform(0,2*np.pi,size=batch)
    tt=np.arange(length+1)/8000
    phases=2*np.pi*freq[:,None]*tt+angle[:,None]
    signal=.65*np.sin(phases)+.1*np.sin(2*phases)
    codes=torch.tensor(mu_encode(signal,31),dtype=torch.long)
    return codes[:,:-1],codes[:,1:],torch.tensor(condition,dtype=torch.long)
model=TinyWaveNet()
train_rng=np.random.default_rng(20200422)
validation=make_batch(64,128,np.random.default_rng(77))
parameter_count=sum(p.numel() for p in model.parameters())
RESULTS["tiny_model"]={"classes":32,"mu":31,"channels":16,"dilations":[1,2,4,8],
                       "receptive_field":16,"parameters":parameter_count,"sample_rate":8000,
                       "frequencies":[200,400],"training_examples":"Synthetic harmonic tones with random phases"}
print(model)
print("Parameters:",parameter_count)
'''),
("實際訓練，並查看沒有參與更新的音段", r'''
optimizer=torch.optim.Adam(model.parameters(),lr=.003)
history=[]
started=time.perf_counter()
with torch.no_grad():
    initial_loss=float(F.cross_entropy(model(validation[0],validation[2]),validation[1]))
for step in range(601):
    if step:
        inputs,targets,conditions=make_batch(32,96,train_rng)
        optimizer.zero_grad()
        prediction=model(inputs,conditions)
        loss=F.cross_entropy(prediction[:,:,15:],targets[:,15:])
        loss.backward();optimizer.step()
    if step%25==0:
        with torch.no_grad():
            pred=model(validation[0],validation[2])[:,:,15:]
            truth=validation[1][:,15:]
            vloss=float(F.cross_entropy(pred,truth))
            accuracy=float((pred.argmax(1)==truth).float().mean())
        history.append({"step":step,"validation_cross_entropy":vloss,"accuracy":accuracy})
RESULTS["tiny_model"].update(history=history,initial_full_loss=initial_loss,
                             training_seconds=time.perf_counter()-started,
                             updates=600,batch_size=32,sequence_length=96,
                             training_loss_positions="15..95; full 16-sample context")
torch.save(model.state_dict(),OUT/"tiny-wavenet.pt")
print(json.dumps({"first":history[0],"last":history[-1],"seconds":RESULTS["tiny_model"]["training_seconds"]},indent=2))
'''),
("讓輸出回到輸入，真的生成一段聲音", r'''
rollouts={}
model.eval()
with torch.no_grad():
    for condition in [0,1]:
        freq=RESULTS["tiny_model"]["frequencies"][condition]
        tt=np.arange(2080)/8000
        truth=.65*np.sin(2*np.pi*freq*tt)+.1*np.sin(4*np.pi*freq*tt)
        q=mu_encode(truth,31)
        generated=list(q[:32])
        torch.manual_seed(20200422+condition)
        started=time.perf_counter()
        for step in range(2048):
            ctx=torch.tensor([generated[-16:]],dtype=torch.long)
            logits=model(ctx,torch.tensor([condition]))[0,:,-1]
            next_code=int(torch.multinomial(torch.softmax(logits/.8,dim=0),1))
            generated.append(next_code)
        elapsed=time.perf_counter()-started
        wave_generated=mu_decode(np.array(generated),31)
        spectrum=np.abs(np.fft.rfft(wave_generated[32:]*np.hanning(2048)))
        frequencies=np.fft.rfftfreq(2048,1/8000)
        peak=float(frequencies[1+np.argmax(spectrum[1:])])
        rollouts[str(condition)]={"condition":condition,"target_hz":freq,"dominant_hz":peak,
                                  "generated_samples":2048,"seconds":elapsed,
                                  "path":save_audio(f"tiny-condition-{condition}.wav",wave_generated,8000),
                                  "truth":truth.tolist(),"waveform":wave_generated.tolist()}
RESULTS["tiny_model"]["rollouts"]=rollouts
fig,axes=plt.subplots(3,1,figsize=(9.8,8.0),layout="constrained")
axes[0].plot([h["step"] for h in history],[h["validation_cross_entropy"] for h in history],color="#1d746c")
axes[0].set(title="Tiny conditional WaveNet: held-out next-sample loss",xlabel="Update",ylabel="Cross entropy")
for ax,(name,r) in zip(axes[1:],rollouts.items()):
    ms=np.arange(320)/8000*1000
    ax.plot(ms,r["truth"][:320],color="#a8aaa5",lw=1.5,label="target tone")
    ax.plot(ms,r["waveform"][:320],color="#1d746c",lw=1,label="sampled rollout")
    ax.axvline(32/8000*1000,color="#b6593d",ls="--",label="prefix ends")
    ax.set(title=f'Condition {name}: {r["target_hz"]} Hz; dominant output bin {r["dominant_hz"]:.2f} Hz',
           xlabel="Time (ms)",ylabel="Amplitude")
    ax.legend(ncol=3)
save_plot(fig,"04-tiny-wavenet-training.png")
print(json.dumps({k:{x:v[x] for x in ["target_hz","dominant_hz","generated_samples","seconds","path"]} for k,v in rollouts.items()},indent=2))
'''),
("FFTNet 的 8→4→2→1", r'''
stage=np.arange(1,9,dtype=np.float64)
stages=[stage.tolist()]
while len(stage)>1:
    n=len(stage)//2
    z=.5*stage[:n]+.5*stage[n:]
    stage=np.maximum(0,np.maximum(0,z))
    stages.append(stage.tolist())
RESULTS["fftnet_halving"]={"input":stages[0],"stages":stages,
                          "left_weight":.5,"right_weight":.5,"second_1x1_weight":1.}
print(json.dumps(RESULTS["fftnet_halving"],indent=2))
'''),
("FFTNet 的 conditional sampling：有聲段與無聲段的取樣", r'''
p=np.array([.1,.2,.7])
sharp=p**2/(p**2).sum()
unvoiced=np.array([.25,.5,.25]);values=np.array([-1.,0.,1.])
samples=rng.choice(values,size=10000,p=unvoiced)
RESULTS["sampling"]={"original_probabilities":p.tolist(),"doubled_logits_probabilities":sharp.tolist(),
                     "unvoiced_probabilities":unvoiced.tolist(),"unvoiced_values":values.tolist(),
                     "argmax_variance":0.,"theoretical_sampling_variance":float((unvoiced*values**2).sum()),
                     "empirical_sampling_variance":float(samples.var())}
fig,axes=plt.subplots(1,2,figsize=(10,4.3),layout="constrained")
xx=np.arange(3)
axes[0].bar(xx-.18,p,.35,label="original logits",color="#a7b7b0")
axes[0].bar(xx+.18,sharp,.35,label="logits x 2",color="#1d746c")
axes[0].set(title="Voiced frames: sharpen, then sample",xticks=xx,xticklabels=["bin 0","bin 1","bin 2"],ylabel="Probability",ylim=(0,1))
axes[0].legend()
axes[1].step(np.arange(80),samples[:80],where="mid",label="sample",color="#1d746c")
axes[1].plot(np.arange(80),np.zeros(80),label="argmax",color="#b6593d",lw=2)
axes[1].set(title="Unvoiced noise needs a spread of values",xlabel="Sample",ylabel="Value")
axes[1].legend()
save_plot(fig,"05-conditional-sampling.png")
print(json.dumps(RESULTS["sampling"],indent=2))
'''),
("加雜訊的位置是歷史輸入，訓練目標維持乾淨", r'''
clean=np.array([-.4,-.1,.3,.6,.2])
perturb=np.array([.02,-.03,.01,-.02])
noisy_input=clean[:-1]+perturb
target=clean[1:].copy()
RESULTS["noise_injection"]={"clean_previous_samples":clean[:-1].tolist(),
                            "noise":perturb.tolist(),"noisy_input":noisy_input.tolist(),
                            "clean_next_sample_target":target.tolist()}
print(json.dumps(RESULTS["noise_injection"],indent=2))
'''),
("WaveRNN 的 coarse、fine 與條件機率", r'''
signed=np.array([-32768,-1000,0,1000,32767],dtype=np.int64)
u=signed+32768
coarse=u//256;fine=u%256
packed=256*coarse+fine-32768
byte_rows=[{"signed":int(s),"unsigned":int(n),"coarse":int(c),"fine":int(f),"reconstructed":int(r)}
           for s,n,c,f,r in zip(signed,u,coarse,fine,packed)]
pc=np.array([.6,.4]);pf_given_c=np.array([[.9,.1],[.2,.8]])
joint=pc[:,None]*pf_given_c
marginal=joint.sum(axis=0)
independent=pc[:,None]*marginal
RESULTS["dual_softmax"]={"bytes":byte_rows,"coarse_probabilities":pc.tolist(),
                         "fine_given_coarse":pf_given_c.tolist(),"joint":joint.tolist(),
                         "incorrect_independent_joint":independent.tolist(),
                         "total_variation":float(.5*np.abs(joint-independent).sum()),
                         "large_output_classes":65536,"dual_outputs":512,"representable_pairs":65536}
fig,axes=plt.subplots(1,2,figsize=(9,4.2),layout="constrained")
for ax,mat,title in zip(axes,[joint,independent],["P(coarse) P(fine | coarse)","P(coarse) P(fine): lost dependence"]):
    ax.imshow(mat,cmap="YlGnBu",vmin=0,vmax=.6)
    for i in range(2):
        for j in range(2):ax.text(j,i,f"{mat[i,j]:.3f}",ha="center",va="center",color="white" if mat[i,j]>.3 else "#172f3a",fontsize=15)
    ax.set(title=title,xticks=[0,1],yticks=[0,1],xlabel="Fine",ylabel="Coarse")
save_plot(fig,"06-dual-softmax.png")
print(json.dumps(RESULTS["dual_softmax"],indent=2))
'''),
("Subscale 與 squeeze 的索引到底怎麼排", r'''
original_indices=np.arange(1,17)
subscale=original_indices.reshape(-1,4).T
squeeze=original_indices.reshape(-1,8).T
RESULTS["reshape"]={"original":original_indices.tolist(),"subscale_B4":subscale.tolist(),
                    "waveglow_8_channels":squeeze.tolist(),"waveglow_split_a":squeeze[:4].tolist(),
                    "waveglow_split_b":squeeze[4:].tolist()}
fig,axes=plt.subplots(1,2,figsize=(10,5.5),layout="constrained")
for ax,arr,title in zip(axes,[subscale,squeeze],["Subscale: four interleaved sequences","WaveGlow: adjacent groups of eight"]):
    ax.imshow(arr,cmap="YlGnBu",vmin=1,vmax=16,aspect="auto")
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(j,i,str(arr[i,j]),ha="center",va="center",fontsize=13,color="white" if arr[i,j]>10 else "#17303b")
    ax.set(title=title,xticks=range(arr.shape[1]),yticks=range(arr.shape[0]),xlabel="Step / group",ylabel="Sequence / channel")
axes[1].axhline(3.5,color="#c65d40",lw=2)
save_plot(fig,"07-subscale-and-squeeze.png")
print(json.dumps(RESULTS["reshape"],indent=2))
'''),
("一個 affine coupling 的正向、反向與 log determinant", r'''
condition=.1
def coupling(x):
    a,b=x.unbind(-1)
    log_s=.25*a+condition
    shift=.5*a-.2
    return torch.stack([a,torch.exp(log_s)*b+shift],-1)
x=torch.tensor([1.,2.],dtype=torch.float64,requires_grad=True)
z=coupling(x)
jac=torch.autograd.functional.jacobian(coupling,x)
logdet=float(torch.linalg.slogdet(jac)[1])
a=z[0];log_s=.25*a+condition;shift=.5*a-.2
reconstructed=torch.stack([a,(z[1]-shift)/torch.exp(log_s)])
logp=-.5*float(z.detach().square().sum())-math.log(2*math.pi)+logdet
W=torch.tensor([[1.,1.],[1.,-1.]],dtype=torch.float64)
RESULTS["flow"]={"x":x.detach().tolist(),"condition":condition,"z":z.detach().tolist(),
                 "jacobian":jac.tolist(),"logdet":logdet,"analytic_logdet":float(log_s.detach()),
                 "inverse":reconstructed.detach().tolist(),"standard_normal_log_likelihood":logp,
                 "mixing_matrix":W.tolist(),"mixing_logabsdet":float(torch.linalg.slogdet(W)[1]),
                 "two_group_mixing_logabsdet":2*float(torch.linalg.slogdet(W)[1])}
latent=rng.normal(size=(1000,2))
wave_samples=np.column_stack([latent[:,0],(latent[:,1]-(.5*latent[:,0]-.2))/np.exp(.25*latent[:,0]+condition)])
fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout="constrained")
for ax,pts,title in zip(axes,[latent,wave_samples],["Sample z from a standard Gaussian","Invert one coupling to obtain x"]):
    ax.scatter(pts[:,0],pts[:,1],s=8,alpha=.35,color="#1d746c")
    ax.set(title=title,xlabel="Coordinate 1",ylabel="Coordinate 2")
save_plot(fig,"08-affine-flow.png")
print(json.dumps(RESULTS["flow"],indent=2))
'''),
("把 samples/second 換成 RTF", r'''
benchmarks=[
 {"name":"WaveGlow (2018 paper)","sample_rate":22050,"samples_per_second":520000,
  "conditions":"NVIDIA V100; approximately 10-second utterance; PyTorch implementation",
  "source":"https://arxiv.org/abs/1811.00002"},
 {"name":"WaveNet baseline (same paper)","sample_rate":22050,"samples_per_second":110,
  "conditions":"WaveGlow paper's compared public implementation",
  "source":"https://arxiv.org/abs/1811.00002"},
 {"name":"FFTNet (2018 paper)","sample_rate":16000,"samples_per_second":16000/.81,
  "conditions":"2.5 GHz Intel Core i7 laptop CPU; cached implementation",
  "source":"https://gfx.cs.princeton.edu/pubs/Jin_2018_FAR/fftnet-jin2018.pdf"},
 {"name":"WaveRNN-896 (2018 paper)","sample_rate":24000,"samples_per_second":96000,
  "conditions":"NVIDIA P100; custom persistent GPU kernel; batch size 1",
  "source":"https://arxiv.org/abs/1802.08435"}]
for row in benchmarks:
    row["rtf"]=row["sample_rate"]/row["samples_per_second"]
    row["realtime_multiple"]=1/row["rtf"]
RESULTS["speed"]={"paper_results":benchmarks,
                  "lecture_16k_example":{"waveglow_rtf":16000/520000,"wavenet_rtf":16000/110}}
print(json.dumps(RESULTS["speed"],indent=2))
'''),
("保存圖、音訊與結果", r'''
RESULTS["figures"]=[p.relative_to(ROOT).as_posix() for p in PLOTS]
(OUT/"results.json").write_text(json.dumps(RESULTS,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print("Figures:",len(PLOTS))
print("Audio examples:",len(phase_results)+len(rollouts))
print("Results:",(OUT/"results.json").relative_to(ROOT))
''')
]

def main():
    os.environ["MPLBACKEND"]="Agg"
    root=Path.cwd()
    ns={"__name__":"__lesson__"}
    notebook_cells=[{"cell_type":"markdown","metadata":{},"source":[
        "# Vocoder：從相位、離散樣本到可逆生成\n",
        "\n本練習使用合成音，逐步實算 STFT 相位、μ-law、causal convolution、WaveNet 訓練、FFTNet、WaveRNN 與 affine coupling。\n",
        "\n從專案根目錄執行 experiments/vocoder_2020.py，或在 notebooks 目錄依序執行各格。相位與小模型音訊會寫入 assets/audio/vocoder-2020。\n"]}]
    timings=[]
    for number,(title,source) in enumerate(CELLS,1):
        source=textwrap.dedent(source).strip()+"\n"
        notebook_cells.append({"cell_type":"markdown","metadata":{},"source":[f"## {number}. {title}\n"]})
        output=io.StringIO();before=len(ns.get("PLOTS",[]));started=time.perf_counter()
        with contextlib.redirect_stdout(output):
            exec(compile(source,f"<vocoder-2020-cell-{number}>","exec"),ns)
        outputs=[]
        if output.getvalue():
            outputs.append({"output_type":"stream","name":"stdout","text":output.getvalue().splitlines(keepends=True)})
        for path in ns.get("PLOTS",[])[before:]:
            outputs.append({"output_type":"display_data","metadata":{},
                            "data":{"image/png":base64.b64encode(path.read_bytes()).decode("ascii"),
                                    "text/plain":[path.name]}})
        notebook_cells.append({"cell_type":"code","metadata":{},"source":source.splitlines(keepends=True),
                               "execution_count":number,"outputs":outputs})
        timings.append({"cell":number,"title":title,"seconds":round(time.perf_counter()-started,4),"outputs":len(outputs),"errors":0})
    notebook={"cells":notebook_cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
                  "language_info":{"name":"python","version":platform.python_version()}},"nbformat":4,"nbformat_minor":4}
    destination=root/"notebooks/20261114-vocoder2020.ipynb"
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+"\n",encoding="utf-8")
    record={"status":"executed","notebook":destination.relative_to(root).as_posix(),
            "script":"experiments/vocoder_2020.py","code_cells":len(CELLS),"error_count":0,
            "plots":len(ns["PLOTS"]),"audio_files":6,"cells":timings}
    (root/"sources/notes/20261114-fifth-vocoder2020-execution.json").write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(record,ensure_ascii=False))
    result=ns["RESULTS"]
    print(json.dumps({"training":result["tiny_model"]["history"][-1],
                      "rollouts":{k:{"target_hz":v["target_hz"],"dominant_hz":v["dominant_hz"]} for k,v in result["tiny_model"]["rollouts"].items()},
                      "phase_error":result["phase"]["iterations"][-1],"flow":result["flow"]},ensure_ascii=False))
if __name__=="__main__":
    main()
