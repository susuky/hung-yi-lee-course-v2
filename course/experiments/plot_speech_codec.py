"""Render measurements and labelled timing examples after speech_codec_examples.py."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/speech-codec"
FIG=ROOT/"assets/experiments/speech-codec"
FIG.mkdir(parents=True,exist_ok=True)
result=json.loads((OUT/"results.json").read_text(encoding="utf-8"))
arrays=np.load(OUT/"arrays.npz")
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":150})
colors=["#152f43","#bb6b33","#368478","#435da5"]
def save(fig,name):
    fig.savefig(FIG/name,dpi=150,bbox_inches="tight");plt.close(fig);print(name,flush=True)
sr=result["model"]["sampling_rate"]
t=np.arange(len(arrays["source"]))/sr
fig,axes=plt.subplots(4,1,figsize=(11,6),sharex=True,sharey=True)
items=[("Source 24 kHz PCM",arrays["source"])]
for run in result["runs"]:
    label=str(run["bandwidth_kbps"]).replace(".","p")
    items.append((f"{run['bandwidth_kbps']:g} kbps, {run['codebook_layers']} codebooks",arrays["reconstruction_"+label]))
    codes=arrays["codes_"+label].astype(np.uint16)
    bit_rows=((codes.reshape(-1,1)>>np.arange(9,-1,-1,dtype=np.uint16))&1).astype(np.uint8)
    payload=np.packbits(bit_rows.reshape(-1),bitorder="big").tobytes()
    path=OUT/f"codes-{label}kbps-10bit.bin"
    path.write_bytes(payload)
    run["packed_payload_file"]=str(path.relative_to(ROOT)).replace(chr(92),"/")
    run["packed_payload_file_bytes"]=len(payload)
for i,(label,y) in enumerate(items):
    axes[i].plot(t[::4],y[::4],lw=.45,color=colors[i]);axes[i].set_ylabel("Amplitude");axes[i].set_title(label,loc="left",fontsize=11)
axes[-1].set_xlabel("Time from the start of the 6-second excerpt (s)")
axes[0].set_xlim(0,6);axes[0].set_ylim(-.55,.55)
fig.tight_layout();save(fig,"waveforms.png")
fig,ax=plt.subplots(figsize=(11,3.8))
window=(t>=2.0)&(t<=2.025)
for i,(label,y) in enumerate(items):
    ax.plot(t[window]*1000,y[window],label=label,color=colors[i],lw=1,alpha=.9)
ax.set(xlabel="Time from excerpt start (ms)",ylabel="Amplitude",title="Same 25 ms window: samples compared without shifting")
ax.legend(ncol=2,fontsize=9);fig.tight_layout();save(fig,"waveform-detail.png")
codes=arrays["codes_6p0"][0,0,:,:16]
fig,ax=plt.subplots(figsize=(12,4.6))
ax.set(xlim=(-.5,15.5),ylim=(7.5,-.5),xticks=range(16),yticks=range(8),xlabel="Time frame index (each step is 320 samples = 13.333 ms)",ylabel="Codebook layer")
for q in range(8):
    for frame in range(16):
        ax.add_patch(Rectangle((frame-.5,q-.5),1,1,facecolor=("#f1f6f8" if q%2==0 else "#e1eaf0"),edgecolor="white",linewidth=1.5))
        ax.text(frame,q,str(codes[q,frame]),ha="center",va="center",fontsize=9)
ax.set_title("Actual 6 kbps code IDs: first 16 of 450 time frames")
fig.tight_layout();save(fig,"code-indices.png")
fig,axes=plt.subplots(1,2,figsize=(9,3.8))
rate=[x["bandwidth_kbps"] for x in result["runs"]]
for ax,field,title,ylab in [(axes[0],"waveform_mse","Waveform squared error","MSE"),(axes[1],"waveform_snr_db","Waveform signal-to-error ratio","SNR (dB)")]:
    values=[x[field] for x in result["runs"]];ax.plot(rate,values,"o-",color="#368478");ax.set(xlabel="Nominal index payload rate (kbps)",ylabel=ylab,title=title,xticks=rate);ax.grid(alpha=.2)
    for x,y in zip(rate,values):ax.annotate(f"{y:.6f}" if field=="waveform_mse" else f"{y:.3f}",(x,y),xytext=(0,9),textcoords="offset points",ha="center",fontsize=9)
fig.suptitle("Measured on the same 6-second excerpt",fontsize=12);fig.tight_layout();save(fig,"rate-error.png")
toy=result["teaching_examples"]
fig,axes=plt.subplots(2,1,figsize=(12,3.2),sharex=True)
palette=["#bfe0d6","#adc5e1","#ead5a5"]
for ax,key,title in [(axes[0],"layerwise","Layer first: complete frame 1 after 9 code steps"),(axes[1],"interleaved","Time first: complete frame 1 after 3 code steps")]:
    for i,cell in enumerate(toy["ordering"][key]):
        ax.add_patch(Rectangle((i,0),.95,.85,facecolor=palette[cell["layer"]],edgecolor="white"))
        ax.text(i+.475,.425,f"t{cell['time']+1}\nq{cell['layer']+1}",ha="center",va="center",fontsize=10)
    ax.set(xlim=(0,12),ylim=(0,1),yticks=[],title=title);ax.set_frame_on(False)
axes[-1].set_xticks(np.arange(12)+.475,range(1,13));axes[-1].set_xlabel("Authored example: one code step costs 10 ms; 3 layers required per frame")
fig.tight_layout();save(fig,"generation-order.png")
fig,ax=plt.subplots(figsize=(11,4))
for i,item in enumerate(toy["buffer_examples"]):
    compute=item["next_audio_compute_seconds"];reason=item["reasoning_seconds"];overhead=item["scheduling_seconds"]
    ax.barh(i,reason,left=0,height=.55,color="#bfe0d6")
    ax.barh(i,compute,left=reason,height=.55,color="#adc5e1")
    ax.barh(i,overhead,left=reason+compute,height=.55,color="#ead5a5")
    if reason>0:ax.text(reason/2,i,f"reasoning {reason:.1f}s",ha="center",va="center",fontsize=9)
    ax.text(reason+compute/2,i,f"next audio {compute:.1f}s",ha="center",va="center",fontsize=9)
    if item["stall_without_reasoning_seconds"]>0:ax.text(2.31,i,"0.3s stall",ha="left",va="center",fontsize=9)
ax.axvline(2,color="#b44e45",linestyle="--",label="Current 2-second audio finishes")
ax.set(xlim=(0,2.7),yticks=[0,1,2],yticklabels=["Fast compute","Slower compute","Buffer underrun"],xlabel="Elapsed wall-clock time (s)",title="Authored scheduling example: 0.1s reserved for scheduling")
ax.invert_yaxis();ax.legend(loc="lower right",fontsize=9);fig.tight_layout();save(fig,"buffer-budget.png")
fig,ax=plt.subplots(figsize=(11,3.4))
start=0.
palette=["#bfe0d6","#adc5e1","#ead5a5","#d6c2db"]
for i,(token,duration,frames) in enumerate(zip(toy["variable_alignment"]["text_tokens"],toy["variable_alignment"]["durations_seconds"],toy["variable_alignment"]["frames_per_text"])):
    ax.add_patch(Rectangle((start,.9),duration,.55,facecolor=palette[i],edgecolor="white"))
    ax.text(start+duration/2,1.175,f"{token}\n{duration:.2f}s",ha="center",va="center")
    for j in range(frames):ax.add_patch(Rectangle((start+j*.02,.1),.02,.48,facecolor=palette[i],edgecolor="white",linewidth=.45))
    start+=duration
ax.set(xlim=(0,1.4),ylim=(0,1.65),yticks=[.35,1.175],yticklabels=["50 Hz frames","Text tokens"],xticks=np.arange(0,1.401,.2),xlabel="Time (s)",title="Authored alignment: 4 text tokens span 8, 27, 10 and 25 audio frames")
fig.tight_layout();save(fig,"variable-alignment.png")
result["packed_payload_note"]="Teaching fixed-width bit packing of actual model indices, in array order (chunk,batch,codebook,time), 10 bits per ID, most significant bit first. Shape metadata is supplied in results.json. These .bin files are not the official EnCodec file container."
result["figures"]=[str(x.relative_to(ROOT)).replace(chr(92),"/") for x in sorted(FIG.glob("*.png"))]
(OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
print("Packed actual indices and saved seven figures.",flush=True)
