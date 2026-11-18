"""Draw only saved ML2023 HW6 CPU results; never trains a model."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/morning-diffusionhw2023"
FIG=ROOT/"assets/experiments/morning-diffusionhw2023"
FIG.mkdir(parents=True,exist_ok=True)
R=json.loads((OUT/"results.json").read_text(encoding="utf-8"))
A=np.load(OUT/"arrays.npz")
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False})
files=[]

def save(fig,name):
    path=FIG/(name+".png")
    fig.savefig(path,dpi=150,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    with Image.open(path) as im:
        files.append(dict(path=path.relative_to(ROOT).as_posix(),width=im.width,height=im.height))

def rgb(a):
    return np.clip(np.moveaxis(a,0,-1),0,1)

def grid(images,rows=5,cols=5):
    c,h,w=images.shape[1:]
    im=np.ones((rows*(h+1)+1,cols*(w+1)+1,3),dtype=np.float32)
    for i,a in enumerate(images[:rows*cols]):
        y=1+(i//cols)*(h+1);x=1+(i%cols)*(w+1)
        im[y:y+h,x:x+w]=rgb(a)
    return im

# The exact eight downloaded course preview rows, with their actual 96x96 dimensions.
fig,axs=plt.subplots(2,4,figsize=(8,4.6))
for i,ax in enumerate(axs.flat):
    path=ROOT/f"sources/data/morning-diffusionhw2023/course-preview/row-{i:03d}.jpg"
    with Image.open(path) as im:ax.imshow(im,interpolation="nearest")
    ax.set_title(f"Dataset row {i}: 96 x 96",fontsize=10);ax.axis("off")
fig.suptitle("Course data: eight public Crypko preview rows",fontsize=14)
fig.tight_layout();save(fig,"course-preview")

fig,axs=plt.subplots(4,4,figsize=(7.8,8.1))
for i,ax in enumerate(axs.flat):
    split="train" if i<8 else "validation";j=i if i<8 else i-8
    ax.imshow(rgb(A[split][j]),interpolation="nearest")
    ax.set_title(f"{split} {j:02d}",fontsize=10);ax.axis("off")
fig.suptitle("Local 16 x 16 RGB images: 64 training + 16 independent validation",fontsize=13)
fig.tight_layout();save(fig,"tiny-data")

fig,axs=plt.subplots(1,2,figsize=(10,3.8))
for T,color in [(32,"#d9792d"),(100,"#167d9a"),(1000,"#6958a6")]:
    beta=np.linspace(1e-4*1000/T,.02*1000/T,T)
    abar=np.cumprod(1-beta)
    axs[0].plot(np.arange(1,T+1)/T,beta,label=f"T={T}",color=color)
    axs[1].plot(np.arange(1,T+1)/T,abar,label=f"Scaled linear, T={T}",color=color)
naive=np.cumprod(1-np.linspace(1e-4,.02,32))
axs[1].plot(np.arange(1,33)/32,naive,"--",color="#777777",label="T=32, unchanged endpoints")
axs[0].set(xlabel="Completed fraction of forward steps",ylabel="beta per step")
axs[1].set(xlabel="Completed fraction of forward steps",ylabel="Cumulative alpha")
axs[0].legend();axs[1].legend(fontsize=9)
for ax in axs:ax.grid(alpha=.2)
fig.tight_layout();save(fig,"noise-schedule")

fig,axs=plt.subplots(4,5,figsize=(10.8,8.6))
for row in range(4):
    axs[row,0].imshow(rgb(A["first_input"][row]),interpolation="nearest")
    axs[row,1].imshow(rgb((A["first_noisy"][row]+1)/2),interpolation="nearest")
    for col,key in [(2,"first_noise"),(3,"first_prediction")]:
        axs[row,col].imshow(A[key][row,0],cmap="RdBu_r",vmin=-3,vmax=3,interpolation="nearest")
    axs[row,4].imshow(np.abs(A["first_prediction"][row,0]-A["first_noise"][row,0]),
                        cmap="magma",vmin=0,vmax=3,interpolation="nearest")
    for ax in axs[row]:ax.set_xticks([]);ax.set_yticks([])
    axs[row,0].set_ylabel(f"t index {R['first_batch']['time_indices'][row]}\nMSE {R['first_batch']['per_image_mse'][row]:.3f}")
for ax,title in zip(axs[0],["Clean RGB","Noisy RGB\n(display clipped)","Target noise\nred channel","Initial prediction\nred channel","Absolute error\nred channel"]):
    ax.set_title(title,fontsize=10)
fig.suptitle("First real training batch: every image has its own time and noise",fontsize=13)
fig.tight_layout();save(fig,"first-batch")

fig,axs=plt.subplots(1,2,figsize=(10.2,4))
pick=["init_conv","downs.0.3","downs.1.3","mid_block2","ups.0.3","ups.1.3","final_conv"]
records={x["module"]:x for x in R["shapes"]["small"]}
c=[records[k]["output_shape"][1] for k in pick]
h=[records[k]["output_shape"][2] for k in pick]
x=np.arange(len(pick))
axs[0].plot(x,c,"o-",color="#167d9a")
axs[1].plot(x,h,"o-",color="#d9792d")
labels=["input\nconv","down\nstage 0","down\nstage 1","middle","up\nstage 0","up\nstage 1","output"]
for ax,y,title in [(axs[0],c,"Feature channels"),(axs[1],h,"Spatial height = width")]:
    ax.set_xticks(x,labels,fontsize=9);ax.set_title(title);ax.grid(axis="y",alpha=.2)
    for i,v in enumerate(y):ax.annotate(str(v),(i,v),xytext=(0,8),textcoords="offset points",ha="center")
    ax.set_ylim(0,max(y)*1.22)
fig.suptitle("Measured small U-Net outputs; batch size 2 in this shape walk",fontsize=13)
fig.tight_layout();save(fig,"unet-shapes")

fig,axs=plt.subplots(1,2,figsize=(10.2,3.9))
hist=R["history"]
for key,label,color in [("online_mse","Online model","#167d9a"),("ema_mse","EMA model","#d9792d")]:
    axs[0].plot([x["step"] for x in hist],[x[key] for x in hist],"o-",label=label,color=color)
    axs[1].plot([x["t_index"] for x in R["per_time"]],[x[key] for x in R["per_time"]],"o-",label=label,color=color)
axs[0].set(xlabel="Optimizer updates",ylabel="Fixed 96-case noise MSE",title="Same images, times and noise at each evaluation")
axs[1].set(xlabel="Training time index",ylabel="Noise MSE on 16 fixed images",title="Final checkpoint, grouped by time")
for ax in axs:ax.grid(alpha=.2);ax.legend()
fig.tight_layout();save(fig,"training-loss")

fig,axs=plt.subplots(1,3,figsize=(10.5,4))
for ax,key,title in zip(axs,["initial","online","ema"],["Before training","After 800 updates: online","After 800 updates: EMA"]):
    ax.imshow(grid(A[key]),interpolation="nearest");ax.set_title(title,fontsize=12);ax.axis("off")
fig.suptitle("25 images per model; same starting noise and DDPM random draws",fontsize=13)
fig.tight_layout();save(fig,"sample-comparison")

states=A["ddpm_states"];T=states.shape[1]-1
remaining=[T,24,16,8,4,0]
fig,axs=plt.subplots(5,len(remaining),figsize=(10.4,8.2))
for i in range(5):
    for j,s in enumerate(remaining):
        ax=axs[i,j];ax.imshow(rgb((states[i,T-s]+1)/2),interpolation="nearest")
        ax.set_xticks([]);ax.set_yticks([])
        if i==0:ax.set_title(f"{s} steps left",fontsize=10)
        if j==0:ax.set_ylabel(f"Sample {i+1}")
fig.suptitle("Five actual EMA DDPM paths; raw float states retained in arrays.npz",fontsize=13)
fig.tight_layout();save(fig,"five-sampling-paths")

fig,axs=plt.subplots(3,5,figsize=(9.2,6.1))
for row,(key,label) in enumerate([("ema","DDPM: 32 calls"),("ddim8","DDIM: 8 calls"),("ddim1","DDIM: 1 call")]):
    for j in range(5):
        axs[row,j].imshow(rgb(A[key][j]),interpolation="nearest")
        axs[row,j].set_xticks([]);axs[row,j].set_yticks([])
        if j==0:axs[row,j].set_ylabel(label,fontsize=10)
        if row==0:axs[row,j].set_title(f"Start {j+1}")
fig.suptitle("One trained EMA network; same initial noise, different sampling paths",fontsize=13)
fig.tight_layout();save(fig,"ddim-comparison")

trace=R["sampling"]["ema"]["trace"]
x=[v["state_before_remaining_steps"] for v in trace]
fig,axs=plt.subplots(1,2,figsize=(10,3.8))
axs[0].plot(x,[v["clip_fraction"] for v in trace],"o-",color="#6958a6",markersize=3)
axs[0].set(xlabel="Steps remaining before update",ylabel="Fraction of x0 estimates outside [-1,1]",ylim=(-.02,1.02))
axs[1].plot(x,[0 if v["t_index"]==0 else v["standard_deviation"] for v in trace],"o-",color="#167d9a",markersize=3)
axs[1].set(xlabel="Steps remaining before update",ylabel="Applied new-noise standard deviation")
for ax in axs:ax.invert_xaxis();ax.grid(alpha=.2)
fig.suptitle("EMA sampling diagnostics across all 25 images",fontsize=13)
fig.tight_layout();save(fig,"reverse-diagnostics")

status=np.array([[0,0,0,1,1,0,0,0,1,1,2],[0]*11])
colors=np.array([[.09,.49,.61],[.91,.57,.22],[.82,.84,.86]])
fig,ax=plt.subplots(figsize=(10,2.8))
ax.imshow(colors[status],interpolation="nearest",aspect="auto")
ax.set_xticks(np.arange(11),[str(i) for i in range(1,12)])
ax.set_yticks([0,1],["Scaled source loop\nrequest 11; cap 3; 2 rounds","Remaining-count loop\nrequest 11; cap 4"])
ax.set_xlabel("Position in the generated-image pool")
for row in range(2):
    for j in range(11):
        ax.text(j,row,["saved","dropped","not\nrequested"][status[row,j]],ha="center",va="center",
                color="white" if status[row,j]<2 else "#333333",fontsize=9)
ax.legend(handles=[Patch(color=colors[0],label="Saved"),Patch(color=colors[1],label="Generated, then dropped"),
                   Patch(color=colors[2],label="Never requested")],
          loc="upper center",bbox_to_anchor=(.5,-.35),ncol=3,frameon=False,fontsize=10)
ax.set_title("Actual JPEG output: 6 files versus all 11 files")
fig.tight_layout();save(fig,"batch-export")

( FIG/"figure-list.json").write_text(json.dumps(files,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps(files,ensure_ascii=False))
