"""Rebuild every numeric plot from the bundled result files."""
from pathlib import Path
import io,json
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
ROOT=Path(__file__).resolve().parent

def save(fig,name,out):
    buffer=io.BytesIO();fig.savefig(buffer,format="png",dpi=145,bbox_inches="tight",facecolor="white")
    plt.close(fig);buffer.seek(0);Image.open(buffer).convert("RGB").save(out/name,quality=91)
    return str(out/name)

def pixels(x):return np.transpose(np.clip((x+1)/2,0,1),(1,2,0))

def generated_grid(arr,title,name,out):
    fig,axes=plt.subplots(4,5,figsize=(10,8))
    labels=["blue hair / blue eyes","blue hair / green eyes","blue hair / red eyes","green hair / blue eyes"]
    for i,ax in enumerate(axes.flat):
        ax.imshow(pixels(arr[i]));ax.set_xticks([]);ax.set_yticks([])
        if i%5==0:ax.set_ylabel(labels[i//5],fontsize=10)
        if i<5:ax.set_title("z"+str(i+1))
    fig.suptitle(title);fig.tight_layout();return save(fig,name,out)

def run(out=None):
    out=Path(out) if out else ROOT/"figures";out.mkdir(parents=True,exist_ok=True);files=[]
    profile=json.loads((ROOT/"data/profile.json").read_text(encoding="utf-8"))
    counts=[11418,16036,2419,825,2733]
    labels=["One hair + one eye","No color pair","Hair only","Eyes only","Other / multiple colors"]
    fig,ax=plt.subplots(figsize=(10,4));bars=ax.barh(labels[::-1],counts[::-1],color=["#748495","#89999b","#e3bc6f","#8ac4c9","#376c93"])
    ax.bar_label(bars,padding=4);ax.set_xlim(0,18000);ax.set_xlabel("Original CSV rows");ax.set_title("33,431 rows: explicit color-label selection")
    files.append(save(fig,"data-selection.webp",out))
    h,e=profile["hair_order"],profile["eye_order"];matrix=np.zeros((len(h),len(e)),dtype=int)
    for item in profile["pair_counts"]:matrix[h.index(item["hair"]),e.index(item["eyes"])]=item["count"]
    fig,ax=plt.subplots(figsize=(11,8));im=ax.imshow(np.ma.masked_equal(matrix,0),norm=LogNorm(vmin=1,vmax=int(matrix.max())),cmap="Blues")
    ax.set_xticks(range(len(e)),e,rotation=45,ha="right");ax.set_yticks(range(len(h)),h);ax.set_xlabel("Eye color");ax.set_ylabel("Hair color")
    for y in range(len(h)):
        for x in range(len(e)):ax.text(x,y,str(matrix[y,x]),ha="center",va="center",fontsize=9,color="white" if matrix[y,x]>90 else "#1f2937")
    ax.set_title("11,418 selected images: counts for all 132 color pairs");fig.colorbar(im,ax=ax,label="Count (log color scale)")
    files.append(save(fig,"color-pair-counts.webp",out))
    mechanics=json.loads((ROOT/"outputs/mechanics.json").read_text(encoding="utf-8"))
    condition=np.array(mechanics["conditions"])
    fig,ax=plt.subplots(figsize=(12,3.4));ax.imshow(condition,cmap="Blues",vmin=0,vmax=1,aspect="auto")
    ax.set_xticks(range(23),["H:"+s for s in h]+["E:"+s for s in e],rotation=55,ha="right")
    ax.set_yticks(range(4),["blue / blue","blue / green","blue / red","green / blue"])
    ax.axvline(11.5,color="#d97706",linewidth=2)
    for y,x in zip(*condition.nonzero()):ax.text(x,y,"1",color="white",ha="center",va="center")
    ax.set_title("Four official prompts -> 23 features (12 hair + 11 eyes)")
    files.append(save(fig,"conditions.webp",out))
    result_path=ROOT/"outputs/results.json"
    if result_path.exists():
        results=json.loads(result_path.read_text(encoding="utf-8"));branches=results["branches"]
        for name,r in branches.items():
            arr=np.load(ROOT/f"outputs/{name}-arrays.npz")
            files.append(generated_grid(arr["generated"],name+" | 10,276 training images | 4,000 D + 8,000 G updates",name+"-grid.webp",out))
            stages=[0,100,500,1000,2000,3000,4000];fig,axes=plt.subplots(4,len(stages),figsize=(12,7))
            for col,step in enumerate(stages):
                data=arr["step_"+str(step)]
                for row in range(4):
                    ax=axes[row,col];ax.imshow(pixels(data[row*5]));ax.set_xticks([]);ax.set_yticks([])
                    if row==0:ax.set_title(str(step)+" D steps")
                    if col==0:ax.set_ylabel(["blue / blue","blue / green","blue / red","green / blue"][row])
            fig.suptitle(name+": same z1 and same four prompts at each saved step");fig.tight_layout()
            files.append(save(fig,name+"-evolution.webp",out))
        if len(branches)==2:
            fig,axes=plt.subplots(1,3,figsize=(13,3.7))
            for name,r in branches.items():
                hist=r["history"]
                axes[0].plot([x["step"] for x in hist],[x["val_matching_gap"] for x in hist],marker="o",label=name)
                axes[1].plot([x["step"] for x in hist],[x["same_text_noise_l1"] for x in hist],marker="o",label=name)
                axes[2].plot([x["step"] for x in hist],[x["same_z_eye_change_l1"] for x in hist],marker="o",label=name)
            for ax,title in zip(axes,["Held-out D matching gap","Pixel L1: change noise","Pixel L1: change eye condition"]):
                ax.set_title(title);ax.set_xlabel("Discriminator updates");ax.grid(alpha=.25);ax.legend()
            fig.tight_layout();files.append(save(fig,"training-diagnostics.webp",out))
    (out/"files.json").write_text(json.dumps(files,indent=2),encoding="utf-8")
    return files

if __name__=="__main__":print("\n".join(run()))
