"""Figures for HW10, always drawn from the supplied run directories."""
from pathlib import Path
import json,textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image,ImageOps,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"sources/data/root-genai2024-hw10"
CHECKPOINTS=[1,200,400,600,800,1000]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":150})
COLORS=["#276fbf","#d55e00","#13877f"]
def read(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def run(out=None,face_dir=None,clip_dir=None,mechanics_dir=None,tiny_dir=None):
    out=Path(out or ROOT/"assets/experiments/root-genai2024-hw10");out.mkdir(parents=True,exist_ok=True)
    base=ROOT/"experiments/root_genai2024_hw10"
    face_dir=Path(face_dir or base/"face-default");clip_dir=Path(clip_dir or base/"clip-default")
    mechanics_dir=Path(mechanics_dir or base/"mechanics-default");tiny_dir=Path(tiny_dir or base/"tiny-default")
    face=read(face_dir/"results.json");clip=read(clip_dir/"results.json");mech=read(mechanics_dir/"results.json");tiny=read(tiny_dir/"results.json")
    distances=np.load(face_dir/"embeddings-and-distances.npz");noise=np.load(tiny_dir/"arrays.npz")
    font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",24);small=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",18)
    files=[]
    for prompt_index in range(3):
        canvas=Image.new("RGB",(1536,1120),"#f1f3f6");draw=ImageDraw.Draw(canvas)
        draw.text((16,10),clip["prompts"][prompt_index],font=font,fill="#172a3a")
        for i,c in enumerate(CHECKPOINTS):
            x=(i%3)*512;y=48+(i//3)*536
            draw.text((x+12,y),f"Checkpoint {c}",font=small,fill="#172a3a")
            im=Image.open(DATA/f"ta-results/checkpoint-{c}/valid_image_{prompt_index}.png").convert("RGB")
            canvas.paste(im,(x,y+24))
        p=out/f"0{prompt_index+1}-prompt{prompt_index}-stages.jpg";canvas.save(p,quality=90);files.append(p)
    examples=[0,13,31,50,63,69,79,83]
    canvas=Image.new("RGB",(1440,900),"#f1f3f6");draw=ImageDraw.Draw(canvas)
    for i,idx in enumerate(examples):
        row=mech["data_pairs"][idx];x=(i%4)*360;y=(i//4)*450
        im=ImageOps.contain(Image.open(DATA/"Datasets/Brad"/row["image"]).convert("RGB"),(344,330))
        canvas.paste(im,(x+(360-im.width)//2,y+26));draw.text((x+8,y+4),row["image"],font=small,fill="#172a3a")
        for j,line in enumerate(textwrap.wrap(row["caption"],width=34)):
            draw.text((x+10,y+360+j*23),line,font=small,fill="#172a3a")
    p=out/"04-data-and-captions.jpg";canvas.save(p,quality=90);files.append(p)
    def save(fig,name):
        p=out/name;fig.tight_layout();fig.savefig(p,bbox_inches="tight");plt.close(fig);files.append(p)
    x=np.asarray(CHECKPOINTS)
    fig,ax=plt.subplots(figsize=(11,4.8))
    for i,label in enumerate(["Black hoodie","Red polo + denim jacket","Blue shirt + brown blazer"]):
        ax.plot(x,[r["individual_mean_distance"][i] for r in face["checkpoints"]],"o-",color=COLORS[i],label=label,alpha=.8)
    ax.plot(x,[r["face_distance"] for r in face["checkpoints"]],"s-",lw=2.6,color="#172a3a",label="Mean of 3 images x 100 references")
    ax.axhline(1.2,color="#999",ls="--",label="1.20 rubric boundary")
    ax.set(xlabel="Released checkpoint label",ylabel="Mean face distance (lower is closer)",title="Same 3 prompts at six released checkpoints",xticks=x)
    ax.legend(fontsize=9,ncol=2);ax.grid(alpha=.2);save(fig,"05-face-stage-distances.png")
    m=np.asarray(clip["logits"])
    fig,axs=plt.subplots(1,2,figsize=(12,4.8))
    for i,label in enumerate(["Prompt 0","Prompt 1","Prompt 2"]):
        axs[0].plot(x,[m[k*3+i,i] for k in range(6)],"o-",label=label,color=COLORS[i])
    axs[0].axhline(22,color="#777",ls="--",label="Rubric threshold: > 22");axs[0].set(xlabel="Checkpoint",ylabel="CLIP logit",title="Original matched descriptions",xticks=x);axs[0].legend(fontsize=9)
    axs[1].plot(x,[m[k*3+2,2] for k in range(6)],"o-",label="Blue shirt + brown blazer",color=COLORS[0])
    axs[1].plot(x,[m[k*3+2,26] for k in range(6)],"s-",label="White shirt + blue blazer",color=COLORS[1])
    axs[1].set(xlabel="Checkpoint",ylabel="CLIP logit",title="Same image, two clothing descriptions",xticks=x);axs[1].legend(fontsize=9)
    for ax in axs:ax.grid(alpha=.2)
    save(fig,"06-clip-clothing-probes.png")
    fig,axs=plt.subplots(1,2,figsize=(12,7),gridspec_kw={"width_ratios":[4,1.4]})
    dist=distances["distance_to_references"];im=axs[0].imshow(dist,aspect="auto",cmap="viridis",vmin=0,vmax=2)
    labels=[f"{c} / prompt {i}" for c in CHECKPOINTS for i in range(3)]
    axs[0].set(yticks=range(18),yticklabels=labels,xlabel="Reference image index (0-99)",title="Every generated image compared with every reference")
    for y in [2.5,5.5,8.5,11.5,14.5]:axs[0].axhline(y,color="white",lw=.6)
    fig.colorbar(im,ax=axs[0],label="L2 distance between normalized face embeddings")
    axs[1].barh(range(18),dist.mean(axis=1),color="#13877f");axs[1].set_ylim(axs[0].get_ylim());axs[1].set(yticks=[],xlabel="Mean",title="Row means",xlim=(0,1.5))
    save(fig,"07-face-distance-matrix.png")
    fig,axs=plt.subplots(1,2,figsize=(12,4.7))
    dr=distances["reference_distances"][0]
    axs[0].plot(range(100),dr,".",color=COLORS[0]);axs[0].axhline(dr.mean(),color=COLORS[1],label=f"Mean = {dr.mean():.6f}");axs[0].set(xlabel="Reference index",ylabel="Face distance",title="First reference photo compared with all 100");axs[0].legend(fontsize=9)
    scores=m[-1,:25];axs[1].bar(range(25),scores,color=COLORS[2]);axs[1].axhline(22,color="#555",ls="--",label="Threshold 22");axs[1].axhline(scores.mean(),color=COLORS[1],label=f"Mean = {scores.mean():.4f}");axs[1].set(xlabel="Clothing prompt index",ylabel="CLIP logit",title="Same photo paired with 25 different descriptions");axs[1].legend(fontsize=9);axs[1].set_ylim(0,30)
    save(fig,"08-repeated-reference.png")
    fig,axs=plt.subplots(1,2,figsize=(12,4.7));snr=np.geomspace(.01,100,300);gamma=mech["parameters"]["snr_gamma"]
    epsilon_weights=np.ones_like(snr) if not gamma else np.minimum(snr,gamma)/snr
    v_weights=np.ones_like(snr) if not gamma else np.minimum(snr,gamma)/(snr+1)
    branch=" (plain MSE)" if not gamma else ""
    axs[0].semilogx(snr,epsilon_weights,label="epsilon target");axs[0].semilogx(snr,v_weights,label="v target");axs[0].set(xlabel="SNR",ylabel="MSE weight",title=f"Original loss weights, gamma = {gamma:g}{branch}");axs[0].legend()
    cases=mech["snr_cases"];xx=np.arange(3)
    for i,c in enumerate(cases):axs[1].bar(xx+(i-.5)*.32,c["weights"],width=.32,label=c["prediction_type"],color=COLORS[i])
    axs[1].set(xticks=xx,xticklabels=["SNR 9","SNR 1","SNR 1/9"],ylabel="Weight",title="Three hand-checkable examples");axs[1].legend()
    save(fig,"09-min-snr-weights.png")
    fig,ax=plt.subplots(figsize=(11,4.3));lr=mech["learning_rates"]
    ax.plot([r["step"] for r in lr],[r["lr_used"] for r in lr],color=COLORS[0]);ax.axvspan(1,100,color="#bddbfb",alpha=.4,label="100-step warmup")
    for step in mech["validation"]["steps"]:ax.axvline(step,color=COLORS[1],ls="--",alpha=.7)
    ax.set(xlabel="Optimizer update",ylabel="Learning rate used by this update",title=f"Original cosine-with-restarts schedule: {len(lr)} updates");ax.legend();ax.grid(alpha=.2)
    save(fig,"10-learning-rate.png")
    fig,axs=plt.subplots(1,2,figsize=(12,4.7));trace=tiny["trace"]
    axs[0].plot(list(range(len(trace)+1)),[r["loss_before_update"] for r in trace]+[tiny["final_loss_after_update"]],"o-",ms=3,color=COLORS[0])
    axs[0].set(xlabel="Completed updates",ylabel="Fixed-batch weighted noise MSE",title=f"Tiny random model, LoRA rank {tiny['configuration']['rank']}")
    for key,col,ls in [("unet.lora_A",COLORS[0],"-"),("unet.lora_B",COLORS[0],"--"),("text_encoder.lora_A",COLORS[1],"-"),("text_encoder.lora_B",COLORS[1],"--")]:
        axs[1].plot([r["step"] for r in trace],[r["gradients"][key] for r in trace],ls,color=col,label=key)
    axs[1].set(xlabel="Update",ylabel="Gradient L2 norm",title="A starts with zero gradient; B starts learning");axs[1].legend(fontsize=9)
    for ax in axs:ax.grid(alpha=.2)
    save(fig,"11-lora-updates.png")
    fig,axs=plt.subplots(2,3,figsize=(10,6.8));arrays=[noise["noise"],noise["initial_prediction"],noise["final_prediction"]]
    bound=max(float(np.abs(a[:,0]).max()) for a in arrays)
    for row in range(2):
        for col,(arr,title) in enumerate(zip(arrays,["Target noise","Before updates","After updates"])):
            axs[row,col].imshow(arr[row,0],cmap="coolwarm",vmin=-bound,vmax=bound);axs[row,col].set_title(f"Example {row}: {title}");axs[row,col].set_xticks([]);axs[row,col].set_yticks([])
    save(fig,"12-noise-predictions.png")
    record={"output":str(out),"inputs":{"face":str(face_dir),"clip":str(clip_dir),"mechanics":str(mechanics_dir),"tiny":str(tiny_dir)},"figures":[{"path":str(p),"width":Image.open(p).width,"height":Image.open(p).height,"bytes":p.stat().st_size} for p in files]}
    (out/"figures.json").write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"figures":len(files),"output":str(out)},ensure_ascii=False))
    return record
if __name__=="__main__":run()
