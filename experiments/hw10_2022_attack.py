"""Replay ML2022 HW10's FGSM and I-FGSM on the assignment's 200 images."""
from pathlib import Path
import ast, json, tempfile, time, tarfile
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import imageio.v2 as imageio
import adversarial_attack_workshop as shared

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "resnet110_cifar10"
MEAN, STD = shared.MEAN, shared.STD
DATA = ROOT / "sources/data/hw10-2022/data"
NOTEBOOK = ROOT / "sources/notebooks/hw10-2022-archive.ipynb"

def archive_functions():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    source = "".join(nb["cells"][12]["source"])
    nodes = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name in ["fgsm", "ifgsm"]]
    scope = {"torch": torch, "epsilon": 8/255/STD, "alpha": .8/255/STD}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(NOTEBOOK), "exec"), scope)
    return scope["fgsm"], scope["ifgsm"]

def jpeg_function():
    source = (ROOT / "sources/code/ml2023-hw10/imgaug040-arithmetic.py").read_text(encoding="utf-8")
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "compress_jpeg")
    scope = {"np": np, "tempfile": tempfile, "imageio": imageio}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "imgaug-0.4.0-compress_jpeg", "exec"), scope)
    return scope["compress_jpeg"]

def write_pngs(array, names, folder):
    reread = []
    for row, name in zip(array, names):
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(row).save(path)
        with Image.open(path) as im:
            reread.append(np.asarray(im).copy())
    return np.stack(reread)

def evaluate(models, array, labels, clean_logits):
    with torch.no_grad():
        logits = {n: shared.logits_batched(m, shared.array_pixels(array), 8) for n,m in models.items()}
    metrics = {n: shared.score_logits(v, labels, clean_logits[n]) for n,v in logits.items()}
    return metrics, {n:v.numpy() for n,v in logits.items()}

def dog_row(logits, index):
    probs = torch.from_numpy(logits[index]).softmax(0).numpy()
    label = int(probs.argmax())
    return {"class": shared.CLASSES[label], "probability": float(probs[label]),
            "dog_probability": float(probs[5])}

def run(out, steps=20):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    started = time.monotonic()
    pixels, labels, names, clean = shared.load_images(DATA)
    models, model_manifest = shared.load_models()
    with torch.no_grad():
        clean_logits = {n:shared.logits_batched(m,pixels,8) for n,m in models.items()}
    result = {
        "assignment":"ML2022 HW10","n":len(names),"input":str(DATA.relative_to(ROOT)),
        "steps":steps,"alpha_raw_pixels":.8,"epsilon_raw_pixels":8,
        "batch_size":8,"threads":4,"seed":0,"attack_source":SOURCE,
        "held_out_models":[n for n in models if n!=SOURCE],
        "archive_function_cell":12,"archive":str(NOTEBOOK.relative_to(ROOT)),
        "evaluation":"Saved and reloaded uint8 PNGs; raw normalized tensors reported separately.",
        "clean":{n:shared.score_logits(v,labels) for n,v in clean_logits.items()},
        "methods":{},"dog2":{},"jpeg":{},"names":names,"model_weights":model_manifest["models"]
    }
    np.save(out/"labels.npy",labels.numpy())
    np.save(out/"clean.npy",clean)
    for name,values in clean_logits.items():
        np.save(out/f"clean-{name}-logits.npy",values.numpy())
    fgsm,ifgsm=archive_functions()
    arrays,all_logits={},{}
    for method,fn in [("fgsm",fgsm),("ifgsm",ifgsm)]:
        began=time.monotonic()
        attacked,raw_logits,outside=[],[],0
        for start in range(0,len(names),8):
            x=((pixels[start:start+8]-MEAN)/STD).clone()
            y=labels[start:start+8]
            kwargs={"num_iter":steps} if method=="ifgsm" else {}
            z=fn(models[SOURCE].base,x,y,F.cross_entropy,**kwargs).detach()
            raw=z*STD+MEAN
            outside+=int(((raw<0)|(raw>1)).sum())
            with torch.no_grad():
                raw_logits.append(models[SOURCE].base(z))
            attacked.append(shared.png_array(raw))
        array=write_pngs(np.concatenate(attacked),names,out/method)
        arrays[method]=array
        metrics,logits=evaluate(models,array,labels,clean_logits)
        all_logits[method]=logits
        delta=array.astype(np.int16)-clean.astype(np.int16)
        result["methods"][method]={
            "png":metrics,"raw_source":shared.score_logits(torch.cat(raw_logits),labels,clean_logits[SOURCE]),
            "raw_channels_outside_0_1":outside,
            "saved_max_pixel_change":int(np.abs(delta).max()),
            "saved_changed_fraction":float(np.mean(delta!=0)),
            "elapsed_seconds":round(time.monotonic()-began,3)
        }
        np.save(out/f"{method}.npy",array)
        for name,values in logits.items():
            np.save(out/f"{method}-{name}-logits.npy",values)
        with tarfile.open(out/f"{method}.tgz","w:gz") as archive:
            for name in names:
                archive.add(out/method/name,arcname=name)
        print(method,json.dumps(result["methods"][method],ensure_ascii=False),flush=True)
    compress=jpeg_function()
    for name,array in [("clean",clean),("fgsm",arrays["fgsm"])]:
        compressed=np.stack([compress(row,70) for row in array])
        compressed=write_pngs(compressed,names,out/f"{name}-jpeg70")
        metrics,logits=evaluate(models,compressed,labels,clean_logits)
        arrays[f"{name}-jpeg70"]=compressed
        all_logits[f"{name}-jpeg70"]=logits
        before=clean_logits[SOURCE].argmax(1).numpy() if name=="clean" else all_logits[name][SOURCE].argmax(1)
        after=logits[SOURCE].argmax(1)
        truth=labels.numpy()
        result["jpeg"][name]={
            "compression":70,"pillow_quality":31,"metrics":metrics,
            "source_transitions":{
                "correct_to_correct":int(((before==truth)&(after==truth)).sum()),
                "correct_to_wrong":int(((before==truth)&(after!=truth)).sum()),
                "wrong_to_correct":int(((before!=truth)&(after==truth)).sum()),
                "wrong_to_wrong":int(((before!=truth)&(after!=truth)).sum())
            },
            "max_change_from_clean":int(np.abs(compressed.astype(np.int16)-clean.astype(np.int16)).max())
        }
        np.save(out/f"{name}-jpeg70.npy",compressed)
        for model,values in logits.items():
            np.save(out/f"{name}-jpeg70-{model}-logits.npy",values)
    index=names.index("dog/dog2.png")
    result["dog2"]["index"]=index
    result["dog2"]["clean"]=dog_row(clean_logits[SOURCE].numpy(),index)
    for name in ["fgsm","ifgsm","fgsm-jpeg70","clean-jpeg70"]:
        result["dog2"][name]=dog_row(all_logits[name][SOURCE],index)
    result["elapsed_seconds"]=round(time.monotonic()-started,3)
    (out/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("dog2",json.dumps(result["dog2"],ensure_ascii=False),flush=True)
    return result

def plot(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out=Path(out)
    r=json.loads((out/"results.json").read_text(encoding="utf-8"))
    figures=out/"figures";figures.mkdir(exist_ok=True)
    names=[SOURCE]+r["held_out_models"]
    labels=["ResNet110\nattack source","ResNet20\nheld out","ResNet56\nheld out"]
    colors=["#475569","#e98a37","#a3465e","#2b8a78"]
    fig,ax=plt.subplots(figsize=(10,5.2),layout="constrained")
    x=np.arange(3);width=.21
    for k,method in enumerate(["clean","fgsm","ifgsm"]):
        scores=r["clean"] if method=="clean" else r["methods"][method]["png"]
        values=[scores[n]["correct"] for n in names]
        bars=ax.bar(x+(k-1)*width,values,width,label=method.upper(),color=colors[k])
        ax.bar_label(bars,padding=2)
    ax.set(xticks=x,xticklabels=labels,ylim=(0,220),ylabel="Correct images / 200",
           title=f"Same 200 images, saved PNGs; I-FGSM {r['steps']} steps")
    ax.legend(ncol=3);fig.savefig(figures/"transfer.png",dpi=150);plt.close(fig)
    index=r["dog2"]["index"]
    fig,axs=plt.subplots(1,4,figsize=(11,3.5),layout="constrained")
    for ax,key,file in zip(axs,["clean","fgsm","fgsm-jpeg70","clean-jpeg70"],
                           ["clean.npy","fgsm.npy","fgsm-jpeg70.npy","clean-jpeg70.npy"]):
        row=r["dog2"][key];ax.imshow(np.load(out/file)[index],interpolation="nearest")
        ax.set_title(f"{key}\n{row['class']} {row['probability']:.2%}")
        ax.set_xticks([]);ax.set_yticks([])
    fig.savefig(figures/"dog2.png",dpi=160);plt.close(fig)
    clean=np.load(out/"clean.npy")[index].astype(np.int16)
    fgsm=np.load(out/"fgsm.npy")[index].astype(np.int16)
    jpeg=np.load(out/"fgsm-jpeg70.npy")[index].astype(np.int16)
    fig,axs=plt.subplots(1,3,figsize=(10,3.7),layout="constrained")
    for ax,delta,title,limit in [(axs[0],fgsm-clean,"FGSM minus clean",8),
                                 (axs[1],jpeg-fgsm,"JPEG minus FGSM",int(abs(jpeg-fgsm).max())),
                                 (axs[2],jpeg-clean,"JPEG minus clean",int(abs(jpeg-clean).max()))]:
        im=ax.imshow(delta.max(2),vmin=-limit,vmax=limit,cmap="coolwarm",interpolation="nearest")
        ax.set_title(title+"\nmax signed channel difference");ax.set_xticks([]);ax.set_yticks([])
        fig.colorbar(im,ax=ax,shrink=.75)
    fig.savefig(figures/"dog2-delta.png",dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4.7),layout="constrained")
    for ax,key in zip(axs,["clean","fgsm"]):
        t=r["jpeg"][key]["source_transitions"]
        m=np.array([[t["correct_to_correct"],t["correct_to_wrong"]],
                    [t["wrong_to_correct"],t["wrong_to_wrong"]]])
        ax.imshow(m,cmap="Blues",vmin=0,vmax=200)
        for i in range(2):
            for j in range(2):
                ax.text(j,i,str(m[i,j]),ha="center",va="center",fontsize=18,color="white" if m[i,j]>100 else "black")
        ax.set(xticks=[0,1],xticklabels=["Correct","Wrong"],yticks=[0,1],yticklabels=["Correct","Wrong"],
               xlabel="After JPEG",ylabel="Before JPEG",title=f"{key.upper()} → JPEG70")
    fig.savefig(figures/"jpeg-transitions.png",dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.3),layout="constrained")
    x=np.arange(2);width=.32
    for j,key in enumerate(["raw_source","png"]):
        values=[r["methods"][m][key]["correct"] if key=="raw_source"
                else r["methods"][m]["png"][SOURCE]["correct"] for m in ["fgsm","ifgsm"]]
        bars=ax.bar(x+(j-.5)*width,values,width,label="Before clip / round" if j==0 else "Saved PNG",color=colors[j])
        ax.bar_label(bars,padding=2)
    ax.set(xticks=x,xticklabels=["FGSM","I-FGSM"],ylim=(0,200),ylabel="Correct images / 200",
           title="What the original loop scores versus what is submitted")
    ax.legend();fig.savefig(figures/"raw-versus-png.png",dpi=150);plt.close(fig)
    return sorted(figures.glob("*.png"))

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--steps",type=int,default=20)
    args=parser.parse_args()
    out=ROOT/f"experiments/output/hw10-2022/steps-{args.steps}"
    run(out,args.steps);plot(out)
