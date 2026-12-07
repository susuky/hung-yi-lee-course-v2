"""Inspect fixed-noise interpolation and the nearest recorded training examples."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import torch
from models import Generator,encode_labels,parse_description,NOISE_DIM
from make_figures import save,pixels
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent

def run():
    torch.set_num_threads(2)
    out=ROOT/"figures";out.mkdir(exist_ok=True)
    results=json.loads((ROOT/"outputs/results.json").read_text())
    manifest=json.loads((ROOT/"data/manifest-full.json").read_text())
    by_id={r["id"]:i for i,r in enumerate(manifest)}
    nearest_dir=ROOT/"data/nearest";nearest_dir.mkdir(exist_ok=True)
    needed={rid for r in results["branches"].values() for rid in r["nearest_training_images"]["image_ids"]}
    cache=ROOT/"data/images.npy"
    if cache.exists():
        images=np.load(cache,mmap_mode="r")
        for rid in needed:
            Image.fromarray(images[by_id[rid]].transpose(1,2,0)).save(nearest_dir/(rid+".png"))
    files=[];all_arrays={};summary={}
    for branch,r in results["branches"].items():
        generated=np.load(ROOT/f"outputs/{branch}-arrays.npz")["generated"]
        n=r["nearest_training_images"];records=[]
        for q in range(4):
            fig,axes=plt.subplots(2,5,figsize=(10,5.2))
            for j in range(5):
                i=q*5+j;rid=n["image_ids"][i];row=manifest[by_id[rid]]
                axes[0,j].imshow(pixels(generated[i]));axes[0,j].set_title("generated z"+str(j+1),fontsize=9)
                axes[1,j].imshow(Image.open(nearest_dir/(rid+".png")))
                axes[1,j].set_title("ID "+rid+" | MSE "+str(round(n["mse"][i],4)),fontsize=9)
                for ax in [axes[0,j],axes[1,j]]:ax.set_xticks([]);ax.set_yticks([])
                records.append({"query":q+1,"noise_index":j+1,"nearest_id":rid,"nearest_labels":row["description"],"mse":n["mse"][i]})
            axes[0,0].set_ylabel("Generated");axes[1,0].set_ylabel("Nearest training image")
            fig.suptitle(branch+" | "+results["config"]["queries"][q]);fig.tight_layout(h_pad=1.8)
            files.append(save(fig,f"{branch}-nearest-{q+1}.webp",out))
        state=torch.load(ROOT/f"outputs/{branch}.pt",map_location="cpu",weights_only=True)
        g=Generator();g.load_state_dict(state["generator"]);g.eval()
        z=torch.randn(2,NOISE_DIM,generator=torch.Generator().manual_seed(20171231))
        alpha=torch.tensor([0,.25,.5,.75,1])[:,None]
        z_mix=(1-alpha)*z[0]+alpha*z[1]
        c=encode_labels(torch.tensor([parse_description("blue hair blue eyes"),parse_description("green hair blue eyes")]))
        c_mix=(1-alpha)*c[0]+alpha*c[1]
        with torch.no_grad():
            noise_images=g(z_mix,c[0].repeat(5,1)).numpy()
            condition_images=g(z[0].repeat(5,1),c_mix).numpy()
        all_arrays[branch+"_noise"]=noise_images;all_arrays[branch+"_condition"]=condition_images
        fig,axes=plt.subplots(2,5,figsize=(10,5.2))
        for j in range(5):
            axes[0,j].imshow(pixels(noise_images[j]));axes[1,j].imshow(pixels(condition_images[j]))
            axes[0,j].set_title("alpha="+str(float(alpha[j,0])))
            for ax in [axes[0,j],axes[1,j]]:ax.set_xticks([]);ax.set_yticks([])
        axes[0,0].set_ylabel("Mix z; blue / blue");axes[1,0].set_ylabel("Mix blue -> green hair")
        fig.suptitle(branch+" | linear interpolation | final 4,000-step checkpoint");fig.tight_layout(h_pad=1.8)
        files.append(save(fig,branch+"-interpolation.webp",out))
        summary[branch]={"nearest_records":records,
          "noise_endpoint_l1":float(np.abs(noise_images[0]-noise_images[-1]).mean()),
          "condition_endpoint_l1":float(np.abs(condition_images[0]-condition_images[-1]).mean())}
    np.savez_compressed(ROOT/"outputs/probes.npz",**all_arrays)
    (ROOT/"outputs/probes.json").write_text(json.dumps({"alpha":[0,.25,.5,.75,1],"seed":20171231,"branches":summary,"figures":files},indent=2),encoding="utf-8")
    print(json.dumps({"figures":len(files),"nearest_source_images":len(needed),"branches":{k:{a:b for a,b in v.items() if a!="nearest_records"} for k,v in summary.items()}},indent=2))
    return summary
if __name__=="__main__":run()
