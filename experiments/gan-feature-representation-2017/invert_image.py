"""Invert one image and edit its latent vector using the bundled frozen generator."""
from pathlib import Path
import argparse,json,time,numpy as np,torch
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from core import ROOT,load_trained,tensor,invert,pixel_mse

def run(test_index=60,image_path=None,steps=25,lr=.05,initialization="encoder",
        seed=20170515,alpha=1.,direction="attribute",output_dir=None):
    torch.set_num_threads(2);torch.manual_seed(seed);started=time.perf_counter()
    raw=np.load(ROOT/"data/mnist-subset.npz")
    if image_path is None:
        pixels=raw["x_test"][test_index:test_index+1]
        source={"test_index":int(test_index),"official_test_source_index":int(raw["test_source_indices"][test_index]),"digit":int(raw["y_test"][test_index])}
    else:
        with Image.open(image_path) as im:
            im=im.convert("L")
            if im.size!=(28,28):im=im.resize((28,28),Image.Resampling.LANCZOS)
            pixels=np.asarray(im,dtype=np.uint8)[None].copy()
        source={"image":str(image_path),"format":"grayscale 28x28; white foreground on black"}
    target=tensor(pixels);g,e=load_trained()
    with torch.no_grad():
        z0=e(target) if initialization=="encoder" else torch.randn(1,100)
        initial=g(z0)
    keep=tuple(sorted({0,1,steps}))
    z,history,images=invert(g,target,z0,steps=steps,lr=lr,keep=keep)
    saved=np.load(ROOT/"results/arrays.npz")
    delta=torch.from_numpy(saved["direction_8_minus_3" if direction=="attribute" else "control_direction"])
    with torch.no_grad():
        reconstructed=g(z);edited=g(z+alpha*delta)
    out=Path(output_dir) if output_dir is not None else ROOT/"outputs/custom-run"
    out.mkdir(parents=True,exist_ok=True)
    for name,img in [("target",target),("initial",initial),("reconstruction",reconstructed),("edited",edited)]:
        pixels=((img[0,0].clamp(-1,1)+1)*127.5).round().to(torch.uint8).numpy()
        Image.fromarray(pixels).save(out/(name+".png"))
    fig,axes=plt.subplots(1,4,figsize=(9,2.8))
    for ax,img,title in zip(axes,[target,initial,reconstructed,edited],["Target",initialization+" start",str(steps)+" latent updates",f"{direction}: alpha={alpha:g}"]):
        ax.imshow(img[0,0].detach().numpy(),cmap="gray",vmin=-1,vmax=1,interpolation="nearest")
        ax.set_title(title,fontsize=11);ax.axis("off")
    fig.tight_layout();fig.savefig(out/"comparison.png",dpi=150,bbox_inches="tight");plt.close(fig)
    np.savez_compressed(out/"latent-vectors.npz",initial=z0.numpy(),fitted=z.numpy(),direction=delta.numpy())
    result={"source":source,"configuration":{"steps":steps,"lr":lr,"initialization":initialization,"seed":seed,"alpha":alpha,"direction":direction},
      "history":history,"initial_mse":history[0]["mean_mse"],"final_mse":history[-1]["mean_mse"],
      "initial_latent_norm":float(z0.norm()),"final_latent_norm":float(z.norm()),"direction_norm":float(delta.norm()),
      "generator_mode":"eval; parameters frozen; only latent vector optimized","elapsed_seconds":time.perf_counter()-started}
    (out/"result.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    return result

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    src=ap.add_mutually_exclusive_group()
    src.add_argument("--test-index",type=int,default=60,help="row 0..199 of the bundled test set")
    src.add_argument("--image",type=Path,help="white-on-black image; converted to 28x28 grayscale")
    ap.add_argument("--steps",type=int,default=25)
    ap.add_argument("--lr",type=float,default=.05)
    ap.add_argument("--init",choices=["encoder","random"],default="encoder")
    ap.add_argument("--seed",type=int,default=20170515)
    ap.add_argument("--alpha",type=float,default=1.)
    ap.add_argument("--direction",choices=["attribute","random"],default="attribute")
    ap.add_argument("--output-dir",type=Path,default=ROOT/"outputs/custom-run")
    a=ap.parse_args()
    if a.steps<1:ap.error("--steps must be at least 1")
    if a.lr<=0:ap.error("--lr must be positive")
    if a.image is None and not 0<=a.test_index<200:ap.error("--test-index must be in 0..199")
    result=run(a.test_index,a.image,a.steps,a.lr,a.init,a.seed,a.alpha,a.direction,a.output_dir)
    print(json.dumps(result,ensure_ascii=False,indent=2))
