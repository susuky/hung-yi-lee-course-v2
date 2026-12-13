"""Fixed-noise and fixed-condition experiments for the attributed 2017 checkpoint."""
from pathlib import Path
import ast, json, itertools
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from historical_reference import HistoricalGenerator, load_generator, condition_vector, write_official_samples

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"reference_outputs"
FIG=ROOT/"figures"
QUERIES=[("blue","blue"),("blue","green"),("blue","red"),("green","blue")]
SOURCE="https://github.com/thtang/ADLxMLDS2017/tree/master/hw4"

def grid(images, rows, columns, title, path, size=1.8):
    fig,axs=plt.subplots(len(rows),len(columns),figsize=(len(columns)*size+2,len(rows)*size+.7),squeeze=False)
    for i,row in enumerate(rows):
        for j,col in enumerate(columns):
            ax=axs[i,j];ax.imshow(np.clip(images[i,j],0,1),interpolation="nearest");ax.set_xticks([]);ax.set_yticks([])
            if i==0:ax.set_title(col,fontsize=11)
            if j==0:ax.set_ylabel(row,rotation=0,ha="right",va="center",fontsize=10,labelpad=10)
            for spine in ax.spines.values():spine.set_visible(False)
    fig.suptitle(title,fontsize=14,y=.997)
    fig.subplots_adjust(left=.19,right=.99,top=.91,bottom=.02,wspace=.04,hspace=.05)
    fig.savefig(path,dpi=150,bbox_inches="tight")
    plt.close(fig)

def run():
    OUT.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    rng=torch.Generator().manual_seed(20171214)
    noise=torch.randn(5,100,1,1,generator=rng)
    cond=torch.stack([condition_vector(*p) for p in QUERIES]).repeat_interleave(5,0)
    z=noise.repeat(4,1,1,1)
    arrays={};checkpoints={}
    with torch.inference_mode():
        for checkpoint in [100,200]:
            net=load_generator(checkpoint)
            generated=net(z,cond)
            group=generated.reshape(4,5,3,64,64)
            arrays[f"checkpoint_{checkpoint}"]=generated.numpy()
            repeat=net(z,cond)
            singles=torch.cat([net(z[i:i+1],cond[i:i+1]) for i in range(len(z))])
            checkpoints[str(checkpoint)]={
                "file_suffix":checkpoint,
                "generator_parameters":sum(p.numel() for p in net.parameters()),
                "samples":len(generated),
                "range":[float(generated.min()),float(generated.max())],
                "repeat_max_difference":float((generated-repeat).abs().max()),
                "batch_vs_single_max_difference":float((generated-singles).abs().max()),
                "same_text_noise_l1":float(torch.stack([(group[:,a]-group[:,b]).abs().mean() for a,b in itertools.combinations(range(5),2)]).mean()),
                "same_z_eye_change_l1":float(torch.stack([(group[a]-group[b]).abs().mean() for a,b in [(0,1),(0,2),(1,2)]]).mean()),
                "same_z_hair_change_l1":float((group[0]-group[3]).abs().mean()),
            }
            grid(group.numpy().transpose(0,1,3,4,2),
                 [h+" hair\n"+e+" eyes" for h,e in QUERIES],
                 [f"noise {i+1}" for i in range(5)],
                 f"Published 2017 checkpoint: _{checkpoint}",
                 FIG/f"historical-0{1 if checkpoint==100 else 2}-checkpoint-{checkpoint}.png")
        net=load_generator(100)
        colors=["blue","green","red"]
        yc=torch.stack([condition_vector(h,e) for h in colors for e in colors])
        fixed=net(noise[:1].repeat(9,1,1,1),yc).reshape(3,3,3,64,64)
        arrays["factorial"]=fixed.numpy()
        grid(fixed.numpy().transpose(0,1,3,4,2),[h+" hair" for h in colors],
             [e+" eyes" for e in colors],"One fixed noise vector; change only the stated colors",FIG/"historical-03-color-grid.png",2.5)
        alphas=torch.linspace(0,1,7).reshape(-1,1,1,1)
        zn=(1-alphas)*noise[0:1]+alphas*noise[1:2]
        yn=condition_vector("blue","red").unsqueeze(0).repeat(7,1,1,1)
        inter_z=net(zn,yn)
        inter_y=net(noise[0:1].repeat(7,1,1,1),
            (1-alphas)*condition_vector("blue","red").unsqueeze(0)+alphas*condition_vector("green","red").unsqueeze(0))
        arrays["noise_interpolation"]=inter_z.numpy()
        arrays["condition_interpolation"]=inter_y.numpy()
        grid(np.stack([inter_z.numpy().transpose(0,2,3,1),inter_y.numpy().transpose(0,2,3,1)]),
             ["fixed colors\nnoise 1 to noise 2","fixed noise\nblue hair to green hair"],
             [f"t={x:.2f}" for x in alphas.flatten().tolist()],
             "Linear interpolation: noise and condition are separate inputs",FIG/"historical-04-interpolation.png",1.6)
        # Execute only the reviewed original class definition, without the original GPU-only main.
        source=ROOT/"reference_assets/original_generate.py"
        tree=ast.parse(source.read_text(encoding="utf-8"))
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="generator")
        scope={"nn":nn,"F":F,"torch":torch}
        exec(compile(ast.Module(body=[cls],type_ignores=[]),str(source),"exec"),scope)
        original=scope["generator"]().eval()
        original.load_state_dict(torch.load(ROOT/"reference_assets/thtang-generator-100.pkl",map_location="cpu",weights_only=True))
        difference=float((original(z,cond)-net(z,cond)).abs().max())
    records=write_official_samples(ROOT/"sample_testing_text.txt",OUT/"samples",100,20171214)
    np.savez_compressed(OUT/"arrays.npz",**arrays)
    result={"source":SOURCE,
        "implementation":"exact generator architecture from original generate.py; CPU and modern tensor inference API; explicit encoder orders; reviewed original class numerical comparison",
        "checkpoints":checkpoints,"seed":20171214,"queries":[h+" hair "+e+" eyes" for h,e in QUERIES],
        "noise_reuse":"the same five vectors are reused for every prompt and both checkpoints",
        "original_class_max_difference":difference,
        "samples_created":len(records),
        "metric_definition":"mean absolute RGB pixel difference in [0,1]; measures response size, not whether a requested color is correct",
        "checkpoint_epoch_label":"100 and 200 are original filenames; report and checked-in train.py have different epoch/update settings",
        "interpolation":"linear interpolation; intermediate condition vectors have soft color entries; used here for inference inspection",
        "figures":[f"figures/{p.name}" for p in sorted(FIG.glob("historical-*.png"))]}
    (OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return result

if __name__=="__main__":run()
