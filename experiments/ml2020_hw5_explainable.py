"""ML2020 HW5: executable explanations for the four official Food-11 examples.

Run from the extracted package:
    python experiments/ml2020_hw5_explainable.py
The accompanying README explains how to replace the TA model with your HW3 model.
"""
from __future__ import annotations
import argparse
import contextlib
import importlib.metadata
import io
import json
import platform
import time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.segmentation import slic, mark_boundaries
from lime import lime_image

FILES = ["0_173.jpg", "3_626.jpg", "4_179.jpg", "9_1206.jpg"]
LABELS = [0, 3, 4, 9]
OFFICIAL_INDICES = [83, 4218, 4707, 8598]
ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.size": 10, "figure.dpi": 130, "savefig.dpi": 150})

class Classifier(nn.Module):
    """The exact layer order of the official 2020 HW5 Colab."""
    def __init__(self):
        super().__init__()
        def block(cin, cout):
            return [nn.Conv2d(cin, cout, 3, 1, 1),
                    nn.BatchNorm2d(cout), nn.ReLU()]
        def stack(cin, cout, count):
            layers = block(cin, cout)
            for _ in range(count - 1):
                layers += block(cout, cout)
            return layers + [nn.MaxPool2d(2, 2, 0)]
        self.cnn = nn.Sequential(
            *stack(3, 128, 3), *stack(128, 128, 3),
            *stack(128, 256, 3), *stack(256, 512, 1),
            *stack(512, 512, 1))
        self.fc = nn.Sequential(
            nn.Linear(512 * 4 * 4, 1024), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(1024, 11))
    def forward(self, x):
        x = self.cnn(x)
        return self.fc(x.reshape(x.shape[0], -1))

def scale01(a):
    """Display scaling. A constant array is displayed as zero."""
    a = np.asarray(a)
    lo, hi = float(a.min()), float(a.max())
    return (a-lo)/(hi-lo) if hi > lo else np.zeros_like(a)

def hwc(x):
    return x.detach().cpu().permute(1, 2, 0).numpy()

def make_context(checkpoint=None, output=None, data=None, threads=4):
    torch.set_num_threads(threads)
    torch.manual_seed(16)
    np.random.seed(16)
    checkpoint = Path(checkpoint or ROOT/"experiments/data/ml2020-hw5/ta-model-state.pth")
    output = Path(output or ROOT/"assets/experiments/ml2020-hw5")
    data = Path(data or ROOT/"experiments/data/ml2020-hw5")
    output.mkdir(parents=True, exist_ok=True)
    model = Classifier().eval()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("model_state_dict", state))
    model.requires_grad_(False)
    arrays = [np.asarray(Image.open(data/f).convert("RGB").resize(
        (128,128), Image.Resampling.BILINEAR), dtype=np.float32)/255.0 for f in FILES]
    x = torch.from_numpy(np.stack(arrays)).permute(0,3,1,2).contiguous()
    return {"model":model, "x":x, "y":torch.tensor(LABELS),
            "images":arrays, "output":output,
            "metadata":{"torch":torch.__version__, "numpy":np.__version__,
                "lime":importlib.metadata.version("lime"),
                "skimage":importlib.metadata.version("scikit-image"),
                "python":platform.python_version(), "threads":threads,
                "device":"cpu", "checkpoint":str(checkpoint), "data":str(data),
                "seed":16, "input_shape":list(x.shape), "files":FILES,
                "source_indices":OFFICIAL_INDICES,
                "parameters":sum(p.numel() for p in model.parameters())},
            "figures":[]}

def savefig(c, fig, name):
    fig.savefig(c["output"]/name, bbox_inches="tight")
    plt.close(fig)
    with Image.open(c["output"]/name) as rendered:
        rendered.save((c["output"]/name).with_suffix(".webp"), quality=94)
    c["figures"].append(name)
    return name

def predictions(c):
    with torch.no_grad():
        z = c["model"](c["x"])
        p = z.softmax(1)
    fig, axes = plt.subplots(1,4,figsize=(11,3))
    for i, ax in enumerate(axes):
        ax.imshow(c["images"][i])
        ax.set_title(f"{FILES[i]}\nlabel {LABELS[i]} / prediction {int(z[i].argmax())}")
        ax.axis("off")
    savefig(c,fig,"01-inputs.png")
    return {"logits":z.tolist(), "probabilities":p.tolist(),
            "predictions":z.argmax(1).tolist(), "labels":LABELS,
            "target_probability":p[torch.arange(4),c["y"]].tolist()}

def saliency(c):
    x = c["x"].detach().clone().requires_grad_(True)
    z = c["model"](x)
    loss = F.cross_entropy(z,c["y"],reduction="mean")
    ce = torch.autograd.grad(loss,x,retain_graph=True)[0].detach()
    score = z[torch.arange(len(x)),c["y"]].sum()
    sg = torch.autograd.grad(score,x)[0].detach()
    fig,axes=plt.subplots(3,4,figsize=(11,8))
    for i in range(4):
        axes[0,i].imshow(c["images"][i])
        axes[0,i].set_title(FILES[i])
        axes[1,i].imshow(scale01(hwc(ce[i].abs())))
        axes[2,i].imshow(scale01(hwc(sg[i].abs()).max(2)),cmap="magma",vmin=0,vmax=1)
        for ax in axes[:,i]: ax.set_xticks([]);ax.set_yticks([])
    axes[0,0].set_ylabel("Input")
    axes[1,0].set_ylabel("|CE gradient|, RGB")
    axes[2,0].set_ylabel("|class-logit gradient|\nmax over RGB")
    fig.suptitle("Same image, different scalar targets; each map scaled separately")
    savefig(c,fig,"02-saliency-targets.png")
    # A two-class numerical example makes the different derivatives explicit.
    u=torch.tensor(1.,dtype=torch.float64,requires_grad=True)
    logits=torch.stack((2*u,-u)).unsqueeze(0)
    toy_ce=F.cross_entropy(logits,torch.tensor([0]))
    toy_grad=torch.autograd.grad(toy_ce,u)[0]
    return {"mean_cross_entropy":float(loss.detach()), "ce_raw_max":[float(v.abs().max()) for v in ce],
        "class_logit_raw_max":[float(v.abs().max()) for v in sg],
        "ce_l1":[float(v.abs().sum()) for v in ce],
        "score_l1":[float(v.abs().sum()) for v in sg],
        "toy":{"x":1,"logits":[2,-1],"p0":float(logits.detach().softmax(1)[0,0]),
               "class0_logit_derivative":2.0,"ce_derivative":float(toy_grad),
               "analytic_ce_derivative":3*(float(logits.detach().softmax(1)[0,0])-1)},
        "target_note":"Official code uses mean cross-entropy; score maps use each target class logit."}

def filter_activation(c, module_index=15, channel=0):
    captured={}
    def hook(module, args, out): captured["activation"]=out
    handle=c["model"].cnn[module_index].register_forward_hook(hook)
    with torch.no_grad(): c["model"](c["x"])
    handle.remove()
    all_a=captured["activation"]
    a=all_a[:,channel].detach().cpu().numpy()
    fig,axes=plt.subplots(2,4,figsize=(11,5.7))
    for i in range(4):
        axes[0,i].imshow(c["images"][i]);axes[0,i].set_title(FILES[i])
        im=axes[1,i].imshow(a[i],cmap="viridis")
        fig.colorbar(im,ax=axes[1,i],fraction=.046,pad=.04)
        for ax in axes[:,i]: ax.set_xticks([]);ax.set_yticks([])
    axes[1,0].set_ylabel("cnn[15], channel 0")
    savefig(c,fig,"03-filter-activation.png")
    return {"module_index":module_index,"module":str(c["model"].cnn[module_index]),
            "preceding_conv_index":13,"channel":channel,
            "full_shape":list(all_a.shape),"selected_shape":list(a.shape),
            "min":[float(v.min()) for v in a],"max":[float(v.max()) for v in a]}

def optimize_input(prefix, initial, steps, lr, channel=0, absolute=False, snapshots=(0,1,10,100)):
    x=initial.detach().clone().requires_grad_(True)
    optimizer=torch.optim.Adam([x],lr=lr)
    kept={0:hwc(x[0]).copy()}
    history=[]
    for step in range(steps):
        a=prefix(x)[:,channel]
        objective=a.abs().sum() if absolute else a.sum()
        history.append(float(objective.detach()))
        optimizer.zero_grad()
        (-objective).backward()
        optimizer.step()
        if step+1 in snapshots: kept[step+1]=hwc(x[0]).copy()
    with torch.no_grad():
        a=prefix(x)[:,channel]
        final=float((a.abs() if absolute else a).sum())
    history.append(final)
    return {"history":history,"snapshots":kept,
        "pixel_min":float(x.detach().min()),"pixel_max":float(x.detach().max()),
        "outside_unit_fraction":float(((x.detach()<0)|(x.detach()>1)).float().mean()),
        "steps":steps,"lr":lr,"batch":len(x),"absolute_objective":absolute}

def gradient_ascent(c):
    # This prefix produces exactly the hook target, without running later layers.
    prefix=c["model"].cnn[:16]
    start=time.perf_counter()
    colab=optimize_input(prefix,c["x"],100,.1,snapshots=(0,1,10,50,100))
    torch.manual_seed(16)
    noise=optimize_input(prefix,torch.rand(1,3,128,128),1000,.1,
                         absolute=True,snapshots=(0,1,10,100,1000))
    fig,axes=plt.subplots(2,5,figsize=(12,5.3))
    for row,(name,result) in enumerate([("Colab: photo batch",colab),("Python: uniform noise",noise)]):
        for ax,(step,arr) in zip(axes[row],result["snapshots"].items()):
            ax.imshow(scale01(arr));ax.set_title(f"step {step}");ax.set_xticks([]);ax.set_yticks([])
        axes[row,0].set_ylabel(name)
    fig.suptitle("Input optimization at cnn[15], channel 0; independently scaled for display")
    savefig(c,fig,"04-gradient-ascent-images.png")
    fig,axes=plt.subplots(1,2,figsize=(10,3.5))
    for ax,(name,r) in zip(axes,[("Photo batch (4 images, 100 updates)",colab),
                               ("Noise (1 image, 1000 updates)",noise)]):
        ax.plot(range(len(r["history"])),r["history"])
        ax.set(xlabel="Adam update",ylabel="Sum of target activation",title=name)
        ax.grid(alpha=.25)
    savefig(c,fig,"05-gradient-ascent-objective.png")
    for r in [colab,noise]:
        del r["snapshots"]
        r["initial_objective"]=r["history"][0];r["final_objective"]=r["history"][-1]
    return {"colab_photo":colab,"python_noise":noise,"seconds":time.perf_counter()-start,
            "clamped":False,"module_index":15,"channel":0,
            "display":"Per-image min-max scaling, after optimization."}

def image_segments(image):
    return slic(image,n_segments=100,compactness=1,sigma=1,start_label=0,channel_axis=-1)

def make_predictor(model, probabilities=True):
    def predict(images):
        t=torch.as_tensor(np.asarray(images),dtype=torch.float32).permute(0,3,1,2).contiguous()
        with torch.no_grad():
            z=model(t)
            return (z.softmax(1) if probabilities else z).cpu().numpy()
    return predict

def explanation_record(explanation, target, display_mask, raw_value, samples, elapsed, units):
    return {"target":target,"num_samples":samples,"segments":int(len(np.unique(explanation.segments))),
        "units":units,"model_target_value":float(raw_value),
        "local_prediction":float(np.asarray(explanation.local_pred).reshape(-1)[0]),
        "weighted_r2":float(explanation.score),"intercept":float(explanation.intercept[target]),
        "coefficients":[[int(k),float(v)] for k,v in explanation.local_exp[target]],
        "positive_display_segments":int(len(np.unique(explanation.segments[display_mask>0]))),
        "negative_display_segments":int(len(np.unique(explanation.segments[display_mask<0]))),
        "coefficient_count_above_original_005":int(sum(abs(v)>=.05 for _,v in explanation.local_exp[target])),
        "seconds":elapsed}

def plot_lime_probability(c, visuals, records):
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.7))
    fig.subplots_adjust(top=.74, bottom=.03)
    for i, ax in enumerate(axes):
        ax.imshow(np.clip(visuals[i], 0, 1))
        ax.axis("off")
        ax.set_title(f"{FILES[i]}\nclass {LABELS[i]}, R2={records[i]['weighted_r2']:.3f}")
    fig.suptitle("LIME: green positive / red negative; probability coefficient threshold 0.01", y=.98)
    savefig(c, fig, "07-lime-probability.png")

def lime_experiments(c, samples=1000):
    fig,axes=plt.subplots(1,4,figsize=(11,3))
    segments=[]
    for i,ax in enumerate(axes):
        seg=image_segments(c["images"][i]);segments.append(seg)
        ax.imshow(mark_boundaries(c["images"][i],seg))
        ax.set_title(f"{FILES[i]}\n{len(np.unique(seg))} superpixels");ax.axis("off")
    savefig(c,fig,"06-lime-segments.png")
    records=[];visuals=[];explanations=[]
    pred=make_predictor(c["model"],True)
    for i,(arr,target) in enumerate(zip(c["images"],LABELS)):
        t=time.perf_counter()
        exp=lime_image.LimeImageExplainer(random_state=16)
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            e=exp.explain_instance(arr.astype(np.float64),pred,labels=(target,),top_labels=None,
                segmentation_fn=image_segments,num_samples=samples,batch_size=10,random_seed=16)
        # Probability coefficients use a one-percentage-point display threshold.
        visual,mask=e.get_image_and_mask(target,positive_only=False,hide_rest=False,
                                        num_features=11,min_weight=.01)
        value=pred(arr[None])[0,target]
        records.append(explanation_record(e,target,mask,value,samples,time.perf_counter()-t,"probability"))
        visuals.append(visual);explanations.append(e)
        print(f"LIME probability: {FILES[i]}, samples={samples}, R2={e.score:.5f}",flush=True)
    plot_lime_probability(c, visuals, records)
    # Match seed, sampling count and superpixels; change only the response units.
    i=3;arr=c["images"][i];target=LABELS[i]
    rawpred=make_predictor(c["model"],False);t=time.perf_counter()
    explainer=lime_image.LimeImageExplainer(random_state=16)
    with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
        raw=explainer.explain_instance(arr.astype(np.float64),rawpred,labels=(target,),top_labels=None,
            segmentation_fn=image_segments,num_samples=samples,batch_size=10,random_seed=16)
    rawvisual,rawmask=raw.get_image_and_mask(target,positive_only=False,hide_rest=False,
                                           num_features=11,min_weight=.05)
    rawrec=explanation_record(raw,target,rawmask,rawpred(arr[None])[0,target],
                             samples,time.perf_counter()-t,"logit")
    fig,axes=plt.subplots(2,2,figsize=(10,8))
    for col,(title,e,visual,units) in enumerate([
        ("Class 9 probability",explanations[3],visuals[3],"Probability"),
        ("Class 9 logit (source-code response)",raw,rawvisual,"Logit")]):
        axes[0,col].imshow(np.clip(visual,0,1));axes[0,col].axis("off");axes[0,col].set_title(title)
        pairs=e.local_exp[target][:8]
        axes[1,col].barh([str(k) for k,v in pairs],[v for k,v in pairs],
                        color=["#17803d" if v>=0 else "#c92a2a" for k,v in pairs])
        axes[1,col].invert_yaxis();axes[1,col].axvline(0,color="#555",linewidth=.7)
        axes[1,col].set(xlabel=f"Local coefficient ({units})",ylabel="Superpixel ID")
    savefig(c,fig,"08-lime-response-units.png")
    fig,axes=plt.subplots(1,2,figsize=(10,3.8))
    pos=np.arange(4)
    axes[0].bar(pos-.18,[r["model_target_value"] for r in records],.36,label="CNN")
    axes[0].bar(pos+.18,[r["local_prediction"] for r in records],.36,label="Local linear fit")
    axes[0].set(xticks=pos,xticklabels=FILES,ylabel="Response (probability units)",title="At the unmasked image")
    axes[0].tick_params(axis="x",rotation=20);axes[0].legend()
    axes[1].bar(pos,[r["weighted_r2"] for r in records])
    axes[1].set(xticks=pos,xticklabels=FILES,ylabel="Weighted R2",title="Fit across sampled neighbors")
    axes[1].tick_params(axis="x",rotation=20)
    savefig(c,fig,"09-lime-local-fit.png")
    return {"probability":records,"soup_logit":rawrec,
        "settings":{"samples":samples,"batch_size":10,"random_state":16,"random_seed":16,
            "n_segments_requested":100,"compactness":1,"sigma":1,"start_label":0,
            "hide_color":None,"hidden_region_replacement":"Per-superpixel mean RGB",
            "top_labels":None,"labels":"Explicit target label","num_display_features":11,
            "probability_min_weight":.01,"logit_min_weight":.05},
        "comparison":"Identical segmentation and random mask sequence for soup; response units differ."}

def compute_gradcam(model,x,targets,module_index=36):
    captured={}
    def hook(m,a,out): captured["a"]=out
    handle=model.cnn[module_index].register_forward_hook(hook)
    x=x.detach().clone().requires_grad_(True)
    z=model(x);a=captured["a"]
    score=z[torch.arange(len(x)),torch.as_tensor(targets)].sum()
    g=torch.autograd.grad(score,a)[0]
    alpha=g.mean(dim=(2,3),keepdim=True)
    cam=(alpha*a).sum(1,keepdim=True).relu()
    resized=F.interpolate(cam,size=x.shape[-2:],mode="bilinear",align_corners=False)
    handle.remove()
    return resized[:,0].detach().numpy(),{"layer_shape":list(a.shape),
        "raw_cam_shape":list(cam.shape),"class_logits":z.detach().tolist(),
        "raw_cam_max":[float(v.max()) for v in cam.detach()],
        "raw_cam_min":[float(v.min()) for v in cam.detach()]}

def gradcam_experiments(c):
    maps,info=compute_gradcam(c["model"],c["x"],LABELS)
    fig,axes=plt.subplots(1,4,figsize=(11,3))
    for i,ax in enumerate(axes):
        ax.imshow(c["images"][i]);ax.imshow(scale01(maps[i]),cmap="turbo",alpha=.48,vmin=0,vmax=1)
        ax.set_title(f"{FILES[i]}\nGrad-CAM for class {LABELS[i]}");ax.axis("off")
    savefig(c,fig,"10-gradcam.png")
    with torch.no_grad(): top2=c["model"](c["x"][3:4]).topk(2,dim=1).indices[0].tolist()
    inp=c["x"][3:4].repeat(2,1,1,1)
    cm,ci=compute_gradcam(c["model"],inp,top2)
    fig,axes=plt.subplots(1,3,figsize=(10,3.3))
    axes[0].imshow(c["images"][3]);axes[0].set_title("Same soup image")
    for j in range(2):
        axes[j+1].imshow(c["images"][3])
        axes[j+1].imshow(scale01(cm[j]),cmap="turbo",alpha=.48,vmin=0,vmax=1)
        axes[j+1].set_title(f"Target class {top2[j]}\nraw CAM max={ci['raw_cam_max'][j]:.4g}")
    for ax in axes: ax.axis("off")
    savefig(c,fig,"11-gradcam-targets.png")
    return {"targets":LABELS,"module_index":36,"module":str(c["model"].cnn[36]),
        "preceding_conv_index":34,**info,"soup_top2":top2,"soup_comparison":ci,
        "gradient_target":"Class logit","aggregation":"ReLU(sum_k mean_hw(dz_c/dA_k) * A_k)",
        "display":"Per-image min-max scaling; bilinear upsample from 8x8 to 128x128"}

def run_all(c,lime_samples=1000):
    results={"metadata":c["metadata"]}
    started=time.perf_counter()
    for name,fn in [("predictions",predictions),("saliency",saliency),
                    ("filter_activation",filter_activation),("gradient_ascent",gradient_ascent),
                    ("lime",lambda c:lime_experiments(c,lime_samples)),("gradcam",gradcam_experiments)]:
        t=time.perf_counter();results[name]=fn(c)
        print(f"Completed {name} in {time.perf_counter()-t:.2f}s",flush=True)
        results["figures"]=c["figures"]
        (c["output"]/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
    results["seconds"]=time.perf_counter()-started
    (c["output"]/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
    return results

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",type=Path)
    parser.add_argument("--data",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--lime-samples",type=int,default=1000)
    parser.add_argument("--threads",type=int,default=4)
    args=parser.parse_args()
    c=make_context(args.checkpoint,args.output,args.data,args.threads)
    results=run_all(c,args.lime_samples)
    print(json.dumps({"figures":len(results["figures"]),"seconds":results["seconds"],
        "predictions":results["predictions"]["predictions"],"output":str(c["output"])},ensure_ascii=False))
if __name__=="__main__":
    main()
