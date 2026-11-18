"""Refine only the HW9 CNN integral, keeping model/input/baseline/target fixed."""
from __future__ import annotations
import json
import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from explainable_ai_workshop import ROOT, OUT, FIG, load_official_classifier, load_rgb


def main():
    torch.set_num_threads(2)
    report=json.loads((OUT/"checks.json").read_text(encoding="utf-8"))
    model,epoch=load_official_classifier()
    row=report["cnn"]["predictions"][0]
    x=load_rgb(ROOT/row["path"])
    target=report["cnn"]["attribution_target"]
    baseline=torch.zeros_like(x)
    with torch.no_grad():
        start=float(model(baseline)[0,target])
        end=float(model(x)[0,target])
    difference=end-start
    assert abs(difference-report["cnn"]["ig"][0]["output_difference"])<1e-6
    assert target==row["prediction"] and not model.training
    started=time.perf_counter()
    fine_steps=512
    grids=[128,256,512]
    integrals={m:torch.zeros_like(x,dtype=torch.float64) for m in grids}
    alphas=[];scores=[];directional=[]
    for i in range(fine_steps+1):
        alpha=i/fine_steps
        point=(baseline+alpha*(x-baseline)).detach().requires_grad_(True)
        score=model(point)[0,target]
        gradient,=torch.autograd.grad(score,point)
        g=gradient.detach().double()
        for m in grids:
            if i%(fine_steps//m)==0:
                integrals[m]+=g*(.5 if i in (0,fine_steps) else 1.)
        alphas.append(alpha);scores.append(float(score.detach()))
        directional.append(float((g*(x-baseline).double()).sum()))
        if i%128==0:
            print(json.dumps({"integral_grid":i,"of":fine_steps}),flush=True)
    rows=[];attrs={}
    for m in grids:
        attrs[m]=(x-baseline).double()*integrals[m]/m
        total=float(attrs[m].sum())
        rows.append({"steps":m,"attribution_sum":total,"output_difference":difference,
                     "absolute_residual":abs(total-difference)})
    raw=np.load(OUT/"cnn-attributions.npz")
    old=raw["ig"][0].sum(0);new=attrs[512][0].sum(0).numpy()
    limit=max(float(np.quantile(np.abs(np.stack([old,new])),.99)),1e-12)
    fig,axes=plt.subplots(1,3,figsize=(13,3.8))
    axes[0].plot(alphas,scores);axes[0].set_xlabel("Path alpha")
    axes[0].set_ylabel("Class-5 logit");axes[0].set_title("Same black-to-image path")
    for ax,values,steps in [(axes[1],old,64),(axes[2],new,512)]:
        im=ax.imshow(values,cmap="RdBu_r",vmin=-limit,vmax=limit)
        ax.set_title(f"Signed IG; {steps} intervals");ax.axis("off")
    fig.colorbar(im,ax=axes[1:].tolist(),shrink=.7)
    fig.savefig(FIG/"ig-refinement.png",dpi=150,bbox_inches="tight");plt.close(fig)
    np.savez_compressed(OUT/"ig-refinement.npz",alpha=alphas,scores=scores,
                        directional_derivative=directional,ig512=attrs[512].numpy())
    result={"source":"experiments/explainable_ai_workshop.py",
            "input":row["path"],"checkpoint_epoch":epoch,"target":target,
            "score_kind":"logit","baseline":"all zeros in [0,1] RGB input",
            "device":"cpu","threads":2,"model_eval":not model.training,
            "forward_gradient_dtype":"float32","quadrature_accumulator_dtype":"float64",
            "fine_grid_points":513,"baseline_score":start,"image_score":end,
            "output_difference":difference,"previous":report["cnn"]["ig"],"refined":rows,
            "model_parameter_gradients":sum(p.grad is not None for p in model.parameters()),
            "elapsed_seconds":time.perf_counter()-started}
    assert result["model_parameter_gradients"]==0
    (OUT/"ig-refinement.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
