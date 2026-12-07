from pathlib import Path
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from historical_reference import resolve_condition, generate

ROOT=Path(__file__).resolve().parent

def run():
    torch.set_num_threads(4)
    inputs=["red hair","black eyes","aqua eyes purple hair"]
    resolved=[resolve_condition(text) for text in inputs]
    full=[f"{hair} hair {eyes} eyes" for hair,eyes in resolved]
    noise=torch.randn(5,100,1,1,generator=torch.Generator().manual_seed(20171214))
    arrays=[]; records=[]
    for original,expanded in zip(inputs,full):
        a=generate([original]*5,noise,100)
        b=generate([expanded]*5,noise,100)
        arrays.append(a)
        records.append({"input":original,"resolved":expanded,
                        "partial_vs_explicit_max_difference":float(np.max(np.abs(a-b)))})
    fig,axes=plt.subplots(3,5,figsize=(11,7.4),layout="constrained")
    for i in range(3):
        for j in range(5):
            ax=axes[i,j];ax.imshow(arrays[i][j],interpolation="nearest")
            ax.set_xticks([]);ax.set_yticks([])
            if i==0:ax.set_title(f"Noise {j+1}",fontsize=10)
            if j==0:ax.set_ylabel(inputs[i]+"\n"+full[i],fontsize=9)
    fig.suptitle("Original inference rule: fill an omitted color with its most frequent partner",fontsize=12)
    figdir=ROOT/"figures";figdir.mkdir(exist_ok=True)
    fig.savefig(figdir/"historical-05-partial-conditions.png",dpi=150)
    plt.close(fig)
    result={"checkpoint":100,"seed":20171214,"images":15,"records":records,
            "rule_source":"reference_assets/original_generate.py; original-color-frequency.json"}
    out=ROOT/"reference_outputs";out.mkdir(exist_ok=True)
    (out/"partial-conditions.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    np.savez_compressed(out/"partial-conditions-arrays.npz",images=np.asarray(arrays))
    return result

if __name__=="__main__":
    print(json.dumps(run(),ensure_ascii=False,indent=2))
