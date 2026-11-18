"""Render the fixed CPU/GPU timing records; no timed work is repeated."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from PIL import Image

def make(root, folder):
    root=Path(root);folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    cpu=json.loads((root/"cpu-benchmark/results.json").read_text(encoding="utf-8"))
    gpu=json.loads((root/"gpu-benchmark/results.json").read_text(encoding="utf-8"))
    plt.rcParams.update({"font.family":["Microsoft JhengHei","DejaVu Sans"],"font.size":14,"axes.titlesize":19,"axes.unicode_minus":False})
    fig,axs=plt.subplots(1,2,figsize=(12,5.4),layout="constrained")
    for ax,dt in zip(axs,["float32","float64"]):
        c=[x for x in cpu["squares"] if x["dtype"]==dt]
        g=[x for x in gpu["squares"] if x["dtype"]==dt]
        xs=np.arange(len(g));ns=[x["n"] for x in g]
        for rows,key,lo,hi,color,marker,label in [
          (c,"median_ms","min_ms","max_ms","#2563eb","o","CPU 單執行緒"),
          (g,"resident_median_ms","resident_min_ms","resident_max_ms","#059669","s","GPU 資料已就位"),
          (g,"round_trip_median_ms","round_trip_min_ms","round_trip_max_ms","#d97706","^","GPU 含往返傳輸")]:
            ys=[q[key] for q in rows]
            ax.plot(xs,ys,color=color,marker=marker,lw=2,label=label)
            ax.fill_between(xs,[q[lo] for q in rows],[q[hi] for q in rows],color=color,alpha=.12)
        ax.set_yscale("log");ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f"{v:g}"))
        ax.set_xticks(xs,ns);ax.set_xlabel("方陣邊長 n");ax.set_ylabel("每次乘法（毫秒，中位數）")
        ax.set_title(dt);ax.grid(axis="y",alpha=.2)
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=3,frameon=False)
    p=folder/"27-cpu-gpu-scope.png";fig.savefig(p,dpi=150,bbox_inches="tight",pad_inches=.22);plt.close(fig)
    with Image.open(p) as im:w,h=im.size
    item={"file":p.as_posix(),"name":"27-cpu-gpu-scope","title":"相同輸入的 CPU／GPU 與資料傳輸耗時","width":w,"height":h}
    invp=folder/"inventory.json";inv=json.loads(invp.read_text(encoding="utf-8")) if invp.exists() else []
    inv=[x for x in inv if x["name"]!=item["name"]]+[item]
    invp.write_text(json.dumps(inv,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return item
if __name__=="__main__":
    print(json.dumps(make("experiments/output/matrix-multiplication-2016","assets/figures/matrix-multiplication-2016"),ensure_ascii=False))
