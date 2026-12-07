"""Draw the figures from current HW0 inputs and results."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
LAB=Path(__file__).resolve().parent
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,
                     "axes.spines.right":False,"figure.facecolor":"white"})

def draw_grid(ax,a,title,cmap="YlGnBu"):
    a=np.asarray(a)
    lo,hi=float(a.min()),float(a.max())
    image=ax.imshow(a,cmap=cmap,vmin=lo,vmax=hi if hi>lo else lo+1,interpolation="nearest")
    for r in range(a.shape[0]):
        for c in range(a.shape[1]):
            frac=(float(a[r,c])-lo)/(hi-lo) if hi>lo else 0
            ax.text(c,r,str(a[r,c]),ha="center",va="center",
                    color=("white" if frac<.45 else "#17232d") if cmap=="gray" else ("white" if frac>.55 else "#17232d"),fontsize=14)
    ax.set_xticks(range(a.shape[1]));ax.set_yticks(range(a.shape[0]))
    ax.set_xlabel("column c (zero-based)");ax.set_ylabel("row r")
    ax.set_title(title,pad=12)
    ax.set_xticks(np.arange(-.5,a.shape[1],1),minor=True)
    ax.set_yticks(np.arange(-.5,a.shape[0],1),minor=True)
    ax.grid(which="minor",color="white",linewidth=2)
    ax.tick_params(which="minor",bottom=False,left=False)
    return image

def draw_rgb(ax,a,title):
    a=np.asarray(a,dtype=np.uint8)
    ax.imshow(a,interpolation="nearest")
    for r in range(a.shape[0]):
        for c in range(a.shape[1]):
            pix=a[r,c,:3].astype(float)
            luminance=float(pix@[.2126,.7152,.0722])
            ax.text(c,r,",".join(str(int(x)) for x in a[r,c]),ha="center",va="center",
                    color="black" if luminance>135 else "white",fontsize=9,
                    bbox={"facecolor":"white" if luminance>135 else "black","alpha":.15,"edgecolor":"none"})
    ax.set_xticks(range(a.shape[1]));ax.set_yticks(range(a.shape[0]))
    ax.set_title(title,pad=11);ax.set_xlabel("x / column");ax.set_ylabel("y / row")

def build(examples=None,original=None,arrays=None,pil=None,output_dir=None):
    e=examples if examples is not None else json.loads((LAB/"results.json").read_text())["groups"]
    r=original if original is not None else json.loads((LAB/"original-output/original-results.json").read_text())
    a=arrays if arrays is not None else dict(np.load(LAB/"original-output/arrays.npz"))
    p=pil if pil is not None else json.loads((LAB/"pil-output/pil-results.json").read_text())
    out=Path(output_dir) if output_dir else LAB
    out.mkdir(parents=True,exist_ok=True)
    paths=[]
    def save(fig,name):
        fig.tight_layout(pad=1.4);dst=out/name;fig.savefig(dst,dpi=160,bbox_inches="tight")
        plt.close(fig)
        with Image.open(dst) as im: wh=list(im.size)
        paths.append({"path":str(dst),"size":wh})
    data=np.asarray(a["matrix"]);col=int(r["chosen_column"])
    fig,ax=plt.subplots(figsize=(14,3.5));ax.axis("off")
    top=data[:5]
    labels=[str(j) for j in range(data.shape[1])]
    table=ax.table(cellText=[[format(x,".3f") for x in row] for row in top],
                   colLabels=labels,rowLabels=[str(i) for i in range(len(top))],
                   cellLoc="center",loc="center")
    table.auto_set_font_size(False);table.set_fontsize(10);table.scale(1,2.15)
    for (i,j),cell in table.get_celld().items():
        cell.set_edgecolor("#d6e1e7")
        if i==0:cell.set_facecolor("#ecf0f2")
        if j==col:cell.set_facecolor("#146c94");cell.get_text().set_color("white")
    ax.set_title(f"Original data: row 0..4 / column {col} highlighted\nRows and columns are zero-based",pad=28)
    save(fig,"01-column-index.png")
    values=data[:,col];sorted_values=np.sort(values)
    fig,axs=plt.subplots(1,2,figsize=(11,4.1),sharey=True)
    axs[0].plot(np.arange(len(values)),values,".",ms=3,color="#317899")
    axs[1].plot(np.arange(len(values)),sorted_values,lw=1.7,color="#b45309")
    axs[0].set_title("Before sorting");axs[1].set_title("After sorting")
    axs[0].set_xlabel("Original row index");axs[1].set_xlabel("Sorted position")
    axs[0].set_ylabel(f"Value in column {col}")
    for ax in axs:ax.grid(alpha=.2)
    fig.suptitle(f"{len(values)} values / {len(np.unique(values))} distinct values",y=1.02)
    save(fig,"02-sort-all500.png")
    g=e["rotation_matrix"];fig,axs=plt.subplots(2,2,figsize=(9.2,7.2))
    for ax,key,title in zip(axs.ravel(),["input","left_right","up_down","rotate180"],
                            ["Input","Left-right only","Up-down only","Both axes: 180 degrees"]):
        draw_grid(ax,g[key],title)
    save(fig,"03-rotation-grid.png")
    fig,axs=plt.subplots(1,2,figsize=(10.6,5.5))
    for ax,pixels,title in zip(axs,[a["original_pixels"],a["rotated_pixels"]],
                               ["Original input","ans2.png: 180 degrees"]):
        ax.imshow(pixels,cmap="gray",vmin=0,vmax=255,interpolation="nearest")
        ax.set_title(title);ax.axis("off")
    save(fig,"04-original-rotation.png")
    g=e["color_channels"];fig,axs=plt.subplots(1,3,figsize=(13.5,4.0))
    for ax,key,title in zip(axs,["rgb","rotated_rgb","all_axes_flipped_rgb"],
                            ["Original RGB","Reverse spatial axes","Reverse all axes: channels swap"]):
        draw_rgb(ax,g[key],title)
    save(fig,"05-rgb-channels.png")
    g=e["odd_and_even"];fig,axs=plt.subplots(2,2,figsize=(10,7.2))
    for ax,key,title in zip(axs.ravel(),["odd","odd_rotated","even","even_rotated"],
                            ["Odd shape: input","Odd shape: rotated","Even shape: input","Even shape: rotated"]):
        draw_grid(ax,g[key],title)
    save(fig,"06-center-pixels.png")
    fig,axs=plt.subplots(2,2,figsize=(10.4,6.6))
    draw_rgb(axs[0,0],p["created_rgb"]["before_pixels"],"Image.new: white RGB image")
    draw_rgb(axs[0,1],p["created_rgb"]["after_pixels"],"After six putpixel calls")
    draw_grid(axs[1,0],p["created_gray"]["pixels"],"L mode: putpixel((1,0), 1)",cmap="gray")
    draw_rgb(axs[1,1],p["rgb_scale"]["pixels"],"RGB values use 0..255")
    save(fig,"07-pil-create-save.png")
    (out/"figure-files.json").write_text(json.dumps(paths,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return paths

if __name__=="__main__":
    print(json.dumps(build(),ensure_ascii=False))
