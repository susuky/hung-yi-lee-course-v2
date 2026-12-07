from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def draw(config,result,variant,folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    paths={}
    h=config["L01"]["homework"];excluded=min(range(len(h)),key=lambda i:h[i])
    fig,ax=plt.subplots(figsize=(7,3.7))
    bars=ax.bar(range(1,7),h,color=["#aab4bc" if i==excluded else "#147d92" for i in range(6)])
    ax.set(xlabel="Homework",ylabel="Score",xticks=range(1,7),ylim=(0,max(110,max(h)*1.15)),title="Keep the five highest homework scores")
    ax.bar_label(bars,padding=4);ax.spines[["top","right"]].set_visible(False);fig.tight_layout()
    p=folder/f"L01-{variant}.png";fig.savefig(p,dpi=150);plt.close(fig);paths["L01"]=str(p)
    c=config["L05"];xx=np.linspace(c["lo"],c["hi"],300)
    ff=np.polynomial.polynomial.polyval(xx,c["f"]);gg=np.polynomial.polynomial.polyval(xx,c["g"])
    hh=c["a"]*ff+c["b"]*gg
    fig,axs=plt.subplots(1,2,figsize=(8,3.5))
    axs[0].plot(xx,ff,label="f");axs[0].plot(xx,gg,label="g");axs[0].plot(xx,hh,label="a f + b g",lw=2)
    axs[0].set(xlabel="x",ylabel="Function value",title="Combine whole functions");axs[0].legend()
    axs[1].plot(xx,hh,color="#147d92");axs[1].fill_between(xx,0,hh,where=hh>=0,color="#147d92",alpha=.3)
    axs[1].fill_between(xx,0,hh,where=hh<0,color="#dc6650",alpha=.3)
    axs[1].axhline(0,color="#354751",lw=.8);axs[1].set(xlabel="x",ylabel="a f(x) + b g(x)",title="Signed integral = "+result["L05"]["integral_h"]["exact"])
    for ax in axs:ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout();p=folder/f"L05-{variant}.png";fig.savefig(p,dpi=150);plt.close(fig);paths["L05"]=str(p)
    z=result["L06"]["direct_DFT"];n=len(z);k=np.arange(n)
    fig,axs=plt.subplots(1,2,figsize=(8,3.5))
    axs[0].stem(k,result["L06"]["combined_samples"]);axs[0].set(xlabel="Sample t",ylabel="a x[t] + b y[t]",xticks=k,title="Combined samples")
    axs[1].bar(k-.18,[v["real"] for v in z],width=.36,label="Real");axs[1].bar(k+.18,[v["imag"] for v in z],width=.36,label="Imaginary")
    axs[1].axhline(0,color="#354751",lw=.8);axs[1].set(xlabel="Frequency index k",ylabel="DFT coefficient",xticks=k,title="Unnormalized forward DFT");axs[1].legend()
    for ax in axs:ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout();p=folder/f"L06-{variant}.png";fig.savefig(p,dpi=150);plt.close(fig);paths["L06"]=str(p)
    return paths

if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    for variant in ["default", "custom"]:
        config = json.loads((base / "data" / f"input-{variant}.json").read_text(encoding="utf-8"))
        result = json.loads((base / "data" / f"output-{variant}.json").read_text(encoding="utf-8"))
        paths = draw(config, result, variant, base / "figures")
        print(variant, *paths.values(), sep="\n")
