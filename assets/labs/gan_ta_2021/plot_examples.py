"""Draw the current numerical results. Every figure is recomputed from results."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def plot_example(key,config,results):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    if key=="G01":
        a=results["G01_generator_chain_rule"]
        fig,ax=plt.subplots(figsize=(7.5,3.8),layout="constrained")
        labels=["Through T","G sees raw image","Detach T"]
        values=[a["gradient"],a["no_augmentation"]["gradient"],0]
        bars=ax.barh(labels,values,color=["#047c89","#bd6b32","#8a929a"])
        span=max(max(abs(v) for v in values),0.1)
        ax.set_xlim(min(values)-0.28*span,max(values)+0.20*span)
        for bar,v in zip(bars,values):
            ax.text(v-0.03*span if v<0 else v+0.03*span,bar.get_y()+bar.get_height()/2,
                    f"{v:.6f}",ha="right" if v<0 else "left",va="center")
        ax.axvline(0,color="#35435c",lw=.8)
        ax.set_xlabel("d loss / d theta")
        ax.set_title("G01 | Gradients along three paths")
        ax.invert_yaxis()
    elif key=="G03":
        p=config["color"];a=results["G03_color"]
        fig,axes=plt.subplots(1,4,figsize=(10.4,3.2),layout="constrained")
        for ax,title,v in zip(axes,["Input","Brightness","Saturation","Contrast"],[p["x"],a["after_brightness"],a["after_saturation"],a["after_contrast"]]):
            rgb=np.asarray(v).transpose(1,2,0)
            ax.imshow(np.clip(rgb,0,1));ax.set_title(title);ax.set_xticks([]);ax.set_yticks([])
            for i in range(rgb.shape[0]):
                for j in range(rgb.shape[1]):
                    dark=rgb[i,j].mean()<.45
                    ax.text(j,i,"\n".join(f"{z:.3f}" for z in rgb[i,j]),ha="center",va="center",fontsize=9,
                            color="white" if dark else "black",bbox={"facecolor":"black" if dark else "white","alpha":.35,"edgecolor":"none","pad":1})
        fig.suptitle("G03 | Numbers keep full values; display colors use [0, 1]",fontsize=11)
    elif key=="G04":
        p=config["cr"];a=results["G04_consistency_update"]
        fig,axes=plt.subplots(1,2,figsize=(9,3.8),layout="constrained")
        positions=np.arange(len(p["w"]))
        for j,(field,label,color) in enumerate([("adversarial_weight_gradient","Hinge","#047c89"),("weighted_consistency_weight_gradient","lambda x CR","#bd6b32"),("total_weight_gradient","Total","#35435c")]):
            axes[0].bar(positions+(j-1)*.24,a[field],width=.24,label=label,color=color)
        axes[0].set_xticks(positions,[f"w{i+1}" for i in positions]);axes[0].set_ylabel("Gradient");axes[0].legend(fontsize=9)
        before,after=a["before"],a["after"]
        axes[1].bar(["Before","After"],[before["hinge"],after["hinge"]],label="Hinge",color="#047c89")
        axes[1].bar(["Before","After"],[before["weighted_consistency"],after["weighted_consistency"]],
                    bottom=[before["hinge"],after["hinge"]],label="lambda x CR",color="#bd6b32")
        axes[1].set_ylabel("Discriminator loss");axes[1].set_ylim(0,max(before["total"],after["total"])*1.35);axes[1].legend(fontsize=9)
        fig.suptitle("G04 | One update combines both gradients")
    elif key=="G05":
        rows=results["G05_transgan_shapes"]["generator_stages"]
        fig,axes=plt.subplots(1,2,figsize=(8.5,3.5),layout="constrained")
        labels=[f'{r["side"]} x {r["side"]}' for r in rows]
        axes[0].bar(labels,[r["feature_elements"] for r in rows],color="#047c89")
        axes[0].set_title("Feature elements")
        axes[1].bar(labels,[r["attention_scores_per_head"] for r in rows],color="#bd6b32")
        axes[1].set_title("Attention scores per head");axes[1].set_yscale("log")
        fig.suptitle("G05 | Fixed feature count, growing attention")
    elif key=="G07":
        p=config["attention"];a=results["G07_local_attention"]
        fig,axes=plt.subplots(1,2,figsize=(8,3.8),layout="constrained")
        vmax=max(a["local_weights"]+a["global_weights"])
        for ax,field,title in zip(axes,["local_weights","global_weights"],["Local neighborhood","Global attention"]):
            grid=np.asarray(a[field]).reshape(p["side"],p["side"])
            ax.imshow(grid,vmin=0,vmax=vmax,cmap="Blues")
            for i in range(p["side"]):
                for j in range(p["side"]):
                    ax.text(j,i,f"{grid[i,j]:.3f}",ha="center",va="center",fontsize=9,color="white" if grid[i,j]>.65*vmax else "black")
            ax.scatter([p["query"][1]],[p["query"][0]],s=500,facecolors="none",edgecolors="#bd6b32",lw=2)
            ax.set_xticks([]);ax.set_yticks([]);ax.set_title(title)
        fig.suptitle("G07 | Same scores, different allowed keys; circle = query")
    else:
        raise ValueError(key)
    plt.close(fig)
    return fig
