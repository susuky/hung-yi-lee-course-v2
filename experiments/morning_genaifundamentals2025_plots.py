from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import PercentFormatter
D=Path("experiments/output/morning-genaifundamentals2025")
d=json.loads((D/"mechanics.json").read_text(encoding="utf-8"))
out=Path("assets/experiments/morning-genaifundamentals2025");out.mkdir(parents=True,exist_ok=True)
font=FontProperties(fname="C:/Windows/Fonts/msjh.ttc")
plt.rcParams.update({"font.family":font.get_name(),"font.size":13,"axes.unicode_minus":False,"figure.facecolor":"#fbfaf7","axes.facecolor":"#fbfaf7","text.color":"#233448","axes.labelcolor":"#233448","xtick.color":"#233448","ytick.color":"#233448"})
colors=["#247e78","#b45a3e","#6684a5"]
for key,title,sub,keyname in [
 ("sampling","同樣的分數，temperature 改變抽中的比例","四個候選 token 的 logits 固定為 [2, 1, 0, -1]。","temperature"),
 ("top_k","top-k 先決定哪些 token 能參加抽籤","temperature 固定為 1；刪除其餘候選後，保留的機率重新加總為 100%。","k")
]:
 fig,axes=plt.subplots(1,3,figsize=(13.4,5.0),sharey=True)
 fig.suptitle(title,x=.075,ha="left",fontsize=23,fontweight="bold",y=.98)
 for ax,row,color in zip(axes,d[key],colors):
  vals=row["probabilities"]
  ax.bar(["A","B","C","D"],vals,color=color,width=.6)
  ax.set_ylim(0,1.16)
  ax.yaxis.set_major_formatter(PercentFormatter(1))
  ax.set_title(f'{keyname} = {row[keyname]}',pad=15,fontsize=16)
  for i,v in enumerate(vals):ax.text(i,v+.035,f"{100*v:.1f}%",ha="center",va="bottom",fontsize=13)
  ax.set_xlabel("候選 token")
  ax.spines[["top","right"]].set_visible(False)
  ax.grid(axis="y",alpha=.15);ax.set_axisbelow(True)
 fig.text(.075,.025,sub,fontsize=13)
 fig.subplots_adjust(top=.76,bottom=.18,left=.075,right=.98,wspace=.25)
 fig.savefig(out/f"{key}.png",dpi=140);plt.close(fig)
print("plots",list(str(p) for p in out.glob("*.png")))
