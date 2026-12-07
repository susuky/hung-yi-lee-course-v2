"""Draw the two measured examples used by the RAG handout."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[2]
OUT=PROJECT/"assets/diagrams/morning-rag2025"
OUT.mkdir(parents=True,exist_ok=True)
font=FontProperties(fname=r"C:\Windows\Fonts\msjh.ttc")
plt.rcParams["font.family"]=font.get_name()
plt.rcParams["axes.unicode_minus"]=False
plt.rcParams.update({"font.size":14,"axes.spines.top":False,"axes.spines.right":False})
def finish(fig,name):
    fig.savefig(OUT/(name+".png"),dpi=150,facecolor="#f7f5ef",bbox_inches="tight")
    with Image.open(OUT/(name+".png")) as im:im.convert("RGB").save(OUT/(name+".webp"),quality=90)
    plt.close(fig)
    print("FIGURE",str((OUT/(name+".webp")).relative_to(PROJECT)),flush=True)

data=json.loads((ROOT/"output/evidence-coverage.json").read_text(encoding="utf-8"))
vals=[]
for setting in data["results"]:
    case=next(c for c in setting["cases"] if c["public_index_zero_based"]==20)
    vals.append([case["methods"][m]["smallest_top_k_covering_all_selected_evidence"] for m in ["bm25","dense","rrf"]])
fig,ax=plt.subplots(figsize=(11.2,5.8),facecolor="#f7f5ef")
ax.set_facecolor("#f7f5ef")
y=[0,1,2]
for off,values,color,label in [(-.18,vals[0],"#376997","512 字元一段，stride 512"),(.18,vals[1],"#23836d","512 字元一段，stride 384")]:
    bars=ax.barh([v+off for v in y],values,height=.29,color=color,label=label)
    for bar,value in zip(bars,values):ax.text(value+.15,bar.get_y()+bar.get_height()/2,f"前 {value} 段",va="center",fontsize=14,color="#173842")
ax.set_yticks(y,["BM25","E5-small","RRF"])
ax.invert_yaxis();ax.set_xlim(0,16);ax.set_xticks([0,2,4,6,8,10,12,14,16])
ax.set_xlabel("依排名取前 K 段；數字越小，所需內容越早齊備")
ax.grid(axis="x",alpha=.16);ax.set_axisbelow(True)
ax.set_title("劉姥姥題：兩組證據要取到第幾段才齊全？",loc="left",fontsize=21,pad=23,fontweight="bold")
ax.legend(loc="lower right",frameon=False,fontsize=12)
fig.text(.08,.015,"證據：周瑞家的引見 ＋ 二十兩銀子／一吊錢及用途。2025 HW2 前 16 回，公開題索引 20。",fontsize=11,color="#44565c")
fig.subplots_adjust(bottom=.20,left=.13,right=.96,top=.83)
finish(fig,"evidence-depth")

probe=json.loads((ROOT/"output/tokenizer-boundary-example.json").read_text(encoding="utf-8"))
fig,axes=plt.subplots(2,1,figsize=(11.2,5.4),facecolor="#f7f5ef")
labels=[("E5 tokenizer 輸入",probe["encoded_token_count"],probe["full_token_count"],"tokens"),
        ("原文片段",probe["last_visible_character_offset_in_original_chunk"],probe["size_characters"],"字元")]
for ax,(label,visible,total,unit) in zip(axes,labels):
    ax.set_facecolor("#f7f5ef")
    ax.barh([0],[visible],color="#376997",height=.48)
    ax.barh([0],[total-visible],left=[visible],color="#d78870",height=.48)
    ax.text(visible/2,0,f"{visible} {unit}",color="white",ha="center",va="center",fontsize=18,fontweight="bold")
    ax.text(visible+(total-visible)/2,0,f"{total-visible} {unit}",color="#3b221c",ha="center",va="center",fontsize=18,fontweight="bold")
    ax.set_xlim(0,total);ax.set_ylim(-.55,.55);ax.set_yticks([])
    ax.set_xticks([0,visible,total]);ax.set_title(label,loc="left",fontsize=15)
    for spine in ["top","right","left"]:ax.spines[spine].set_visible(False)
fig.suptitle("切成 1,024 字元後，向量模型讀到哪裡？",x=.08,ha="left",fontsize=21,fontweight="bold")
fig.text(.08,.055,"藍色：進入模型的部分　　橘色：超過 512 tokens 的部分",fontsize=13,color="#334951")
fig.text(.08,.015,"實際原文 char-89088，第 14 回。941 tokens 已含 passage: 前綴與特殊 tokens。",fontsize=11,color="#44565c")
fig.subplots_adjust(top=.80,bottom=.20,hspace=.90,left=.08,right=.96)
finish(fig,"tokenizer-boundary")
