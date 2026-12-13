from pathlib import Path
import json
import textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, MaxNLocator
from PIL import Image

FONT=next((font_manager.FontProperties(fname=str(p)).get_name() for p in [Path("C:/Windows/Fonts/msjh.ttc"),Path("C:/Windows/Fonts/msjhbd.ttc")] if p.exists()),"DejaVu Sans")
plt.rcParams.update({"font.family":FONT,"axes.unicode_minus":False,"font.size":13,"axes.titlesize":15,"figure.facecolor":"#f7f9fc","axes.facecolor":"white"})
BLUE="#2266b3"; ORANGE="#d7791b"; GREEN="#24806a"; RED="#b64d58"; PURPLE="#7654a4"
COLORS=[BLUE,ORANGE,GREEN,PURPLE,RED]
def a(p,key):return np.asarray(p["arrays"][key],dtype=float).reshape(p["shapes"][key])
def finish(fig,title):
    fig.suptitle(title,fontsize=19,fontweight="bold",y=.99)
    fig.tight_layout(rect=[.01,.01,.99,.90],w_pad=3,h_pad=3)
    return fig
def table(ax,rows,title,columns=None,font_size=14):
    ax.axis("off");ax.set_title(title,pad=16)
    if not rows:
        ax.text(.5,.5,"沒有列",ha="center",va="center",transform=ax.transAxes,fontsize=17);return
    shown=rows[:12]
    tab=ax.table(cellText=[[str(x) for x in row] for row in shown],colLabels=columns,
                 loc="center",cellLoc="center",bbox=[0,.08,1,.74])
    tab.auto_set_font_size(False);tab.set_fontsize(font_size)
    for (r,c),cell in tab.get_celld().items():
        cell.set_edgecolor("#d4e0eb")
        if columns is not None and r==0:
            cell.set_facecolor("#26485f");cell.set_text_props(color="white",weight="bold")
        else:
            cell.set_facecolor("#edf3f9" if c%2==0 else "white")
    if len(rows)>12:ax.text(.5,.015,"表格顯示前 12 列；完整數值已保存。",ha="center",transform=ax.transAxes,fontsize=10)

def notation_plot(p):
    fig,axes=plt.subplots(1,2,figsize=(13.3,5.6))
    d,m=p["info"]["d"],p["info"]["m"]
    table(axes[0],[["作業","d",d],["概念片","m",m],["矩陣差","G_d - G_m","全零"]],
          "同一個混合比例",["寫法","參數","值"],15)
    correct=a(p,"next_correct").ravel();wrong=a(p,"next_if_m_equals_d").ravel()
    k=min(len(correct),12);x=np.arange(k)
    axes[1].bar(x-.19,correct[:k],.36,label="d 的正確對照",color=BLUE)
    axes[1].bar(x+.19,wrong[:k],.36,label="把 m 也填成 d",color=ORANGE)
    axes[1].set_xticks(x,[str(i) for i in x]);axes[1].set_xlabel("網頁 ID")
    axes[1].set_ylabel("第一輪分數");axes[1].set_title("兩種設定的第一輪分數")
    axes[1].legend(loc="upper right",fontsize=11)
    upper=max(float(correct.max()),float(wrong.max()),.01)
    axes[1].set_ylim(0,upper*1.3);axes[1].yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:g}"))
    if len(correct)>k:axes[1].text(.5,-.22,"圖中顯示前 12 個 ID",ha="center",transform=axes[1].transAxes,fontsize=11)
    return finish(fig,"d 沿連結，m 跳頁：m = 1 - d")

def program_plot(p):
    fig,axes=plt.subplots(1,2,figsize=(13.8,5.8))
    order=a(p,"ordering").ravel()
    if p["info"]["filled_todo"]:
        h=a(p,"history");steps=len(h)-1
        visible=np.argsort(-h[-1],kind="stable")[:min(h.shape[1],6)]
        for j in visible:
            axes[0].plot(np.arange(len(h)),h[:,j],label=f"ID {j}",lw=2.2,marker="o" if len(h)==1 else None)
        axes[0].set_xlabel("更新次數");axes[0].set_ylabel("分數")
        axes[0].set_title(f"從均勻起點更新 {steps} 次")
        axes[0].xaxis.set_major_locator(MaxNLocator(integer=True,nbins=6))
        if steps==0:axes[0].set_xlim(-.5,.5);axes[0].set_xticks([0])
        axes[0].legend(fontsize=10,ncol=2)
        score=a(p,"final_score").ravel()
        rows=[[k+1,int(i),f"{score[int(i)]:.8f}"] for k,i in enumerate(order)]
        table(axes[1],rows,"寫進 JSON 的先後順序",["位置","網頁 ID","分數"],14)
        title="填入 TODO 後，分數與 ID 排序都有了"
    else:
        axes[0].axis("off")
        axes[0].text(.5,.65,"initial_vector 已建立",ha="center",transform=axes[0].transAxes,fontsize=20)
        axes[0].text(.5,.46,"TODO 尚未執行分數更新",ha="center",transform=axes[0].transAxes,fontsize=18,color=ORANGE)
        rows=[[k+1,str(v)] for k,v in enumerate(order)]
        table(axes[1],rows,"原模板實際寫出的內容",["位置","輸出值"],16)
        title="模板的排序陣列仍保留初始化的零"
    return finish(fig,title)

def sorting_plot(p):
    values=a(p,"scores").ravel()
    first=a(p,"stable_order").ravel().astype(int)
    second=a(p,"reverse_ascending_order").ravel().astype(int)
    fig,axes=plt.subplots(1,3,figsize=(14.5,5.8))
    table(axes[0],[[i,f"{v:g}"] for i,v in enumerate(values)],"原 ID 與分數",["ID","分數"],15)
    table(axes[1],[[i+1,j,f"{values[j]:g}"] for i,j in enumerate(first)],
          "對負分數做 stable 排序",["位置","ID","分數"],14)
    table(axes[2],[[i+1,j,f"{values[j]:g}"] for i,j in enumerate(second)],
          "先升冪，再整份反轉",["位置","ID","分數"],14)
    return finish(fig,"同分時，整份反轉也會反轉 ID 的先後")

def directory_plot(p,others=None):
    cases=[p] if others is None else list(others)
    fig,axes=plt.subplots(len(cases),1,figsize=(13.5,3.3*len(cases)+1),squeeze=False)
    for ax,q in zip(axes[:,0],cases):
        info=q["info"];params=q["parameters"];flags=a(q,"flags").ravel().astype(int)
        title=("從 MyDrive 開始" if params["start_location"]=="parent" else "已在作業資料夾內")
        title+="；"+("使用完整路徑" if params["use_absolute"] else "使用相對路徑")
        ax.axis("off");ax.set_title(title,fontsize=15,pad=12)
        start=info["start"].replace("/","/\n")
        candidate=info["candidate"].replace("/","/\n")
        ax.text(.02,.75,"目前位置",weight="bold",transform=ax.transAxes)
        ax.text(.02,.60,start,va="top",fontsize=12,transform=ax.transAxes)
        ax.text(.39,.75,"要檢查的資料夾",weight="bold",transform=ax.transAxes)
        ax.text(.39,.60,candidate,va="top",fontsize=12,transform=ax.transAxes)
        result="找到原作業資料夾" if flags[2] and flags[0] else "會進入 clone 分支"
        ax.text(.77,.54,result,ha="center",fontsize=16,color=GREEN if flags[2] and flags[0] else ORANGE,
                transform=ax.transAxes,bbox={"facecolor":"white","edgecolor":"#cedbe7","pad":12})
    return finish(fig,"相對路徑從目前目錄接下去")

def comparison_plot(p):
    got=p["parameters"]["actual"];wanted=p["parameters"]["expected"]
    rows=[]
    for i in range(max(len(got),len(wanted))):
        x=got[i] if i<len(got) else None;y=wanted[i] if i<len(wanted) else None
        ok=x is not None and y is not None and x==y
        rows.append([i+1,"缺少" if x is None else x,"缺少" if y is None else y,"相同" if ok else "不同"])
    fig,ax=plt.subplots(figsize=(11,5.5))
    if rows:table(ax,rows,"解析 JSON 後，逐位置比較",["位置","自己的 ID","參考 ID","結果"],15)
    else:ax.axis("off");ax.text(.5,.5,"兩份清單皆空",ha="center",transform=ax.transAxes,fontsize=20)
    if p["info"]["equal"]:title=f"{len(got)} 個位置全部相同"
    else:title=f"第一個不同位置：第 {p['info']['first_difference']['position']} 個"
    return finish(fig,title)

def official_plot(p,second=None):
    packets=[p] if second is None else [p,second]
    fig,axes=plt.subplots(1,len(packets),figsize=(8*len(packets),6.4),squeeze=False)
    for ax,q in zip(axes[0],packets):
        ids=a(q,"top_ids").ravel().astype(int);scores=a(q,"top_scores").ravel()
        k=min(len(ids),20);ids=ids[:k];scores=scores[:k];y=np.arange(k)
        ax.barh(y,scores,color=BLUE if q["parameters"]["dataset"]==1 else GREEN)
        ax.set_yticks(y,[f"ID {i}" for i in ids]);ax.invert_yaxis()
        ax.set_xlabel("50 次更新後的分數");ax.set_title(f"資料 {q['parameters']['dataset']}：{q['info']['matched_positions']}/300 位置相同")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:.3f}"))
        ax.set_xlim(0,max(float(scores.max())*1.24,.01))
        for yy,s in zip(y,scores):ax.text(s+float(scores.max())*.018,yy,f"{s:.6f}",va="center",fontsize=11)
        if q["parameters"]["top_n"]>20:ax.text(.5,-.15,"圖中顯示前 20 名",ha="center",transform=ax.transAxes)
    return finish(fig,"同一份 TODO，實際跑完 2023 官方介面")

RENDERERS={"notation":notation_plot,"program":program_plot,"sorting":sorting_plot,"directory":directory_plot,
           "comparison":comparison_plot,"official":official_plot}
def render(p):return RENDERERS[p["kind"]](p)

META=[
 ("01-notation","notation","d=0.85 對應 m=0.15；若把 m 也填成 0.85，第一輪就換成另一組分數。","左表對照 d 與 m，右側並列正確混合與把 m 設為 d 的第一輪分數。"),
 ("02-filled-template","example","填入 TODO 後，四頁範例更新 50 次，輸出順序是 [1,3,0,2]。","左圖保存四頁每一步分數，右表依最終分數列出 ID 1、3、0、2。"),
 ("03-sorting-ties","sorting_ties","對負分數做 stable 排序，能在同分時保留原 ID 次序。","三張表對照原分數、stable 降冪排序及整份反轉升冪結果；同分的 ID 0、1 在最後一表交換。"),
 ("04-directory","directory_repeat","從作業資料夾重跑相對路徑格，測試的會是下一層同名資料夾；完整路徑直接指回原位置。","三個實際目錄檢查分別從 MyDrive、作業資料夾及完整路徑開始，標示是否找到原作業資料夾。"),
 ("05-compare-rankings","comparison_wrong","排名 JSON 按位置比較；這個例子的第一名和第二名互換。","逐位置表格顯示自己的 [3,1,0,2] 與參考 [1,3,0,2]，前兩個位置不同，後兩個位置相同。"),
 ("06-official-output","official_1","把同一段 TODO 放進 2023 官方模板，兩套各 300 個位置都與參考排名相同。","兩張橫條圖列出兩套官方資料的前十名；第一套最高 ID 122，第二套最高 ID 4。")
]
def build(root=None):
    root=Path(root or Path(__file__).resolve().parents[1])
    out=root/"experiments/output/pagerank2023/main/figures";out.mkdir(parents=True,exist_ok=True)
    assets=root/"assets/diagrams/pagerank2023";assets.mkdir(parents=True,exist_ok=True)
    data=json.loads((out.parent/"calculations.json").read_text(encoding="utf-8"))["cases"]
    manifest=[]
    for name,key,caption,alt in META:
        if key=="directory_repeat":fig=directory_plot(data[key],[data["directory_parent"],data["directory_repeat"],data["directory_absolute"]])
        elif key=="official_1":fig=official_plot(data[key],data["official_2"])
        else:fig=render(data[key])
        png=out/(name+".png");webp=assets/(name+".webp")
        fig.savefig(png,dpi=145,bbox_inches="tight");plt.close(fig)
        with Image.open(png) as im:width,height=im.size;im.save(webp,format="WEBP",lossless=True,method=6)
        manifest.append({"key":"p2023-"+name,"kind":"computed_figure","case":key,"path":webp.relative_to(root).as_posix(),
                         "native_path":png.relative_to(root).as_posix(),"width":width,"height":height,"caption":caption,"alt":alt,
                         "data_path":"experiments/output/pagerank2023/main/calculations.json"})
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding="utf-8")
    print(json.dumps({"status":"passed","figures":len(manifest)},ensure_ascii=False))
if __name__=="__main__":build()
