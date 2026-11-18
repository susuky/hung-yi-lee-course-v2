"""Saved-data figures for AlphaTensor matrix multiplication experiments."""
from pathlib import Path
import argparse,json,math,textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter,MaxNLocator
from matplotlib.colors import ListedColormap

LESSON="alphatensor-matrix-multiplication-2022"
for family in ("Microsoft JhengHei","Noto Sans CJK TC","Microsoft YaHei","DejaVu Sans"):
    if any(f.name==family for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"]=[family,"DejaVu Sans"];break
plt.rcParams.update({"axes.unicode_minus":False,"font.size":12,
 "figure.facecolor":"#f5f8fc","axes.facecolor":"white","savefig.facecolor":"#f5f8fc"})
BLUE="#2468ad";RED="#bf4059";GREEN="#15836b";GOLD="#a36c11";INK="#23374e";GREY="#64768b"
COLORS=[BLUE,RED,GREEN,GOLD,"#7857a3","#008c99","#a35f84"]
ALGORITHMS={"lecture":"原課 Strassen 7 次","standard":"標準 8 次",
 "real_2x2":"官方實數 2×2 / 7 次","real_4x4":"官方實數 4×4 / 49 次",
 "real_4x5x5":"官方實數 4×5×5 / 76 次","f2_4x4":"官方 GF(2) 4×4 / 47 次"}

def from_packet(p):return p
def load_cases(path):
    raw=json.loads(Path(path).read_text(encoding="utf-8"))
    return {name:{**p,"arrays":{k:np.asarray(a["data"],dtype=a["dtype"]).reshape(a["shape"]) for k,a in p["arrays"].items()}}
            for name,p in raw["cases"].items()}

def label(v):
    if isinstance(v,(np.integer,int)):return str(v)
    if isinstance(v,(np.floating,float)):return f"{v:.4g}"
    return str(v)

def canvas(title,rows=1,cols=2,figsize=None):
    fig,axs=plt.subplots(rows,cols,figsize=figsize or (5.25*cols,4.4*rows+1.1),squeeze=False)
    fig.suptitle(title,fontsize=21,fontweight="bold",color=INK,y=.97)
    fig.subplots_adjust(left=.075,right=.96,bottom=.18 if rows==1 else .12,
                        top=.80 if rows==1 else .87,wspace=.32,hspace=.53)
    return fig,axs.ravel()

def footer(fig,text):
    lines=textwrap.wrap(str(text),width=76)
    fig.text(.5,.025,"\n".join(lines),ha="center",va="bottom",fontsize=12,color=INK)

def table(ax,values,title,columns=None,rows=None,fontsize=None):
    a=np.asarray(values)
    if a.ndim==1:a=a.reshape(1,-1)
    ax.axis("off");ax.set_title(title,fontsize=15,color=INK,pad=13)
    nrows=a.shape[0]+(columns is not None)
    if not a.size:
        ax.text(.5,.5,f"空矩陣 {a.shape}",ha="center",va="center");return
    longest=max(len(label(v)) for v in a.ravel())
    fs=fontsize or min(17,98/max(5,a.shape[1]),155/max(8,nrows),190/max(12,longest))
    cells=[[label(v) for v in row] for row in a]
    tab=ax.table(cellText=cells,colLabels=columns,rowLabels=rows,cellLoc="center",
                 bbox=[.035,.11,.93,.75])
    tab.auto_set_font_size(False);tab.set_fontsize(fs)
    for (r,c),cell in tab.get_celld().items():
        cell.set_edgecolor("#c9d6e5");cell.set_linewidth(.7)
        cell.set_facecolor("#dce9f8" if columns is not None and r==0 else "#f2f6fb")
        cell.get_text().set_color(INK)
    ax.text(.5,.015,f"{a.shape[0]} × {a.shape[1]}",ha="center",fontsize=10,color=GREY)

def heat(ax,A,title,rows=None,columns=None,annotate=True,limit=None):
    a=np.asarray(A,dtype=float)
    if a.ndim==1:a=a.reshape(1,-1)
    v=max(1,float(np.abs(a).max())) if limit is None else limit
    ax.imshow(a,cmap="RdBu_r",vmin=-v,vmax=v,aspect="auto")
    ax.set_title(title,fontsize=14,color=INK,pad=12)
    if columns is not None:ax.set_xticks(np.arange(a.shape[1]),columns)
    elif a.shape[1]<=8:ax.set_xticks(np.arange(a.shape[1]),[str(i) for i in range(a.shape[1])])
    else:
        ticks=np.unique(np.linspace(0,a.shape[1]-1,5,dtype=int));ax.set_xticks(ticks,[str(i) for i in ticks])
    if rows is not None:ax.set_yticks(np.arange(a.shape[0]),rows)
    elif a.shape[0]<=8:ax.set_yticks(np.arange(a.shape[0]),[str(i) for i in range(a.shape[0])])
    else:
        ticks=np.unique(np.linspace(0,a.shape[0]-1,5,dtype=int));ax.set_yticks(ticks,[str(i) for i in ticks])
    if annotate and a.size<=64:
        for (i,j),x in np.ndenumerate(a):
            ax.text(j,i,label(x),ha="center",va="center",fontsize=12 if a.size>30 else 14,
                    color="white" if abs(x)>.62*v else INK)
    ax.tick_params(length=0)
    for spine in ax.spines.values():spine.set_color("#c7d2e2")

def mats(d,keys,title,heads=None,note=""):
    n=len(keys);cols=2 if n==4 else min(3,n);rows=math.ceil(n/cols)
    fig,axs=canvas(title,rows,cols)
    for ax,key,head in zip(axs,keys,heads or keys):table(ax,d["arrays"][key],head)
    for ax in axs[n:]:ax.axis("off")
    footer(fig,note);return fig

def naive(d):
    a=d["arrays"];f=d["facts"]
    fig,axs=canvas("先照熟悉的方法，逐列乘逐欄",rows=2,cols=2,figsize=(12,9))
    table(axs[0],a["A"],"左矩陣 A");table(axs[1],a["B"],"右矩陣 B")
    table(axs[2],a["terms"],"每個輸出位置的逐項乘積")
    table(axs[3],a["C"],"各列相加，排回 C")
    footer(fig,f"尺寸 {f['dimensions']}；{f['multiplications']} 次乘法、{f['additions']} 次加法。");return fig

def strassen(d):
    a=d["arrays"]
    fig,axs=canvas("七個乘積先共用，再拼回四個答案",figsize=(12.6,6.8))
    values=np.column_stack([np.arange(1,8),a["left"],a["right"],a["h"]])
    table(axs[0],values,"按原課的 h1…h7 順序",["h","左邊和差","右邊和差","乘積"],fontsize=15)
    table(axs[1],a["C"],"組合後的 C")
    footer(fig,"h7 的左邊是 a11-a21；右下角用 h5+h1-h6-h7。");return fig

def contributions(d):
    a=d["arrays"];fig,axs=canvas("每個乘積要加到哪個答案",cols=1,figsize=(12,6))
    heat(axs[0],a["contributions"],"每列相加，得到一個輸出",
         rows=["c11","c12","c21","c22"],columns=[f"h{i}" for i in range(1,8)])
    footer(fig,"各列總和："+", ".join(label(x) for x in a["C"].ravel())+"。負係數的作用是抵消多算的交叉項。");return fig

def coefficients(d):
    a=d["arrays"];terms=a["terms"];active=[i for i,t in enumerate(terms) if np.any(t)]
    panels=[(terms[i],f"h{i+1} 的係數貢獻") for i in active]+[(a["sum"],"全部相加"),(a["target"],"原本需要的係數")]
    cols=2 if len(panels)==4 else 3;rows=math.ceil(len(panels)/cols)
    f=d["facts"];fig,axs=canvas(f"c{f['row']+1}{f['column']+1}：逐個交叉項消掉",rows,cols,figsize=(13,8.6))
    for ax,(values,head) in zip(axs,panels):
        heat(ax,values,head,["a11","a12","a21","a22"],["b11","b12","b21","b22"])
    for ax in axs[len(panels):]:ax.axis("off")
    footer(fig,"表中每格是 a 的一個元素乘 b 的一個元素前面的係數；最後只有需要的兩格留下 1。");return fig

def factor_tables(d):
    return mats(d,["U","V","W"],"三張係數表，寫完七次乘法",
                ["U：怎麼組合 A","V：怎麼組合 B","W：乘積送往哪裡"],
                "每一欄對應同一個 h；U、V 先讀輸入，W 再組合輸出。")

def action(d):
    a=d["arrays"];name=d["facts"]["term_name"]
    fig,axs=canvas(f"一個動作：{name} 的輸出係數",2,3,figsize=(13,8.7))
    heat(axs[0],a["outer_uv"],"u vᵀ：這次產生的乘積項",["a11","a12","a21","a22"],["b11","b12","b21","b22"])
    table(axs[1],a["w"].reshape(2,2),"w：四個輸出的權重")
    for k,ax in enumerate(axs[2:]):
        heat(ax,a["tensor"][:,:,k],f"送到 c{k//2+1}{k%2+1} 的係數")
    footer(fig,"u⊗v⊗w 的每格為 u_i v_j w_k；一次乘法的成果可以被數個輸出共用。");return fig

def trajectory(d):
    a,f=d["arrays"],d["facts"];fig,axs=canvas(ALGORITHMS[f["algorithm"]]+"：逐步消去殘差",figsize=(12.5,6))
    x=a["steps"];axs[0].plot(x,a["support"],"o-",color=BLUE,label="非零係數格數")
    axs[0].plot(x,a["l1"],"s--",color=RED,label="係數絕對值總和")
    axs[0].set_xlabel("已用乘法數");axs[0].set_ylabel("剩餘量");axs[0].legend(fontsize=10)
    axs[0].set_ylim(-.5,max(1,float(max(a["support"].max(),a["l1"].max())))*1.16)
    axs[1].plot(x,a["return"],"o-",color=GREEN);axs[1].set_xlabel("已用乘法數");axs[1].set_ylabel("累積步數回饋")
    for ax in axs:ax.xaxis.set_major_locator(MaxNLocator(integer=True));ax.grid(alpha=.2)
    footer(fig,f"已走 {f['steps']} 步；殘差歸零：{f['finished']}。曲線中的非零格數可以先增加，再由後面的項抵消。");return fig

def residual_slices(d):
    a,f=d["arrays"],d["facts"];t=a["residual"]
    fig,axs=canvas(f"走完 {f['steps']} 步後，四個輸出還缺什麼",2,2,figsize=(10.5,8.5))
    for k,ax in enumerate(axs):
        heat(ax,t[:,:,k],f"c{k//2+1}{k%2+1} 的殘差",["a11","a12","a21","a22"],["b11","b12","b21","b22"])
    footer(fig,"殘差 = 目標係數 − 已經加入的係數；紅藍格會被之後的動作修補。");return fig

def misroute(d):
    a,f=d["arrays"],d["facts"];fig,axs=canvas("先記錄當前結果，再看哪些項還要修補",2,2,figsize=(12,8.7))
    table(axs[0],a["outputs"][min(2,len(a["outputs"])-1)],"走完第二步的數值")
    table(axs[1],a["direct"],"完整矩陣乘法的目標")
    ax=axs[2];ax.plot(np.arange(len(a["support"])),a["support"],"o-",color=BLUE)
    ax.set_title("殘差的非零係數",fontsize=15);ax.set_xlabel("已用乘法數");ax.set_ylabel("格數")
    ax.set_ylim(-.5,max(1,float(a["support"].max()))*1.2);ax.xaxis.set_major_locator(MaxNLocator(integer=True));ax.grid(alpha=.2)
    table(axs[3],a["C"],f"本次 {f['steps']} 步的結果")
    footer(fig,f"第二步把 a11 b12 加到 c21。修補開關：{f['repair']}；最後殘差歸零：{f['finished']}。");return fig

def sign_error(d):
    a,f=d["arrays"],d["facts"]
    return mats(d,["candidate","direct","witness_candidate","witness_direct"],
        "翻轉一欄符號，再選能看出錯誤的輸入",
        ["指定輸入：改錯後結果","指定輸入：直接相乘","基底輸入：改錯後結果","基底輸入：直接相乘"],
        f"h{f['term']+1} 的輸出係數反號；這次指定輸入恰好相等：{f['numeric_output_equal']}。完整係數表有 {f['incorrect_tensor_entries']} 格不同。")

def recursion(d):
    a,f=d["arrays"],d["facts"];fig,axs=canvas("已到停止邊長，直接相乘" if len(a["tree"])==1 else "同一組七步，往小區塊再做一次",2,2,figsize=(12,8.7))
    table(axs[0],a["A"],"A");table(axs[1],a["B"],"B")
    table(axs[2],a["tree"],"每層需要處理的矩陣",["深度","矩陣乘法個數","單一矩陣邊長"])
    table(axs[3],a["C"],"拼回的 C")
    footer(fig,f"在邊長 {f['leaf_size']} 停止拆分：{f['multiplications']} 次純量乘法、{f['additions']} 次加減；標準乘法要 {f['naive_multiplications']} 次純量乘法。");return fig

def padded(d):
    a,f=d["arrays"],d["facts"]
    return mats(d,["padded_A","padded_B","padded_C","C"],"補零算完，再取回所需區域",
        ["補零後 A","補零後 B","補零後的乘積","原尺寸的答案"],
        f"原尺寸 {f['dimensions']}，補到 {f['padded_side']}×{f['padded_side']}；目前方案 {f['multiplications']} 次乘法，直接相乘 {f['naive_multiplications']} 次。")

def cost(d):
    a,f=d["arrays"],d["facts"];counts=a["counts"];x=counts[:,1]
    fig,axs=canvas("把乘法和加減一起算進成本",figsize=(12.5,6.2))
    axs[0].plot(x,counts[:,2],"o-",color=BLUE,label="標準乘法次數");axs[0].plot(x,counts[:,4],"s-",color=GREEN,label="Strassen 乘法次數")
    axs[1].plot(x,a["costs"][:,0],"o-",color=BLUE,label="標準加權成本");axs[1].plot(x,a["costs"][:,1],"s-",color=GREEN,label="Strassen 加權成本")
    for ax,values in zip(axs,[counts[:,[2,4]],a["costs"]]):
        ax.set_xscale("log",base=2);ax.set_xticks(x,[str(int(v)) for v in x]);ax.set_xlabel("方陣邊長")
        ax.set_yscale("symlog",linthresh=1);ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:.0e}" if abs(x)>=10000 else f"{x:g}"))
        ax.set_ylim(0,max(1.0,float(np.max(values))*1.35))
        if not np.any(values):
            for line in ax.lines:line.set_clip_on(False)
        ax.grid(alpha=.18);ax.legend(fontsize=10)
    axs[0].set_ylabel("純量乘法次數");axs[1].set_ylabel("自設運算成本")
    footer(fig,f"每次乘法成本 {f['multiplication_cost']:g}、每次加減成本 {f['addition_cost']:g}。這張圖按運算次數加權。");return fig

def growth(d):
    a,f=d["arrays"],d["facts"];v=a["table"]
    fig,axs=canvas("每加一層，乘法數按哪個倍率成長",cols=1,figsize=(11.6,6.3));ax=axs[0]
    for col,color,name in [(2,BLUE,"標準乘法 64^d"),(3,GREEN,"兩層 Strassen 49^d"),(4,RED,"GF(2) 方案 47^d")]:
        ax.plot(v[:,1],v[:,col],"o-",color=color,label=name)
    ax.set_xscale("log",base=4);ax.set_yscale("log");ax.set_xticks(v[:,1],[str(int(x)) for x in v[:,1]])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:.0e}" if x>=10000 else f"{x:g}"))
    ax.set_xlabel("矩陣邊長 4^d");ax.set_ylabel("純量乘法次數");ax.grid(alpha=.2);ax.legend(fontsize=11)
    footer(fig,f"Strassen 指數 log₂7 ≈ {f['strassen_exponent']:.4f}；GF(2) 的 47 次方案指數 log₄47 ≈ {f['gf2_exponent']:.4f}。");return fig

def bilinear(d):
    a=d["arrays"]
    fig,axs=canvas("兩邊同時相加，四種配對都會出現",2,3,figsize=(13.8,8.8))
    heads=["A1 B1","A1 B2","A2 B1","A2 B2"]
    for ax,val,head in zip(axs[:4],a["four_terms"],heads):table(ax,val,head)
    table(axs[4],a["together"],"(A1+A2)(B1+B2)");table(axs[5],a["cross_terms"],"兩個交叉項的和")
    footer(fig,"固定一邊時，另一邊遵守線性；兩邊都改動時，把四個乘積完整展開。");return fig

def batch(d):
    return mats(d,["W","X","Y"],"一欄一筆資料，一次算完一批",
        ["同一組權重 W","資料 X：各筆排成欄","Y = WX + bias"],
        f"每筆 {d['facts']['input_features']} 個輸入，{d['facts']['batch_size']} 筆一起送入；結果和逐欄算相同。")

def official(d):
    a,f=d["arrays"],d["facts"]
    return mats(d,["A","B","C"],ALGORITHMS[f["algorithm"]],
        ["A","B","按發布的係數算出 C"],
        f"模式：{'模二運算' if f['modular'] else '一般整數運算'}；{f['multiplications']} 個 h，直接相乘需 {f['naive_multiplications']} 個乘積。這組輸入與直接乘法相等：{f['equals_direct']}。")

def tensor_identity(d):
    a,f=d["arrays"],d["facts"]
    fig,axs=canvas("從每個係數，核對所有輸入都成立",cols=3,figsize=(14.5,5.8))
    for ax,key,head in [(axs[0],"target","第一個輸出的目標"),(axs[1],"field_reconstruction","所有分解項相加"),(axs[2],"difference","兩者之差")]:
        heat(ax,a[key][:,:,0],head,annotate=False)
        ax.set_xlabel("B 的攤平索引");ax.set_ylabel("A 的攤平索引")
    footer(fig,f"上圖取第三軸第 0 格；整份計算已比對 {f['entries']} 個係數，{f['field']} 下剩餘差值共 {f['field_nonzero_difference']} 格。");return fig

def contribution(d):
    a,f=d["arrays"],d["facts"];fig,axs=canvas("看懂一欄係數，就能讀懂一個 h",2,2,figsize=(12.2,9))
    heat(axs[0],a["u_matrix"],"u：從 A 取哪些項")
    heat(axs[1],a["v_matrix"],"v：從 B 取哪些項")
    heat(axs[2],a["w_matrix"],"w：各輸出的係數")
    table(axs[3],a["contribution"],"這個 h 對 C 的貢獻")
    footer(fig,f"第 {f['term']+1} 項：{f['left']} × {f['right']} → {f['h']}；運算域 {f['field']}，共送往 {f['destinations']} 個輸出位置。");return fig

def output_order(d):
    a,f=d["arrays"],d["facts"]
    return mats(d,["transposed","wrong_reshape","correct","direct"],
        "官方第三軸先排轉置後的結果",
        ["先 reshape(p,m)：Cᵀ","直接 reshape(m,p) 的排列","再轉置：C","直接相乘後取模二" if f["algorithm"].startswith("f2_") else "直接算 A @ B"],
        ("運算域 GF(2)；" if f["algorithm"].startswith("f2_") else "")+f"原矩陣尺寸 {f['dimensions']}；官方索引是 k*m+i，最後用 reshape(p,m).T 還原。")

def block(d):
    a,f=d["arrays"],d["facts"]
    return mats(d,["first_left","first_right","first_h","C"],
        "把係數作用在小矩陣上",
        ["第一個 h 的左區塊","第一個 h 的右區塊","按左乘右得到 h1","全部組合後的 C"],
        f"{f['block_multiplications']} 次 {f['block_size']}×{f['block_size']} 區塊乘法；每區塊直接相乘，共 {f['scalar_multiplications']} 次純量乘法。")

def gf2(d):
    a=d["arrays"];fig,axs=canvas("模二加法把 1+1 算成 0",2,2,figsize=(12,8.6))
    table(axs[0],a["operation_table"],"四種 0、1 配對",["a","b","一般 a+b","模二 a+b","a*b"],fontsize=13)
    table(axs[1],a["A"],"A");table(axs[2],a["ordinary"],"一般整數乘積")
    table(axs[3],a["mod2"],"每個結果取模二")
    footer(fig,"輸入與輸出都只用 0、1；偶數變 0，奇數變 1。");return fig

def gf2_witness(d):
    a,f=d["arrays"],d["facts"]
    return mats(d,["A","B","ordinary_factor_output","mod2_factor_output","ordinary_product","mod2_product"],
        "同一份 47 次係數，實際走過兩種加法",
        ["A：單一位置為 1","B：單一位置為 1","一般整數組合","模二組合","直接整數乘法","直接模二乘法"],
        f"輸入攤平索引 {f['a_index']}、{f['b_index']}；一般整數結果相等：{f['ordinary_equal_for_this_pair']}，模二結果相等：{f['mod2_equal']}。")

def gf2_tensor(d):
    a,f=d["arrays"],d["facts"];values,counts=np.unique(a["ordinary_difference"],return_counts=True)
    fig,axs=canvas("多出的係數全是偶數，模二後歸零",figsize=(12,6.3))
    axs[0].bar(np.arange(len(values)),counts,color=BLUE)
    axs[0].set_xticks(np.arange(len(values)),[str(int(x)) for x in values]);axs[0].set_xlabel("一般整數下的係數差");axs[0].set_ylabel("出現格數")
    for i,n in enumerate(counts):axs[0].text(i,n+max(counts)*.025,str(int(n)),ha="center",fontsize=11)
    axs[0].set_ylim(0,max(counts)*1.2);axs[0].grid(axis="y",alpha=.18)
    axs[1].axis("off");axs[1].text(.5,.63,str(f["entries"]),ha="center",fontsize=40,color=BLUE)
    axs[1].text(.5,.44,"個係數逐項取模二",ha="center",fontsize=19,color=INK)
    axs[1].text(.5,.24,f"剩餘非零差值：{f['field_nonzero_difference']}",ha="center",fontsize=22,color=GREEN)
    footer(fig,"這份 GF(2) 分解依模二規則抵消；各項的乘法與加法都在同一個運算域內。");return fig

def action_count(d):
    a,f=d["arrays"],d["facts"];fig,axs=canvas("先數每個係數向量，有多少種可選",cols=1,figsize=(11.2,6))
    ax=axs[0];choices=a["nonzero_vector_choices"];ax.bar(np.arange(3),choices,color=[BLUE,RED,GREEN])
    ax.set_xticks(np.arange(3),["u","v","w"]);ax.set_ylabel("排除全零後的向量數")
    ax.set_yscale("log");ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:.0e}" if x>=10000 else f"{x:g}"))
    for i,(n,L) in enumerate(zip(choices,a["lengths"])):
        ax.text(i,float(n)*1.18,f"長度 {int(L)}\n{int(n):,}",ha="center",fontsize=13)
    ax.set_ylim(.7,max(choices)*8);ax.grid(axis="y",alpha=.15)
    footer(fig,f"每項可取 {f['alphabet_size']} 種係數；有序非零向量三元組共 {int(f['raw_nonzero_triples']):,} 組。這個計數保留重複的 tensor 動作。");return fig

def reward(d):
    a,f=d["arrays"],d["facts"];x=np.arange(len(a["steps"]))
    fig,axs=canvas("把回饋改成你在意的成本",figsize=(12.5,6.2))
    table(axs[0],np.column_stack([a["steps"],a["example_times"],a["reward"]]),"可修改的練習數值",["步數 R","時間示例 T","-R-λT"],fontsize=14)
    axs[1].bar(x,a["reward"],color=[GREEN if i in f["best_indices"] else BLUE for i in x])
    axs[1].scatter(x,a["reward"],color=INK,s=25,zorder=3)
    axs[1].set_xticks(x,[f"方案 {i+1}" for i in x]);axs[1].set_ylabel("回饋，越大越好");axs[1].axhline(0,color=GREY,lw=.8);axs[1].grid(axis="y",alpha=.15)
    footer(fig,f"λ={f['weight']:g}；綠色是本組數值下最高回饋。時間欄是可改的教學示例。");return fig

RENDERERS={"naive":naive,"strassen":strassen,"contributions":contributions,"coefficients":coefficients,
 "factor_tables":factor_tables,"action":action,"trajectory":trajectory,"residual_slices":residual_slices,
 "misroute":misroute,"sign_error":sign_error,"recursion":recursion,"padded":padded,"cost":cost,
 "growth":growth,"bilinear":bilinear,"batch":batch,"official":official,"tensor_identity":tensor_identity,
 "contribution":contribution,"output_order":output_order,"block":block,"gf2":gf2,"gf2_witness":gf2_witness,
 "gf2_tensor":gf2_tensor,"action_count":action_count,"reward":reward}

def render(d,name):return RENDERERS[name](d)

META=[
 ("01-naive","naive","naive","先算出四個答案","A=[[1,2],[3,4]] 與 B=[[5,6],[7,8]]，直接得到 C=[[19,22],[43,50]]。"),
 ("02-seven-products","strassen","strassen","把八次乘法改寫成七次","七個 h 依序為 65、8、24、-30、-2、35、-22，組合後得到同一個 C。"),
 ("03-shared-contributions","strassen","contributions","哪些乘積被重複使用","每欄是一個 h，各列相加分別得到 19、22、43、50。"),
 ("04-c11-cancellation","coefficient_c0","coefficients","左上角的交叉項如何抵消","c11 的四個乘積貢獻相加，只留下 a11b11 與 a12b21 的係數 1。"),
 ("05-c22-cancellation","coefficient_c3","coefficients","右下角的減號沿原課計算","c22 使用 h5+h1-h6-h7；係數表只留下 a21b12 與 a22b22。"),
 ("06-uvw","strassen","factor_tables","用三張表記下七步","U、V、W 的同一欄共同定義一個乘法與它的輸出用途。"),
 ("07-one-tensor-action","one_action","action","一次乘法是一個外積動作","h1 產生四種輸入交叉項，依 w 的兩個非零位置送到 c11、c22。"),
 ("08-standard-path","standard_path","trajectory","標準方法走八步","每步補上一個所需係數，八步後殘差歸零，累積步數回饋為 -8。"),
 ("09-strassen-path","strassen_path","trajectory","七步也能把殘差清空","Strassen 中間的非零係數可以先增加，最後七步後全部抵消。"),
 ("10-first-residual","strassen_first","residual_slices","第一步之後還剩什麼","從目標 tensor 減掉 h1 的外積，四個輸出各自留下待補與待消的係數。"),
 ("11-wrong-route","wrong_route","misroute","把乘積送錯位置的中間狀態","第二步暫把 a11b12 加到 c21；圖中結果與完整矩陣乘法仍有差值。"),
 ("12-repaired-route","repaired_route","misroute","用後續動作抵消錯項","先減回錯送到 c21 的一項，再補齊標準項，十步後得到正確乘積。"),
 ("13-wrong-sign","wrong_sign","sign_error","改一個減號會發生什麼","反轉 h7 的輸出係數後，指定輸入與一組基底輸入都能看見答案差值。"),
 ("14-zero-input-witness","wrong_sign_zero_input","sign_error","零輸入與完整係數表","A=0 會讓錯誤公式也輸出零；挑出差值係數對應的基底輸入，就能看到錯誤。"),
 ("15-recursive-blocks","recursive4","recursion","把七步放進每個區塊","四階矩陣拆成兩層二階乘法，純量乘法數從 64 變成 49。"),
 ("16-padding","padded3","padded","三階矩陣補零到四階","答案可由補零乘積左上角取回；此例用 49 次乘法，直接三階乘法為 27 次。"),
 ("17-operation-cost","cost","cost","加減的成本也一起計算","乘法成本設為 10、加減為 1，圖中列出各尺寸兩種算法的運算次數與加權成本。"),
 ("18-bilinearity","bilinear","bilinear","一次改動兩邊時，保留交叉項","展開 (A1+A2)(B1+B2)，得到四個矩陣乘積。"),
 ("19-batch","batch","batch","一組權重處理一批資料","X 的三欄是三筆輸入，WX 加上偏差後與逐筆算出的結果一致。"),
 ("20-published-76","official76","official","直接執行官方七十六次分解","四乘五矩陣與五乘五矩陣，以官方 76 組係數得到完整四乘五輸出。"),
 ("21-published-coefficients","official76_term","contribution","取出七十六項中的第一項","三張係數小表顯示第一個 h 怎麼讀 A、B，以及要把結果送到哪些位置。"),
 ("22-all-coefficients","official76_identity","tensor_identity","逐一比對整份乘法規則","七十六項相加後，實數運算下全部 10,000 個 tensor 係數與目標一致。"),
 ("23-output-transpose","output_order","output_order","把官方輸出排回矩陣","官方資料先排列 C 的轉置；以 reshape(p,m).T 還原原本的 C。"),
 ("24-76-blocks","official76_blocks","block","把純量換成二階區塊","同一份 76 組係數用在二階區塊，形成八乘十矩陣與十乘十矩陣的乘法。"),
 ("25-modulo-two","binary_basics","gf2","先熟悉模二的加法","一般乘積中的 2 取模二後變成 0；輸入、加法與輸出都照這個規則處理。"),
 ("26-published-47","official47","official","模二運算的四十七次方案","官方 GF(2) 分解將四階矩陣乘法寫成 47 個 h，輸出與直接模二乘法一致。"),
 ("27-field-witness","official47_witness","gf2_witness","兩個多出的 2 在模二下消失","A=B=E11 時，一般整數組合多出 c13=c31=2；取模二後得到正確 E11。"),
 ("28-mod2-coefficients","official47_identity","gf2_tensor","所有多出的係數都是偶數","官方 47 次分解的 4,096 個係數，在模二後全部與目標相同。"),
 ("29-growth","growth","growth","遞迴層數與乘法數","邊長每乘四，標準、兩層 Strassen 與 GF(2) 方案分別乘上 64、49、47。"),
 ("30-action-choices","action_choices_small","action_count","三個係數向量有多少種選擇","二階例子每支向量有 80 個非零選擇，形成 512,000 組有序三元組。"),
 ("31-runtime-reward","reward_runtime","reward","用回饋選出符合目標的方案","教學示例以 -R-20T 計分，綠色標出本組步數與時間下的最佳回饋。"),
]

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--data",default="experiments/output/"+LESSON+"/main/results.json")
    ap.add_argument("--out",default="assets/diagrams/"+LESSON);ap.add_argument("--only",nargs="*")
    args=ap.parse_args();cases=load_cases(args.data);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    manifest=[]
    for file,case,renderer,title,caption in META:
        path=out/(file+".png")
        if not args.only or file in args.only:
            fig=render(cases[case],renderer);fig.savefig(path,dpi=110,bbox_inches="tight");plt.close(fig)
        manifest.append({"id":file,"case":case,"renderer":renderer,"path":path.as_posix(),
                         "title":title,"caption":caption,"alt":caption})
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"status":"rendered","figures":len(META) if not args.only else len(args.only),
                      "out":str(out)},ensure_ascii=False))
