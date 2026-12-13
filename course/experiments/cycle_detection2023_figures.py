from pathlib import Path
import json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.patches import FancyArrowPatch
from PIL import Image

FONT=next((font_manager.FontProperties(fname=str(p)).get_name() for p in [Path("C:/Windows/Fonts/msjh.ttc"),Path("C:/Windows/Fonts/msjhbd.ttc")] if p.exists()),"DejaVu Sans")
plt.rcParams.update({"font.family":FONT,"axes.unicode_minus":False,"font.size":13,"axes.titlesize":15,"figure.facecolor":"#f7f9fc","axes.facecolor":"white"})
BLUE="#2266b3";ORANGE="#dc7b17";GREEN="#25836a";RED="#b84c52";PURPLE="#7655a3";GRAY="#65768a"
COLORS=[BLUE,ORANGE,GREEN,PURPLE,RED]

def a(p,key):return np.asarray(p["arrays"][key],dtype=float).reshape(p["shapes"][key])
def exact(p,key):return p.get("exact",{}).get(key,p["arrays"][key])

def finish(fig,title):
    fig.suptitle(title,fontsize=19,fontweight="bold",y=.99)
    fig.tight_layout(rect=[.01,.01,.99,.91],w_pad=3.0,h_pad=2.8)
    return fig

def values(ax,rows,title,columns=None,font_size=14):
    ax.axis("off");ax.set_title(title,pad=13)
    rows=[[str(x) for x in row] for row in rows]
    if not rows or not rows[0]:
        ax.text(.5,.42,"沒有項目",ha="center",va="center",fontsize=18,transform=ax.transAxes);return
    if len(rows)>12:
        rows=rows[:12];ax.text(.5,.01,"表內顯示前12列；完整數據另存。",ha="center",transform=ax.transAxes,fontsize=10)
    tab=ax.table(cellText=rows,colLabels=columns,loc="center",cellLoc="center",bbox=[0,.07,1,.75])
    tab.auto_set_font_size(False);tab.set_fontsize(font_size)
    for (r,c),cell in tab.get_celld().items():
        cell.set_edgecolor("#d7e1ee")
        if columns is not None and r==0:cell.set_facecolor("#254764");cell.set_text_props(color="white",weight="bold")
        else:cell.set_facecolor("#edf3fa" if c%2==0 else "white");cell.set_text_props(color="#192d46")

def table(ax,p,key,title):
    rows=exact(p,key);r,c=p["shapes"][key]
    if r==0 or c==0:
        ax.axis("off");ax.set_title(title,pad=14);ax.text(.5,.45,f"{r} × {c}\n沒有列" if r==0 else f"{r} × {c}\n沒有欄",ha="center",va="center",fontsize=17,transform=ax.transAxes);return
    shown=[row[:10] for row in rows[:10]]
    suffix=f"\n（前{len(shown)}列、{len(shown[0])}欄）" if r>10 or c>10 else ""
    values(ax,shown,title+suffix,font_size=18 if max(r,c)<=5 else 12)

def graph(ax,n,edges,title,labels=None,resources=False):
    ax.set_title(title,pad=14);ax.set_aspect("equal");ax.axis("off")
    ax.set_xlim(-1.38,1.38);ax.set_ylim(-1.38,1.38)
    n=int(n);es=[tuple(map(int,e)) for e in edges]
    if n==0:
        ax.text(0,0,"空圖",ha="center",va="center",fontsize=18);return
    if n>16:
        ax.text(0,0,f"{n} 個節點、{len(es)} 條邊\n完整邊列表保存在資料中",ha="center",va="center",fontsize=17);return
    if n==1:pos={0:(0.,0.)}
    else:pos={i:(math.cos(math.pi/2-2*math.pi*i/n),math.sin(math.pi/2-2*math.pi*i/n)) for i in range(n)}
    eset=set(es)
    for u,v in sorted(eset):
        x,y=pos[u];xx,yy=pos[v]
        if u==v:
            patch=FancyArrowPatch((x-.12,y+.05),(x+.12,y+.05),connectionstyle="arc3,rad=-2.4",arrowstyle="-|>",mutation_scale=17,color=ORANGE,lw=2)
        else:
            patch=FancyArrowPatch((x,y),(xx,yy),connectionstyle="arc3,rad="+str(.18 if (v,u) in eset else .04),shrinkA=18,shrinkB=18,arrowstyle="-|>",mutation_scale=18,color=GRAY,lw=2)
        ax.add_patch(patch)
    for i,(x,y) in pos.items():
        mark="s" if resources and i%2==0 else "o";color=GREEN if resources and i%2==0 else BLUE
        ax.scatter([x],[y],s=850,marker=mark,c=color,zorder=3)
        ax.text(x,y,labels[i] if labels else str(i),ha="center",va="center",fontsize=13,color="white",fontweight="bold",zorder=4)
    if not es:ax.text(0,-1.28,"沒有邊",ha="center",fontsize=12,color=GRAY)

def deadlock_plot(p):
    k=p["parameters"]["PROCESSES"];fig,axs=plt.subplots(2,2,figsize=(13.4,9.3))
    graph(axs[0,0],2*k,a(p,"resource_edges"),"資源與行程的箭頭",p["info"]["resource_node_labels"],True)
    graph(axs[0,1],k,a(p,"wait_edges"),"只保留行程的等待關係",["P"+str(i+1) for i in range(k)])
    table(axs[1,0],p,"A_power_%02d"%(2*k),f"資源圖 A 的 {2*k} 次方")
    table(axs[1,1],p,"wait_power_k",f"等待圖 W 的 {k} 次方")
    return finish(fig,"取消一條等待邊後，兩張圖都無環" if not p["info"]["has_cycle"] else "兩種圖都看見循環等待")

def generator_plot(p):
    n=p["parameters"]["N"];fig,axs=plt.subplots(1,3,figsize=(16,5.2))
    graph(axs[0],n,a(p,"edges_2021"),"2021 實際保留 "+str(p["info"]["retained_2021"])+" 條")
    graph(axs[1],n,a(p,"edges_2023"),"2023 實際保留 "+str(p["info"]["retained_2023"])+" 條")
    draws=a(p,"accepted_2023").astype(int).tolist();flags=a(p,"new_edge_2023").ravel().astype(int).tolist()
    rows=[[i+1,f"{e[0]} → {e[1]}","新邊" if f else "重複"] for i,(e,f) in enumerate(zip(draws,flags))]
    values(axs[2],rows,"同種子：相同的非自環抽樣",["輪","端點","狀態"],font_size=14)
    return finish(fig,f"要求 {p['parameters']['ATTEMPTS']} 次合格抽樣，兩年程式的保留結果")

def scripted_plot(p):
    fig,axs=plt.subplots(1,2,figsize=(14.6,5.5));rows=[]
    for u,v,loop,added,outer,total in a(p,"trace").astype(int):
        rows.append([f"{u}→{v}","自環重抽" if loop else ("新邊" if added else "重複"),outer,total])
    values(axs[0],rows,"每一次端點抽樣的實際結果",["端點","處理","已完成輪數","已保留邊"],font_size=13)
    graph(axs[1],p["parameters"]["N"],a(p,"edges"),"最後保留的有向圖")
    return finish(fig,"自環會重抽；重複邊會消耗一輪")

def expectation_plot(p):
    x=a(p,"expected")[:,0];y=a(p,"expected")[:,1];d=a(p,"expected")[:,2]
    fig,axs=plt.subplots(1,2,figsize=(13.4,4.9))
    axs[0].plot(x,x,"o--",color=GRAY,label="非自環抽樣次數")
    axs[0].plot(x,y,"o-",color=BLUE,label="不同邊數的期望")
    axs[0].set_title("同一條邊再抽到，邊數便少增加一次");axs[0].set_xlabel("合格抽樣次數 k");axs[0].set_ylabel("數量");axs[0].legend(fontsize=11)
    axs[1].plot(x,d,"o-",color=ORANGE);axs[1].set_title("重複抽樣次數的期望");axs[1].set_xlabel("合格抽樣次數 k");axs[1].set_ylabel("k - E[不同邊數]")
    for ax in axs:
        ax.grid(alpha=.2);ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if len(x)==1:
            ax.set_xlim(-.5,.5)
            ax.set_xticks([0])
    return finish(fig,f"N={p['parameters']['N']}：在 {int(a(p,'capacity')[0,0])} 條有向邊中重複抽樣")

def capacity_plot(p):
    n=p["parameters"]["N"];fig,axs=plt.subplots(1,2,figsize=(12.6,5))
    graph(axs[0],n,a(p,"edges"),f"全部 {n*(n-1)} 條無自環有向邊")
    table(axs[1],p,"A","每個非對角位置都可以放一條邊")
    return finish(fig,"i→j 與 j→i 分別占一個位置")

def dimension_plot(p):
    d=a(p,"requested_dimensions");fig,axs=plt.subplots(1,2,figsize=(13.6,5.4))
    if len(d):
        x=np.arange(len(d));axs[0].plot(x,d[:,0],"o-",color=BLUE,label="節點數")
        axs[0].plot(x,d[:,1],"s-",color=ORANGE,label="非自環抽樣次數");axs[0].legend(fontsize=11)
        axs[0].xaxis.set_major_locator(MaxNLocator(integer=True))
    else:axs[0].text(.5,.5,"SIZE=0：沒有呼叫產圖",ha="center",transform=axs[0].transAxes)
    axs[0].set_title("傳給每次 gen_graph 的尺寸");axs[0].set_xlabel("從0開始的圖索引");axs[0].set_ylabel("數量");axs[0].grid(alpha=.2)
    values(axs[1],[[i,int(n),int(m)] for i,(n,m) in enumerate(d)],"逐次記錄原函式的呼叫參數",["索引","node_num","edge_num"],font_size=12)
    return finish(fig,f"原 gen_graph_list：尺寸抽樣呼叫共 {p['info']['random_dimension_draw_calls']} 次")

def batch_plot(p):
    d=a(p,"dimensions");fig,axs=plt.subplots(1,2,figsize=(13.8,5.2));x=np.arange(len(d))
    if len(d):
        for i,(label,color,mark) in enumerate([("節點數",BLUE,"o"),("要求抽樣數",GRAY,"s"),("實際保留邊數",ORANGE,"^")]):
            axs[0].plot(x,d[:,i],marker=mark,color=color,label=label)
        axs[0].legend(fontsize=11);axs[0].xaxis.set_major_locator(MaxNLocator(integer=True))
    else:axs[0].text(.5,.5,"沒有圖",ha="center",transform=axs[0].transAxes)
    axs[0].set_title("尺寸與保留邊數一起看");axs[0].set_xlabel("圖索引");axs[0].set_ylabel("數量");axs[0].grid(alpha=.2)
    values(axs[1],[[i]+list(map(int,row)) for i,row in enumerate(d)],"每張小圖的結果",["索引","節點","要求","保留"],font_size=13)
    return finish(fig,"每張圖重新抽尺寸" if p["parameters"]["REDRAW_EACH"] else "全部圖沿用第一輪尺寸")

def seeds_plot(p):
    fig,axs=plt.subplots(2,1,figsize=(13,8.2))
    values(axs[0],exact(p,"seed_map"),"原 get_p1/get_p2 實際設定的種子",["Problem","int(ID[2:])","NumPy seed","圖數"],font_size=17)
    x=np.arange(10)
    for problem,color,mark in [(1,BLUE,"o"),(2,ORANGE,"s")]:
        y=[p["shapes"][f"p{problem}_edges_{i:02d}"][0] for i in range(10)]
        axs[1].plot(x,y,marker=mark,color=color,label="P"+str(problem))
    axs[1].set_title(f"控制成 N={p['parameters']['N']}、每圖抽樣 {p['parameters']['ATTEMPTS']} 次的小圖")
    axs[1].set_xlabel("圖索引");axs[1].set_ylabel("實際保留邊數");axs[1].set_xticks(x);axs[1].grid(alpha=.2);axs[1].legend()
    return finish(fig,"同一個學號，P1 與 P2 用兩條隨機序列")


def interface_plot(p):
    fig,axs=plt.subplots(2,2,figsize=(13.4,9.1))
    table(axs[0,0],p,"B","P1：每列一條邊")
    table(axs[0,1],p,"A","P2：列為來源、欄為目的地")
    graph(axs[1,0],p["parameters"]["N"],a(p,"edges"),"兩個介面描述同一張圖")
    answers=a(p,"answers").ravel().astype(int)
    values(axs[1,1],[[name,"True" if v else "False"] for name,v in zip(p["info"]["answers_order"],answers)],"四條計算路線的實際回傳",["方法","結果"],font_size=17)
    return finish(fig,"先讀出箭頭，再共用同一個 DFS")

def queue_plot(p):
    h=a(p,"history");dup=np.where(h[:,3]>0)[0];chosen=int(h[dup[0],0]) if len(dup) else int(h[-1,0])
    fig,axs=plt.subplots(1,3,figsize=(16.2,5.4))
    axs[0].plot(h[:,0],h[:,1],"o-",color=BLUE,label="目前列數")
    axs[0].plot(h[:,0],h[:,2],"s--",color=ORANGE,label="不同端點對")
    axs[0].set_xlabel("已完成步數");axs[0].set_ylabel("列數");axs[0].set_title("相同端點，可以來自不同路線")
    axs[0].xaxis.set_major_locator(MaxNLocator(integer=True));axs[0].yaxis.set_major_locator(MaxNLocator(integer=True))
    axs[0].grid(alpha=.2);axs[0].legend(fontsize=10)
    if len(h)==1:
        axs[0].set_xlim(-.5,.5)
        axs[0].set_xticks([0])
        axs[0].set_yticks(sorted({int(h[0,1]),int(h[0,2])}))
    table(axs[1],p,"endpoints_%02d"%chosen,f"第{chosen}步：每列的起點、終點")
    table(axs[2],p,"coeff_%02d"%chosen,f"第{chosen}步：對原始邊的係數")
    reason={"zero_row":"已出現零列","at_most_one_row":"已剩至多一列","window_end":"已達設定追蹤步數"}[p["info"]["reason"]]
    return finish(fig,f"P1 逐步追蹤：{reason}")

def judge_plot(p):
    truth=a(p,"truth").ravel().astype(int);pred=a(p,"returned").ravel().astype(int);ok=a(p,"correct").ravel().astype(int)
    fig,axs=plt.subplots(1,2,figsize=(14.3,5.3))
    rows=[[i,"True" if t else "False","None" if q==-1 else ("True" if q else "False"),"AC" if z else "Bug"] for i,(t,q,z) in enumerate(zip(truth,pred,ok))]
    values(axs[0],rows,"每張小圖：真值、回傳、測試器判定",["索引","有環","回傳","結果"],font_size=15)
    cm=a(p,"confusion").astype(int).tolist()
    values(axs[1],[["False"]+cm[0],["True"]+cm[1]],"實際圖形與回傳值的對照",["實際有環","回傳 False","回傳 True","回傳 None"],font_size=12)
    modes={"dfs":"共用 DFS","always_false":"固定回傳 False","print_only":"只 print、沒有 return"}
    return finish(fig,f"原 P{p['parameters']['PROBLEM']} 測試器：{modes[p['parameters']['MODE']]}，{p['info']['passed']}/{p['info']['graphs']} 張 AC")

def timer_plot(p):
    e=a(p,"events").astype(int);x=np.arange(len(e));codes=e[:,0];timed=e[:,1]
    labels=["產生圖","轉換矩陣","計時開始","NX 建圖","NX 找環","學生函式","逐圖輸出","計時停止","總秒數輸出","學生 print"]
    fig,ax=plt.subplots(figsize=(14.6,6.4))
    for flag,color,label in [(0,GRAY,"計時區間外"),(1,BLUE,"計時區間內")]:
        ix=np.where(timed==flag)[0]
        ax.scatter(x[ix],codes[ix],s=60,c=color,label=label,zorder=3)
    for code in [2,7]:
        pos=np.where(codes==code)[0]
        for v in pos:ax.axvline(v,color=ORANGE,ls="--",lw=1.5)
    ax.set_yticks(range(10),labels);ax.invert_yaxis();ax.set_xlabel("當次執行的事件順序");ax.set_ylabel("實際呼叫的階段")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True));ax.grid(alpha=.2);ax.legend(loc="upper right",fontsize=11)
    return finish(fig,"產圖與轉換先完成；計時包住參考判定、學生函式與逐圖輸出")

def grading_plot(p):
    rows=a(p,"schedule");limit=float(a(p,"budget")[0,0]);fig,axs=plt.subplots(1,2,figsize=(14.1,5.2))
    labels=[f"G0 圖{i}" for i in range(5)]+["G1 圖0"]
    for i,row in enumerate(rows):
        _,start,stop,d,done,correct,score=row
        axs[0].barh(i,d,left=start,color=BLUE if done and correct else (ORANGE if done else "#c4cbd4"),height=.6)
    axs[0].axvline(limit,color=RED,ls="--",lw=2,label=f"共同預算 {limit:g} 秒")
    axs[0].set_yticks(range(6),labels);axs[0].invert_yaxis();axs[0].set_xlabel("情境中累計秒數");axs[0].set_title("依序完成五張小圖，再接大圖")
    axs[0].set_xlim(0,max(1,limit,float(rows[-1,2]))*1.08);axs[0].grid(axis="x",alpha=.2);axs[0].legend(fontsize=10)
    values(axs[1],[[labels[i],f"{r[2]:g}","是" if r[4] else "否",int(r[6])] for i,r in enumerate(rows)],"每張圖在同一預算內的結果",["案例","預定完成秒","完成","分數"],font_size=12)
    return finish(fig,f"2023 配分情境：本題 {p['info']['score']}/50 分")

def memory_plot(p):
    b=a(p,"csr_bytes");dense=a(p,"dense_bytes");fig,axs=plt.subplots(1,2,figsize=(14.4,5.2));left=np.zeros(2)
    for j,(label,color) in enumerate([("data",BLUE),("indices",ORANGE),("indptr",GREEN)]):
        axs[0].barh([0,1],b[:,j],left=left,color=color,label=label,height=.55);left+=b[:,j]
    axs[0].set_yticks([0,1],["關聯矩陣 B","鄰接矩陣 A"]);axs[0].invert_yaxis();axs[0].set_xlabel("KB（1 KB = 1000 bytes）")
    axs[0].xaxis.set_major_formatter(FuncFormatter(lambda v,pos:f"{v/1000:g}"))
    axs[0].set_title("實際建立的 CSR 三陣列");axs[0].grid(axis="x",alpha=.2);axs[0].legend(fontsize=10)
    rows=[[name,f"{int(b[i,3]):,}",f"{int(dense[i,0]):,}",f"{int(dense[i,1]):,}"] for i,name in enumerate(["B","A"])]
    values(axs[1],rows,"全部格子攤開時的形狀估算",["矩陣","CSR 實測","稠密 1 byte","稠密 8 bytes"],font_size=11)
    return finish(fig,f"N={p['parameters']['N']:,}、M={p['parameters']['M']:,}：只配置 CSR，按形狀估算稠密大小")

def retained_plot(p):
    counts=a(p,"counts").astype(int);times=a(p,"saved_seconds").ravel()
    rows=[[f"官方檔 P{r[0]}",r[1],r[3],r[4],f"{t:.6f}"] for r,t in zip(counts,times)]
    v=p["info"]["video_snapshot"]
    rows.append(["錄影 P1","畫面未顯示",len(v["AC_indices"]),len(v["Bug_indices"]),f"{v['saved_elapsed_seconds']:.6f}"])
    fig,ax=plt.subplots(figsize=(14.4,4.8))
    values(ax,rows,"各來源分別保留的輸出",["來源","execution count","AC 行數","Bug 行數","保存秒數"],font_size=16)
    return finish(fig,"三份保存結果，逐一保留各自的來源")

RENDERERS={"deadlock":deadlock_plot,"generator":generator_plot,"scripted":scripted_plot,"expectation":expectation_plot,
"capacity":capacity_plot,"dimension_loop":dimension_plot,"batch":batch_plot,"seeds":seeds_plot,
"interface":interface_plot,"queue":queue_plot,"judge":judge_plot,"timer":timer_plot,
"grading":grading_plot,"memory":memory_plot,"retained_source":retained_plot}

META=[
("01-deadlock","deadlock","deadlock","R₁→P₁→R₂→P₂→R₁ 的四步環，對應 P₁→P₂→P₁ 的兩步等待環。","兩張有向圖並列，下方的 A⁴ 與等待矩陣平方分別是四階與二階單位矩陣。"),
("02-deadlock-cancel","deadlock_cancel","deadlock","取消 P₁ 等待 R₂ 的箭頭後，兩張圖的環都打開；指定次方均為零。","資源圖少了一條等待邊，行程圖只剩單向箭頭，下方兩個冪矩陣全零。"),
("03-first-edge","generator_one","generator","同用 seed=0、四點、一輪抽樣：2021 留下零條邊，2023 留下 0→3。","兩張四點圖比較第一條邊是否保留，右表列出唯一的非自環抽樣 0→3。"),
("04-five-draws","generator_five","generator","相同的五次合格抽樣，2021 留三條、2023 留四條；第五次 0→3 是重複邊。","2021與2023的實際圖並列，右表列五輪端點與新邊、重複狀態。"),
("05-controlled-draws","scripted","scripted","七次端點抽樣包含一次自環；六輪合格抽樣中有兩次重複，最後留下四條有向邊。","左表逐次記錄自環重抽、重複丟棄與新邊加入；右圖顯示兩組互相反向的邊。"),
("06-expected-edges","expectation","expectation","允許重複抽樣時，不同邊數的期望逐漸低於抽樣次數；差額就是重複次數的期望。","左圖比較抽樣次數與不同邊數期望，右圖畫期望重複次數；兩圖都從零開始。"),
("07-directed-capacity","capacity","capacity","三個節點共有六個非對角位置；反向邊各占一格。","左圖畫三點之間的六條有向邊，右側鄰接矩陣的非對角元素全為1。"),
("08-shared-dimensions","dimensions","dimension_loop","原 gen_graph_list 只抽出一次尺寸：seed=103 得到 1775 點、6849 次邊抽樣，十次呼叫全部沿用。","左圖兩條水平序列，右表十個圖索引的 node_num 都為1775、edge_num 都為6849。"),
("09-redraw-dimensions","batch_redraw","batch","把初始化搬進迴圈後，這五張小圖的尺寸依序為 (7,3)、(7,5)、(4,3)、(6,2)、(7,2)。","節點數、要求邊抽樣數、實際保留邊數三條系列與逐圖數值表。"),
("10-seed-map","seeds","seeds","b08201054 先取出 8201054，P1、P2 分別使用 82010541、82010542，兩者都產生十張圖。","上表列學號數字、兩個種子與十張圖；下圖比較固定小尺寸時兩條隨機序列保留的邊數。"),
("11-input-interfaces","interface_hint","interface","官方五邊提示圖經過 P1、P2 介面，與直接 DFS、Kahn 的四個結果都為 True。","5×6關聯矩陣、6×6鄰接矩陣、原圖與四個True回傳並列。"),
("12-duplicate-rows","queue_diamond","queue","菱形 DAG 在第二步出現兩個 0→3；它們對原始邊的係數不同，最後判定仍是無環。","左圖記錄總列數與不同端點數；中表第二步有重複的0、3端點，右表列出不同的原邊係數。"),
("13-stub-results","judge_p1_stub","judge","固定回傳 False，在三張無環圖得到 AC，在兩張有環圖得到 Bug。","五張小圖的真值、False回傳與AC/Bug列表，右表顯示三個真陰性與兩個漏判。"),
("14-dfs-results","judge_p1_dfs","judge","實際執行同一份官方測試器，換成共用 DFS 後五張小圖全部 AC。","五張圖的真值與回傳逐項一致，右表只有正確的True與False分類。"),
("15-timing-scope","judge_p1_dfs","timer","實際呼叫順序顯示：產圖、轉換在計時之前；NetworkX、學生函式與逐圖輸出在兩個計時呼叫之間。","各階段按事件順序落點，灰點在計時區間外、藍點在內，橘虛線標出開始與停止。"),
("16-print-versus-return","judge_print_only","judge","只把答案 print 出來時，函式實際回傳 None；這五張圖都被原測試器判成 Bug。","真值仍有True與False，回傳欄全是None，五張圖的結果全為Bug。"),
("17-shared-budget","grading_partial","grading","這組情境的前五張圖累計 220 秒，最後一張預定在 310 秒完成；五分鐘內取得前五張的 40 分。","時間條依序排列六張圖，300秒虛線穿過最後一張；右表最後一張完成欄為否、分數為0。"),
("18-csr-memory","memory","memory","12,000 點、12,000 邊的實際 CSR 陣列，B 共 168,004 bytes、A 共 108,004 bytes。","左圖堆疊data、indices、indptr的實際大小；右表列CSR與同形狀稠密1-byte、8-byte估算。"),
("19-retained-output","retained","retained_source","官方檔的兩次保存輸出與錄影的保存輸出各自列出；執行編號、AC/Bug行數與秒數保持原來源。","官方檔P1、P2的execution count為23、24且各有10行Bug；錄影P1保留5行AC、5行Bug、0.132039秒。")
]

def render_all(data_path,out_dir,web_dir):
    data=json.loads(Path(data_path).read_text(encoding="utf-8"));out=Path(out_dir);web=Path(web_dir)
    out.mkdir(parents=True,exist_ok=True);web.mkdir(parents=True,exist_ok=True);items=[]
    for name,case,renderer,caption,alt in META:
        fig=RENDERERS[renderer](data["cases"][case]);native=out/(name+".png")
        fig.savefig(native,dpi=125,bbox_inches="tight");plt.close(fig)
        dest=web/(name+".webp")
        with Image.open(native) as im:
            w,h=im.size;im.convert("RGB").save(dest,quality=91,method=6)
        items.append({"key":"c2023-"+name,"name":name,"case":case,"renderer":renderer,"kind":"computed_figure",
                      "path":dest.as_posix(),"native_path":native.as_posix(),"width":w,"height":h,
                      "caption":caption,"alt":alt,"data_path":str(data_path)})
    (out/"manifest.json").write_text(json.dumps(items,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"figures":len(items),"manifest":str(out/"manifest.json")},ensure_ascii=False))
    return items

if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument("--data",default="experiments/output/cycle-detection2023/main/calculations.json")
    ap.add_argument("--out",default="experiments/output/cycle-detection2023/main/figures");ap.add_argument("--web",default="assets/diagrams/cycle-detection2023")
    z=ap.parse_args();render_all(z.data,z.out,z.web)
