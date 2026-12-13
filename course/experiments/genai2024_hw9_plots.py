"""HW9 的圖均由本次執行結果產生。"""
from pathlib import Path
import sys, json, re
ROOT=Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT/".venv/Lib/site-packages"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"Microsoft JhengHei","axes.unicode_minus":False,
                     "font.size":11,"axes.spines.top":False,"axes.spines.right":False})
BLUE="#286584";ORANGE="#c46b31";GREEN="#43846a";GRAY="#666c76"
METHODS=[("multistage","分段後合併",BLUE),("refinement","逐段修訂",ORANGE),("direct","整份直接摘要",GREEN)]

def save(fig, directory, name):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    path=directory/(name+".png");fig.savefig(path,dpi=140,bbox_inches="tight",facecolor="white");plt.close(fig)
    return path

def audio(output,figdir):
    d=np.load(Path(output)/"audio-first30.npz");wave,mel=d["wave"],d["mel"]
    fig,axes=plt.subplots(2,1,figsize=(10,6),layout="constrained",height_ratios=[1,2])
    t=np.arange(len(wave))/16000
    axes[0].plot(t[::16],wave[::16],lw=.6,color=BLUE)
    axes[0].set(xlim=(0,len(wave)/16000),ylabel="振幅",title=f"演講開頭 {len(wave)/16000:g} 秒：{len(wave):,} 個取樣值")
    im=axes[1].imshow(mel,origin="lower",aspect="auto",extent=[0,len(wave)/16000,0,mel.shape[0]],cmap="magma")
    axes[1].set(xlabel="片段時間（秒）",ylabel="Mel 頻帶",title=f"原版前處理輸出：{mel.shape[0]} × {mel.shape[1]:,}")
    fig.colorbar(im,ax=axes[1],label="正規化 log-Mel 值")
    return save(fig,figdir,"audio-mel")

def units(measured,figdir):
    d=measured["units"];labels=["Python 字元","UTF-8 bytes","空白切分項","Qwen tokens"]
    vals=[d["python_characters"],d["utf8_bytes"],d["whitespace_fields"],d["qwen_tokens"]]
    fig,ax=plt.subplots(figsize=(9,4.5),layout="constrained")
    bars=ax.barh(labels,vals,color=[BLUE,GRAY,GREEN,ORANGE]);ax.bar_label(bars,padding=4)
    ax.set(xlim=(0,max(vals)*1.18),xlabel="計數",title="同一段文字，四種長度")
    fig.text(.02,-.03,repr(d["text"]),fontsize=11)
    return save(fig,figdir,"length-units")

def chunks(measured,model,figdir):
    d=measured["chunks_by_width"];widths=list(d);n=[d[w]["count"] for w in widths]
    fig,axes=plt.subplots(1,2,figsize=(11,4.7),layout="constrained")
    x=np.arange(len(widths))
    bars=axes[0].bar(x,n,color=BLUE);axes[0].bar_label(bars,padding=3)
    axes[0].set(xticks=x,xticklabels=widths,xlabel="textwrap 的字元上限",ylabel="段數",title="同一份逐字稿，切段長度改變")
    chars=model["chunk_characters"]
    tokens=[len(model["chunks"][i]) for i in range(len(chars))]
    chosen=d[str(model["config"]["chunk_length"])]
    qt=chosen.get("qwen_tokens",[])
    pos=np.arange(len(chars));axes[1].bar(pos-.18,chars,.36,label="字元",color=BLUE)
    axes[1].bar(pos+.18,qt,.36,label="Qwen tokens",color=ORANGE)
    axes[1].set(xticks=pos,xticklabels=[str(i+1) for i in pos],xlabel="段落",ylabel="計數",
                title=f"本次上限 {model['config']['chunk_length']}：{len(chars)} 段")
    axes[1].set_ylim(0, max(chars + qt) * 1.30)
    axes[1].legend(loc="upper right")
    return save(fig,figdir,"chunk-lengths")

def budgets(model,figdir):
    groups=[("分段後合併",[r for r in model["calls"] if r["phase"].startswith("multistage")],BLUE),
            ("逐段修訂",[r for r in model["calls"] if r["phase"]=="refinement"],ORANGE),
            ("整份直接摘要",[r for r in model["calls"] if r["phase"]=="direct"],GREEN)]
    groups=[g for g in groups if g[1]]
    fig,axes=plt.subplots(1,3,figsize=(12,4.3),layout="constrained")
    for ax,title,fn in zip(axes,["模型呼叫次數","累積輸入 tokens","累積新輸出 tokens"],
                          [lambda rs:len(rs),lambda rs:sum(r["input_tokens"] for r in rs),lambda rs:sum(r["new_tokens"] for r in rs)]):
        vals=[fn(rs) for _,rs,_ in groups]
        bars=ax.bar(range(len(groups)),vals,color=[c for _,_,c in groups]);ax.bar_label(bars,padding=3,fontsize=10)
        ax.set(xticks=range(len(groups)),xticklabels=[n.replace("後","\n後").replace("段修","段\n修").replace("直接","直接\n") for n,_,_ in groups],
               ylim=(0,max(vals)*1.22),title=title)
    return save(fig,figdir,"actual-call-budget")

def trajectory(model,figdir):
    n=len(model["chunks"]);x=np.arange(1,n+1)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    for ax,key,title,color in [(axes[0],"multistage","各段獨立摘要",BLUE),(axes[1],"refinement","每一步的累積摘要",ORANGE)]:
        vals=list(map(len,model[key]["summaries"]));ax.plot(x,vals,"o-",color=color)
        for a,b in zip(x,vals):ax.annotate(str(b),(a,b),xytext=(0,7),textcoords="offset points",ha="center",fontsize=9)
        ax.set(xticks=x,xlabel="已處理到第幾段",ylabel="Python 字元數",title=title)
        ax.margins(y=.2)
    return save(fig,figdir,"summary-trajectory")

def word_trace(model,figdir):
    from opencc import OpenCC
    convert=OpenCC("s2t").convert
    groups=[("實力",["實力"]),("努力",["努力"]),("大志",["大志"]),
            ("大智／大致",["大智","大致"]),("軟實力",["軟實力"]),
            ("soft skill",["soft skill"]),("self skill",["self skill","self-skill"])]
    seqs=[("來源段落",model["chunks"]),("各段獨立摘要",model["multistage"]["summaries"]),
          ("逐段修訂結果",model["refinement"]["summaries"])]
    fig,axes=plt.subplots(1,3,figsize=(12,5.6),layout="constrained")
    for ax,(title,texts) in zip(axes,seqs):
        matrix=np.array([[int(any(k.lower() in convert(t).lower() for k in keys)) for t in texts] for _,keys in groups])
        ax.imshow(matrix,cmap=matplotlib.colors.ListedColormap(["#f0f1f2",BLUE]),vmin=0,vmax=1,aspect="auto")
        ax.set(xticks=range(len(texts)),xticklabels=range(1,len(texts)+1),
               yticks=range(len(groups)),yticklabels=[g[0] for g in groups],xlabel="段落／步驟",title=title)
        for y in range(len(groups)):
            for x in range(len(texts)):
                if matrix[y,x]:ax.text(x,y,"●",ha="center",va="center",color="white",fontsize=10)
    fig.suptitle("逐字比對的閱讀索引：深色表示該寫法出現",fontsize=14)
    return save(fig,figdir,"word-trace")

def formats(measured,figdir):
    rows=[]
    for r in measured["format_examples"]:
        text=r["text"] if r["case"]!="two_histories" else "第一筆 70；第二筆 99"
        text=text.replace("\n"," / ").replace("： ", "：[空白]")
        if r["case"]=="uppercase_extension":text += "（.JSON）"
        rows.append([text,"通過" if r["format_ok"] else "失敗",str(r["parsed_score"]),r["score_python_type"]])
    fig,ax=plt.subplots(figsize=(10,6.4),layout="constrained");ax.axis("off")
    tab=ax.table(cellText=rows,colLabels=["人工格式字串","原函式格式結果","取出的分數","Python 型別"],loc="center",
                 colWidths=[.50,.19,.17,.14],cellLoc="center");tab.auto_set_font_size(False);tab.set_fontsize(10);tab.scale(1,1.8)
    for (r,c),cell in tab.get_celld().items():
        cell.set_edgecolor("#d8dde2")
        if r==0:cell.set_facecolor("#dbe9ef")
    ax.set_title("直接執行原版 check_format：格式字串與解析結果",pad=14)
    return save(fig,figdir,"format-parser")

def grades(measured,figdir):
    rows=measured["grade_boundaries"]
    xs=[r["score"] for r in rows];ys=[r["summary"] for r in rows]
    fig,ax=plt.subplots(figsize=(9,4.5),layout="constrained")
    ax.step(xs,ys,where="post",color=BLUE,label="摘要 JSON（最多 9）",lw=2)
    ax.step(xs,[r["total"] for r in rows],where="post",color=ORANGE,label="再加完成問卷 1 分",lw=2)
    ax.scatter(xs,ys,color=BLUE,s=20)
    ax.set(xlim=(68,101),ylim=(0,10.6),xlabel="摘要評分（0–100）",ylabel="2024 作業分數",title="更新版 p59、p70–71：摘要 9 分＋問卷 1 分")
    ax.legend(loc="lower right")
    return save(fig,figdir,"grade-ladder")

def finals(model,figdir):
    rows=[]
    for key,label,color in METHODS:
        if model.get(key) is None:continue
        phase={"multistage":"multistage-final","refinement":"refinement","direct":"direct"}[key]
        call=[r for r in model["calls"] if r["phase"]==phase][-1]
        rows.append((label,len(model[key]["final"]),call["new_tokens"],call["max_new_tokens"],call["ended_with_eos"],color))
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    bars=axes[0].bar(range(len(rows)),[r[1] for r in rows],color=[r[5] for r in rows]);axes[0].bar_label(bars,padding=4)
    axes[0].axhspan(300,500,color=GREEN,alpha=.12,label="作業要求 300–500 字")
    axes[0].set(xticks=range(len(rows)),xticklabels=[r[0] for r in rows],ylabel="Python 字元數（含標點空白）",title="最終文字長度")
    axes[0].legend(fontsize=9)
    bars=axes[1].bar(range(len(rows)),[r[2] for r in rows],color=[r[5] for r in rows])
    axes[1].bar_label(bars,labels=[f"{r[2]} / {r[3]}\n"+("EOS" if r[4] else "達額度") for r in rows],padding=4,fontsize=10)
    axes[1].set(xticks=range(len(rows)),xticklabels=[r[0] for r in rows],
                ylim=(0,max(r[3] for r in rows)*1.28),ylabel="新增 tokens（含 EOS）",title="實際輸出／設定額度")
    return save(fig,figdir,"final-lengths")

def all_figures(output,figdir):
    output=Path(output)
    model=json.loads((output/"model-results.json").read_text(encoding="utf-8"))
    measured=json.loads((output/"mechanics-results.json").read_text(encoding="utf-8"))
    return [audio(output,figdir),units(measured,figdir),chunks(measured,model,figdir),
            budgets(model,figdir),trajectory(model,figdir),word_trace(model,figdir),
            formats(measured,figdir),grades(measured,figdir),finals(model,figdir)]
