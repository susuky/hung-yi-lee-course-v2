"""Figures computed from saved HW3 requests, exports, and local inference."""
from pathlib import Path
import json, textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.family":"Microsoft JhengHei", "font.size":14,
                     "axes.unicode_minus":False,"axes.spines.top":False,
                     "axes.spines.right":False,"figure.facecolor":"#fcfaf5",
                     "axes.facecolor":"#fcfaf5","savefig.facecolor":"#fcfaf5"})
COLORS={"gemini":"#147d92","openai":"#d37828","user":"#dfeef1","assistant":"#f7e3c9"}
NAMES={"gemini":"Gemini 原函式","openai":"OpenAI 原函式"}

def phases(data, branch):
    calls=data["branches"][branch]["calls"]
    n=len(data["config"]["role_inputs"])
    reset_count=data["branches"][branch]["role"]["reset"]["new_call_count"]
    after=2+n+reset_count
    return {"summary":calls[0],"role":calls[1:2+n],
            "reset":calls[2+n:after],"after":calls[after],"custom":calls[after+1:]}

def save(fig, directory, name):
    path=Path(directory)/name
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=150,bbox_inches="tight")
    plt.close(fig)
    return path.as_posix()

def history_counts(data, directory):
    n=len(data["config"]["role_inputs"])
    labels=["角色開場"]+[f"第 {i+1} 輪" for i in range(n)]+["重設後提問"]
    fig,ax=plt.subplots(figsize=(10.8,4.8))
    x=np.arange(len(labels))
    for b,dx in [("gemini",-0.18),("openai",0.18)]:
        p=phases(data,b);vals=[len(c["messages"]) for c in p["role"]]+[len(p["after"]["messages"])]
        bars=ax.bar(x+dx,vals,.34,label=NAMES[b],color=COLORS[b])
        ax.bar_label(bars,padding=4)
    ax.set_xticks(x,labels);ax.set_ylabel("這次呼叫傳入的訊息筆數")
    ax.set_title("歷史是每一輪重新組好的輸入",pad=18)
    ax.set_ylim(0,max(2*n+1,3)+1.6);ax.legend(ncols=2,loc="upper left")
    ax.text(0,-.22,"筆數按原函式 messages 計算；模型模板另外加入的標記未列在這裡。",
            transform=ax.transAxes,fontsize=11,color="#555")
    return save(fig,directory,"history-counts.png")

def prompt_placement(data,directory):
    fig,axes=plt.subplots(2,1,figsize=(11,6.2))
    prompt=data["config"]["custom_prompt"]
    for ax,b in zip(axes,["gemini","openai"]):
        msgs=phases(data,b)["custom"][-1]["messages"]
        ax.set_xlim(0,len(msgs));ax.set_ylim(0,1);ax.axis("off")
        ax.set_title(NAMES[b]+"：最後一輪自訂任務",loc="left",pad=12,fontsize=16)
        for i,m in enumerate(msgs):
            content=m["content"]
            if content==prompt:
                label="任務提示"
            elif content.startswith(prompt+"\n"):
                label="任務提示\n＋ "+content[len(prompt)+1:]
            else:
                label="\n".join(textwrap.wrap(content,20))
            box=FancyBboxPatch((i+.035,.16),.93,.66,boxstyle="round,pad=0.018",
                               facecolor=COLORS[m["role"]],edgecolor="#809399",linewidth=1)
            ax.add_patch(box);role_label = "model" if b=="gemini" and m["role"]=="assistant" else m["role"]
            ax.text(i+.5,.70,role_label,ha="center",fontsize=12,color="#56666c")
            ax.text(i+.5,.45,label,ha="center",va="center",fontsize=13)
            ax.text(i+.5,.08,str(i),ha="center",fontsize=10,color="#666")
    fig.suptitle("提示放在前面，或接在當前輸入之前",fontsize=20,y=1.01)
    fig.tight_layout(h_pad=2)
    return save(fig,directory,"prompt-placement.png")

def export_projection(data,directory):
    history=data["branches"]["openai"]["role"]["history"]
    dialogue=data["branches"]["openai"]["role"]["grader_dialogue"]
    stored=[len(history),len(history)]
    projected=[sum(x.startswith("User: ") for x in dialogue.splitlines()),
               sum(x.startswith("Bot: ") for x in dialogue.splitlines())]
    fig,ax=plt.subplots(figsize=(9.6,4.8));x=np.arange(2)
    a=ax.bar(x-.18,stored,.34,label="part2.json 的對話",color="#147d92")
    b=ax.bar(x+.18,projected,.34,label="貼進 grader 的文字",color="#d37828")
    ax.bar_label(a,padding=4);ax.bar_label(b,padding=4)
    ax.set_xticks(x,["使用者訊息","模型回覆"]);ax.set_ylabel("筆數")
    ax.set_ylim(0,max(stored+projected)+1.5)
    ax.legend(ncols=2,loc="upper left")
    ax.set_title("角色提示省略，第一句模型回覆保留",pad=18)
    return save(fig,directory,"export-projection.png")

def temperature_plot(data,directory):
    experiment=data["temperature_example"];rows=experiment["rows"]
    fig,axes=plt.subplots(1,len(rows),figsize=(11.4,4.4),sharey=True)
    axes=np.atleast_1d(axes)
    for ax,row in zip(axes,rows):
        probs=np.asarray(row["probabilities"])
        names=[chr(65+i) for i in range(len(probs))]
        bars=ax.bar(names,probs,color=["#147d92","#d37828","#7a6696"][:len(probs)])
        ax.bar_label(bars,labels=[f"{p*100:.1f}%" for p in probs],padding=4)
        ax.set_ylim(0,1);ax.set_title(f"T = {row['temperature']:g}")
        ax.set_xlabel(f"熵 {row['entropy_bits']:.3f} bits")
    axes[0].set_ylabel("下一個候選的機率")
    fig.suptitle("同一組分布，調整 temperature",fontsize=19)
    fig.tight_layout()
    return save(fig,directory,"temperature.png")

def token_history(data,directory):
    n=len(data["config"]["role_inputs"])
    labels=["角色開場"]+[f"第 {i+1} 輪" for i in range(n)]+["重設後提問"]
    fig,ax=plt.subplots(figsize=(10.8,4.8));x=np.arange(len(labels))
    maxima=[]
    for b,dx in [("gemini",-.18),("openai",.18)]:
        p=phases(data,b);values=[c["input_tokens"] for c in p["role"]]+[p["after"]["input_tokens"]]
        maxima+=values
        bars=ax.bar(x+dx,values,.34,color=COLORS[b],label=NAMES[b])
        ax.bar_label(bars,padding=4)
    ax.set_ylim(0,max(maxima)*1.28);ax.set_ylabel("Qwen 實際輸入 token 數")
    ax.set_xticks(x,labels);ax.legend(ncols=2,loc="upper left")
    ax.set_title("訊息文字經過模板後，才得到實際長度",pad=18)
    return save(fig,directory,"token-history.png")

def antonym_outputs(data,directory):
    inputs=data["config"]["custom_inputs"]
    gem=phases(data,"gemini")["custom"];oa=phases(data,"openai")["custom"]
    rows=[[word,"\n".join(textwrap.wrap(g["response"],30)),
           "\n".join(textwrap.wrap(o["response"],30))]
          for word,g,o in zip(inputs,gem,oa)]
    maxlines=max(len(v.splitlines()) for row in rows for v in row)
    fig,ax=plt.subplots(figsize=(11,max(3.1,1.3+len(rows)*.8*maxlines)))
    ax.axis("off")
    table=ax.table(cellText=rows,colLabels=["輸入字","Gemini 原函式的訊息排法","OpenAI 原函式的訊息排法"],
                   cellLoc="center",loc="center",colWidths=[.18,.41,.41])
    table.auto_set_font_size(False);table.set_fontsize(14)
    for (r,c),cell in table.get_celld().items():
        cell.set_edgecolor("#c9c5ba")
        cell.set_facecolor("#e6e3d9" if r==0 else "#fcfaf5")
        cell.set_height(.24*maxlines)
    ax.set_title("兩份原函式都接到同一個 Qwen 模型",pad=15,fontsize=19)
    return save(fig,directory,"antonym-outputs.png")

def stopping_plot(data,directory):
    n=len(data["config"]["role_inputs"]);m=len(data["config"]["custom_inputs"])
    fig,axes=plt.subplots(2,1,figsize=(11.8,7.4))
    cap=data["config"]["max_new_tokens"]
    for ax,b in zip(axes,["gemini","openai"]):
        calls=data["branches"][b]["calls"]
        r=data["branches"][b]["role"]["reset"]["new_call_count"]
        labels=["摘要","角色開場"]+[f"角色 {i+1}" for i in range(n)]+["重設開場"]*r+["重設後"]+[f"自訂 {i+1}" for i in range(m)]
        vals=[c["output_tokens_including_eos"] for c in calls]
        colors=[COLORS[b] if c["ended_with_eos"] else "#a64035" for c in calls]
        bars=ax.bar(range(len(vals)),vals,color=colors)
        ax.bar_label(bars,padding=3)
        ax.axhline(cap,color="#555",ls="--",lw=1.2,label=f"新增上限 {cap}")
        ax.set_xticks(range(len(vals)),labels,fontsize=11)
        ax.set_ylim(0,max(cap,max(vals))*1.22);ax.set_ylabel("新增 token（含 EOS）")
        ax.set_title(NAMES[b],loc="left",fontsize=15);ax.legend(loc="upper right")
    fig.suptitle("提前遇到結束 token，或用完新增上限",fontsize=20)
    fig.text(.05,.004,"藍／橘：最後一個 token 是 EOS；紅：尚未生成 EOS 就用完本次上限。",fontsize=11)
    fig.tight_layout(rect=(0,.035,1,.96))
    return save(fig,directory,"stopping-lengths.png")

def make_all(data,directory):
    funcs=[history_counts,prompt_placement,export_projection,temperature_plot,
           token_history,antonym_outputs,stopping_plot]
    paths=[f(data,directory) for f in funcs]
    Path(directory,"figures.json").write_text(json.dumps(paths,ensure_ascii=False,indent=2),encoding="utf-8")
    return paths

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--results",default="experiments/genai2024-hw3/local-default/results.json")
    p.add_argument("--figdir",default="assets/experiments/genai2024-hw3")
    args=p.parse_args()
    data=json.loads(Path(args.results).read_text(encoding="utf-8"))
    print(json.dumps(make_all(data,args.figdir),ensure_ascii=False))
