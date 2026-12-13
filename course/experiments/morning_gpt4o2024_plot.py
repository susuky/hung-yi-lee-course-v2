"""圖中數字均由實際 results 產生。"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
from matplotlib import font_manager

FONT = "Microsoft JhengHei" if any(f.name == "Microsoft JhengHei" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
plt.rcParams.update({"font.family": [FONT, "DejaVu Sans"], "font.size": 11,
                     "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white", "axes.facecolor": "white"})
BLUE, ORANGE, GREEN = "#245d8d", "#b85b20", "#26745e"

def finish(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(path)

def make_figures(result, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    c = result["config"]
    f = result["formats"]
    fig, ax = plt.subplots(figsize=(11.8, 4.1), layout="constrained")
    words = c["words"]
    for row in range(3):
        for col, word in enumerate(words):
            modality = c["ast_modalities"][col] if row == 2 else ("text" if row == 0 else "speech")
            text = word if modality == "text" else "\n".join([" ".join(f"S{x}" for x in c["word_units"][col])])
            ax.add_patch(Rectangle((col, row), .96, .8,
                         facecolor="#dae9f4" if modality == "text" else "#fae6d7",
                         edgecolor=BLUE if modality == "text" else ORANGE, linewidth=1.2))
            ax.text(col+.48, row+.4, text, ha="center", va="center", fontsize=12)
    ax.set(xlim=(-.1, len(words)), ylim=(3.05, -.15), yticks=[.4, 1.4, 2.4],
           yticklabels=["完整文字", "完整聲音碼", "AST 選擇"], xticks=[])
    for spine in ax.spines.values(): spine.set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("每個詞都有兩種表示，AST 沿同一句話切換形式", fontsize=16, pad=16)
    fig.supxlabel("每格依詞順序排列；聲音時長由對齊資料記錄。切換後，內容接著往下走。", fontsize=11)
    paths["mixed_stream"] = finish(fig, directory/"mixed-stream.png")

    score = result["continuation"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained", gridspec_kw={"width_ratios":[1, 1.3]})
    matrix = np.array(score["sequence_probabilities"])
    ax = axes[0]
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(.6, matrix.max()))
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center",
                    color="white" if matrix[i,j]>.4 else "#163349", fontsize=13)
        ax.add_patch(Rectangle((score["selected_prompt"][i]-.45, i-.45), .9, .9, fill=False, edgecolor=ORANGE, linewidth=2.5))
    ax.set(xticks=range(3), xticklabels=["前綴 0","前綴 1","前綴 2"],
           yticks=range(3), yticklabels=["續文 0","續文 1","續文 2"])
    ax.set_title(f"固定一列續文，找最合適前綴\nCRA = {sum(score['correct'])}/{len(score['correct'])} = {score['cra']:.3f}")
    ax = axes[1]
    x = np.arange(len(score["raw_sequence_scores"]))
    for values, dx, label, color in [(score["raw_sequence_scores"],-.18,"完整詞表機率",BLUE),
                                    (score["conditional_sequence_scores"],.18,"限語音後重新正規化",ORANGE)]:
        bars = ax.bar(x+dx, values, .34, label=label, color=color)
        ax.bar_label(bars, fmt="%.4f", padding=4, fontsize=10)
    ax.set(xticks=x, xticklabels=[f"前綴 {i}" for i in x], ylabel="同一個兩 token 續文的分數",
           ylim=(0,max(score["conditional_sequence_scores"]+score["raw_sequence_scores"])*1.38))
    ax.legend(loc="upper center", fontsize=10)
    ax.set_title(f"逐步換分母：最高分前綴 {score['raw_winner']} → {score['conditional_winner']}")
    paths["cra_renorm"] = finish(fig, directory/"cra-renorm.png")

    a = result["alignment"]
    fig, axes = plt.subplots(2, 1, figsize=(11.8, 5.5), layout="constrained", gridspec_kw={"height_ratios":[1,1.25]})
    cmap = ListedColormap(["#ebedf0","#e5c89f","#accbe2","#c5b0d8","#92c5ad","#f0b78d","#bbcada"])
    top = np.array([a["a"], a["b"]])
    axes[0].imshow(top, cmap=cmap, vmin=0, vmax=6, aspect="auto")
    for row in range(2):
        for j, value in enumerate(top[row]):
            axes[0].text(j,row,str(value),ha="center",va="center",fontsize=14)
    axes[0].set(yticks=[0,1],yticklabels=["A","B"],xticks=range(top.shape[1]),
                xticklabels=[f"{i*a['tick_ms']:g}" for i in range(top.shape[1])],xlabel="原始時間位置（ms）")
    axes[0].set_title("上下同一欄，才是同一個時間點",fontsize=15)
    bottom = axes[1]
    for row, key in enumerate(["a_runs","b_runs"]):
        runs = a[key]
        for j,(u,n) in enumerate(zip(runs["units"],runs["durations"])):
            bottom.add_patch(Rectangle((j,row),.9,.8,facecolor=cmap(u),edgecolor="white"))
            bottom.text(j+.45,row+.4,f"碼 {u}\n{n} 格",ha="center",va="center",fontsize=12)
    bottom.set(xlim=(-.1,max(len(a["a_runs"]["units"]),len(a["b_runs"]["units"]))),
               ylim=(1.9,-.1),yticks=[.4,1.4],yticklabels=["A 壓縮","B 壓縮"],xticks=[])
    bottom.set_title("去重後只剩事件順序；保留每段長度，才可還原共同時間軸",fontsize=13)
    for spine in bottom.spines.values():spine.set_visible(False)
    paths["aligned_streams"] = finish(fig, directory/"aligned-streams.png")

    e = result["edge_duration"]
    fig, axes = plt.subplots(3,1,figsize=(11.7,7.4),layout="constrained",sharex=True)
    x = np.arange(len(e["units"]))
    edge_set = set(e["runs"]["starts"])
    axes[0].bar(x,e["nll_each_position"],color=[BLUE if i in edge_set else "#d9dfe4" for i in x])
    axes[0].set(ylabel="−ln p(正確碼)",title=f"邊界 CE = {e['edge_ce']:.6f}；逐格 CE = {e['all_position_ce']:.6f}")
    for i,u in enumerate(e["units"]):axes[0].text(i,e["nll_each_position"][i]+.04,f"碼{u}",ha="center",fontsize=10)
    axes[0].set_ylim(0,max(e["nll_each_position"])*1.3)
    axes[1].bar(x,result["duplex"]["autograd"]["direct_true_logit_grad"],color=ORANGE)
    axes[1].axhline(0,color="#73818b",linewidth=.8)
    axes[1].set(ylabel="正確碼 logit 的梯度",title="這個 CE 項直接監督的輸出列：只有邊界列")
    di=e["duration_prediction_indices"]
    axes[2].scatter(di,e["duration_targets"],label="實際長度",marker="s",s=80,color=BLUE)
    axes[2].scatter(di,e["duration_predictions"],label="預測長度",marker="x",s=95,color=ORANGE)
    for position,truth,pred in zip(di,e["duration_targets"],e["duration_predictions"]):
        axes[2].plot([position,position],[truth,pred],color="#8b9298",linewidth=2)
        axes[2].annotate(f"|誤差|={abs(truth-pred):g}",(position,max(truth,pred)),
                         xytext=(0,7),textcoords="offset points",ha="center",fontsize=10)
    axes[2].set(xticks=x,xlabel="輸出列索引 t（從 0 起算）",ylabel="持續幾格",
                title=f"Duration 延後 {e['duration_delay']} 格預測；L1 = {e['duration_l1']:.6f}")
    axes[2].set_ylim(0,max(e["duration_targets"]+e["duration_predictions"])+1.15)
    axes[2].legend(loc="upper left")
    paths["edge_duration"] = finish(fig,directory/"edge-duration.png")

    t = result["timeline"]
    fig,axes=plt.subplots(2,1,figsize=(12,4.7),layout="constrained",gridspec_kw={"height_ratios":[2,1]},sharex=True)
    for row,key,color in [(1,"a_intervals",BLUE),(0,"b_intervals",ORANGE)]:
        for start,end in t[key]:
            axes[0].broken_barh([(start*t["tick_seconds"],(end-start)*t["tick_seconds"])],(row-.26,.52),facecolors=color)
    axes[0].set(yticks=[0,1],yticklabels=["B","A"],ylim=(-.6,1.6),xlim=(0,t["total_seconds"]),
                title="同一段對話，同時保留兩個人的聲音")
    axes[0].grid(axis="x",alpha=.2)
    states=np.array(t["a_mask"])+2*np.array(t["b_mask"])
    axes[1].imshow(states[None,:],aspect="auto",extent=[0,t["total_seconds"],0,1],
                   interpolation="nearest",cmap=ListedColormap(["#e4e7eb",BLUE,ORANGE,GREEN]),vmin=0,vmax=3)
    axes[1].set(yticks=[],xlabel="時間（秒）",title=f"同時有聲 {t['overlap_seconds']:g}s　雙方安靜 {t['both_silent_seconds']:g}s　至少一人有聲 {t['either_voiced_seconds']:g}s")
    fig.supxlabel(f"A 第二段 → B 接話的 FTO = {t['selected_reply_fto_seconds']:+g}s；A 第一段 → B 附和 = {t['selected_backchannel_fto_seconds']:+g}s")
    paths["turn_timeline"]=finish(fig,directory/"turn-timeline.png")

    d=result["duplex"]
    fig,ax=plt.subplots(figsize=(11.7,4.7),layout="constrained")
    history=d["training"]["history"]
    steps=[h["step"] for h in history]
    for key,label,color in [("total","CE + L1",BLUE),("edge","邊界 CE",ORANGE),("duration","持續時間 L1",GREEN)]:
        ax.plot(steps,[h[key] for h in history],label=label,color=color,linewidth=2)
    ax.set(xlabel="Adam 更新次數",ylabel="本例訓練損失",title=f"{d['training']['sequences']} 組同步碼序列；{d['architecture']['parameter_count']:,} 個參數，兩聲道共用")
    ax.legend()
    ax.grid(alpha=.15)
    fig.supxlabel(f"總損失 {history[0]['total']:.4f} → {history[-1]['total']:.4f}；資料是講義指定的 0–5 整數碼。",fontsize=11)
    paths["duplex_training"]=finish(fig,directory/"duplex-training.png")

    fig,ax=plt.subplots(figsize=(8.7,7.0),layout="constrained")
    weights=np.array(d["sample"]["last_layer_cross_attention_a_to_b"])
    im=ax.imshow(weights,cmap="Blues",vmin=0,vmax=weights.max(),origin="upper")
    ax.set(xticks=range(0,len(weights),2),yticks=range(0,len(weights),2),
           xlabel="B 的輸入列 j：j=0 是 BOS，其餘放 uᴮ[j−1]",
           ylabel="A 的輸出列 t：要預測 uᴬ[t]",
           title="最後一層跨聲道 attention（四個 head 的平均）")
    fig.colorbar(im,ax=ax,label="attention 權重",shrink=.8)
    checks=d["checks"]
    fig.supxlabel(f"遮罩區最大值 {checks['forbidden_cross_attention_max']:g}；改第 {checks['changed_target_from_frame']} 格起的真值，前 0–{checks['unchanged_output_frames_inclusive'][1]} 列輸出差 {checks['future_unit_logits_max_difference']:g}",fontsize=11)
    paths["causal_attention"]=finish(fig,directory/"causal-attention.png")
    return paths
