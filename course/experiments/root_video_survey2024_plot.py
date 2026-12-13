"""Figures for the video diffusion companion; all plotted values come from runs."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, NullFormatter
FONT=Path("C:/Windows/Fonts/msjh.ttc")
if FONT.exists():
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams["font.family"]=[font_manager.FontProperties(fname=str(FONT)).get_name(), "DejaVu Sans"]
plt.rcParams.update({"axes.unicode_minus":False,"font.size":11,
    "axes.spines.top":False,"axes.spines.right":False,
    "figure.facecolor":"white","axes.facecolor":"white","savefig.facecolor":"white"})
BLUE="#2563a6"; TEAL="#138a7c"; ORANGE="#d87924"; DARK="#263746"; GRAY="#64748b"; RED="#b73b43"

def finish(fig,directory,name):
    d=Path(directory);d.mkdir(parents=True,exist_ok=True)
    p=d/(name+".png")
    fig.savefig(p,dpi=125,bbox_inches="tight")
    plt.close(fig)
    return p

def render_temporal(r,directory):
    a=r["temporal"];e=a["test"]["example"];n=a["frames"]
    fig,axes=plt.subplots(1,2,figsize=(12,5.1),layout="constrained")
    ax=axes[0];t=np.arange(n)
    ax.plot(t,e["clean"],color=DARK,lw=2,label="乾淨位置")
    ax.plot(t,e["noisy"],"o:",color=GRAY,alpha=.7,label="含雜訊位置")
    ax.plot(t[1:-1],e["single"],"s-",color=ORANGE,label="單格輸入")
    ax.plot(t[1:-1],e["temporal"],"o-",color=TEAL,label="前、中、後三格輸入")
    ax.set(xlabel="影格位置",ylabel="一維物體位置",title="未參與訓練的一段直線運動")
    ax.legend(fontsize=9);ax.grid(alpha=.15)
    ax=axes[1];x=np.arange(2)
    for offset,key,label,color in [(-.19,"single_frame_mse","單格模型",ORANGE),
                                  (.19,"three_frame_mse","三格模型",TEAL)]:
        values=[a[k][key] for k in ["test","shuffled_test"]]
        bars=ax.bar(x+offset,values,.36,label=label,color=color)
        ax.bar_label(bars,labels=[f"{v:.4f}" for v in values],padding=4)
    maximum=max(a[k][j] for k in ["test","shuffled_test"] for j in ["single_frame_mse","three_frame_mse"])
    ax.set_xticks(x,["原本的時間順序","只打亂中間影格"])
    ax.set(ylabel="測試 MSE",ylim=(0,maximum*1.28),title="乾淨目標與含雜訊輸入一起打亂")
    ax.legend(fontsize=9);ax.grid(axis="y",alpha=.15)
    return finish(fig,directory,"temporal_fit")

def render_noise(r,directory):
    a=r["noise"];rows=a["rows"]
    selected=[rows[0],min(rows,key=lambda x:abs(x["rho"]-a["chosen_rho"])),rows[-1]]
    fig=plt.figure(figsize=(12,7),layout="constrained")
    gs=fig.add_gridspec(2,3,height_ratios=[1,1.1])
    for j,row in enumerate(selected):
        ax=fig.add_subplot(gs[0,j])
        ax.imshow(row["preview"],cmap="RdBu_r",vmin=-2.5,vmax=2.5,aspect="auto",interpolation="nearest")
        ax.set(title=f'共同雜訊占比 ρ={row["rho"]:g}',xlabel="不同雜訊座標",ylabel="影格")
    ax=fig.add_subplot(gs[1,:]);rho=[v["rho"] for v in rows]
    ax.plot(rho,[v["mean_variance"] for v in rows],"o-",color=GRAY,label="各格雜訊變異數（實算）")
    ax.plot(rho,[v["mean_cross_frame_correlation"] for v in rows],"s-",color=BLUE,label="跨格相關係數（實算）")
    ax.plot(rho,[v["adjacent_difference_variance"] for v in rows],"o-",color=ORANGE,label="相鄰差值變異數（實算）")
    ax.plot(rho,[v["expected_difference_variance"] for v in rows],"--",color=DARK,label="相鄰差值理論值 2(1-ρ)")
    ax.set(xlabel="ρ",ylabel="變異數／相關係數",title="每一格約為單位變異數，跨格關係隨 ρ 改變")
    ax.legend(ncol=2,fontsize=9);ax.grid(alpha=.18)
    return finish(fig,directory,"shared_noise")

def render_split(r,directory):
    a=r["split"];fig,ax=plt.subplots(figsize=(11,5.7),layout="constrained")
    train=set(a["train_clip_indices"])
    for i,w in enumerate(a["windows"]):
        ax.broken_barh([(w[0],len(w))],(i-.33,.66),facecolors=BLUE if i in train else ORANGE)
        ax.text(w[0]+len(w)/2,i,f"{w[0]}–{w[-1]}",color="white",ha="center",va="center",fontsize=10)
    ax.set_yticks(range(len(a["windows"])),[f'片段 {i} · '+("訓練" if i in train else "測試") for i in range(len(a["windows"]))])
    ax.invert_yaxis();ax.set_xlim(0,a["total_frames"])
    ax.set_xlabel("同一支原始影片的影格編號")
    ax.set_title(f'切完視窗才交錯分組：測試的 {a["test_distinct_frames"]} 格中，'
                 f'{a["overlapping_frames"]} 格已出現在訓練組')
    ax.grid(axis="x",alpha=.15)
    return finish(fig,directory,"clip_split")

def render_schedule(r,directory):
    a=r["schedules"];fig,axes=plt.subplots(1,2,figsize=(12,6.2),layout="constrained")
    ax=axes[0]
    for i,(start,stop) in enumerate(a["windows"]):
        ax.broken_barh([(start,stop-start)],(i-.35,.7),facecolors=BLUE,alpha=.8)
    ax.invert_yaxis()
    ax.set(xlabel="全域影格位置（左含、右不含）",ylabel="短視窗編號",
           title=f'{a["unique_frames"]} 格，由 {a["window_count"]} 個視窗覆蓋\n'
                 f'總共預測 {a["predicted_frame_positions"]} 個影格位置')
    ax.grid(axis="x",alpha=.15)
    ax=axes[1]
    for level,positions in enumerate(a["hierarchy_levels"],1):
        ax.scatter(positions,[level]*len(positions),s=20,color=TEAL)
        ax.text(a["hierarchy_intervals"]+2,level,str(len(positions)),va="center",fontsize=10)
    ax.scatter([0,a["hierarchy_intervals"]],[0,0],s=45,color=DARK,label="已知端點")
    ax.invert_yaxis();ax.set_yticks(range(len(a["hierarchy_levels"])+1))
    ax.set(xlabel="影格位置",ylabel="逐層填入的順序",
           title=f'兩端已知：{a["hierarchy_jobs"]} 個待填位置\n'
                 f'{len(a["hierarchy_levels"])} 層；右側數字為各層工作數')
    ax.legend(fontsize=9);ax.grid(alpha=.15)
    return finish(fig,directory,"long_schedules")

def render_drift(r,directory):
    a=r["drift"];fig,axes=plt.subplots(1,2,figsize=(12,5.4),layout="constrained")
    t=a["time"];ax=axes[0]
    ax.plot(t,a["walk_std"],color=ORANGE,lw=2,label="逐步累加（實算標準差）")
    ax.plot(t,a["bridge_std"],color=TEAL,lw=2,label="兩端固定（實算標準差）")
    ax.plot(t,a["walk_expected_std"],"--",color=DARK,lw=1,label="逐步累加理論值")
    ax.plot(t,a["bridge_expected_std"],":",color=BLUE,lw=2,label="兩端固定理論值")
    ax.set(xlabel="時間位置 t",ylabel="誤差標準差",title=f'{a["trials"]:,} 次隨機實驗，單步 σ={a["sigma"]:g}')
    ax.legend(fontsize=9);ax.grid(alpha=.15)
    ax=axes[1]
    for i,(walk,bridge) in enumerate(zip(a["walk_examples"][:3],a["bridge_examples"][:3])):
        ax.plot(t,walk,color=ORANGE,alpha=.45,label="累加誤差" if i==0 else None)
        ax.plot(t,bridge,color=TEAL,alpha=.75,label="扣掉終點偏移後" if i==0 else None)
    ax.axhline(0,color=GRAY,lw=.7)
    ax.set(xlabel="時間位置 t",ylabel="誤差",title="同一條誤差路徑，加上兩端約束")
    ax.legend(fontsize=9);ax.grid(alpha=.15)
    return finish(fig,directory,"drift_bridge")

def render_merge(r,directory):
    a=r["merge"];fig,axes=plt.subplots(2,1,figsize=(11,6.2),layout="constrained",height_ratios=[2.2,1])
    ax=axes[0]
    for i,(start,values) in enumerate(zip(a["starts"],a["candidates"])):
        ax.plot(np.arange(len(values))+start,values,"o--",alpha=.65,label=f"視窗 {i} 的下一步候選")
    ax.plot(a["merged"],"s-",color=DARK,lw=2.3,label="加權合併後的全域狀態")
    ax.set(ylabel="下一步的標量 latent",title="重疊位置的多個提案，在每一步去噪時合併")
    ax.legend(ncol=2,fontsize=9);ax.grid(alpha=.15)
    ax=axes[1]
    bars=ax.bar(range(len(a["denominator"])),a["denominator"],color=TEAL,width=.7)
    ax.bar_label(bars,padding=3)
    ax.set(xlabel="全域影格位置",ylabel="權重總和",ylim=(0,max(a["denominator"])*1.4),
           title="分母只加總這個位置收到的權重")
    return finish(fig,directory,"co_denoising")

def render_motion(r,directory):
    a=r["motion"];fig,axes=plt.subplots(1,4,figsize=(12,4),layout="constrained")
    for ax,key,title in zip(axes,["first","next","warped","valid"],
            ["前一格","下一格：右移＋新露出的區域","前一格右移兩格","可對照區域＝白色"]):
        ax.imshow(a[key],cmap="gray",vmin=0,vmax=1,interpolation="nearest")
        ax.set_title(title,fontsize=10);ax.set_xticks([]);ax.set_yticks([])
        for s in ax.spines.values():s.set_visible(False)
    axes[0].set_xlabel(f'直接比較 MSE={a["unwarped_mse"]:.4f}',fontsize=10)
    axes[1].set_xlabel(f'新露出 {a["newly_visible_pixels"]} 個像素',fontsize=10)
    axes[2].set_xlabel(f'右移後全圖 MSE={a["warped_unmasked_mse"]:.4f}',fontsize=10)
    axes[3].set_xlabel(f'可見區域 MSE={a["warped_visible_mse"]:.4f}',fontsize=10)
    return finish(fig,directory,"motion_visibility")

def render_moments(r,directory):
    a=r["metrics"];fig,axes=plt.subplots(1,2,figsize=(12,5.4),layout="constrained")
    ax=axes[0];c=np.array(a["corners"]);v=np.array(a["axes"])
    ax.scatter(c[:,0],c[:,1],s=85,color=BLUE,label="四個角落")
    ax.scatter(v[:,0],v[:,1],s=85,marker="^",color=ORANGE,label="四個軸端")
    ax.axhline(0,color=GRAY,lw=.7);ax.axvline(0,color=GRAY,lw=.7)
    ax.set(xlim=(-1.8,1.8),ylim=(-1.8,1.8),xlabel="特徵 1",ylabel="特徵 2",
           title=f'同樣的平均與共變異數\nGaussian 距離約 {a["same_moments_distance"]:.1g}')
    ax.set_aspect("equal");ax.legend(fontsize=9);ax.grid(alpha=.12)
    ax=axes[1];rows=a["sample_bias"];x=[v["n"] for v in rows]
    means=np.array([v["mean"] for v in rows])
    ax.fill_between(x,[v["p10"] for v in rows],[v["p90"] for v in rows],color=BLUE,alpha=.13,label="實驗的第 10–90 百分位")
    ax.plot(x,means,"o-",color=BLUE,label="平均距離")
    for n,value in zip(x,means):ax.annotate(f"{value:.4f}",(n,value),xytext=(5,6),textcoords="offset points",fontsize=10)
    ax.set_xscale("log",base=2);ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, pos: f"{value:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(x,[str(n) for n in x])
    ax.set(xlabel="兩邊各抽幾筆資料（對數刻度）",ylabel="Gaussian 距離（對數刻度）",
           title=f'兩邊都從 N(0,1) 抽樣\n每種樣本量重複 {rows[0]["trials"]} 次')
    ax.legend(fontsize=9);ax.grid(alpha=.15)
    return finish(fig,directory,"gaussian_moments")

def render_conditional(r,directory):
    a=r["metrics"];fig,axes=plt.subplots(1,3,figsize=(12,4.6),layout="constrained")
    t=np.arange(5)
    for j,direction in enumerate([1,-1]):
        ax=axes[j]
        for start in [-1,-.3,.3,1]:ax.plot(t,start+direction*t,color=BLUE,alpha=.6)
        ax.set(xlabel="時間",ylabel="一維位置",title="向右的四段影片" if direction==1 else "向左的四段影片")
        ax.grid(alpha=.15)
    ax=axes[2]
    values=[a["unconditional_distance"],a["right_condition_distance"],a["left_condition_distance"]]
    bars=ax.bar(["整批混合","條件：向右","條件：向左"],values,color=[GRAY,BLUE,TEAL])
    ax.bar_label(bars,labels=[f"{v:g}" for v in values],padding=4)
    ax.set(ylabel="交換指令前後的 Gaussian 距離",ylim=(0,5.2),title="把兩組影片的指令全部對調")
    ax.tick_params(axis="x",labelsize=10);ax.grid(axis="y",alpha=.15)
    fig.suptitle(f'相同八段影片；依指令方向正確率 {a["reference_direction_accuracy"]:.0%} → {a["swapped_direction_accuracy"]:.0%}',fontsize=14)
    return finish(fig,directory,"conditional_distribution")

def render_audio(r,directory):
    a=r["audio"];fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout="constrained")
    t=np.arange(len(a["audio"]))*1000/a["fps"];ax=axes[0]
    ax.step(t,a["audio"],where="mid",color=BLUE,lw=2,label="聲音事件")
    ax.step(t,a["jaw"],where="mid",color=ORANGE,lw=2,label="嘴部動作事件")
    ax.set(xlabel="時間（毫秒）",ylabel="事件強度",ylim=(-.05,1.25),title="次數相同，時間可以錯開")
    ax.legend(fontsize=9);ax.grid(alpha=.15)
    ax=axes[1];rows=a["correlations"]
    ax.stem([v["lag_frames"] for v in rows],[v["cosine"] for v in rows],basefmt=" ")
    ax.set(xlabel="嘴部相對聲音的延遲（影格）",ylabel="重疊範圍 cosine",
           ylim=(-.05,1.2),title=f'最佳對齊：晚 {a["best_lag_frames"]} 格 = {a["best_lag_ms"]:g} 毫秒')
    ax.grid(alpha=.15)
    return finish(fig,directory,"audio_alignment")

def render_world(r,directory):
    a=r["world"];fig,axes=plt.subplots(1,2,figsize=(12,5.1),layout="constrained")
    ax=axes[0]
    ax.plot(a["time"],a["real_positions"],"o-",color=BLUE,label="正常位置")
    ax.plot(a["time"],a["generated_positions"],"s--",color=ORANGE,label="一次跳位")
    ax.set(xlabel="時間（秒）",ylabel="位置（公尺）",title=f'第 5 秒跳到 {a["generated_positions"][5]:g} 公尺，再跳回來')
    ax.legend(fontsize=9);ax.grid(alpha=.15)
    ax=axes[1];values=a["speeds"]
    bars=ax.bar(np.arange(1,len(values)+1),values,
                color=[RED if v>a["threshold"] else TEAL for v in values])
    ax.bar_label(bars,padding=3)
    ax.axhline(a["threshold"],color=DARK,ls="--",label=f'異常門檻 {a["threshold"]:g} m/s')
    ax.set(xlabel="一秒區間的結束時間",ylabel="推算速度（m/s）",
           ylim=(0,max(max(values),a["threshold"])*1.22),
           title=f'異常 {a["outlier_count"]}/{a["speed_count"]} = {a["outlier_fraction"]:.1%}\n'
                 f'移除異常後，速度分布距離 = {a["filtered_speed_wasserstein"]:g}')
    ax.legend(fontsize=9);ax.grid(axis="y",alpha=.15)
    return finish(fig,directory,"world_outliers")

RENDERERS={
    "temporal_fit":render_temporal,"shared_noise":render_noise,
    "clip_split":render_split,"long_schedules":render_schedule,
    "drift_bridge":render_drift,"co_denoising":render_merge,
    "motion_visibility":render_motion,"gaussian_moments":render_moments,
    "conditional_distribution":render_conditional,"audio_alignment":render_audio,
    "world_outliers":render_world}
def render_all(results,directory):
    return {name:function(results,directory) for name,function in RENDERERS.items()}

if __name__=="__main__":
    import json
    r=json.loads(Path("experiments/output/root-video-survey2024/results.json").read_text(encoding="utf-8"))
    paths=render_all(r,"assets/experiments/root-video-survey2024")
    print(json.dumps({k:str(v) for k,v in paths.items()},ensure_ascii=False,indent=2))
