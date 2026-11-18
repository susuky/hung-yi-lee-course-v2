"""Plots generated from the executed 2022 homework experiment."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family":["Microsoft JhengHei","DejaVu Sans"],"font.size":11,"axes.titlesize":13,"axes.labelsize":11,"axes.unicode_minus":False,"figure.facecolor":"white","axes.spines.top":False,"axes.spines.right":False})
COLORS=["#236f9c","#d77927","#379174","#a85c9b"]
LABELS={"all_bias":"18測項＋截距","all_no_bias":"18測項、不加截距","pm25_bias":"PM2.5＋截距","pm25_no_bias":"PM2.5、不加截距"}
def render_all(r,output_dir):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    manifest=[]
    def save(fig,number,slug,caption,alt):
        fig.tight_layout()
        png=out/f"{number:02d}-{slug}.png";webp=out/f"{number:02d}-{slug}.webp"
        fig.savefig(png,dpi=125,bbox_inches="tight")
        plt.close(fig)
        with Image.open(png) as im:
            width,height=im.size;im.save(webp,format="WEBP",quality=95,method=6)
        def path(p):
            try:return p.resolve().relative_to(ROOT).as_posix()
            except ValueError:return str(p)
        manifest.append(dict(key="la2022-regression-"+slug,kind="computed_figure",path=path(png),webp=path(webp),width=width,height=height,caption=caption,alt=alt))
    fig,ax=plt.subplots(figsize=(10.4,5.7))
    for m,days in enumerate([31,28,31,30,31,30,31,31,30,31,30,31],1):
        ax.barh(m,20,left=.5,color="#c1daeb",height=.70)
        ax.barh(m,2,left=20.5,color="#f0c080",height=.70)
        ax.barh(m,days-22,left=22.5,color="#a4d1bb",height=.70)
    ax.set(xlim=(.5,31.5),ylim=(12.8,.2),yticks=range(1,13),yticklabels=[f"{m}月" for m in range(1,13)],xticks=[1,5,10,15,20,21,22,23,25,28,31],xlabel="每個月份的日期",title="2017年資料：每月前20天訓練、接著2天驗證、其餘測試")
    from matplotlib.patches import Patch
    ax.set_title(ax.get_title(), pad=46)
    ax.legend(handles=[Patch(color="#c1daeb",label="訓練240天"),Patch(color="#f0c080",label="驗證24天"),Patch(color="#a4d1bb",label="測試101天")],loc="lower left",bbox_to_anchor=(0,1.02),ncol=3,frameon=False)
    save(fig,1,"month-splits","三份CSV保留相同測站的一整年資料；每月各自切窗，再把月份合併。測試區塊共101天、2424小時。","十二個月份的日期條帶，依序標出訓練、驗證與測試。")
    n=r["selected_N"];stride=n+1
    fig,ax=plt.subplots(figsize=(10.4,3.8))
    hourly=np.arange(n,48);strided=np.arange(n,48,stride)
    ax.scatter(hourly,np.ones(len(hourly)),s=35,color=COLORS[0],label="2022：逐小時")
    ax.scatter(strided,np.zeros(len(strided)),s=65,color=COLORS[1],label="2021：間隔N+1")
    for y in [0,1]:ax.axhline(y,color="#cbd4dc",zorder=0,lw=1)
    ax.axvspan(0,n-.3,color="#edf2f5",zorder=0)
    ax.set(xlim=(-.6,48),ylim=(-.6,1.6),yticks=[0,1],yticklabels=["每N+1小時","每1小時"],xticks=np.arange(0,49,4),xlabel="測試區塊內的目標小時（從0起算）",title=f"N={n}：同一段48小時，兩種測試取樣")
    ax.text(.02,.95,f"第一個答案在第{n}小時，使用前{n}小時",transform=ax.transAxes,va="top",fontsize=11)
    save(fig,2,"test-targets",f"N={n}時，2022的目標時刻從{n}開始逐小時前進；舊版產生器則每次前進{stride}小時。全年因此分別評估{r['test']['samples']}與{r['test']['strided_samples']}筆。","兩排時間點比較逐小時測試與每N加1小時測試，最前面的歷史時段為灰色。")
    fig,axes=plt.subplots(1,2,figsize=(12.3,5.3))
    for i,(key,arm) in enumerate(r["arms"].items()):
        ns=[x["N"] for x in arm["rows"]]
        for ax,field,title in [(axes[0],"train_mse","訓練MSE"),(axes[1],"validation_mse","原作業驗證MSE")]:
            vals=[x[field] for x in arm["rows"]]
            ax.plot(ns,vals,lw=1.8,color=COLORS[i],label=LABELS[key])
            ax.set(xlabel="歷史長度N（小時）",ylabel="MSE",title=title)
            ax.grid(alpha=.2)
        axes[1].scatter([arm["best_N"]],[arm["best_validation_mse"]],s=40,color=COLORS[i],zorder=3)
    axes[0].legend(frameon=False,fontsize=10)
    save(fig,3,"history-curves","每個N都重新擬合權重。左邊看訓練誤差，右邊用相同程式評估驗證資料；圓點標示各模型的驗證最低點。","多種特徵與截距設定的訓練及驗證曲線，驗證圖標出最低點。")
    fig,ax=plt.subplots(figsize=(10.4,5))
    for i,(key,arm) in enumerate(r["arms"].items()):
        ax.plot([x["N"] for x in arm["rows"]],[x["fixed_validation_mse"] for x in arm["rows"]],color=COLORS[i],lw=1.8,label=LABELS[key]+f"；最低N={arm['fixed_best_N']}")
        ax.scatter([arm["fixed_best_N"]],[arm["fixed_best_mse"]],color=COLORS[i],s=42)
    first=next(iter(r["arms"].values()))
    count=first["rows"][0]["fixed_validation_samples"]
    ax.set(xlabel="歷史長度N（小時）",ylabel="MSE",title=f"全部模型都評估同一批{count}個驗證時刻")
    ax.grid(alpha=.2);ax.legend(frameon=False)
    save(fig,4,"fixed-validation",f"每個月份都從第{first['fixed_start']}小時評分到47小時，合計{count}筆。曲線的比較保留相同目標時刻，歷史窗則使用各自的N。","固定相同驗證目標後的多條MSE曲線，圖例標示各自選出的N。")
    toy=r["toy"];x=np.array(toy["x"]);y=np.array(toy["y"]);xx=np.linspace(min(x)-.2,max(x)+.2,150);a,b=toy["with_bias_weights"];a0=toy["without_bias_slope"]
    fig,axes=plt.subplots(1,2,figsize=(10.7,4.8))
    axes[0].scatter(x,y,c="#26323c",s=55,zorder=4,label="資料")
    axes[0].plot(xx,a*xx+b,color=COLORS[0],label=f"{a:.3g}x{b:+.3g}")
    axes[0].plot(xx,a0*xx,color=COLORS[1],label=f"{a0:.3g}x")
    axes[0].set(xlabel="x",ylabel="y",title="截距讓直線上下移動");axes[0].legend(frameon=False)
    vals=[toy["with_bias_mse"],toy["without_bias_mse"]]
    axes[1].bar(["有截距","無截距"],vals,color=COLORS[:2],width=.55)
    for j,v in enumerate(vals):axes[1].text(j,v+max(vals)*.035,f"{v:.6g}",ha="center",fontsize=12)
    axes[1].set(ylabel="MSE",title="同一組資料，直接算回平方誤差")
    axes[1].set_ylim(0,max(vals)*1.25+.02)
    save(fig,5,"bias-example",f"有截距的擬合為y={a:.6g}x{b:+.6g}，無截距時斜率為{a0:.6g}；兩個MSE分別是{toy['with_bias_mse']:.6g}與{toy['without_bias_mse']:.6g}。","同一組小資料分別擬合有截距與通過原點的直線，旁邊比較MSE。")
    rows=[p for p in r["predictions"] if p["month"]==r["config"]["show_month"] and p["target_hour"]<r["config"]["trace_hours"]]
    h=np.array([p["target_hour"] for p in rows]);actual=np.array([p["actual"] for p in rows]);pred=np.array([p["prediction"] for p in rows]);persist=np.array([p["persistence"] for p in rows])
    fig,axes=plt.subplots(2,1,figsize=(11.5,6),sharex=True,gridspec_kw={"height_ratios":[2,1]})
    axes[0].plot(h,actual,color="#27343e",lw=2,label="真值")
    axes[0].plot(h,pred,color=COLORS[0],lw=1.5,label="線性模型")
    axes[0].plot(h,persist,color=COLORS[1],alpha=.75,lw=1.3,label="沿用上一小時")
    axes[0].set(ylabel="PM2.5",title=f"{r['config']['show_month']}月測試區塊：{len(rows)}筆連續預測")
    axes[0].legend(frameon=False,ncol=3)
    err=pred-actual
    axes[1].bar(h,err,color=np.where(err>=0,COLORS[1],COLORS[0]),width=.7)
    axes[1].axhline(0,color="#66727b",lw=.7)
    axes[1].set(xlabel="區塊內的小時（從0起算）",ylabel="預測−真值")
    save(fig,6,"hourly-trace",f"固定已選出的 N={n} 與權重。圖示 {r['config']['show_month']} 月測試區塊前 {r['config']['trace_hours']} 小時內的 {len(rows)} 個可用目標。下圖保留誤差的正負，可看出高估與低估發生在哪幾個小時。","真值、模型預測和上一小時基準的時間曲線，下方列出每小時有正負號的殘差。")
    monthly=r["test"]["monthly"];m=np.arange(1,13)
    fig,axes=plt.subplots(1,2,figsize=(12.3,4.8),gridspec_kw={"width_ratios":[1.6,1]})
    axes[0].bar(m-.18,[x["mse"] for x in monthly],width=.35,color=COLORS[0],label="模型")
    axes[0].bar(m+.18,[x["persistence_mse"] for x in monthly],width=.35,color=COLORS[1],label="上一小時")
    axes[0].set(xticks=m,xlabel="月份",ylabel="MSE",title="把平均誤差拆回月份");axes[0].legend(frameon=False)
    axes[1].bar(m,[x["samples"] for x in monthly],color="#7295a9",width=.65)
    axes[1].set(xticks=m,xlabel="月份",ylabel="測試筆數",title="月份長度決定評分筆數")
    save(fig,7,"monthly-errors",f"全年MSE={r['test']['mse']:.6f}由每筆平方誤差平均而來；月份MSE按各月筆數加權，也得到同一數值。十二個月直接等權平均則為{r['test']['unweighted_monthly_mean']:.6f}。","左圖逐月比較模型與上一小時基準的MSE，右圖顯示各月測試筆數。")
    y=np.array([p["actual"] for p in r["predictions"]]);p=np.array([p["prediction"] for p in r["predictions"]]);p0=np.array([p["persistence"] for p in r["predictions"]]);low=min(float(y.min()),float(p.min()),float(p0.min()))-2;high=max(float(y.max()),float(p.max()),float(p0.max()))+2
    fig,axes=plt.subplots(1,2,figsize=(10.7,5),sharex=True,sharey=True)
    for ax,values,title,col in [(axes[0],p,f"模型 MSE={r['test']['mse']:.4f}",COLORS[0]),(axes[1],p0,f"上一小時 MSE={r['test']['persistence_mse']:.4f}",COLORS[1])]:
        ax.scatter(y,values,s=8,alpha=.22,color=col,rasterized=True)
        ax.plot([low,high],[low,high],color="#5b646b",lw=1)
        ax.set(xlim=(low,high),ylim=(low,high),xlabel="真值",title=title,aspect="equal")
    axes[0].set_ylabel("預測")
    save(fig,8,"prediction-scatter",f"兩圖使用相同的{len(y)}筆測試目標與相同座標尺度。對角線表示預測等於真值，離線越遠的點對MSE貢獻越大。","線性模型與上一小時基準的預測對真值散點圖，兩邊共用相同座標尺度。")
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return manifest

if __name__=="__main__":
    result=json.loads((ROOT/"experiments/output/la-regression2022/default/results.json").read_text("utf-8"))
    manifest=render_all(result,ROOT/"assets/diagrams/la-regression2022")
    print(json.dumps({"status":"rendered","figures":len(manifest),"paths":[a["path"] for a in manifest]},ensure_ascii=False),flush=True)
