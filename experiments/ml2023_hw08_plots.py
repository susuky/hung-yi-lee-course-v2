"""Plots computed from saved arrays; labels always read the current run."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams.update({"font.family":"Microsoft JhengHei","axes.unicode_minus":False,
                     "font.size":11,"figure.dpi":120,"savefig.dpi":150,
                     "axes.spines.top":False,"axes.spines.right":False})
BLUE="#2563a6"
ORANGE="#c86429"
GREEN="#32836c"

def picture(ax, a, title=None):
    ax.imshow(np.clip((a+1)/2,0,1),interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    if title: ax.set_title(title,fontsize=10,pad=5)

def save(fig, folder, name):
    path=Path(folder)/name
    fig.savefig(path,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    return str(path)

def plot_all(output, figures):
    output, figures=Path(output),Path(figures)
    figures.mkdir(parents=True,exist_ok=True)
    r=json.loads((output/"results.json").read_text(encoding="utf-8"))
    m=json.loads((output/"mechanics.json").read_text(encoding="utf-8"))
    a=np.load(output/"arrays.npz")
    b=np.load(output/"mechanics-arrays.npz")
    paths=[]
    names={"clean":"一般 AE","denoising":"去噪 AE"}
    n=6
    fig,ax=plt.subplots(3,n,figsize=(12,6.7))
    rows=[("保留檢查的原圖",a["audit_original"]),
          ("一般 AE 重建",a["clean_audit_reconstruction"]),
          ("去噪 AE 重建",a["denoising_audit_reconstruction"])]
    for i,(label,imgs) in enumerate(rows):
        for j in range(n):
            picture(ax[i,j],imgs[j],f"原列 {r['data']['first_indices']['audit'][j]}" if i==0 else None)
        ax[i,0].set_ylabel(label,labelpad=13)
    fig.suptitle(f"同一批正常人臉，經過 {r['bottleneck']} 個數字後剩下什麼？",fontsize=16)
    fig.tight_layout(rect=(0,0,1,.95))
    paths.append(save(fig,figures,"01-real-faces.png"))

    fig,ax=plt.subplots(1,2,figsize=(12,4.3))
    for name,c in [("clean",BLUE),("denoising",ORANGE)]:
        h=r["arms"][name]["history"]; ep=[v["epoch"] for v in h]
        ax[0].plot(ep,[v["train_online_mse"] for v in h],label=names[name],color=c)
        ax[1].plot(ep,[v["valid_clean_mse"] for v in h],label=names[name],color=c)
        best=r["arms"][name]
        ax[1].scatter(best["best_epoch"],best["best_valid_clean_mse"],color=c,zorder=4)
        ax[1].annotate(f"第 {best['best_epoch']} 輪",
            (best["best_epoch"],best["best_valid_clean_mse"]),
            xytext=(-46,18 if name=="clean" else 38),textcoords="offset points",color=c,
            arrowprops={"arrowstyle":"-","color":c})
    for q in ax: q.set_xlabel("訓練輪數"); q.set_ylabel("每張、每個通道元素的平均平方誤差");q.grid(alpha=.18);q.legend()
    ax[0].set_title("訓練中見過的各批誤差（依張數加權）")
    ax[1].set_title(f"{r['data']['role_counts']['valid']} 張固定乾淨驗證圖；由這條曲線選模型")
    fig.tight_layout()
    paths.append(save(fig,figures,"02-training-curves.png"))

    fig,ax=plt.subplots(4,n,figsize=(12,8.6))
    rows=[("乾淨原圖",a["audit_original"]),
          (f"加噪輸入 σ={r['config']['audit_sigma']:g}",a["audit_noisy"]),
          ("一般 AE 輸出",a["clean_audit_restored"]),
          ("去噪 AE 輸出",a["denoising_audit_restored"])]
    for i,(label,imgs) in enumerate(rows):
        for j in range(n): picture(ax[i,j],imgs[j])
        ax[i,0].set_ylabel(label,labelpad=12)
    stats=[r["audit_corruption_mse"],r["arms"]["clean"]["noisy_restoration_mse"],
           r["arms"]["denoising"]["noisy_restoration_mse"]]
    fig.suptitle("與乾淨原圖比較：保留加噪圖 {:.5f}；一般 AE {:.5f}；去噪 AE {:.5f}".format(*stats),fontsize=13)
    fig.tight_layout(rect=(0,0,1,.95))
    paths.append(save(fig,figures,"03-noise-restoration.png"))

    fig,ax=plt.subplots(1,2,figsize=(12,4.5))
    for q,name in zip(ax,["clean","denoising"]):
        v=r["arms"][name]; cal=a[name+"_calibration_mse"]; audit=a[name+"_audit_mse"]
        bins=np.linspace(0,max(cal.max(),audit.max())*1.02,28)
        q.hist(cal,bins=bins,alpha=.42,color=BLUE,label=f"定門檻 {len(cal)} 張")
        q.hist(audit,bins=bins,histtype="step",linewidth=2,color=ORANGE,label=f"獨立檢查 {len(audit)} 張")
        t=v["calibration_threshold_mse"]
        q.axvline(t,color=GREEN,linestyle="--",label=f"門檻 {t:.4f}")
        q.set_title(f"{names[name]}：獨立正常圖 {v['audit_exceed']}/{v['audit_n']} 超標\n"
                    f"誤報 {100*v['audit_exceed']/v['audit_n']:.2f}%")
        q.set_xlabel("重建 MSE（分數 > 門檻才列入）");q.set_ylabel("照片張數");q.legend(fontsize=9)
    fig.tight_layout()
    paths.append(save(fig,figures,"04-normal-threshold.png"))

    v=r["arms"]["clean"]; fig,ax=plt.subplots(6,3,figsize=(9,14))
    for group,label in enumerate(["最低三張","排序中間三張","最高三張"]):
        for j in range(3):
            k=group*3+j
            picture(ax[2*group,j],a["clean_test_original"][k],
                    f"ID {v['selected_test_ids'][k]}  |  MSE {v['selected_test_mse'][k]:.4f}")
            picture(ax[2*group+1,j],a["clean_test_reconstruction"][k])
        ax[2*group,0].set_ylabel(label+"原圖",labelpad=13)
        ax[2*group+1,0].set_ylabel("一般 AE 重建",labelpad=13)
    fig.suptitle(f"{r['data']['test_shape'][0]:,} 張真實測試圖：按一般 AE 誤差取樣",fontsize=16)
    fig.tight_layout(rect=(0,0,1,.97))
    paths.append(save(fig,figures,"05-test-ranking.png"))

    edits=a["latent_edit_images"]
    labels=["原圖","原碼重建","只把 z[0] 乘 2","只把 z[1] 乘 2","只讓 z[0] 加 2 個訓練標準差","只讓 z[1] 加 2 個訓練標準差"]
    fig,ax=plt.subplots(6,3,figsize=(10.3,13))
    for j in range(3):
        picture(ax[0,j],a["audit_original"][j],f"原列 {r['latent_report']['audit_rows'][j]}")
        for i in range(5):
            picture(ax[i+1,j],edits[i,j])
    for i,label in enumerate(labels): ax[i,0].set_ylabel(label,labelpad=14,fontsize=10)
    fig.suptitle("固定同一個一般 AE；每次只修改指定座標",fontsize=16)
    fig.tight_layout(rect=(0,0,1,.97))
    paths.append(save(fig,figures,"06-latent-edits.png"))

    imgs=a["latent_grid_images"]; offsets=r["latent_report"]["grid_offsets"]
    ngrid=len(offsets);fig,ax=plt.subplots(ngrid,ngrid,figsize=(9,9))
    for row in range(ngrid):
        for col in range(ngrid):
            picture(ax[row,col],imgs[row*ngrid+col])
            if row==0: ax[row,col].set_title(f"z[0]：{offsets[col]:+g} SD",fontsize=11)
        ax[row,0].set_ylabel(f"z[1]：{offsets[row]:+g} SD",labelpad=12)
    fig.suptitle("以第一張檢查圖的編碼為中心；其餘座標固定",fontsize=14)
    fig.tight_layout(rect=(0,0,1,.95))
    paths.append(save(fig,figures,"07-latent-grid.png"))

    ts=r["latent_report"]["interpolation_t"]; fig,ax=plt.subplots(1,len(ts),figsize=(14,2.7))
    for j,t in enumerate(ts): picture(ax[j],a["latent_interpolation_images"][j],f"t = {t:.2f}")
    fig.suptitle("兩張人臉的碼做線性內插，再交給同一個 decoder",fontsize=14)
    fig.tight_layout(rect=(0,0,1,.86))
    paths.append(save(fig,figures,"08-latent-interpolation.png"))

    p=np.array(m["roc"]["points"]); fig,ax=plt.subplots(1,2,figsize=(11,4.6),gridspec_kw={"width_ratios":[1.05,1]})
    ax[0].plot(p[:,0],p[:,1],marker="o",color=BLUE);ax[0].fill_between(p[:,0],p[:,1],alpha=.15,color=BLUE)
    ax[0].plot([0,1],[0,1],"--",color="gray",alpha=.5)
    ax[0].set(xlabel="誤報率 FP / 3",ylabel="召回率 TP / 2",title=f"沿分數由高到低放寬門檻：AUC = {m['roc']['area']:.6f}")
    ax[0].set_xticks([0,1/3,2/3,1],["0","1/3","2/3","1"])
    ax[0].set_yticks([0,.5,1],["0","1/2","1"]);ax[0].grid(alpha=.2)
    ax[1].axis("off")
    cells=[[x["id"],f"{x['score']:,}",x["label"],x["fp"],x["tp"]] for x in m["roc"]["rows"]]
    tab=ax[1].table(cellText=cells,colLabels=["ID","score","label","FP","TP"],loc="center",cellLoc="center")
    tab.auto_set_font_size(False);tab.set_fontsize(11);tab.scale(1,1.9)
    ax[1].set_title("每加入一張後，累計一次 FP / TP")
    fig.tight_layout()
    paths.append(save(fig,figures,"09-roc-five-images.png"))

    l=m["likelihood"]; fig,ax=plt.subplots(1,3,figsize=(12,4.2))
    series=[("未加權 MSE",l["mse"]),("以各維標準差縮放的平方和",l["standardized_squared_sum"]),("高斯負對數密度 NLL",l["gaussian_nll"])]
    for q,(title,vals) in zip(ax,series):
        bars=q.bar(["A","B"],vals,color=[BLUE,ORANGE])
        q.bar_label(bars,fmt="%.4f",padding=4); q.set_title(title,fontsize=11)
        q.set_ylim(min(0,min(vals)*1.2),max(vals)*1.25);q.set_ylabel("數值愈低，該準則愈偏好")
    fig.suptitle("同一份殘差，換成每維不同尺度後，排序會改變",fontsize=15)
    fig.tight_layout(rect=(0,0,1,.91))
    paths.append(save(fig,figures,"10-likelihood-scales.png"))

    fig,ax=plt.subplots(1,2,figsize=(10,4.4))
    series=[("先平均密度，再取負對數",l["mc_negative_log_mean_density"]),
            ("先取負對數，再平均",l["mc_mean_negative_log_density"])]
    for q,(title,vals) in zip(ax,series):
        bars=q.bar(["A：0.9、0.1","B：0.4、0.4"],vals,color=[BLUE,ORANGE])
        q.bar_label(bars,fmt="%.6f",padding=4);q.set_ylim(0,max(vals)*1.24);q.set_title(title)
        q.set_ylabel("異常分數；愈低愈偏好")
    fig.suptitle("兩次潛在取樣的密度：聚合順序決定誰排前面",fontsize=14)
    fig.tight_layout(rect=(0,0,1,.90))
    paths.append(save(fig,figures,"11-density-aggregation.png"))

    pal=m["palette"]; fig,ax=plt.subplots(3,4,figsize=(9,7))
    for q,img,row in zip(ax.flat,b["pokemon"],pal["selected_rows"]):
        q.imshow(img,interpolation="nearest");q.set_title(f"第 {row} 列",fontsize=10);q.axis("off")
    fig.suptitle(f"2016 原始資料：{pal['image_count']} 張、每張 20 × 20、{pal['palette_shape'][0]} 色",fontsize=15)
    fig.tight_layout(rect=(0,0,1,.94))
    paths.append(save(fig,figures,"12-pokemon-palette.png"))

    fig,ax=plt.subplots(1,2,figsize=(11,4.7),gridspec_kw={"width_ratios":[1.1,1]})
    colors=np.array(pal["colors"])/255
    for k,(c,label) in enumerate([(colors[0],f"色號 {pal['color_ids'][0]}"),
                                  (np.array(pal["mean_color"])/255,"兩種顏色的 RGB 平均"),
                                  (colors[1],f"色號 {pal['color_ids'][1]}")]):
        ax[0].add_patch(Rectangle((k,0),.9,1,color=c))
        ax[0].text(k+.45,-.08,label,ha="center",va="top",fontsize=9)
    ax[0].set_xlim(-.05,2.95);ax[0].set_ylim(-.45,1.08);ax[0].axis("off")
    ax[0].set_title("假設真實下一點：這兩種顏色各一半")
    vals=[pal["expected_rgb_mse_mean"],pal["expected_rgb_mse_one_endpoint"]]
    bars=ax[1].bar(["固定輸出平均色","固定輸出第一種色"],vals,color=[GREEN,BLUE])
    ax[1].bar_label(bars,fmt="%.2f",padding=4);ax[1].set_ylim(0,max(vals)*1.2)
    ax[1].set_ylabel("0–255 RGB 下，每通道的期望平方誤差")
    ax[1].set_title("MSE 偏好中間色；抽樣可保留原色")
    fig.suptitle(f"依兩類各 0.5 抽 1,000 次：{pal['sampled_counts'][0]} 與 {pal['sampled_counts'][1]} 次",fontsize=14)
    fig.tight_layout(rect=(0,0,1,.9))
    paths.append(save(fig,figures,"13-rgb-mean.png"))
    (figures/"manifest.json").write_text(json.dumps(paths,ensure_ascii=False,indent=2),encoding="utf-8")
    return paths

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--output",default="experiments/output/ml2023-hw08/default")
    p.add_argument("--figures",default="assets/images/ml2023-hw08/computed")
    args=p.parse_args();print(json.dumps(plot_all(args.output,args.figures),ensure_ascii=False))
