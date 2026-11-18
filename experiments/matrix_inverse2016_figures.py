"""Matrix inverse figures built from saved exact/represented computations."""
from pathlib import Path
import argparse,json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,FuncFormatter
from PIL import Image
BLUE="#2563eb";ORANGE="#d97706";GREEN="#059669";PURPLE="#9333ea";INK="#172033"
plt.rcParams.update({"font.family":["Microsoft JhengHei","DejaVu Sans"],"font.size":14,"axes.titlesize":17,"axes.labelsize":14,"figure.facecolor":"white","axes.spines.top":False,"axes.spines.right":False,"axes.unicode_minus":False,"savefig.facecolor":"white","mathtext.fontset":"dejavusans"})
def matrix(ax,a,title="",font=21,split=None,labels=None):
    a=np.atleast_2d(a);lim=max(1,float(np.max(np.abs(a))))
    ax.imshow(a,cmap="RdBu_r",vmin=-lim,vmax=lim,aspect="equal")
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            v=float(a[i,j]);txt=str(int(v)) if v.is_integer() else f"{v:.3g}"
            ax.text(j,i,txt,ha="center",va="center",fontsize=font,color="white" if abs(v)>.65*lim else INK)
    ax.set_title(title,pad=14);ax.set_xticks([]);ax.set_yticks([])
    ax.set_xticks(np.arange(-.5,a.shape[1],1),minor=True);ax.set_yticks(np.arange(-.5,a.shape[0],1),minor=True);ax.grid(which="minor",color="white",lw=2);ax.tick_params(which="minor",length=0)
    if split is not None:ax.axvline(split-.5,color=INK,lw=3)
    if labels:
        ax.set_xticks(range(a.shape[1]),labels[1]);ax.set_yticks(range(a.shape[0]),labels[0])
    for s in ax.spines.values():s.set_visible(False)
def plane(ax,title):
    ax.set_aspect("equal");ax.axhline(0,color="#aab4c3",lw=.8);ax.axvline(0,color="#aab4c3",lw=.8);ax.grid(color="#e6eaf0");ax.set_xlabel("第一分量");ax.set_ylabel("第二分量");ax.set_title(title);ax.xaxis.set_major_locator(MaxNLocator(integer=True));ax.yaxis.set_major_locator(MaxNLocator(integer=True))
def table(ax,rows,headers,font=15):
    ax.axis("off");t=ax.table(cellText=rows,colLabels=headers,cellLoc="center",loc="center",bbox=[0,0,1,.9]);t.auto_set_font_size(False);t.set_fontsize(font)
    for (i,j),c in t.get_celld().items():c.set_edgecolor("#ccd5e2");c.set_linewidth(.7);c.set_facecolor("#e8eef9" if i==0 else("#f7f9fc" if i%2 else"white"))
    return t
def make(data_dir,figure_dir,only=None):
    root=Path(data_dir);out=Path(figure_dir);out.mkdir(parents=True,exist_ok=True)
    z=np.load(root/"arrays.npz");r=json.loads((root/"results.json").read_text(encoding="utf-8"));items=json.loads((out/"inventory.json").read_text(encoding="utf-8")) if only and (out/"inventory.json").exists() else []
    def save(fig,name,title):
        if only and name not in only:
            plt.close(fig);return
        items[:]=[x for x in items if x["name"]!=name]
        for ax in fig.axes:
            if ax.get_yscale()=="log":ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:f"{v:g}"))
        fig.savefig(out/(name+".png"),dpi=145,bbox_inches="tight",pad_inches=.22);plt.close(fig)
        with Image.open(out/(name+".png")) as im:w,h=im.size
        items.append({"file":(out/(name+".png")).as_posix(),"name":name,"title":title,"width":w,"height":h})
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout="constrained")
    colors=z["basic_grid"][0]+2*z["basic_grid"][1]
    for ax,key,title in zip(axes,["basic_grid","basic_mapped","basic_recovered"],["原來的 81 個輸入","乘 A 後","再乘 A⁻¹"]):
        a=z[key];ax.scatter(*a,c=colors,cmap="viridis",s=28);plane(ax,title)
    axes[1].set_xticks([-6,0,6])
    save(fig,"01-inverse-restores-grid","同一批點經 A 與 A⁻¹ 回到原位")
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for ax,key,title in zip(axes,["basic_grid","singular_grid"],["原來的輸入格點","乘奇異矩陣：全部壓到橫軸"]):
        ax.scatter(*z[key],c=colors,cmap="viridis",s=34);plane(ax,title)
    axes[1].set_ylim(-2.5,2.5);save(fig,"02-collapsed-inputs","不同輸入重疊後，輸出少了一個方向")
    fig,axes=plt.subplots(1,3,figsize=(11.5,4.4),layout="constrained")
    for ax,key,title in zip(axes,["rect_C0","rect_AC0","rect_C0A"],["C₀：3 × 2","AC₀ = I₂","C₀A ≠ I₃"]):matrix(ax,z[key],title)
    save(fig,"03-one-sided-inverse","原課矩形例的兩種乘法順序")
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),layout="constrained");t=z["solution_family_t"]
    if np.array_equal(z["solution_family_x"][:,0,0],z["solution_family_x"][:,2,0]):
        axes[0].plot(t,z["solution_family_x"][:,0,0],color=BLUE,lw=2.3,label="x₁ = x₃")
        axes[0].plot(t,z["solution_family_x"][:,1,0],color=ORANGE,lw=2.3,label="x₂")
    else:
        for j,c in enumerate([BLUE,ORANGE,GREEN]):axes[0].plot(t,z["solution_family_x"][:,j,0],color=c,lw=2.3,label=f"x{j+1}")
    axes[0].set(title="同一個 b=(1,2) 的整條解線",xlabel="t",ylabel="座標");axes[0].legend(loc="upper center",bbox_to_anchor=(.5,-.16),ncol=3,frameon=False)
    axes[1].plot(t,z["solution_family_norm2"],color=PURPLE,lw=2.5);axes[1].scatter([-11/3],[2/3],c=GREEN,s=65,zorder=5)
    axes[1].annotate("t = −11/3\n最小值 2/3",(-11/3,2/3),xytext=(-5.8,55),arrowprops={"arrowstyle":"->","color":INK},fontsize=14)
    axes[1].set(title="從這條線挑最短向量",xlabel="t",ylabel="‖x(t)‖²");save(fig,"04-solution-line-minimum","同一輸出的所有解與最短解")
    fig,axes=plt.subplots(1,2,figsize=(11,4.6),layout="constrained");xx=np.arange(3);v=z["rect_probes"][:,0];v0=z["rect_probe_P0"][:,0];vm=z["rect_probe_Pmin"][:,0]
    for k,(a,c,label) in enumerate([(v,BLUE,"原向量 v"),(v0,ORANGE,"C₀Av"),(vm,GREEN,"Cmin Av")]):axes[0].bar(xx+(k-1)*.25,a,.24,color=c,label=label)
    axes[0].set_xticks(xx,["第一分量","第二分量","第三分量"]);axes[0].set_title("同一個 Av，兩種還原結果");axes[0].axhline(0,color=INK,lw=.8);axes[0].legend(loc="upper center",bbox_to_anchor=(.5,-.13),ncol=3,fontsize=11,frameon=False)
    matrix(axes[1],np.column_stack([z["rect_A"]@v,z["rect_A"]@v0,z["rect_A"]@vm]),"三者經 A 後都得到 (3,7)",font=24,labels=(["輸出1","輸出2"],["Av","AC₀Av","ACmin Av"]))
    save(fig,"05-two-reconstructions","右逆指定還原到哪一個解")
    fig,ax=plt.subplots(figsize=(6.5,5.5),layout="constrained")
    vals=np.sum(z["right_family_x"][:,:,:,]**2,axis=(1,2)).reshape(5,5).T
    im=ax.imshow(vals,cmap="Blues",origin="lower");ax.set_xticks(range(5),[-2,-1,0,1,2]);ax.set_yticks(range(5),[-2,-1,0,1,2]);ax.set(xlabel="α",ylabel="β",title="C=C₀+z(α,β)：所選解的長度平方")
    for i in range(5):
        for j in range(5):ax.text(j,i,str(int(vals[i,j])),ha="center",va="center",color="white" if vals[i,j]>.65*vals.max() else INK)
    save(fig,"06-right-inverse-family","25 個右逆都可還原 b，但選出的解不同")
    resources=["食物","黃金","木材"]
    fig,axes=plt.subplots(1,2,figsize=(11,5),layout="constrained")
    matrix(axes[0],z["io_table"],"課堂表格：每列是一種產品",font=23,labels=(["生產食物","生產黃金","生產木材"],["需食物","需黃金","需木材"]))
    matrix(axes[1],z["io_C"],"C：每欄是一種產品",font=23,labels=(["耗食物","耗黃金","耗木材"],["產食物","產黃金","產木材"]))
    save(fig,"07-table-and-consumption","同一批投入係數的表格與矩陣方向")
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),layout="constrained")
    for ax,prefix,title in zip(axes,["initial","solution"],["先試產量 (100,150,80)","達到淨需求 (90,80,60)"]):
        if prefix=="initial":a,b,c=z["io_initial_x"],z["io_initial_consumption"],z["io_initial_net"]
        else:a,b,c=z["io_solution"],z["io_consumption_at_solution"],z["io_demand"]
        for j,(v,col,l) in enumerate([(a,BLUE,"總生產"),(b,ORANGE,"內部消耗"),(c,GREEN,"淨產出")]):
            bars=ax.bar(xx+(j-1)*.25,v[:,0],.24,color=col,label=l);ax.bar_label(bars,padding=3,fontsize=11)
        ax.set_xticks(xx,resources);ax.set_ylim(0,275);ax.set_title(title);ax.legend(loc="upper center",bbox_to_anchor=(.5,-.13),ncol=3,fontsize=12,frameon=False)
    save(fig,"08-production-balance","總生產扣掉內部投入，留下淨產出")
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),layout="constrained")
    matrix(axes[0],z["io_inverse"],"L=(I−C)⁻¹：一單位淨需求的總生產",font=20,labels=(resources,["需食物","需黃金","需木材"]))
    b=axes[1].bar(xx,z["io_unit_food_response"][:,0],color=[BLUE,ORANGE,GREEN]);axes[1].bar_label(b,padding=6);axes[1].set_xticks(xx,resources);axes[1].set_ylim(0,1.5);axes[1].set_title("淨食物多 1：產量增加多少")
    save(fig,"09-demand-response-columns","逆矩陣每一欄就是一種需求的完整回應")
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),layout="constrained");k=np.arange(16)
    for j,c in enumerate([BLUE,ORANGE,GREEN]):
        axes[0].plot(k,z["io_demand_partial"][:16,j,0],color=c,lw=2.3,marker="o",ms=3,label=resources[j]);axes[0].axhline(z["io_solution"][j,0],color=c,lw=1,ls="--")
    axes[0].set(title="逐輪把內部投入補回來",xlabel="已加入的最高次方 k",ylabel="累積生產");axes[0].legend(loc="upper center",bbox_to_anchor=(.5,-.15),ncol=3,frameon=False)
    bot=np.zeros(3)
    for j,c in enumerate(["#2563eb","#d97706","#059669","#9333ea","#e11d48","#64748b"]):
        values=z["io_unit_food_terms"][j,:,0];axes[1].bar(xx,values,bottom=bot,color=c,label=f"C^{j}e₁");bot+=values
    axes[1].set_xticks(xx,resources);axes[1].set_title("多一單位食物的前六層投入");axes[1].set_ylim(0,1.5);axes[1].legend(loc="upper center",bbox_to_anchor=(.5,-.15),ncol=3,fontsize=11,frameon=False)
    save(fig,"10-repeated-production","生產需求再引出生產需求，級數逐步累加")
    fig,ax=plt.subplots(figsize=(9,4.6),layout="constrained");k=np.arange(61)
    ax.semilogy(k,z["io_demand_error_inf_exact"],color=BLUE,lw=2.5,label="實際 ‖x−xₖ‖∞");ax.semilogy(k,np.max(np.abs(z["io_demand_residual_exact"]),axis=(1,2)),color=GREEN,lw=2,ls="--",label="實際 ‖d−(I−C)xₖ‖∞")
    ax.semilogy(k,z["io_demand_bound_inf"],color=ORANGE,lw=2,label="由 ‖C‖∞=0.8 得到的上界");ax.set(xlabel="k",ylabel="誤差／上界",title="每輪誤差與 .8 幾何級數界");ax.legend(loc="upper center",bbox_to_anchor=(.5,-.16),ncol=1,frameon=False)
    save(fig,"11-convergence-and-bound","有理數計算的實際誤差與幾何級數界")
    fig,ax=plt.subplots(figsize=(9,4.7),layout="constrained")
    for j,(key,c,label) in enumerate([("io_first_order_delta",BLUE,"用原模型作一階估計"),("io_changed_delta",ORANGE,"重解新模型的精確變化")]):
        bars=ax.bar(xx+(j-.5)*.3,z[key][:,0],.29,color=c,label=label);ax.bar_label(bars,fmt="%.3f",padding=5)
    ax.set_xticks(xx,resources);ax.set_ylim(0,19);ax.set_title("每單位黃金多耗 .05 食物：產量需要再增加");ax.legend(loc="upper center",bbox_to_anchor=(.5,-.12),frameon=False)
    save(fig,"12-changing-consumption","改投入係數後，精確重新求解與一階估計")
    fig,axes=plt.subplots(1,3,figsize=(11,4.2),layout="constrained")
    for ax,key,title in zip(axes,["product_correct","product_wrong","product_wrong_right"],["正確：B⁻¹A⁻¹","換錯順序：A⁻¹B⁻¹","(AB)(A⁻¹B⁻¹)"]):matrix(ax,z[key],title)
    save(fig,"13-reverse-the-product","反向還原必須反轉因子的順序")
    fig,axes=plt.subplots(3,3,figsize=(10,9.8),layout="constrained");labels=["交換第2、3列","第2列乘 −4","第3列加 2 倍第1列"]
    for i in range(3):
        for j,(key,title) in enumerate([("elementary_E",labels[i]),("elementary_EA","對原 A 執行"),("elementary_inverse","還原這一步的 E⁻¹")]):matrix(axes[i,j],z[key][i],title,font=21)
    save(fig,"14-elementary-operations","三種列運算的矩陣與相反操作")
    fig,axes=plt.subplots(2,2,figsize=(9,8),layout="constrained")
    for ax,key,title in zip(axes.ravel(),["elementary_P","elementary_Pinv","elementary_restored","elementary_wrong_restored"],["P=E₃E₂E₁","P⁻¹=E₁⁻¹E₂⁻¹E₃⁻¹","正確還原後的 A","把還原順序排錯"]):matrix(ax,z[key],title)
    save(fig,"15-undo-a-sequence","逐步還原時，最後做的列運算最先撤銷")
    fig,axes=plt.subplots(3,2,figsize=(12,9.5),layout="constrained")
    titles=["起始 [A｜I]","兩次消去第一欄","消去第二欄","第3列乘 −1","清掉第1列的第3項","清掉第1列的第2項"]
    for ax,a,title in zip(axes.ravel(),z["source43_displayed"],titles):matrix(ax,a,title,font=18,split=3)
    save(fig,"16-augmented-inverse","原課增廣矩陣的六個畫面狀態")
    fig,axes=plt.subplots(1,3,figsize=(11,4.4),layout="constrained")
    for ax,key,title in zip(axes,["multiple_rhs_matrix","multiple_rhs_rhs","multiple_rhs_right"],["同一個 A","兩欄需求 B","同時求出的 X"]):matrix(ax,z[key],title)
    save(fig,"17-multiple-right-hand-sides","同一組列運算，同時解兩個右側向量")
    fig,axes=plt.subplots(2,2,figsize=(9,8),layout="constrained")
    for ax,key,title in zip(axes.ravel(),["source3_matrix","source3_R","source_singular3_matrix","source_singular3_R"],["原課 A：3 個主元","RREF(A)=I₃","原課 B：2 個主元","RREF(B) 有一個零列"]):matrix(ax,z[key],title)
    save(fig,"18-rank-and-invertibility","方陣的主元數決定能否還原每個輸入")
    fig,ax=plt.subplots(figsize=(10,5),layout="constrained")
    ids=["source2","source_singular3","identity3","zero3","rect_wide","rect_tall"];rows=[]
    for name in ids:
        d=next(x for x in r["cases"] if x["name"]==name);rows.append([name.replace("source_singular3","奇異3×3").replace("source2","原課2×2").replace("identity3","I₃").replace("zero3","零矩陣").replace("rect_wide","寬矩陣A").replace("rect_tall","高矩陣Aᵀ"),"×".join(map(str,d["shape"])),d["rank"],"是" if d["injective"] else "否","是" if d["onto"] else "否","是" if d["invertible"] else "否"])
    table(ax,rows,["矩陣","尺寸","rank","一對一","映成","雙側可逆"],font=16);ax.set_title("把尺寸和 rank 一起看");save(fig,"19-classification","寬矩陣與高矩陣各自滿足哪一側條件")
    fig,axes=plt.subplots(1,2,figsize=(11,4.6),layout="constrained");det,cnt=np.unique(z["small2_determinants"],return_counts=True)
    axes[0].bar(det,cnt,color=[ORANGE if x==0 else BLUE for x in det]);axes[0].set(title="2×2，四格各取 −2 到 2",xlabel="ad−bc",ylabel="矩陣個數");axes[0].xaxis.set_major_locator(MaxNLocator(integer=True))
    bars=axes[1].bar([0,1,2],[1,128,496],color=[PURPLE,ORANGE,GREEN]);axes[1].bar_label(bars,padding=5);axes[1].set_xticks([0,1,2]);axes[1].set(title="625 個矩陣的 rank",xlabel="rank",ylabel="矩陣個數",ylim=(0,550))
    save(fig,"20-small-matrix-enumeration","零行列式與 rank 不足在小矩陣裡逐一對應")
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),layout="constrained");q=np.array(r["exact"]["conditioning"]["epsilon_powers"])
    err=np.max(np.abs(z["conditioning_perturbed_x"]-z["conditioning_x"]),axis=(1,2))
    axes[0].semilogy(q,z["conditioning_kappa_inf"],"o-",color=BLUE);axes[0].set(title="兩列越接近，反解越敏感",xlabel=r"$q,\quad\varepsilon=2^{-q}$",ylabel="κ∞(Aε)")
    axes[1].semilogy(q,err,"o-",color=ORANGE);axes[1].set(title="只把 b₂ 增加 10⁻⁶",xlabel=r"$q,\quad\varepsilon=2^{-q}$",ylabel="解的最大分量變化");save(fig,"21-nearly-dependent-rows","固定輸入擾動經近相依矩陣放大")
    fig,ax=plt.subplots(figsize=(10,4.5),layout="constrained")
    table(ax,[["I₂","1","1"],["2⁻²⁰ I₂","2⁻⁴⁰ ≈ 9.09×10⁻¹³","1"],["Aε，ε=2⁻⁴⁰","2⁻⁴⁰ ≈ 9.09×10⁻¹³",f"{z['conditioning_kappa_inf'][9]:.3g}"]],["矩陣","det","κ∞"],font=18);ax.set_title("同樣小的 det，兩種完全不同的敏感度")
    save(fig,"22-determinant-and-sensitivity","整體縮小和兩列近乎重疊的差別")
    fig,ax=plt.subplots(figsize=(12,5.6),layout="constrained");rows=[]
    for dtype,qs in [("float32",[20,24]),("float64",[40,52,54])]:
        for q0 in qs:
            d=next(x for x in r["floating"] if x["dtype"]==dtype and x["q"]==q0);s=d["solve"]
            rows.append([dtype,q0,d["represented_rank"],str(tuple(s["solution"])) if s["status"]=="returned" else "Singular matrix",str(s["residual_inf"]) if s["status"]=="returned" else "—",str(s["intended_solution_error_inf"]) if s["status"]=="returned" else "—"])
    table(ax,rows,["dtype","q","儲存後rank","solve 的結果","儲存問題殘差","對(1,1)誤差"],font=15);ax.set_title("先看電腦實際收到的 A、b，再看求解結果")
    save(fig,"23-represented-system","float64 的 b 在 q=52 已改變，而 A 仍滿秩")
    fig,axes=plt.subplots(2,2,figsize=(9,8),layout="constrained")
    for row,j in enumerate([0,3]):
        name=f"fresh_n3_{j}";matrix(axes[row,0],z[name+"_matrix"],f"新例 {j+1}：A",font=19);matrix(axes[row,1],z[name+"_R"],"對應的 RREF",font=19)
    save(fig,"24-fresh-rank-cases","從單位矩陣造出可逆例，再讓一列相依")
    fig,axes=plt.subplots(1,2,figsize=(12,4.4),layout="constrained")
    matrix(axes[0],z["source_singular3_states"][0],"奇異矩陣仍可接上 I",font=18,split=3);matrix(axes[1],z["source_singular3_states"][-1],"左側停在 R，右側是 P",font=18,split=3)
    save(fig,"25-singular-augmented-attempt","P 仍可逆，但 PA 的左側未成為 I")
    items.sort(key=lambda x:x["name"])
    (out/"inventory.json").write_text(json.dumps(items,ensure_ascii=False,indent=2),encoding="utf-8")
    return items
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",default="experiments/output/matrix-inverse-2016/main");p.add_argument("--out",default="assets/diagrams/matrix-inverse-2016");p.add_argument("--only",nargs="*");a=p.parse_args()
    print(json.dumps({"images":len(make(a.data,a.out,a.only)),"folder":a.out},ensure_ascii=False))
