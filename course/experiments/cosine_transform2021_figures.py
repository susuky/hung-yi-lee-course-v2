"""Figures read the saved DCT lesson packets."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from PIL import Image

plt.rcParams.update({"font.family":["Microsoft JhengHei","DejaVu Sans"],
    "axes.unicode_minus":False,"font.size":11,"axes.titlesize":13,"figure.facecolor":"#f7fafc",
    "axes.facecolor":"white","savefig.facecolor":"#f7fafc","figure.dpi":110})
BLUE="#2468bf";ORANGE="#d97706";GREEN="#187b62";RED="#bd3b50";GRAY="#596579"
def a(p,name):return p["arrays"][name]
def nice(x,d=3):
    x=float(x)
    if abs(x)<1e-10:return "0"
    if abs(x-round(x))<1e-9:return str(int(round(x)))
    return f"{x:.{d}g}"
def finish(fig,title):
    fig.suptitle(title,fontsize=18,fontweight="bold",y=.99)
    fig.tight_layout(rect=(0,0,1,.91))
    return fig
def grid(ax,xlabel=None,ylabel=None):
    ax.grid(alpha=.18);ax.axhline(0,color="#b8c4d2",lw=.8)
    if xlabel:ax.set_xlabel(xlabel)
    if ylabel:ax.set_ylabel(ylabel)
def line(ax,x,y,label=None,color=BLUE):
    ax.plot(x,y,label=label,color=color,lw=1.7,marker="o" if len(x)<=32 else None,ms=3)
def heat(ax,A,title="",digits=2,labels=True,cmap="RdBu_r",vmin=None,vmax=None):
    A=np.asarray(A)
    if vmin is None and vmax is None and cmap=="RdBu_r":
        mx=max(float(np.max(np.abs(A))),1e-9);vmin=-mx;vmax=mx
    im=ax.imshow(A,cmap=cmap,vmin=vmin,vmax=vmax,aspect="equal")
    ax.set_title(title,pad=10)
    ax.set_xticks(np.arange(A.shape[1]));ax.set_yticks(np.arange(A.shape[0]))
    if labels and A.size<=100:
        mid=0 if cmap=="RdBu_r" else ((float(np.min(A))+float(np.max(A)))/2)
        magnitude=max(float(np.max(np.abs(A))),1e-9)
        for (r,c),value in np.ndenumerate(A):
            color="white" if cmap=="RdBu_r" and abs(value)>.58*magnitude else "#17263a"
            if cmap in ("gray","YlGnBu"):
                rgb=im.cmap(im.norm(value))[:3]
                color="white" if np.dot(rgb,[.2126,.7152,.0722])<.5 else "#17263a"
            ax.text(c,r,nice(value,digits),ha="center",va="center",fontsize=10 if max(A.shape)>6 else 13,color=color)
    return im
def image(ax,I,title=""):
    ax.imshow(I,cmap="gray",vmin=0,vmax=255);ax.set_title(title);ax.axis("off")
def bars(ax,values,title="",color=BLUE):
    values=np.asarray(values);ax.bar(np.arange(len(values)),values,color=color)
    ax.set_title(title);grid(ax,"索引");ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if len(values)<=16:
        for i,v in enumerate(values):
            ax.annotate(nice(v),(i,v),xytext=(0,5 if v>=0 else -15),textcoords="offset points",ha="center",fontsize=10)
        ax.margins(y=.2)
def wave_spectrum(p):
    x=a(p,"x");coeff=a(p,"a");N=len(x)
    fig,axs=plt.subplots(2,1,figsize=(11,6.5))
    line(axs[0],np.arange(N),x);axs[0].set_title("取樣值 x[n]");grid(axs[0],"n","數值")
    bars(axs[1],coeff,"同一段訊號，改用餘弦基底的座標 a[k]")
    return finish(fig,"換一組基底，讓波形的組成看得見")
def basis_grid(p):
    B=a(p,"B");N=len(B);cols=min(4,N);rows=int(np.ceil(N/cols))
    fig,axs=plt.subplots(rows,cols,figsize=(3.1*cols,2.3*rows),squeeze=False)
    for k,ax in enumerate(axs.flat):
        if k>=N:ax.axis("off");continue
        line(ax,np.arange(N),B[:,k]);ax.set_title("k = "+str(k));grid(ax,"n")
        ax.set_ylim(-1.1,1.1) if N==1 else ax.set_ylim(-1.05*np.sqrt(2/N),1.05*np.sqrt(2/N))
    return finish(fig,f"N = {N}：每一欄是一個餘弦方向")
def basis_matrix(p):
    fig,axs=plt.subplots(1,2,figsize=(10,4.8))
    heat(axs[0],a(p,"B"),"B：列是 n，欄是 k",digits=4)
    heat(axs[1],a(p,"gram"),"BᵀB：不同欄正交，每欄長度 1",digits=3)
    return finish(fig,"先把小矩陣寫出來")
def normalization(p):
    fig,axs=plt.subplots(1,2,figsize=(11,5))
    heat(axs[0],a(p,"raw_gram"),"尚未正規化：DC 欄的長度不同")
    heat(axs[1],a(p,"gram"),"乘上正確常數後：BᵀB = I")
    return finish(fig,"第 0 欄為什麼用 1 / √N？")
def manual(p):
    fig,axs=plt.subplots(1,3,figsize=(10.5,4))
    bars(axs[0],a(p,"x"),"原始 x")
    bars(axs[1],a(p,"a"),"a = Bᵀx",ORANGE)
    bars(axs[2],a(p,"reconstructed"),"Ba 回到 x",GREEN)
    return finish(fig,"把正轉換與逆轉換各算一次")
def signed(p):
    coeff=a(p,"a");idx=a(p,"keep")
    fig,axs=plt.subplots(1,2,figsize=(11,4.5))
    bars(axs[0],coeff,"係數原本有正有負")
    bars(axs[1],np.abs(coeff),"挑選時看 |a[k]|",ORANGE)
    axs[1].scatter(idx,np.abs(coeff[idx]),s=130,facecolors="none",edgecolors=RED,lw=2,label="被選中的索引")
    if len(idx):axs[1].legend()
    return finish(fig,"排序用絕對值，重建保留正負號")
def projection(p):
    fig,axs=plt.subplots(2,2,figsize=(10,7.5));N=len(a(p,"x"));n=np.arange(N)
    line(axs[0,0],n,a(p,"x"),"原始 x")
    line(axs[0,0],n,a(p,"filtered"),"留下的部分",ORANGE)
    axs[0,0].legend();grid(axs[0,0],"n");axs[0,0].set_title("選定方向後重建")
    bars(axs[0,1],a(p,"residual"),"被移除的部分 r",RED)
    if "projector" in p["arrays"]:heat(axs[1,0],a(p,"projector"),"P = BₛBₛᵀ")
    else:bars(axs[1,0],a(p,"mask"),"0 / 1 mask")
    vals=a(p,"energy")[[0,2,3]]
    axs[1,1].bar(["原始","保留","移除"],vals,color=[BLUE,GREEN,RED])
    for i,v in enumerate(vals):axs[1,1].text(i,v,nice(v,5),ha="center",va="bottom")
    axs[1,1].set_ylim(0,max(vals)*1.2 if max(vals)>0 else 1);axs[1,1].set_title("平方和：原始 = 保留 + 移除")
    return finish(fig,"mask 對應到正交投影")
def gain(p):
    fig,axs=plt.subplots(1,2,figsize=(11,4.5));x=a(p,"x");n=np.arange(len(x));w=.25
    for off,key,label,col in [(-w,"x","x",BLUE),(0,"filtered","一次",ORANGE),(w,"twice","兩次",GREEN)]:
        axs[0].bar(n+off,a(p,key),w,label=label,color=col)
    axs[0].legend();grid(axs[0],"n");axs[0].set_title("重複套用的結果")
    bars(axs[1],a(p,"gains"),"每個方向的倍率")
    return finish(fig,"把 mask 改成增益後，第二次還會怎樣？")
def official_spectrum(p):
    x=a(p,"x");coeff=a(p,"a");idx=a(p,"top_indices");n=min(120,len(x))
    fig,axs=plt.subplots(2,1,figsize=(12,6.8))
    line(axs[0],np.arange(n),x[:n]);grid(axs[0],"n");axs[0].set_title(f"前 {n} 個取樣值")
    axs[1].plot(np.arange(len(coeff)),np.abs(coeff),color=BLUE,lw=1.2)
    axs[1].scatter(idx,np.abs(coeff[idx]),color=RED,zorder=3)
    for j,k in enumerate(idx):
        axs[1].annotate(str(k),(k,abs(coeff[k])),xytext=(0,8+12*(j%2)),textcoords="offset points",ha="center",fontsize=10)
    axs[1].margins(y=.4);grid(axs[1],"k","|a[k]|")
    return finish(fig,"先挑出大峰，再依頻率索引排列")
def filtered_components(p):
    idx=a(p,"top_indices");components=a(p,"selected_components")
    selections=p["parameters"].get("display_positions",[0,2] if len(idx)>=3 else list(range(len(idx))))
    fig,axs=plt.subplots(max(1,len(selections)),1,figsize=(11,3*max(1,len(selections))),squeeze=False)
    if not selections:
        axs[0,0].text(.5,.5,"目前沒有選入頻率",ha="center",va="center",transform=axs[0,0].transAxes)
    for ax,j in zip(axs.flat,selections):
        n=min(120,len(components));line(ax,np.arange(n),components[:n,j]);grid(ax,"n","數值")
        ax.set_title(f"依頻率排序第 {j+1} 個：k = {idx[j]}，係數 {nice(a(p,'a')[idx[j]],6)}")
    return finish(fig,"每次只留一個係數，分別重建")
def ordinary_grid(p):
    coeff=a(p,"a");selected=a(p,"top_indices")
    fig,axs=plt.subplots(2,1,figsize=(11,6))
    if "ordinary_components" in p["arrays"] and len(selected):
        k=int(selected[-1]);n=min(60,len(coeff))
        line(axs[0],np.arange(n),a(p,"ordinary_components")[:n,-1],"輸入中的最後一個普通餘弦",GRAY)
        j=len(selected)-1
        line(axs[0],np.arange(n),a(p,"selected_components")[:n,j],f"只留 DCT 的 k={k}",ORANGE)
        axs[0].legend(fontsize=10,loc="lower center",bbox_to_anchor=(.5,1.02),ncol=2);grid(axs[0],"n")
        lo=max(0,k-12);hi=min(len(coeff),k+13)
        axs[1].bar(np.arange(lo,hi),coeff[lo:hi],color=BLUE)
        axs[1].set_title("峰值附近的有號係數");grid(axs[1],"k","a[k]")
    else:
        line(axs[0],np.arange(len(coeff)),a(p,"x"));bars(axs[1],coeff,"DCT 係數")
    return finish(fig,"半格取樣位置，會改變頻率座標")
def energy(p):
    coeff=a(p,"a");energies=coeff**2;order=np.argsort(-energies,kind="stable")
    cumulative=np.r_[0,np.cumsum(energies[order])]
    fig,axs=plt.subplots(1,2,figsize=(11,4.5))
    bars(axs[0],energies,"每個方向的能量 a[k]²")
    line(axs[1],np.arange(len(coeff)+1),cumulative,"累積保留能量",GREEN)
    axs[1].axhline(float(a(p,"energy")[0]),color=GRAY,ls="--",label="原訊號平方和")
    axs[1].legend();grid(axs[1],"保留個數","平方和")
    return finish(fig,"挑最大的係數，能保留多少平方和？")
def two_d(p):
    fig,axs=plt.subplots(1,3,figsize=(12,4.6))
    heat(axs[0],a(p,"image"),"X")
    heat(axs[1],a(p,"coefficients"),"A = Bₘᵀ X Bₙ")
    heat(axs[2],a(p,"reconstructed"),"Bₘ A Bₙᵀ")
    return finish(fig,"二維轉換：沿兩個方向各換一次座標")
def rectangle(p):
    fig,axs=plt.subplots(2,2,figsize=(10,7))
    for ax,key,title in zip(axs.flat,["image","columns_first","rows_first","coefficients"],
      ["X","先處理每一欄：BₘᵀX","先處理每一列：XBₙ","兩個順序得到相同 A"]):
        heat(ax,a(p,key),title)
    return finish(fig,"長方形影像：左右使用各自尺寸的基底")
def outer(p):
    fig,axs=plt.subplots(1,3,figsize=(11,4.5))
    bars(axs[0],a(p,"vertical"),f"縱向 k={p['parameters']['k']}")
    bars(axs[1],a(p,"horizontal"),f"橫向 l={p['parameters']['l']}",ORANGE)
    for ax in axs[:2]:
        for label in list(ax.texts):label.remove()
    heat(axs[2],a(p,"pattern"),"兩個向量的外積",labels=False)
    return finish(fig,"一個二維係數，對應一張條紋圖樣")
def pattern_comparison(p):
    images=a(p,"images");coeff=a(p,"coefficients");recon=a(p,"reconstructed")
    fig,axs=plt.subplots(3,3,figsize=(10.5,10))
    for i,name in enumerate(p["info"]["names"]):
        image(axs[i,0],images[i],name)
        heat(axs[i,1],coeff[i],"DCT 係數",labels=False)
        ratio=a(p,"retained_energy")[i]/a(p,"energy")[i]
        image(axs[i,2],recon[i],f"保留左上 {p['parameters']['keep']}²：{ratio:.1%} 能量")
    return finish(fig,"低頻集中程度，跟影像內容有關")
def level_shift(p):
    fig,axs=plt.subplots(1,3,figsize=(12.5,4.8))
    heat(axs[0],a(p,"image"),"原始 8×8",digits=3,cmap="gray",vmin=0,vmax=255)
    heat(axs[1],a(p,"centered"),f"每格減 {nice(p['parameters']['level'])}",digits=3)
    c=a(p,"coefficients")
    bars(axs[2],[float(a(p,"image").mean()),float(a(p,"centered").mean()),float(c[0,0])],
         "平均、中心化平均、DC")
    axs[2].set_xticks([0,1,2],["原平均",f"減 {nice(p['parameters']['level'])} 後","DC"])
    return finish(fig,f"每格減去 {nice(p['parameters']['level'])}，再做區塊 DCT")
def block_coefficients(p):
    fig,axs=plt.subplots(1,2,figsize=(11.5,5.6))
    heat(axs[0],a(p,"coefficients"),"DCT 係數",digits=3)
    heat(axs[1],a(p,"Q"),"本次使用的量化步長 Q",digits=3,cmap="YlGnBu",vmin=0)
    return finish(fig,"每個方向，用自己的步長量化")
def quantized(p):
    fig,axs=plt.subplots(1,2,figsize=(11.5,5.6))
    heat(axs[0],a(p,"quantized"),"取最近整數：rint(A / Q)",digits=4)
    heat(axs[1],a(p,"dequantized"),"解碼時乘回同一張 Q",digits=4)
    return finish(fig,f"量化後留下 {p['info']['nonzero']} / 64 個非零係數")
def reconstruction(p):
    fig,axs=plt.subplots(1,3,figsize=(13,4.8))
    heat(axs[0],a(p,"image"),"原像素",digits=3,cmap="gray",vmin=0,vmax=255)
    heat(axs[1],a(p,"rounded"),"重建後取整數與限制 0–255",digits=3,cmap="gray",vmin=0,vmax=255)
    heat(axs[2],a(p,"rounded_error"),"原像素 − 整數重建",digits=3)
    return finish(fig,f"回到像素：整數重建 MSE = {nice(p['info']['mse_rounded'],6)}")
def table_orientation(p):
    Q=a(p,"Q")
    fig,axs=plt.subplots(1,2,figsize=(11.5,5.6))
    heat(axs[0],Q,"助教 p2.py 的排列",digits=3,cmap="YlGnBu",vmin=0)
    heat(axs[1],Q.T,"Computerphile 的排列",digits=3,cmap="YlGnBu",vmin=0)
    return finish(fig,"對照來源時，把 Q 的行列位置一起留下")
def zigzag(p):
    A=a(p,"matrix");idx=a(p,"indices");values=a(p,"values")
    fig,axs=plt.subplots(1,2,figsize=(12,5.2))
    positions=np.empty(A.shape)
    for j,(r,c) in enumerate(idx):positions[r,c]=j
    heat(axs[0],positions,"每格是序列索引",digits=3,cmap="YlGnBu",vmin=0)
    axs[0].plot(idx[:16,1],idx[:16,0],color=RED,lw=1.4,alpha=.7)
    line(axs[1],np.arange(len(values)),values);grid(axs[1],"序列索引","量化值")
    axs[1].set_title(f"尾端連續 {p['info']['trailing_zeros']} 個 0")
    return finish(fig,"Zigzag：把矩陣排成容易描述零區段的順序")
def whole_image(p):
    fig,axs=plt.subplots(1,3,figsize=(13,4.8))
    image(axs[0],a(p,"image"),"原圖")
    image(axs[1],a(p,"rounded"),"區塊 DCT → 量化 → 重建")
    err=a(p,"image")-a(p,"rounded").astype(float)
    im=axs[2].imshow(err,cmap="RdBu_r",vmin=-max(1,float(np.max(np.abs(err)))),vmax=max(1,float(np.max(np.abs(err)))))
    axs[2].set_title("逐像素誤差（獨立色階）");axs[2].axis("off");fig.colorbar(im,ax=axs[2],fraction=.046,pad=.04)
    return finish(fig,f"非零係數 {p['info']['nonzero_fraction']:.4%}；整數 MSE {p['info']['mse_rounded']:.3f}")
def official_block(p):
    fig,axs=plt.subplots(1,3,figsize=(13,4.8))
    heat(axs[0],a(p,"image"),"原圖左上 8×8",digits=3,cmap="gray",vmin=0,vmax=255)
    heat(axs[1],a(p,"quantized"),"量化係數",digits=3)
    heat(axs[2],a(p,"rounded"),"重建像素",digits=3,cmap="gray",vmin=0,vmax=255)
    return finish(fig,"把整張圖縮到一個區塊，逐格對照")
def quality_images(p):
    scales=a(p,"scales");imgs=a(p,"rounded")
    cols=3;rows=int(np.ceil((len(scales)+1)/cols))
    fig,axs=plt.subplots(rows,cols,figsize=(12,3.5*rows),squeeze=False)
    image(axs.flat[0],a(p,"image"),"原圖")
    for j,(s,I) in enumerate(zip(scales,imgs)):
        image(axs.flat[j+1],I,f"Q × {nice(s)}；非零 {a(p,'metrics')[j,0]:.1%}")
    for ax in list(axs.flat)[len(scales)+1:]:ax.axis("off")
    finish(fig,"改變量化步長，看細節怎麼變")
    fig.subplots_adjust(hspace=.4,wspace=.15)
    return fig
def quality_metrics(p):
    s=a(p,"scales");metrics=a(p,"metrics")
    fig,axs=plt.subplots(1,2,figsize=(11,4.6))
    line(axs[0],s,metrics[:,0]*100,color=BLUE);grid(axs[0],"Q 的倍率","非零係數 %")
    line(axs[1],s,metrics[:,1],"浮點重建",ORANGE)
    line(axs[1],s,metrics[:,2],"整數重建",GREEN);axs[1].legend();grid(axs[1],"Q 的倍率","MSE")
    return finish(fig,"用實際誤差和係數數量比較設定")
def rounding(p):
    names=["原係數","Q","相除","取最近整數","乘回 Q","誤差"]
    keys=["coefficients","steps","ratios","integers","dequantized","errors"]
    values=np.stack([a(p,k) for k in keys],axis=1)
    fig,ax=plt.subplots(figsize=(11,4.4));ax.axis("off")
    table=ax.table(cellText=[[nice(v,5) for v in row] for row in values],
       colLabels=names,loc="center",cellLoc="center",bbox=[0,.04,1,.82])
    table.auto_set_font_size(False);table.set_fontsize(12)
    for (r,c),cell in table.get_celld().items():
        cell.set_edgecolor("#d8e1ec")
        cell.set_facecolor("#eaf1fb" if r==0 else ("white" if r%2 else "#f5f8fc"))
    return finish(fig,"量化取最近整數；恰好 .5 時選偶數")

def decomposition(p):
    components=a(p,"selected_components");idx=a(p,"top_indices")
    count=len(idx)
    fig,axs=plt.subplots(max(1,count+1),1,figsize=(11,2.1*max(1,count+1)),squeeze=False)
    for j,k in enumerate(idx):
        line(axs[j,0],np.arange(len(components)),components[:,j],color=[BLUE,ORANGE,GREEN,RED,GRAY][j%5])
        axs[j,0].set_title(f"k={k}，係數 {nice(a(p,'a')[k],5)}")
        grid(axs[j,0],"n")
    line(axs[-1,0],np.arange(len(a(p,"x"))),a(p,"x"))
    axs[-1,0].set_title("加總後的 x");grid(axs[-1,0],"n")
    return finish(fig,"把每個有份量的基底分開看")

RENDERERS={"decomposition":decomposition,"wave":wave_spectrum,"basis":basis_grid,"basis_matrix":basis_matrix,
"normalization":normalization,"manual":manual,"signed":signed,"projection":projection,
"gain":gain,"spectrum":official_spectrum,"components":filtered_components,"ordinary":ordinary_grid,
"energy":energy,"two_d":two_d,"rectangle":rectangle,"outer":outer,"patterns":pattern_comparison,
"level_shift":level_shift,"block_coefficients":block_coefficients,"quantized":quantized,
"reconstruction":reconstruction,"table_orientation":table_orientation,"zigzag":zigzag,
"whole_image":whole_image,"official_block":official_block,"quality_images":quality_images,
"quality_metrics":quality_metrics,"rounding":rounding}
PLAN=[
("01-signal-coordinates","sparse","wave"),("02-eight-basis-vectors","basis8","basis"),
("03-four-by-four-basis","basis4","basis_matrix"),("04-normalization","basis8","normalization"),
("05-two-samples","manual2","manual"),("06-sparse-coordinates","sparse","decomposition"),
("07-signed-coefficients","signed","signed"),("08-projection","projection","projection"),
("09-filter-twice","gain","gain"),("10-official-spectrum","official_signal","spectrum"),
("11-first-third-frequency","official_signal","components"),("12-half-grid","official_signal","ordinary"),
("13-energy","sparse","energy"),("14-two-dimensional","manual2d","two_d"),
("15-rectangular-image","rectangle","rectangle"),("16-outer-pattern","outer","outer"),
("17-smooth-edge-checker","patterns","patterns"),("18-level-shift","computerphile","level_shift"),
("19-dct-and-steps","computerphile","block_coefficients"),("20-quantized-coefficients","computerphile","quantized"),
("21-block-reconstruction","computerphile","reconstruction"),("22-table-orientation","table_orientation","table_orientation"),
("23-zigzag","zigzag","zigzag"),("24-official-image","official_image","whole_image"),
("25-official-first-block","official_block","official_block"),("26-quality-images","quality","quality_images"),
("27-quality-measures","quality","quality_metrics"),("28-rounding-ties","rounding","rounding")]
def render_all(cases,out="assets/diagrams/cosine-transform-homework-2021"):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);records=[]
    for stem,case,renderer in PLAN:
        fig=RENDERERS[renderer](cases[case]);path=out/(stem+".png")
        fig.savefig(path,dpi=150,bbox_inches="tight");plt.close(fig)
        with Image.open(path) as im:w,h=im.size
        records.append({"path":path.as_posix(),"width":w,"height":h,"case":case,"renderer":renderer})
    return records
if __name__=="__main__":
    import cosine_transform2021 as core
    cases,meta=core.load_bundle("experiments/output/cosine-transform-homework-2021/main")
    records=render_all(cases)
    path=Path("sources/notes")/(core.BASE+"-figures.json")
    path.write_text(json.dumps(records,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"status":"completed","figures":len(records),"records":records},ensure_ascii=False))
