"""Readable figures drawn from saved SVD image-compression results."""
from pathlib import Path
import json,io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter,MaxNLocator,NullFormatter
from PIL import Image
font=next((p for p in [Path(r"C:\Windows\Fonts\msjh.ttc"),Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")] if p.exists()),None)
FONT=FontProperties(fname=str(font)) if font else FontProperties(family="DejaVu Sans")
plt.rcParams.update({"font.family":[FONT.get_name(),"DejaVu Sans"],"font.size":11,"axes.titlesize":13,"axes.unicode_minus":False,"mathtext.fontset":"stix","figure.facecolor":"white","savefig.facecolor":"white"})
BLUE="#2765ab";ORANGE="#c3651d";GREEN="#167153";RED="#b52d43";PURPLE="#7551a3"
COLORS=[RED,GREEN,BLUE]
META=[
("rgb-channels","一張照片，三個數值矩陣","每個色彩通道各做一次 SVD；圖中的深淺對應該通道的數值。","貓咪照片及它的紅、綠、藍三個通道。"),
("factor-shapes","先把矩陣尺寸寫對","完整、thin 與只保留前 k 項的形狀不同。儲存奇異值時，保留長度 k 的向量即可。","3024×4032 圖片的 SVD 形狀與 k=11 的因子數量。"),
("hand-svd","四個像素，完整算一次","A 的奇異值是 240 與 120。保留第一項後得到全為 120 的矩陣，殘差的 Frobenius 範數為 120。","二乘二灰階矩陣、其兩個 rank-one 分量、rank-one 重建與殘差。"),
("outer-products","一項外積，畫出一層圖樣","u 的每個分量決定這一列要把 vᵀ 放大多少。把各項外積相加，就回到原矩陣。","二乘三矩陣的兩個奇異值外積分量。"),
("official-progress","同一張原圖，逐漸放回更多成分","這些輸出都由完整的 4032×3024 Figure1 計算，再縮成圖面預覽。九個指定 k 的完整誤差列在正文。","原圖與 k 為 1、5、50、400、1200 的實際重建。"),
("official-spectrum","哪些奇異值保留了多數能量","左圖列出三通道奇異值，右圖累積平方能量。保留能量比例與視覺細節可以一起觀察。","完整 Figure1 三通道奇異值與累積平方能量。"),
("official-errors","三條誤差曲線，對應三個處理階段","raw 是浮點截斷 SVD；clip 將範圍裁到 0–255；uint8 再向下轉成整數。右圖放大後兩步相對 raw 的變化。","官方九個 k 的浮點、裁切與整數誤差及差值。"),
("storage-count","k=11 時，實際要存多少個數字","原圖有 36,578,304 個數值，三組截斷因子共 232,881 個。以 float32 存因子時，再把每個數值的 4 bytes 算進去。","原像素、U、奇異值、Vᵀ 的數值數與位元組比例。"),
("broadcast","把奇異值乘到 U 的各欄","U_k * s[:k] 使用 broadcasting，接著右乘 Vh[:k]。這與明確建立對角矩陣相乘得到相同結果。","截斷 U、奇異值、縮放後的 U 與重建矩陣。"),
("pixel-stages","一個像素會經過哪些改動","對合法原像素而言，clip 到 0–255 會讓逐格平方誤差減少或不變；向下轉整數與取最近整數各有自己的結果。","四個像素在 raw、clip、floor、round 四階段的數值與誤差。"),
("rank-after-clip","轉成顯示用像素後，秩可能增加","左上與左下都是 rank-one 外積；逐格 clip 或 floor 會改變它們原有的比例關係。","rank-one 矩陣裁切與向下取整後變成 rank two 的反例。"),
("official-flags","挪威的橫直十字，很快就能重建","使用投影片內實際旗圖：k=5 的官方誤差約為挪威 0.00228、日本 0.04522。下排保留相同 k，直接比較圓弧與十字。","官方挪威旗、日本旗與它們 k=5 的重建。"),
("ideal-cross","看欄的種類，就能找出低秩結構","這張理想十字旗的每一欄只會落在三種模式之一，因此每個通道的秩至多為 3。","程式產生的挪威十字旗、各通道奇異值和 k=5 重建。"),
("ideal-disk","圓弧會帶來更多種欄","圓形在不同水平位置有不同的垂直高度，矩陣需要更多個方向才能把邊界補齊。","理想日本圓旗的奇異值與 k=5 重建。"),
("patterns","高頻圖樣，也可能只有很低的秩","加法漸層與規律棋盤都只需要很少的外積；隨機像素的能量分散在更多方向。圖上使用各自標示的 k。","漸層、棋盤與隨機圖片的原圖、重建及實測誤差。"),
("q4-controls","同時檢查圖片尺寸和誤差","這兩張程式產生的對照圖分別通過 Q4 的大圖低誤差、小圖高誤差數值條件；可在 Notebook 換成自己的圖片再量。","480×640 低秩漸層與 240×320 隨機圖片的 k=5 結果。"),
("crop-coordinates","x 往右，y 往下","黃色框的左上角是 (x,y)，陣列切片的順序是先 y 的列、再 x 的欄。右圖保持裁切內容。","貓咪照片上的裁切框與切下的區域。"),
("uint8-subtraction","先轉浮點數，再相減","uint8 的減法可能繞回 0–255。原工具先把兩張圖轉成浮點數，才計算像素差。","同一組像素的帶正負差值與 uint8 差值。"),
("choose-k","先給可接受誤差，再找最小 k","用被捨棄的奇異值平方和，可以直接計算浮點重建誤差。圓點標出第一個達到指定門檻的 k。","三通道範例的尾端能量、誤差曲線與選出的 k。"),
("channel-budget","把同樣的名額分給不同通道","每個成分的儲存成本相同時，選最大的平方能量可讓總誤差最低。這組六個名額分配為 3、1、2。","三個通道的奇異值、均分與依能量分配的保留位置。"),
("repeated-values","奇異值相同時，可以有多個最佳答案","前兩個奇異值同為 4。圖中不同 rank-one 重建的平方誤差都等於 17。","diag(4,4,1) 的不同最佳 rank-one 重建。"),
("optimality","換其他子空間，誤差會怎樣","每個點把 A 投影到一個實際抽出的 k 維子空間。虛線是截斷 SVD 的平方誤差；完整證明放在正文。","隨機子空間投影的平方誤差與截斷 SVD 最佳值。"),
("permutations","換列、換欄，保留同一組奇異值","整列、整欄的置換和轉置保留奇異值；把每個像素打散重排，會改變矩陣結構。","原矩陣、列欄置換、轉置、逐像素打散及它們的奇異值。"),
("official-extra-images","額外四張照片，也算過再比較","四張提供圖片都以 k=5 執行原誤差定義。條紋、斜線、草地與食物細節留下不同的殘差。","Figure2–5 的原圖與 k=5 重建。"),
("noise-and-detail","分開看對原圖與對含雜訊圖片的誤差","這個對照先由乾淨漸層加上已知雜訊，再做截斷 SVD，因此可以實際量到重建離乾淨圖多遠。","乾淨漸層、加雜訊後的圖與 SVD 重建。"),
("factor-files","數值數、NPZ 大小、PNG 大小各是多少","圖中位元組數由本次實際序列化取得。NPZ 儲存因子，PNG 儲存重建後的像素；它們保存的物件不同。","原始像素、浮點因子、NPZ 與 PNG 的實際位元組數。")
]
def fmt(x):
    x=float(x)
    if np.isinf(x):return "∞"
    return str(int(x)) if x.is_integer() else f"{x:.4g}"
def val(d,k):return float(np.asarray(d[k]).ravel()[0])
def clean(ax):
    ax.spines[["top","right"]].set_visible(False);ax.grid(alpha=.17);ax.set_axisbelow(True)
def image(ax,A,title):
    a=np.asarray(A)
    if a.ndim==2:ax.imshow(a,cmap="gray",vmin=min(0,float(a.min())),vmax=max(1,float(a.max())),interpolation="nearest")
    else:ax.imshow(np.clip(a,0,255).astype(np.uint8),interpolation="nearest")
    ax.set_title(title,pad=10);ax.axis("off")
def table(ax,A,title,cols=None,rows=None,size=11):
    A=np.atleast_2d(A);ax.axis("off");ax.set_title(title,pad=12)
    if A.size==0:ax.text(.5,.5,f"{A.shape[0]}×{A.shape[1]} 空矩陣",ha="center");return
    t=ax.table(cellText=[[fmt(v) for v in row] for row in A],colLabels=cols,rowLabels=rows,cellLoc="center",loc="center")
    t.auto_set_font_size(False);t.set_fontsize(size);t.scale(1,1.9)
    for (i,j),cell in t.get_celld().items():
        cell.set_edgecolor("#d4dfe8")
        if cols is not None and i==0:cell.set_facecolor("#e8f1f9")
def heat(ax,A,title,annotate=True):
    A=np.atleast_2d(A);m=max(1,float(np.max(np.abs(A)))) if A.size else 1
    if not A.size:table(ax,A,title);return
    ax.imshow(A,cmap="Blues" if A.min()>=0 else "RdBu",vmin=0 if A.min()>=0 else -m,vmax=m,aspect="auto")
    ax.set_title(title,pad=10);ax.set_xticks(range(A.shape[1]));ax.set_yticks(range(A.shape[0]))
    if annotate and A.size<=100:
        for (i,j),x in np.ndenumerate(A):
            ax.text(j,i,fmt(x),ha="center",va="center",fontsize=11,color="white" if abs(x)>.6*m else "#152b41")
def spectrum(ax,spectra,title):
    spectra=np.atleast_2d(spectra)
    for ch,s in enumerate(spectra):
        x=np.arange(1,len(s)+1);mask=s>max(1,float(s[0]) if len(s) else 1)*1e-14
        if mask.any():ax.plot(x[mask],s[mask],color=COLORS[ch%3],lw=1.8,label=["R","G","B"][ch%3])
        else:ax.plot(x,s,marker="o",color=COLORS[ch%3],label=["R","G","B"][ch%3])
    positive=spectra[spectra>0]
    if positive.size and positive.max()/max(positive.min(),1e-300)>20 and np.any(spectra>1e-10):
        ax.set_yscale("log");ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:format(x,"g")));ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set(xlabel="奇異值編號",ylabel="奇異值",title=title);clean(ax);ax.legend()
def compare_image(d,title="相同 k 的重建"):
    fig,ax=plt.subplots(1,2,figsize=(10.4,4.7),layout="constrained")
    h,w,_=d["shape"];k=int(val(d,"k"));err=float(d["error"][2])
    image(ax[0],d["original"],f"原圖 {int(w)}×{int(h)}")
    image(ax[1],d["quantized"],f"k={k}，誤差 {err:.5f}")
    fig.suptitle(title,fontsize=15);return fig
def draw(number,d):
    if number==1:
        A=d["original"];fig,ax=plt.subplots(2,2,figsize=(10.2,7.4),layout="constrained")
        image(ax[0,0],A,"RGB 圖片")
        for ch,a in enumerate([ax[0,1],ax[1,0],ax[1,1]]):
            tint=np.zeros_like(A);tint[:,:,ch]=A[:,:,ch];image(a,tint,["R：紅色通道","G：綠色通道","B：藍色通道"][ch])
    elif number==2:
        fig,ax=plt.subplots(1,3,figsize=(12,4.8),layout="constrained")
        for a,key,title in zip(ax,["full_shapes","thin_shapes","truncated_shapes"],["完整 SVD","thin SVD","只保留前 k 項"]):
            table(a,d[key],title,cols=["列數","欄數"],rows=["U","Σ","Vᵀ"])
        h,w,q,k=map(int,d["dimensions"]);fig.suptitle(f"A：{h}×{w}；q={q}；k={k}（Σ 實際只存 k 個數）",fontsize=14)
    elif number==3:
        fig,ax=plt.subplots(2,3,figsize=(11.4,6.7),layout="constrained")
        items=[(d["A"],"A"),(d["components"][0],"第 1 項"),(d["components"][1] if len(d["components"])>1 else np.zeros_like(d["A"]),"第 2 項"),(d["Ak"],f"保留 k={int(val(d,'k'))}"),(d["residual"],"A − Aₖ"),(d["s"][None,:],"奇異值")]
        for a,(M,t) in zip(ax.ravel(),items):heat(a,M,t)
    elif number==4:
        comps=d["components"];n=min(3,len(comps));fig,ax=plt.subplots(1,n+1,figsize=(3.4*(n+1),4.1),layout="constrained")
        heat(ax[0],d["A"],"原矩陣 A")
        for i in range(n):heat(ax[i+1],comps[i],f"σ{i+1} u{i+1} v{i+1}ᵀ")
    elif number==5:
        if "reconstructions" in d:
            ks=d["ks"];recs=d["reconstructions"];errs=d["errors"][:,2]
        else:ks=d["ks"];recs=d["images"];errs=d["errors"]
        ids=np.linspace(0,len(ks)-1,min(5,len(ks))).astype(int)
        panels=[(d["original"],"原圖")]+[(recs[i],f"k={int(ks[i])}；誤差 {errs[i]:.5f}") for i in ids]
        rows=(len(panels)+2)//3;fig,ax=plt.subplots(rows,3,figsize=(12.3,4.15*rows),layout="constrained")
        for a in np.asarray(ax).ravel():a.axis("off")
        for a,(A,t) in zip(np.asarray(ax).ravel(),panels):image(a,A,t)
    elif number==6:
        S=d["spectra"];fig,ax=plt.subplots(1,2,figsize=(12,4.7),layout="constrained")
        spectrum(ax[0],S,"三個通道的奇異值")
        for ch,s in enumerate(S):
            energy=np.dot(s,s);retained=np.cumsum(s*s)/energy if energy else np.ones_like(s)
            ax[1].plot(np.arange(1,len(s)+1),retained,color=COLORS[ch],label=["R","G","B"][ch])
        ax[1].set(xlabel="保留的 k",ylabel="累積平方能量比例",ylim=(-.02,1.02),title="能量留下多少");clean(ax[1]);ax[1].legend()
    elif number==7:
        ks=d["ks"];e=d["errors"];fig,ax=plt.subplots(1,2,figsize=(12,4.7),layout="constrained")
        for j,(label,c,style) in enumerate([("raw 浮點",BLUE,"-"),("clip",GREEN,"--"),("uint8",ORANGE,":")]):
            ax[0].plot(ks,e[:,j],marker="o",color=c,ls=style,label=label)
        ax[1].plot(ks,e[:,1]-e[:,0],marker="o",color=GREEN,label="clip − raw")
        ax[1].plot(ks,e[:,2]-e[:,0],marker="s",color=ORANGE,label="uint8 − raw")
        for a in ax:clean(a);a.legend();a.set_xlabel("保留的 k")
        ax[0].set(ylabel="normalized RMSE",title="完整誤差");ax[1].set(ylabel="誤差差值",title="裁切與整數化的影響")
        ax[1].ticklabel_format(axis="y",style="plain",useOffset=False)
    elif number==8:
        fig,ax=plt.subplots(1,2,figsize=(11.7,4.9),layout="constrained")
        entries=d["entries"];labels=["原圖","U","σ","Vᵀ","三組因子合計"]
        ax[0].barh(labels,entries,color=[BLUE,GREEN,GREEN,GREEN,ORANGE])
        for i,v in enumerate(entries):ax[0].text(v,i," "+f"{int(v):,}",va="center",fontsize=10)
        ax[0].set_xlim(0,max(entries)*1.32);ax[0].set(xlabel="數值個數",title=f"k={int(val(d,'k'))}");clean(ax[0])
        ax[1].axis("off");ratio,byte=d["ratios"];ob,fb=d["bytes_per_number"]
        ax[1].text(.04,.83,f"同大小數字：{fmt(ratio)} 倍",fontsize=19,color=BLUE)
        ax[1].text(.04,.60,f"原圖 {ob} byte／因子 {fb} bytes",fontsize=13)
        ax[1].text(.04,.43,f"位元組比例：{fmt(byte)} 倍",fontsize=19,color=ORANGE)
        ax[1].text(.04,.18,"損益平衡 k：\n同大小 {:.3f}；指定型別 {:.3f}".format(*d["break_even"]),fontsize=13)
    elif number==9:
        r=int(val(d,"k"));U=d["U"][:,:r];s=d["s"][:r];Vh=d["Vh"][:r,:]
        fig,ax=plt.subplots(2,2,figsize=(10.4,6.2),layout="constrained")
        table(ax[0,0],U,"U[:, :k]");table(ax[0,1],s[None,:],"s[:k]")
        table(ax[1,0],U*s,"U[:, :k] * s[:k]");table(ax[1,1],d["Ak"],"再右乘 Vh[:k, :]")
    elif number==10:
        fig,ax=plt.subplots(2,1,figsize=(10.8,6.7),layout="constrained")
        values=np.stack([d[k] for k in ["original","raw","clipped","floor","rounded"]])
        table(ax[0],values,"同一組像素",rows=["原圖","raw","clip","floor","round"])
        ax[1].bar(["raw","clip","floor","round"],d["normalized_errors"],color=[BLUE,GREEN,ORANGE,PURPLE])
        for i,v in enumerate(d["normalized_errors"]):ax[1].text(i,v,f"{v:.6f}",ha="center",va="bottom")
        ax[1].set_ylim(0,max(.001,max(d["normalized_errors"])*1.2));ax[1].set(ylabel="normalized RMSE",title="最後一步也有誤差");clean(ax[1])
    elif number==11:
        fig,ax=plt.subplots(2,2,figsize=(10,6.8),layout="constrained")
        for a,key,t,r in zip(ax.ravel(),["raw","clipped","fractional","floored"],["外積原值","clip 到 0–255","另一組外積","向下取整"],d["ranks"]):heat(a,d[key],f"{t}；rank={int(r)}")
    elif number==12:
        fig,ax=plt.subplots(2,2,figsize=(10.6,7.8),layout="constrained")
        for col,name in enumerate(["Norway","Japan"]):
            x=d[name];image(ax[0,col],x["original"],"挪威原圖" if col==0 else "日本原圖")
            image(ax[1,col],x["reconstruction"],f"k=5；誤差 {x['error']:.6f}")
    elif number in [13,14]:
        fig=plt.figure(figsize=(11.4,6.5),layout="constrained");grid=fig.add_gridspec(2,2)
        a=fig.add_subplot(grid[0,0]);b=fig.add_subplot(grid[1,0]);c=fig.add_subplot(grid[:,1])
        image(a,d["original"],"原圖")
        image(b,d["quantized"],f"k={int(val(d,'k'))}；誤差 {d['error'][2]:.6f}")
        spectrum(c,d["spectra"],"三通道奇異值")
    elif number==15:
        fig,ax=plt.subplots(len(d),2,figsize=(10.8,3.4*len(d)),layout="constrained")
        for row,(name,x) in enumerate(d.items()):
            image(ax[row,0],x["original"],name)
            image(ax[row,1],x["quantized"],f"k={int(val(x,'k'))}；誤差 {x['error'][2]:.6f}")
    elif number==16:
        if "low" in d:
            fig,ax=plt.subplots(2,2,figsize=(10.8,7.5),layout="constrained")
            for row,key in enumerate(["low","high"]):
                x=d[key];h,w,_=map(int,x["shape"]);image(ax[row,0],x["original"],f"{w}×{h} 原圖")
                flag=bool(x["task_qualifies"][row]);image(ax[row,1],x["quantized"],f"k={int(val(x,'k'))}；誤差 {x['error'][2]:.5f}；{'通過' if flag else '未通過'}")
        else:
            fig=compare_image(d,"Q4：一起看尺寸和誤差")
            fig.text(.5,.01,"大圖低誤差："+str(bool(d["task_qualifies"][0]))+"；小圖高誤差："+str(bool(d["task_qualifies"][1])),ha="center",fontsize=11)
    elif number==17:
        fig,ax=plt.subplots(1,2,figsize=(10.7,4.9),layout="constrained")
        image(ax[0],d["original"],"左上角 (x,y)，y 向下")
        x,y,w,h=map(int,d["rectangle"]);ax[0].add_patch(Rectangle((x-.5,y-.5),w,h,fill=False,color="#ffcf2c",lw=2.5))
        ax[0].text(x,y,f"({x},{y})",color="black",bbox={"facecolor":"#ffcf2c","edgecolor":"none","alpha":.95},va="bottom")
        image(ax[1],d["crop"],f"[{y}:{y+h}, {x}:{x+w}] → {w}×{h}")
    elif number==18:
        fig,ax=plt.subplots(1,2,figsize=(11.3,4.8),layout="constrained")
        table(ax[0],np.stack([d["original"],d["reconstruction"],d["float_difference"],d["uint8_difference"]]),"先轉型，差值才有正負",rows=["原圖","重建","float 差","uint8 差"])
        x=np.arange(len(d["original"]));ax[1].bar(x-.18,d["float_difference"],.36,label="float 差",color=BLUE);ax[1].bar(x+.18,d["uint8_difference"],.36,label="uint8 差",color=ORANGE)
        ax[1].set(xlabel="像素編號",ylabel="差值",title=f"正確誤差 {d['errors'][1]:.5f}");clean(ax[1]);ax[1].legend(loc="upper center",bbox_to_anchor=(.5,-.13),ncols=2)
    elif number==19:
        fig,ax=plt.subplots(1,2,figsize=(11.4,4.8),layout="constrained")
        ks=d["ks"];k=int(val(d,"chosen_k"));target=val(d,"target")
        ax[0].plot(ks,d["errors"],"o-",color=BLUE);ax[0].axhline(target,color=ORANGE,ls="--",label=f"門檻 {target:g}")
        ax[0].scatter([k],[d["errors"][k]],s=110,color=RED,zorder=5,label=f"選 k={k}")
        ax[0].set(xlabel="k",ylabel="浮點 normalized RMSE",title="第一個達標的 k");clean(ax[0]);ax[0].legend()
        ax[1].plot(ks,d["retained_fraction"],"o-",color=GREEN);ax[1].set(xlabel="k",ylabel="保留平方能量比例",ylim=(-.02,1.02),title="同一份尾端能量");clean(ax[1])
        for a in ax:a.xaxis.set_major_locator(MaxNLocator(integer=True))
    elif number==20:
        s=d["spectra"];fig,ax=plt.subplots(1,2,figsize=(11,4.8),layout="constrained")
        for a,mask,title in zip(ax,[d["balanced_selected"],d["selected"]],["均分名額","依奇異值大小選取"]):
            heat(a,s,title)
            for (i,j),yes in np.ndenumerate(mask):
                if yes:a.add_patch(Rectangle((j-.48,i-.48),.96,.96,fill=False,edgecolor="#f5a623",lw=3))
            a.set_yticks(range(3),["R","G","B"]);a.set_xlabel("同一通道中的成分")
        fig.suptitle("捨棄平方能量：均分 {:.4g}；依大小 {:.4g}".format(d["discarded_energy"][1],d["discarded_energy"][0]),fontsize=15)
    elif number==21:
        fig,ax=plt.subplots(2,2,figsize=(10.8,6.7),layout="constrained")
        for a,key,title in zip(ax.ravel(),["A","axis_one","axis_two","rotated"],["原矩陣","第一軸","第二軸",f"方向角 {val(d,'angle'):g}°"]):heat(a,d[key],title)
        fig.suptitle("三種重建的平方誤差："+", ".join(fmt(x) for x in d["squared_errors"]),fontsize=14)
    elif number==22:
        e=d["random_subspace_squared_errors"];best=d["direct_squared"][int(val(d,"k"))]
        fig,ax=plt.subplots(figsize=(10.1,4.7),layout="constrained")
        ax.plot(np.arange(1,len(e)+1),e,"o",color=BLUE,label="隨機子空間投影")
        ax.axhline(best,color=ORANGE,ls="--",label=f"截斷 SVD：{fmt(best)}")
        ax.set(xlabel="實際抽樣編號",ylabel="平方 Frobenius 誤差",title=f"相同 k={int(val(d,'k'))}");clean(ax);ax.legend();ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    elif number==23:
        fig=plt.figure(figsize=(11.7,9),layout="constrained");grid=fig.add_gridspec(3,2)
        for i,(key,title) in enumerate([("A","原矩陣"),("permuted","整列、整欄置換"),("transposed","轉置"),("pixel_shuffled","逐像素打散")]):image(fig.add_subplot(grid[i//2,i%2]),d[key],title)
        ax=fig.add_subplot(grid[2,:])
        for s,label,c,style in zip(d["spectra"],["原矩陣","列欄置換","轉置","逐像素打散"],[BLUE,GREEN,ORANGE,PURPLE],["-","--",":","-"]):ax.plot(np.arange(1,len(s)+1),s,label=label,color=c,ls=style)
        ax.set(xlabel="奇異值編號",ylabel="奇異值",title="前三條曲線重合");clean(ax);ax.legend(ncols=4)
    elif number==24:
        fig,ax=plt.subplots(2,4,figsize=(14,7.5),layout="constrained")
        for col,x in enumerate(d):
            image(ax[0,col],x["original"],x["name"])
            image(ax[1,col],x["reconstruction"],f"k=5；誤差 {x['error']:.5f}")
    elif number==25:
        fig,ax=plt.subplots(1,3,figsize=(12,4.4),layout="constrained")
        image(ax[0],d["clean"],"已知乾淨圖")
        image(ax[1],d["original"],f"加入雜訊；對乾淨圖誤差 {d['clean_errors'][0]:.5f}")
        image(ax[2],d["quantized"],f"k={int(val(d,'k'))}；對乾淨圖誤差 {d['clean_errors'][2]:.5f}")
    elif number==26:
        fig=plt.figure(figsize=(11.4,7.3),layout="constrained");grid=fig.add_gridspec(2,2,height_ratios=[1,1.4])
        image(fig.add_subplot(grid[0,0]),d["original"],"原圖")
        image(fig.add_subplot(grid[0,1]),d["reconstruction"],f"k={int(val(d,'k'))}，float{int(val(d,'precision'))} 因子")
        ax=fig.add_subplot(grid[1,:]);labels=["原 RGB 陣列","因子 payload","NPZ","壓縮 NPZ","原圖 PNG","重建 PNG"];sizes=d["sizes"]
        ax.barh(labels,sizes,color=[BLUE,GREEN,GREEN,GREEN,ORANGE,ORANGE])
        for i,v in enumerate(sizes):ax.text(v,i," "+f"{int(v):,}",va="center",fontsize=10)
        ax.set_xlim(0,max(1,max(sizes))*1.22);ax.set_xlabel("實際 bytes");clean(ax)
    elif number==27:
        return compare_image(d)
    else:raise ValueError(number)
    return fig

def case(packet,name):
    prefix=name+"__";return {k[len(prefix):]:packet[k] for k in packet.files if k.startswith(prefix)}
def resized(path,size=(320,240)):
    im=Image.open(path).convert("RGB");im.thumbnail(size);return np.asarray(im)
def main(root=None):
    root=Path.cwd() if root is None else Path(root);out=root/"assets/diagrams/svd-image-compression-homework-2021";out.mkdir(parents=True,exist_ok=True)
    packet=np.load(root/"experiments/output/svd-image-compression-homework-2021/main/arrays.npz")
    off=root/"experiments/output/svd-image-compression-homework-2021/official";official=json.loads((off/"results.json").read_text(encoding="utf-8"));op=np.load(off/"arrays.npz")
    orig=root/"sources/code/la2021-svd-image-compression-official/hw6/imgs"
    chosen=[1,5,50,400,1200];rows=official["images"]["Figure1"]["cases"];byk={r["k"]:r for r in rows}
    progress={"original":resized(orig/"Figure1.png"),"ks":np.array(chosen),"images":[resized(root/byk[k]["output"]) for k in chosen],"errors":np.array([byk[k]["official_uint8_error"] for k in chosen])}
    spec={"spectra":np.array([op[f"Figure1__s{ch}"] for ch in range(3)])}
    curve={"ks":np.array([r["k"] for r in rows]),"errors":np.array([[r["raw_float_error"],r["clipped_float_error"],r["official_uint8_error"]] for r in rows])}
    flags={}
    for name in ["Norway","Japan"]:
        row=next(r for r in official["images"][name]["cases"] if r["k"]==5)
        flags[name]={"original":resized(root/"sources/figures/la2021-svd-image-compression"/(name+".png")),"reconstruction":resized(root/row["output"]),"error":row["official_uint8_error"]}
    extras=[]
    for i in range(2,6):
        name=f"Figure{i}";r=official["images"][name]["cases"][0]
        extras.append({"name":name,"original":resized(orig/(name+".png")),"reconstruction":resized(root/r["output"]),"error":r["official_uint8_error"]})
    datasets=[case(packet,"photo"),case(packet,"shapes"),case(packet,"hand_matrix"),case(packet,"rectangular"),progress,spec,curve,case(packet,"storage"),case(packet,"rectangular"),case(packet,"pixels"),case(packet,"rank_change"),flags,case(packet,"norway"),case(packet,"japan"),{"加法漸層":case(packet,"gradient"),"棋盤":case(packet,"checker"),"隨機像素":case(packet,"noise")},{"low":case(packet,"q4_low"),"high":case(packet,"q4_high")},case(packet,"crop"),case(packet,"dtype"),case(packet,"target"),case(packet,"budget"),case(packet,"ties"),case(packet,"optimality"),case(packet,"permutations"),extras,case(packet,"denoise"),case(packet,"files")]
    manifest=[]
    for number,(meta,data) in enumerate(zip(META,datasets),1):
        slug,title,caption,alt=meta;fig=draw(number,data);buf=io.BytesIO();fig.savefig(buf,format="png",dpi=150,bbox_inches="tight");plt.close(fig);buf.seek(0)
        im=Image.open(buf).convert("RGB");dest=out/f"{number:02d}-{slug}.webp";im.save(dest,"WEBP",quality=91)
        manifest.append(dict(number=number,path=dest.relative_to(root).as_posix(),width=im.width,height=im.height,title=title,caption=caption,alt=alt,kind="diagram",source="Actual saved calculations in main and official packets."))
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"figures":len(manifest),"directory":out.relative_to(root).as_posix()}))
if __name__=="__main__":main()
