"""Draw exact Autoencoder figures from saved results; never update model parameters."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
from matplotlib.ticker import FuncFormatter, NullFormatter
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments"/"output"/"autoencoder"
FIG=ROOT/"assets"/"experiments"/"autoencoder"; FIG.mkdir(parents=True,exist_ok=True)
RESULT=OUT/"results.json"; R=json.loads(RESULT.read_text(encoding="utf-8"))["mechanisms"]
font=Path(r"C:\Windows\Fonts\msjh.ttc")
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams["font.family"]=[font_manager.FontProperties(fname=str(font)).get_name(), "DejaVu Sans"]
plt.rcParams.update({"font.size":12,"axes.titlesize":17,"axes.labelsize":12,"axes.spines.top":False,
 "axes.spines.right":False,"axes.unicode_minus":False,"figure.facecolor":"white","axes.facecolor":"white",
 "savefig.facecolor":"white","svg.fonttype":"none"})
BLUE="#2563a6"; ORANGE="#d87525"; GREEN="#19816b"; RED="#b64249"; GRAY="#5c6671"
manifest=[]
def save(fig,name,description):
    for ext in ["png","svg"]:
        path=FIG/(name+"."+ext)
        fig.savefig(path,dpi=120,bbox_inches="tight",metadata={"Creator":"Autoencoder numerical example"})
        manifest.append({"path":path.relative_to(ROOT).as_posix(),
                         "bytes":path.stat().st_size,"description":description})
    plt.close(fig)

p=R["loss_and_pca"]; x=np.array(p["data"]); h=np.array(p["reconstructed"])
fig,ax=plt.subplots(figsize=(9,6))
for a,b in zip(x,h): ax.plot([a[0],b[0]],[a[1],b[1]],color="#b9bec6",lw=1.5,zorder=1)
for label,color,marker in [(0,BLUE,"o"),(1,ORANGE,"s")]:
    pick=np.array(p["classification_labels"])==label
    ax.scatter(x[pick,0],x[pick,1],color=color,marker=marker,s=85,label="類別 "+str(label),zorder=3)
ax.scatter(h[:,0],h[:,1],color=GRAY,marker="x",s=80,label="投影後重建",zorder=4)
ax.plot([-3,3],[-3,3],color=GREEN,lw=2,label="保留方向 u")
ax.set(xlabel="x1",ylabel="x2",xlim=(-3.3,3.3),ylim=(-3.3,3.3),aspect="equal",
       title="保留大變化方向，兩種類別投影到同一點")
ax.text(-3.05,2.45,"重建 MSE = 0.125\n每個 code 各有兩種類別",fontsize=12,
        bbox={"facecolor":"white","alpha":.9,"edgecolor":"none"})
ax.legend(loc="lower right",fontsize=11); ax.grid(alpha=.13)
save(fig,"math-ae-pca","8 個精確構造的點投影到主要方向；顏色代表被丟棄的次要方向符號。")

d=R["denoising_training"]
clean=np.array(d["display_clean"]).reshape(6,3,3)
noisy=np.array(d["display_noisy"]).reshape(6,3,3)
pred=np.array(d["display_reconstruction"]).reshape(6,3,3)
vmin=min(clean.min(),noisy.min(),pred.min()); vmax=max(clean.max(),noisy.max(),pred.max())
fig,axes=plt.subplots(3,6,figsize=(14.5,7.6))
for row,(values,name) in enumerate([(clean,"乾淨 target"),(noisy,"加噪 input"),(pred,"實際重建")]):
    for col in range(6):
        ax=axes[row,col]; im=ax.imshow(values[col],vmin=vmin,vmax=vmax,cmap="Blues",interpolation="nearest")
        for yy in range(3):
            for xx in range(3):
                value=values[col,yy,xx]
                ax.text(xx,yy,f"{value:.2f}",ha="center",va="center",fontsize=9,
                        color="white" if value>(vmin+vmax)/2 else "#153047")
        ax.set_xticks([]);ax.set_yticks([])
        if col==0: ax.set_ylabel(name,fontsize=13,labelpad=12)
        if row==0: ax.set_title("保留樣本 "+str(d["display_indices"][col]),fontsize=12)
fig.suptitle("加噪之後，重建目標仍是原本的圖案",fontsize=20,y=.99)
fig.subplots_adjust(left=.08,right=.94,bottom=.05,top=.90,hspace=.20,wspace=.10)
cbar=fig.colorbar(im,ax=axes.ravel().tolist(),fraction=.018,pad=.015)
cbar.set_label("像素數值（統一色階）",fontsize=11)
save(fig,"math-ae-denoise-example","固定 800 次更新後，獨立保留資料中每種類型前 3 筆；顯示值四捨五入到 2 位。")

history=d["history"]; step=np.array([row["step"] for row in history])
val=np.array([row["noisy_validation_mse"] for row in history])
fig,ax=plt.subplots(figsize=(10,5.3))
ax.plot(step,val,"o-",color=BLUE,markersize=4,label="保留資料：加噪 input → 乾淨 target")
ax.axhline(d["validation_input_mse"],color=GRAY,ls="--",label="直接保留加噪 input")
ax.scatter([800],[val[-1]],color=ORANGE,s=75,zorder=5)
ax.annotate(f"800 次更新：{val[-1]:.5f}",(800,val[-1]),xytext=(505,.009),
            arrowprops={"arrowstyle":"->","color":ORANGE},color=ORANGE)
ax.set(xlabel="參數更新次數",ylabel="每個像素的 MSE（log 刻度）",yscale="log",
       title="固定訓練 800 次，沿用最後一組參數")
ax.yaxis.set_major_formatter(FuncFormatter(lambda value,pos:f"{value:g}"))
ax.yaxis.set_minor_formatter(NullFormatter())
ax.legend(loc="upper right",fontsize=11);ax.grid(alpha=.16,which="both")
save(fig,"math-ae-learning","同一組 256 筆保留資料、固定噪聲，用於觀察而非挑選 checkpoint。")

v=R["vector_quantization"]; e=np.array(v["codebook"]); z=np.array(v["encoder_output"])
fig,ax=plt.subplots(figsize=(8.3,6.4))
xx,yy=np.meshgrid(np.linspace(-1.65,1.65,240),np.linspace(-.85,1.65,220))
grid=np.stack([xx,yy],axis=-1)
nearest=np.sum((grid[...,None,:]-e)**2,axis=-1).argmin(-1)
ax.contourf(xx,yy,nearest,levels=[-.5,.5,1.5,2.5],
            cmap=ListedColormap(["#e7edf5","#fcecd9","#e6f2ec"]),alpha=1)
ax.plot([0,0],[-.85,0],color="#c1c8ce",lw=.8)
ax.plot([-1.65,0],[1.65,0],color="#c1c8ce",lw=.8)
ax.plot([0,1.65],[0,1.65],color="#c1c8ce",lw=.8)
for i,point in enumerate(e):
    ax.scatter(*point,s=120,color=[BLUE,ORANGE,GREEN][i],edgecolor="white",zorder=4)
    ax.annotate("e"+str(i+1)+" = "+str(tuple(map(int,point))),point,
                xytext=(-30,-24),textcoords="offset points",fontsize=11)
ax.scatter(*z,s=180,marker="*",color=RED,zorder=6,label="encoder 輸出 (0.9, 0.2)")
ax.annotate("",e[1],z,arrowprops={"arrowstyle":"->","color":BLUE,"lw":2.2})
direction=-np.array(v["encoder_gradient"])
ax.annotate("",z+direction,z,arrowprops={"arrowstyle":"->","color":RED,"lw":2})
ax.text(-1.5,1.40,"距離平方：3.65、0.05、1.45\n選 e2；decoder 收到 (1, 0)",fontsize=12)
ax.text(-1.5,-.62,"紅箭頭：encoder 的負梯度方向\n綠／橘／藍底色：各碼字的最近鄰區域",fontsize=11)
ax.set(xlabel="第一維",ylabel="第二維",xlim=(-1.65,1.65),ylim=(-.85,1.65),
       title="前向選碼，反向沿 surrogate gradient 移動",aspect="equal")
ax.legend(loc="upper right",fontsize=10,framealpha=.9)
save(fig,"math-ae-vq","精確三碼字與 encoder 點；背景為 Voronoi 分區，紅箭頭方向為負的總 encoder 梯度。")

s=R["rates_and_sampling"]; patterns=np.array(s["decoder_generated_patterns"])
fig,axes=plt.subplots(1,5,figsize=(12.6,3.3))
for ax,q,img in zip(axes,s["decoder_query_codes"],patterns):
    ax.imshow(img,vmin=0,vmax=1,cmap="Blues",interpolation="nearest")
    for yy in range(3):
        for xx in range(3):
            ax.text(xx,yy,f"{img[yy,xx]:g}",ha="center",va="center",fontsize=12,
                    color="white" if img[yy,xx]>.55 else "#153047")
    ax.set(xticks=[],yticks=[],title="z = "+str(q))
fig.suptitle("固定線性 decoder：兩端重建原圖，中間產生混合圖",fontsize=17,y=1.05)
fig.tight_layout()
save(fig,"math-ae-sampling","D(z)=((1-z)/2)A+((1+z)/2)B 的精確輸出；這是明確定義的 decoder，無訓練步驟。")

a=R["anomaly_and_threshold"]; points=np.array(a["candidates"]); rec=np.array(a["reconstruction"])
fig,ax=plt.subplots(figsize=(11,5.5))
ax.axhspan(-.2,.2,color="#e7f2ed",label="MSE <= 0.02 的區域")
ax.axhline(0,color=GRAY,lw=1.3)
ax.scatter(a["training_latent_values"],np.zeros(5),s=60,color=BLUE,zorder=3,label="訓練點")
for i,color in enumerate([GREEN,RED,ORANGE]):
    ax.scatter(*points[i],color=color,s=120,marker=["o","s","D"][i],zorder=5)
ax.plot([.5,.5],[0,2],color=RED,ls="--",lw=1.7)
ax.annotate("近處正常樣本\nMSE = 0.005",points[0],xytext=(-2.6,-.82),
            arrowprops={"arrowstyle":"->","color":GREEN},color=GREEN)
ax.annotate("偏離學到的直線\nMSE = 2",points[1],xytext=(1.5,1.7),
            arrowprops={"arrowstyle":"->","color":RED},color=RED)
ax.annotate("沿直線走得很遠\nMSE = 0；離最近訓練 code 6",points[2],xytext=(4.5,.9),
            arrowprops={"arrowstyle":"->","color":ORANGE},color=ORANGE)
ax.set(xlim=(-3,9.6),ylim=(-1.1,2.65),xlabel="第一維／latent code",ylabel="第二維",
       title="重建誤差測到垂直偏離；code 距離補上水平方向")
ax.legend(loc="upper left",fontsize=11); ax.grid(alpha=.12)
save(fig,"math-ae-anomaly","投影 D(E(x))=(x1,0) 的精確 3 點分數，正常範圍用於此構造例。")

q=s["quantization"]; bits=np.array([row["bits_per_latent"] for row in q])
errors=np.array([row["decoded_pixel_mse"] for row in q])
fig,ax=plt.subplots(figsize=(8.8,5.1))
ax.plot(bits,errors,"o-",color=BLUE,ms=8,lw=2)
for b,error in zip(bits,errors):
    ax.annotate(f"{error:.6f}",(b,error),xytext=(0,10),textcoords="offset points",ha="center",fontsize=11)
ax.set(xlabel="每個 latent 的固定長度位元數",ylabel="decoder 輸出的每像素 MSE",
       xticks=bits,yscale="log",ylim=(.0018,.40),title="位元數與失真：同一批 256 個 latent")
ax.yaxis.set_major_formatter(FuncFormatter(lambda value,pos:f"{value:g}"))
ax.yaxis.set_minor_formatter(NullFormatter())
ax.grid(alpha=.16,which="both")
ax.text(1.05,.0021,"z 介於 [-1, 1]；均勻量化；D(z) = (z, 2z)",fontsize=11)
save(fig,"math-ae-quantization","256 個均勻格點的精確量化誤差；1–4 bits，decoder 的 MSE 為 latent MSE 的 2.5 倍。")

path=OUT/"figures.json"
path.write_text(json.dumps({"figures":manifest},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps({"figures":len(manifest),"manifest":path.relative_to(ROOT).as_posix()},ensure_ascii=False),flush=True)
