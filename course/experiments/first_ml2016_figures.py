"""Readable plots drawn only from first_ml2016 saved/computed arrays."""
from pathlib import Path
import argparse,json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import first_ml2016 as op

font=Path("C:/Windows/Fonts/msjh.ttc")
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams["font.family"]=[font_manager.FontProperties(fname=str(font)).get_name(),"DejaVu Sans"]
plt.rcParams["mathtext.fontset"]="dejavusans"
plt.rcParams.update({"font.size":13,"axes.titlesize":16,"axes.labelsize":13,"legend.fontsize":11,
                     "axes.unicode_minus":False,"figure.facecolor":"white","savefig.facecolor":"white"})
BLUE="#245aa4";ORANGE="#d66b25";GREEN="#237a5b";RED="#b73748";PURPLE="#7951a5";GRAY="#566373"
COLORS=[BLUE,ORANGE,GREEN,RED,PURPLE,GRAY]
def arr(v):return np.asarray(v,float)
def flat(v):return arr(v).reshape(-1)
def scalar(v):return float(flat(v)[0])
def axes(ax,title="",xlabel="",ylabel=""):
    ax.set(title=title,xlabel=xlabel,ylabel=ylabel);ax.grid(alpha=.18);ax.set_axisbelow(True)
    ax.spines[["top","right"]].set_visible(False)
def table(ax,values,title,rows=None,cols=None,decimals=3):
    a=np.atleast_2d(arr(values));ax.axis("off");ax.set_title(title,pad=12)
    if not a.size:ax.text(.5,.5,"空矩陣",ha="center");return
    labels=[[f"{v:.{decimals}g}" for v in row] for row in a]
    tab=ax.table(cellText=labels,rowLabels=rows,colLabels=cols,cellLoc="center",rowLoc="center",bbox=[.12,.06,.85,.83])
    tab.auto_set_font_size(False);tab.set_fontsize(max(9,min(14,100/max(a.shape))))
    for (i,j),c in tab.get_celld().items():
        c.set_edgecolor("white")
        if cols and i==0:c.set_facecolor(BLUE);c.get_text().set_color("white")
        elif j<0:c.set_facecolor("#e7edf4")
        else:c.set_facecolor("#eef3f8" if i%2==0 else "#f9fafb")
    return tab
def line(ax,x,y,**kw):
    if len(x)==1:kw.setdefault("marker","o")
    return ax.plot(x,y,**kw)
def points_xor(ax,X,y,p=None):
    for cls in [0,1]:
        mask=y==cls;ax.scatter(X[mask,0],X[mask,1],c=BLUE if cls==0 else RED,marker="o" if cls==0 else "^",s=120,edgecolors="white",linewidths=1.3,label=f"y={cls}",zorder=5)
    if p is not None:
        for xy,q in zip(X,p):ax.annotate(f"p={q:.3f}",xy,xytext=(5,9),textcoords="offset points",fontsize=11,zorder=6,bbox={"facecolor":"white","edgecolor":"none","alpha":.9,"pad":2})
    ax.set(xlim=(-.3,1.32),ylim=(-.3,1.32),xticks=[0,1],yticks=[0,1]);ax.set_aspect("equal")

META=[
("feature_counts","01-word-counts","free 出現兩次，就在 free 那一欄填 2。這三封原課例信依序得到 2、1、0；右表把計數換成是否出現，兩種表示法保留的資訊不同。","三封信的 free 與 hello 次數表，以及各詞是否出現的 0/1 表。"),
("link","02-logit-sigmoid","機率經 logit 送到整條實數線；沿 sigmoid 回來，就得到原機率。兩張曲線上的圓點使用同一組五個數值。","左圖為 logit 隨機率上升，右圖為 sigmoid 隨分數上升；五組對應點分別標示。"),
("linear_clip","03-line-clip-sigmoid","這組自訂曲線把三種做法放在一起：直線持續外推，截斷線在兩端變平，sigmoid 則平滑接近 0 與 1。","自訂直線 0.2x+0.1、截斷到 0 至 1 的折線，以及 sigmoid(1.2x−2.2)。"),
("mail_score","04-mail-contributions","三次 free 貢獻 2.4 分，hello 貢獻 0 分，bias 扣掉 0.9 分；合計 z=1.5，送進 sigmoid 得到約 0.818。","左圖列出兩個詞與 bias 的分數貢獻；右圖顯示預測機率與 0.5 門檻。"),
("boundary","05-two-feature-boundary","固定門檻之後，顏色雖然漸變，yes 與 no 的交界仍是一條直線。這裡 free 每增加一次加 0.8 分，hello 每增加一次扣 0.5 分。","以 free、hello 為兩軸的機率色圖，白色直線標出 p=0.5。"),
("odds_shift","06-odds-change","分數增加 0.8，odds 就乘上 exp(0.8)≈2.226。機率本身的增加量還會受到原本的分數影響。","分數由 1.5 增加到 2.3，左右圖分別比較機率與 odds。"),
("loss_shapes","07-loss-and-gradient","標籤為 1 時，模型越確信答案是 0，BCE 給出的分數梯度越接近 −1；半平方誤差還要乘上 sigmoid 的小斜率，梯度會在左端縮小。","左圖比較標籤 1 的 BCE 與半平方誤差，右圖比較兩者對 z 的梯度。"),
("batch_step","08-one-gradient-step","四筆資料的梯度先逐項相加，再除以 4。起點的平均梯度是 (−3/8,0,0)，用學習率 1 更新後，平均 BCE 從約 0.693 降到 0.574。","左表含四筆梯度與平均值；右圖比較更新前後各筆資料的預測機率。"),
("train","09-training-history","同一組四筆資料連續更新 120 次，每一步都保存權重與損失。右圖顯示三個參數如何一起變動。","左圖為平均 BCE 隨更新次數變化，右圖為兩個權重與 bias 的軌跡。"),
("learning_rates","10-learning-rates","資料與正則化係數固定，學習率決定每次走多遠。左圖先看兩個較小步長，中圖把四條損失放上對數刻度，右圖看參數長度。","四種學習率的平均正則化損失曲線與參數長度曲線。"),
("finite_difference","11-gradient-check","每次只把一個參數前後挪動一小格，用損失差估計斜率；它與解析梯度對上，右圖再列出這一點的 Hessian 特徵值。","三個解析梯度與中央差分結果並排，右圖顯示 Hessian 的三個正特徵值。"),
("repeated_features","12-conflicting-labels","同一組特徵出現兩個 yes、一個 no，最佳常數預測是 2/3。把它硬推到 0 或 1，都會讓另一種標籤的損失上升。","平均 BCE 在 p=2/3 取得最小值，右圖的導數在同一點穿過 0。"),
("separable","13-separable-data","這兩筆可分資料的未正則化損失會隨權重持續下降。加入 λ=0.1 的平方懲罰後，右圖出現有限的最佳權重。","左圖為 log(1+exp(−w))，右圖加入 0.05w² 並標出有限最小值。"),
("feature_scaling","14-feature-units","把 hello 次數乘以 100，再把它的權重除以 100，六封信的分數完全相同。權重數字的大小會跟著特徵單位改變。","左表比較原權重與改變單位後的權重；右圖兩組分數重合。"),
("thresholds","15-threshold-cost","提高門檻會改變哪些信被判成垃圾信。這六筆自訂資料把每個門檻的 TP、FP、TN、FN 與總成本都算出來。","左表列出三個門檻的混淆矩陣計數，右圖是誤判正常信成本 4、漏掉垃圾信成本 1 的總成本。"),
("independent_sigmoids","16-independent-outputs","原課的多類別做法逐個計算 sigmoid，再取最大值。這組輸出的總和約 1.881；右側另列 softmax，方便比較兩種計算。","三個 logits 2、1、−1 對應的獨立 sigmoid 與補充 softmax 長條圖。"),
("flatten_pixels","17-pixel-vector","先約定逐列或逐欄，影像就能穩定攤成向量。圖中的索引說明，每一個像素會進入向量的哪個位置。","三乘三的自訂像素圖與逐列攤平的九個數值，每格帶有從 0 起算的索引。"),
("multiclass_layer","18-many-neurons","每列權重對應一個神經元。把兩筆輸入一起算，得到 2×3 的分數矩陣，再逐格套用 sigmoid。","左表為兩筆輸入與三個神經元的分數，右表為對應的 sigmoid 輸出。"),
("xor_linear","19-xor-one-line","用 x₁+x₂−0.5 當分數，三個角落答對，右上角答錯。後面的四個不等式會說明，換任何一條直線都無法把四點全部分對。","XOR 的四個點、直線 x₁+x₂=0.5 與每點的預測機率。"),
("xor_interaction","20-xor-interaction","多加 x₁x₂ 這個特徵，分數 x₁+x₂−2x₁x₂−0.5 就在四個角落得到 −0.5、0.5、0.5、−0.5。","左表為 XOR 加入乘積特徵的三欄資料，右圖為四個正負相間的分數。"),
("xor_hidden","21-xor-hidden-layer","第一個隱藏神經元近似 OR，第二個近似 AND。輸出讀取兩者的差，因此只有恰好一個輸入為 1 時，機率接近 1。","左圖是兩個隱藏輸出的四組數值，右圖是兩層網路在輸入平面的機率與四個 XOR 點。"),
("two_layer","22-two-layer-forward","輸入 (1,2) 先得到兩個純量分數 −1、3，再形成隱藏向量；下一層把它組成一個新分數，最後輸出約 0.842。","左表列出隱藏層的兩個分數與 sigmoid 值，右表列出輸出層的分數與機率。"),
("affine_composition","23-affine-collapse","兩層仿射運算可以合併成一組權重與 bias。把 sigmoid 放在中間，逐層計算的分數就會改變。","左表列出合併後的權重與 bias；右圖比較兩層仿射、合併仿射與含隱藏 sigmoid 的分數。"),
("background_bias","24-background-shortcut","這組自訂資料讓背景在訓練時剛好跟標籤一致。換到相反背景後，讀背景的模型全部答錯；讀前景的模型仍答對。","訓練、背景反轉與背景平衡三種資料上，前景模型與背景模型的正確率長條圖。")
]

def draw(kind,v,parameters=None):
    p=parameters or {};fig,axs=plt.subplots(1,2,figsize=(11.8,5.4));a,b=axs
    if kind=="feature_counts":
        rows=list(p.get("texts",("Earn free free","Win free","Talk Meeting")));cols=list(p.get("vocabulary",("free","hello")))
        table(a,v["counts"],"出現幾次",rows,cols);table(b,v["presence"],"是否出現",rows,cols)
    elif kind=="link":
        axes(a,"把機率送到實數線","p","logit(p)");a.plot(v["p_grid"],v["logit_curve"],color=BLUE);a.scatter(flat(v["probabilities"]),flat(v["logits"]),color=ORANGE,zorder=3)
        axes(b,"把分數送回機率","z","sigmoid(z)");b.plot(v["z_grid"],v["sigmoid_curve"],color=GREEN);b.scatter(flat(v["logits"]),flat(v["probabilities"]),color=ORANGE,zorder=3);b.set_ylim(-.03,1.03)
    elif kind=="linear_clip":
        fig.clear();a=fig.add_subplot(111)
        axes(a,"三種輸出曲線：自訂例子","x","輸出")
        for key,label,c,ls in [("linear","直線",PURPLE,"--"),("clipped","截斷直線",ORANGE,"-"),("sigmoid","sigmoid",GREEN,"-")]:a.plot(v["grid"],v[key],label=label,color=c,ls=ls,lw=2)
        a.axhline(0,color=GRAY,lw=.8);a.axhline(1,color=GRAY,lw=.8);a.legend()
    elif kind=="mail_score":
        terms=flat(v["contributions"]);labels=[f"x{i+1}w{i+1}" for i in range(len(terms)-1)]+["bias"];bars=a.bar(labels,terms,color=[BLUE]*(len(terms)-1)+[ORANGE]);a.bar_label(bars,fmt="%.3g")
        axes(a,f"加總分數 z={scalar(v['score']):.3g}","貢獻項","分數");a.margins(y=.2);a.axhline(0,color=GRAY,lw=.8)
        prob=scalar(v["probability"]);b.bar(["sigmoid(z)"],[prob],color=GREEN,width=.45);b.axhline(scalar(v["threshold"]),color=RED,ls="--",label="分類門檻");axes(b,f"分數轉成機率 p={prob:.6f}","","p");b.set_ylim(0,1.12);b.legend()
    elif kind=="boundary":
        fig.clear();a=fig.add_subplot(111);grid=v["grid"];im=a.pcolormesh(grid,grid,v["probability_grid"],shading="auto",cmap="viridis",vmin=0,vmax=1)
        if arr(v["line"]).size:a.plot(*arr(v["line"]),color="white",lw=2,label=f"p={scalar(v['threshold']):.3g}");a.legend(loc="upper left")
        else:a.text(.5,.92,"分數固定：整個平面同一類",transform=a.transAxes,ha="center",bbox={"facecolor":"white","alpha":.9,"edgecolor":"none"})
        axes(a,"兩個特徵的分類邊界","free 次數","hello 次數");a.set(xlim=(grid[0],grid[-1]),ylim=(grid[0],grid[-1]));fig.colorbar(im,ax=a,label="預測 p")
    elif kind=="odds_shift":
        ps=flat(v["probabilities"]);od=flat(v["odds"])
        for ax,vals,title,ylabel in [(a,ps,"機率的變化","p"),(b,od,f"odds × {scalar(v['odds_ratio']):.3f}","p/(1−p)")]:
            bars=ax.bar(["原分數","改變分數後"],vals,color=[BLUE,ORANGE]);ax.bar_label(bars,fmt="%.4g");axes(ax,title,"",ylabel);ax.margins(y=.2)
        a.set_ylim(0,1.14)
    elif kind=="loss_shapes":
        for key,label,c in [("bce","BCE",BLUE),("half_mse","半平方誤差",ORANGE)]:a.plot(v["z_grid"],v[key],color=c,label=label,lw=2)
        for key,label,c in [("bce_gradient","BCE 梯度",BLUE),("mse_gradient","半平方誤差梯度",ORANGE)]:b.plot(v["z_grid"],v[key],color=c,label=label,lw=2)
        axes(a,f"觀察標籤 y={int(scalar(v['label']))}","z","損失");axes(b,"對分數 z 的梯度","z","梯度");a.legend();b.legend();b.axhline(0,color=GRAY,lw=.8)
    elif kind=="batch_step":
        per=arr(v["per_example_gradients"]);g=flat(v["mean_gradient"]);n=per.shape[0]
        regularized=scalar(v["l2"])>0
        table(a,np.vstack([per,g]),"每筆梯度 → 更新用梯度" if regularized else "每筆梯度 → 平均梯度",[f"資料{i+1}" for i in range(n)]+["平均＋L2" if regularized else "平均"],[f"w{i+1}" for i in range(per.shape[1]-1)]+["b"])
        pos=np.arange(n);b.bar(pos-.18,flat(v["probabilities"]),width=.36,label="更新前",color=BLUE);b.bar(pos+.18,flat(v["new_probabilities"]),width=.36,label="更新後",color=ORANGE)
        loss=flat(v["before_after_loss"]);loss_name="平均 BCE＋L2" if regularized else "平均 BCE";axes(b,f"{loss_name} {loss[0]:.4f} → {loss[1]:.4f}","資料編號","p");b.set_xticks(pos,[str(i+1) for i in pos]);b.set_ylim(0,1.08);b.legend()
    elif kind=="train":
        loss_name="平均 BCE＋L2" if float(op.rat(p.get("l2",0)))>0 else "平均 BCE"
        line(a,v["step"],v["loss_history"],color=BLUE,lw=2);axes(a,"每一步的損失","更新次數",loss_name)
        theta=arr(v["theta_history"])
        for i in range(theta.shape[1]):line(b,v["step"],theta[:,i],label="bias" if i==theta.shape[1]-1 else f"w{i+1}",color=COLORS[i%len(COLORS)])
        axes(b,"參數怎麼移動","更新次數","參數值");b.legend()
    elif kind=="learning_rates":
        from matplotlib.ticker import FuncFormatter, NullFormatter
        fig.clear();fig.set_size_inches(15,5.4);a,b,c=fig.subplots(1,3);rates=flat(v["rates"]);small=np.argsort(rates)[:min(2,len(rates))]
        for i,rate in enumerate(rates):
            if i in small:line(a,v["step"],arr(v["losses"])[i],label=f"η={rate:g}",color=COLORS[i%6])
            line(b,v["step"],arr(v["losses"])[i],label=f"η={rate:g}",color=COLORS[i%6])
            line(c,v["step"],arr(v["theta_norms"])[i],label=f"η={rate:g}",color=COLORS[i%6])
        axes(a,"較小步長的損失","更新次數","平均正則化損失")
        axes(b,f"全部步長，λ={scalar(v['l2']):g}","更新次數","損失（對數刻度）");b.set_yscale("log")
        axes(c,"參數長度","更新次數","||theta||");c.set_yscale("symlog",linthresh=1)
        normmax=float(np.max(v["theta_norms"]));c.set_ylim(0,max(1,normmax*1.5))
        if normmax>1000:
            maxexp=int(np.ceil(np.log10(normmax)));stride=max(1,int(np.ceil(maxexp/7)))
            c.set_yticks([0]+[10.0**k for k in range(stride,maxexp+1,stride)])
        fmt=FuncFormatter(lambda value,pos: "0" if value==0 else (f"{value:g}" if .01<=abs(value)<1000 else f"1e{int(np.rint(np.log10(abs(value))))}"))
        positive=arr(v["losses"]);positive=positive[positive>0];lo=float(positive.min());hi=float(positive.max())
        if hi/lo<10:
            if np.isclose(lo,hi,rtol=1e-12,atol=0):
                ticks=np.array([.8*lo,lo,1.2*lo]);b.set_ylim(.75*lo,1.25*lo)
            else:
                ticks=np.linspace(lo,hi,4);b.set_ylim(lo*.95,hi*1.05)
            b.set_yticks(ticks)
        b.yaxis.set_major_formatter(fmt);c.yaxis.set_major_formatter(fmt)
        b.yaxis.set_minor_formatter(NullFormatter());c.yaxis.set_minor_formatter(NullFormatter())
        a.legend();b.legend();c.legend()
    elif kind=="finite_difference":
        g=flat(v["analytic_gradient"]);fd=flat(v["finite_difference"]);xx=np.arange(len(g));a.bar(xx-.18,g,width=.36,label="解析梯度",color=BLUE);a.bar(xx+.18,fd,width=.36,label="中央差分",color=ORANGE)
        axes(a,f"最大差 {np.max(np.abs(g-fd)):.2e}","參數索引","梯度");a.set_xticks(xx);a.legend();eig=flat(v["hessian_eigenvalues"]);bars=b.bar(np.arange(len(eig)),eig,color=GREEN);b.bar_label(bars,fmt="%.4g");axes(b,"這一點的曲率","特徵值索引","Hessian 特徵值");b.margins(y=.2)
    elif kind=="repeated_features":
        q=scalar(v["optimal_probability"]);a.plot(v["p_grid"],v["loss_curve"],color=BLUE);a.scatter([q],[scalar(v["optimal_loss"])],color=ORANGE,zorder=3);a.annotate(f"p={q:.4f}",(q,scalar(v["optimal_loss"])),xytext=(12,15),textcoords="offset points")
        axes(a,"相同特徵、不同標籤","常數預測 p","平均 BCE");b.plot(v["p_grid"],v["derivative"],color=GREEN);b.axhline(0,color=GRAY,lw=.8);b.axvline(q,color=ORANGE,ls="--");axes(b,"導數在樣本比例處為零","p","dL/dp");b.set_ylim(-12,12)
    elif kind=="separable":
        a.plot(v["weight_grid"],v["unregularized"],color=BLUE,lw=2);axes(a,"可分資料：繼續放大權重","w","未正則化損失")
        b.plot(v["weight_grid"],v["regularized"],color=ORANGE,lw=2);axes(b,f"加入 λ={scalar(v['l2']):g}","w","損失＋平方懲罰")
        if int(scalar(v["has_finite_optimum"])):
            w=scalar(v["regularized_optimum"]);val=np.logaddexp(0,-w)+.5*scalar(v["l2"])*w*w
            if w<=np.max(v["weight_grid"]):b.scatter([w],[val],color=RED,zorder=3);b.annotate(f"w≈{w:.4f}",(w,val),xytext=(10,20),textcoords="offset points")
            else:b.text(.5,.9,f"最佳 w≈{w:.4f}，在目前範圍右側",transform=b.transAxes,ha="center")
        else:b.text(.5,.9,"λ=0：最佳值在 w→∞ 時逼近",transform=b.transAxes,ha="center")
    elif kind=="feature_scaling":
        table(a,np.column_stack([flat(v["weights"]),flat(v["scaled_weights"])]),"換單位後的權重",["特徵1","特徵2"],["原單位","新單位"],decimals=4)
        z=flat(v["scores"]);a2=flat(v["new_scores"]);xx=np.arange(1,len(z)+1);a2plot=b.plot(xx,z,"o-",color=BLUE,label="原分數",ms=8);b.plot(xx,a2,"x",color=ORANGE,label="新分數",ms=10,mew=2);axes(b,"每封信的分數保持相同","資料編號","z");b.legend()
    elif kind=="thresholds":
        ts=flat(v["thresholds"]);table(a,v["counts_TP_FP_TN_FN"],"各門檻的分類結果",[f"τ={t:g}" for t in ts],["TP","FP","TN","FN"])
        costs=flat(v["total_costs"]);bars=b.bar([f"{t:g}" for t in ts],costs,color=BLUE);b.bar_label(bars,fmt="%.4g");axes(b,"這份資料的總成本","門檻 τ","成本");b.margins(y=.2);b.set_ylim(0,max(1,costs.max()*1.2))
    elif kind=="independent_sigmoids":
        xx=np.arange(len(flat(v["logits"])));s=flat(v["sigmoid_outputs"]);sm=flat(v["softmax_comparison"])
        for ax,vals,title,c in [(a,s,f"原課：獨立 sigmoid，總和 {s.sum():.4f}",BLUE),(b,sm,"補充比較：softmax，總和 1",ORANGE)]:
            bars=ax.bar(xx,vals,color=c);ax.bar_label(bars,fmt="%.4f");axes(ax,title,"類別索引","輸出");ax.set_xticks(xx);ax.set_ylim(0,1.08)
    elif kind=="flatten_pixels":
        P=arr(v["pixels"]);idx=arr(v["index_grid"]);im=a.imshow(P,cmap="Greys",vmin=min(0,P.min()),vmax=max(1,P.max()));a.set_title("自訂像素與向量索引")
        for (i,j),val in np.ndenumerate(P):a.text(j,i,f"{val:g}\n[{int(idx[i,j])}]",ha="center",va="center",color="white" if val>(P.max()+P.min())/2 else "#101820",fontsize=max(9,18-max(P.shape)))
        a.set_xticks(range(P.shape[1]));a.set_yticks(range(P.shape[0]));z=flat(v["vector"]);bars=b.bar(np.arange(len(z)),z,color=BLUE);axes(b,f"{'逐列' if p.get('order','C')=='C' else '逐欄'}攤平","向量索引","像素值");b.set_xticks(np.arange(len(z)));b.margins(y=.2)
    elif kind=="multiclass_layer":
        table(a,v["scores"],"XWᵀ + bᵀ：每列一筆輸入",cols=[f"神經元{i+1}" for i in range(arr(v["scores"]).shape[1])])
        table(b,v["probabilities"],"逐個套用 sigmoid",cols=[f"神經元{i+1}" for i in range(arr(v["scores"]).shape[1])],decimals=4)
    elif kind=="xor_linear":
        fig.clear();a=fig.add_subplot(111);X=arr(v["X"]);y=flat(v["labels"]);points_xor(a,X,y,flat(v["probabilities"]));w=flat(v["weights"]);bb=scalar(v["bias"]);t=np.linspace(-.3,1.3,100)
        if w[1]!=0:a.plot(t,(-bb-w[0]*t)/w[1],color=GREEN,lw=2,label="z=0")
        elif w[0]!=0:a.axvline(-bb/w[0],color=GREEN,lw=2,label="z=0")
        axes(a,f"這組權重答錯 {int(np.sum(v['errors']))} 個點","x₁","x₂");a.legend(loc="upper left",bbox_to_anchor=(1.02,1));a.set(xlim=(-.3,1.32),ylim=(-.3,1.32))
    elif kind=="xor_interaction":
        table(a,v["features"],"加入乘積特徵",cols=["x₁","x₂","x₁x₂"])
        z=flat(v["scores"]);bars=b.bar(["00","01","10","11"],z,color=[BLUE if q<0 else RED for q in z]);b.bar_label(bars,fmt="%.3g",padding=4);b.axhline(0,color=GRAY);axes(b,"四個角落的分數","(x₁,x₂)","z");b.set_ylim(min(-.2,z.min()*1.4),max(.2,z.max()*1.4))
    elif kind=="xor_hidden":
        table(a,v["hidden_outputs"],"兩個隱藏神經元的輸出",["00","01","10","11"],["近似 OR","近似 AND"],decimals=5)
        axis=v["axis"];im=b.pcolormesh(axis,axis,v["probability_grid"],cmap="viridis",vmin=0,vmax=1,shading="auto");points_xor(b,arr(v["X"]),flat(v["labels"]),flat(v["probabilities"]));axes(b,"兩層網路的分類區域","x₁","x₂");fig.colorbar(im,ax=b,label="p",shrink=.8)
    elif kind=="two_layer":
        table(a,np.column_stack([flat(v["hidden_scores"]),flat(v["hidden_outputs"])]),"每個神經元產生一個數",cols=["z⁽¹⁾","h=sigmoid(z⁽¹⁾)"],decimals=5)
        table(b,np.column_stack([flat(v["output_scores"]),flat(v["output_probabilities"])]),"下一層讀取整個 h 向量",cols=["z⁽²⁾","p"],decimals=6)
    elif kind=="affine_composition":
        W=arr(v["composed_W"]);bias=flat(v["composed_bias"]);table(a,np.column_stack([W,bias]),"合併後的權重與 bias",cols=[f"w{i+1}" for i in range(W.shape[1])]+["b"],decimals=5)
        values=np.column_stack([flat(v["two_affine_output"]),flat(v["collapsed_output"]),flat(v["with_hidden_sigmoid_score"])]);xx=np.arange(len(values))
        for j,label in enumerate(["兩層仿射","合併仿射","中間有 sigmoid"]):b.bar(xx+(j-1)*.25,values[:,j],width=.25,label=label,color=COLORS[j])
        axes(b,"同一個輸入，逐層算結果","輸出索引","分數");b.set_xticks(xx);b.legend(loc="lower center",bbox_to_anchor=(.5,1.01),ncol=3,columnspacing=.8,handlelength=1.5);b.set_title("同一個輸入，逐層算結果",pad=42);b.margins(y=.25)
    elif kind=="background_bias":
        names=["training","shifted","balanced"];xx=np.arange(3);fg=[scalar(v[n+"_accuracy"]) for n in names];bg=[flat(v[n+"_accuracy"])[1] for n in names]
        a.bar(xx-.18,fg,width=.36,color=BLUE,label="讀前景");a.bar(xx+.18,bg,width=.36,color=ORANGE,label="讀背景");a.set_xticks(xx,["訓練","背景反轉","背景平衡"]);a.set_ylim(0,1.18);axes(a,"自訂資料：背景相關性改變","","正確率");a.legend()
        table(b,np.column_stack([arr(v["shifted_X"]),flat(v["shifted_labels"]),arr(v["shifted_predictions"])]),"背景反轉後，逐筆看答案",cols=["前景","背景","y","前景答","背景答"])
    else:raise KeyError(kind)
    fig.tight_layout(pad=2)
    return fig

def render_saved(out,asset_dir,only=None):
    out=Path(out);dest=Path(asset_dir);dest.mkdir(parents=True,exist_ok=True);data=np.load(out/"arrays.npz");report=json.loads((out/"results.json").read_text(encoding="utf-8"));lookup={c["name"]:c for c in report["cases"]};records=[]
    for i,(kind,slug,caption,alt) in enumerate(META,1):
        c=lookup[kind];v={k[len(kind)+1:]:data[k] for k in c["array_keys"]};path=dest/(slug+".png")
        if only is None or i in only:
            fig=draw(kind,v,c["parameters"]);fig.savefig(path,dpi=150,bbox_inches="tight");plt.close(fig)
        from PIL import Image
        with Image.open(path) as im:w,h=im.size
        records.append({"number":i,"kind":kind,"path":(path.relative_to(Path.cwd()).as_posix() if path.is_absolute() else path.as_posix()),"width":w,"height":h,"caption":caption,"alt":alt,"case":kind,"array_keys":c["array_keys"]})
    (dest/"manifest.json").write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding="utf-8")
    return records
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--out",default=f"experiments/output/{op.LID}/main");ap.add_argument("--assets",default=f"assets/diagrams/{op.LID}");ap.add_argument("--only",type=int,nargs="*");a=ap.parse_args()
    r=render_saved(a.out,a.assets,a.only);print(json.dumps({"figures":len(r),"assets":a.assets},ensure_ascii=False))
