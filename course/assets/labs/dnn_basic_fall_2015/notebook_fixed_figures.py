
"""Figures built from the current 28-group run; no fixed saved-result lookups."""
from pathlib import Path
import json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

COLORS=["#2463a8","#d97817","#27856b","#9152a3","#c34b58","#6a7183"]
FOUNDATION="neural-network-basic-ideas-fall-2015"
TRAINING="gradient-descent-and-training-fall-2015"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.titlesize":12,
                     "axes.labelsize":10,"legend.fontsize":9,"figure.dpi":115,
                     "axes.spines.top":False,"axes.spines.right":False})

def arr(x):return np.asarray(x,dtype=float)
def num(x):
    if float(x)==0:return "0"
    if abs(float(x))<.01:return f"{x:.1e}".replace("e-0","e-").replace("e+0","e+")
    return f"{x:.4g}"
def heat(ax,m,title="",vmin=None,vmax=None,cmap="Blues",annotate=True,rowlabels=None,collabels=None):
    a=arr(m)
    if a.ndim==1:a=a[None,:]
    im=ax.imshow(a,aspect="auto",cmap=cmap,vmin=vmin,vmax=vmax)
    ax.set_title(title,pad=9)
    ax.set_xticks(range(a.shape[1]),collabels if collabels is not None else range(a.shape[1]))
    ax.set_yticks(range(a.shape[0]),rowlabels if rowlabels is not None else range(a.shape[0]))
    if annotate:
        lo=im.norm.vmin;hi=im.norm.vmax
        for index in np.ndindex(a.shape):
            v=a[index]
            if not np.isfinite(v):continue
            z=(v-lo)/(hi-lo) if hi!=lo else .5
            dark=(cmap=="Blues" and z>.55) or (cmap=="RdBu_r" and (z<.23 or z>.77))
            ax.text(index[1],index[0],num(v),ha="center",va="center",fontsize=8.6,color="white" if dark else "#18212b")
    return im
def pointlabels(ax,points,labels):
    buckets={}
    for p,label in zip(points,labels):buckets.setdefault(tuple(np.round(p,10)),[]).append(label)
    for p,labs in buckets.items():ax.annotate(" / ".join(labs),p,xytext=(5,5),textcoords="offset points",fontsize=9,bbox={"facecolor":"white","alpha":.88,"edgecolor":"none","pad":.6})
def quadratic_grid(d,x,y):
    H=arr(d["H"]);b=arr(d.get("linear",[0,0]));c=d.get("constant",0)
    return .5*(H[0,0]*x*x+2*H[0,1]*x*y+H[1,1]*y*y)+b[0]*x+b[1]*y+c
def contours(ax,d,limits):
    x=np.linspace(limits[0],limits[1],220);y=np.linspace(limits[2],limits[3],220);xx,yy=np.meshgrid(x,y)
    z=quadratic_grid(d,xx,yy);ax.contour(xx,yy,z,levels=16,colors="#b6c2cc",linewidths=.7)
    ax.set_xlim(limits[:2]);ax.set_ylim(limits[2:]);ax.set_aspect("equal",adjustable="box")
def arrow(ax,start,delta,color,label):
    stop=arr(start)+arr(delta);ax.annotate("",xy=stop,xytext=start,arrowprops={"arrowstyle":"->","lw":2,"color":color})
    ax.plot(*stop,"o",color=color,label=label,ms=5)

def build(results,output_dir):
    output_dir=Path(output_dir);folder=output_dir/"figures";folder.mkdir(parents=True,exist_ok=True)
    G=results["groups"];I=lambda k:G[str(k)]["inputs"];O=lambda k:G[str(k)]["outputs"]
    manifest=[]
    def save(fig,n,name,groups,after,caption,section,lesson=FOUNDATION):
        filename=f"{n:02d}-{name}.png";fig.savefig(folder/filename,dpi=125,bbox_inches="tight",facecolor="white")
        from PIL import Image
        with Image.open(folder/filename) as im:w,h=im.size
        manifest.append({"number":n,"filename":filename,"path":"figures/"+filename,"groups":groups,"after_group":after,"caption":caption,"width":w,"height":h,"lesson_id":lesson,"section_id":section})
        plt.close(fig)

    fig,ax=plt.subplots(1,3,figsize=(13,4.1),layout="constrained",gridspec_kw={"width_ratios":[1,2.1,2.5]})
    heat(ax[0],I(1)["image"],"Input pixels",0,1);ax[0].set_aspect("equal")
    heat(ax[1],[O(1)["flat"]],"Row-major vector",0,1)
    ax[1].tick_params(axis="x",labelsize=8)
    heat(ax[2],[r["vector"] for r in O(1)["one_hot"]],"One-hot targets",0,1,rowlabels=I(1)["labels"],collabels=I(1)["class_order"])
    save(fig,1,"pixels-and-one-hot",[1],1,"像素按列展平；one-hot 的十個欄位依原課順序 1、2、…、9、0 排列。","one-hot-targets")

    fig,ax=plt.subplots(1,3,figsize=(13.8,4.4),layout="constrained")
    z=np.linspace(-6,6,300);ax[0].plot(z,1/(1+np.exp(-z)),color=COLORS[0]);ax[0].scatter(O(2)["z"],O(2)["sigmoid"],color=COLORS[1],zorder=3)
    ax[0].axvline(0,color="#b0b0b0",lw=.8);ax[0].set(title="Sigmoid and current examples",xlabel="z",ylabel="sigmoid(z)",ylim=(-.03,1.03))
    heat(ax[1],O(2)["weighted_terms"],"Each input × weight",cmap="RdBu_r",vmin=-max(1,np.max(np.abs(O(2)["weighted_terms"]))),vmax=max(1,np.max(np.abs(O(2)["weighted_terms"]))))
    vals=O(3)["outputs"];bars=ax[2].bar(I(3)["class_order"],vals,color=COLORS[0]);bars[O(3)["argmax_index"]].set_color(COLORS[1])
    ax[2].axhline(I(3)["threshold"],color="#555",ls="--",label="threshold")
    ax[2].set(title="10 independent sigmoid outputs",xlabel="Class in declared order",ylabel="Output",ylim=(0,1.05))
    ax[2].text(.02,.98,f"sum = {sum(vals):.5f}\nargmax = {O(3)['predicted_label']}",transform=ax[2].transAxes,va="top",bbox={"facecolor":"white","alpha":.8,"edgecolor":"none"})
    save(fig,2,"sigmoid-and-decisions",[2,3],3,"加權和進入 sigmoid；右圖的十個值各自計算，argmax 取給定順序中的第一個最大值。","ten-neurons-and-argmax")

    fig,ax=plt.subplots(1,3,figsize=(13.6,4.5),layout="constrained")
    X=arr(I(4)["X"]);Y=arr(I(4)["y"]);ax[0].scatter(X[:,0],X[:,1],c=[COLORS[int(v)] for v in Y],s=160,edgecolor="white")
    pointlabels(ax[0],X,[str(int(v)) for v in Y]);ax[0].set(xlim=(-.2,1.35),ylim=(-.2,1.3),xlabel="x1",ylabel="x2",title="XOR labels");ax[0].set_aspect("equal")
    rows=O(4)["candidate_lines"];ax[1].bar(range(len(rows)),[r["accuracy"] for r in rows],color=COLORS[0]);ax[1].set(xticks=range(len(rows)),xlabel="Candidate index",ylabel="Accuracy",ylim=(0,1.05),title="Four affine decisions")
    mat=np.c_[O(5)["upper_and"],O(5)["lower_and"],O(5)["xnor_output"],O(5)["xor_output"]]
    heat(ax[2],mat,"Threshold circuit",0,1,rowlabels=["00","01","10","11"],collabels=["upper AND","lower AND","XNOR","XOR"])
    ax[2].tick_params(axis="x",labelsize=8)
    save(fig,3,"xor-and-xnor",[4,5],5,"左圖是 XOR 訓練標籤；原課 NOT/AND/OR 電路的輸出是右表 XNOR 欄。四條候選直線逐筆計算正確率。","original-circuit-is-xnor")

    fig,ax=plt.subplots(1,3,figsize=(13.6,4.5),layout="constrained")
    x=arr(I(6)["X"]);h=arr(O(6)["hidden"]);y=I(6)["y"];labs=["".join(str(int(v)) for v in row) for row in x]
    for a,p,title in [(ax[0],x,"Input coordinates"),(ax[1],h,"Hidden coordinates")]:
        a.scatter(p[:,0],p[:,1],c=[COLORS[t] for t in y],s=125,edgecolors="white");pointlabels(a,p,labs)
        a.set(title=title,xlabel="coordinate 0",ylabel="coordinate 1",xlim=(-.08,1.15),ylim=(-.08,1.15));a.set_aspect("equal")
    v=arr(I(6)["v"]);c=I(6)["c"]
    if abs(v[1])>1e-14:
        xx=np.array([-.08,1.15]);ax[1].plot(xx,(-c-v[0]*xx)/v[1],color="#555",ls="--",label="output logit = 0");ax[1].legend(loc="upper right")
    ax[2].bar(labs,O(6)["output"],color=[COLORS[t] for t in y]);ax[2].axhline(I(6)["threshold"],color="#555",ls="--");ax[2].set(title="Output sigmoid",ylim=(0,1.05),ylabel="Output")
    save(fig,4,"xor-hidden-map",[6],6,"兩個 hidden 神經元重排四筆輸入的座標；虛線是輸出 logit=0。圖上重合的 00、11 標在同一點。","xor-hidden-space-geometry")

    fig,ax=plt.subplots(2,3,figsize=(12.8,6.8),layout="constrained")
    layers=O(7)["layers"];lim=max(np.max(np.abs(l["z"])) for l in layers)
    for j,l in enumerate(layers):
        heat(ax[0,j],l["z"],f"Layer {j+1}: z",cmap="RdBu_r",vmin=-lim,vmax=lim)
        heat(ax[1,j],l["output"],f"Layer {j+1}: sigmoid(z)",vmin=0,vmax=1)
        ax[0,j].set_ylabel("Sample");ax[1,j].set_xlabel("Output neuron")
    save(fig,5,"complete-forward",[7],7,"三筆輸入逐層經過 3→2→3→2 網路。上排採共同對稱色階顯示 z，下排固定 0–1；全部乘積在前向表中。","all-three-inputs-through-the-network")

    fig,ax=plt.subplots(2,2,figsize=(12.8,7.2),layout="constrained")
    a=O(8)["individual_affine_columns"];b=O(8)["batch_affine_columns"];lim=max(1,np.max(np.abs(a)))
    heat(ax[0,0],a,"One sample at a time",cmap="RdBu_r",vmin=-lim,vmax=lim)
    heat(ax[0,1],b,"W X.T + b",cmap="RdBu_r",vmin=-lim,vmax=lim)
    counts=O(9)["layer_counts"];cols=sum(([COLORS[j]]*n for j,n in enumerate(counts)),[])
    ax[1,0].bar(range(len(O(9)["theta"])),O(9)["theta"],color=cols);ax[1,0].set(title="All parameters in declared order",xlabel="theta index",ylabel="Value")
    lin=arr(O(12)["direct_output"]).ravel();non=arr(O(12)["sigmoid_network_output"]).ravel();ind=np.arange(len(lin))
    ax[1,1].bar(ind-.17,lin,width=.34,label="without sigmoid",color=COLORS[0]);ax[1,1].bar(ind+.17,non,width=.34,label="with sigmoid",color=COLORS[1]);ax[1,1].legend();ax[1,1].set(title="Affine collapse and nonlinear outputs",xlabel="Sample-major output index",ylabel="Value")
    save(fig,6,"batch-parameters-collapse",[8,9,12],12,"上排兩種 batch 算法逐格相同。左下列全部參數；右下把移除活化後的仿射輸出，和保留 sigmoid 的原網路並排。","removing-sigmoid-collapses-the-network")

    fig,ax=plt.subplots(1,3,figsize=(13.7,4.3),layout="constrained");o=O(10);ind=np.arange(len(o["norm_per_example"]))
    ax[0].bar(ind-.17,o["norm_per_example"],.34,label="L2",color=COLORS[0]);ax[0].bar(ind+.17,o["squared_norm_per_example"],.34,label="squared L2",color=COLORS[1]);ax[0].set(title="Per-example loss before averaging",xlabel="Example",ylabel="Loss",xticks=ind);ax[0].legend()
    lim=max(np.max(np.abs(o["gradient_mean_l2_wrt_output"])),np.max(np.abs(o["gradient_mean_squared_l2_wrt_output"])))
    heat(ax[1],o["gradient_mean_l2_wrt_output"],"Gradient of mean L2",cmap="RdBu_r",vmin=-lim,vmax=lim)
    heat(ax[2],o["gradient_mean_squared_l2_wrt_output"],"Gradient of mean squared L2",cmap="RdBu_r",vmin=-lim,vmax=lim)
    save(fig,7,"l2-losses-and-gradients",[10],10,"三筆殘差分別計算 L2 與平方 L2。兩張梯度圖使用共同色階，平均分母都是三筆。","distance-and-squared-distance-gradients")

    fig,ax=plt.subplots(1,2,figsize=(10.5,4.4),layout="constrained")
    d=I(11);o=O(11);xx=np.linspace(min(d["X"])-.2,max(d["X"])+.2,150)
    ax[0].scatter(d["X"],d["y"],color="black",s=50,zorder=4,label="data")
    for r in o["candidates"]:ax[0].plot(xx,r["w"]*xx+r["b"],color=COLORS[r["index"]],label=f'candidate {r["index"]}')
    ax[0].legend();ax[0].set(title="Complete candidate functions",xlabel="x",ylabel="prediction")
    costs=[r["cost"] for r in o["candidates"]];ax[1].bar(range(len(costs)),costs,color=[COLORS[1] if i==o["argmin_index"] else COLORS[0] for i in range(len(costs))]);ax[1].set(title="Mean absolute error",xlabel="Candidate index",ylabel="Cost",xticks=range(len(costs)))
    for i,v in enumerate(costs):ax[1].text(i,v,num(v),ha="center",va="bottom")
    save(fig,8,"candidate-functions",[11],11,"全部候選函數都在相同三筆資料上計算平均絕對誤差，再取 argmin；橘柱標出被選中的候選。","four-functions-and-an-argmin")

    fig,ax=plt.subplots(1,3,figsize=(14.3,4.7),layout="constrained")
    d=I(13);o=O(13);xx=np.linspace(-1.25,1.25,300);ax[0].plot(xx,np.sin(d["center"]+xx),"k",lw=2,label="sin(center+h)")
    orders=d["orders"];chosen=[v for v in orders if v in [1,3,5]] or orders[-3:]
    for j,n in enumerate(chosen):
        yy=sum(math.sin(d["center"]+k*math.pi/2)*xx**k/math.factorial(k) for k in range(n+1))
        ax[0].plot(xx,yy,color=COLORS[j],ls="--",label=f"order {n}")
    ax[0].set(title="Finite Taylor polynomials",xlabel="h",ylabel="Value");ax[0].legend()
    err=np.array([[r["error"] for r in o["rows"] if r["offset"]==h] for h in d["offsets"]]);lim=max(1e-12,np.max(abs(err)))
    heat(ax[1],err,"Approximation − actual",cmap="RdBu_r",vmin=-lim,vmax=lim,rowlabels=d["offsets"],collabels=orders);ax[1].set(xlabel="Order",ylabel="Offset h")
    xx=np.linspace(-1.05,1.05,501);yy=np.zeros_like(xx);mask=xx!=0;yy[mask]=np.exp(-1/xx[mask]**2)
    ax[2].plot(xx,yy,color=COLORS[0],label="exp(-1/x^2)");ax[2].axhline(0,color=COLORS[1],ls="--",label="Taylor at zero")
    ax[2].scatter([r["x"] for r in O(14)["rows"]],[r["value"] for r in O(14)["rows"]],color=COLORS[0]);ax[2].set(title="Smooth non-analytic example",xlabel="x",ylabel="Value");ax[2].legend()
    save(fig,9,"taylor-and-smoothness",[13,14],14,"Taylor 表保留每項與餘項界。右圖的函數在零點各階導數皆為零，非零位置的值由原式計算。","smoothness-and-analyticity",TRAINING)

    fig,ax=plt.subplots(1,2,figsize=(11.4,5),layout="constrained");d=I(15);o=O(15);t=arr(d["theta"]);rho=d["radius"]
    contours(ax[0],d,[t[0]-rho*1.5,t[0]+rho*1.5,t[1]-rho*1.5,t[1]+rho*1.5]);ax[0].add_patch(Circle(t,rho,fill=False,color="#4a5662",ls="--"));ax[0].plot(*t,"ko",label="start")
    arrow(ax[0],t,o["steepest_delta"],COLORS[0],"linear-model minimum")
    arrow(ax[0],t,o["exact_ball_delta"],COLORS[1],"quadratic minimum")
    ax[0].legend(loc="upper center",bbox_to_anchor=(.5,-.13));ax[0].set(title="Same radius, two local objectives",xlabel="theta 0",ylabel="theta 1")
    endpoints=np.array([t+arr(o["steepest_delta"]),t+arr(o["exact_ball_delta"])])
    inset=ax[0].inset_axes([.61,.035,.35,.25]);pad=max(.001,float(np.max(np.ptp(endpoints,axis=0)))*.65)
    inset.scatter(endpoints[:,0],endpoints[:,1],c=COLORS[:2],s=30)
    inset.set_xlim(endpoints[:,0].min()-pad,endpoints[:,0].max()+pad);inset.set_ylim(endpoints[:,1].min()-pad,endpoints[:,1].max()+pad)
    inset.set_xticks([]);inset.set_yticks([]);inset.set_title("Endpoints (zoom)",fontsize=9,pad=3)
    for spine in inset.spines.values():spine.set_visible(True);spine.set_color("#aaaaaa")

    rows=O(16)["rows"];rates=[r["learning_rate"] for r in rows];pos=np.arange(len(rates))
    ax[1].bar(pos-.18,[r["linear_prediction"] for r in rows],.36,label="linear prediction",color=COLORS[0]);ax[1].bar(pos+.18,[r["cost_after"] for r in rows],.36,label="actual quadratic",color=COLORS[1]);ax[1].axhline(o["cost"],color="black",ls="--",label="before")
    ax[1].set(xticks=pos,xticklabels=[num(v) for v in rates],xlabel="Learning rate",ylabel="Cost",title="Curvature changes the finite step");ax[1].legend()
    save(fig,10,"gradient-circle-and-steps",[15,16],16,"同一信賴圓上，一階模型的最佳方向與原二次成本的最佳位置各自求出。右圖以完整二階餘項解釋實際步長結果。","linear-circle-step-and-exact-quadratic-step",TRAINING)

    fig,ax=plt.subplots(1,3,figsize=(14.3,4.8),layout="constrained");xx=np.linspace(-1.6,1.6,300)
    ax[0].plot(xx,xx**4-2*xx**2,color=COLORS[0]);q=O(17)["quartic_stationary_points"];ax[0].scatter([r["x"] for r in q],[r["value"] for r in q],color=COLORS[1]);ax[0].set(title="Quartic stationary points",xlabel="x",ylabel="x^4 − 2 x^2")
    tr=O(17)["saddle_trajectories"];allpts=np.concatenate([arr([r["theta"] for r in run["rows"]]) for run in tr]);m=max(.5,np.max(abs(allpts))*1.15)
    contours(ax[1],{"H":[[2,0],[0,-2]]},[-m,m,-m,m])
    for j,run in enumerate(tr):
        pts=arr([r["theta"] for r in run["rows"]]);ax[1].plot(pts[:,0],pts[:,1],"o-",ms=3,color=COLORS[j],label=f"start {run['start']}")
    ax[1].set(title="GD on u^2 − v^2",xlabel="u",ylabel="v");ax[1].legend(loc="upper left")
    d=I(28);o=O(28);t=arr(d["theta"]);points=np.r_[t[None,:],arr([r["theta_after"] for r in o["methods"]])];m=max(.6,np.max(abs(points))*1.25)
    contours(ax[2],d,[-m,m,-m,m]);ax[2].plot(*t,"ko",label="start")
    labels={"gradient_descent":"GD","newton":"Newton","saddle_free_newton":"saddle-free"}
    for j,r in enumerate(o["methods"]):arrow(ax[2],t,r["delta"],COLORS[j],labels[r["method"]])
    ax[2].set(title="Three steps from the same point",xlabel="theta 0",ylabel="theta 1");ax[2].legend(loc="upper left")
    save(fig,11,"stationary-and-saddle-free",[17,28],28,"左側四次函數區分極小點與極大點；中圖保存鞍點每一步，右圖比較同一起點的 GD、Newton 與 |H|^{-1} 梯度步。","saddle-free-curvature-step",TRAINING)

    fig,ax=plt.subplots(1,3,figsize=(13.4,4.6),layout="constrained");d=I(18);o=O(18);x=arr(d["x"]);y=arr(d["y"])
    ax[0].scatter(x,y,color="black",s=30,label="20 original points");ax[0].plot(x,o["optimum_predictions"],color=COLORS[0],label="MSE optimum");target=arr(d["original_target"]);ax[0].plot(x,x*target[0]+target[1],color=COLORS[1],ls="--",label="original target");ax[0].set(title="Original data and two lines",xlabel="x",ylabel="y");ax[0].legend()
    ax[1].bar(range(len(x)),o["optimum_residuals"],color=COLORS[0]);ax[1].axhline(0,color="#333",lw=.8);ax[1].set(title="Residuals at the MSE optimum",xlabel="Example index",ylabel="Prediction − target",xticks=range(0,len(x),2))
    eig=o["hessian_eigenvalues"];ax[2].bar(["small","large"],eig,color=[COLORS[0],COLORS[1]]);ax[2].set(title="Hessian eigenvalues",ylabel="Curvature");ax[2].text(.04,.94,f"0 < eta < {o['stable_eta_open_upper_bound']:.7f}",transform=ax[2].transAxes,va="top",bbox={"facecolor":"white","edgecolor":"none"})
    save(fig,12,"twenty-point-regression",[18],18,"原課二十筆資料全部畫出；新增實算採 MSE。精確最小平方解、原 target 線與最小平方殘差分開呈現。","regression-normal-equations",TRAINING)

    fig,ax=plt.subplots(2,2,figsize=(12.1,7.5),layout="constrained");runs=O(19)["runs"];opt=O(18)["optimum_cost"]
    for j,run in enumerate(runs):
        a=ax.flat[j];tr=run["trace"];steps=[r["step"] for r in tr];cost=[r["cost"] for r in tr]
        a.plot(steps,cost,color=COLORS[j]);a.axhline(opt,color="black",ls="--",lw=.8);a.set_yscale("log");a.set(title=f"eta={run['learning_rate']:g}; {run['updates']} updates",xlabel="Update",ylabel="MSE (log scale)")
    a=ax.flat[3]
    for j,run in enumerate(runs):
        if run["learning_rate"]<O(18)["stable_eta_open_upper_bound"]:
            pts=arr([r["theta"] for r in run["trace"]]);a.plot(pts[:,0],pts[:,1],color=COLORS[j],label=f"eta={run['learning_rate']:g}")
    a.plot(*O(18)["optimum_theta"],"k*",ms=12,label="optimum");a.set(title="Stable runs: complete parameter paths",xlabel="w",ylabel="b");a.legend()
    save(fig,13,"all-learning-rate-traces",[19],19,"三條成本曲線包含全部保存更新，採對數軸保留發散值。右下只畫落在 Hessian 穩定步長範圍內的參數軌跡。","all-three-learning-rate-trajectories",TRAINING)

    fig,ax=plt.subplots(1,3,figsize=(14,4.7),layout="constrained");o=O(20);pg=arr(o["per_example_gradient"])
    for j in range(pg.shape[1]):
        ax[0].plot(range(len(pg)),pg[:,j],"o-",ms=3,color=COLORS[j],label=f"coordinate {j}")
        ax[0].axhline(o["mean_gradient"][j],color=COLORS[j],ls="--")
    ax[0].set(title="20 gradients at one fixed theta",xlabel="Example index",ylabel="Gradient",xticks=range(0,len(pg),4));ax[0].legend()
    for j,run in enumerate(o["traces"]):
        pts=np.r_[arr(o["fixed_theta"])[None,:],arr([r["theta_after"] for r in run["events"]])]
        ax[1].plot(pts[:,0],pts[:,1],".-",color=COLORS[j],label=run["mode"])
        ax[2].plot(range(1,len(run["events"])+1),[r["full_cost_after"] for r in run["events"]],color=COLORS[j],label=run["mode"])
    ax[1].plot(*O(18)["optimum_theta"],"k*",ms=12,label="OLS optimum");ax[1].set(title="Sequential parameter updates",xlabel="w",ylabel="b");ax[1].legend()
    ax[2].set(title="Full-data cost after each SGD update",xlabel="Update",ylabel="MSE");ax[2].legend()
    save(fig,14,"sgd-gradients-and-orders",[20],20,"左圖在同一 θ 核對二十個單筆梯度與其平均；中右圖顯示循序更新時，資料順序如何改變每一步。","ordered-and-shuffled-two-epochs",TRAINING)

    fig,ax=plt.subplots(1,3,figsize=(13.4,4.7),layout="constrained");runs=O(21)["runs"]
    for j,r in enumerate(runs):
        tr=r["events"];ax[0].plot([v["update"] for v in tr],[v["full_cost_after"] for v in tr],"o-",ms=3,color=COLORS[j],label=f"B={r['batch_size']}")
    ax[0].set(title="One epoch: cost after each update",xlabel="Update",ylabel="Full-data MSE");ax[0].legend()
    ax[1].bar([str(r["batch_size"]) for r in runs],[r["updates_in_epoch"] for r in runs],color=COLORS[:len(runs)]);ax[1].set(title="Same data, different update counts",xlabel="Requested batch size",ylabel="Updates")
    m=np.array([[r["events"][-1]["actual_batch_size"],*r["events"][-1]["mean_gradient"]] for r in runs])
    # Values have different units; use plain annotated cells without a magnitude color scale.
    ax[2].axis("off");tab=ax[2].table(cellText=[[num(v) for v in row] for row in m],rowLabels=[f"B={r['batch_size']}" for r in runs],colLabels=["actual N","mean g_w","mean g_b"],loc="center",cellLoc="center");tab.auto_set_font_size(False);tab.set_fontsize(10);tab.scale(1,1.8);ax[2].set_title("Last batch: divisor and mean gradient",pad=16)
    save(fig,15,"minibatch-tail",[21],21,"一個 epoch 使用相同二十筆資料。末批的平均梯度除以實際筆數，右表直接列出該分母與兩個梯度。","last-short-batch-divisor",TRAINING)

    fig=plt.figure(figsize=(12,7.8),layout="constrained");gs=fig.add_gridspec(2,2,height_ratios=[1.5,1]);ax=[fig.add_subplot(gs[0,0]),fig.add_subplot(gs[0,1]),fig.add_subplot(gs[1,:])];runs=O(22)["runs"]
    first=[]
    for j,r in enumerate(runs):
        tr=r["trace"];steps=[v["step"] for v in tr]
        ax[0].plot(steps,[v["loss"] for v in tr],"o-",ms=3,color=COLORS[j],label=r["initialization"])
        ax[1].plot(steps,[v["hidden_parameter_difference"] for v in tr],"o-",ms=3,color=COLORS[j],label=r["initialization"])
        g=tr[0]["gradients"];first.append(np.r_[arr(g[0]).ravel(),arr(g[1]),arr(g[2]),g[3]])
    ax[0].set(title="Every saved loss",xlabel="Update",ylabel="MSE");ax[0].legend(fontsize=8)
    ax[1].set(title="Difference between hidden weight rows",xlabel="Update",ylabel="Maximum absolute difference");ax[1].legend(fontsize=8)
    lim=max(1e-12,np.max(abs(arr(first))));heat(ax[2],first,"All nine first gradients",cmap="RdBu_r",vmin=-lim,vmax=lim,rowlabels=["zero","identical","random"],collabels=["W00","W01","W10","W11","b0","b1","v0","v1","c"]);ax[2].tick_params(axis="x",rotation=55,labelsize=8)
    save(fig,16,"initialization-symmetry",[22],22,"三種初值使用同一 XOR 成本。上排並列每步成本與 hidden 權重差，下排完整呈現首步九個梯度。","initialization-ten-update-trajectories",TRAINING)

    fig,ax=plt.subplots(1,3,figsize=(13.7,4.5),layout="constrained");d=I(23);o=O(23);cs=d["candidates"];names=list(dict.fromkeys((r["name"],r["seed"]) for r in cs))
    for j,key in enumerate(names):
        rows=[r for r in cs if (r["name"],r["seed"])==key];ep=[r["epoch"] for r in rows]
        ax[0].plot(ep,[r["train_loss"] for r in rows],"o--",color=COLORS[j],label=f"{key[0]} train")
        ax[0].plot(ep,[r["validation_loss"] for r in rows],"o-",color=COLORS[j],label=f"{key[0]} validation")
    ax[0].set(title="Training and validation by epoch",xlabel="Epoch",ylabel="Loss",xticks=sorted(set(r["epoch"] for r in cs)));ax[0].legend(fontsize=8)
    cols=[COLORS[1] if i==o["selected_index"] else COLORS[0] for i in range(len(cs))]
    ax[1].bar(range(len(cs)),[r["validation_loss"] for r in cs],color=cols);ax[1].set(title="Selection uses validation / epoch / seed",xlabel="Candidate index",ylabel="Validation loss",xticks=range(len(cs)))
    ax[2].bar(range(len(cs)),[r["test_accuracy"] for r in cs],color=cols);ax[2].set(title="Test accuracy after selection",xlabel="Candidate index",ylabel="Accuracy",ylim=(0,1),xticks=range(len(cs)))
    save(fig,17,"validation-selection",[23],23,"橘色是依 validation loss、epoch、seed 選中的候選。右圖在選定之後報告 test，完整候選資料在前表。","six-candidate-checkpoints",TRAINING)

    tr=O(24)["transforms"];fig,axes=plt.subplots(1,len(tr),figsize=(3.2*len(tr),3.9),layout="constrained")
    for ax,r in zip(np.atleast_1d(axes),tr):
        heat(ax,r["image"],f"dy={r['dy']}, dx={r['dx']}\nink={r['ink_count']}",0,1)
        py,px=I(24)["probe_pixel"];ax.add_patch(Rectangle((px-.5,py-.5),1,1,fill=False,lw=2.4,edgecolor=COLORS[1]));ax.set_xlabel("Column");ax.set_ylabel("Row");ax.set_aspect("equal")
    save(fig,18,"translation-pixels",[24],24,"每張平移圖保留全部像素；橘框標出同一 probe 座標，圖上標示各圖的墨跡總數。","translation-augmentation-complete-pixels",TRAINING)

    d=I(25);o=O(25);allpoints=np.concatenate([arr([r["theta"] for r in run["trace"]]) for run in o["runs"]]);m=max(3.5,min(8,np.max(abs(allpoints))*1.15))
    fig,ax=plt.subplots(1,2,figsize=(12.1,5.1),layout="constrained");u=np.linspace(-m,m,250);xx,yy=np.meshgrid(u,u);zz=(np.tanh(yy*np.tanh(xx*d["input"]))-d["target"])**2
    im=ax[0].contourf(xx,yy,zz,levels=25,cmap="Blues");fig.colorbar(im,ax=ax[0],label="Squared error",shrink=.8)
    for j,run in enumerate(o["runs"]):
        pts=arr([r["theta"] for r in run["trace"]]);ax[0].plot(pts[:,0],pts[:,1],".-",ms=3,color=COLORS[j],label=str(run["start"]))
        ax[1].plot([r["step"] for r in run["trace"]],[r["loss"] for r in run["trace"]],color=COLORS[j],label=str(run["start"]))
    zc=arr([r["theta"] for r in o["zero_loss_curve"]]);ax[0].scatter(zc[:,0],zc[:,1],c="#ffd54a",marker="*",s=85,edgecolor="#333",zorder=4,label="zero-loss points")
    ax[0].set(title="Two-weight tanh surface",xlabel="w0",ylabel="w1",xlim=(-m,m),ylim=(-m,m));ax[0].legend(loc="upper left",fontsize=8)
    ax[1].set(title="Complete GD traces from each start",xlabel="Update",ylabel="Squared error");ax[1].legend(title="Initial [w0,w1]",fontsize=8)
    save(fig,19,"lecun-loss-surface",[25],25,"LeCun 的兩權重 tanh 例逐點計算成本與梯度。左圖畫實際保存軌跡及零成本點，右圖列全部更新成本。","lecun-two-weight-surface",TRAINING)

    points=o["points"];fig,axes=plt.subplots(len(points),3,figsize=(11.5,2.05*len(points)),layout="constrained",squeeze=False)
    lim=max(np.max(abs(arr(r[k]))) for r in points for k in ["hessian","gauss_newton","residual_hessian_term"])
    for i,r in enumerate(points):
        for j,key in enumerate(["gauss_newton","residual_hessian_term","hessian"]):
            title=["Gauss–Newton","Residual term","Exact Hessian"][j] if i==0 else ""
            heat(axes[i,j],r[key],title,cmap="RdBu_r",vmin=-lim,vmax=lim)
            if j==0:axes[i,j].set_ylabel(f"theta={r['theta']}\nrow")
    fig.suptitle("Exact Hessian = Gauss–Newton + residual term",fontsize=14)
    save(fig,20,"lecun-hessian-decomposition",[25],25,"五個指定位置的二階矩陣完整並排，三欄及各列採同一對稱色階。精確 Hessian 包含 Gauss–Newton 與殘差項。","lecun-hessian-decomposition",TRAINING)

    fig,ax=plt.subplots(1,2,figsize=(10.9,4.5),layout="constrained");o=O(26)
    heat(ax[0],[r["forward"]["output"] for r in o["permuted_states"]],"Outputs after hidden-unit permutations",0,1,rowlabels=[str(r["permutation"]) for r in o["permuted_states"]],collabels=["00","01","10","11"])
    rows=o["parameter_line"];ax[1].plot([r["alpha"] for r in rows],[r["forward"]["loss"] for r in rows],"o-",color=COLORS[0]);ax[1].set(title="Linear interpolation between equal functions",xlabel="alpha",ylabel="MSE")
    save(fig,21,"hidden-permutation",[26],26,"交換 hidden 單元及相應輸出權重，兩端的四筆輸出相同；中間每個插值參數都重新計算其成本。","hidden-permutation-and-loss-path",TRAINING)

    fig,ax=plt.subplots(1,2,figsize=(11.8,4.9),layout="constrained");d=I(27);o=O(27);x=arr(o["features"]);contrib=x*arr(d["weights"]);labels=["".join(str(int(v)) for v in row) for row in x]
    heat(ax[0],x,"All binary feature combinations",0,1,rowlabels=labels,collabels=d["feature_names"])
    pos=np.zeros(len(x));neg=np.zeros(len(x))
    allc=np.c_[contrib,np.full(len(x),d["bias"])]
    for j in range(allc.shape[1]):
        vals=allc[:,j];base=np.where(vals>=0,pos,neg);ax[1].bar(labels,vals,bottom=base,color=COLORS[j],label=(d["feature_names"]+["bias"])[j]);pos+=np.maximum(vals,0);neg+=np.minimum(vals,0)
    ax[1].plot(labels,o["outputs"],"ko",ms=5,label="total");ax[1].axhline(0,color="#555",lw=.8);ax[1].set(title="Shared linear parameters across 8 configurations",xlabel="Binary features",ylabel="Contribution");ax[1].legend(fontsize=8);ax[1].tick_params(axis="x",rotation=40)
    save(fig,22,"distributed-binary-features",[27],27,"八個組合共用三個 feature 權重與 bias。右圖分開累加正、負貢獻，黑點是實際輸出總和。","distributed-feature-eight-worlds",TRAINING)

    (output_dir/"figure-manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    return manifest

if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument("--results",type=Path,required=True);ap.add_argument("--output",type=Path,required=True);a=ap.parse_args()
    result=json.loads(a.results.read_text(encoding="utf8"));items=build(result,a.output);print(json.dumps({"figures":len(items),"output":str(a.output)}))
