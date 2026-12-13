"""Tables and figures for the fully specified Spring2015 introduction."""
from pathlib import Path
from html import escape
import json,re,math,csv
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Patch
from matplotlib.lines import Line2D
from IPython.display import display,HTML,Image,Markdown
import intro_core as C

ROOT=Path(__file__).resolve().parents[3]
LAB=Path(__file__).resolve().parent
BLUE="#2463a0";ORANGE="#e0843b";GREEN="#348f7c";GRAY="#9aabb9";RED="#b74649"
COLORS=[BLUE,ORANGE,GREEN,RED,"#7b5da8","#8b704a"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.titlesize":13,
 "axes.labelsize":11,"legend.fontsize":9,"figure.dpi":130,"savefig.dpi":150,
 "axes.spines.top":False,"axes.spines.right":False})

def read(path):return json.loads(Path(path).read_text(encoding="utf-8"))
def write_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(C.jsonable(data),ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def flatten(value,path=""):
    if isinstance(value,dict):
        for key,item in value.items():yield from flatten(item,(path+"."+str(key)).lstrip("."))
    elif isinstance(value,(list,tuple,np.ndarray)):
        for i,item in enumerate(value):yield from flatten(item,path+f"[{i}]")
    else:
        v=C.jsonable(value)
        yield {"path":path,"type":type(v).__name__,"value":v}

def scalar(value):return not isinstance(value,(dict,list,tuple,np.ndarray))
def table_name(path):return re.sub(r"[^A-Za-z0-9_-]+","__",path).strip("_")

def tables(value,path):
    if isinstance(value,dict):
        rows=[{"field":str(k),"value":C.jsonable(v)} for k,v in value.items() if scalar(v)]
        if rows:yield path,pd.DataFrame(rows)
        for k,v in value.items():
            if not scalar(v):yield from tables(v,path+"."+str(k))
    elif isinstance(value,(list,tuple,np.ndarray)):
        value=C.jsonable(value)
        if not value:return
        if all(scalar(x) for x in value):
            yield path,pd.DataFrame({"index":range(len(value)),"value":value})
        elif all(isinstance(x,dict) for x in value):
            keys=list(dict.fromkeys(k for row in value for k,v in row.items() if scalar(v)))
            if keys:yield path,pd.DataFrame([{"index":i,**{k:row.get(k) for k in keys}} for i,row in enumerate(value)])
            for i,row in enumerate(value):
                for k,v in row.items():
                    if not scalar(v):yield from tables(v,path+f"[{i}]."+k)
        elif all(isinstance(x,list) and all(scalar(y) for y in x) for x in value) and len({len(x) for x in value})==1:
            df=pd.DataFrame(value,columns=[f"column_{i}" for i in range(len(value[0]))]);df.insert(0,"row",range(len(df)))
            yield path,df
        else:
            for i,v in enumerate(value):yield from tables(v,path+f"[{i}]")

def save_table(out,name,df):
    out=Path(out);(out/"csv").mkdir(parents=True,exist_ok=True)
    path=out/"csv"/(table_name(name)+".csv");df.to_csv(path,index=False,float_format="%.17g",encoding="utf-8")
    return path

def show(df,title=None):
    if title:display(Markdown("**"+str(title)+"**"))
    html=df.to_html(index=False,border=0,float_format=lambda x:format(x,".9g"),escape=True)
    html='<div style="max-width:100%;overflow-x:auto">'+html+"</div>"
    if len(df)>35:html=f"<details><summary>完整表格（{len(df)}列）</summary>"+html+"</details>"
    display(HTML(html))

def prepare(data,result,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    write_json(out/"input-data.json",data);write_json(out/"run-results.json",result)
    inventory=[]
    for key,group in result["groups"].items():
        all_values=pd.DataFrame(list(flatten(group)))
        p=save_table(out,key+"__all_values",all_values)
        inventory.append({"group":key,"file":p.relative_to(out).as_posix(),"rows":len(all_values),"kind":"all scalar values"})
        for name,df in tables({"inputs":group["inputs"],"outputs":group["outputs"]},key):
            p=save_table(out,name,df);inventory.append({"group":key,"file":p.relative_to(out).as_posix(),"rows":len(df),"columns":list(df.columns),"kind":"displayed table"})
    write_json(out/"table-manifest.json",inventory)
    return inventory

def show_group(result,key,out):
    g=result["groups"][key]
    for area,label in [("inputs","輸入"),("outputs","計算結果")]:
        display(Markdown("### "+label))
        for name,df in tables(g[area],key+"."+area):
            show(df,name.removeprefix(key+"."))
    p=Path(out)/"csv"/(key+"__all_values.csv")
    print("全部欄位：",p.relative_to(ROOT).as_posix())

def show_figures(manifest,numbers):
    for f in manifest:
        if f["number"] in numbers:
            display(Image(filename=str(ROOT/f["path"])))
            display(Markdown(f["caption"]))

def array(x):return np.asarray(x,dtype=float)
def heat(ax,values,title,xlabels=None,ylabels=None,vmin=0,vmax=1,cmap="Blues",digits=".3g"):
    a=array(values);im=ax.imshow(a,cmap=cmap,vmin=vmin,vmax=vmax,aspect="auto")
    ax.set_title(title)
    if xlabels is not None:ax.set_xticks(range(a.shape[1]),xlabels)
    if ylabels is not None:ax.set_yticks(range(a.shape[0]),ylabels)
    if a.size<=60:
        middle=(vmin+vmax)/2
        for i in range(a.shape[0]):
            for j in range(a.shape[1]):
                red,green,blue,_=im.cmap(im.norm(a[i,j]))
                light=.2126*red+.7152*green+.0722*blue
                ax.text(j,i,format(a[i,j],digits),ha="center",va="center",color="white" if light<.52 else "#173142")
    return im

def save_fig(fig,out,number,slug,groups,caption,manifest):
    folder=Path(out)/"figures";folder.mkdir(parents=True,exist_ok=True)
    path=folder/f"{number:02d}-{slug}.png"
    fig.tight_layout();fig.savefig(path,bbox_inches="tight");plt.close(fig)
    from PIL import Image as PILImage
    with PILImage.open(path) as im:w,h=im.size
    manifest.append({"number":number,"file":path.name,"path":path.relative_to(ROOT).as_posix(),"width":w,"height":h,"groups":groups,"caption":caption})

def extra_data(out,name,columns):
    return save_table(out,"figure_data__"+name,pd.DataFrame(columns))

def _figures_01_08(G,out,M):
    q=G["02_regression_candidates"];a=q["inputs"];r=q["outputs"]
    s=G["03_least_squares"];sa=s["inputs"];sr=s["outputs"]
    fig,ax=plt.subplots(1,3,figsize=(15,4.3))
    x=np.linspace(min(a["x"]),max(a["x"]),201)
    for i,f in enumerate(a["functions"]):ax[0].plot(x,np.polynomial.polynomial.polyval(x,f["coefficients"]),color=COLORS[i%len(COLORS)],label=f["name"])
    ax[0].scatter(a["x"],a["y"],color="black",zorder=4,label="Observed y");ax[0].set(xlabel="x",ylabel="Prediction",title="Three candidate functions");ax[0].legend()
    ax[1].bar(range(len(r["models"])),[m["mse"] for m in r["models"]],color=[GREEN if i==r["selected_index"] else BLUE for i in range(len(r["models"]))]);ax[1].set_xticks(range(len(r["models"])),[m["name"] for m in r["models"]]);ax[1].set(ylabel="Mean squared error",title="Choose the smallest training MSE")
    for i,m in enumerate(r["models"]):ax[1].annotate(f"{m['mse']:.5g}",(i,m["mse"]),xytext=(0,4),textcoords="offset points",ha="center",va="bottom")
    ax[1].margins(y=.14)
    for i,(name,theta) in enumerate([("Initial",sa["theta"]),("One update",sr["updated_theta"]),("Least squares",sr["least_squares_theta"])]):ax[2].plot(x,np.polynomial.polynomial.polyval(x,theta),color=COLORS[i],label=name)
    ax[2].scatter(sa["x"],sa["y"],color="black",zorder=4);ax[2].set(xlabel="x",ylabel="Prediction",title="Gradient update and exact fit");ax[2].legend()
    save_fig(fig,out,1,"regression-candidates",["02_regression_candidates","03_least_squares"],"同一份輸入，先比較三個候選函數，再對照一次梯度更新與最小平方法的解。",M)

    q=G["04_model_selection"];a=q["inputs"];r=q["outputs"];models=r["models"]
    fig,ax=plt.subplots(1,2,figsize=(12,4.5));xx=np.linspace(min(a["train_x"]),max(a["train_x"]),401)
    for i,m in enumerate(models):ax[0].plot(xx,np.polynomial.polynomial.polyval(xx,m["coefficients"]),label=f"Degree {m['degree']}",color=COLORS[i])
    for split,marker,col in [("train","o","black"),("valid","s",ORANGE),("test","x",GREEN)]:ax[0].scatter(a[split+"_x"],a[split+"_y"],marker=marker,color=col,label=split,zorder=4)
    ax[0].set(xlabel="x",ylabel="Prediction",title="Fit on train; choose on validation");ax[0].legend(ncol=2)
    pos=np.arange(len(models))
    for j,split in enumerate(["train","valid","test"]):
        values=[m[split+"_mse"] for m in models]
        ax[1].bar(pos+(j-1)*.24,values,width=.24,label=split,color=COLORS[j])
        for i,value in enumerate(values):ax[1].annotate(f"{value:.3g}",(pos[i]+(j-1)*.24,value),xytext=(0,4),textcoords="offset points",ha="center",va="bottom",fontsize=8,rotation=90)
    ax[1].margins(y=.22)
    ax[1].set_xticks(pos,[str(m["degree"]) for m in models]);ax[1].set(xlabel="Polynomial degree",ylabel="MSE",title=f"Selected degree: {r['selected_degree']}");ax[1].legend()
    save_fig(fig,out,2,"validation-selection",["04_model_selection"],"每條曲線只用訓練資料擬合，再按驗證誤差選模型；右圖同時保留三份資料的誤差。",M)

    q=G["05_sigmoid_neuron"];a=q["inputs"];r=q["outputs"]
    fig,ax=plt.subplots(1,2,figsize=(11,4.2))
    values=list(r["weighted_terms"])+[a["b"]];ax[0].bar(range(len(values)),values,color=[BLUE]*len(r["weighted_terms"])+[ORANGE]);ax[0].axhline(0,color="black",lw=.7)
    ax[0].set_xticks(range(len(values)),[f"w{i} x{i}" for i in range(len(r["weighted_terms"]))]+["bias"]);ax[0].set(ylabel="Score contribution",title=f"Total score z = {r['preactivation']:.6g}")
    z=np.linspace(-6,6,401);ax[1].plot(z,C.sigmoid(z),color=BLUE);ax[1].scatter([r["preactivation"]],[r["probability"]],color=ORANGE,s=70,zorder=4);ax[1].set(xlabel="z",ylabel="sigmoid(z)",ylim=(-.03,1.03),title=f"P(class 1) = {r['probability']:.6g}")
    save_fig(fig,out,3,"single-neuron",["05_sigmoid_neuron"],"左圖逐項加總特徵與偏置，右圖把這筆輸入的分數放回sigmoid曲線。",M)

    q=G["06_xor"];a=q["inputs"];r=q["outputs"];X=array(a["X"]);h=array(r["activations"][1]);p=array(r["probability"]).ravel()
    fig,ax=plt.subplots(1,3,figsize=(13.5,4.2))
    for j,coords in enumerate([X,h]):
        ax[j].scatter(coords[:,0],coords[:,1],c=a["y"],cmap="coolwarm",vmin=0,vmax=1,s=90,edgecolors="black")
        positions={}
        for i,point in enumerate(coords):positions.setdefault(tuple(point),[]).append(str(i))
        for point,labels in positions.items():ax[j].annotate(",".join(labels),point,xytext=(6,5),textcoords="offset points")
        ax[j].set(xlabel="x0" if j==0 else "hidden 0",ylabel="x1" if j==0 else "hidden 1",title="Original coordinates" if j==0 else "Two nonlinear hidden features",xlim=(-.12,1.18),ylim=(-.12,1.18))
    heat(ax[2],np.column_stack([a["y"],p]),"Target and output",["Target","P(class 1)"],[str(i) for i in range(len(X))],digits=".6g")
    save_fig(fig,out,4,"xor-hidden-coordinates",["06_xor"],"四筆XOR輸入經過兩個隱藏單元後，轉成新的座標；最右邊列出每筆的目標與實際輸出。",M)

    q=G["08_backprop"];r=q["outputs"];names=[];values=[]
    for j,(W,b) in enumerate(zip(r["gradient_weights"],r["gradient_biases"])):
        for ix in np.ndindex(array(W).shape):names.append(f"W{j}{ix}");values.append(array(W)[ix])
        for ix in np.ndindex(array(b).shape):names.append(f"b{j}{ix}");values.append(array(b)[ix])
    fig,ax=plt.subplots(1,2,figsize=(12,5.0));pos=np.arange(len(names))
    ax[0].barh(pos,values,color=[BLUE if v>=0 else ORANGE for v in values]);ax[0].set_yticks(pos,names);ax[0].invert_yaxis();ax[0].axvline(0,color="black",lw=.7);ax[0].set(xlabel="Mean BCE gradient",title="Every parameter receives a gradient")
    ax[1].bar(["Before","After one update"],[r["loss"],r["updated"]["loss"]],color=[GRAY,GREEN]);ax[1].set(ylabel="Mean BCE",title=f"Learning rate = {q['inputs']['eta']:g}")
    for i,v in enumerate([r["loss"],r["updated"]["loss"]]):ax[1].text(i,v,f"{v:.8g}",ha="center",va="bottom")
    save_fig(fig,out,5,"all-backprop-gradients",["08_backprop"],"逐一列出九個參數的平均BCE梯度，再用同一個學習率更新；右圖保留更新前後的實際損失。",M)

    q=G["09_parameter_counts"];r=q["outputs"];rows=r["rows"];pairs=r["matched_pairs"]
    fig,ax=plt.subplots(1,2,figsize=(13,4.8))
    for j,kind in enumerate(dict.fromkeys(v["kind"] for v in rows)):
        rr=[v for v in rows if v["kind"]==kind]
        ax[0].plot([v["sizes"][1] for v in rr],[v["total"] for v in rr],marker="o",color=COLORS[j],label=kind)
    ax[0].set(xlabel="Hidden width",ylabel="Parameters including biases",yscale="log",xscale="log",title="Count every layer");ax[0].legend()
    labels=["-".join(map(str,p["sizes"])) for p in pairs];ax[1].bar(range(len(pairs)),[p["parameters"] for p in pairs],color=[BLUE,ORANGE,BLUE,ORANGE])
    ax[1].set_xticks(range(len(pairs)),labels,rotation=22,ha="right");ax[1].set(ylabel="Parameters",title="Pairs with the same parameter count")
    for i,p in enumerate(pairs):ax[1].text(i,p["parameters"],str(p["parameters"]),ha="center",va="bottom")
    save_fig(fig,out,6,"parameter-counts",["09_parameter_counts"],"把每層權重與偏置都算進去，才能比較深度與寬度；右圖是實訓採用的141與477參數配對。",M)

    q=G["10_sigmoid_step"];a=q["inputs"];r=q["outputs"];xx=np.linspace(0,1,1001)
    fig,ax=plt.subplots(1,2,figsize=(12,4.2));cols={"x":xx}
    for i,row in enumerate(r["rows"]):
        yy=C.sigmoid(row["weight"]*(xx-a["center"]));cols[f"weight_{row['weight']}"]=yy
        ax[0].plot(xx,yy,label=f"w={row['weight']:g}",color=COLORS[i%len(COLORS)])
        ax[0].scatter(a["x"],row["output"],s=14,color=COLORS[i%len(COLORS)])
    ax[0].axvline(a["center"],color=GRAY,lw=.8);ax[0].set(xlabel="x",ylabel="Output",ylim=(-.03,1.03),title=f"Transition at x={a['center']:g}");ax[0].legend()
    ax[1].loglog([v["weight"] for v in r["rows"]],[v["ten_to_ninety_width"] for v in r["rows"]],"o-",color=BLUE);ax[1].set(xlabel="Weight",ylabel="Width from output .1 to .9",title="Larger weight, narrower transition")
    extra_data(out,"sigmoid_steps",cols)
    save_fig(fig,out,7,"sigmoid-steps",["10_sigmoid_step"],"固定轉折位置，改變權重，觀察sigmoid如何變陡；右邊直接計算輸出從0.1到0.9所跨的寬度。",M)

    q=G["11_bump"];a=q["inputs"];xx=np.linspace(0,1,1001);r=C.bump(xx,a["left"],a["right"],a["weight"],a["height"])
    fig,ax=plt.subplots(1,2,figsize=(12,4.2))
    ax[0].plot(xx,r["left_sigmoid"],label="Left step",color=BLUE);ax[0].plot(xx,r["right_sigmoid"],label="Right step",color=ORANGE);ax[0].legend();ax[0].set(xlabel="x",ylabel="Sigmoid",title="Two shifted steps")
    ax[1].plot(xx,r["output"],color=GREEN);ax[1].scatter(a["x"],G["11_bump"]["outputs"]["output"],s=20,color="black");ax[1].set(xlabel="x",ylabel="Weighted difference",title=f"Bump height = {a['height']:g}")
    extra_data(out,"bump",{"x":xx,**r})
    save_fig(fig,out,8,"two-steps-one-bump",["11_bump"],"兩個位置不同的階梯相減，再乘上高度，便得到指定區間內的凸起；黑點是表格保存的輸入。",M)

def _figures_09_16(G,out,M):
    q=G["12_many_bumps"];a=q["inputs"];r=q["outputs"];xx=array(a["x"])
    fig,ax=plt.subplots(2,1,figsize=(10.5,7.0),sharex=True)
    ax[0].plot(xx,C.target_curve(xx),color="black",lw=2,label="Target from the historical JavaScript")
    for i,v in enumerate(r["approximations"]):
        ax[0].plot(xx,v["prediction"],color=COLORS[i],label=f"{v['bins']} intervals")
        ax[1].plot(xx,v["absolute_error"],color=COLORS[i],label=f"{v['bins']} intervals: MAE {v['mean_absolute_error']:.4g}")
    ax[0].set(ylabel="Output after final sigmoid",title="Approximate the target with logit-height bumps");ax[0].legend(loc="upper left")
    ax[1].set(xlabel="x",ylabel="Absolute error",title="Error on the saved input grid");ax[1].legend()
    save_fig(fig,out,9,"many-bumps",["12_many_bumps"],"每個區間先取中點目標值，再把它轉成logit高度；疊加凸起並經過輸出sigmoid後，逐點比較原函數與近似值。",M)

    q2=G["13_tower2d"];a2=q2["inputs"];q3=G["14_tower3d"];a3=q3["inputs"]
    axis=np.linspace(0,1,151);gx,gy=np.meshgrid(axis,axis);xy=np.column_stack([gx.ravel(),gy.ravel()])
    values=[C.tower(xy,a2["bounds"],a2["weight"],a2["height"],a2["bias"])["output"]]
    slices=[.1,.5,.9]
    for z in slices:
        X=np.column_stack([xy,np.full(len(xy),z)])
        values.append(C.tower(X,a3["bounds"],a3["weight"],a3["height"],a3["bias"])["output"])
    fig,axs=plt.subplots(2,2,figsize=(10,9))
    for i,(ax,v) in enumerate(zip(axs.ravel(),values)):
        im=ax.imshow(array(v).reshape(len(axis),len(axis)),origin="lower",extent=[0,1,0,1],vmin=0,vmax=1,cmap="Blues",interpolation="nearest",aspect="equal")
        bounds=a2["bounds"] if i==0 else a3["bounds"]
        ax.add_patch(Rectangle((bounds[0][0],bounds[1][0]),bounds[0][1]-bounds[0][0],bounds[1][1]-bounds[1][0],fill=False,color=ORANGE,ls="--",lw=1.3))
        ax.set(xlabel="x0",ylabel="x1",title="2D tower" if i==0 else f"3D tower at x2={slices[i-1]:g}")
        fig.colorbar(im,ax=ax,fraction=.046,pad=.04,label="Output")
    extra_data(out,"tower_grid",{"x0":xy[:,0],"x1":xy[:,1],"tower2d":values[0],**{f"tower3d_at_{z}":v for z,v in zip(slices,values[1:])}})
    save_fig(fig,out,10,"two-and-three-dimensional-towers",["13_tower2d","14_tower3d"],"左上是二維塔，其餘三格是在不同第三座標下切開三維塔；橘框標出前兩個座標允許的區間，每格使用相同色階。",M)

    q=G["15_relu_quadratic"];a=q["inputs"];r=q["outputs"];xx=array(a["x"])
    fig,ax=plt.subplots(1,2,figsize=(12,4.6));ax[0].plot(xx,xx*xx,color="black",lw=2,label="x squared")
    for i,v in enumerate(r["approximations"]):
        ax[0].plot(xx,v["prediction"],label=f"{v['n']} intervals",color=COLORS[i])
        ax[1].plot(xx,v["absolute_error"],color=COLORS[i],label=f"n={v['n']}: bound {v['exact_max_error']:.6g}")
        ax[1].axhline(v["exact_max_error"],color=COLORS[i],ls="--",lw=.9)
    ax[0].set(xlabel="x",ylabel="Prediction",title="ReLU units join straight line pieces");ax[0].legend()
    ax[1].set(xlabel="x",ylabel="Absolute error",title="Exact maximum: 1 / (4 n squared)");ax[1].legend(loc="upper center",bbox_to_anchor=(.5,-.18),ncol=2)
    save_fig(fig,out,11,"relu-quadratic",["15_relu_quadratic"],"用ReLU拼出平方函數的分段線性內插。每段中央的誤差最大，圖中虛線就是完整區間上的精確最大誤差。",M)

    q=G["16_triangle_composition"];rows=q["outputs"]["rows"];xx=np.linspace(0,1,4097)
    fig,axs=plt.subplots(3,2,figsize=(13,10));cols={"x":xx}
    for ax,row in zip(axs.ravel(),rows):
        y=xx.copy()
        for _ in range(row["depth"]):y=C.triangle(y)
        cols[f"depth_{row['depth']}"]=y;ax.plot(xx,y,color=BLUE,lw=1.1)
        ax.set(xlabel="x",ylabel="Composed output",ylim=(-.03,1.03),title=f"Depth {row['depth']}: {row['number_of_linear_regions_on_open_interval']} linear regions")
    ax=axs.ravel()[-1];depth=[r["depth"] for r in rows]
    ax.plot(depth,[r["dense_parameters"] for r in rows],"o-",color=ORANGE,label="Dense compositional parameters")
    ax.plot(depth,[r["one_hidden_layer_unit_lower_bound"] for r in rows],"s-",color=GREEN,label="Single hidden layer: unit lower bound")
    ax.set(xlabel="Composition depth",ylabel="Count",yscale="log",title="Two different resource counts");ax.legend(loc="upper left",fontsize=8)
    extra_data(out,"triangle_dense",cols)
    save_fig(fig,out,12,"triangle-composition",["16_triangle_composition"],"把同一個三角形函數反覆套進去，每加一層便把線性區域數加倍；右下分別標出多層參數數與單隱藏層單元下界。",M)

    q=G["17_deep_derivative"];rows=q["outputs"]["rows"];fig,ax=plt.subplots(1,2,figsize=(12,4.5))
    for i,w in enumerate(dict.fromkeys(r["weight"] for r in rows)):
        rr=[r for r in rows if r["weight"]==w]
        ax[0].plot([r["depth"] for r in rr],[r["input_derivative"] for r in rr],"o-",color=COLORS[i],label=f"w={w:g}; local derivative={w/4:g}")
        v=max(rr,key=lambda x:x["depth"]);ax[1].plot(range(len(v["activations"])),v["activations"],marker=["o","s","x"][i%3],ls=["-","--",":"][i%3],color=COLORS[i],label=f"w={w:g}")
    ax[0].axhline(1,color=GRAY,lw=.8);ax[0].set(xlabel="Depth",ylabel="Derivative of output w.r.t. input",yscale="log",title="The product can shrink, stay, or grow");ax[0].legend(fontsize=8)
    ax[1].set(xlabel="Layer (0 = input)",ylabel="Activation",ylim=(.4,.6),title="All forward activations stay at 0.5");ax[1].legend()
    save_fig(fig,out,13,"gradient-products",["17_deep_derivative"],"這三組網路的前向輸出全停在0.5，反向導數的變化由各層局部導數相乘決定。",M)

    q=G["18_softmax"];r=q["outputs"];pos=np.arange(len(q["inputs"]["logits"]));tr=G["24_threshold_metrics"]["outputs"]["rows"]
    fig,axs=plt.subplots(1,3,figsize=(15,4.6));width=.8/len(r["temperatures"])
    for i,v in enumerate(r["temperatures"]):axs[0].bar(pos+(i-(len(r["temperatures"])-1)/2)*width,v["probability"],width=width,color=COLORS[i],label=f"T={v['temperature']:g}")
    axs[0].set_xticks(pos,[str(i) for i in pos]);axs[0].set(xlabel="Class index",ylabel="Probability",ylim=(0,1),title="Softmax temperature");axs[0].legend()
    axs[1].plot([v["threshold"] for v in tr],[v["total_cost"] for v in tr],"o-",color=RED);axs[1].set(xlabel="Decision threshold",ylabel="Total specified error cost",title="Choose a threshold for its cost")
    mat=array([[v["tp"],v["fp"],v["tn"],v["fn"]] for v in tr]);heat(axs[2],mat,"Counts at each threshold",["TP","FP","TN","FN"],[str(v["threshold"]) for v in tr],vmax=max(1,mat.max()),digits=".0f")
    save_fig(fig,out,14,"probabilities-and-decision-thresholds",["18_softmax","24_threshold_metrics"],"左圖保留三類softmax的溫度實驗；右邊使用另一份二元分類資料，逐個門檻計算混淆矩陣與指定錯誤成本。",M)

    q=G["19_pca"];a=q["inputs"];r=q["outputs"];X=array(a["X"]);rec=array(r["reconstruction"]);mu=array(r["mean"]);vectors=array(r["eigenvectors"])
    fig,ax=plt.subplots(1,2,figsize=(12,5));ax[0].scatter(X[:,0],X[:,1],color=BLUE,label="Original");ax[0].scatter(rec[:,0],rec[:,1],color=ORANGE,marker="x",s=70,label="1D reconstruction")
    for i,(x,y) in enumerate(zip(X,rec)):ax[0].plot([x[0],y[0]],[x[1],y[1]],color=GRAY,lw=.8);ax[0].annotate(str(i),x,xytext=(5,4),textcoords="offset points")
    for j in range(2):
        v=vectors[:,j]*np.sqrt(r["eigenvalues"][j]);ax[0].arrow(mu[0],mu[1],v[0],v[1],color=GREEN if j==0 else RED,width=.015,length_includes_head=True,head_width=.13)
    ax[0].scatter([mu[0]],[mu[1]],color="black",marker="+",s=100,label="Mean");ax[0].set(xlabel="Feature 0",ylabel="Feature 1",title="Project to the first principal direction",aspect="equal");ax[0].legend(loc="upper left")
    ax[1].bar(range(len(X)),r["squared_error_per_point"],color=ORANGE);ax[1].set(xlabel="Point index",ylabel="Squared L2 reconstruction error",title=f"Mean error = {r['mean_squared_l2_error']:.6g}")
    save_fig(fig,out,15,"pca-projection",["19_pca"],"先扣掉平均值，再投影到最大特徵值的方向；綠、紅箭頭依序是第一、第二主成分，長度為各自特徵值的平方根。線段連起原點與重建點，右圖逐筆計算這段距離的平方。",M)

    q=G["20_kmeans"];a=q["inputs"];X=array(a["X"]);rows=q["outputs"]["trace"];fig,axs=plt.subplots(1,len(rows),figsize=(5*len(rows),4.8),squeeze=False)
    for ax,row in zip(axs.ravel(),rows):
        old=array(row["centers_before"]);new=array(row["centers_after"]);labels=np.asarray(row["assignment"])
        for i in range(len(old)):
            points=X[labels==i];ax.scatter(points[:,0],points[:,1],color=COLORS[i],label=f"Cluster {i}")
            ax.scatter(old[i,0],old[i,1],color=COLORS[i],marker="x",s=100);ax.scatter(new[i,0],new[i,1],color=COLORS[i],marker="*",s=180,edgecolors="black")
            ax.annotate("",xy=new[i],xytext=old[i],arrowprops={"arrowstyle":"->","color":COLORS[i],"lw":1.2})
        ax.set(xlabel="Feature 0",ylabel="Feature 1",aspect="equal",title=f"Round {row['step']+1}: SSE {row['sse_before']:.4g} to {row['sse_after_fixed_assignment']:.4g}")
        ax.plot([],[],color="black",marker="x",ls="None",label="Old center");ax.plot([],[],color="black",marker="*",ls="None",label="New center");ax.legend(fontsize=8,loc="upper left")
    save_fig(fig,out,16,"kmeans-complete-rounds",["20_kmeans"],"每輪先按舊中心分群，再把中心移到同群資料的平均；箭頭與星號顯示移動，標題比較固定該輪分群時的平方距離和。",M)

def draw_checkerboard_boundaries(ax,domain=(-1.,1.)):
    lo,hi=domain;xs=np.linspace(lo,hi,401)
    for k in range(-8,9):
        c=.25+.5*k
        for ys in [c-xs,xs-c]:
            yy=np.where((ys>=lo)&(ys<=hi),ys,np.nan)
            ax.plot(xs,yy,color="#60717e",lw=.55,alpha=.65)
    ax.set_xlim(lo,hi);ax.set_ylim(lo,hi)

def _figures_17_24(G,out,M):
    q=G["21_autoencoder"];a=q["inputs"];r=q["outputs"];X=array(a["X"])
    fig,axs=plt.subplots(1,3,figsize=(15,4.8))
    for ax,key,title in zip(axs[:2],["reconstruction","updated_reconstruction"],["Before update","After update"]):
        rec=array(r[key]);ax.scatter(X[:,0],X[:,1],color=BLUE,label="Original");ax.scatter(rec[:,0],rec[:,1],color=ORANGE,marker="x",s=70,label="Reconstructed")
        for x,y in zip(X,rec):ax.plot([x[0],y[0]],[x[1],y[1]],color=GRAY,lw=.8)
        ax.set(xlabel="Feature 0",ylabel="Feature 1",title=title,aspect="equal",xlim=(-2.3,2.3),ylim=(-1.4,1.4));ax.legend(loc="upper left")
    losses=[r["loss"],r["updated_loss"]];axs[2].bar(["Before","After"],losses,color=[GRAY,GREEN])
    for i,v in enumerate(losses):axs[2].text(i,v,f"{v:.7g}",ha="center",va="bottom")
    axs[2].set(ylabel="Mean half squared L2 error",title="The shared weight receives both paths")
    save_fig(fig,out,17,"tied-autoencoder",["21_autoencoder"],"編碼器與解碼器共用同一個向量，梯度要把兩條路徑的貢獻相加；線段與右側損失顯示這次更新的重建變化。",M)

    q=G["22_bandit"];a=q["inputs"];r=q["outputs"];rr=G["23_returns"]["outputs"]["rows"];pos=np.arange(len(a["logits"]))
    fig,ax=plt.subplots(1,2,figsize=(12,4.8))
    ax[0].bar(pos-.18,r["probability_before"],width=.36,color=BLUE,label="Before");ax[0].bar(pos+.18,r["probability_after"],width=.36,color=ORANGE,label="After")
    ax[0].set_xticks(pos,[str(i) for i in pos]);ax[0].set(xlabel="Action index",ylabel="Action probability",ylim=(0,1),title=f"Sampled action {a['chosen_action']}; advantage {r['advantage']:.4g}");ax[0].legend()
    for i,v in enumerate(rr):ax[1].plot(range(len(v["returns"])),v["returns"],"o-",color=COLORS[i],label=f"gamma={v['gamma']:g}")
    ax[1].set_xticks(range(len(G["23_returns"]["inputs"]["rewards"])));ax[1].set(xlabel="Time index",ylabel="Discounted return",title="The same delayed reward, different discount");ax[1].legend()
    save_fig(fig,out,18,"sampled-policy-update-and-returns",["22_bandit","23_returns"],"左圖用一次已指定的行動與回饋做策略梯度上升；右圖把同一串延遲回饋按三個折扣係數完整算回各時間點。",M)

    q=G["25_ranking"];r=q["outputs"];rr=r["candidates"];seq=G["26_sequence"];sr=seq["outputs"];paths=sr["paths"]
    fig,axs=plt.subplots(1,2,figsize=(14,5.2));axs[0].barh(range(len(rr)),[v["score"] for v in rr],color=[GREEN if i==r["winner_index"] else BLUE for i in range(len(rr))])
    axs[0].set_yticks(range(len(rr)),[" > ".join(v["item_order"]) for v in rr]);axs[0].invert_yaxis();axs[0].set(xlabel="Whole-ranking score",title="All six permutations")
    axs[1].barh(range(len(paths)),[v["score"] for v in paths],color=[GREEN if i==sr["winner_index"] else ORANGE for i in range(len(paths))])
    axs[1].set_yticks(range(len(paths)),["-".join(seq["inputs"]["labels"][j] for j in v["path"]) for v in paths]);axs[1].invert_yaxis();axs[1].set(xlabel="Start + nodes + transitions + end",title="All eight complete label sequences")
    save_fig(fig,out,19,"ranking-and-sequence-enumeration",["25_ranking","26_sequence"],"把候選答案完整列出：三件物品有六種排序，三個位置各兩種標籤有八條路徑。綠色標出整體分數最高的答案。",M)

    q=G["27_segmentation"];r=q["outputs"];uq=G["28_structured_update"];ur=uq["outputs"]
    items=[("Independent pixels",r["independent_pixel_prediction"]),("Structured prediction",r["winner"]),("Before learning update",ur["before"]["winner"]),("After learning update",ur["after"]["winner"])]
    fig,axs=plt.subplots(1,4,figsize=(14,4.2))
    for ax,(title,labels) in zip(axs,items):
        heat(ax,array(labels).reshape(2,2),title,["Col 0","Col 1"],["Row 0","Row 1"],cmap="coolwarm",digits=".0f");ax.set_aspect("equal")
    save_fig(fig,out,20,"structured-segmentation",["27_segmentation","28_structured_update"],"左兩格比較逐像素選答案與加入鄰居項後的整體答案；右兩格使用另一組起始權重，展示一次結構化感知器更新前後。",M)

    q=G["29_hierarchy"];a=q["inputs"];r=q["outputs"];fig,axs=plt.subplots(1,3,figsize=(16.8,5.3),gridspec_kw={"width_ratios":[1.5,1.25,1]})
    coords={"root":(2,3),"animal":(1.25,2),"vehicle":(3.5,2),"farm":(.5,1),"pet":(2,1),"cow":(0,0),"sheep":(1,0),"cat":(2,0),"car":(3.5,0)}
    edges=set((u,v) for path in a["paths"] for u,v in zip(path[:-1],path[1:]))
    for u,v in sorted(edges):
        p=coords[u];q2=coords[v];axs[0].plot([p[0],q2[0]],[p[1],q2[1]],color=GRAY,lw=1.5,zorder=1)
    for name,point in coords.items():axs[0].text(*point,name,ha="center",va="center",bbox={"boxstyle":"round,pad=.35","fc":"white","ec":BLUE},zorder=2)
    axs[0].set(xlim=(-.5,4),ylim=(-.5,3.5),title="Loss counts edges between leaves");axs[0].axis("off")
    heat(axs[1],r["loss_matrix"],"Full loss matrix",a["labels"],a["labels"],vmax=max(max(row) for row in r["loss_matrix"]),digits=".0f")
    risk=r["expected_risk_by_prediction"];axs[2].bar(range(len(risk)),risk,color=[GREEN if i==r["minimum_risk_index"] else BLUE for i in range(len(risk))]);axs[2].set_xticks(range(len(risk)),a["labels"]);axs[2].set(ylabel="Expected tree-distance loss",title=f"MAP: {a['labels'][r['map_index']]}; min risk: {a['labels'][r['minimum_risk_index']]}")
    save_fig(fig,out,21,"hierarchical-loss",["29_hierarchy"],"依這棵樹逐邊數距離，得到完整損失矩陣；右圖把各種真實類別的損失按機率加權，選出期望損失最低的預測。",M)

    q=G["30_detection"];a=q["inputs"];r=q["outputs"];boxes=a["boxes"];gold=a["gold_box"]
    fig,axs=plt.subplots(2,3,figsize=(13.5,9));extent=array(boxes+[gold]);lo=extent.min()-.4;hi=extent.max()+.4
    for i,(ax,box) in enumerate(zip(axs.ravel(),boxes)):
        for b,color,ls,label in [(gold,BLUE,"--","Gold"),(box,GREEN if i==r["winner_index"] else ORANGE,"-","Candidate")]:
            ax.add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,color=color,ls=ls,lw=2,label=label))
        ax.set(xlim=(lo,hi),ylim=(lo,hi),aspect="equal",xlabel="x",ylabel="y",title=f"Box {i}: score={r['scores'][i]:.4g}; IoU={r['ious'][i]:.4g}")
    ax=axs.ravel()[-1];ax.bar(range(len(boxes)),r["scores"],color=[GREEN if i==r["winner_index"] else ORANGE for i in range(len(boxes))]);ax.set(xlabel="Candidate index",ylabel="Feature dot weight",title=f"Highest model score: box {r['winner_index']}")
    fig.legend(handles=[Line2D([],[],color=BLUE,ls="--",lw=2,label="Gold"),Line2D([],[],color=ORANGE,lw=2,label="Candidate"),Line2D([],[],color=GREEN,lw=2,label="Selected candidate")],loc="lower center",ncol=3,bbox_to_anchor=(.5,-.025))
    save_fig(fig,out,22,"detection-boxes",["30_detection"],"五個候選框都保留座標、特徵分數與IoU；虛線是真實框，綠色是模型按特徵分數選中的框。",M)

    a=G["31_le2012_tables"]["inputs"];fig,axs=plt.subplots(3,1,figsize=(14,10.2))
    for ax,key,title in zip(axs,["table1_top","table1_bottom","table2"],["Original Table 1: six-method accuracy (%)","Original Table 1: unsupervised-method accuracy (%)","Original Table 2: ImageNet top-1 accuracy (%)"]):
        t=a[key];names=list(t["rows"]);vals=[t["rows"][k] for k in names]
        labels=[s.replace("_","\n") for s in t["columns"]];heat(ax,vals,title,labels,[s.replace("_"," ") for s in names],vmin=0 if key=="table2" else 60,vmax=25 if key=="table2" else 85,digits=".3g")
        ax.tick_params(axis="x",labelsize=9)
    save_fig(fig,out,23,"le2012-original-tables",["31_le2012_tables"],"Le等人2012年論文第7頁的三組表格分開保留，共36個原始數值；不同組比較使用各自的原表設定。",M)

    q=G["32_checkerboard"];a=q["inputs"];r=q["outputs"];axis=np.linspace(-1,1,257);gx,gy=np.meshgrid(axis,axis);X=np.column_stack([gx.ravel(),gy.ravel()])
    prod=np.cos(2*np.pi*(X[:,0]+X[:,1]))*np.cos(2*np.pi*(X[:,0]-X[:,1]));lab=C.checkerboard_labels(X);boundary=np.abs(prod)<1e-12
    displayed=np.ma.array(lab.reshape(len(axis),len(axis)),mask=boundary.reshape(len(axis),len(axis)));cm=plt.get_cmap("coolwarm").copy();cm.set_bad("#dddddd")
    fig,ax=plt.subplots(figsize=(8,7));ax.imshow(displayed,origin="lower",extent=[-1,1,-1,1],cmap=cm,vmin=0,vmax=1,interpolation="nearest")
    draw_checkerboard_boundaries(ax);points=array(a["X"]);ax.scatter(points[:,0],points[:,1],c=r["labels"],cmap="coolwarm",vmin=0,vmax=1,edgecolors="black",s=85,zorder=5)
    for i,point in enumerate(points):ax.annotate(str(i),point,xytext=(6,5),textcoords="offset points",bbox={"fc":"white","ec":"none","alpha":.9,"pad":1},zorder=6)
    ax.set(xlabel="x0",ylabel="x1",aspect="equal",title="Explicit target: cos(2 pi (x0+x1)) cos(2 pi (x0-x1)) < 0")
    ax.legend(handles=[Patch(facecolor=cm(0.),label="Class 0"),Patch(facecolor=cm(1.),label="Class 1"),Patch(facecolor="#dddddd",label="Cosine-zero boundary")],loc="upper center",bbox_to_anchor=(.5,-.1),ncol=3)
    extra_data(out,"checkerboard_dense",{"x0":X[:,0],"x1":X[:,1],"cos_product_float64":prod,"saved_strict_negative_label":lab,"near_zero_boundary":boundary.astype(int)})
    save_fig(fig,out,24,"explicit-diamond-target",["32_checkerboard"],"這是講義明確指定的菱形分類函數，九個黑邊圓點對應逐項算例。灰線與灰格標出餘弦零線；稠密網格的原始float64乘積與嚴格小於零標籤完整存成CSV。",M)

def make_figures(result,out):
    M=[];G=result["groups"]
    _figures_01_08(G,out,M);_figures_09_16(G,out,M);_figures_17_24(G,out,M)
    write_json(Path(out)/"figure-manifest.json",M)
    return M
