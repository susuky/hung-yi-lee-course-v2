"""Read a selected saved training run and expose its full teaching tables."""
from pathlib import Path
import json,math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from IPython.display import display,Markdown
import notebook_tools as N
BLUE=N.BLUE;ORANGE=N.ORANGE;GREEN=N.GREEN;GRAY=N.GRAY;RED=N.RED;COLORS=N.COLORS
ROOT=N.ROOT;LAB=N.LAB

def arrays(path):
    with np.load(path) as data:return {k:data[k] for k in data.files}

def coordinates(layout):
    names=[]
    for item in layout:
        for ix in np.ndindex(tuple(item["shape"])):names.append(item["name"]+"["+",".join(map(str,ix))+"]")
    return names

def add_table(ctx,key,frame):
    ctx["tables"][key]=frame
    path=N.save_table(ctx["out"],key,frame)
    ctx["manifest"].append({"key":key,"file":path.relative_to(ctx["out"]).as_posix(),"rows":len(frame),"columns":list(frame.columns)})
    return frame

def get_model(ctx,architecture,n):
    return next(m for m in ctx["result"]["models"] if m["architecture"]==architecture and m["n_train"]==n)

def model_arrays(ctx,model,file):
    return arrays(ctx["run"]/model["directory"]/(file+".npz"))

def prepare_training(run,out):
    run=Path(run);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    result=N.read(run/"results.json");config=result["config"];data=arrays(run/"data.npz");batches=arrays(run/"batches.npz")
    ctx={"run":run,"out":out,"result":result,"config":config,"data":data,"batches":batches,"tables":{},"manifest":[]}
    N.write_json(out/"selected-run.json",{"training_dir":run.relative_to(ROOT).as_posix(),"config":config,"model_count":result["model_count"]})
    for key,frame in N.tables(config,"config"):add_table(ctx,key,frame)
    boundary_rows=[]
    for split in ["train_pool","valid","test","grid"]:
        X=data[split+"_X"];y=data[split+"_y"]
        product=np.cos(2*np.pi*(X[:,0]+X[:,1]))*np.cos(2*np.pi*(X[:,0]-X[:,1]));near=np.abs(product)<1e-12
        df=pd.DataFrame({"index":np.arange(len(X)),"x0":X[:,0],"x1":X[:,1],"label":y,"cos_product_float64":product,"near_cosine_zero":near.astype(int)})
        add_table(ctx,"data-"+split,df)
        boundary_rows.append({"split":split,"points":len(X),"near_cosine_zero_points":int(near.sum()),"near_zero_saved_class1":int(y[near].sum()),"criterion":"abs(float64 cosine product) < 1e-12"})
    add_table(ctx,"data-boundaries",pd.DataFrame(boundary_rows))
    for n in config["train_sizes"]:
        ix=batches[f"n{n}"][0];X=data["train_pool_X"][ix]
        add_table(ctx,f"first-batch-n{n}",pd.DataFrame({"batch_position":np.arange(len(ix)),"training_index":ix,"x0":X[:,0],"x1":X[:,1],"label":data["train_pool_y"][ix]}))
    summaries=[];all_metrics=[];checkpoints=[];norms=[];predictions=[];probes_all=[];files=[]
    for model in result["models"]:
        mid=model["id"];folder=run/model["directory"];tr=arrays(folder/"trace.npz");st=arrays(folder/"stages.npz");pr=arrays(folder/"probes.npz")
        record={"id":mid,"architecture":model["architecture"],"n_train":model["n_train"],"parameters":model["parameters"],"sizes":"-".join(map(str,model["sizes"])),"initial_seed":model["initial_seed"],"best_step":model["best_step"]}
        for split in ["train","valid","test","grid"]:
            for key,value in model["stages"]["best"]["metrics"][split].items():record["best_"+split+"_"+key]=value
        summaries.append(record)
        add_table(ctx,mid+"-parameter-layout",pd.DataFrame([{**x,"shape":" x ".join(map(str,x["shape"]))} for x in model["parameter_layout"]]))
        ix=batches[model["batch_key"]][0]
        parts=[tr["theta"][0][v["start"]:v["end"]].reshape(v["shape"]) for v in model["parameter_layout"]]
        forward=N.C.mlp_bce_gradient(data["train_pool_X"][ix],data["train_pool_y"][ix],parts[::2],parts[1::2],activation="relu")
        for key,frame in N.tables(forward,mid+"-first-batch-forward"):add_table(ctx,key,frame)
        names=coordinates(model["parameter_layout"]);b1=config["beta1"];b2=config["beta2"];mh=tr["moment"][1]/(1-b1);vh=tr["variance"][1]/(1-b2)
        first=pd.DataFrame({"index":range(len(names)),"parameter":names,"theta0":tr["theta"][0],"gradient1":tr["gradient"][0],"moment1":tr["moment"][1],"variance1":tr["variance"][1],"mhat1":mh,"vhat1":vh,"sqrt_vhat_plus_epsilon":np.sqrt(vh)+config["epsilon"],"delta1":tr["update"][0],"theta1":tr["theta"][1]})
        add_table(ctx,mid+"-first-update",first)
        param=pd.DataFrame({"index":range(len(names)),"parameter":names,"initial":tr["theta"][0],"best":tr["theta"][model["best_step"]],"last":tr["theta"][-1]})
        add_table(ctx,mid+"-stage-parameters",param)
        frame=pd.DataFrame({"id":mid,"step":np.arange(1,len(tr["gradient"])+1),"batch_bce":tr["batch_loss"],
          "gradient_l2":np.linalg.norm(tr["gradient"],axis=1),"moment_l2":np.linalg.norm(tr["moment"][1:],axis=1),
          "variance_l2":np.linalg.norm(tr["variance"][1:],axis=1),"update_l2":np.linalg.norm(tr["update"],axis=1),"theta_l2_after":np.linalg.norm(tr["theta"][1:],axis=1)})
        add_table(ctx,mid+"-update-norms",frame);norms.append(frame)
        checkpoint_rows=[]
        for item in model["history"]:
            row={"id":mid,"step":item["step"],"selected":item["step"]==model["best_step"]}
            for split in ["train","valid"]:
                for key,value in item[split].items():row[split+"_"+key]=value
            checkpoint_rows.append(row);checkpoints.append(row)
        add_table(ctx,mid+"-checkpoints",pd.DataFrame(checkpoint_rows))
        for stage in ["initial","best","last"]:
            for split in ["train","valid","test","grid"]:
                metrics=model["stages"][stage]["metrics"][split]
                all_metrics.append({"id":mid,"stage":stage,"step":model["stages"][stage]["step"],"split":split,**metrics})
                pref=stage+"__"+split+"__";X=data["train_pool_X"][:model["n_train"]] if split=="train" else data[split+"_X"];y=data["train_pool_y"][:model["n_train"]] if split=="train" else data[split+"_y"]
                pred=pd.DataFrame({"index":np.arange(len(y)),"x0":X[:,0],"x1":X[:,1],"target":y,"logit":st[pref+"logits"],"probability":st[pref+"probability"],"prediction":st[pref+"prediction"],"wrong":(st[pref+"prediction"]!=y).astype(int)})
                add_table(ctx,mid+"-"+stage+"-"+split+"-predictions",pred)
            for split in ["train","test"]:
                prefix=stage+"__"+split+"__";X=pr[prefix+"X"];p=pr[prefix+"probability"];y=pr[prefix+"y"];gp=pr[prefix+"input_gradient_probability"];gl=pr[prefix+"input_gradient_individual_bce"]
                probe=pd.DataFrame({"id":mid,"stage":stage,"step":model["stages"][stage]["step"],"split":split,"index":pr["indices"],"x0":X[:,0],"x1":X[:,1],"target":y,"logit":pr[prefix+"logits"],"probability":p,"prediction":(pr[prefix+"logits"]>=0).astype(int),"d_probability_dx0":gp[:,0],"d_probability_dx1":gp[:,1],"d_individual_bce_dx0":gl[:,0],"d_individual_bce_dx1":gl[:,1]})
                add_table(ctx,mid+"-"+stage+"-"+split+"-probe",probe);probes_all.append(probe)
                for key,value in pr.items():
                    if key.startswith(prefix) and ("activation_" in key or "preactivation_" in key):
                        a=np.asarray(value);a=a.reshape(len(X),-1)
                        frame=pd.DataFrame(a,columns=[f"unit_{i}" for i in range(a.shape[1])]);frame.insert(0,"index",pr["indices"])
                        add_table(ctx,mid+"-"+key,frame)
        for file in ["trace.npz","checkpoints.npz","stages.npz","probes.npz","results.json"]:
            path=folder/file;files.append({"id":mid,"file":path.relative_to(ROOT).as_posix(),"bytes":path.stat().st_size})
    add_table(ctx,"model-summary",pd.DataFrame(summaries))
    add_table(ctx,"all-stage-metrics",pd.DataFrame(all_metrics))
    add_table(ctx,"all-checkpoints",pd.DataFrame(checkpoints))
    add_table(ctx,"all-update-norms",pd.concat(norms,ignore_index=True))
    add_table(ctx,"all-probes",pd.concat(probes_all,ignore_index=True))
    add_table(ctx,"saved-run-files",pd.DataFrame(files))
    N.write_json(out/"table-manifest.json",ctx["manifest"])
    N.write_json(out/"analysis-report.json",{"training_dir":run.relative_to(ROOT).as_posix(),"models":result["model_count"],"steps_per_model":config["steps"],"updates":config["steps"]*result["model_count"],"checkpoint_count":len(checkpoints),"csv_tables":len(ctx["manifest"]),"all_stage_metric_rows":len(all_metrics),"probe_rows":sum(len(p) for p in probes_all),"grid_boundary":boundary_rows[-1]})
    return ctx

def show_tables(ctx,keys):
    for key in keys:N.show(ctx["tables"][key],key)

def show_model_tables(ctx,suffixes):
    for model in ctx["result"]["models"]:
        display(Markdown("### "+model["id"]))
        for suffix in suffixes:show_tables(ctx,[model["id"]+"-"+suffix])

def show_probes(ctx,architecture,n,stage="best",split="test"):
    model=get_model(ctx,architecture,n);mid=model["id"]
    show_tables(ctx,[mid+"-"+stage+"-"+split+"-probe"])
    prefix=mid+"-"+stage+"__"+split+"__"
    show_tables(ctx,[key for key in ctx["tables"] if key.startswith(prefix)])

def save_training_figure(fig,ctx,number,slug,models,caption,manifest):
    N.save_fig(fig,ctx["out"],number,slug,models,caption,manifest)
    manifest[-1]["models"]=manifest[-1].pop("groups")

def probability_map(ax,ctx,model,stage="best",title=None):
    data=model_arrays(ctx,model,"stages");axis=ctx["data"]["grid_axis"];p=data[stage+"__grid__probability"].reshape(len(axis),len(axis))
    im=ax.imshow(p,origin="lower",extent=[axis[0],axis[-1],axis[0],axis[-1]],vmin=0,vmax=1,cmap="coolwarm",interpolation="nearest")
    N.draw_checkerboard_boundaries(ax)
    ax.set(xlabel="x0",ylabel="x1",aspect="equal",title=title or model["id"])
    return im

def target_map(ax,ctx,title="Specified target"):
    axis=ctx["data"]["grid_axis"];X=ctx["data"]["grid_X"];labels=ctx["data"]["grid_y"]
    product=np.cos(2*np.pi*(X[:,0]+X[:,1]))*np.cos(2*np.pi*(X[:,0]-X[:,1]))
    value=np.ma.array(labels.reshape(len(axis),len(axis)),mask=(np.abs(product)<1e-12).reshape(len(axis),len(axis)))
    cm=plt.get_cmap("coolwarm").copy();cm.set_bad("#dddddd")
    im=ax.imshow(value,origin="lower",extent=[-1,1,-1,1],vmin=0,vmax=1,cmap=cm,interpolation="nearest")
    N.draw_checkerboard_boundaries(ax);ax.set(xlabel="x0",ylabel="x1",aspect="equal",title=title)
    return im

def paired_models(ctx):
    n=max(ctx["config"]["train_sizes"]);groups={}
    for model in ctx["result"]["models"]:
        if model["n_train"]==n:groups.setdefault(model["parameters"],[]).append(model)
    candidates=[v for count,v in sorted(groups.items(),reverse=True) if len(v)>=2]
    pair=candidates[0][:2] if candidates else [m for m in ctx["result"]["models"] if m["n_train"]==n][-2:]
    return pair

def _training_figures_01_07(ctx,M):
    cfg=ctx["config"];models=ctx["result"]["models"];sizes=cfg["train_sizes"];archs=[a["id"] for a in cfg["architectures"]];data=ctx["data"]
    panels=[("train",n) for n in sizes]+[("valid",cfg["valid_n"]),("test",cfg["test_n"]),("target",len(data["grid_y"]))]
    cols=3;rows=math.ceil(len(panels)/cols);fig,axs=plt.subplots(rows,cols,figsize=(13.6,4.2*rows),squeeze=False)
    for ax,(split,n) in zip(axs.ravel(),panels):
        if split=="target":target_map(ax,ctx);continue
        X=data["train_pool_X"][:n] if split=="train" else data[split+"_X"];y=data["train_pool_y"][:n] if split=="train" else data[split+"_y"]
        ax.scatter(X[:,0],X[:,1],c=y,cmap="coolwarm",vmin=0,vmax=1,s=7,alpha=.7)
        N.draw_checkerboard_boundaries(ax);ax.set(xlabel="x0",ylabel="x1",aspect="equal",title=f"{split}: {n} points")
    for ax in axs.ravel()[len(panels):]:ax.axis("off")
    fig.legend(handles=[Patch(facecolor=plt.get_cmap("coolwarm")(0.),label="Class 0"),Patch(facecolor=plt.get_cmap("coolwarm")(1.),label="Class 1")],loc="lower center",ncol=2,bbox_to_anchor=(.5,-.025))
    save_training_figure(fig,ctx,1,"training-data",[],"每份資料都畫出全部樣本；較小訓練集取自同一訓練池的前N筆。灰線是明確目標的餘弦零線，驗證與測試使用各自的獨立樣本。",M)

    counts=[get_model(ctx,a,sizes[0])["parameters"] for a in archs];best=np.array([[get_model(ctx,a,n)["best_step"] for n in sizes] for a in archs])
    fig,ax=plt.subplots(1,2,figsize=(13,5.2));ax[0].bar(range(len(archs)),counts,color=[GRAY,BLUE,ORANGE,BLUE,ORANGE][:len(archs)])
    ax[0].set_xticks(range(len(archs)),archs,rotation=20,ha="right");ax[0].set(ylabel="Parameters including biases",title="Network sizes")
    for i,value in enumerate(counts):ax[0].annotate(str(value),(i,value),xytext=(0,4),textcoords="offset points",ha="center")
    ax[0].margins(y=.15);N.heat(ax[1],best,"Selected step from minimum validation BCE",[f"N={n}" for n in sizes],archs,vmax=max(1,best.max()),digits=".0f")
    save_training_figure(fig,ctx,2,"network-sizes-and-selected-steps",[m["id"] for m in models],"左邊逐架構數參數，右邊列出每組實驗選中的更新步數。0就是初始權重；選擇規則使用已保存的驗證BCE。",M)

    fig,axs=plt.subplots(len(archs),len(sizes),figsize=(4.6*len(sizes),3.0*len(archs)),squeeze=False)
    for i,a in enumerate(archs):
        for j,n in enumerate(sizes):
            ax=axs[i,j];m=get_model(ctx,a,n);history=m["history"];steps=[h["step"] for h in history];train=[h["train"]["bce"] for h in history];valid=[h["valid"]["bce"] for h in history]
            ax.plot(steps,train,color=BLUE,label="Training BCE");ax.plot(steps,valid,color=ORANGE,label="Validation BCE")
            selected=next(h for h in history if h["step"]==m["best_step"]);ax.scatter([m["best_step"]],[selected["valid"]["bce"]],marker="*",s=90,color=GREEN,zorder=5,label="Selected checkpoint")
            ax.axvline(m["best_step"],color=GREEN,ls=":",lw=.8);ax.set(xlabel="Update",ylabel="Mean BCE",title=f"{a}, N={n}")
    handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc="lower center",ncol=3,bbox_to_anchor=(.5,-.015))
    save_training_figure(fig,ctx,3,"every-learning-curve",[m["id"] for m in models],"每組模型各自保留完整訓練與驗證曲線，星號標出所選權重。縱軸依該格實際範圍顯示，精確數字可在完整checkpoint表逐列讀取。",M)

    fig,ax=plt.subplots(1,2,figsize=(13,5))
    for i,a in enumerate(archs):
        mm=[get_model(ctx,a,n) for n in sizes]
        ax[0].plot(sizes,[m["stages"]["best"]["metrics"]["test"]["accuracy"] for m in mm],"o-",color=COLORS[i%len(COLORS)],label=a)
        ax[1].plot(sizes,[m["stages"]["best"]["metrics"]["test"]["bce"] for m in mm],"o-",color=COLORS[i%len(COLORS)],label=a)
    ax[0].axhline(.5,color=GRAY,ls="--",lw=.8);ax[0].set(xlabel="Training examples",ylabel="Test accuracy",ylim=(0,1),title="Accuracy at the selected checkpoint")
    ax[1].set(xlabel="Training examples",ylabel="Test BCE",title="Probability quality at the same checkpoint")
    for a in ax:a.set_xticks(sizes)
    handles,labels=ax[0].get_legend_handles_labels();fig.legend(handles,labels,loc="lower center",ncol=min(5,len(archs)),bbox_to_anchor=(.5,-.05))
    save_training_figure(fig,ctx,4,"test-accuracy-and-bce",[m["id"] for m in models],"選好權重後，再比較整份測試資料的準確率與BCE。兩個指標各自列圖，便能看到分類答案與機率品質的變化。",M)

    for number,n in enumerate(sizes,start=5):
        mm=[get_model(ctx,a,n) for a in archs];cols=3;rows=math.ceil((len(mm)+1)/cols);fig,axs=plt.subplots(rows,cols,figsize=(13.5,4.2*rows),squeeze=False)
        for ax,m in zip(axs.ravel(),mm):
            metrics=m["stages"]["best"]["metrics"]["test"]
            im=probability_map(ax,ctx,m,title=f"{m['architecture']}, step {m['best_step']}\nTest accuracy {metrics['accuracy']:.4f}; BCE {metrics['bce']:.4f}")
            fig.colorbar(im,ax=ax,fraction=.046,pad=.04,label="P(class 1)")
        target_map(axs.ravel()[len(mm)],ctx,"Specified target; gray cosine-zero lines")
        for ax in axs.ravel()[len(mm)+1:]:ax.axis("off")
        save_training_figure(fig,ctx,number,f"selected-maps-n{n}",[m["id"] for m in mm],f"使用{n}筆訓練資料的全部架構。每格畫出驗證選模後的機率圖，標題的accuracy與BCE來自獨立測試集；最後一格是明確定義的目標。",M)

def _training_figures_08_12(ctx,M):
    pair=paired_models(ctx);start=5+len(ctx["config"]["train_sizes"]);stages=["initial","best","last"]
    fig,axs=plt.subplots(len(pair),3,figsize=(13.8,4.2*len(pair)),squeeze=False)
    for i,m in enumerate(pair):
        for j,stage in enumerate(stages):
            item=m["stages"][stage];metrics=item["metrics"]["test"]
            title=f"{m['architecture']}: {stage}, step {item['step']}\nTest accuracy {metrics['accuracy']:.4f}; BCE {metrics['bce']:.4f}"
            im=probability_map(axs[i,j],ctx,m,stage,title);fig.colorbar(im,ax=axs[i,j],fraction=.046,pad=.04,label="P(class 1)")
    save_training_figure(fig,ctx,start,"initial-selected-final-maps",[m["id"] for m in pair],"挑出參數數相同的深淺配對，在相同資料量下比較初始、驗證選中與最後一步。每個機率圖都讀取該階段實際保存的權重輸出。",M)

    fig,axs=plt.subplots(len(pair),2,figsize=(13,4.5*len(pair)),squeeze=False)
    for i,m in enumerate(pair):
        df=ctx["tables"][m["id"]+"-first-update"];layer=df["parameter"].str.extract(r"^[Wb](\d+)")[0].astype(int)
        for j in sorted(layer.unique()):
            sub=df[layer==j];axs[i,0].scatter(sub["index"],sub["gradient1"],s=11,color=COLORS[j%len(COLORS)],label=f"Layer {j}")
        axs[i,0].axhline(0,color=GRAY,lw=.7);axs[i,0].set(xlabel="Flattened parameter index",ylabel="First-batch BCE gradient",title=m["id"]+": every parameter");axs[i,0].legend(ncol=min(4,len(layer.unique())),fontsize=8)
        axs[i,1].scatter(df["gradient1"],df["delta1"],s=14,color=BLUE,alpha=.7,label="Saved coordinate")
        g=np.linspace(df["gradient1"].min(),df["gradient1"].max(),1001);eta=ctx["config"]["learning_rate"];eps=ctx["config"]["epsilon"]
        delta=-eta*g/(np.abs(g)+eps)
        axs[i,1].plot(g,delta,color=ORANGE,lw=1,label="First-step Adam formula")
        axs[i,1].set(xlabel="Gradient coordinate",ylabel="Additive parameter change",title=f"Bias-corrected Adam; learning rate {eta:g}");axs[i,1].legend(fontsize=8)
    save_training_figure(fig,ctx,start+1,"first-adam-step",[m["id"] for m in pair],"左邊保留第一批資料對每個參數的梯度；右邊將實際保存的更新量放回Adam第一步公式，零起始動量經偏差修正後得到m̂=g、v̂=g²。",M)

    fig,axs=plt.subplots(len(pair),2,figsize=(13,4.4*len(pair)),squeeze=False)
    for i,m in enumerate(pair):
        df=ctx["tables"][m["id"]+"-update-norms"]
        axs[i,0].plot(df["step"],df["gradient_l2"],color=BLUE,lw=.7,label="Gradient L2")
        axs[i,0].plot(df["step"],df["moment_l2"],color=ORANGE,lw=.9,label="First moment L2")
        axs[i,1].plot(df["step"],df["update_l2"],color=GREEN,lw=.8,label="Additive update L2")
        for ax in axs[i]:
            ax.axvline(m["best_step"],color=RED,ls=":",lw=1,label="Selected step")
            ax.set(xlabel="Update",ylim=(0,None));ax.legend(fontsize=8)
        axs[i,0].set(ylabel="Vector L2 norm",title=m["id"]+": gradients and first moment")
        axs[i,1].set(ylabel="Parameter-change L2 norm",title=m["id"]+": actual Adam changes")
    save_training_figure(fig,ctx,start+2,"full-optimization-norms",[m["id"] for m in pair],"把每一步的完整向量取L2範數，觀察梯度、一階動量與實際參數變化；原始每個座標仍保存在trace.npz，CSV保存圖上的全部步數。",M)

    deep=max(pair,key=lambda m:len(m["sizes"]));pr=model_arrays(ctx,deep,"probes");prefix="best__test__";indices=pr["indices"]
    hidden_count=len(deep["sizes"])-2;panels=[("hidden",i) for i in range(1,hidden_count+1)]+[("probability",0),("gp",0),("gl",0)]
    rows=math.ceil(len(panels)/3);fig,axs=plt.subplots(rows,3,figsize=(14,3.8*rows),squeeze=False)
    for ax,(kind,i) in zip(axs.ravel(),panels):
        if kind=="hidden":
            a=pr[prefix+f"activation_{i}"];title=f"Hidden layer {i}";xlabels=[str(j) for j in range(a.shape[1])];vmin=0;vmax=max(1e-12,float(a.max()));cmap="Blues"
        elif kind=="probability":
            a=pr[prefix+"probability"][:,None];title="Output probability";xlabels=["P(class 1)"];vmin=0;vmax=1;cmap="Blues"
        else:
            a=pr[prefix+("input_gradient_probability" if kind=="gp" else "input_gradient_individual_bce")]
            title="d probability / d input" if kind=="gp" else "d individual BCE / d input";xlabels=["x0","x1"];vmax=max(1e-12,float(np.abs(a).max()));vmin=-vmax;cmap="coolwarm"
        im=N.heat(ax,a,title,xlabels,[str(j) for j in indices],vmin=vmin,vmax=vmax,cmap=cmap,digits=".4g");ax.set_ylabel("Test point index");ax.tick_params(axis="x",labelsize=8)
        fig.colorbar(im,ax=ax,fraction=.046,pad=.04)
    for ax in axs.ravel()[len(panels):]:ax.axis("off")
    save_training_figure(fig,ctx,start+3,"hidden-activations-and-input-gradients",[deep["id"]],"對選定深網的固定測試點，逐層畫出完整ReLU activation，再列輸出機率及兩種輸入梯度。各隱藏層色階依實際範圍顯示；BCE梯度是一筆樣本的損失導數。",M)

    gradients=[]
    for m in pair:gradients.append(model_arrays(ctx,m,"probes")["best__test__input_gradient_probability"])
    maximum=max(float(np.linalg.norm(g,axis=1).max()) for g in gradients);scale=maximum/.24 if maximum else 1.
    fig,axs=plt.subplots(1,len(pair),figsize=(6.5*len(pair),6),squeeze=False)
    for ax,m,g in zip(axs.ravel(),pair,gradients):
        pr=model_arrays(ctx,m,"probes");X=pr["best__test__X"];im=probability_map(ax,ctx,m,title=m["id"]+": local probability gradients")
        ax.scatter(X[:,0],X[:,1],c=pr["best__test__y"],cmap="coolwarm",vmin=0,vmax=1,edgecolors="black",s=55,zorder=4)
        quiver=ax.quiver(X[:,0],X[:,1],g[:,0],g[:,1],angles="xy",scale_units="xy",scale=scale,color="black",width=.005,zorder=5)
        for index,point in zip(pr["indices"],X):ax.annotate(str(index),point,xytext=(5,5),textcoords="offset points",bbox={"fc":"white","ec":"none","alpha":.85,"pad":1},fontsize=9,zorder=6)
        fig.colorbar(im,ax=ax,fraction=.046,pad=.04,label="P(class 1)")
    save_training_figure(fig,ctx,start+4,"probability-gradient-directions",[m["id"] for m in pair],f"同一組測試點放回兩個模型的機率圖。箭頭是該點提高class1機率最快的局部方向；兩格共用比例，箭頭的輸入座標長度等於梯度L2範數除以{scale:.9g}。圓點顏色表示真實類別，旁邊是保存的測試列號。",M)

def make_training_figures(ctx):
    manifest=[]
    _training_figures_01_07(ctx,manifest);_training_figures_08_12(ctx,manifest)
    N.write_json(ctx["out"]/"figure-manifest.json",manifest)
    return manifest
