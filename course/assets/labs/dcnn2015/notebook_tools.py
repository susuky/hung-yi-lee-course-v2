"""Complete notebook displays and saved-run readers for DCNN2015."""
from pathlib import Path
import html,json,math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from IPython.display import display,HTML,Markdown
import vision_core as vc
import train_shapes as ts

def read_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))

def full_frame(data):
    df=data.copy() if isinstance(data,pd.DataFrame) else pd.DataFrame(data)
    for col in df.columns:
        if df[col].dtype=="object":
            df[col]=df[col].map(lambda x:json.dumps(vc.serializable(x),ensure_ascii=False)
                if isinstance(x,(list,tuple,dict,np.ndarray)) else x)
    return df

def table_html(data):
    return full_frame(data).to_html(index=False,max_rows=None,max_cols=None,escape=True,
                                    float_format=lambda x:format(x,".16g"))

def show_df(data,title="完整表格",open_=True):
    df=full_frame(data)
    display(HTML('<details '+('open' if open_ else '')+'><summary>'+html.escape(title)+
                 '</summary><div style="max-width:100%;max-height:650px;overflow:auto">'+
                 table_html(df)+'</div></details>'))
    return df

def array_frame(a):
    a=np.asarray(a)
    if a.ndim==0:return pd.DataFrame([{"index":"scalar","value":a.item()}])
    return pd.DataFrame([{"index":list(ix),"value":a[ix].item()}for ix in np.ndindex(a.shape)])

def tree_html(value,title="數值"):
    if isinstance(value,dict):
        body="".join(tree_html(v,str(k))for k,v in value.items())
    elif isinstance(value,(np.ndarray,list,tuple)):
        if isinstance(value,np.ndarray):value=value.tolist()
        try:
            a=np.asarray(value)
            regular=a.dtype.kind in "biufc"
        except (ValueError,TypeError):
            regular=False
        if regular:
            if a.ndim==2:
                df=pd.DataFrame(a,columns=[str(i)for i in range(a.shape[1])])
                df.insert(0,"row",np.arange(a.shape[0]))
            else:df=array_frame(a)
            body='<p>shape='+html.escape(str(a.shape))+'</p>'+table_html(df)
        elif all(isinstance(x,dict)for x in value):
            body=table_html(value)
        else:
            body="".join(tree_html(v,str(i))for i,v in enumerate(value))
    else:
        body="<pre>"+html.escape(json.dumps(vc.serializable(value),ensure_ascii=False,indent=2))+"</pre>"
    return '<details><summary>'+html.escape(title)+'</summary><div style="max-width:100%;max-height:650px;overflow:auto">'+body+'</div></details>'

def show_tree(value,title="完整輸入與中間結果"):
    display(HTML(tree_html(value,title)))

def matrix(a,title="矩陣"):
    a=np.asarray(a)
    if a.ndim==1:a=a[None,:]
    df=pd.DataFrame(a,columns=[str(i)for i in range(a.shape[1])]);df.insert(0,"row",np.arange(a.shape[0]))
    return show_df(df,title)

def maps(arrays,names,cmap="Blues",symmetric=False,columns=4,title=""):
    arrays=[np.asarray(a)for a in arrays]
    lo=min(float(a.min())for a in arrays);hi=max(float(a.max())for a in arrays)
    if symmetric:hi=max(abs(lo),abs(hi));lo=-hi
    if hi==lo:hi=lo+1
    cols=min(columns,len(arrays));rows=math.ceil(len(arrays)/cols)
    fig,axes=plt.subplots(rows,cols,figsize=(3.2*cols,3*rows),squeeze=False,constrained_layout=True)
    for ax,a,name in zip(axes.flat,arrays,names):
        im=ax.imshow(a,cmap=cmap,vmin=lo,vmax=hi);ax.set_title(name);ax.set_xlabel("column");ax.set_ylabel("row")
    for ax in list(axes.flat)[len(arrays):]:ax.set_visible(False)
    fig.colorbar(im,ax=list(axes.flat),shrink=.8,label="value")
    if title:fig.suptitle(title)
    plt.show()
    return fig

def load_run(directory):
    directory=Path(directory).resolve()
    with np.load(directory/"data.npz")as f:data={k:f[k]for k in f.files}
    with np.load(directory/"batches.npz")as f:batches=f["indices"].copy()
    return {"directory":directory,"config":read_json(directory/"config.json"),
            "results":read_json(directory/"results.json"),
            "description":read_json(directory/"data-description.json"),
            "data":data,"batches":batches,
            "history":pd.read_csv(directory/"history.csv")}

def metric_frame(run):
    rows=[]
    for name,model in run["results"]["models"].items():
        for state,splits in model["states"].items():
            for split,score in splits.items():
                rows.append(dict(run=run["directory"].name,model=name,state=state,split=split,
                    best_step=model["best_step"],parameters=model["parameters"],**score))
    return pd.DataFrame(rows)

def first_update_frame(run):
    cfg=run["config"];rows=[]
    b1,b2=cfg["adam_betas"];decay=cfg["weight_decay"];eps=cfg["adam_eps"]
    for name in run["results"]["models"]:
        with np.load(run["directory"]/(name+"-first-update.npz"))as f:
            for key in f.files:
                if not key.startswith("before__"):continue
                parameter=key[len("before__"):]
                before=f[key];gradient=f["gradient__"+parameter]
                total=gradient+decay*before
                m=(1-b1)*total;v=(1-b2)*total**2
                expected=before-cfg["learning_rates"][name]*(m/(1-b1))/(np.sqrt(v/(1-b2))+eps)
                for index in np.ndindex(before.shape):
                    rows.append(dict(model=name,parameter=parameter,index=list(index),
                        before=float(before[index]),gradient_CE=float(gradient[index]),
                        gradient_with_weight_decay=float(total[index]),adam_m=float(f["adam_m__"+parameter][index]),
                        adam_v=float(f["adam_v__"+parameter][index]),after=float(f["after__"+parameter][index]),
                        recomputed_after=float(expected[index])))
    return pd.DataFrame(rows)

def rebuild_model(run,name,state="best"):
    model=ts.create_model(name,run["config"]).double()
    with np.load(run["directory"]/(name+"-"+state+"-weights.npz"))as f:ts.load_arrays(model,{k:f[k]for k in f.files})
    model.eval()
    return model

def input_for_model(run,name,split):
    if name in ("histogram","phog"):
        with np.load(run["directory"]/"features"/(name+".npz"))as f:return torch.as_tensor(f[split],dtype=torch.float64)
    return torch.as_tensor(run["data"][split+"_x"],dtype=torch.float64)

def recompute_metrics(run,state="best"):
    rows=[]
    for name in run["results"]["models"]:
        model=rebuild_model(run,name,state)
        for split in run["results"]["splits"]:
            actual=ts.predict(model,input_for_model(run,name,split))
            score=ts.metrics(actual,run["data"][split+"_y"])
            saved=run["results"]["models"][name]["states"][state][split]
            rows.append(dict(model=name,split=split,state=state,**score,
                CE_difference=score["cross_entropy"]-saved["cross_entropy"],
                accuracy_difference=score["accuracy"]-saved["accuracy"]))
    return pd.DataFrame(rows)

def checkpoint_frame(run):
    rows=[]
    for name in run["results"]["models"]:
        for f in sorted((run["directory"]/"checkpoints"/name).glob("step-*.npz")):
            with np.load(f)as z:count=sum(z[k].size for k in z.files)
            rows.append(dict(model=name,step=int(f.stem.split("-")[-1]),parameters=count,
                             file=str(f.relative_to(run["directory"])).replace("\\","/")))
    return pd.DataFrame(rows)

def all_weights(run,name,state="best"):
    with np.load(run["directory"]/(name+"-"+state+"-weights.npz"))as f:
        return {k:f[k].copy()for k in f.files}

def probes(run,name):
    with np.load(run["directory"]/(name+"-sample-features.npz"))as f:
        return {k:f[k].copy()for k in f.files}

def history_plot(run):
    fig,axes=plt.subplots(1,2,figsize=(13,4),constrained_layout=True)
    for name,data in run["history"].groupby("model",sort=False):
        axes[0].plot(data.step,data.train_cross_entropy,label=name+" / train")
        axes[0].plot(data.step,data.valid_cross_entropy,"--",label=name+" / valid")
        axes[1].plot(data.step,data.valid_accuracy,label=name)
    axes[0].set(yscale="log",xlabel="Update",ylabel="Cross-entropy")
    axes[1].set(xlabel="Update",ylabel="Validation accuracy",ylim=(0,1.02))
    for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle(run["directory"].name+" / side "+str(run["config"]["side"])+
                 " / channels "+str(run["config"]["channels"]))
    plt.show();return fig


def sift_vote_frame(magnitude,angle,main_angle=0.,cells=4,bins=8,spacing=4.):
    m=np.asarray(magnitude,dtype=np.float64);a=np.asarray(angle,dtype=np.float64)
    h,w=m.shape;sigma=cells*spacing/2;rows=[];raw=np.zeros((cells,cells,bins))
    for i in range(h):
        for j in range(w):
            x=j-(w-1)/2;y=i-(h-1)/2
            xr=np.cos(main_angle)*x+np.sin(main_angle)*y
            yr=-np.sin(main_angle)*x+np.cos(main_angle)*y
            xb=xr/spacing+(cells-1)/2;yb=yr/spacing+(cells-1)/2
            ob=((a[i,j]-main_angle)%(2*np.pi))*bins/(2*np.pi)
            magnitude_weight=float(m[i,j]*np.exp(-(x*x+y*y)/(2*sigma*sigma)))
            x0=int(np.floor(xb));y0=int(np.floor(yb));o0=int(np.floor(ob))
            for yi in [y0,y0+1]:
                if not 0<=yi<cells:continue
                for xi in [x0,x0+1]:
                    if not 0<=xi<cells:continue
                    for oi in [o0,o0+1]:
                        wx=1-abs(xb-xi);wy=1-abs(yb-yi);wo=1-abs(ob-oi)
                        value=magnitude_weight*wx*wy*wo
                        raw[yi,xi,oi%bins]+=value
                        rows.append(dict(pixel=[i,j],rotated_xy=[float(xr),float(yr)],bin_xy_orientation=[float(xb),float(yb),float(ob)],
                            destination=[yi,xi,oi%bins],orientation_before_mod=oi,
                            weighted_magnitude=magnitude_weight,weight_x=wx,weight_y=wy,
                            weight_orientation=wo,contribution=value))
    return pd.DataFrame(rows),raw.ravel()
