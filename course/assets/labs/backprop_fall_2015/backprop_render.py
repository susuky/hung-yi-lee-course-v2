"""Readable full-value tables and figures for the backpropagation lesson."""
from pathlib import Path
from html import escape
import csv
import json
import numpy as np

def number(value):
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.11g}"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return str(value)

def table(headers, rows, caption=None):
    text = '<table>'
    if caption:
        text += '<caption>' + escape(caption) + '</caption>'
    text += '<thead><tr>' + ''.join('<th scope="col">'+escape(str(h))+'</th>' for h in headers) + '</tr></thead><tbody>'
    for row in rows:
        text += '<tr>' + ''.join('<td>'+escape(number(v))+'</td>' for v in row) + '</tr>'
    return text + '</tbody></table>'

def matrix(value, caption, row_prefix="列", col_prefix="欄"):
    a = np.asarray(value)
    if a.ndim == 0:
        return table(["項目", "值"], [[caption, a.item()]])
    if a.ndim == 1:
        return table(["位置", "值"], [[i+1, v] for i, v in enumerate(a)], caption)
    if a.ndim == 2:
        return table([row_prefix] + [f"{col_prefix}{i+1}" for i in range(a.shape[1])],
                     [[i+1, *row] for i, row in enumerate(a)], caption)
    return ''.join(matrix(v, f"{caption}／{i+1}", row_prefix, col_prefix) for i, v in enumerate(a))

def group_map(results):
    return {g["id"]: g for g in results["groups"]}

def forward_tables(cache):
    html = matrix(cache["x"], "輸入 x") + matrix(cache["target"], "目標")
    for layer in cache["layers"]:
        i = layer["layer"]
        html += matrix(layer["weighted_terms"], f"第{i}層：每個 Wᵢⱼ aⱼ 的值", "接收單元i", "來源j=")
        html += table(["單元", "加權和", "bias", "z", "a=σ(z)", "σ′(z)"],
                      [[j+1, layer["weighted_sum"][j], layer["bias"][j],
                        layer["z"][j], layer["a"][j], layer["slope"][j]]
                       for j in range(len(layer["z"]))], f"第{i}層完整前傳")
    html += table(["輸出", "預測", "目標", "誤差", "∂C/∂y"],
                  [[j+1, y, cache["target"][j], cache["residual"][j], cache["loss_seed"][j]]
                   for j, y in enumerate(cache["output"])])
    return html + table(["loss", "數值"], [[cache["kind"], cache["loss"]]])

def backward_tables(back):
    html = ""
    for layer in reversed(back["layers"]):
        i = layer["layer"]
        html += table(["單元", "∂C/∂a", "σ′(z)", "δ=∂C/∂z", "∂C/∂b"],
                      [[j+1, layer["incoming_dC_da"][j], layer["local_slope"][j],
                        layer["delta_dC_dz"][j], layer["gradient_b"][j]]
                       for j in range(len(layer["delta_dC_dz"]))], f"第{i}層")
        html += matrix(layer["gradient_W"], f"第{i}層全部 ∂C/∂W", "接收單元i", "來源j=")
        html += matrix(layer["contributions_to_previous"],
                       f"第{i}層回到前一層：每條 Wᵢⱼ δᵢ", "前一層j", "當層i=")
        html += matrix(layer["upstream_previous"], f"第{i}層回到前一層的支路總和")
    return html + matrix(back["input_gradient"], "∂C/∂x")

def leaf_rows(value, prefix=""):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from leaf_rows(child, f"{prefix}/{key}" if prefix else key)
    elif isinstance(value, (list, tuple, np.ndarray)):
        for i, child in enumerate(value):
            yield from leaf_rows(child, f"{prefix}[{i}]")
    else:
        yield [prefix, value]

def write_tables(results, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    files = []
    style = """body{margin:0 auto;max-width:1100px;padding:24px;font:17px/1.75 system-ui;color:#173047;background:#fff}
h1{font-size:28px}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:7px 10px;text-align:left;border-bottom:1px solid #dfe5ed;overflow-wrap:anywhere}th{background:#f3f6fa}details{margin:20px 0}summary{cursor:pointer;font-weight:600}.scroll{overflow:auto}a{color:#315cba}"""
    for group in results["groups"]:
        stem = f'{group["number"]:02d}-{group["id"]}'
        rows = list(leaf_rows(group))
        path = output / (stem + ".csv")
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f);writer.writerow(["欄位", "值"]);writer.writerows(rows)
        document = '<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        document += '<title>'+escape(group["title"])+'</title><style>'+style+'</style><main><h1>'+escape(group["title"])+'</h1>'
        document += '<p><a href="'+escape(stem+'.csv')+'">下載全部欄位 CSV</a></p><div class="scroll">'
        document += table(["欄位", "值"], rows) + '</div></main></html>'
        output.joinpath(stem+".html").write_text(document, encoding="utf-8")
        files.append({"id": group["id"], "html": "tables/"+stem+".html",
                      "csv": "tables/"+stem+".csv", "rows": len(rows)})
    return files

def training_tables(output):
    output = Path(output)
    summary = json.loads((output/"training/results.json").read_text("utf-8"))
    with np.load(output/"training/all-steps.npz") as data:
        labels = summary["coordinate_order"]
        rows = []
        for step in range(len(data["theta_before"])):
            for j, label in enumerate(labels):
                rows.append([step+1, label, data["theta_before"][step,j],
                             data["gradient"][step,j], data["theta_after"][step,j]])
    path = output/"training/all-parameter-updates.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer=csv.writer(f);writer.writerow(["step","parameter","before","gradient","after"]);writer.writerows(rows)
    html = '<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>每一步的全部參數更新</title>'
    html += '<style>body{font:16px/1.7 system-ui;margin:24px;color:#173047}table{border-collapse:collapse}th,td{padding:6px 12px;border-bottom:1px solid #ddd;text-align:left}main{overflow:auto}thead{position:sticky;top:0;background:#f4f6fa}</style><h1>每一步的全部參數更新</h1><p><a href="all-parameter-updates.csv">下載 CSV</a></p><main>'
    html += table(["step","參數","更新前","梯度","更新後"],rows)+'</main></html>'
    output.joinpath("training/all-parameter-updates.html").write_text(html,encoding="utf-8")
    return {"rows":len(rows),"parameters":len(labels),"steps":summary["updates"]}

def figures(results, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch
    output = Path(output);output.mkdir(parents=True,exist_ok=True)
    g = group_map(results)
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,
                         "axes.spines.right":False,"savefig.facecolor":"white"})
    colors={"l2":"#177e89","sse":"#b85c38","half_sse":"#6448a5"}
    labels={"l2":"L2 distance","sse":"Squared error","half_sse":"Half squared error"}
    def save(fig, name):
        fig.savefig(output/name,dpi=150,bbox_inches="tight")
        plt.close(fig)

    t=np.linspace(-4,4,401)
    fig,axs=plt.subplots(1,2,figsize=(11,4.2),layout="constrained")
    for k,y,dy in [("l2",abs(t),np.sign(t)),("sse",t*t,2*t),("half_sse",.5*t*t,t)]:
        axs[0].plot(t,y,color=colors[k],lw=2,label=labels[k])
        if k=="l2":
            axs[1].plot(t[t<0],dy[t<0],color=colors[k],lw=2,label=labels[k])
            axs[1].plot(t[t>0],dy[t>0],color=colors[k],lw=2)
            axs[1].scatter([0],[0],s=45,color=colors[k],zorder=4)
        else:axs[1].plot(t,dy,color=colors[k],lw=2,label=labels[k])
    for ax in axs:ax.axhline(0,color="#aaa",lw=.7);ax.legend(fontsize=9);ax.set_xlabel("Scalar residual")
    axs[0].set(title="Same residual, different loss",ylabel="Loss")
    axs[1].set(title="The output gradient starts here",ylabel="Derivative / chosen subgradient")
    save(fig,"01-loss-choices.png")

    cache=g["all-forward"]["outputs"];layers=cache["layers"]
    fig,axs=plt.subplots(1,len(layers),figsize=(5*len(layers),4.3),squeeze=False,layout="constrained")
    for ax,layer in zip(axs[0],layers):
        A=np.column_stack([layer["z"],layer["a"],layer["slope"]])
        ax.imshow(A,cmap="coolwarm",aspect="auto",vmin=-max(1.,abs(A).max()),vmax=max(1.,abs(A).max()))
        for i,j in np.ndindex(A.shape):ax.text(j,i,f"{A[i,j]:.7f}",ha="center",va="center",fontsize=10)
        ax.set(xticks=range(3),xticklabels=["z","sigmoid(z)","slope"],
               yticks=range(len(A)),yticklabels=[f"Unit {i+1}" for i in range(len(A))],
               title=f"Layer {layer['layer']}: saved forward values")
    save(fig,"02-forward-values.png")

    back=g["hidden-branches"]["outputs"]
    hidden=back["layers"][1:]
    fig,axs=plt.subplots(1,len(hidden),figsize=(5.8*len(hidden),4.6),squeeze=False,layout="constrained")
    for ax,layer in zip(axs[0],hidden):
        A=np.asarray(layer["contributions_to_previous"])
        limit=max(abs(A).max(),1e-12)
        ax.imshow(A,cmap="RdBu_r",aspect="auto",vmin=-limit,vmax=limit)
        for i,j in np.ndindex(A.shape):ax.text(j,i,f"{A[i,j]:+.7f}",ha="center",va="center",fontsize=10)
        ax.set(xticks=range(A.shape[1]),xticklabels=[f"Path {j+1}" for j in range(A.shape[1])],
               yticks=range(A.shape[0]),yticklabels=[f"Unit {i+1}" for i in range(A.shape[0])],
               title=f"Layer {layer['layer']} sends gradients backward")
        ax.set_xlabel("Sum a row, then multiply the preceding unit's slope")
    save(fig,"03-branch-contributions.png")

    allg=g["all-gradients"];coords=allg["inputs"]["coordinate_order"];ix=np.arange(len(coords))
    fig,ax=plt.subplots(figsize=(max(12,len(coords)*.55),5.2),layout="constrained")
    for j,k in enumerate(colors):ax.bar(ix+(j-1)*.25,allg["outputs"][k]["gradient_vector"],.25,label=labels[k],color=colors[k])
    ax.axhline(0,color="#aaa",lw=.7);ax.set(xticks=ix,xticklabels=coords,ylabel="Gradient",title="Every parameter receives its own gradient")
    ax.tick_params(axis="x",labelrotation=65);ax.legend(ncol=3)
    save(fig,"04-all-gradients.png")

    upd=g["one-update"]["outputs"]
    fig,ax=plt.subplots(figsize=(9,4.5),layout="constrained")
    for i,k in enumerate(colors):
        before,after=upd[k]["loss_before"],upd[k]["forward_after"]["loss"]
        ax.bar(i-.16,before,.32,color=colors[k],alpha=.4);ax.bar(i+.16,after,.32,color=colors[k])
        ax.text(i-.16,before,f"{before:.6f}",ha="center",va="bottom",fontsize=9)
        ax.text(i+.16,after,f"{after:.6f}",ha="center",va="bottom",fontsize=9)
    ax.set(xticks=range(3),xticklabels=[labels[k] for k in colors],ylabel="Loss",
           title=f"One update, eta = {g['one-update']['inputs']['eta']:g}")
    ax.margins(y=.2);ax.text(.02,.95,"Light: before   Dark: after",transform=ax.transAxes,va="top")
    save(fig,"05-one-update.png")

    B=g["batch-mean"]["outputs"]["half_sse"]
    sample_vectors=[np.concatenate([np.asarray(p[k]).ravel() for p in b["gradients"] for k in ("W","b")])
                    for b in B["backwards"]]
    mean=np.concatenate([np.asarray(p[k]).ravel() for p in B["gradients"] for k in ("W","b")])
    A=np.column_stack(sample_vectors+[mean])
    fig,ax=plt.subplots(figsize=(8,max(6,len(coords)*.28)),layout="constrained")
    limit=abs(A).max();ax.imshow(A,cmap="RdBu_r",vmin=-limit,vmax=limit,aspect="auto")
    for i,j in np.ndindex(A.shape):ax.text(j,i,f"{A[i,j]:+.5f}",ha="center",va="center",fontsize=8)
    ax.set(yticks=range(len(coords)),yticklabels=coords,xticks=range(A.shape[1]),
           xticklabels=[f"Sample {i+1}" for i in range(B["samples"])]+["Mean"],
           title="Average the same parameter across samples")
    save(fig,"06-batch-gradients.png")

    train=g["training-run"]["outputs"];history=train["history"]
    steps=[0]+[r["step"] for r in history]
    losses=[train["initial_loss"]]+[r["loss_after"] for r in history]
    fig,axs=plt.subplots(1,2,figsize=(11,4.3),layout="constrained")
    axs[0].plot(steps,losses,color="#177e89",lw=2)
    axs[0].set(xlabel="Completed updates",ylabel="Mean half squared error",title="Every saved training step")
    axs[1].plot([r["step"] for r in history],[r["gradient_norm"] for r in history],color="#b85c38",lw=2)
    axs[1].set(xlabel="Update number",ylabel="Gradient L2 norm",title="The direction is recomputed each time")
    save(fig,"07-training-curve.png")

    trace_path=output.parent/"training/all-steps.npz"
    with np.load(trace_path) as trace:
        theta=np.vstack([trace["theta_before"][0],trace["theta_after"]])
    fig,ax=plt.subplots(figsize=(11,max(5,len(coords)*.25)),layout="constrained")
    limit=abs(theta).max();im=ax.imshow(theta.T,cmap="RdBu_r",vmin=-limit,vmax=limit,aspect="auto",
                                      extent=[0,len(theta)-1,len(coords)-.5,-.5])
    ax.set(yticks=range(len(coords)),yticklabels=coords,xlabel="Completed updates",
           title="All parameters throughout the run")
    fig.colorbar(im,ax=ax,label="Parameter value",shrink=.8)
    save(fig,"08-parameter-paths.png")

    z=np.linspace(-8,8,401);a=1/(1+np.exp(-z))
    points=g["sigmoid-slope"];xp=np.asarray(points["inputs"]["z"]);yp=np.asarray(points["outputs"]["activation"])
    fig,axs=plt.subplots(1,2,figsize=(11,4.2),layout="constrained")
    axs[0].plot(z,a,color="#177e89");axs[0].scatter(xp,yp,color="#b85c38",zorder=3)
    axs[1].plot(z,a*(1-a),color="#6448a5");axs[1].scatter(xp,points["outputs"]["slope"],color="#b85c38",zorder=3)
    axs[0].set(xlabel="z",ylabel="sigmoid(z)",title="Forward activation")
    axs[1].set(xlabel="z",ylabel="sigmoid'(z)",title="Multiplier used on the backward pass")
    save(fig,"09-local-slopes.png")

    c=g["chain-two-paths"];v=c["outputs"]
    fig,ax=plt.subplots(figsize=(10,4.2),layout="constrained");ax.set(xlim=(-.4,3.4),ylim=(-1.4,1.4));ax.axis("off")
    positions={"s":(0,0),"x":(1.5,.85),"y":(1.5,-.85),"z":(3,0)}
    texts={"s":f"s = {c['inputs']['s']:g}","x":f"x = s² = {v['x']:g}",
           "y":f"y = 3s = {v['y']:g}","z":f"z = xy = {v['z']:g}"}
    for key,(xx,yy) in positions.items():
        ax.text(xx,yy,texts[key],ha="center",va="center",bbox=dict(boxstyle="round,pad=.5",fc="#eaf2f7",ec="#68879a"))
    for p1,p2,label,col,dy in [("s","x",f"dx/ds = {v['dx_ds']:g}","#177e89",.15),
                              ("s","y",f"dy/ds = {v['dy_ds']:g}","#b85c38",-.15),
                              ("x","z",f"dz/dx = {v['dz_dx']:g}","#177e89",.15),
                              ("y","z",f"dz/dy = {v['dz_dy']:g}","#b85c38",-.15)]:
        A=np.asarray(positions[p1]);B=np.asarray(positions[p2])
        ax.add_patch(FancyArrowPatch(A,B,arrowstyle="-|>",mutation_scale=14,lw=1.8,color=col,shrinkA=38,shrinkB=42))
        M=(A+B)/2;ax.text(M[0],M[1]+dy,label,ha="center",va="center",color=col,fontsize=10)
    ax.set_title(f"Two path contributions: {v['via_x']:g} + {v['via_y']:g} = {v['total']:g}",pad=14)
    save(fig,"10-two-paths.png")
    return [str(p) for p in sorted(output.glob("*.png"))]
