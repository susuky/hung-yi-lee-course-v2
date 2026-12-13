"""VQ lookup scores, soft assignments and reconstruction gradients.
Run from the project root:
  .qa/torch-env/Scripts/python.exe experiments/autoencoder_english2021_vq.py
All vectors and plots in this file are a small teaching example.
"""
from pathlib import Path
from fractions import Fraction
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/autoencoder-english2021"
FIG = ROOT / "assets/figures/autoencoder-english2021"
QUERY = np.array([0.9, 0.2], dtype=np.float64)
BOOK = np.array([[1., 0.], [10., 0.], [0., 1.]], dtype=np.float64)
UNIT_BOOK = BOOK[[0, 2]]
TARGET = np.array([0.8, 0.4], dtype=np.float64)

def soft_output(query, temperature=1.0):
    scores = 2 * (UNIT_BOOK @ np.asarray(query)) - (UNIT_BOOK ** 2).sum(axis=1)
    shifted = (scores - scores.max()) / temperature
    weights = np.exp(shifted)
    weights /= weights.sum()
    return weights @ UNIT_BOOK, weights

def hard_output(query):
    index = np.square(UNIT_BOOK - np.asarray(query)).sum(axis=1).argmin()
    return UNIT_BOOK[index].copy()

def reconstruction_loss(output):
    return float(np.square(np.asarray(output) - TARGET).sum() / 2)

def finite_difference(function, point, h=1e-6):
    derivatives = []
    for axis in range(len(point)):
        offset = np.zeros_like(point)
        offset[axis] = h
        derivatives.append((function(point + offset)-function(point-offset))/(2*h))
    return np.array(derivatives)

def soft_analytic_gradient(query, temperature=1.0):
    output, weights = soft_output(query, temperature)
    a = float(weights[0])
    derivative_a = (2 / temperature) * a * (1-a)
    derivative_loss_a = 2*a - 1.4
    return derivative_loss_a * derivative_a * np.array([1., -1.])

def torch_gradient(query, mode, temperature=1.0):
    q = torch.tensor(query, dtype=torch.float64, requires_grad=True)
    book = torch.tensor(UNIT_BOOK, dtype=torch.float64)
    target = torch.tensor(TARGET, dtype=torch.float64)
    if mode == "soft":
        scores = 2 * (book @ q) - book.square().sum(dim=1)
        output = torch.softmax(scores / temperature, dim=0) @ book
    elif mode == "straight_through":
        nearest = book[(book-q).square().sum(dim=1).argmin()]
        output = q + (nearest - q).detach()
    else:
        raise ValueError(mode)
    loss = (output-target).square().sum()/2
    loss.backward()
    return {"output": output.detach().numpy().tolist(),
            "loss": float(loss.detach()), "gradient": q.grad.numpy().tolist()}

def calculate():
    dots = BOOK @ QUERY
    distances = np.square(BOOK - QUERY).sum(axis=1)
    scores = 2*dots - np.square(BOOK).sum(axis=1)
    exact_q = [Fraction(9,10), Fraction(1,5)]
    exact_d = [sum((a-Fraction(int(b)))**2 for a,b in zip(exact_q,e)) for e in BOOK]
    lookup = {"query": QUERY.tolist(), "codebook": BOOK.tolist(),
              "dot_products": dots.tolist(), "squared_distances": distances.tolist(),
              "exact_squared_distances": [str(x) for x in exact_d],
              "corrected_scores": scores.tolist(),
              "dot_winner_1_based": int(dots.argmax())+1,
              "distance_winner_1_based": int(distances.argmin())+1,
              "score_winner_1_based": int(scores.argmax())+1}
    soft = []
    for temperature in [1., 0.2, 0.05]:
        row = torch_gradient(QUERY, "soft", temperature)
        manual = soft_analytic_gradient(QUERY, temperature)
        numeric = finite_difference(lambda q:reconstruction_loss(soft_output(q,temperature)[0]), QUERY)
        row.update(temperature=temperature, weights=soft_output(QUERY,temperature)[1].tolist(),
                   manual_gradient=manual.tolist(), finite_difference=numeric.tolist(),
                   analytic_autograd_difference=float(np.max(np.abs(manual-np.array(row["gradient"])))))
        soft.append(row)
    hard = {"output": hard_output(QUERY).tolist(),
            "loss": reconstruction_loss(hard_output(QUERY)),
            "finite_difference": finite_difference(lambda q:reconstruction_loss(hard_output(q)),QUERY).tolist()}
    straight = torch_gradient(QUERY,"straight_through")
    boundary = [{"temperature":t, "query":[0.5,0.5],
                 **torch_gradient(np.array([0.5,0.5]),"soft",t)}
                for t in [1.,0.2,0.05]]
    return {"description":"Self-created VQ teaching example; fixed codebook and identity decoder; reconstruction loss = half squared L2.",
            "lookup":lookup,"unit_codebook":UNIT_BOOK.tolist(),"target":TARGET.tolist(),
            "soft":soft,"hard":hard,"straight_through":straight,"boundary":boundary}

def save_plot(fig, name):
    fig.savefig(FIG / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

def draw_figures(result):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":12,
                         "axes.spines.top":False,"axes.spines.right":False,
                         "axes.titlesize":15,"axes.labelsize":12})
    names = [r"$e_1=(1,0)$",r"$e_2=(10,0)$",r"$e_3=(0,1)$"]
    fig, axes = plt.subplots(1,2,figsize=(11.4,4.5),layout="constrained")
    for ax,key,title,winner in [
        (axes[0],"dot_products","Largest dot product",1),
        (axes[1],"squared_distances","Smallest squared distance",0)]:
        values=result["lookup"][key]
        colors=["#c7d2e0"]*3; colors[winner]="#087f8c"
        bars=ax.bar(names,values,color=colors,width=.58)
        ax.bar_label(bars,labels=[f"{x:.2f}" for x in values],padding=5,fontsize=13)
        ax.set_title(title,pad=13); ax.set_ylim(0,max(values)*1.19)
        ax.set_ylabel("Score" if key=="dot_products" else "Squared distance")
        ax.grid(axis="y",alpha=.18);ax.set_axisbelow(True)
    fig.suptitle(r"Same query $q=(0.9,0.2)$, different chosen code",fontsize=17)
    save_plot(fig,"01-dot-versus-distance.png")

    qx=np.linspace(-.5,1.5,1201)
    temperatures=[1.,.2,.05]
    colors=["#1d4ed8","#c45c0b","#087f8c"]
    fig,ax=plt.subplots(figsize=(10.4,4.8),layout="constrained")
    for t,color in zip(temperatures,colors):
        a=1/(1+np.exp(-2*(qx-.5)/t))
        ax.plot(qx,a,label=f"Soft, T={t:g}",color=color,lw=2.3)
    ax.plot(qx,np.where(qx>=.5,1.,0.),label="Hard nearest code",color="#1f2937",lw=2,ls="--")
    ax.axvline(.5,color="#94a3b8",lw=1,ls=":")
    ax.set(xlabel=r"Query $q_x$  (with $q_y=0.5$ fixed)",
           ylabel=r"Decoder input: first coordinate",ylim=(-.05,1.05),
           title="Soft weights become a sharp switch near the boundary")
    ax.legend(loc="upper left",frameon=False);ax.grid(alpha=.15)
    save_plot(fig,"02-soft-hard-output.png")

    fig,axes=plt.subplots(1,2,figsize=(12.4,4.7),layout="constrained")
    for t,color in zip(temperatures,colors):
        a=1/(1+np.exp(-2*(qx-.5)/t))
        grad=(2*a-1.4)*(2/t)*a*(1-a)
        axes[0].plot(qx,grad,label=f"T={t:g}",color=color,lw=2)
        axes[0].scatter([.5],[-.2/t],color=color,s=35,zorder=4)
    axes[0].set_title("Soft lookup: exact derivative")
    axes[0].legend(frameon=False);axes[0].set_ylabel(r"$\partial L/\partial q_x$")
    axes[1].plot(qx,np.zeros_like(qx),label="Hard: exact, off the boundary",color="#1f2937",lw=2)
    axes[1].plot(qx,np.where(qx>=.5,.2,-.8),label="Straight-through rule",color="#7c3aed",ls="--",lw=2.2)
    axes[1].scatter([.5],[0],s=65,facecolor="white",edgecolor="#1f2937",zorder=5)
    axes[1].set_title("Hard lookup: two backward rules")
    axes[1].set_ylim(-1,.4);axes[1].legend(loc="upper left",frameon=False,fontsize=10.5)
    for ax in axes:
        ax.axvline(.5,color="#94a3b8",lw=1,ls=":");ax.grid(alpha=.15)
        ax.set_xlabel(r"Query $q_x$  (with $q_y=0.5$ fixed)")
    fig.suptitle(r"Identity decoder; target $(0.8,0.4)$; $L=\frac{1}{2}\|z-y\|^2$",fontsize=16)
    save_plot(fig,"03-lookup-gradients.png")

def main():
    OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    result=calculate();draw_figures(result)
    result["figures"]=[str((FIG/name).relative_to(ROOT)).replace("\\","/") for name in
                      ["01-dot-versus-distance.png","02-soft-hard-output.png","03-lookup-gradients.png"]]
    (OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=="__main__":
    main()
