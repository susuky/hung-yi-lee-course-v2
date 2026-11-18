"""Numerical companion to the Minecraft gradient-descent demonstration."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
H = np.array([[2.0, 1.8], [1.8, 2.0]], dtype=np.float64)
def loss(x, y, cross=1.8):
    return 10 + x*x + y*y + cross*x*y - 1.5*x - 1.5*y
def gradient(x, y):
    return np.array([2*x + 1.8*y - 1.5, 1.8*x + 2*y - 1.5])
def plot_points():
    fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
    grid = np.linspace(-0.28, 1.28, 241)
    xx, yy = np.meshgrid(grid, grid)
    cs = ax.contour(xx, yy, loss(xx, yy),
                    levels=[9.45, 9.5, 9.8, 10, 10.4, 10.8, 11.5],
                    colors="#a7b5c0", linewidths=0.9)
    ax.clabel(cs, inline=True, fontsize=9)
    colors = {"x": "#2576a9", "y": "#a05a20", "diagonal": "#c13b47"}
    for endpoint, color in [((1,0), colors["x"]), ((0,1), colors["y"]),
                            ((1,1), colors["diagonal"])]:
        ax.annotate("", xy=endpoint, xytext=(0,0),
                    arrowprops=dict(arrowstyle="->", color=color, lw=2.6))
    points = [((0,0),"Start\nL = 10",(-22,-39),"#23374b"),
              ((1,0),"x only\nL = 9.5",(10,-11),colors["x"]),
              ((0,1),"y only\nL = 9.5",(-15,12),colors["y"]),
              ((1,1),"Both, s = 1\nL = 10.8",(8,8),colors["diagonal"]),
              ((.5,.5),"Both, s = 0.5\nL = 9.45",(15,-39),"#218663")]
    for (x,y),label,offset,color in points:
        ax.scatter([x],[y],s=65,c=color,zorder=4)
        ax.annotate(label,(x,y),xytext=offset,textcoords="offset points",
                    fontsize=11,color=color,weight="bold",bbox=dict(facecolor="white",edgecolor="none",alpha=.92,pad=1.2))
    ax.set(xlim=(-.28,1.28),ylim=(-.28,1.28),xlabel="x",ylabel="y",
           title="Compare the actual endpoints")
    ax.set_aspect("equal");ax.spines[["top","right"]].set_visible(False)
    return fig
def plot_step():
    fig,ax=plt.subplots(figsize=(9,5.5),constrained_layout=True)
    s=np.linspace(0,1.1,301)
    ax.plot(s,loss(s,s),color="#245d83",lw=2.7,label=r"Actual: $10-3s+3.8s^2$")
    ax.plot(s,10-3*s,color="#a66129",lw=2,ls="--",label=r"Linear model: $10-3s$")
    ax.axhline(10,color="#71808d",lw=1)
    for step,offset in [(0,(-4,10)),(.5,(-8,14)),(1,(5,8))]:
        val=float(loss(step,step));ax.scatter(step,val,c="#245d83",zorder=4,s=50)
        ax.annotate(f"s = {step:g}\nL = {val:g}",(step,val),xytext=offset,
                    textcoords="offset points",fontsize=10,bbox=dict(facecolor="white",edgecolor="none",alpha=.92,pad=1.2))
    crossing=3/3.8
    ax.axvline(crossing,color="#778692",lw=1,ls=":")
    ax.annotate(r"$s=3/3.8$",(crossing,7.05),xytext=(5,0),
                textcoords="offset points",fontsize=11)
    ax.set(xlabel="Coordinate step s  (x = y = s)",ylabel="Loss",
           xlim=(-.025,1.11),ylim=(6.6,11.6),
           title="A longer step can pass the descending region")
    ax.legend(loc="lower left",frameon=False)
    ax.spines[["top","right"]].set_visible(False)
    return fig
def calculations():
    points=[(0,0),(1,0),(0,1),(1,1),(.5,.5)]
    g=gradient(0,0)
    steps=[]
    for eta in [2/3,1/3,1/6,5/19]:
        v=-eta*g
        linear=10+g@v;quadratic=.5*v@H@v
        steps.append(dict(eta=eta,endpoint=v.tolist(),loss=float(loss(*v)),
                          linear_prediction=float(linear),quadratic_term=float(quadratic)))
    return dict(formula="10 + x^2 + y^2 + 1.8*x*y - 1.5*x - 1.5*y",
                start=[0,0],gradient=g.tolist(),hessian=H.tolist(),
                eigenvalues=np.linalg.eigvalsh(H).tolist(),
                descent_eta_upper=2/3.8,descent_s_upper=3/3.8,
                points=[dict(x=x,y=y,loss=float(loss(x,y))) for x,y in points],
                steps=steps,
                cross_term_cases=[dict(cross=c,axis_loss=float(loss(1,0,c)),
                                      diagonal_loss=float(loss(1,1,c))) for c in [0,.5,1,1.8]])
def main():
    out=ROOT/"experiments/output/minecraft-gradient-descent-2016"
    figs=ROOT/"assets/diagrams/minecraft-gradient-descent-2016"
    out.mkdir(parents=True,exist_ok=True);figs.mkdir(parents=True,exist_ok=True)
    data=calculations()
    for name,fn in [("coordinate-endpoints",plot_points),("step-length",plot_step)]:
        fig=fn();fig.savefig(figs/(name+".png"),dpi=150);plt.close(fig)
    (out/"results.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(data,ensure_ascii=False))
if __name__=="__main__":
    main()
