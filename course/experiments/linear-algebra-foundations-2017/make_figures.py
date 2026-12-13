"""Plots for the linear algebra examples; all figures are generated from numbers."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from PIL import Image

BLUE="#23659b";TEAL="#0b827c";RED="#c4483f";GOLD="#b98315";GRAY="#68747b"
plt.rcParams.update({"font.size":11,"axes.titlesize":13,"axes.labelsize":11,
    "figure.facecolor":"white","axes.spines.top":False,"axes.spines.right":False,
    "savefig.facecolor":"white","font.family":"DejaVu Sans"})

def arr(x):return np.asarray(x,dtype=float)
def plane(ax,lim=4):
    ax.axhline(0,color="#aab2b7",lw=.7);ax.axvline(0,color="#aab2b7",lw=.7)
    ax.set_aspect("equal");ax.set_xlim(-lim,lim);ax.set_ylim(-lim,lim)
    ax.set_xlabel("$x_1$");ax.set_ylabel("$x_2$");ax.grid(alpha=.15)
def arrow(ax,start,end,color,label=None,offset=(5,5)):
    start=arr(start);end=arr(end)
    ax.annotate("",xy=end,xytext=start,arrowprops={"arrowstyle":"->","color":color,"lw":2.1})
    if label:ax.annotate(label,xy=end,xytext=offset,textcoords="offset points",color=color)

def make_figures(r,outdir="figures"):
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True);manifest=[]
    def save(fig,name,description):
        path=outdir/(name+".png");fig.savefig(path,dpi=150);plt.close(fig)
        with Image.open(path) as im:size=list(im.size)
        manifest.append({"name":name,"path":str(path),"size":size,"description":description})
    # 1. Outer-product sum.
    p=r["products"];mats=[*arr(p["outer_terms"]),arr(p["AB"])]
    fig,axs=plt.subplots(1,4,figsize=(11,3.1),layout="constrained")
    for i,(ax,m) in enumerate(zip(axs,mats)):
        ax.imshow(m,cmap="RdBu",vmin=-5,vmax=5)
        for ij in np.ndindex(m.shape):ax.text(ij[1],ij[0],f"{(0. if m[ij]==0 else m[ij]):g}",ha="center",va="center",fontsize=17,color=("white" if abs(m[ij])>=3.5 else "black"))
        ax.set_xticks([0,1],["column 1","column 2"]);ax.set_yticks([0,1],["row 1","row 2"])
        ax.set_title(f"term {i+1}" if i<3 else "sum = AB")
    save(fig,"outer-product-sum","Three column-row outer products add to the matrix product.")
    # 2. A linear combination.
    fig,ax=plt.subplots(figsize=(6,4.8),layout="constrained");plane(ax,5)
    arrow(ax,[0,0],[2,1],GRAY,"$a_1$",offset=(-15,-19));arrow(ax,[0,0],[1,2],GRAY,"$a_2$")
    arrow(ax,[0,0],[4,2],BLUE,"$2a_1=(4,2)$")
    arrow(ax,[4,2],[3,0],GOLD,"$-a_2$",offset=(18,20))
    arrow(ax,[0,0],[3,0],TEAL,"$2a_1-a_2=(3,0)$",offset=(4,-20))
    ax.set_title("Ax adds scaled columns")
    save(fig,"column-combination","Two columns, their weighted steps and the resulting vector.")
    # 3. Number of solutions.
    fig,axs=plt.subplots(1,3,figsize=(11,3.6),layout="constrained");grid=np.linspace(-1,2,150)
    for ax in axs:
        ax.plot(grid,1-grid,color=BLUE,lw=2,label="$x_1+x_2=1$")
        ax.set_xlim(-1,2);ax.set_ylim(-1,2);ax.set_aspect("equal");ax.grid(alpha=.2)
        ax.set_xlabel("$x_1$");ax.set_ylabel("$x_2$")
    axs[0].plot(grid,grid,color=RED);axs[0].scatter([.5],[.5],c=TEAL);axs[0].set_title("One: also $x_1-x_2=0$")
    axs[1].plot(grid,1-grid,color=GOLD,ls="--",lw=2);axs[1].set_title("Infinitely many: same line")
    axs[2].plot(grid,1.5-grid,color=RED,lw=2);axs[2].set_title("None: distinct parallel lines")
    save(fig,"solution-cases","A point, a whole line, or no intersection.")
    # 4. Norm unit balls.
    theta=np.linspace(0,2*np.pi,400);circle=np.array([np.cos(theta),np.sin(theta)])
    fig,ax=plt.subplots(figsize=(5.5,5),layout="constrained");plane(ax,1.45)
    ax.plot([1,0,-1,0,1],[0,1,0,-1,0],color=GOLD,lw=2,label="$\\ell_1=1$")
    ax.plot(*circle,color=BLUE,lw=2,label="$\\ell_2=1$")
    ax.plot([-1,1,1,-1,-1],[-1,-1,1,1,-1],color=TEAL,lw=2,label="$\\ell_\\infty=1$")
    ax.legend(loc="lower center",bbox_to_anchor=(.5,-.23),ncols=3);ax.set_title("Same word 'length', different unit balls")
    save(fig,"norm-unit-balls","Diamond, circle and square for l1, l2 and infinity norms.")
    # 5. Projection and residual.
    g=r["geometry"];a=arr(g["projection_direction"]);y=arr(g["projection_target"]);pr=arr(g["projection"])
    fig,ax=plt.subplots(figsize=(6,5),layout="constrained");plane(ax,4)
    ax.plot([-2,2],[-4,4],color=GRAY,ls="--",label="span(a)")
    arrow(ax,[0,0],y,BLUE,"$y=(3,1)$")
    arrow(ax,[0,0],pr,TEAL,"$p=(1,2)$",offset=(-50,10))
    arrow(ax,pr,y,RED,"$r=(2,-1)$",offset=(-15,22))
    ax.set_title("$a^T r=0$: the remaining error is perpendicular")
    ax.legend(loc="lower right")
    save(fig,"projection-residual","Projection of (3,1) onto span((1,2)) and its perpendicular residual.")
    # 6. Determinant geometry, source example.
    fig,ax=plt.subplots(figsize=(6,5),layout="constrained")
    v=np.array([1.,3.]);w=np.array([3.,2.])
    ax.add_patch(Polygon([[0,0],v,v+w,w],facecolor=BLUE,alpha=.18,edgecolor=BLUE,lw=2))
    arrow(ax,[0,0],v,BLUE,"$(1,3)$",offset=(-45,10));arrow(ax,[0,0],w,TEAL,"$(3,2)$")
    ax.text(2.65,3.5,"area = 7\n det = -7",ha="center",fontsize=16)
    ax.annotate("(4,5)",xy=v+w,xytext=(5,5),textcoords="offset points")
    ax.set_aspect("equal");ax.set_xlim(-.5,5);ax.set_ylim(-.5,6);ax.grid(alpha=.2)
    ax.set_xlabel("$x_1$");ax.set_ylabel("$x_2$");ax.set_title("CS229: area and orientation")
    save(fig,"determinant-area","Original CS229 numeric example with signed determinant -7 and area 7.")
    # 7. Eigenvalue geometry.
    H=arr(r["eigen"]["H"])
    fig,axs=plt.subplots(1,2,figsize=(9,4.2),layout="constrained")
    for ax in axs:plane(ax,3.5)
    axs[0].plot(*circle,color=BLUE);axs[0].set_title("Unit circle")
    axs[1].plot(*(H@circle),color=TEAL,lw=2);axs[1].plot(*circle,color=GRAY,alpha=.35);axs[1].set_title("$H=[[2,1],[1,2]]$")
    for q,l,col in [(np.array([1,1])/np.sqrt(2),3,BLUE),(np.array([1,-1])/np.sqrt(2),1,RED)]:
        arrow(axs[0],[0,0],q,col);arrow(axs[1],[0,0],l*q,col,f"$\\lambda={l}$")
    save(fig,"eigen-circle-ellipse","The symmetric matrix scales two perpendicular eigen-directions by 3 and 1.")
    # 8. Nilpotent rank counterexample.
    N=arr(r["eigen"]["nilpotent"]);pts=circle[:,::8]
    fig,axs=plt.subplots(1,2,figsize=(9,4.1),layout="constrained")
    for ax in axs:plane(ax,1.4)
    axs[0].scatter(*pts,c=np.arange(pts.shape[1]),cmap="hsv",s=24)
    axs[1].scatter(*(N@pts),c=np.arange(pts.shape[1]),cmap="hsv",s=24)
    axs[0].set_title("Input circle");axs[1].set_title("$N(x_1,x_2)=(x_2,0)$\nrank 1; eigenvalues 0, 0")
    save(fig,"nilpotent-rank","A matrix with all-zero eigenvalues can still map onto a one-dimensional line.")
    # 9. SVD rotation/stretch/rotation in 2D.
    angle1=np.deg2rad(30);angle2=np.deg2rad(-20)
    rot=lambda t:np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    V=rot(angle1);U=rot(angle2);D=np.diag([3.,1.])
    transforms=[np.eye(2),V.T,D@V.T,U@D@V.T]
    titles=["input","apply $V^T$","apply $\\Sigma$","apply $U$"]
    fig,axs=plt.subplots(1,4,figsize=(12,3.5),layout="constrained")
    for ax,M,title in zip(axs,transforms,titles):
        plane(ax,3.4);ax.plot(*(M@circle),color=TEAL,lw=1.7)
        arrow(ax,[0,0],M@np.array([1.,0.]),BLUE);arrow(ax,[0,0],M@np.array([0.,1.]),RED)
        ax.set_title(title)
    save(fig,"svd-three-maps","A 2D illustration of right rotation, scaling and left rotation; arrows keep track of the same inputs.")
    # 10. Quadratic forms.
    qgrid=np.linspace(-2,2,150);xx,yy=np.meshgrid(qgrid,qgrid);xy=np.stack([xx,yy],axis=-1)
    fig,axs=plt.subplots(1,3,figsize=(11,3.6),layout="constrained")
    for ax,name in zip(axs,["PD","PSD","indefinite"]):
        mat=arr(r["eigen"]["forms"][name]["matrix"]);zz=np.einsum("...i,ij,...j->...",xy,mat,xy)
        levels=[.25,1,2,4,8] if name=="PD" else ([.25,1,2,4] if name=="PSD" else [-4,-2,-1,0,1,2,4])
        c=ax.contour(xx,yy,zz,levels=levels,cmap="coolwarm");ax.clabel(c,fontsize=8,colors="#263238")
        ax.set_aspect("equal");ax.set_xlabel("$x_1$");ax.set_ylabel("$x_2$");ax.set_title(name)
    save(fig,"quadratic-form-contours","Positive definite bowls, flat semidefinite directions and an indefinite saddle.")
    # 11. Rayleigh quotient.
    th=np.linspace(-np.pi,np.pi,600);u=np.stack([np.cos(th),np.sin(th)],axis=1)
    vals=np.einsum("bi,ij,bj->b",u,H,u)
    fig,ax=plt.subplots(figsize=(8,3.8),layout="constrained");ax.plot(th/np.pi,vals,color=TEAL,lw=2)
    ax.axhline(3,color=BLUE,ls="--",label="$\\lambda_{max}=3$");ax.axhline(1,color=RED,ls="--",label="$\\lambda_{min}=1$")
    ax.set_xlabel("angle / pi");ax.set_ylabel("$u^T H u$, with $\\|u\\|=1$");ax.set_ylim(.7,3.5)
    ax.legend(ncols=2,loc="upper right");ax.grid(alpha=.2);ax.set_title("Choosing a direction chooses a curvature")
    save(fig,"rayleigh-quotient","Unit-vector quadratic values stay between the minimum and maximum eigenvalues.")
    # 12. Least-squares line.
    ls=r["least_squares_line"];t=arr(ls["t"]);obs=arr(ls["y"]);pred=arr(ls["prediction"]);coef=arr(ls["coefficients"])
    fig,ax=plt.subplots(figsize=(6.5,4.5),layout="constrained");dense=np.linspace(-.2,2.2,100)
    ax.plot(dense,coef[0]+coef[1]*dense,color=BLUE,label="$7/6 + (1/2)t$")
    ax.scatter(t,obs,c=TEAL,s=65,label="observed");ax.scatter(t,pred,c=BLUE,marker="x",s=65,label="fitted")
    for i in range(3):
        ax.plot([t[i],t[i]],[pred[i],obs[i]],color=RED,lw=2)
        ax.annotate(f"{obs[i]-pred[i]:+.3f}",xy=(t[i],(pred[i]+obs[i])/2),xytext=(8,0),textcoords="offset points",color=RED)
    ax.set_xlabel("t");ax.set_ylabel("y");ax.set_ylim(.7,2.6);ax.set_xlim(-.2,2.5);ax.grid(alpha=.2)
    ax.legend(loc="upper left");ax.set_title("Three points, two coefficients: squared error = 1/6")
    save(fig,"least-squares-line","Vertical residuals for the worked intercept-and-slope fit.")
    # 13. Ridge suppresses unstable components.
    rows=r["svd"]["ridge_path"];alphas=np.array([x["alpha"] for x in rows]);x2=np.array([arr(x["x"])[1] for x in rows])
    fig,ax=plt.subplots(figsize=(7,4.2),layout="constrained");ax.loglog(alphas,x2,color=TEAL,lw=2)
    alpha=r["svd"]["ridge_alpha"];value=arr(r["svd"]["ridge_solution"])[1]
    ax.scatter([alpha],[value],color=RED,zorder=3,label=f"selected alpha = {alpha:g}")
    ax.axhline(100,color=BLUE,ls="--",label="undamped x2 = 100")
    ax.set_xlabel("ridge alpha");ax.set_ylabel("fitted second coefficient");ax.grid(alpha=.2,which="both")
    ax.legend(loc="lower left");ax.set_title("Small singular value: damping controls amplification")
    save(fig,"ridge-path","The near-singular example has singular values 1 and 1e-8; ridge changes the second coefficient.")
    # 14. Centered and uncentered PCA.
    pc=r["pca"];data=arr(pc["shifted_data"]);mean=arr(pc["centered"]["mean"])
    fig,axs=plt.subplots(1,3,figsize=(12,4.3),layout="constrained")
    allpts=[data,arr(pc["centered"]["reconstruction"]),arr(pc["uncentered"]["reconstruction"]),np.zeros((1,2))]
    bounds=np.concatenate(allpts);lo=bounds.min(axis=0)-2;hi=bounds.max(axis=0)+2
    for ax in axs:
        ax.scatter(*data.T,c=BLUE,s=46,label="input");ax.scatter([0],[0],c=GRAY,marker="+",s=80)
        ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[1],hi[1]);ax.set_aspect("equal");ax.grid(alpha=.2)
        ax.set_xlabel("$x_1$");ax.set_ylabel("$x_2$")
    axs[0].scatter(*mean,c=RED,marker="x",s=70,label="mean");axs[0].set_title("Input and mean");axs[0].legend(loc="upper left",fontsize=9)
    for ax,name in zip(axs[1:],["centered","uncentered"]):
        fit=pc[name];m=arr(fit["mean"]);d=arr(fit["directions"])[:,0];recon=arr(fit["reconstruction"])
        line=m+np.linspace(-30,30,2)[:,None]*d
        ax.plot(*line.T,color=TEAL,lw=1.5);ax.scatter(*recon.T,c=TEAL,marker="x",s=60)
        for a,b in zip(data,recon):ax.plot([a[0],b[0]],[a[1],b[1]],color=RED,alpha=.65)
        ax.set_title(f"{name}: SSE={fit['squared_error']:.3f}")
    save(fig,"pca-centered-versus-origin","An affine line through the mean and a line constrained to pass through the origin solve different compression objectives.")
    # 15. Rank and reconstruction error.
    rows=pc["rank_sweep"];ks=[x["k"] for x in rows];err=[x["squared_error"] for x in rows]
    fig,axs=plt.subplots(1,2,figsize=(8.5,3.6),layout="constrained")
    axs[0].bar([1,2],arr(pc["centered"]["singular_values"])**2,color=[BLUE,GOLD])
    axs[0].set_xticks([1,2]);axs[0].set_xlabel("component");axs[0].set_ylabel("squared singular value");axs[0].set_title("64 + 4 = 68")
    axs[1].plot(ks,err,"o-",color=TEAL);axs[1].set_xticks(ks);axs[1].set_xlabel("retained components k")
    axs[1].set_ylabel("squared reconstruction error");axs[1].set_title("Error equals discarded energy")
    for k,v in zip(ks,err):axs[1].annotate(f"{v:.0f}",xy=(k,v),xytext=(5,5),textcoords="offset points")
    axs[1].set_ylim(-3,77);axs[1].grid(alpha=.2)
    save(fig,"pca-rank-error","Keeping one component retains 64/68 of centered energy and leaves squared error 4.")
    # 16. Gradient and curvature.
    h=r["gradient_descent"]["history"];path=np.array([arr(x["x"]) for x in h]);loss=[x["loss"] for x in h]
    grid=np.linspace(-3.5,3.5,220);gx,gy=np.meshgrid(grid,grid);gz=2*gx**2+2*gx*gy+2*gy**2
    fig,axs=plt.subplots(1,2,figsize=(10,4.2),layout="constrained")
    axs[0].contour(gx,gy,gz,levels=[.1,.5,1,2,5,10,20,30],colors=GRAY,alpha=.4)
    axs[0].plot(*path.T,"o-",color=TEAL,ms=4);axs[0].set_aspect("equal")
    for j in [0,1,2,5]:
        if j<len(path):axs[0].annotate(str(j),xy=path[j],xytext=(5,5),textcoords="offset points")
    axs[0].set_xlabel("$x_1$");axs[0].set_ylabel("$x_2$");axs[0].set_title("Gradient descent on $x^THx$")
    axs[1].semilogy(range(len(loss)),loss,color=TEAL,marker="o",ms=3);axs[1].grid(alpha=.2)
    axs[1].set_xlabel("update");axs[1].set_ylabel("objective");axs[1].set_title(f"learning rate {r['configuration']['gd_lr']:g}")
    save(fig,"gradient-curvature","The Hessian eigenvalues set different contraction rates along two directions.")
    (outdir/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    return manifest

if __name__=="__main__":
    from core import compute_examples
    print(json.dumps(make_figures(compute_examples()),ensure_ascii=False,indent=2))
