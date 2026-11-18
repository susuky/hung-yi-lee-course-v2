"""Render separate teaching figures from saved GAN mechanism results."""
from pathlib import Path
import hashlib,json,math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/"experiments/output/gan-evaluation-conditional/mechanism-examples.json"
FIG=ROOT/"assets/diagrams/gan-evaluation-conditional"
OUT=ROOT/"experiments/output/gan-evaluation-conditional/single-figure-manifest.json"
source_sha=hashlib.sha256(SOURCE.read_bytes()).hexdigest()
data=json.loads(SOURCE.read_text(encoding="utf-8"));g=data["groups"]
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,
                     "svg.fonttype":"none","figure.dpi":150})
blue,orange,purple="#297c8b","#d06d37","#805aad"
artifacts=[]
def save(fig,name,scope):
    FIG.mkdir(parents=True,exist_ok=True)
    fig.tight_layout()
    for ext in ["png","svg"]:
        path=FIG/(name+"."+ext)
        fig.savefig(path,dpi=170,bbox_inches="tight")
        artifacts.append({"path":path.relative_to(ROOT).as_posix(),"scope":scope,
                          "bytes":path.stat().st_size,"sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
    plt.close(fig)

item=g["fid"]["noncommuting"]
fig,ax=plt.subplots(figsize=(6.4,5.1))
theta=np.linspace(0,2*np.pi,300);circle=np.stack([np.cos(theta),np.sin(theta)])
for mean,cov,label,color in [(item["mean_real"],item["covariance_real"],"Real",blue),
                              (item["mean_generated"],item["covariance_generated"],"Generated",orange)]:
    eigenvalues,vectors=np.linalg.eigh(cov)
    root=(vectors*np.sqrt(eigenvalues))@vectors.T
    curve=np.asarray(mean)[:,None]+root@circle
    ax.plot(curve[0],curve[1],label=label,color=color,lw=2)
    ax.scatter(*mean,color=color,s=40,zorder=3)
ax.set(title=f"Different covariance directions\nGaussian FID = {item['fid']:.6f}",xlabel="Feature 1",ylabel="Feature 2")
ax.set_aspect("equal",adjustable="datalim");ax.grid(alpha=.2);ax.legend()
save(fig,"math-fid-noncommuting","Noncommuting Gaussian covariance example.")

item=g["same_moments_transport"];r=np.asarray(item["real"]);q=np.asarray(item["generated"])
fig,ax=plt.subplots(figsize=(6.4,5.3))
for i,j in enumerate(item["best"]["permutation"]):
    ax.plot([r[i,0],q[j,0]],[r[i,1],q[j,1]],"--",color="#929292",lw=1.4)
ax.scatter(r[:,0],r[:,1],s=90,color=blue,label="Axis points",zorder=3)
ax.scatter(q[:,0],q[:,1],s=90,marker="s",color=orange,label="Corner points",zorder=3)
ax.set(title=f"Same mean and sample covariance: 4/3 I\nFID = 0; exact W1 = {item['equal_mass_w1']:.6f}",
       xlim=(-1.85,1.85),ylim=(-1.85,1.85),xlabel="Feature 1",ylabel="Feature 2")
ax.set_aspect("equal");ax.grid(alpha=.2)
ax.legend(loc="upper center",bbox_to_anchor=(.5,-.16),ncol=2)
save(fig,"math-fid-same-moments","Four equal-mass axis points vs four corners; one optimal pairing.")

fig,axes=plt.subplots(1,2,figsize=(9,4.3))
for ax,key,title in zip(axes,["real_joint","wrong_pair_joint"],["Correct pairs","Swapped pairs"]):
    joint=np.asarray(g["conditioning"][key])
    ax.imshow(joint,vmin=0,vmax=.5,cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j,i,f"{joint[i,j]:.1f}",ha="center",va="center",fontsize=20,
                    color="white" if joint[i,j]>.25 else "#253847")
    ax.set(xticks=[0,1],yticks=[0,1],xlabel="Output y",ylabel="Condition c",
           title=f"{title}: accuracy {np.trace(joint):.0%}")
save(fig,"math-conditional-joint","Joint distributions with identical output marginals and opposite pairing accuracy.")

p=g["pix2pix"];A=np.asarray(p["patch_matrix"]);bias=np.asarray(p["patch_bias"])
target=np.asarray(p["target_pixels"]);current=np.asarray(p["generated_pixels"])
def loss(first,lam):
    y=np.array([first,current[1]]);z=A@y+bias
    return float(np.logaddexp(0,-z).mean()+lam*np.abs(y-target).mean())
fig,ax=plt.subplots(figsize=(9,4.8))
xs=np.linspace(-.4,1.2,241)
for row,color in zip(p["rows"],[blue,orange,purple]):
    lam=row["lambda_l1"]
    assert abs(loss(current[0],lam)-row["total"])<1e-12
    ax.plot(xs,[loss(x,lam) for x in xs],color=color,lw=2,label=f"lambda = {lam:g}")
    ax.scatter(current[0],row["total"],s=45,color=color,zorder=3)
ax.axvline(target[0],color="#777777",ls=":",label="Target first pixel = 0")
ax.set(title="Fixed two-patch critic plus mean L1\nSecond pixel = 0.6; dot = current first pixel 0.2",
       xlabel="Generated first pixel",ylabel="Generator loss")
ax.grid(alpha=.2);ax.legend(loc="upper right",ncol=2)
save(fig,"math-patch-gradient","Three L1 weights change the loss slope at the same generated first pixel.")

assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==source_sha
manifest={"source":SOURCE.relative_to(ROOT).as_posix(),"source_sha256":source_sha,
          "script":Path(__file__).relative_to(ROOT).as_posix(),
          "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          "numeric_groups_recomputed":False,"training_rerun":False,"figures":artifacts}
OUT.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps(manifest,ensure_ascii=False))
print("manifest_sha256="+hashlib.sha256(OUT.read_bytes()).hexdigest())
