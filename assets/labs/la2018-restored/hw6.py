"""2018 HW6 worked experiment: RGB SVD, all seven ranks, signed G components."""
from pathlib import Path
import sys,json,csv
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

REQUIRED_K=[1,5,50,150,400,1050,1289]

def decompose(path):
    rgb=np.asarray(Image.open(path).convert("RGB"),dtype=np.float64)
    factors=[np.linalg.svd(rgb[:,:,c],full_matrices=False) for c in range(3)]
    return rgb,factors

def reconstruct(factors,k):
    return np.stack([(u[:,:k]*s[:k])@vt[:k,:] for u,s,vt in factors],axis=-1)

def error_rows(rgb,factors,ks=REQUIRED_K):
    m,n,_=rgb.shape
    total=float(np.sum(rgb*rgb))
    rows=[]
    for k in ks:
        squared=sum(float(s[k:]@s[k:]) for u,s,vt in factors)
        rows.append(dict(k=k,Frobenius=float(np.sqrt(squared)),
          relative_Frobenius=float(np.sqrt(squared/total)),
          RMSE=float(np.sqrt(squared/rgb.size)),
          scalar_compression_ratio=m*n/(k*(m+n+1))))
    return rows

def numerical_rank(s,shape):
    tolerance=max(shape)*np.finfo(np.float64).eps*s[0]
    return int(np.sum(s>tolerance)),float(tolerance)

def save_outputs(rgb,factors,folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    rows=error_rows(rgb,factors)
    with (folder/"errors.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    fig,ax=plt.subplots(figsize=(8,4),constrained_layout=True)
    ax.plot([r["k"] for r in rows],[r["relative_Frobenius"] for r in rows],"o-")
    ax.set(xlabel="rank k per channel",ylabel="relative Frobenius error")
    fig.savefig(folder/"error.png",dpi=160);plt.close(fig)
    u,s,vt=factors[1]
    parts=[s[i]*np.outer(u[:,i],vt[i]) for i in range(5)]
    vmax=max(float(np.max(np.abs(p))) for p in parts)
    fig,axes=plt.subplots(2,3,figsize=(13,6),constrained_layout=True)
    for i,ax in enumerate(axes.flat):
        if i<5:
            im=ax.imshow(parts[i],cmap="RdBu_r",vmin=-vmax,vmax=vmax)
            ax.set_title("G component A"+str(i+1))
        else:
            ax.imshow(sum(parts),cmap="gray",vmin=0,vmax=255)
            ax.set_title("G reconstruction k=5")
        ax.axis("off")
    fig.colorbar(im,ax=list(axes.flat)[:5],shrink=.7,label="signed contribution")
    fig.savefig(folder/"green-components.png",dpi=160);plt.close(fig)
    for k in [1,5,10,50,150,400]:
        rec=reconstruct(factors,k)
        Image.fromarray(np.clip(np.rint(rec),0,255).astype(np.uint8)).save(folder/("rgb-k"+str(k)+".png"))
    rank,tol=numerical_rank(factors[0][1],rgb.shape[:2])
    summary={"shape":list(rgb.shape),"R_rank":rank,"R_tolerance":tol,
      "R_smallest_singular_value":float(factors[0][1][-1]),"errors":rows}
    (folder/"results.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    return summary

def main():
    rgb,factors=decompose(sys.argv[1])
    folder=sys.argv[2] if len(sys.argv)>2 else "hw6-output"
    print(json.dumps(save_outputs(rgb,factors,folder),indent=2))

if __name__=="__main__":
    main()
