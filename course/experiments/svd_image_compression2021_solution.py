"""2021 HW6 SVD image-compression companion.

Examples:
    python svd_image_compression2021_solution.py Figure1.png --out svd-output
    python svd_image_compression2021_solution.py photo.png --ks 1,5,20 --out my-results

The original task clips to [0,255], then converts with astype(uint8).
"""
from pathlib import Path
import argparse,json
import numpy as np
from PIL import Image

def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"),dtype=np.uint8)

def approx_error(original,reconstruction):
    difference=np.asarray(original,dtype=float)-np.asarray(reconstruction,dtype=float)
    return float(np.sqrt(np.mean(difference*difference))/255)

def decompose(imArr):
    return [np.linalg.svd(imArr[:,:,ch].astype(float),full_matrices=False) for ch in range(3)]

def from_factors(factors,K):
    if int(K)!=K or K<0:raise ValueError("K must be a nonnegative integer")
    raw=[]
    for U,s,Vh in factors:
        k=min(int(K),len(s));raw.append((U[:,:k]*s[:k])@Vh[:k,:])
    return np.stack(raw,axis=-1)

def svd_compress(imArr,K=50):
    return np.clip(from_factors(decompose(imArr),K),0,255).astype(np.uint8)

def compress_many(imArr,ks):
    factors=decompose(imArr);outputs=[];records=[]
    for K in ks:
        raw=from_factors(factors,K);clipped=np.clip(raw,0,255);out=clipped.astype(np.uint8)
        k=min(int(K),min(imArr.shape[:2]))
        outputs.append(out)
        records.append(dict(requested_k=int(K),k=k,raw_error=approx_error(imArr,raw),clipped_error=approx_error(imArr,clipped),official_error=approx_error(imArr,out)))
    return outputs,records,factors

def save_factors(path,factors,K,precision=32):
    if precision not in [32,64]:raise ValueError("precision must be 32 or 64")
    if int(K)!=K or K<0:raise ValueError("K must be a nonnegative integer")
    dtype=np.float32 if precision==32 else np.float64;payload={}
    for ch,(U,s,Vh) in enumerate(factors):
        k=min(int(K),len(s))
        payload[f"U{ch}"]=U[:,:k].astype(dtype)
        payload[f"s{ch}"]=s[:k].astype(dtype)
        payload[f"Vh{ch}"]=Vh[:k,:].astype(dtype)
    np.savez_compressed(path,**payload)

def load_factors(path):
    with np.load(path) as packet:
        factors=[(packet[f"U{ch}"].copy(),packet[f"s{ch}"].copy(),packet[f"Vh{ch}"].copy()) for ch in range(3)]
    raw=np.stack([(U*s)@Vh for U,s,Vh in factors],axis=-1)
    return np.clip(raw,0,255).astype(np.uint8)

def crop_rgb(imArr,x,y,width=640,height=480):
    if any(int(v)!=v or v<0 for v in [x,y]) or width<=0 or height<=0:raise ValueError("invalid crop coordinates")
    x,y,width,height=map(int,[x,y,width,height])
    if x+width>imArr.shape[1] or y+height>imArr.shape[0]:raise ValueError("crop rectangle must fit inside image")
    return imArr[y:y+height,x:x+width,:].copy()

def q4_status(imArr,K=5):
    out=svd_compress(imArr,K);h,w=imArr.shape[:2];err=approx_error(imArr,out)
    large=(w>=640 and h>=480) or (w>=480 and h>=640)
    small=(w<=640 and h<=480) or (w<=480 and h<=640)
    return dict(width=w,height=h,k=K,error=err,large_low_error=large and err<=.05,small_high_error=small and err>=.2)

def main():
    parser=argparse.ArgumentParser(description="Run the HW6 SVD compression curve.")
    parser.add_argument("image");parser.add_argument("--out",default="svd-output")
    parser.add_argument("--ks",default="1,5,50,150,400,600,800,1050,1200")
    args=parser.parse_args();ks=[int(v) for v in args.ks.split(",")];out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    A=load_rgb(args.image);images,records,factors=compress_many(A,ks)
    for image,record in zip(images,records):Image.fromarray(image).save(out/f"result_{record['requested_k']}.png")
    save_factors(out/"factors.npz",factors,max(ks),precision=32)
    (out/"results.json").write_text(json.dumps(dict(input=args.image,shape=list(A.shape),cases=records),ensure_ascii=False,indent=2),encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4.5))
    ax.plot([r["k"] for r in records],[r["official_error"] for r in records],marker="o")
    ax.set(xlabel="k",ylabel="normalized RMSE");ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/"curve.png",dpi=160);plt.close(fig)
    print(json.dumps(dict(shape=list(A.shape),cases=records,output=str(out)),ensure_ascii=False))

if __name__=="__main__":main()
