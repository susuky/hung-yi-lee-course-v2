"""DCT, filtering and block quantization for the 2021 HW3 lesson.
The basis is written explicitly; no ready-made DCT routine is used.
"""
from pathlib import Path
import argparse
import json
import math
import numpy as np

LESSON="cosine-transform-homework-2021"
BASE="20261117-sixtythird-cosine-transform2021"
Q_TABLE=np.array([
[16,11,10,16,24,40,51,61],
[12,12,14,19,26,58,60,55],
[14,13,16,24,40,57,69,56],
[14,17,22,29,51,87,80,62],
[18,22,37,56,68,109,103,77],
[24,35,55,64,81,104,113,92],
[49,64,78,87,103,121,120,101],
[72,92,95,98,112,100,103,99]],dtype=float)
COMPUTERPHILE_IMAGE=np.array([
[62,55,55,54,49,48,47,55],
[62,57,54,52,48,47,48,53],
[61,60,52,49,48,47,49,54],
[63,61,60,60,63,65,68,65],
[67,67,70,74,79,85,91,92],
[82,95,101,106,114,115,112,117],
[96,111,115,119,128,128,130,127],
[109,121,127,133,139,141,140,133]],dtype=float)

def integer(value,name,minimum=0):
    if isinstance(value,(bool,np.bool_)) or int(value)!=value or int(value)<minimum:
        raise ValueError(name+" 必須是至少 "+str(minimum)+" 的整數")
    return int(value)

def vector(x):
    x=np.asarray(x,dtype=float)
    if x.ndim!=1 or x.size==0 or not np.isfinite(x).all():
        raise ValueError("輸入必須是非空、有限實數的一維向量")
    return x

def matrix(x):
    x=np.asarray(x,dtype=float)
    if x.ndim!=2 or 0 in x.shape or not np.isfinite(x).all():
        raise ValueError("輸入必須是非空、有限實數的二維矩陣")
    return x

def basis(N):
    N=integer(N,"N",1)
    n=np.arange(N,dtype=float)[:,None]
    k=np.arange(N,dtype=float)[None,:]
    B=np.sqrt(2.0/N)*np.cos(np.pi*(n+0.5)*k/N)
    B[:,0]=1.0/np.sqrt(N)
    return B

def CosineTrans(x,B):
    return np.asarray(B,dtype=float).T @ vector(x)

def InvCosineTrans(a,B):
    return np.asarray(B,dtype=float) @ vector(a)

def CosineTrans2d(B,I):
    return np.asarray(B,dtype=float).T @ matrix(I) @ np.asarray(B,dtype=float)

def InvCosineTrans2d(B,a):
    return np.asarray(B,dtype=float) @ matrix(a) @ np.asarray(B,dtype=float).T

def chosen(indices,N):
    idx=np.asarray(list(indices))
    if idx.size==0:return np.array([],dtype=int)
    if idx.ndim!=1 or not np.isfinite(idx.astype(float)).all():
        raise ValueError("頻率索引需為一維有限整數")
    if not np.equal(idx,np.floor(idx.astype(float))).all():
        raise ValueError("頻率索引需為整數")
    idx=idx.astype(int)
    if np.any(idx<0) or np.any(idx>=N) or len(np.unique(idx))!=len(idx):
        raise ValueError("頻率索引需互異，且落在 0 到 N−1")
    return np.sort(idx)

def top_indices(a,count):
    a=vector(a);count=integer(count,"count")
    if count>len(a):raise ValueError("count 不可超過向量長度")
    return np.sort(np.argsort(-np.abs(a),kind="stable")[:count])

def packet(kind,parameters,arrays,info=None,exact=None):
    return {"kind":kind,"parameters":parameters,
            "arrays":{k:np.asarray(v) for k,v in arrays.items()},
            "info":info or {},"exact":exact or {}}

def basic_basis(N=8):
    B=basis(N);N=len(B)
    raw=np.cos(np.pi*(np.arange(N)[:,None]+.5)*np.arange(N)[None,:]/N)
    return packet("basis",{"N":N},{"B":B,"gram":B.T@B,"raw":raw,
        "raw_gram":raw.T@raw,"indices":np.arange(N)},
        {"gram_max_error":float(np.max(np.abs(B.T@B-np.eye(N))))})

def signal(x,keep=None,top=5,fs=None):
    x=vector(x);N=len(x);B=basis(N);a=B.T@x
    top=integer(top,"top")
    if top>N:raise ValueError("top 不可超過 N")
    selected=top_indices(a,top)
    keep=selected if keep is None else chosen(keep,N)
    mask=np.zeros(N);mask[keep]=1
    retained=a*mask
    xhat=B@retained
    residual=x-xhat
    arrays={"x":x,"a":a,"top_indices":selected,"keep":keep,"mask":mask,
            "retained":retained,"reconstructed":B@a,"filtered":xhat,
            "residual":residual,"frequency":np.arange(N)/(2*N),
            "basis_selected":B[:,selected],"selected_components":B[:,selected]*a[selected],
            "energy":np.array([x@x,a@a,retained@retained,residual@residual]),
            "residual_coordinates_kept":B[:,keep].T@residual}
    if N<=64:
        arrays.update(B=B,gram=B.T@B,projector=B[:,keep]@B[:,keep].T)
    if fs is not None:
        fs=float(fs)
        if not np.isfinite(fs) or fs<=0:raise ValueError("fs 必須為正有限數")
        arrays["frequency_hz"]=arrays["frequency"]*fs
    return packet("signal",{"N":N,"keep":keep.tolist(),"top":top,"fs":fs},arrays,
        {"mean":float(x.mean()),"dc":float(a[0]),"dc_from_mean":float(np.sqrt(N)*x.mean()),
         "roundtrip_max_error":float(np.max(np.abs(B@a-x))),
         "discarded_energy":float(np.sum(a[mask==0]**2)),
         "mse_filtered":float(np.mean(residual**2))})

def sparse_signal(N=16,indices=(0,2,5,11),values=(8,-3,2,1),keep=(0,2)):
    N=integer(N,"N",1);idx=chosen(indices,N);values=vector(values)
    if len(idx)!=len(values):raise ValueError("indices 與 values 長度需相同")
    original_idx=np.asarray(indices,dtype=int)
    a=np.zeros(N);a[original_idx]=values
    out=signal(basis(N)@a,keep,top=len(idx))
    out["kind"]="sparse_signal"
    out["parameters"].update(indices=original_idx.tolist(),values=values.tolist())
    out["arrays"]["given_coefficients"]=a
    return out

def ordinary_cosines(N=1000,frequencies=(40,67,102,280,355),amplitudes=None,phases=None,top=5):
    N=integer(N,"N",1);f=vector(frequencies)
    amplitudes=np.ones(len(f)) if amplitudes is None else vector(amplitudes)
    phases=np.zeros(len(f)) if phases is None else vector(phases)
    if len(f)!=len(amplitudes) or len(f)!=len(phases):
        raise ValueError("frequencies、amplitudes、phases 長度需相同")
    n=np.arange(N)
    components=np.cos(2*np.pi*n[:,None]*f[None,:]/N+phases)*amplitudes
    out=signal(components.sum(axis=1),top=top)
    out["kind"]="ordinary_cosines"
    out["parameters"].update(frequencies=f.tolist(),amplitudes=amplitudes.tolist(),phases=phases.tolist())
    out["arrays"]["ordinary_components"]=components
    fft=np.fft.rfft(out["arrays"]["x"])
    out["arrays"]["fft_real"]=fft.real
    out["arrays"]["fft_imag"]=fft.imag
    return out

def gain_filter(x=(3,1,0,-2),gains=(1,.5,0,-1)):
    x=vector(x);g=vector(gains)
    if len(x)!=len(g):raise ValueError("gains 需與 x 等長")
    B=basis(len(x));a=B.T@x;T=(B*g)@B.T;y=T@x;twice=T@y
    return packet("gain_filter",{"x":x.tolist(),"gains":g.tolist()},
        {"x":x,"B":B,"a":a,"gains":g,"T":T,"filtered":y,"twice":twice,
         "coefficients_once":g*a,"coefficients_twice":g*g*a,
         "idempotence_residual":T@T-T},
        {"is_projection":bool(np.all(np.logical_or(g==0,g==1)))})

def two_dimensional(I=((1,2),(3,4))):
    I=matrix(I);M,N=I.shape;BM=basis(M);BN=basis(N)
    columns=BM.T@I;rows=I@BN;a=columns@BN;recon=BM@a@BN.T
    return packet("two_dimensional",{"shape":[M,N]},
        {"image":I,"BM":BM,"BN":BN,"columns_first":columns,"rows_first":rows,
         "coefficients":a,"reverse_order":BM.T@rows,"reconstructed":recon,
         "energies":np.array([np.sum(I**2),np.sum(a**2)]),"residual":I-recon},
        {"dc":float(a[0,0]),"mean":float(I.mean()),
         "dc_from_mean":float(np.sqrt(M*N)*I.mean())})

def outer_pattern(M=8,N=8,k=1,l=2):
    M=integer(M,"M",1);N=integer(N,"N",1)
    k=integer(k,"k");l=integer(l,"l")
    if k>=M or l>=N:raise ValueError("k、l 需落在各自尺寸內")
    BM=basis(M);BN=basis(N);pattern=np.outer(BM[:,k],BN[:,l])
    return packet("outer_pattern",{"M":M,"N":N,"k":k,"l":l},
        {"vertical":BM[:,k],"horizontal":BN[:,l],"pattern":pattern,
         "coefficients":BM.T@pattern@BN},
        {"frobenius_energy":float(np.sum(pattern**2))})

def zigzag_indices(M,N=None):
    M=integer(M,"M",1);N=M if N is None else integer(N,"N",1)
    pairs=[]
    for d in range(M+N-1):
        diag=[(r,d-r) for r in range(max(0,d-N+1),min(M-1,d)+1)]
        pairs.extend(diag[::-1] if d%2==0 else diag)
    return np.asarray(pairs,dtype=int)

def zigzag_case(A):
    A=matrix(A);idx=zigzag_indices(*A.shape);values=A[idx[:,0],idx[:,1]]
    nonzero=np.flatnonzero(values);last=int(nonzero[-1]) if len(nonzero) else -1
    tokens=[];zeros=0
    for v in values[:last+1]:
        if v==0:zeros+=1
        else:tokens.append([zeros,float(v)]);zeros=0
    return packet("zigzag",{"shape":list(A.shape)},
        {"matrix":A,"indices":idx,"values":values,"nonzero_indices":nonzero},
        {"last_nonzero_index":last,"trailing_zeros":len(values)-last-1,
         "zero_run_value_pairs":tokens,"terminal":"EOB"})

def quantization(values=(-25,-15,-5,5,15,25),steps=(10,10,10,10,10,10)):
    c=vector(values);q=vector(steps)
    if len(q)!=len(c) or np.any(q<=0):raise ValueError("量化步長需為正且與係數等長")
    ratio=c/q;integers=np.rint(ratio);back=integers*q
    return packet("quantization",{"values":c.tolist(),"steps":q.tolist()},
        {"coefficients":c,"steps":q,"ratios":ratio,"integers":integers,
         "dequantized":back,"errors":c-back,"half_step":q/2},
        {"rounding":"np.rint / np.around: nearest, ties to even"})

def block(I=COMPUTERPHILE_IMAGE,scale=1.0,table=None,level=128.0):
    I=matrix(I)
    if I.shape!=(8,8):raise ValueError("此實驗使用 8×8 區塊")
    scale=float(scale);level=float(level)
    if not np.isfinite(scale) or scale<=0 or not np.isfinite(level):
        raise ValueError("scale 需為正有限數，level 需有限")
    table=Q_TABLE if table is None else matrix(table)
    if table.shape!=(8,8) or np.any(table<=0):raise ValueError("量化表需為正值 8×8")
    B=basis(8);Q=table*scale;centered=I-level
    a=B.T@centered@B;q=np.rint(a/Q);ahat=q*Q
    recon=B@ahat@B.T+level
    rounded=np.clip(np.rint(recon),0,255).astype(np.uint8)
    z=zigzag_indices(8)
    e=I-recon;er=I-rounded.astype(float)
    coeff_error=a-ahat
    return packet("block",{"scale":scale,"level":level,"table":table.tolist()},
        {"image":I,"B":B,"centered":centered,"coefficients":a,"Q":Q,
         "quantized":q,"dequantized":ahat,"reconstructed":recon,
         "rounded":rounded,"error":e,"rounded_error":er,"coefficient_error":coeff_error,
         "zigzag_indices":z,"zigzag_values":q[z[:,0],z[:,1]],
         "energies":np.array([np.sum(e**2),np.sum(coeff_error**2)])},
        {"nonzero":int(np.count_nonzero(q)),"nonzero_fraction":float(np.count_nonzero(q)/64),
         "mean_input":float(I.mean()),"mean_reconstructed":float(recon.mean()),
         "dc":float(a[0,0]),"mse_float":float(np.mean(e**2)),
         "mse_rounded":float(np.mean(er**2)),
         "maximum_coefficient_error_ratio":float(np.max(np.abs(coeff_error)/(Q/2)))})

def image_blocks(I,scale=.6,table=None):
    I=matrix(I);H,W=I.shape
    if H%8 or W%8:raise ValueError("影像高度與寬度需為 8 的倍數")
    scale=float(scale);table=Q_TABLE if table is None else matrix(table)
    if not np.isfinite(scale) or scale<=0:raise ValueError("scale 必須為正有限數")
    if table.shape!=(8,8) or np.any(table<=0):raise ValueError("量化表需為正值 8×8")
    B=basis(8);Q=table*scale
    tiles=I.reshape(H//8,8,W//8,8).transpose(0,2,1,3)
    a=B.T@(tiles-128)@B;q=np.rint(a/Q);ahat=q*Q
    recon_tiles=B@ahat@B.T+128
    def merge(a):return a.transpose(0,2,1,3).reshape(H,W)
    recon=merge(recon_tiles);rounded=np.clip(np.rint(recon),0,255).astype(np.uint8)
    error=I-recon;mse=float(np.mean(error**2))
    return packet("image_blocks",{"shape":[H,W],"scale":scale,"table":table.tolist()},
        {"image":I,"coefficients":merge(a),"quantized":merge(q),"Q":Q,
         "reconstructed":recon,"rounded":rounded,
         "block_mse":np.mean((tiles-recon_tiles)**2,axis=(-2,-1))},
        {"nonzero":int(np.count_nonzero(q)),"total":int(I.size),
         "nonzero_fraction":float(np.count_nonzero(q)/I.size),
         "mse_float":mse,"psnr_float":None if mse==0 else float(10*np.log10(255**2/mse)),
         "mse_rounded":float(np.mean((I-rounded.astype(float))**2)),
         "pixel_error_energy":float(np.sum(error**2)),
         "coefficient_error_energy":float(np.sum((a-ahat)**2)),
         "minimum_reconstructed":float(recon.min()),"maximum_reconstructed":float(recon.max())})

def synthetic_image(height=64,width=80,seed=63,noise=0.0):
    H=integer(height,"height",8);W=integer(width,"width",8)
    if H%8 or W%8:raise ValueError("height、width 需為 8 的倍數")
    noise=float(noise)
    if not np.isfinite(noise) or noise<0:raise ValueError("noise 需為非負有限數")
    r,c=np.mgrid[:H,:W]
    I=45+90*c/max(W-1,1)+50*r/max(H-1,1)
    I += 28*np.sin(2*np.pi*c/W)*np.cos(np.pi*r/H)
    I[(r>H//4)&(r<3*H//4)&(c>W//2)&(c<3*W//4)]+=48
    I[(r//4+c//4)%2==0]-=10
    I+=np.random.default_rng(seed).normal(0,noise,(H,W))
    return np.clip(I,0,255)

def quality(I,scales=(.3,.6,1,2,4)):
    I=matrix(I);scales=vector(scales)
    if np.any(scales<=0):raise ValueError("scales 需皆為正數")
    packets=[image_blocks(I,float(s)) for s in scales]
    metrics=np.array([[p["info"]["nonzero_fraction"],p["info"]["mse_float"],
                       p["info"]["mse_rounded"]] for p in packets])
    return packet("quality",{"shape":list(I.shape),"scales":scales.tolist()},
        {"image":I,"scales":scales,"metrics":metrics,
         "reconstructed":np.stack([p["arrays"]["reconstructed"] for p in packets]),
         "rounded":np.stack([p["arrays"]["rounded"] for p in packets])},
        {"metric_columns":["nonzero_fraction","mse_float","mse_rounded"]})

def patterns(N=8,keep=2):
    N=integer(N,"N",2);keep=integer(keep,"keep")
    if keep>N:raise ValueError("keep 不可超過 N")
    r,c=np.mgrid[:N,:N];B=basis(N)
    images=np.stack([40+150*(r+c)/(2*(N-1)),
                     30+200*(c>=N//2),
                     30+200*((r+c)%2)])
    coeff=B.T@images@B
    mask=np.zeros((N,N));mask[:keep,:keep]=1
    restored=B@(coeff*mask)@B.T
    energies=np.sum(coeff**2,axis=(-2,-1))
    kept=np.sum((coeff*mask)**2,axis=(-2,-1))
    return packet("patterns",{"N":N,"keep":keep},
        {"images":images,"coefficients":coeff,"mask":mask,"reconstructed":restored,
         "energy":energies,"retained_energy":kept,"error_energy":np.sum((images-restored)**2,axis=(-2,-1))},
        {"names":["平滑斜坡","直線邊界","棋盤格"]})

def load_fixtures(root=None):
    from PIL import Image
    root=Path.cwd() if root is None else Path(root)
    folder=root/"sources/code/la2021-cosine-transform-official"
    return {"official_signal":np.loadtxt(folder/"example_data/test.txt"),
            "official_image":np.asarray(Image.open(folder/"example_data/test.png").convert("L"),dtype=float)}

def _jsonable(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,dict):return {k:_jsonable(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [_jsonable(x) for x in v]
    return v

def save_bundle(cases,out,stem="calculations",extra=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    flat={};meta={"lesson":LESSON,"cases":{},"extra":extra or {}}
    for name,p in cases.items():
        pmeta={k:_jsonable(v) for k,v in p.items() if k!="arrays"}
        pmeta["arrays"]={}
        for key,a in p["arrays"].items():
            a=np.asarray(a);full=name+"__"+key;flat[full]=a
            pmeta["arrays"][key]={"key":full,"shape":list(a.shape),"dtype":str(a.dtype)}
        meta["cases"][name]=pmeta
    meta["array_count"]=len(flat)
    meta["value_count"]=int(sum(a.size for a in flat.values()))
    np.savez_compressed(out/(stem+".npz"),**flat)
    (out/(stem+".json")).write_text(json.dumps(meta,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return meta

def load_bundle(out,stem="calculations"):
    out=Path(out);meta=json.loads((out/(stem+".json")).read_text(encoding="utf-8"))
    with np.load(out/(stem+".npz")) as z:
        cases={}
        for name,p in meta["cases"].items():
            cases[name]={k:v for k,v in p.items() if k!="arrays"}
            cases[name]["arrays"]={k:z[a["key"]].copy() for k,a in p["arrays"].items()}
    return cases,meta

def build(seed=63,out=None,fixtures=None,include_official=True):
    seed=integer(seed,"seed");rng=np.random.default_rng(seed)
    cases={
      "basis4":basic_basis(4),"basis8":basic_basis(8),
      "manual2":signal([3,1],keep=[0],top=2),
      "sparse":sparse_signal(),
      "signed":sparse_signal(8,[0,1,2,3,4,5,6,7],[2,-9,1,7,-4,.5,3,-6],[1,3,7]),
      "projection":signal([4,1,-2,3],keep=[0,2],top=4),
      "gain":gain_filter(),
      "ordinary":ordinary_cosines(32,[3,7],[1,.5],[0,0],top=4),
      "rectangle":two_dimensional(np.arange(12).reshape(3,4)),
      "manual2d":two_dimensional([[1,2],[3,4]]),
      "outer":outer_pattern(),
      "rounding":quantization(),
      "computerphile":block(COMPUTERPHILE_IMAGE,1,Q_TABLE.T),
      "table_orientation":block(COMPUTERPHILE_IMAGE,1,Q_TABLE),
      "patterns":patterns(),
      "quality":quality(synthetic_image(seed=seed)),
    }
    cases["zigzag"]=zigzag_case(cases["computerphile"]["arrays"]["quantized"])
    if include_official:
        fixtures=load_fixtures() if fixtures is None else fixtures
        p=signal(fixtures["official_signal"],top=5)
        p["kind"]="official_signal"
        n=np.arange(len(fixtures["official_signal"]))
        p["arrays"]["ordinary_components"]=np.cos(2*np.pi*n[:,None]*np.array([40,67,102,280,355])/1000)
        p["info"]["ordinary_sum_max_error"]=float(np.max(np.abs(p["arrays"]["ordinary_components"].sum(axis=1)-p["arrays"]["x"])))
        cases["official_signal"]=p
        cases["official_block"]=block(fixtures["official_image"][:8,:8],.6,Q_TABLE)
        cases["official_image"]=image_blocks(fixtures["official_image"],.6,Q_TABLE)
    for i in range(4):
        N=4+i
        x=rng.integers(-6,7,N)
        keep=np.sort(rng.choice(N,size=1+i,replace=False))
        cases["fresh_signal_"+str(i+1)]=signal(x,keep=keep,top=min(N,3))
    for i,shape in enumerate([(3,5),(4,3)]):
        cases["fresh_rectangle_"+str(i+1)]=two_dimensional(rng.integers(-8,9,shape))
    for i in range(2):
        I=rng.integers(30,221,(8,8))
        cases["fresh_block_"+str(i+1)]=block(I,[.75,1.5][i],Q_TABLE)
    for name,p in cases.items():
        a=p["arrays"]
        assert all(np.isfinite(v).all() for v in a.values()),name
        if "energies" in a:
            np.testing.assert_allclose(a["energies"][0],a["energies"][1],rtol=1e-10,atol=1e-9)
        if p["kind"] in ("signal","sparse_signal","ordinary_cosines","official_signal"):
            np.testing.assert_allclose(a["x"],a["reconstructed"],rtol=1e-10,atol=1e-9)
            np.testing.assert_allclose(a["energy"][3],p["info"]["discarded_energy"],rtol=1e-10,atol=1e-8)
        if p["kind"]=="two_dimensional":
            np.testing.assert_allclose(a["image"],a["reconstructed"],rtol=1e-10,atol=1e-9)
    if out is not None:
        return save_bundle(cases,out,extra={"seed":seed,"fresh_cases":8,"include_official":include_official})
    return cases

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=63)
    parser.add_argument("--out",default="experiments/output/cosine-transform-homework-2021/main")
    args=parser.parse_args()
    meta=build(args.seed,args.out)
    print(json.dumps({"status":"passed","cases":len(meta["cases"]),"arrays":meta["array_count"],
        "values":meta["value_count"],"out":args.out},ensure_ascii=False))
