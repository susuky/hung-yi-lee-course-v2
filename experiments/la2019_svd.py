"""2019 HW6: truncated SVD, per-channel min-max, uint8 and JPEG."""
from pathlib import Path
from io import BytesIO
import json,csv,os
os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
os.environ.setdefault("OMP_NUM_THREADS","2")
import numpy as np
from PIL import Image
import PIL

OFFICIAL_KS=[1,5,50,150,400,600,800,1050,1200]

def load_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"),dtype=np.uint8).copy()

def error(a,b):
    d=np.asarray(a,dtype=float)-np.asarray(b,dtype=float)
    return float(np.sqrt(np.mean(d*d))/255)

def stretch_channel(a):
    out=np.asarray(a,dtype=float).copy()
    out-=out.min()
    out/=out.max()
    out*=255
    return out

def raw_rgb(factors,k):
    shape=(factors[0][0].shape[0],factors[0][2].shape[1],3)
    raw=np.zeros(shape)
    for ch,(u,s,vh) in enumerate(factors):
        raw[:,:,ch]=(u[:,:k]*s[:k])@vh[:k,:]
    return raw

def minmax_rgb(raw):
    result=raw.copy()
    for ch in range(3):
        result[:,:,ch]-=result[:,:,ch].min()
        result[:,:,ch]/=result[:,:,ch].max()
        result[:,:,ch]*=255
    return result

def matrix_case(matrix,k):
    a=np.asarray(matrix,dtype=float)
    u,s,vh=np.linalg.svd(a,full_matrices=False)
    raw=(u[:,:k]*s[:k])@vh[:k,:]
    scaled=stretch_channel(raw)
    direct=stretch_channel(a)
    return dict(input=a.tolist(),k=int(k),singular_values=s.tolist(),raw=raw.tolist(),
                raw_error=error(a,raw),minmax_float=scaled.tolist(),
                minmax_error=error(a,scaled),uint8=scaled.astype(np.uint8).tolist(),
                uint8_error=error(a,scaled.astype(np.uint8)),
                direct_minmax=direct.tolist(),direct_minmax_error=error(a,direct),
                original_range=[float(a.min()),float(a.max())],
                raw_range=[float(raw.min()),float(raw.max())])

def constant_case(value=120):
    a=np.full((2,2),float(value))
    with np.errstate(invalid="ignore"):
        b=stretch_channel(a)
    return dict(input=a.tolist(),range=float(a.max()-a.min()),
                finite_count=int(np.isfinite(b).sum()),pixel_count=int(b.size),
                clip_result=np.clip(a,0,255).tolist())

def run(image_path,output,ks=OFFICIAL_KS,detail_k=5,jpeg_quality=75,
        matrix=((180,60),(60,180)),matrix_k=2):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    a=load_rgb(image_path);h,w,c=a.shape
    factors=[np.linalg.svd(a[:,:,ch],full_matrices=False) for ch in range(3)]
    ks=[int(k) for k in ks];detail_k=int(detail_k)
    if detail_k not in ks:raise ValueError("DETAIL_K must be one of KS")
    if any(k<1 or k>min(h,w) for k in ks):raise ValueError("KS must be between 1 and min(height,width)")
    coords=np.array([[0,0],[0,w-1],[h-1,0],[h-1,w-1],[h//2,w//2],[h//3,w//3],[2*h//3,2*w//3]])
    arrays={"coords":coords,"original_samples":a[coords[:,0],coords[:,1]],"spectra":np.array([x[1] for x in factors])}
    records=[]
    for k in ks:
        raw=raw_rgb(factors,k);scaled=minmax_rgb(raw)
        clip=np.clip(raw,0,255);clip8=clip.astype(np.uint8)
        scaled8=scaled.astype(np.uint8);rounded=np.rint(scaled).astype(np.uint8)
        jpeg_path=output/f"result_{k}.jpg";Image.fromarray(scaled8).save(jpeg_path,quality=int(jpeg_quality))
        jpeg=load_rgb(jpeg_path)
        record=dict(k=k,raw_error=error(a,raw),clip_float_error=error(a,clip),
                    clip_uint8_error=error(a,clip8),minmax_float_error=error(a,scaled),
                    minmax_uint8_error=error(a,scaled8),minmax_round_error=error(a,rounded),
                    jpeg_error=error(a,jpeg),jpeg_vs_uint8_error=error(scaled8,jpeg),
                    raw_ranges=[[float(raw[:,:,ch].min()),float(raw[:,:,ch].max())] for ch in range(3)],
                    minmax_ranges=[[float(scaled[:,:,ch].min()),float(scaled[:,:,ch].max())] for ch in range(3)],
                    raw_squared_by_channel=np.sum((a.astype(float)-raw)**2,axis=(0,1)).tolist(),
                    tail_squared_by_channel=[float(np.dot(s[k:],s[k:])) for _,s,_ in factors],
                    uint8_squared_error=int(np.sum((a.astype(np.int64)-scaled8.astype(np.int64))**2)),
                    rounded_squared_error=int(np.sum((a.astype(np.int64)-rounded.astype(np.int64))**2)),
                    jpeg_bytes=jpeg_path.stat().st_size)
        records.append(record)
        print(json.dumps({"k":k,"raw":record["raw_error"],"minmax":record["minmax_float_error"],"uint8":record["minmax_uint8_error"],"jpeg":record["jpeg_error"]}),flush=True)
        for label,arr in [("raw",raw),("minmax",scaled),("uint8",scaled8),("clip",clip8),("jpeg",jpeg)]:
            arrays[f"k{k}_{label}_samples"]=arr[coords[:,0],coords[:,1]]
        if k==detail_k:
            for label,arr in [("original",a),("clip",clip8),("minmax",scaled8),("jpeg",jpeg)]:
                Image.fromarray(arr).save(output/(label+".png"))
            delta=scaled8.astype(np.int16)-a.astype(np.int16);values,counts=np.unique(delta,return_counts=True)
            arrays["detail_delta_values"]=values;arrays["detail_delta_counts"]=counts
    result=dict(shape=list(a.shape),source_image=str(image_path),numpy=np.__version__,pillow=PIL.__version__,
                ks=ks,detail_k=detail_k,jpeg_quality=int(jpeg_quality),records=records,
                source_channel_ranges=[[int(a[:,:,ch].min()),int(a[:,:,ch].max())] for ch in range(3)],
                matrix=matrix_case(matrix,matrix_k),constant=constant_case(),
                stage_order=["raw truncated SVD","per-channel min-max float","uint8","JPEG readback"],
                comparison_branch="clip(raw,0,255).astype(uint8) uses the same raw factors",
                measurement="All errors use the full original image. Figure panels display these full-size output files.",
                output=str(output))
    np.savez_compressed(output/"arrays.npz",**arrays)
    (output/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    fields=["k","raw_error","clip_uint8_error","minmax_float_error","minmax_uint8_error","minmax_round_error","jpeg_error"]
    with (output/"errors.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");writer.writeheader();writer.writerows(records)
    return result

def plot_results(result,output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font=next((p for p in [Path(r"C:\Windows\Fonts\msjh.ttc"),Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")] if p.exists()),None)
    if font:plt.rcParams["font.family"]=[FontProperties(fname=str(font)).get_name(),"DejaVu Sans"]
    plt.rcParams.update({"axes.unicode_minus":False,"font.size":11,"figure.facecolor":"white","savefig.facecolor":"white"})
    output=Path(output);records=result["records"];k=result["detail_k"];r=next(r for r in records if r["k"]==k)
    fig,axes=plt.subplots(1,4,figsize=(12.6,6.2),layout="constrained")
    panels=[("original","原圖",None),("clip","clip 後轉 uint8",r["clip_uint8_error"]),("minmax","2019 min–max 後轉 uint8",r["minmax_uint8_error"]),("jpeg",f"JPEG 讀回（quality={result['jpeg_quality']}）",r["jpeg_error"])]
    for ax,(name,title,err) in zip(axes,panels):
        ax.imshow(load_rgb(output/(name+".png")));ax.axis("off")
        ax.set_title(title+("\n誤差 "+f"{err:.6f}" if err is not None else "\n"+f"{result['shape'][1]}×{result['shape'][0]}"),fontsize=11,pad=10)
    fig.suptitle(f"同一份 k={k} 浮點重建，換一種後處理",fontsize=16)
    fig.savefig(output/"stage-images.png",dpi=140,bbox_inches="tight");plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12.6,4.7),layout="constrained")
    styles=[("raw_error","浮點 SVD","#2865a8","o-"),("clip_uint8_error","clip → uint8","#24765d","s--"),("minmax_uint8_error","min–max → uint8","#c66a20","^-"),("jpeg_error","JPEG 讀回","#8050a4","d:")]
    kvals=[r["k"] for r in records]
    tail=sorted(records,key=lambda r:r["k"])[-min(3,len(records)):]
    for key,label,color,style in styles:
        axes[0].plot(kvals,[r[key] for r in records],style,color=color,label=label,markersize=5)
        axes[1].plot([r["k"] for r in tail],[r[key] for r in tail],style,color=color,label=label,markersize=6)
    for ax in axes:
        ax.set_xlabel("保留的 k");ax.set_ylabel("normalized RMSE");ax.grid(alpha=.18);ax.spines[["top","right"]].set_visible(False)
    axes[0].set_title("完整尺寸的誤差");axes[1].set_title("最後三個 k")
    axes[0].legend(fontsize=10)
    fig.savefig(output/"error-stages.png",dpi=140,bbox_inches="tight");plt.close(fig)
    for name in ["stage-images","error-stages"]:
        with Image.open(output/(name+".png")) as im:
            im.save(output/(name+".webp"),format="WEBP",lossless=True)
    return ["stage-images.png","error-stages.png"]
