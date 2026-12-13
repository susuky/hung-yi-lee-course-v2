"""Reproducible CPU/CUDA forward-convolution timing used in the cuDNN lesson.

Run: python benchmark.py --output benchmark --min-time 0.3
The recorded lesson run is CPU, float32, one PyTorch thread, seed 20261122.
Patch-buffer byte counts refer to the explicit temporary patch matrix only.
"""
from pathlib import Path
import argparse, csv, json, platform, time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.benchmark import Timer

CASES = [
    dict(name="small_rgb", N=1,C=3,H=32,W=32,K=8,R=3,S=3,pad=1,stride=1),
    dict(name="batch_1", N=1,C=16,H=32,W=32,K=32,R=3,S=3,pad=1,stride=1),
    dict(name="batch_8", N=8,C=16,H=32,W=32,K=32,R=3,S=3,pad=1,stride=1),
    dict(name="batch_32", N=32,C=16,H=32,W=32,K=32,R=3,S=3,pad=1,stride=1),
    dict(name="pointwise", N=8,C=32,H=28,W=28,K=64,R=1,S=1,pad=0,stride=1),
    dict(name="stride_2", N=8,C=16,H=32,W=32,K=32,R=5,S=5,pad=2,stride=2),
]

def output_shape(x,w,pad,stride):
    return (x.shape[2]+2*pad-w.shape[2])//stride+1,(x.shape[3]+2*pad-w.shape[3])//stride+1

def full_patches(x,w,pad,stride):
    return F.unfold(x, w.shape[-2:], padding=pad, stride=stride)

def gemm_prebuilt(cols,w,P,Q):
    return (w.flatten(1).unsqueeze(0) @ cols).reshape(cols.shape[0],w.shape[0],P,Q)

def full_conv(x,w,pad,stride):
    P,Q=output_shape(x,w,pad,stride)
    return gemm_prebuilt(full_patches(x,w,pad,stride),w,P,Q)

def tiled_conv(x,w,pad,stride,tile=64):
    N,C,H,W=x.shape
    K,_,R,S=w.shape
    P,Q=output_shape(x,w,pad,stride)
    xp=F.pad(x,(pad,pad,pad,pad)) if pad else x
    out=torch.empty((K,N*P*Q),dtype=x.dtype,device=x.device)
    c=torch.arange(C,device=x.device).reshape(C,1,1,1)
    r=torch.arange(R,device=x.device).reshape(1,R,1,1)
    s=torch.arange(S,device=x.device).reshape(1,1,S,1)
    wm=w.flatten(1)
    for begin in range(0,N*P*Q,tile):
        end=min(begin+tile,N*P*Q)
        j=torch.arange(begin,end,device=x.device).reshape(1,1,1,-1)
        n=j//(P*Q); p=(j%(P*Q))//Q; q=j%Q
        # Advanced indexing materializes exactly CRS x (end-begin) patch values.
        cols=xp[n,c,p*stride+r,q*stride+s].reshape(C*R*S,end-begin)
        out[:,begin:end]=wm@cols
    return out.reshape(K,N,P,Q).permute(1,0,2,3)

def measure(fn,threads,min_time,label):
    m=Timer(stmt="fn()",globals={"fn":fn},num_threads=threads,
            label="forward convolution",sub_label=label).blocked_autorange(min_run_time=min_time)
    return dict(median_seconds=float(m.median),iqr_seconds=float(m.iqr),
                number_per_run=int(m.number_per_run),raw_block_times_seconds=list(m.raw_times),
                repetitions=len(m.raw_times))

def run(output=None, cases=None, seed=20261122, threads=1, min_time=.3, device="cpu"):
    if device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("Select an available CUDA device, or run with --device cpu.")
    torch.set_num_threads(threads)
    device=torch.device(device)
    dtype=torch.float32
    rows=[]; details=[]
    started=time.strftime("%Y-%m-%dT%H:%M:%S%z")
    for case_i,cfg in enumerate(CASES if cases is None else cases):
        g=torch.Generator(device="cpu").manual_seed(seed+case_i)
        x=torch.randn(cfg["N"],cfg["C"],cfg["H"],cfg["W"],generator=g,dtype=dtype).to(device)
        w=torch.randn(cfg["K"],cfg["C"],cfg["R"],cfg["S"],generator=g,dtype=dtype).to(device)
        pad=cfg["pad"]; stride=cfg["stride"]
        P,Q=output_shape(x,w,pad,stride)
        xc=x.to(memory_format=torch.channels_last)
        wc=w.to(memory_format=torch.channels_last)
        cols=full_patches(x,w,pad,stride)
        with torch.inference_mode():
            expected=F.conv2d(x,w,padding=pad,stride=stride)
            functions={
                "torch_nchw":lambda:F.conv2d(x,w,padding=pad,stride=stride),
                "torch_channels_last":lambda:F.conv2d(xc,wc,padding=pad,stride=stride),
                "full_unfold_gemm":lambda:full_conv(x,w,pad,stride),
                "tile_64":lambda:tiled_conv(x,w,pad,stride,64),
                "tile_512":lambda:tiled_conv(x,w,pad,stride,512),
            }
            comparisons={}
            for name,fn in functions.items():
                actual=fn()
                err=float((actual-expected).abs().max())
                # Absolute error scales with a dot product's accumulated terms.
                bound=5e-5+2e-5*expected.abs()
                passed=bool(((actual-expected).abs()<=bound).all())
                comparisons[name]=dict(max_abs_error=err,pass_=passed)
                if not passed:raise AssertionError((cfg["name"],name,err))
                timing=measure(fn,threads,min_time,cfg["name"]+"/"+name)
                patch_bytes=(cols.numel()*cols.element_size() if name=="full_unfold_gemm"
                     else min(int(name.split("_")[1]),cfg["N"]*P*Q)*cfg["C"]*cfg["R"]*cfg["S"]*x.element_size()
                     if name.startswith("tile_") else None)
                rows.append(dict(case=cfg["name"],method=name,scope="complete_forward",
                    batch=cfg["N"],output_height=P,output_width=Q,
                    **timing,images_per_second=cfg["N"]/timing["median_seconds"],
                    explicit_patch_bytes=patch_bytes,max_abs_error=err,output_shape=list(actual.shape),output_strides=list(actual.stride())))
                print(json.dumps({k:rows[-1][k] for k in ("case","method","median_seconds","iqr_seconds","explicit_patch_bytes")}),flush=True)
            for name,fn in [
                ("unfold_only",lambda:full_patches(x,w,pad,stride)),
                ("gemm_prebuilt_only",lambda:gemm_prebuilt(cols,w,P,Q)),
                ("convert_input_layout_only",lambda:x.to(memory_format=torch.channels_last))
            ]:
                rows.append(dict(case=cfg["name"],method=name,scope="component",batch=cfg["N"],
                    output_height=P,output_width=Q,**measure(fn,threads,min_time,cfg["name"]+"/"+name),
                    images_per_second=None,explicit_patch_bytes=None,max_abs_error=None))
        details.append(dict(**cfg,P=P,Q=Q,input_shape=list(x.shape),weight_shape=list(w.shape),
             nchw_strides=list(x.stride()),channels_last_strides=list(xc.stride()),
             flops=2*cfg["N"]*cfg["K"]*P*Q*cfg["C"]*cfg["R"]*cfg["S"],
             full_patch_bytes=cols.numel()*cols.element_size(),
             padded_input_bytes=cfg["N"]*cfg["C"]*(cfg["H"]+2*pad)*(cfg["W"]+2*pad)*x.element_size(),
             output_bytes=expected.numel()*expected.element_size(),
             comparisons=comparisons))
    result=dict(schema=1,started=started,seed=seed,device=str(device),dtype=str(dtype),threads=threads,
        min_run_time_seconds=min_time,timer="torch.utils.benchmark.Timer.blocked_autorange",
        environment=dict(python=platform.python_version(),torch=torch.__version__,
            os=platform.platform(),processor=platform.processor(),cuda_runtime=torch.version.cuda,
            cudnn_version=torch.backends.cudnn.version(),mkldnn_enabled=torch.backends.mkldnn.enabled),
        timing_scope="Forward only; input/weight generation and preconversion to channels_last excluded. Full/tile methods include patch construction and output allocation. Each method retains its produced output layout. CUDA timer synchronizes if selected.",
        patch_memory_scope="Only the materialized patch values. Excludes input, weights, output, padded input, index tensors, library scratch buffers and allocator overhead. None means not measured for that library call.",
        component_scope="Each component timed separately; component medians are not added to predict the combined median.",
        cases=details,rows=rows)
    if output is not None:
        out=Path(output);out.mkdir(parents=True,exist_ok=True)
        (out/"benchmark.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
        fields=["case","method","scope","batch","output_height","output_width","median_seconds","iqr_seconds",
                "number_per_run","repetitions","images_per_second","explicit_patch_bytes","max_abs_error"]
        with (out/"benchmark.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");writer.writeheader();writer.writerows(rows)
        print(json.dumps(dict(output=str(out),cases=len(details),timings=len(rows),status="pass")),flush=True)
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,default=Path(__file__).parent/"benchmark")
    p.add_argument("--seed",type=int,default=20261122)
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--min-time",type=float,default=.3)
    p.add_argument("--device",default="cpu",choices=["cpu","cuda"])
    a=p.parse_args()
    run(a.output,seed=a.seed,threads=a.threads,min_time=a.min_time,device=a.device)
