"""CPU matrix-product benchmarks, with warm-up and saved individual repeats."""
from pathlib import Path
import argparse,json,platform,time
import numpy as np
from threadpoolctl import threadpool_limits,threadpool_info

def loops(a,b):
    m,k=a.shape;n=b.shape[1]
    out=np.zeros((m,n),dtype=a.dtype)
    for i in range(m):
        for j in range(n):
            total=a.dtype.type(0)
            for r in range(k):total+=a[i,r]*b[r,j]
            out[i,j]=total
    return out

def measure(fun,warmup,repeats,loops_per_repeat):
    for _ in range(warmup):fun()
    times=[]
    for _ in range(repeats):
        start=time.perf_counter_ns()
        for _ in range(loops_per_repeat):result=fun()
        times.append((time.perf_counter_ns()-start)/1e6/loops_per_repeat)
    return np.array(times),result

def run(outdir,seed=133):
    out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(seed);arrays={};runs=[]
    base={"seed":seed,"cpu":"13th Gen Intel(R) Core(TM) i9-13900KF","cpu_name_source":"PowerShell Get-CimInstance Win32_Processor, observed process5cbf1d9bce864ae5a7710a6453cc43a3 exit0","python":platform.python_version(),"numpy":np.__version__,"platform":platform.platform(),"timer":"time.perf_counter_ns","unit":"milliseconds per product","warmup_calls":3,"repeats":9,"threads":1,"scope":"Input matrices and output buffer are allocated before timing; numpy.matmul(..., out=buffer), CPU completion is synchronous."}
    with threadpool_limits(limits=1):
        base["threadpools"]=threadpool_info()
        for dtype in [np.float32,np.float64]:
            for n,count in [(64,200),(256,15),(1024,1),(2048,1)]:
                tag=f"{np.dtype(dtype).name}_{n}"
                a=rng.normal(size=(n,n)).astype(dtype)/dtype(np.sqrt(n))
                b=rng.normal(size=(n,n)).astype(dtype)/dtype(np.sqrt(n))
                c=np.empty((n,n),dtype=dtype)
                fn=lambda:np.matmul(a,b,out=c)
                tt,last=measure(fn,3,9,count)
                for key,val in [("A",a),("B",b),("C",last.copy()),("ms",tt)]:arrays[f"square_{tag}_{key}"]=val
                info={"dtype":np.dtype(dtype).name,"n":n,"loops_per_repeat":count,"median_ms":float(np.median(tt)),"min_ms":float(tt.min()),"max_ms":float(tt.max()),"multiplications":n**3,"additions":n*n*(n-1),"output_scalars":n*n}
                if dtype==np.float32:
                    ref=a.astype(np.float64)@b.astype(np.float64)
                    info["max_abs_difference_from_float64_same_inputs"]=float(np.abs(last.astype(np.float64)-ref).max())
                    info["relative_frobenius_difference"]=float(np.linalg.norm(last.astype(np.float64)-ref)/np.linalg.norm(ref))
                runs.append(info);print(json.dumps(info),flush=True)
        chains=[]
        for dtype in [np.float32,np.float64]:
            tag=np.dtype(dtype).name
            a=rng.normal(size=(1,1000)).astype(dtype)
            c=rng.normal(size=(1000,1)).astype(dtype)
            p=rng.normal(size=(1,1000)).astype(dtype)
            tslow,slow=measure(lambda:a@(c@p),3,9,5)
            tfast,fast=measure(lambda:(a@c)@p,3,9,200)
            for k,v in [("A",a),("C",c),("P",p),("A_CP",slow),("AC_P",fast),("slow_ms",tslow),("fast_ms",tfast)]:arrays[f"chain_{tag}_{k}"]=v
            chains.append({"dtype":tag,"slow_median_ms":float(np.median(tslow)),"fast_median_ms":float(np.median(tfast)),"ratio":float(np.median(tslow)/np.median(tfast)),"max_output_abs_difference":float(np.abs(slow-fast).max()),"scope":"Each call allocates its intermediate and final output; all inputs already reside in CPU memory.","slow_loops_per_repeat":5,"fast_loops_per_repeat":200})
        python_runs=[]
        for n in [16,64]:
            a=rng.integers(-2,3,size=(n,n),dtype=np.int64);b=rng.integers(-2,3,size=(n,n),dtype=np.int64)
            tp,cp=measure(lambda:loops(a,b),1,5,1)
            tn,cn=measure(lambda:a@b,3,9,100)
            for k,v in [("A",a),("B",b),("loop_C",cp),("matmul_C",cn),("loop_ms",tp),("matmul_ms",tn)]:arrays[f"python_{n}_{k}"]=v
            python_runs.append({"n":n,"dtype":"int64","python_median_ms":float(np.median(tp)),"numpy_median_ms":float(np.median(tn)),"ratio":float(np.median(tp)/np.median(tn)),"loop_warmup":1,"loop_repeats":5,"numpy_warmup":3,"numpy_repeats":9,"both_allocate_output":True})
    base.update(squares=runs,chains=chains,python_loops=python_runs,array_count=len(arrays),value_count=sum(x.size for x in arrays.values()))
    np.savez_compressed(out/"arrays.npz",**arrays)
    (out/"results.json").write_text(json.dumps(base,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"finished":True,"path":out.as_posix(),"runs":len(runs),"chain_runs":len(chains),"python_runs":len(python_runs)},ensure_ascii=False),flush=True)
    return base,arrays

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",default="experiments/output/matrix-multiplication-2016/cpu-benchmark");p.add_argument("--seed",type=int,default=133);a=p.parse_args();run(a.out,a.seed)
