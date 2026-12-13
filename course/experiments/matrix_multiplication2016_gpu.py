"""RTX4090 timing from the fixed CPU inputs. Launch with NVIDIA_TF32_OVERRIDE=0."""
from pathlib import Path
import json,os,platform,time
import numpy as np
import cupy as cp

def resident(fun,repeats,count):
    for _ in range(3):fun()
    cp.cuda.get_current_stream().synchronize()
    gpu=[];host=[]
    for _ in range(repeats):
        begin=cp.cuda.Event();end=cp.cuda.Event()
        start=time.perf_counter_ns();begin.record()
        for _ in range(count):result=fun()
        end.record();end.synchronize()
        host.append((time.perf_counter_ns()-start)/1e6/count)
        gpu.append(cp.cuda.get_elapsed_time(begin,end)/count)
    return np.asarray(gpu),np.asarray(host),cp.asnumpy(result)

def round_trip(fun,repeats,count):
    for _ in range(3):fun()
    times=[]
    for _ in range(repeats):
        start=time.perf_counter_ns()
        for _ in range(count):result=fun()
        times.append((time.perf_counter_ns()-start)/1e6/count)
    return np.asarray(times),result

def run():
    root=Path("experiments/output/matrix-multiplication-2016")
    out=root/"gpu-benchmark";out.mkdir(parents=True,exist_ok=True)
    source=np.load(root/"cpu-benchmark/arrays.npz")
    cpu=json.loads((root/"cpu-benchmark/results.json").read_text(encoding="utf-8"))
    p=cp.cuda.runtime.getDeviceProperties(0)
    meta={"gpu":p["name"].decode() if isinstance(p["name"],bytes) else p["name"],"python":platform.python_version(),"numpy":np.__version__,"cupy":cp.__version__,"driver_version":cp.cuda.runtime.driverGetVersion(),"runtime_version":cp.cuda.runtime.runtimeGetVersion(),"NVIDIA_TF32_OVERRIDE":os.environ.get("NVIDIA_TF32_OVERRIDE"),"input_source":(root/"cpu-benchmark/arrays.npz").as_posix(),"warmup":3,"repeats":9,"resident_scope":"Existing GPU input and output arrays; cp.matmul(...,out=buffer); CUDA events bracket the submitted loop and the end event is synchronized. Host wall time for the same loop is also preserved.","round_trip_scope":"CPU wall time includes cp.asarray for both inputs, GPU matmul, and blocking cp.asnumpy for the output. Memory pools are warmed. Context initialization is before all measurements.","squares":[],"scope_note":"Square matrices only. Chain-order timing remains in the CPU benchmark.","previous_attempt":"first-attempt.json"}
    arrays={}
    for entry in cpu["squares"]:
        tag=f"{entry['dtype']}_{entry['n']}";n=entry["n"];count={64:200,256:30,1024:5,2048:3}[n]
        a=source["square_"+tag+"_A"];b=source["square_"+tag+"_B"];ref=source["square_"+tag+"_C"]
        ga=cp.asarray(a);gb=cp.asarray(b);gc=cp.empty((n,n),dtype=ga.dtype)
        ge,hw,result=resident(lambda:cp.matmul(ga,gb,out=gc),9,count)
        def transfer_call():
            x=cp.asarray(a);y=cp.asarray(b)
            return cp.asnumpy(x@y)
        rt,result_rt=round_trip(transfer_call,9,3)
        for key,val in [("C_resident",result),("C_round_trip",result_rt),("resident_event_ms",ge),("resident_wall_ms",hw),("round_trip_ms",rt)]:arrays["square_"+tag+"_"+key]=val
        diff=result.astype(np.float64)-ref.astype(np.float64)
        record={"dtype":entry["dtype"],"n":n,"resident_calls_per_repeat":count,"round_trip_calls_per_repeat":3,"resident_median_ms":float(np.median(ge)),"resident_min_ms":float(ge.min()),"resident_max_ms":float(ge.max()),"resident_wall_median_ms":float(np.median(hw)),"round_trip_median_ms":float(np.median(rt)),"round_trip_min_ms":float(rt.min()),"round_trip_max_ms":float(rt.max()),"cpu_median_ms":entry["median_ms"],"cpu_over_resident_ratio":entry["median_ms"]/float(np.median(ge)),"cpu_over_round_trip_ratio":entry["median_ms"]/float(np.median(rt)),"max_abs_difference_from_cpu":float(np.abs(diff).max()),"relative_frobenius_difference_from_cpu":float(np.linalg.norm(diff)/np.linalg.norm(ref.astype(np.float64))),"resident_vs_round_trip_max_difference":float(np.abs(result-result_rt).max())}
        meta["squares"].append(record);print(json.dumps(record),flush=True)
        del ga,gb,gc
    meta.update(array_count=len(arrays),value_count=sum(v.size for v in arrays.values()))
    np.savez_compressed(out/"arrays.npz",**arrays)
    (out/"results.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"completed":True,"path":out.as_posix(),"arrays":meta["array_count"]}),flush=True)
if __name__=="__main__":run()
