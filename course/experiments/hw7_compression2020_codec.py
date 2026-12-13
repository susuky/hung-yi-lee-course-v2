"""Actual HW7 parameter files: encode, read from disk, then evaluate decoded models."""
from pathlib import Path
import argparse,pickle,json
import numpy as np
import torch
import hw7_compression2020 as h

def encode(state,path,fmt):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if fmt=="torch32":
        torch.save(state,path)
        return {"array_payload_bytes":sum(v.numel()*v.element_size() for v in state.values()),"constant_arrays":[]}
    custom={};payload=0;constants=[]
    for name,v in state.items():
        a=np.float64(v.detach().cpu().numpy())
        if type(a) is not np.ndarray:
            custom[name]=a;payload+=a.nbytes;continue
        if fmt=="fp16":
            arr=np.float16(a);custom[name]=arr;payload+=arr.nbytes;continue
        bits={"uint8":8,"uint7-in-byte":7,"packed4":4}[fmt]
        lo=np.min(a);hi=np.max(a);levels=2**bits-1
        if hi==lo:
            codes=np.zeros(a.shape,np.uint8);constants.append(name)
        else:codes=np.uint8(np.round((a-lo)/(hi-lo)*levels))
        if fmt=="packed4":
            flat=codes.reshape(-1)
            if len(flat)%2:flat=np.concatenate([flat,np.zeros(1,np.uint8)])
            packed=(flat[0::2]<<4)|flat[1::2]
            custom[name]=(lo,hi,a.shape,packed);payload+=packed.nbytes+lo.nbytes+hi.nbytes
        else:
            custom[name]=(lo,hi,codes);payload+=codes.nbytes+lo.nbytes+hi.nbytes
    with path.open("wb") as f:pickle.dump(custom,f,protocol=4)
    return {"array_payload_bytes":payload,"constant_arrays":constants}

def decode(path,fmt):
    if fmt=="torch32":return torch.load(path,map_location="cpu",weights_only=True)
    with Path(path).open("rb") as f:custom=pickle.load(f)
    result={}
    for name,a in custom.items():
        if isinstance(a,tuple):
            if fmt=="packed4":
                lo,hi,shape,packed=a
                flat=np.empty(len(packed)*2,np.uint8)
                flat[0::2]=packed>>4;flat[1::2]=packed&15
                codes=flat[:int(np.prod(shape))].reshape(shape);levels=15
            else:
                lo,hi,codes=a;levels=255 if fmt=="uint8" else 127
            a=np.float64(codes)/levels*(hi-lo)+lo
        result[name]=torch.tensor(a)
    return result

def assess(model,tag,formats=("torch32","fp16","uint8","uint7-in-byte","packed4"),all_validation=False):
    protocol,tx,vx,z=h.data()
    idx=np.arange(len(vx)) if all_validation else np.r_[z["dev_index"],z["test_index"]]
    base=h.predict(model,vx,idx)
    original_state=h.state_arrays(model)
    result=[]
    for fmt in formats:
        folder=h.OUT/"deployment"/tag/fmt;folder.mkdir(parents=True,exist_ok=True)
        path=folder/"model.bin"
        storage=encode(model.state_dict(),path,fmt)
        restored=h.StudentNet(width_mult=model.width_mult)
        restored.load_state_dict(decode(path,fmt))
        logits=h.predict(restored,vx,idx)
        np.savez_compressed(folder/"predictions.npz",indices=idx,logits=logits,y=z["validation_y"][idx])
        differences={k:np.asarray(v,dtype=np.float64)-original_state[k] for k,v in h.state_arrays(restored).items()}
        param_error=max(float(np.max(np.abs(v))) for v in differences.values())
        row={"tag":tag,"format":fmt,"width":model.width_mult,"parameters":sum(p.numel() for p in model.parameters()),"file":str(path.relative_to(h.ROOT)).replace("\\","/"),"file_bytes":path.stat().st_size,"payload_bytes":storage["array_payload_bytes"],"other_bytes":path.stat().st_size-storage["array_payload_bytes"],"constant_arrays":storage["constant_arrays"],"max_state_error":param_error,"max_logit_error":float(np.max(np.abs(logits-base))),"changed_predictions":int(np.sum(logits.argmax(1)!=base.argmax(1))),"loaded_parameter_dtype":str(next(restored.parameters()).dtype),"loaded_bn_counter_dtype":str(restored.cnn[0][1].num_batches_tracked.dtype),"metrics":h.metrics(logits,z["validation_y"][idx]),"scope":"all 3430 original validation images" if all_validation else "220 dev followed by 550 held-out"}
        if not all_validation:
            n=len(z["dev_index"]);row["dev"]=h.metrics(logits[:n],z["validation_y"][z["dev_index"]]);row["heldout"]=h.metrics(logits[n:],z["validation_y"][z["test_index"]])
        (folder/"manifest.json").write_text(json.dumps(row,indent=2),encoding="utf-8")
        result.append(row);print(json.dumps(row),flush=True)
    return result

def baseline():
    model=h.original_model()
    rows=assess(model,"original",all_validation=True)
    result={"formats":rows,"original_source_file_bytes":1047430,"source_table":{"fp32":1047430,"fp16":522958,"uint8":268472,"saved_uint8_output":268471},"budget_markers_bytes":[20000,300000],"serialization":"pickle protocol4 for compressed arrays, real on-disk files; same model.bin name in each folder. torch32 is a fresh current torch.save file.","decode":"Reconstructed arrays are loaded into the float32 StudentNet; BN counters remain int64."}
    (h.OUT/"codec-results-baseline.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result

def direct():
    rows=[]
    for width in (.5,.25,.1,.05,.02,.01):
        model,ix=h.prune(h.original_model(),width)
        tag=f"direct-width-{width:g}"
        folder=h.OUT/"deployment"/tag;folder.mkdir(parents=True,exist_ok=True);np.savez(folder/"indices.npz",**ix)
        rows.extend(assess(model,tag,formats=("uint8","packed4"),all_validation=False))
        (h.OUT/"codec-results-direct.json").write_text(json.dumps({"formats":rows,"fine_tuning_updates":0},indent=2),encoding="utf-8")
    return rows

def trained(seed):
    rows=[]
    for route in ("compact-ce","compact-kd"):
        model=h.StudentNet(width_mult=.1)
        h.load_state(model,h.OUT/"followup"/f"{route}-seed-{seed}"/"selected.npz")
        rows.extend(assess(model,f"{route}-seed-{seed}",formats=("fp16","uint8","uint7-in-byte","packed4"),all_validation=False))
        (h.OUT/f"codec-results-trained-seed{seed}.json").write_text(json.dumps({"formats":rows},indent=2),encoding="utf-8")
    return rows

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["baseline","direct","trained"]);p.add_argument("--seed",type=int)
    a=p.parse_args()
    if a.mode=="baseline":baseline()
    elif a.mode=="direct":direct()
    else:trained(a.seed)
