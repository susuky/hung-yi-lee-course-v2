"""Real weight files, restored predictions, and exact per-layer counts."""
import json,math,struct,argparse
from pathlib import Path
import numpy as np
from network_compression2019 import ROOT,OUT,SmallCNN,load_data,assign,predict,measure,write_json

def layer_counts(kind,c):
    specs=[("conv1",1,c,3,28,1)]
    if kind=="standard":specs += [("conv2",c,2*c,3,14,1),("conv3",2*c,4*c,3,7,1)]
    else:specs += [("dw2",c,c,3,14,c),("pw2",c,2*c,1,14,1),
                  ("dw3",2*c,2*c,3,7,2*c),("pw3",2*c,4*c,1,7,1)]
    rows=[]
    for name,cin,cout,k,side,groups in specs:
        w=cout*(cin//groups)*k*k
        rows.append({"name":name,"input_channels":cin,"output_channels":cout,"kernel":k,
                     "groups":groups,"output_shape":[cout,side,side],
                     "weights":w,"biases":cout,"parameters":w+cout,"macs":side*side*w})
    rows.append({"name":"classifier","input_features":36*c,"output_features":10,
                 "output_shape":[10],"weights":360*c,"biases":10,"parameters":360*c+10,"macs":360*c})
    return {"kind":kind,"width":c,"layers":rows,
            "parameters":sum(r["parameters"] for r in rows),"macs":sum(r["macs"] for r in rows)}

def encode(folder,kind,width,layout,vector,fmt):
    folder.mkdir(parents=True,exist_ok=True)
    stream=bytearray();rows=[]
    for item in layout:
        a=vector[item["start"]:item["end"]].astype(np.float32)
        r={"name":item["name"],"shape":item["shape"],"count":len(a),"offset":len(stream)}
        if fmt=="fp32":raw=a.astype("<f4").tobytes()
        elif fmt=="fp16":raw=a.astype("<f2").tobytes()
        else:
            limit=127 if fmt=="int8" else 7
            scale=np.float32(np.max(np.abs(a))/limit) if np.any(a) else np.float32(1)
            q=np.clip(np.rint(a/scale),-limit,limit).astype(np.int8)
            raw=struct.pack("<f",float(scale))
            if fmt=="int8":raw+=q.tobytes()
            else:
                unsigned=(q.astype(np.int16)+7).astype(np.uint8)
                if len(unsigned)%2:unsigned=np.append(unsigned,np.uint8(7))
                raw+=(unsigned[0::2]|(unsigned[1::2]<<4)).tobytes()
        r["bytes"]=len(raw);stream.extend(raw);rows.append(r)
    (folder/"weights.bin").write_bytes(stream)
    metadata={"architecture":kind,"width":width,"encoding":fmt,"byte_order":"little","layers":rows}
    (folder/"model.json").write_text(json.dumps(metadata,separators=(",",":")),encoding="utf-8")
    return {"weight_file_bytes":(folder/"weights.bin").stat().st_size,
            "metadata_bytes":(folder/"model.json").stat().st_size,
            "total_bytes":sum(p.stat().st_size for p in folder.iterdir() if p.is_file()),
            "path":str(folder.relative_to(ROOT)).replace("\\","/")}

def decode(folder):
    meta=json.loads((folder/"model.json").read_text(encoding="utf-8"))
    blob=(folder/"weights.bin").read_bytes();fmt=meta["encoding"];parts=[]
    for r in meta["layers"]:
        raw=blob[r["offset"]:r["offset"]+r["bytes"]];n=r["count"]
        if fmt in ["fp32","fp16"]:a=np.frombuffer(raw,dtype="<f4" if fmt=="fp32" else "<f2").astype(np.float32)
        else:
            scale=np.float32(struct.unpack("<f",raw[:4])[0])
            if fmt=="int8":q=np.frombuffer(raw[4:],dtype=np.int8)
            else:
                p=np.frombuffer(raw[4:],dtype=np.uint8)
                q=np.stack([p&15,p>>4],axis=1).reshape(-1)[:n].astype(np.int16)-7
            a=q.astype(np.float32)*scale
        parts.append(a)
    return np.concatenate(parts)

def quantize():
    folder=OUT/"deployment";folder.mkdir(exist_ok=True)
    data=load_data();rows=[];arrays={}
    for seed in [17,29,43]:
        for kind,c in [("standard",16),("depthwise",4)]:
            name=f"{kind}-c{c}-s{seed}"
            info=json.loads((OUT/(name+".json")).read_text(encoding="utf-8"))
            a=np.load(OUT/(name+".npz"));vec=a["selected"]
            for fmt in ["fp32","fp16","int8","int4"]:
                namefmt=name+"-"+fmt;target=folder/namefmt
                sizes=encode(target,kind,c,info["layout"],vec,fmt)
                restored=decode(target);model=SmallCNN(kind,c,seed);assign(model,restored)
                logits=predict(model,data["test_x"])
                rows.append({"name":name,"format":fmt,"selected_epoch":info["selected_epoch"],
                             **sizes,"max_parameter_error":float(np.max(np.abs(vec-restored))),
                             "max_logit_error":float(np.max(np.abs(a["selected_test_logits"]-logits))),
                             "changed_predictions":int(np.sum(a["selected_test_logits"].argmax(1)!=logits.argmax(1))),
                             "test":measure(logits,data["test_y"].numpy())})
                arrays[namefmt+"_weights"]=restored;arrays[namefmt+"_test_logits"]=logits
                print(json.dumps(rows[-1]),flush=True)
    np.savez_compressed(folder/"restored-evaluation.npz",**arrays)
    write_json(folder/"results.json",{"models":rows,
        "formats":{"fp32":"little-endian float32","fp16":"little-endian float16",
                   "int8":"per-parameter-tensor symmetric scale float32 followed by int8 values, round-to-nearest-even",
                   "int4":"per-parameter-tensor symmetric scale float32, q in [-7,7], store q+7; two nibbles per byte, first value in low nibble"},
        "rounding":"NumPy rint; every tensor has its own scale, including biases",
        "inference":"load actual on-disk payload and metadata, restore to float32, then evaluate same CPU model",
        "size_scope":"weights.bin plus compact model.json for each format; inference program and dataset are shared separately; no archive compression",
        "deployment_compute":"These measurements concern saved weight storage and restored accuracy; all convolutions execute in float32."})
    counts=[layer_counts(kind,c) for kind in ["standard","depthwise"] for c in [4,8,16]]
    write_json(OUT/"layer-costs.json",{"models":counts,
              "scope":"multiply-accumulate count for all convolutions and final linear; include biases in parameter counts; ReLU, pooling and bias addition excluded from MAC",
              "spatial_sizes":"conv1 output28x28, stage2 output14x14, stage3 output7x7 before pooling; classifier input4c*3*3"})

if __name__=="__main__":quantize()
