"""Actual sparse storage and interleaved CPU inference timing of saved models."""
import json,time,platform
from pathlib import Path
import numpy as np
import torch
from network_compression2019 import ROOT,OUT,SmallCNN,load_data,assign,predict,measure,write_json

def sparse_files():
 data=load_data();rows=[];arrays={}
 for seed in [17,29,43]:
  a=np.load(OUT/"followups"/f"unstructured-inherited-s{seed}.npz")
  vector=a["selected"];mask=a["mask"].astype(bool);ids=np.flatnonzero(mask);vals=vector[ids]
  n=len(vector);k=len(ids)
  for fmt in ["dense-fp32","coo-u16","coo-u32","bitmap"]:
   folder=OUT/"sparse-storage"/f"inherited-s{seed}-{fmt}";folder.mkdir(parents=True,exist_ok=True)
   meta={"kind":"standard","width":16,"encoding":fmt,"parameter_count":n,"stored_count":k,
         "value_dtype":"float32 little-endian","flattening":"same ParameterDict order as model metadata"}
   if fmt=="dense-fp32":blob=vector.astype("<f4").tobytes()
   elif fmt.startswith("coo"):
    idtype="<u2" if fmt=="coo-u16" else "<u4"
    blob=ids.astype(idtype).tobytes()+vals.astype("<f4").tobytes();meta["index_dtype"]=idtype
   else:
    bits=np.packbits(mask,bitorder="little");blob=bits.tobytes()+vals.astype("<f4").tobytes()
    meta["mask_byte_count"]=len(bits);meta["bit_order"]="little"
   (folder/"weights.bin").write_bytes(blob)
   (folder/"model.json").write_text(json.dumps(meta,separators=(",",":")),encoding="utf-8")
   blob=(folder/"weights.bin").read_bytes();meta=json.loads((folder/"model.json").read_text())
   restored=np.zeros(n,dtype=np.float32)
   if fmt=="dense-fp32":restored=np.frombuffer(blob,dtype="<f4").copy()
   elif fmt.startswith("coo"):
    width=2 if fmt=="coo-u16" else 4
    index=np.frombuffer(blob[:k*width],dtype=meta["index_dtype"])
    restored[index]=np.frombuffer(blob[k*width:],dtype="<f4")
   else:
    end=meta["mask_byte_count"];keep=np.unpackbits(np.frombuffer(blob[:end],dtype=np.uint8),bitorder="little")[:n].astype(bool)
    restored[keep]=np.frombuffer(blob[end:],dtype="<f4")
   model=SmallCNN("standard",16,seed);assign(model,restored);logits=predict(model,data["test_x"])
   row={"seed":seed,"encoding":fmt,"stored_positions":k,"parameter_count":n,
        "nonzero_values":int(np.count_nonzero(vector)),"weight_bytes":(folder/"weights.bin").stat().st_size,
        "metadata_bytes":(folder/"model.json").stat().st_size,
        "total_bytes":sum(x.stat().st_size for x in folder.iterdir() if x.is_file()),
        "parameter_max_error":float(abs(restored-vector).max()),
        "test_logit_max_error":float(abs(logits-a["selected_test_logits"]).max()),
        "test":measure(logits,data["test_y"].numpy()),
        "path":str(folder.relative_to(ROOT)).replace("\\","/")}
   rows.append(row);arrays[f"s{seed}_{fmt}_restored"]=restored
  print(json.dumps({"sparse_storage_seed_complete":seed,"rows":rows[-4:]}),flush=True)
 np.savez_compressed(OUT/"sparse-storage"/"restored.npz",**arrays)
 write_json(OUT/"sparse-storage"/"results.json",{"models":rows,"scope":"Actual weights.bin + model.json; common inference program separate; mask-retained positions include every bias. Reconstructed dense float32 inference for all formats."})

def timing():
 data=load_data();models={};cases=[]
 for kind in ["standard","depthwise"]:
  for c in [4,8,16]:
   name=f"{kind}-c{c}-s17";m=SmallCNN(kind,c,17)
   assign(m,np.load(OUT/(name+".npz"))["selected"]);m.eval();models[name]=m
   cases.append({"name":name,"kind":kind,"width":c,"saved":str((OUT/(name+".npz")).relative_to(ROOT)).replace("\\","/")})
 for name,c in [("structured-half-s17",8),("unstructured-inherited-s17",16)]:
  m=SmallCNN("standard",c,17);assign(m,np.load(OUT/"followups"/(name+".npz"))["selected"]);m.eval();models[name]=m
  cases.append({"name":name,"kind":"standard","width":c,"saved":str((OUT/"followups"/(name+".npz")).relative_to(ROOT)).replace("\\","/")})
 batches=[1,64];warmup=20;rounds=9;repeats=40;rng=np.random.default_rng(1929)
 pairs=[(i,j) for i in range(len(cases)) for j in range(len(batches))]
 tapes=[];ns=np.empty((rounds,len(cases),len(batches),repeats),dtype=np.int64)
 inputs={b:data["test_x"][:b].contiguous() for b in batches}
 with torch.inference_mode():
  for c in cases:
   for b in batches:
    for _ in range(warmup):models[c["name"]](inputs[b])
  for r in range(rounds):
   order=rng.permutation(len(pairs));tapes.append(order)
   for pairid in order:
    i,j=pairs[pairid];m=models[cases[i]["name"]];x=inputs[batches[j]]
    for k in range(repeats):
     start=time.perf_counter_ns();out=m(x);ns[r,i,j,k]=time.perf_counter_ns()-start
 rows=[]
 for i,c in enumerate(cases):
  for j,b in enumerate(batches):
   val=ns[:,i,j].ravel()/1e6
   rows.append({**c,"batch":b,"median_ms_per_batch":float(np.median(val)),
    "p25_ms_per_batch":float(np.percentile(val,25)),"p75_ms_per_batch":float(np.percentile(val,75)),
    "median_ms_per_image":float(np.median(val)/b),"observations":len(val)})
 folder=OUT/"timing";folder.mkdir(exist_ok=True)
 np.savez_compressed(folder/"raw.npz",nanoseconds=ns,pair_order=np.array(tapes),pairs=np.array(pairs),batches=np.array(batches))
 write_json(folder/"results.json",{"measurements":rows,"warmup_per_case_batch":warmup,"rounds":rounds,
 "repeats_per_round":repeats,"rng_seed":1929,"torch":torch.__version__,"numpy":np.__version__,
 "platform":platform.platform(),"processor":platform.processor(),"device":"CPU","threads":torch.get_num_threads(),
 "dtype":"float32","mode":"torch.inference_mode; model.eval",
 "scope":"Forward call only, including convolution, bias, ReLU, pooling, flatten and classifier; model loading, dataset loading and input allocation occur before timing.",
 "ordering":"All 16 architecture/batch pairs interleaved in a new saved random order each round on the shared authoring machine.",
 "sparse_execution":"Unstructured zeroed weights execute the same dense PyTorch convolutions; structured model physically has fewer channels."})
 print(json.dumps({"timing_complete":len(rows),"measurements":rows}),flush=True)

if __name__=="__main__":sparse_files();timing()
