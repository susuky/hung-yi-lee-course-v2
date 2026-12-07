"""Run: python local-llm.py. Analytical memory budget; GiB = 2**30 bytes."""
import json
PARAMETERS=3_000_000_000
LAYERS=32
HEAD_DIM=128
KV_BYTES=2
WEIGHT_BITS=4
GPU_GIB=8
RESERVED_GIB=1.5
def budget(context,batch,kv_heads):
    weights=PARAMETERS*WEIGHT_BITS/8
    kv=2*LAYERS*kv_heads*HEAD_DIM*KV_BYTES*context*batch
    available=GPU_GIB-RESERVED_GIB-weights/2**30
    max_context=max(0,int(available*2**30/(2*LAYERS*kv_heads*HEAD_DIM*KV_BYTES*batch)))
    return {"context":context,"batch":batch,"kv_heads":kv_heads,
            "weight_gib":weights/2**30,"kv_gib":kv/2**30,
            "planned_total_gib":(weights+kv)/2**30+RESERVED_GIB,
            "fits_budget":(weights+kv)/2**30+RESERVED_GIB<=GPU_GIB,
            "max_context_in_budget":max_context}
def run():return {"assumptions":{"parameters":PARAMETERS,"layers":LAYERS,"head_dim":HEAD_DIM,
                               "weight_bits":WEIGHT_BITS,"kv_bytes":KV_BYTES,
                               "reserved_gib":RESERVED_GIB,"capacity_gib":GPU_GIB},
                 "cases":[budget(c,b,h) for h in [8,32] for b in [1,4] for c in [4096,16384]]}
if __name__=="__main__":print(json.dumps(run(),indent=2))
