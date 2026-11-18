"""Recompute image-generation mechanics and trace three residual scales.
The real-feature probe reuses the frozen SINGLE-SCALE SmallVQ codec.
It uses area downsampling, bicubic upsampling, identity phi, scales (1,2,4).
No multi-scale codec or VAR generator is trained in this script.
"""
from pathlib import Path
import argparse, importlib.util, itertools, json, math
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.datasets import load_digits

ROOT=Path(__file__).resolve().parents[1]

def save(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")

def chain_rule():
    joint=dict(zip(itertools.product([0,1],repeat=3),[.30,.10,.05,.05,.05,.05,.10,.30]))
    records=[]
    for order in itertools.permutations(range(3)):
        for target,mass in joint.items():
            factors=[];previous=[]
            for pos in order:
                den=sum(p for x,p in joint.items() if all(x[j]==target[j] for j in previous))
                num=sum(p for x,p in joint.items() if all(x[j]==target[j] for j in previous+[pos]))
                factors.append(num/den);previous.append(pos)
            records.append({"order_zero_based":list(order),"target":list(target),"factors":factors,
                            "product":math.prod(factors),"joint":mass})
    return {"joint":[{"bits":list(x),"p":p} for x,p in joint.items()],"factorizations":records,
            "maximum_error":max(abs(x["product"]-x["joint"]) for x in records)}

def attention_counts(length,rounds):
    return {"length":length,"ar_calls":length,"masked_calls":rounds,
            "ar_full_prefix_recompute_pairs":sum(i*i for i in range(1,length+1)),
            "ar_kv_cached_pairs":sum(range(1,length+1)),
            "masked_pairs":rounds*length*length}

def scalar_multiscale():
    target=np.array([[0.,2.],[2.,4.]])
    book=np.array([-2.,0.,2.,4.])
    mean=float(target.mean());coarse=int(np.argmin((book-mean)**2))
    estimate=np.full_like(target,book[coarse])
    residual=target-estimate
    fine=np.argmin((residual[...,None]-book)**2,-1)
    final=estimate+book[fine]
    return {"target":target.tolist(),"book":book.tolist(),"coarse_mean":mean,"coarse_index":coarse,
            "coarse_estimate":estimate.tolist(),"residual":residual.tolist(),"fine_indices":fine.tolist(),
            "reconstruction":final.tolist(),"mse":float(((final-target)**2).mean())}

def basics():
    rows=[[.2,.3,.5],[.1,.8,.1],[.7,.2,.1],[.3,.2,.5]]
    target=[2,1,0,2];masked=[0,2]
    confidences=[.9,.6,.5,.6,.8,.5,.7,.5,.6]
    keep=sorted(sorted(range(9),key=lambda i:-confidences[i])[:3])
    cosine=[math.floor(256*math.cos(math.pi*t/16)+1e-10) for t in range(9)]
    scale_sizes=[1,2,3,4,5,6,8,10,13,16]
    pairs=[{"bits":[a,b],"independent_p":.25,"conditional_p":.5 if a==b else 0.}
           for a in range(2) for b in range(2)]
    return {"chain_rule":chain_rule(),"masked_loss":{"probabilities":rows,"targets":target,"masked_positions":masked,
            "loss":sum(-math.log(rows[i][target[i]]) for i in masked)/len(masked)},
            "independent_vs_conditional":pairs,"confidence":{"probabilities":confidences,"kept_zero_based":keep},
            "ideal_cosine_mask_counts_256_8rounds":cosine,
            "attention_16_5":attention_counts(16,5),"attention_256_8":attention_counts(256,8),
            "var_scales":scale_sizes,"var_index_count":sum(n*n for n in scale_sizes),
            "scalar_multiscale":scalar_multiscale(),
            "imagen_video":{"base":[16,40,24,3],"final":[128,1280,768,24],
                            "duration_seconds":128/24,"final_pixels":128*1280*768}}

@torch.no_grad()
def real_feature_probe(out):
    spec=importlib.util.spec_from_file_location("vq",ROOT/"experiments/morning-visualtokens2026.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    codec=module.SmallVQ()
    checkpoint=ROOT/"experiments/output/morning-visualtokens2026/model.pt"
    codec.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=False)["state_dict"])
    codec.eval().requires_grad_(False)
    image=torch.tensor(load_digits().images[1615][None,None]/16.,dtype=torch.float32)
    feature=codec.encoder(image)
    single,ids,_=codec.quantize(feature)
    residual=feature.clone();estimate=torch.zeros_like(feature)
    scales=[1,2,4];rows=[];arr={"original":image.numpy(),"feature":feature.numpy(),
                            "single_scale_reconstruction":codec.decoder(single).numpy(),
                            "single_scale_indices":ids.numpy(),"book":codec.book.weight.numpy()}
    inputs=[]
    for i,n in enumerate(scales):
        # This is the input the next-scale predictor WOULD receive before
        # the current scale's target is known. The first stage uses a class/BOS embedding.
        context=None if i==0 else F.interpolate(estimate,size=(n,n),mode="area")
        if context is not None:inputs.append(context.flatten(2).transpose(1,2))
        low=F.interpolate(residual,size=(n,n),mode="area") if n<4 else residual
        quantized,codes,distances=codec.quantize(low)
        contribution=F.interpolate(quantized,size=(4,4),mode="bicubic",align_corners=False) if n<4 else quantized
        estimate=estimate+contribution
        residual=residual-contribution
        decoded=codec.decoder(estimate)
        rows.append({"scale":n,"input_source":"class/BOS embedding" if i==0 else "accumulated PREVIOUS scales, area-resized",
                     "input_feature":None if context is None else context[0].tolist(),
                     "downsampled_residual":low[0].tolist(),"indices":codes[0].tolist(),
                     "nearest_distances":distances.min(-1).values.reshape(n,n).tolist(),
                     "contribution":contribution[0].tolist(),"accumulated_feature":estimate[0].tolist(),
                     "residual":residual[0].tolist(),"feature_residual_mse":float(residual.square().mean()),
                     "decoded_mse_to_original":float(F.mse_loss(decoded,image))})
        arr[f"scale_{n}_decoded"]=decoded.numpy()
        arr[f"scale_{n}_indices"]=codes.numpy()
        arr[f"scale_{n}_residual"]=residual.numpy()
        arr[f"scale_{n}_estimate"]=estimate.numpy()
    levels=np.repeat(np.arange(3),[1,4,16])
    visible=levels[:,None]>=levels[None,:]
    np.savez(out/"multiscale-arrays.npz",**arr,block_attention_visible=visible)
    result={"dataset_index_zero_based":1615,"label":0,"codec_checkpoint":str(checkpoint.relative_to(ROOT)),
            "codec_training":"single-scale 4x4 quantization; frozen in this probe",
            "scales":scales,"phi":"identity","downsample":"area","upsample":"bicubic, align_corners=False",
            "feature_shape":list(feature.shape),"codebook_shape":list(codec.book.weight.shape),
            "single_scale_feature_mse":float(F.mse_loss(single,feature)),
            "single_scale_image_mse":float(F.mse_loss(codec.decoder(single),image)),
            "stages":rows,"teacher_forcing_inputs_shape_excluding_first":[1,20,8],
            "teacher_forcing_inputs":torch.cat(inputs,1)[0].tolist(),
            "target_count":21,"block_attention_visible":visible.astype(int).tolist(),
            "cached_attention_pairs_by_stage":[1,4*5,16*21],"cached_attention_pairs_total":int(visible.sum())}
    save(out/"multiscale-trace.json",result)
    return {k:result[k] for k in ["dataset_index_zero_based","single_scale_feature_mse","single_scale_image_mse",
                                "teacher_forcing_inputs_shape_excluding_first","target_count","cached_attention_pairs_total"]}|{
          "stages":[{k:r[k] for k in ["scale","indices","feature_residual_mse","decoded_mse_to_original"]} for r in rows]}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",default="experiments/output/morning-imagear2026")
    args=parser.parse_args();out=ROOT/args.output;out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    result=basics();result["real_multiscale"]=real_feature_probe(out)
    save(out/"mechanics.json",result)
    print(json.dumps(result["real_multiscale"],ensure_ascii=False),flush=True)

if __name__=="__main__":main()
