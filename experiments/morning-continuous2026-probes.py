"""Replay the trained continuous-token models; save actual vectors and Euler states.
No training is performed. Eight same-prefix seeds and all 270 test examples
are retained. Point/flow use the same externally supplied class and prefix.
"""
from pathlib import Path
import argparse, importlib.util, json, statistics, time
import numpy as np
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("continuous_model_source",ROOT/"experiments/morning-continuous2026.py")
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def load_model(kind,out):
    q=torch.load(out/f"{kind}-model.pt",map_location="cpu",weights_only=True)
    model=m.ContinuousModel(kind);model.load_state_dict(q["state_dict"]);model.eval()
    return model

def noise_bank(n,seed):
    return torch.randn(n,m.L,m.D,generator=torch.Generator().manual_seed(seed))

@torch.no_grad()
def generate(model,prefix,labels,noises=None,steps=16,trace_index=None):
    tokens=prefix.clone();initial=len(prefix[0])
    contexts,cache=model.backbone(prefix,labels,use_cache=True)
    outer=[];inner=[]
    for position in range(initial,m.L):
        if position>initial:
            contexts,cache=model.backbone(tokens[:,-1:],labels,cache=cache,use_cache=True)
        h=contexts[:,-1]
        if trace_index is not None:
            outer.append({"position_zero_based":position,"known_token_count":tokens.shape[1],
                          "backbone_called":True,"backbone_new_query_count":initial+1 if position==initial else 1,
                          "backbone_input":"BOS + supplied prefix" if position==initial else "last completed token",
                          "cache_shapes":[list(kv[0].shape)for kv in cache],
                          "known_prefix":tokens[trace_index].tolist(),"context":h[trace_index].tolist(),
                          "head_calls":1 if model.kind=="point" else steps})
        if model.kind=="point":
            token=model.head(h)
        else:
            token=noises[:,position].clone()
            for j in range(steps):
                t=torch.full((len(token),1),j/steps)
                v=model.velocity(token,t,h)
                next_token=token+v/steps
                if trace_index is not None:
                    inner.append({"outer_position_zero_based":position,"inner_step":j,
                                  "t":j/steps,"dt":1/steps,"backbone_recomputed":False,
                                  "context_from_outer_position":position,
                                  "x_before":token[trace_index].tolist(),"velocity":v[trace_index].tolist(),
                                  "x_after":next_token[trace_index].tolist()})
                token=next_token
        if trace_index is not None:outer[-1]["completed_token"]=token[trace_index].tolist()
        tokens=torch.cat((tokens,token[:,None]),1)
    return tokens,outer,inner

@torch.no_grad()
def decode(codec,normalized,mean,std):
    raw=normalized*std+mean
    feature=raw.reshape(len(raw),4,4,8).permute(0,3,1,2)
    return codec.decoder(feature)

@torch.no_grad()
def cache_probe(model,target,labels):
    full=model.contexts(target,labels);cache=None;diffs=[]
    for position in range(m.L):
        current=target[:,:0] if position==0 else target[:,position-1:position]
        h,cache=model.backbone(current,labels,cache=cache,use_cache=True)
        diffs.append(float((full[:,position]-h[:,-1]).abs().max()))
    return {"per_position_max_context_difference":diffs,"maximum":max(diffs),
            "last_cache_shapes":[list(kv[0].shape)for kv in cache],
            "cached_calls_after_BOS":"one new query each; all previous/current keys visible"}

def real_gradient_probe(model,target,label,raw_target):
    model.zero_grad(set_to_none=True)
    context=model.backbone(target[:,:4],label)[0][:,-1]
    context.retain_grad()
    eps=torch.tensor([[-.5,.5,0.,1.,-1.,.25,-.25,.75]])
    t=torch.tensor([[.25]])
    r=target[:,4];xt=(1-t)*eps+t*r;truth=r-eps
    prediction=model.velocity(xt,t,context)
    loss=F.mse_loss(prediction,truth);loss.backward()
    result={"dataset_index_zero_based":1615,"position_zero_based":4,"t":.25,
            "raw_target":raw_target[0,4].tolist(),"normalized_target":r[0].tolist(),
            "epsilon":eps[0].tolist(),"x_t":xt[0].tolist(),"target_velocity":truth[0].tolist(),
            "predicted_velocity":prediction.detach()[0].tolist(),
            "squared_errors":((prediction.detach()-truth)**2)[0].tolist(),
            "loss_mean_over_eight_dimensions":float(loss.detach()),
            "context":context.detach()[0].tolist(),"context_gradient":context.grad[0].tolist(),
            "backbone_input_weight_first_row":model.backbone.input.weight.detach()[0].tolist(),
            "backbone_input_weight_gradient_first_row":model.backbone.input.weight.grad[0].tolist(),
            "backbone_gradient_l2":float(torch.sqrt(sum((p.grad**2).sum()for p in model.backbone.parameters()if p.grad is not None))),
            "head_gradient_l2":float(torch.sqrt(sum((p.grad**2).sum()for p in model.head.parameters()if p.grad is not None)))}
    model.zero_grad(set_to_none=True)
    return result

@torch.no_grad()
def timing(model,steps,noises):
    label=torch.tensor([0]);prefix=torch.empty(1,0,8)
    generate(model,prefix,label,noises,steps)
    times=[]
    for _ in range(5):
        started=time.perf_counter();generate(model,prefix,label,noises,steps)
        times.append((time.perf_counter()-started)*1000)
    return {"steps":steps if model.kind=="flow" else None,"milliseconds":times,
            "median_ms":statistics.median(times),"backbone_calls":16,
            "head_calls":16*(steps if model.kind=="flow" else 1),
            "scope":"CPU two threads, batch1, complete 16-token generation; precomputed noise; trace, RNG creation and codec decoding excluded; one warmup plus five repeats"}

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--output",type=Path,default=m.DEFAULT_OUT)
    args=parser.parse_args();out=args.output;torch.set_num_threads(2)
    data=np.load(out/"features.npz");z=torch.from_numpy(data["normalized"])
    raw=torch.from_numpy(data["raw"]);images=torch.from_numpy(data["images"]);labels=torch.from_numpy(data["labels"])
    split=json.loads((out/"split.json").read_text(encoding="utf-8"))
    normal=json.loads((out/"normalization.json").read_text(encoding="utf-8"))
    mean=torch.tensor(normal["mean"]);std=torch.tensor(normal["std"])
    codec=m.load_codec();models={k:load_model(k,out)for k in ["point","flow"]}
    indices=split["test"];test_z=z[indices];test_y=labels[indices];test_images=images[indices]
    selected_offsets=[int(torch.where(test_y==c)[0][0])for c in range(10)]
    seeds=list(range(6026,6034))
    protocol={"test_examples":len(indices),"completion_prefix_tokens":4,"completion_seed":8026,
              "selected_test_offsets":selected_offsets,"selected_dataset_indices":[indices[i]for i in selected_offsets],
              "same_prefix_dataset_index":1615,"same_prefix_seeds":seeds,"same_prefix_seed_batch_size":1,
              "class_only_seed":7026,"class_only_labels":list(range(10)),
              "default_euler_steps":16,"step_comparison":[1,4,16,64],
              "decisions":"Defined before generation. All planned seeds are saved.",
              "normalization":"Saved train-only channel means and std; invert before decoder."}
    m.save(out/"probe-protocol.json",protocol)
    bank=noise_bank(len(indices),8026);pred={};decoded={}
    for kind,model in models.items():
        pred[kind]=generate(model,test_z[:,:4],test_y,bank,16)[0]
        decoded[kind]=decode(codec,pred[kind],mean,std)
    rows=[]
    for i,idx in enumerate(indices):
        row={"dataset_index_zero_based":idx,"label":int(test_y[i])}
        for kind in models:
            row[kind+"_unknown_normalized_mse"]=float(F.mse_loss(pred[kind][i,4:],test_z[i,4:]))
            row[kind+"_pixel_mse"]=float(F.mse_loss(decoded[kind][i],test_images[i]))
        rows.append(row)
    m.save(out/"test-completion-per-image.json",rows)
    completion={kind:{"mean_pixel_mse":float(F.mse_loss(decoded[kind],test_images)),
                      "unknown_normalized_mse":float(F.mse_loss(pred[kind][:,4:],test_z[:,4:])),
                      "prefix_max_absolute_difference":float((pred[kind][:,:4]-test_z[:,:4]).abs().max())}
                for kind in models}
    one_z=z[1615:1616];one_y=labels[1615:1616]
    point_one,point_outer,_=generate(models["point"],one_z[:,:4],one_y,trace_index=0)
    point_image=decode(codec,point_one,mean,std)
    m.save(out/"point-outer-trace.json",point_outer)
    seed_outputs=[];seed_images=[];seed_vectors=[]
    for seed in seeds:
        flow_one,outer,inner=generate(models["flow"],one_z[:,:4],one_y,noise_bank(1,seed),16,trace_index=0 if seed==seeds[0]else None)
        pic=decode(codec,flow_one,mean,std)
        seed_outputs.append({"seed":seed,"pixel_mse":float(F.mse_loss(pic,images[1615:1616])),
                             "unknown_normalized_mse":float(F.mse_loss(flow_one[:,4:],one_z[:,4:])),
                             "completed_tokens":flow_one[0].tolist(),"decoded_image":pic[0,0].tolist()})
        seed_vectors.append(flow_one.numpy());seed_images.append(pic.numpy())
        if seed==seeds[0]:
            m.save(out/"flow-outer-trace.json",outer);m.save(out/"flow-inner-trace.json",inner)
    same_images=np.concatenate(seed_images);same_vectors=np.concatenate(seed_vectors)
    pairwise=[float(np.mean((same_images[i]-same_images[j])**2))for i in range(8)for j in range(i+1,8)]
    same_prefix={"dataset_index_zero_based":1615,"label":0,"prefix":one_z[0,:4].tolist(),
                 "point_completed_tokens":point_one[0].tolist(),"point_decoded_image":point_image[0,0].tolist(),
                 "point_pixel_mse":float(F.mse_loss(point_image,images[1615:1616])),
                 "flow_all_seeds":seed_outputs,"flow_pairwise_pixel_mse_all_28_pairs":pairwise,
                 "flow_mean_pairwise_pixel_mse":float(np.mean(pairwise)),
                 "point_deterministic_repeat_diversity":0.0,"point_prediction_reused":True}
    m.save(out/"same-prefix-seeds.json",same_prefix)
    step_outputs=[];step_images=[]
    for n in protocol["step_comparison"]:
        output=generate(models["flow"],one_z[:,:4],one_y,noise_bank(1,seeds[0]),n)[0]
        pic=decode(codec,output,mean,std);step_images.append(pic.numpy())
        step_outputs.append({"steps":n,"backbone_calls":12,"head_calls":12*n,
                             "pixel_mse":float(F.mse_loss(pic,images[1615:1616])),
                             "first_generated_token":output[0,4].tolist(),"completed_tokens":output[0].tolist()})
    m.save(out/"euler-step-comparison.json",{"fixed_seed":seeds[0],"same_prefix":1615,"results":step_outputs})
    full={};full_decoded={}
    for kind,model in models.items():
        full[kind]=generate(model,torch.empty(10,0,8),torch.arange(10),noise_bank(10,7026),16)[0]
        full_decoded[kind]=decode(codec,full[kind],mean,std)
    np.savez(out/"generation-arrays.npz",test_indices=np.array(indices),selected_offsets=np.array(selected_offsets),
             test_truth=test_z.numpy(),test_images=test_images.numpy(),
             test_point=pred["point"].numpy(),test_flow=pred["flow"].numpy(),
             test_point_images=decoded["point"].numpy(),test_flow_images=decoded["flow"].numpy(),
             same_prefix_flow=same_vectors,same_prefix_flow_images=same_images,
             same_prefix_point=point_one.numpy(),same_prefix_point_image=point_image.numpy(),
             euler_step_images=np.concatenate(step_images),
             class_only_point=full["point"].numpy(),class_only_flow=full["flow"].numpy(),
             class_only_point_images=full_decoded["point"].numpy(),class_only_flow_images=full_decoded["flow"].numpy())
    cache={kind:cache_probe(model,one_z,one_y)for kind,model in models.items()}
    m.save(out/"context-cache-comparison.json",cache)
    m.save(out/"real-gradient-probe.json",real_gradient_probe(models["flow"],one_z,one_y,raw[1615:1616]))
    timing_noise=noise_bank(1,9026)
    timings={"point":timing(models["point"],1,timing_noise),
             "flow":[timing(models["flow"],n,timing_noise)for n in [1,4,16,64]]}
    m.save(out/"timings.json",timings)
    summary={"protocol":protocol,"all_test_completion":completion,
             "selected_completions":[rows[i]for i in selected_offsets],
             "same_prefix_point_pixel_mse":same_prefix["point_pixel_mse"],
             "same_prefix_flow_pixel_mse":[r["pixel_mse"]for r in seed_outputs],
             "same_prefix_flow_pairwise_pixel_mse":same_prefix["flow_mean_pairwise_pixel_mse"],
             "step_comparison":[{k:v for k,v in row.items()if k not in ["first_generated_token","completed_tokens"]}for row in step_outputs],
             "cache_maximum":{k:v["maximum"]for k,v in cache.items()},
             "timing_medians_ms":{"point":timings["point"]["median_ms"],
                                  "flow":{str(v["steps"]):v["median_ms"]for v in timings["flow"]}}}
    m.save(out/"probe-results.json",summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True)

if __name__=="__main__":
    main()
