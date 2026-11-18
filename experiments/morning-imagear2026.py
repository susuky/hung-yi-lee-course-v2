"""CPU image-token generation: causal and masked transformers on real digits.
The codec is the saved SmallVQ from morning-visualtokens2026.
The masked sampler follows Google's MaskGIT parallel_decode.py:
save a full candidate before re-masking; return the last saved candidate.
"""
from pathlib import Path
import argparse, copy, importlib.util, json, math, platform, statistics, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_digits

ROOT=Path(__file__).resolve().parents[1]
L,V,SPECIAL=16,16,16

def save(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")

class Block(nn.Module):
    def __init__(self,width=64,heads=4):
        super().__init__()
        self.heads,self.width=heads,width
        self.norm1=nn.LayerNorm(width)
        self.qkv=nn.Linear(width,width*3)
        self.proj=nn.Linear(width,width)
        self.norm2=nn.LayerNorm(width)
        self.mlp=nn.Sequential(nn.Linear(width,width*2),nn.GELU(),nn.Linear(width*2,width))
    def forward(self,x,causal,past=None,use_cache=False):
        b,t,d=x.shape
        q,k,v=self.qkv(self.norm1(x)).reshape(b,t,3,self.heads,d//self.heads).permute(2,0,3,1,4).unbind(0)
        if past is not None:
            k=torch.cat((past[0],k),dim=2)
            v=torch.cat((past[1],v),dim=2)
        # With one new query, every cached key is already in its past.
        attended=F.scaled_dot_product_attention(q,k,v,dropout_p=0.,
                                                is_causal=causal and past is None)
        x=x+self.proj(attended.transpose(1,2).reshape(b,t,d))
        x=x+self.mlp(self.norm2(x))
        return x,(k,v) if use_cache else None

class TinyTransformer(nn.Module):
    def __init__(self,causal,width=64,heads=4,layers=2):
        super().__init__()
        self.causal=causal
        self.token=nn.Embedding(V+1,width)
        self.position=nn.Parameter(torch.randn(L,width)*.02)
        self.condition=nn.Embedding(10,width)
        self.blocks=nn.ModuleList([Block(width,heads) for _ in range(layers)])
        self.norm=nn.LayerNorm(width)
        self.head=nn.Linear(width,V)
    def forward(self,ids,labels,offset=0,cache=None,use_cache=False):
        x=self.token(ids)+self.position[offset:offset+ids.shape[1]]+self.condition(labels)[:,None]
        next_cache=[]
        for i,block in enumerate(self.blocks):
            x,kv=block(x,self.causal,None if cache is None else cache[i],use_cache)
            next_cache.append(kv)
        return self.head(self.norm(x)),next_cache if use_cache else None

def causal_inputs(target):
    return torch.cat((torch.full((len(target),1),SPECIAL,dtype=torch.long),target[:,:-1]),1)

def random_mask(n,generator):
    ratio=torch.cos(torch.rand(n,generator=generator)*math.pi/2)
    count=(L*ratio).ceil().long().clamp(1,L)
    order=torch.rand(n,L,generator=generator).argsort(dim=1).argsort(dim=1)
    return order<count[:,None]

def loss_for(model,target,labels,mask=None):
    if model.causal:
        inputs=causal_inputs(target)
        logits,_=model(inputs,labels)
        loss=F.cross_entropy(logits.flatten(0,1),target.flatten())
    else:
        inputs=target.masked_fill(mask,SPECIAL)
        logits,_=model(inputs,labels)
        loss=F.cross_entropy(logits[mask],target[mask])
    return loss,inputs,logits

@torch.no_grad()
def validation_loss(model,codes,labels,mask):
    model.eval()
    return float(loss_for(model,codes,labels,mask)[0])

def train_model(kind,codes,labels,val_codes,val_labels,out,epochs):
    torch.manual_seed(2026)
    model=TinyTransformer(causal=kind=="ar")
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    loader=DataLoader(TensorDataset(codes,labels),batch_size=64,shuffle=True,
                      generator=torch.Generator().manual_seed(2026))
    rng=torch.Generator().manual_seed(3026)
    val_mask=random_mask(len(val_codes),torch.Generator().manual_seed(4026))
    best=validation_loss(model,val_codes,val_labels,val_mask)
    history=[{"epoch":0,"validation_nll":best}]
    best_epoch,best_state=0,copy.deepcopy(model.state_dict())
    started=time.perf_counter()
    for epoch in range(1,epochs+1):
        model.train();weighted_loss,total_tokens=0.,0
        for z,y in loader:
            mask=None if model.causal else random_mask(len(z),rng)
            optimizer.zero_grad()
            loss,_,_=loss_for(model,z,y,mask)
            loss.backward();optimizer.step()
            count=z.numel() if mask is None else int(mask.sum())
            weighted_loss+=float(loss.detach())*count;total_tokens+=count
        current=validation_loss(model,val_codes,val_labels,val_mask)
        history.append({"epoch":epoch,"train_nll_during_updates":weighted_loss/total_tokens,
                        "validation_nll":current,"trained_target_tokens":total_tokens})
        if current<best:
            best,best_epoch,best_state=current,epoch,copy.deepcopy(model.state_dict())
        if epoch in {1,10,30,epochs}:print(json.dumps({"model":kind,**history[-1]}),flush=True)
    elapsed=time.perf_counter()-started
    selection={"epoch":best_epoch,"validation_nll":best,"training_seconds":elapsed,
               "criterion":"minimum validation NLL on fixed conditioning",
               "validation_conditioning":"all true causal prefixes" if model.causal else "one fixed random mask per validation image"}
    save(out/(kind+"-history.json"),history);save(out/(kind+"-selection.json"),selection)
    torch.save({"state_dict":best_state,"causal":model.causal},out/(kind+"-model.pt"))
    model.load_state_dict(best_state);model.eval()
    return model,selection,val_mask

@torch.no_grad()
def sample_ar(model,labels,known,seed,trace=True):
    generator=torch.Generator().manual_seed(seed)
    b,prefix=len(labels),known.shape[1]
    ids=known.clone();cache=None;rows=[]
    if prefix:
        prime=causal_inputs(known)
        _,cache=model(prime,labels,use_cache=True)
        previous=known[:,-1:]
    else:previous=torch.full((b,1),SPECIAL,dtype=torch.long)
    for pos in range(prefix,L):
        logits,cache=model(previous,labels,offset=pos,cache=cache,use_cache=True)
        probs=logits[:,0].softmax(-1)
        sampled=torch.multinomial(probs,1,generator=generator)
        if trace:
            rows.append({"position_zero_based":pos,"visible_prefix":ids[0].tolist(),
                         "input_token":int(previous[0,0]),"probabilities":probs[0].tolist(),
                         "selected":int(sampled[0,0]),"selected_probability":float(probs[0,sampled[0,0]]),
                         "cache_shapes":[list(k.shape) for k,v in cache]})
        ids=torch.cat((ids,sampled),1);previous=sampled
    return ids,rows

@torch.no_grad()
def sample_masked(model,labels,known,seed,rounds=5,choice_temperature=1.,trace=True):
    generator=torch.Generator().manual_seed(seed)
    current=torch.full((len(labels),L),SPECIAL,dtype=torch.long)
    current[:,:known.shape[1]]=known
    initial_unknown=(current==SPECIAL).sum(1)
    rows=[]
    for step in range(rounds):
        logits,_=model(current,labels)
        probs=logits.softmax(-1)
        sampled=torch.multinomial(probs.flatten(0,1),1,generator=generator).reshape(len(labels),L)
        unknown=current==SPECIAL
        candidate=torch.where(unknown,sampled,current)
        selected_probs=probs.gather(2,candidate[:,:,None]).squeeze(-1)
        ratio=(step+1)/rounds
        remaining=(initial_unknown*max(1e-6,math.cos(math.pi/2*ratio))).floor().long()
        remaining=torch.maximum(torch.ones_like(remaining),
                                torch.minimum(unknown.sum(1)-1,remaining))
        u=torch.rand(selected_probs.shape,generator=generator).clamp_min(1e-8)
        gumbel=-torch.log(-torch.log(u))
        score=(selected_probs.log()+choice_temperature*(1-ratio)*gumbel).masked_fill(~unknown,float("inf"))
        threshold=score.sort(1).values.gather(1,remaining[:,None])
        remask=score<threshold
        next_input=candidate.masked_fill(remask,SPECIAL)
        if trace:
            rows.append({"round":step+1,"input":current[0].tolist(),
                         "candidate_before_remask":candidate[0].tolist(),
                         "probabilities":probs[0].tolist(),"sampled_token_probabilities":selected_probs[0].tolist(),
                         "choice_temperature":choice_temperature*(1-ratio),
                         "confidence_logp_plus_noise":[float(score[0,j]) if unknown[0,j] else None for j in range(L)],
                         "mask_len":int(remaining[0]),"next_input":next_input[0].tolist(),
                         "newly_kept_positions":[j for j in range(L) if unknown[0,j] and not remask[0,j]]})
        current=next_input
    # Official parallel_decode returns its saved full candidates, not cur_seqs.
    return candidate,rows

@torch.no_grad()
def cache_probe(model,truth,label):
    inputs=causal_inputs(truth)
    full,_=model(inputs,label)
    cache=None;diffs=[]
    for i in range(L):
        logits,cache=model(inputs[:,i:i+1],label,offset=i,cache=cache,use_cache=True)
        diffs.append(float((logits[:,0]-full[:,i]).abs().max()))
    return {"per_position_max_logit_difference":diffs,"maximum":max(diffs),
            "last_cache_shapes":[list(k.shape) for k,v in cache]}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--epochs",type=int,default=60)
    parser.add_argument("--output",default="experiments/output/morning-imagear2026")
    args=parser.parse_args()
    out=ROOT/args.output;out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);torch.manual_seed(2026)
    codec_path=ROOT/"experiments/output/morning-visualtokens2026/model.pt"
    split=json.loads((codec_path.parent/"split.json").read_text(encoding="utf-8"))
    spec=importlib.util.spec_from_file_location("lesson_vq",ROOT/"experiments/morning-visualtokens2026.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    codec=module.SmallVQ()
    codec.load_state_dict(torch.load(codec_path,map_location="cpu",weights_only=False)["state_dict"])
    codec.eval().requires_grad_(False)
    digits=load_digits()
    images=torch.tensor(digits.images[:,None]/16.,dtype=torch.float32)
    all_labels=torch.tensor(digits.target,dtype=torch.long)
    def encode(indices):
        with torch.no_grad():return codec.quantize(codec.encoder(images[indices]))[1].flatten(1)
    codes={name:encode(split[name]) for name in ["train","validation"]}
    labels={name:all_labels[split[name]] for name in ["train","validation"]}
    config={"codec":str(codec_path.relative_to(ROOT)),"codec_frozen":True,"split_source":str((codec_path.parent/"split.json").relative_to(ROOT)),
            "seed":2026,"epochs":args.epochs,"batch_size":64,"width":64,"heads":4,"layers":2,"mlp_width":128,
            "dropout":0.,"optimizer":"AdamW","learning_rate":.002,"weight_decay":.01,
            "sequence_length":16,"codebook_size":16,"special_id":16,"condition":"digit class embedding added at each position",
            "masked_training_count":"ceil(16*cos(pi*r/2)), r uniform[0,1), at least one",
            "masked_loss_reduction":"mean across all masked token positions in the minibatch",
            "sampling_rounds":5,"choice_temperature":1.,"categorical_temperature":1.,
            "versions":{"python":platform.python_version(),"torch":str(torch.__version__),"numpy":np.__version__}}
    save(out/"config.json",config);save(out/"split.json",split)
    models={};selections={};val_masks={}
    for kind in ["ar","masked"]:
        models[kind],selections[kind],val_masks[kind]=train_model(kind,codes["train"],labels["train"],codes["validation"],labels["validation"],out,args.epochs)
    # Both generators are selected and saved before test evaluation.
    codes["test"]=encode(split["test"]);labels["test"]=all_labels[split["test"]]
    test_mask=random_mask(len(codes["test"]),torch.Generator().manual_seed(5026))
    tests={}
    for kind,model in models.items():
        tests[kind]={"nll":validation_loss(model,codes["test"],labels["test"],test_mask),
                     "parameters":sum(p.numel() for p in model.parameters())}
    offsets=[int(torch.nonzero(labels["test"]==label)[0]) for label in range(10)]
    selected_codes=codes["test"][offsets]
    selected_labels=labels["test"][offsets]
    selected_indices=np.array(split["test"])[offsets]
    selected_pixels=images[selected_indices]
    with torch.no_grad():
        codec_images=codec.decode_ids(selected_codes.reshape(-1,4,4))
    probes={};arrays={"original":selected_pixels.numpy(),"codec":codec_images.numpy(),
                     "truth":selected_codes.numpy(),"dataset_indices":selected_indices,"labels":selected_labels.numpy()}
    for kind,model in models.items():
        sampler=sample_ar if kind=="ar" else sample_masked
        completed,trace=sampler(model,selected_labels,selected_codes[:,:4],seed=6026)
        generated,generation_trace=sampler(model,selected_labels,selected_codes[:,:0],seed=7026)
        with torch.no_grad():
            completed_images=codec.decode_ids(completed.reshape(-1,4,4))
            generated_images=codec.decode_ids(generated.reshape(-1,4,4))
        arrays[kind+"_completed"]=completed_images.numpy();arrays[kind+"_generated"]=generated_images.numpy()
        arrays[kind+"_completed_ids"]=completed.numpy();arrays[kind+"_generated_ids"]=generated.numpy()
        probes[kind]={"trace_batch_size":10,"trace_image_dataset_index":int(selected_indices[0]),
                      "condition":"first four true latent indices and class label",
                      "seed":6026,"completion_trace":trace,"full_generation_seed":7026,
                      "full_generation_trace":generation_trace,
                      "preserved_prefix":bool(torch.equal(completed[:,:4],selected_codes[:,:4])),
                      "completion_correct_unknown_tokens":int((completed[:,4:]==selected_codes[:,4:]).sum()),
                      "completion_unknown_tokens":120,
                      "per_image":[{"dataset_index":int(selected_indices[i]),"label":int(selected_labels[i]),
                                    "mse_to_original":float(((completed_images[i]-selected_pixels[i])**2).mean()),
                                    "codec_mse_to_original":float(((codec_images[i]-selected_pixels[i])**2).mean()),
                                    "correct_unknown_tokens":int((completed[i,4:]==selected_codes[i,4:]).sum())} for i in range(10)]}
        save(out/(kind+"-trace.json"),probes[kind])
    cache=cache_probe(models["ar"],selected_codes[:1],selected_labels[:1])
    with torch.no_grad():
        nll,inputs,logits=loss_for(models["ar"],selected_codes[:1],selected_labels[:1])
        teacher={"input_ids":inputs[0].tolist(),"labels":selected_codes[0].tolist(),
                 "probabilities":logits[0].softmax(-1).tolist(),"mean_nll":float(nll),
                 "per_position_nll":F.cross_entropy(logits.flatten(0,1),selected_codes[:1].flatten(),reduction="none").tolist()}
        m=test_mask[offsets[0]:offsets[0]+1]
        nll,inputs,logits=loss_for(models["masked"],selected_codes[:1],selected_labels[:1],m)
        masked_probe={"input_ids":inputs[0].tolist(),"labels":selected_codes[0].tolist(),"mask":m[0].tolist(),
                      "probabilities":logits[0].softmax(-1).tolist(),"masked_mean_nll":float(nll)}
    timings={}
    for kind,model in models.items():
        sampler=sample_ar if kind=="ar" else sample_masked
        sampler(model,selected_labels[:1],selected_codes[:1,:0],8026,trace=False)
        times=[]
        for _ in range(5):
            start=time.perf_counter()
            sampler(model,selected_labels[:1],selected_codes[:1,:0],8026,trace=False)
            times.append(time.perf_counter()-start)
        timings[kind]={"seconds":times,"median_seconds":statistics.median(times),"batch_size":1,"includes":"token sampling; excludes codec decoding","neural_calls":16 if kind=="ar" else 5}
    np.savez(out/"samples.npz",**arrays)
    np.savez(out/"tokens.npz",**{k:v.numpy() for k,v in codes.items()})
    save(out/"teacher-forcing.json",teacher);save(out/"masked-training-probe.json",masked_probe)
    result={"config":config,"selection":selections,"test":tests,"cache_equivalence":cache,
            "selected_test_offsets":offsets,"selected_dataset_indices":selected_indices.tolist(),
            "timings":timings,"completion":{k:{key:p[key] for key in ["preserved_prefix","completion_correct_unknown_tokens","completion_unknown_tokens","per_image"]} for k,p in probes.items()}}
    save(out/"results.json",result)
    print(json.dumps({"test":tests,"selection":selections,"cache_max_difference":cache["maximum"],
                      "correct_unknown_tokens":{k:p["completion_correct_unknown_tokens"] for k,p in probes.items()}},ensure_ascii=False),flush=True)

if __name__=="__main__":
    main()
