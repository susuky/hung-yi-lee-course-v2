"""Audio BERT 1: masked acoustic pretraining and small-label speaker classification.

The experiment uses existing 2023 HW4 real Mel features, with a fresh utterance
split and training-only normalization. Original source archives are read-only.
"""
from pathlib import Path
import copy, csv, importlib.util, json, math, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/audio-bert-pretraining-2020"
FIG = ROOT / "assets/diagrams/audio-bert-pretraining-2020"
SOURCE = ROOT / "experiments/output/speaker-verification-2020"
CONFIG = dict(seed=20261122, threads=4, frame_dim=40, max_frames=240,
              downsample=3, width=48, heads=4, layers=2, feedforward=96,
              dropout=0.1, mask_probability=0.15, mask_span=3,
              pretrain_steps=1500, pretrain_batch=16, pretrain_lr=0.001,
              warmup_fraction=0.07, downstream_classes=24,
              label_counts=[1,4,12], probe_steps=400, probe_batch=24,
              probe_lr=0.01, finetune_lr=0.0005)
torch.set_num_threads(CONFIG["threads"])

def plain(v):
    if isinstance(v, dict): return {str(k):plain(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)): return [plain(x) for x in v]
    if torch.is_tensor(v): return v.detach().cpu().tolist()
    if isinstance(v,np.ndarray): return v.tolist()
    if isinstance(v,np.generic): return v.item()
    return v

def write_json(name, obj):
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/name).write_text(json.dumps(plain(obj),ensure_ascii=False,indent=2),encoding="utf-8")

def prepare_data():
    src = torch.load(SOURCE/"features.pt",map_location="cpu",weights_only=False)
    manifest = json.loads((SOURCE/"dataset.json").read_text(encoding="utf-8"))
    records = [r for r in manifest["records"] if r["split"]=="train"]
    rows, lengths, new_records = [], [], []
    for r in records:
        i=r["index"]; n=min(int(src["lengths"][i]), CONFIG["max_frames"])
        n=n//CONFIG["downsample"]*CONFIG["downsample"]
        start=(int(src["lengths"][i])-n)//2
        row=torch.zeros(CONFIG["max_frames"],CONFIG["frame_dim"])
        row[:n]=src["raw"][i,:,start:start+n].T
        rows.append(row);lengths.append(n)
        new_records.append(dict(r,local_index=len(rows)-1,local_crop_start=start,
                                local_crop_end=start+n,retained_frames=n))
    raw=torch.stack(rows);lengths=torch.tensor(lengths)
    slots=torch.tensor([r["slot"] for r in records])
    labels=torch.tensor([r["label"] for r in records])
    pre_idx=torch.where(slots<16)[0]
    valid_idx=torch.where(slots==16)[0]
    train_values=torch.cat([raw[i,:lengths[i]].double() for i in pre_idx],dim=0)
    mean=train_values.mean(0).float();std=train_values.std(0,correction=0).float()
    frame_valid=torch.arange(CONFIG["max_frames"])[None,:]<lengths[:,None]
    normalized=(raw-mean)/std
    normalized=normalized.masked_fill(~frame_valid[:,:,None],0)
    r=CONFIG["downsample"]; x=normalized.reshape(len(raw),CONFIG["max_frames"]//r,r*CONFIG["frame_dim"])
    valid=torch.arange(x.shape[1])[None,:]<(lengths//r)[:,None]
    selected=torch.where(labels<CONFIG["downstream_classes"])[0]
    data=dict(raw=raw,x=x,valid=valid,lengths=lengths,labels=labels,slots=slots,
              pretrain_indices=pre_idx,validation_indices=valid_idx,
              downstream_indices=selected,mean=mean,std=std)
    OUT.mkdir(parents=True,exist_ok=True)
    torch.save(data,OUT/"features.pt")
    record=dict(source_cache=(SOURCE/"features.pt").relative_to(ROOT).as_posix(),
                source_dataset=manifest["data_dir"],source=manifest["source"],
                config=CONFIG,records=new_records,
                pretraining_indices=pre_idx.tolist(),validation_indices=valid_idx.tolist(),
                downstream_indices=selected.tolist(),
                normalization_frames=len(train_values),mean=mean.tolist(),std=std.tolist(),
                protocol={"pretrain":"All 120 source train speakers, slots 0 through 15; labels unused in objective.",
                          "monitor":"One fresh utterance per pretraining speaker, slot 16; fixed masks and final step, no checkpoint selection.",
                          "downstream":"First 24 source training speakers. First 1/4/12 slots for labels; slots16-19 validation; slots20-23 test.",
                          "test_use":"All downstream test metrics computed only after fixed 400-step training.",
                          "crop":"Central at most 240 source-cache frames, rounded down to a multiple of 3.",
                          "normalization":"Mean and population standard deviation from valid pretraining frames only.",
                          "session_metadata":manifest["session_information"]})
    write_json("dataset.json",record);write_json("config.json",CONFIG)
    print(json.dumps({"data":list(x.shape),"pretrain":len(pre_idx),"monitor":len(valid_idx),
                      "downstream":len(selected),"normalization_frames":len(train_values)},ensure_ascii=False),flush=True)
    return data,record

def load_data():
    return (torch.load(OUT/"features.pt",map_location="cpu",weights_only=False),
            json.loads((OUT/"dataset.json").read_text(encoding="utf-8")))

def positional_encoding(length,width):
    t=torch.arange(length,dtype=torch.float32)[:,None]
    freq=torch.exp(torch.arange(0,width,2,dtype=torch.float32)*(-math.log(10000)/width))
    out=torch.zeros(length,width);out[:,0::2]=torch.sin(t*freq);out[:,1::2]=torch.cos(t*freq)
    return out

class TinyMAM(nn.Module):
    def __init__(self):
        super().__init__()
        d=CONFIG["frame_dim"]*CONFIG["downsample"];h=CONFIG["width"]
        self.projection=nn.Linear(d,h)
        self.input_norm=nn.LayerNorm(h)
        self.dropout=nn.Dropout(CONFIG["dropout"])
        self.register_buffer("position",positional_encoding(CONFIG["max_frames"]//CONFIG["downsample"],h))
        self.layers=nn.ModuleList([nn.TransformerEncoderLayer(
            h,CONFIG["heads"],CONFIG["feedforward"],CONFIG["dropout"],
            activation="gelu",batch_first=True,norm_first=False) for _ in range(CONFIG["layers"])])
        self.prediction=nn.Sequential(nn.Linear(h,h),nn.GELU(),nn.LayerNorm(h),nn.Linear(h,d))
    def encode(self,x,valid):
        h=self.dropout(self.input_norm(self.projection(x)+self.position[None,:x.shape[1]]))
        all_layers=[]
        for layer in self.layers:
            h=layer(h,src_key_padding_mask=~valid)
            h=h.masked_fill(~valid[:,:,None],0)
            all_layers.append(h)
        return torch.stack(all_layers,dim=1)
    def forward(self,x,valid):
        layers=self.encode(x,valid)
        return self.prediction(layers[:,-1]),layers

def initialize_model():
    torch.manual_seed(CONFIG["seed"])
    model=TinyMAM()
    torch.save({"model":model.state_dict(),"config":CONFIG},OUT/"initial-model.pt")
    return model

def restore_model(filename):
    model=TinyMAM()
    obj=torch.load(OUT/filename,map_location="cpu",weights_only=False)
    model.load_state_dict(obj["model"]);model.eval()
    return model,obj

def mask_batch(x,valid,generator,force_branch=None):
    """One corruption branch per utterance; all expanded span targets enter L1."""
    corrupted=x.clone();target_mask=torch.zeros_like(valid);branches=[]
    for b in range(len(x)):
        n=int(valid[b].sum());c=CONFIG["mask_span"]
        number=max(1,int(n*CONFIG["mask_probability"]//c))
        starts=torch.randperm(n-c+1,generator=generator)[:number]
        chosen=torch.unique((starts[:,None]+torch.arange(c)[None,:]).flatten())
        target_mask[b,chosen]=True
        if force_branch is None:
            dice=float(torch.rand((),generator=generator))
            branch=0 if dice<0.8 else (1 if dice<0.9 else 2)
        else:branch=force_branch
        if branch==0:corrupted[b,chosen]=0
        elif branch==1:
            replacements=torch.randint(n,(len(chosen),),generator=generator)
            corrupted[b,chosen]=x[b,replacements]
        branches.append(branch)
    return corrupted,target_mask,torch.tensor(branches)

def masked_l1(prediction,target,mask):
    return (prediction[mask]-target[mask]).abs().mean()

@torch.no_grad()
def evaluate_reconstruction(model,x,valid,mask):
    model.eval();total=0.;count=0;predictions=[]
    corrupted=x.masked_fill(mask[:,:,None],0)
    for a in range(0,len(x),32):
        pred,_=model(corrupted[a:a+32],valid[a:a+32])
        err=(pred-x[a:a+32]).abs()[mask[a:a+32]]
        total+=float(err.sum());count+=err.numel();predictions.append(pred)
    return total/count,torch.cat(predictions)

def interpolate_visible(x,valid,mask):
    out=x.clone()
    for b in range(len(x)):
        visible=torch.where(valid[b]&~mask[b])[0].tolist()
        for t in torch.where(mask[b])[0].tolist():
            left=[j for j in visible if j<t];right=[j for j in visible if j>t]
            if left and right:
                l,r=left[-1],right[0];out[b,t]=x[b,l]*(r-t)/(r-l)+x[b,r]*(t-l)/(r-l)
            elif left:out[b,t]=x[b,left[-1]]
            else:out[b,t]=x[b,right[0]]
    return out

def pretrain(data):
    model=initialize_model()
    ids=data["pretrain_indices"];vi=data["validation_indices"]
    x,valid=data["x"],data["valid"];vx,vv=x[vi],valid[vi]
    mg=torch.Generator().manual_seed(CONFIG["seed"]+1)
    _,vm,_=mask_batch(vx,vv,mg,force_branch=0)
    before,initial_predictions=evaluate_reconstruction(model,vx,vv,vm)
    baseline_zero=float(vx[vm].abs().mean())
    interpolated=interpolate_visible(vx,vv,vm)
    baseline_interpolation=float((interpolated[vm]-vx[vm]).abs().mean())
    torch.save({"indices":vi,"x":vx,"valid":vv,"mask":vm,
                "initial_predictions":initial_predictions,"interpolation":interpolated},OUT/"reconstruction-monitor.pt")
    generator=torch.Generator().manual_seed(CONFIG["seed"]+2)
    optimizer=torch.optim.Adam(model.parameters(),lr=CONFIG["pretrain_lr"])
    steps=CONFIG["pretrain_steps"];warm=max(1,int(steps*CONFIG["warmup_fraction"]))
    trace=[dict(step=0,validation_masked_mae=before)]
    running=[];counts=torch.zeros(3,dtype=torch.long);selected_count=0;valid_count=0
    start=time.perf_counter()
    for step in range(1,steps+1):
        model.train()
        pick=ids[torch.randint(len(ids),(CONFIG["pretrain_batch"],),generator=generator)]
        xb,vb=x[pick],valid[pick];corrupted,mask,branches=mask_batch(xb,vb,generator)
        factor=step/warm if step<=warm else (steps-step)/(steps-warm)
        for group in optimizer.param_groups:group["lr"]=CONFIG["pretrain_lr"]*factor
        pred,_=model(corrupted,vb);loss=masked_l1(pred,xb,mask)
        optimizer.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
        running.append(float(loss.detach()))
        counts+=torch.bincount(branches,minlength=3)
        selected_count+=int(mask.sum());valid_count+=int(vb.sum())
        if step%150==0 or step==steps:
            val,preds=evaluate_reconstruction(model,vx,vv,vm)
            row=dict(step=step,training_mean_last150=float(np.mean(running[-150:])),
                     validation_masked_mae=val,learning_rate=optimizer.param_groups[0]["lr"])
            trace.append(row);print(json.dumps(row),flush=True)
    seconds=time.perf_counter()-start
    torch.save({"model":model.state_dict(),"config":CONFIG,"step":steps},OUT/"pretrained-model.pt")
    final,final_predictions=evaluate_reconstruction(model,vx,vv,vm)
    monitor=torch.load(OUT/"reconstruction-monitor.pt",weights_only=False)
    monitor["final_predictions"]=final_predictions;torch.save(monitor,OUT/"reconstruction-monitor.pt")
    result=dict(steps=steps,seconds=seconds,parameter_count=sum(p.numel() for p in model.parameters()),
                encoder_parameters=sum(p.numel() for n,p in model.named_parameters() if not n.startswith("prediction.")),
                initial_mae=before,final_mae=final,zero_mae=baseline_zero,interpolation_mae=baseline_interpolation,
                branch_counts=counts.tolist(),target_positions=selected_count,
                valid_positions=valid_count,target_fraction=selected_count/valid_count,
                monitoring_target_positions=int(vm.sum()),trace=trace)
    write_json("pretraining.json",result)
    return result


def pool_stats(h,valid):
    mask=valid[:,:,None].to(h.dtype);count=mask.sum(1)
    mean=(h*mask).sum(1)/count
    var=((h-mean[:,None])**2*mask).sum(1)/count
    return torch.cat([mean,torch.sqrt(var+1e-5)],dim=-1)

def mel_stats(x,valid):
    r=CONFIG["downsample"];d=CONFIG["frame_dim"]
    frames=x.reshape(len(x),x.shape[1]*r,d)
    return pool_stats(frames,valid.repeat_interleave(r,dim=1))

class Probe(nn.Module):
    def __init__(self,route):
        super().__init__();self.route=route
        self.mix_logits=nn.Parameter(torch.zeros(CONFIG["layers"])) if route=="pretrained_weighted" else None
        dim=2*CONFIG["frame_dim"] if route=="mel_statistics" else 2*CONFIG["width"]
        self.classifier=nn.Linear(dim,CONFIG["downstream_classes"])
    def features(self,layers,valid):
        if self.mix_logits is None: h=layers[:,-1]
        else:h=(layers*self.mix_logits.softmax(0)[None,:,None,None]).sum(1)
        return pool_stats(h,valid)
    def forward(self,layers,valid):
        return self.classifier(self.features(layers,valid))

@torch.no_grad()
def encode_batches(model,x,valid):
    model.eval()
    return torch.cat([model.encode(x[a:a+32],valid[a:a+32]) for a in range(0,len(x),32)])

def prepare_probe_cache(data):
    ids=data["downstream_indices"];x=data["x"][ids];valid=data["valid"][ids]
    initial,_=restore_model("initial-model.pt");pretrained,_=restore_model("pretrained-model.pt")
    cache=dict(indices=ids,x=x,valid=valid,labels=data["labels"][ids],slots=data["slots"][ids],
               initial=encode_batches(initial,x,valid),pretrained=encode_batches(pretrained,x,valid),
               mel_statistics=mel_stats(x,valid))
    torch.save(cache,OUT/"probe-cache.pt")
    return cache

def route_layers(cache,route,picks,encoder=None):
    if encoder is not None:return encoder.encode(cache["x"][picks],cache["valid"][picks])
    return cache["initial" if route=="initial_frozen" else "pretrained"][picks]

@torch.no_grad()
def evaluate_probe(cache,route,probe,picks,encoder=None):
    probe.eval()
    if encoder is not None:encoder.eval()
    logits=[]
    for a in range(0,len(picks),32):
        ix=picks[a:a+32]
        if route=="mel_statistics":score=probe.classifier(cache["mel_statistics"][ix])
        else:score=probe(route_layers(cache,route,ix,encoder),cache["valid"][ix])
        logits.append(score)
    logits=torch.cat(logits);truth=cache["labels"][picks];prob=logits.softmax(-1);pred=logits.argmax(-1)
    return dict(count=len(picks),correct=int((pred==truth).sum()),
                accuracy=float((pred==truth).float().mean()),loss=float(F.cross_entropy(logits,truth)),
                source_indices=cache["indices"][picks],labels=truth,predictions=pred,probabilities=prob,
                confusion=torch.bincount(truth*CONFIG["downstream_classes"]+pred,
                    minlength=CONFIG["downstream_classes"]**2).reshape(CONFIG["downstream_classes"],-1))

ROUTES=["mel_statistics","initial_frozen","pretrained_last","pretrained_weighted",
        "initial_finetune","pretrained_finetune"]

def train_one_probe(cache,route,label_count):
    torch.manual_seed(CONFIG["seed"]+10)
    probe=Probe(route)
    encoder=None
    if route.endswith("_finetune"):
        encoder,_=restore_model("initial-model.pt" if route=="initial_finetune" else "pretrained-model.pt")
        for name,p in encoder.named_parameters():
            if name.startswith("prediction."):p.requires_grad_(False)
        parameters=[{"params":[p for p in encoder.parameters() if p.requires_grad],"lr":CONFIG["finetune_lr"]},
                    {"params":probe.parameters(),"lr":CONFIG["probe_lr"]}]
    else:parameters=[{"params":probe.parameters(),"lr":CONFIG["probe_lr"]}]
    torch.manual_seed(CONFIG["seed"]+11)
    optimizer=torch.optim.Adam(parameters)
    tr=torch.where(cache["slots"]<label_count)[0]
    va=torch.where((cache["slots"]>=16)&(cache["slots"]<20))[0]
    te=torch.where(cache["slots"]>=20)[0]
    generator=torch.Generator().manual_seed(CONFIG["seed"]+100+label_count)
    trace=[];start=time.perf_counter()
    for step in range(1,CONFIG["probe_steps"]+1):
        probe.train()
        if encoder is not None:encoder.train()
        ix=tr[torch.randint(len(tr),(CONFIG["probe_batch"],),generator=generator)]
        if route=="mel_statistics":logits=probe.classifier(cache["mel_statistics"][ix])
        else:logits=probe(route_layers(cache,route,ix,encoder),cache["valid"][ix])
        loss=F.cross_entropy(logits,cache["labels"][ix])
        optimizer.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(list(probe.parameters())+([] if encoder is None else list(encoder.parameters())),5.)
        optimizer.step()
        if step%100==0:trace.append({"step":step,"batch_loss":float(loss.detach())})
    result=dict(route=route,labels_per_class=label_count,train_count=len(tr),
                steps=CONFIG["probe_steps"],seconds=time.perf_counter()-start,
                train=evaluate_probe(cache,route,probe,tr,encoder),
                validation=evaluate_probe(cache,route,probe,va,encoder),
                test=evaluate_probe(cache,route,probe,te,encoder),trace=trace,
                classifier_parameters=sum(p.numel() for p in probe.parameters()),
                encoder_updated=encoder is not None,
                layer_weights=None if probe.mix_logits is None else probe.mix_logits.softmax(0).detach().tolist())
    checkpoint={"probe":probe.state_dict(),"route":route,"labels_per_class":label_count,
                "config":CONFIG,"encoder":None if encoder is None else encoder.state_dict()}
    stem=f"{route}-labels{label_count}"
    torch.save(checkpoint,OUT/(stem+".pt"));write_json(stem+".json",result)
    with (OUT/(stem+"-test.csv")).open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f);writer.writerow(["source_index","label","prediction"]+[f"p_{j}" for j in range(CONFIG["downstream_classes"])])
        for ix,y,p,probs in zip(result["test"]["source_indices"],result["test"]["labels"],result["test"]["predictions"],result["test"]["probabilities"]):
            writer.writerow([int(ix),int(y),int(p)]+probs.tolist())
    print(json.dumps({"route":route,"labels":label_count,"train_correct":result["train"]["correct"],
                      "test_correct":result["test"]["correct"],"test_count":result["test"]["count"],
                      "weights":result["layer_weights"]}),flush=True)
    return plain(result)

def train_probes(data):
    cache=prepare_probe_cache(data);results=[]
    for n in CONFIG["label_counts"]:
        for route in ROUTES:results.append(train_one_probe(cache,route,n))
    write_json("downstream.json",{"results":results,"routes":ROUTES,
                                "test_queries_per_run":CONFIG["downstream_classes"]*4})
    return results

def restore_probe(route,label_count):
    ck=torch.load(OUT/f"{route}-labels{label_count}.pt",map_location="cpu",weights_only=False)
    probe=Probe(route);probe.load_state_dict(ck["probe"]);probe.eval()
    model,_=restore_model("initial-model.pt" if route.startswith("initial") else "pretrained-model.pt")
    if ck["encoder"] is not None:model.load_state_dict(ck["encoder"])
    model.eval()
    return model,probe

@torch.no_grad()
def perturbation_analysis():
    cache=torch.load(OUT/"probe-cache.pt",map_location="cpu",weights_only=False)
    te=torch.where(cache["slots"]>=20)[0]
    x,valid,y=cache["x"][te],cache["valid"][te],cache["labels"][te]
    gen=torch.Generator().manual_seed(CONFIG["seed"]+300)
    noise=torch.randn(x.shape,generator=gen).masked_fill(~valid[:,:,None],0)
    model,probe=restore_probe("pretrained_weighted",12)
    random_model,_=restore_model("initial-model.pt")
    clean={"pretrained":model.encode(x,valid),"initial":random_model.encode(x,valid)}
    records=[]
    for sigma in [0.,0.05,0.1,0.2,0.4]:
        perturbed=x+sigma*noise
        outputs={"pretrained":model.encode(perturbed,valid),"initial":random_model.encode(perturbed,valid)}
        row=dict(sigma=sigma,count=len(x),input_mean_ratio=float(((perturbed-x).flatten(1).norm(dim=1)/x.flatten(1).norm(dim=1)).mean()))
        for name in outputs:
            diff=(outputs[name]-clean[name]).flatten(2).norm(dim=2)
            base=clean[name].flatten(2).norm(dim=2)
            ratio=diff/base
            row[name]=dict(mean_ratio=ratio.mean(0),sum_ratio=ratio.sum(0),
                           mean_difference_norm=diff.mean(0),mean_clean_norm=base.mean(0))
        logits=probe(outputs["pretrained"],valid);prediction=logits.argmax(-1)
        row["classification_correct"]=int((prediction==y).sum())
        row["prediction_changes"]=int((prediction!=probe(clean["pretrained"],valid).argmax(-1)).sum())
        records.append(row)
    write_json("perturbation.json",{"noise":"Seeded Gaussian in standardized 40-bin Mel space, padded positions excluded.",
                                  "classification":"Frozen pretrained encoder and learned two-layer mixing, 12 labels/class.",
                                  "records":records})
    torch.save(dict(x=x,valid=valid,labels=y,noise=noise,source_indices=cache["indices"][te]),
               OUT/"perturbation-input.pt")
    return plain(records)
