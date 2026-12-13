"""Small CPU experiment for GenAI-ML 2025 HW9.
A 16 x 16 sprite dataset, a fixed 4-channel codec, and a conditional denoiser.
Base training sees 12 identities in four conditions. Two new identities are
held out. Custom adaptation sees four plain-background references only.
The reference-conditioned branch is pretrained jointly on the 12 base IDs.
No downloaded model weights, external inference, or competition submission.
"""
from pathlib import Path
import argparse, copy, json, math, time, zipfile
import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
P = "morning-diffusioncustom2025"
OUT = ROOT / f"experiments/output/{P}"
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)
SEED=20359
N_BASE=12
T=32
D=32
BETAS=torch.linspace(.001,.20,T)
ABAR=(1-BETAS).cumprod(0)
Q=torch.tensor([[1,1,1],[1,-1,1],[1,1,-1],[1,-1,-1]],dtype=torch.float32)/2
CODEC_SCALE=.5
FG=torch.zeros(8,8,dtype=torch.bool);FG[2:6,2:6]=True
EYES=torch.zeros(8,8,dtype=torch.bool);EYES[3,2:6]=True
IDENTITY=FG & ~EYES
INSTRUCTION=(~FG) | EYES
CUSTOM_MASK=torch.zeros(1,1,8,8);CUSTOM_MASK[:,:,1:7,1:7]=1
CONDITIONS=["plain","snow","jungle","sunglasses"]

def tensor_list(x):
    return x.detach().cpu().tolist()

def encode(images):
    small=F.avg_pool2d(images*2-1,2)
    return CODEC_SCALE*torch.einsum("kc,bchw->bkhw",Q,small)

def decode(z):
    small=torch.einsum("kc,bkhw->bchw",Q,z/CODEC_SCALE)
    return F.interpolate((small+1)/2,scale_factor=2,mode="nearest")

def palettes():
    rng=np.random.default_rng(33)
    base=rng.uniform(.15,.85,size=(N_BASE,2,3)).astype(np.float32)
    novel=np.array([[[.85,.20,.55],[.25,.75,.90]],
                    [[.40,.85,.20],[.80,.35,.15]]],dtype=np.float32)
    return np.concatenate([base,novel])

def sprite(palette,condition,exposure=0.):
    bg=[[.70,.66,.59],[.83,.92,1.],[.15,.40,.22],[.70,.66,.59]][condition]
    im=np.broadcast_to(np.array(bg,dtype=np.float32)[:,None,None],(3,8,8)).copy()
    for y in range(2,6):
        for x in range(2,6):
            im[:,y,x]=np.clip(palette[(x-2)%2]+exposure,0,1)
    im[:,3,3:5]=.04
    if condition==3:im[:,3,2:6]=.02
    if condition==1:
        for y,x in [(0,1),(1,6),(6,1),(6,6),(7,3)]:
            im[:,y,x]=1.
    return np.repeat(np.repeat(im,2,axis=1),2,axis=2)

def make_dataset():
    pal=palettes()
    rows=[];ids=[];conds=[];exp=[]
    for identity in range(N_BASE):
        for condition in range(4):
            for exposure in [-.03,-.01,.01,.03]:
                rows.append(sprite(pal[identity],condition,exposure))
                ids.append(identity);conds.append(condition);exp.append(exposure)
    ref=torch.tensor(np.stack([sprite(p,0) for p in pal]))
    return pal,torch.tensor(np.stack(rows)),torch.tensor(ids),torch.tensor(conds),exp,ref

class CrossAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_q=nn.Linear(D,D,bias=False)
        self.to_k=nn.Linear(D,D,bias=False)
        self.to_v=nn.Linear(D,D,bias=False)
        self.to_out=nn.Linear(D,D)
    def forward(self,x,context,return_weights=False):
        b,c,h,w=x.shape
        query=self.to_q(x.flatten(2).transpose(1,2)).view(b,h*w,4,8).transpose(1,2)
        key=self.to_k(context).view(b,3,4,8).transpose(1,2)
        value=self.to_v(context).view(b,3,4,8).transpose(1,2)
        # First position is the constant zero BOS token.
        key=torch.cat([key[:,:,:1].detach(),key[:,:,1:]],dim=2)
        value=torch.cat([value[:,:,:1].detach(),value[:,:,1:]],dim=2)
        weights=(query@key.transpose(-1,-2)/(8**.5)).softmax(-1)
        out=(weights@value).transpose(1,2).reshape(b,h*w,D)
        out=self.to_out(out).transpose(1,2).reshape(b,D,h,w)
        return (out,weights) if return_weights else out

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1=nn.GroupNorm(4,D);self.conv1=nn.Conv2d(D,D,3,padding=1)
        self.norm2=nn.GroupNorm(4,D);self.conv2=nn.Conv2d(D,D,3,padding=1)
    def forward(self,x):
        h=self.conv1(F.silu(self.norm1(x)))
        return x+self.conv2(F.silu(self.norm2(h)))

class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.time=nn.Sequential(nn.Linear(16,D),nn.SiLU(),nn.Linear(D,D))
        self.input=nn.Conv2d(6,D,3,padding=1)
        self.block1=Block();self.attn=CrossAttention();self.block2=Block()
        self.norm=nn.GroupNorm(4,D);self.output=nn.Conv2d(D,4,3,padding=1)
        yy,xx=torch.meshgrid(torch.linspace(-1,1,8),torch.linspace(-1,1,8),indexing="ij")
        self.register_buffer("xy",torch.stack([xx,yy])[None])
        self.register_buffer("freq",torch.exp(-math.log(10000)*torch.arange(8)/7))
    def forward(self,z,t,context):
        angle=t.float()[:,None]*self.freq[None]
        time=self.time(torch.cat([angle.sin(),angle.cos()],-1))[:,:,None,None]
        x=self.input(torch.cat([z,self.xy.expand(z.shape[0],-1,-1,-1)],dim=1))+time
        x=self.block1(x)
        x=x+self.attn(x,context)
        return self.output(F.silu(self.norm(self.block2(x))))

class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.subjects=nn.Embedding(N_BASE,D)
        self.conditions=nn.Embedding(4,D)
        self.reference_encoder=nn.Sequential(nn.Flatten(),nn.Linear(256,64),nn.SiLU(),nn.Linear(64,D))
        self.denoiser=Denoiser()
    def context(self,ids,conditions,reference=None,new_token=None):
        if new_token is not None:
            subject=new_token[None].expand(len(ids),-1)
        elif reference is not None:
            subject=self.reference_encoder(reference)
        else:
            subject=self.subjects(ids)
        scene=self.conditions(conditions)
        return torch.stack([torch.zeros_like(subject),subject,scene],dim=1)

def add_noise(z,eps,t):
    a=ABAR[t][:,None,None,None]
    return a.sqrt()*z+(1-a).sqrt()*eps

def objective(pred,eps,mask):
    # The course denominator counts spatial positions, not channels.
    per=((pred-eps).square()*mask).sum((1,2,3))/mask.sum((1,2,3))
    return per.mean()

def fixed_probe(z,ids,conditions,seed,reference=None):
    g=torch.Generator().manual_seed(seed)
    return {"z":z,"ids":ids,"conditions":conditions,"reference":reference,
            "eps":torch.randn(z.shape,generator=g),
            "t":torch.randint(0,T,(len(z),),generator=g)}

@torch.no_grad()
def evaluate(model,probe,mask,new_token=None):
    c=model.context(probe["ids"],probe["conditions"],reference=probe["reference"],new_token=new_token)
    pred=model.denoiser(add_noise(probe["z"],probe["eps"],probe["t"]),probe["t"],c)
    return float(objective(pred,probe["eps"],mask))

@torch.no_grad()
def sample(model,ids,conditions,seed=71,guidance=3.,n=32,reference=None,new_token=None,capture=False):
    model.eval()
    g=torch.Generator().manual_seed(seed)
    z=torch.randn((len(ids),4,8,8),generator=g)
    context=model.context(ids,conditions,reference=reference,new_token=new_token)
    ts=torch.linspace(T-1,0,n).round().long()
    frames=[decode(z).clamp(0,1)] if capture else []
    trace=[]
    for i,t in enumerate(ts):
        tt=torch.full((2*len(ids),),int(t),dtype=torch.long)
        e=model.denoiser(torch.cat([z,z]),tt,torch.cat([torch.zeros_like(context),context]))
        eu,ec=e.chunk(2);eps=eu+guidance*(ec-eu)
        x0=(z-(1-ABAR[t]).sqrt()*eps)/ABAR[t].sqrt()
        fraction=float(((x0<-1)|(x0>1)).float().mean())
        x0=x0.clamp(-1,1)
        previous=ABAR[ts[i+1]] if i+1<len(ts) else torch.tensor(1.)
        z=previous.sqrt()*x0+(1-previous).sqrt()*eps
        trace.append({"call":i,"t":int(t),"latent_mean":float(z.mean()),"latent_std":float(z.std()),
                      "predicted_x0_clipped_fraction":fraction,
                      "first_pixel":tensor_list(z[0,:,0,0])})
        if capture and i in [0,7,15,23,len(ts)-1]:frames.append(decode(z).clamp(0,1))
    return decode(z).clamp(0,1),trace,frames

def scores(images,targets):
    err=(F.avg_pool2d(images,2)-F.avg_pool2d(targets,2)).square()
    return {"identity_rgb_mse":float(err[:,:,IDENTITY].mean()),
            "instruction_region_rgb_mse":float(err[:,:,INSTRUCTION].mean()),
            "full_rgb_mse":float(err.mean())}

def save_jpegs(images,name,folder):
    d=folder/name;d.mkdir(parents=True,exist_ok=True)
    for i,x in enumerate(images):
        a=(x.permute(1,2,0).numpy()*255).round().clip(0,255).astype(np.uint8)
        Image.fromarray(a).save(d/f"{i}.jpg",quality=95)
    archive=folder/f"{name}.zip"
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for i in range(len(images)):
            p=d/f"{i}.jpg";z.write(p,arcname=f"{name}/{i}.jpg")
    with zipfile.ZipFile(archive) as z:names=z.namelist()
    return {"folder":d.relative_to(ROOT).as_posix(),"archive":archive.relative_to(ROOT).as_posix(),
            "count":len(names),"members":names,"bytes":archive.stat().st_size,
            "saved_image_sizes":[list(Image.open(d/f"{i}.jpg").size) for i in range(len(images))]}

def adapt(base,refs,mode,steps,seed):
    model=copy.deepcopy(base)
    model.requires_grad_(False)
    token=nn.Parameter(base.subjects.weight[0].detach().clone())
    names=[]
    if mode!="token_only":
        names=["to_k","to_v"]
        if mode=="token_qkvo":names+=["to_q","to_out"]
        for name in names:getattr(model.denoiser.attn,name).requires_grad_(True)
    trainables=[token]+[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(trainables,lr=.003,weight_decay=0.)
    g=torch.Generator().manual_seed(seed)
    zrefs=encode(refs)
    val=fixed_probe(zrefs.repeat(12,1,1,1),torch.zeros(48,dtype=torch.long),
                    torch.zeros(48,dtype=torch.long),887)
    hist=[{"step":0,"fixed_masked_objective":evaluate(model,val,CUSTOM_MASK,token)}]
    original={k:v.detach().clone() for k,v in model.named_parameters()}
    first=None
    start=time.perf_counter()
    for step in range(1,steps+1):
        idx=torch.randint(0,4,(4,),generator=g)
        z=zrefs[idx]
        eps=torch.randn(z.shape,generator=g)
        t=torch.randint(0,T,(4,),generator=g)
        context=model.context(torch.zeros(4,dtype=torch.long),torch.zeros(4,dtype=torch.long),new_token=token)
        pred=model.denoiser(add_noise(z,eps,t),t,context)
        loss=objective(pred,eps,CUSTOM_MASK)
        opt.zero_grad(set_to_none=True);loss.backward()
        if step==1:
            first={"reference_indices":idx.tolist(),"timesteps":t.tolist(),
                   "latent_shape":list(z.shape),"context_shape":list(context.shape),
                   "mask_shape":list(CUSTOM_MASK.shape),"valid_spatial_positions":int(CUSTOM_MASK.sum()),
                   "loss":float(loss),"token_before":tensor_list(token),
                   "token_gradient":tensor_list(token.grad),
                   "parameter_gradient_norms":{k:float(v.grad.norm()) for k,v in model.named_parameters() if v.grad is not None},
                   "noisy_first_four":tensor_list(add_noise(z,eps,t)[0,:,0,0]),
                   "target_first_four":tensor_list(eps[0,:,0,0]),
                   "prediction_first_four":tensor_list(pred[0,:,0,0])}
        norm=nn.utils.clip_grad_norm_(trainables,1.)
        opt.step()
        if step==1:first.update({"gradient_global_norm_before_clip":float(norm),"token_after":tensor_list(token)})
        if step%25==0:
            hist.append({"step":step,"batch_masked_objective":float(loss),
                         "fixed_masked_objective":evaluate(model,val,CUSTOM_MASK,token)})
    updates={k:float((v-original[k]).norm()) for k,v in model.named_parameters()}
    weights={k:v.detach().clone() for k,v in model.state_dict().items()
             if any(k.startswith("denoiser.attn."+n+".") for n in names)}
    adapter={"mode":mode,"token":token.detach(),"weights":weights}
    torch.save(adapter,OUT/f"adapter-{mode}.pt")
    # Actual reload uses the saved base + only the saved custom entries.
    restored=ToyModel();restored.load_state_dict(torch.load(OUT/"base.pt",weights_only=True))
    saved=torch.load(OUT/f"adapter-{mode}.pt",weights_only=True)
    restored.load_state_dict(saved["weights"],strict=False)
    t=val["t"];noisy=add_noise(val["z"],val["eps"],t)
    with torch.no_grad():
        out1=model.denoiser(noisy,t,model.context(val["ids"],val["conditions"],new_token=token))
        out2=restored.denoiser(noisy,t,restored.context(val["ids"],val["conditions"],new_token=saved["token"]))
    return model,token.detach(),{"mode":mode,"steps":steps,"presentations":steps*4,
        "trainable_parameters":sum(p.numel() for p in trainables),
        "learning_rate":.003,"weight_decay":0.,"gradient_clip":1.,
        "history":hist,"first_update":first,"parameter_update_norms":updates,
        "adapter_reload_prediction_max_difference":float((out1-out2).abs().max()),
        "elapsed_seconds":time.perf_counter()-start}

@torch.no_grad()
def arithmetic(model,guidance):
    ids=torch.tensor([0,0,1,1]);conditions=torch.tensor([0,2,0,0])
    context=model.context(ids,conditions)
    initial=torch.randn((1,4,8,8),generator=torch.Generator().manual_seed(901))
    z=initial.repeat(4,1,1,1)
    rows=[];frames=[]
    for i,t in enumerate(range(T-1,-1,-1)):
        eps_pair=model.denoiser(torch.cat([z,z]),torch.full((8,),t,dtype=torch.long),
                               torch.cat([torch.zeros_like(context),context]))
        eu,ec=eps_pair.chunk(2);direction=ec-eu
        guided=eu+guidance*direction
        before=tensor_list(guided[3,:,0,0])
        guided[3]+=guidance*(direction[1]-direction[0])
        x0=((z-(1-ABAR[t]).sqrt()*guided)/ABAR[t].sqrt()).clamp(-1,1)
        ap=ABAR[t-1] if t>0 else torch.tensor(1.)
        z=ap.sqrt()*x0+(1-ap).sqrt()*guided
        rows.append({"call":i,"t":t,"epsilon_row3_before":before,
                     "direction_difference":tensor_list((direction[1]-direction[0])[:,0,0]),
                     "epsilon_row3_after":tensor_list(guided[3,:,0,0]),
                     "latent_row2_row3_rms_difference":float((z[2]-z[3]).square().mean().sqrt())})
        if i in [0,7,15,23,31]:frames.append(decode(z).clamp(0,1))
    return decode(z).clamp(0,1),rows,frames

def run(base_steps,adapt_steps):
    torch.manual_seed(SEED)
    pal,images,ids,conds,exposures,references=make_dataset()
    latent=encode(images)
    base=ToyModel()
    opt=torch.optim.AdamW(base.parameters(),lr=.001,weight_decay=0.)
    g=torch.Generator().manual_seed(SEED+1)
    # Fixed probes use exposure zero, absent from the four exposure values in training.
    vi=torch.arange(48)%N_BASE;vc=torch.arange(48)//N_BASE
    vimages=torch.tensor(np.stack([sprite(pal[i],int(c)) for i,c in zip(vi,vc)]))
    val=fixed_probe(encode(vimages),vi,vc,776)
    valref=fixed_probe(encode(vimages),vi,vc,776,reference=encode(references[vi]))
    fullmask=torch.ones(1,1,8,8)
    history=[{"step":0,"token_condition_loss":evaluate(base,val,fullmask),
              "reference_condition_loss":evaluate(base,valref,fullmask)}]
    first_base=None
    start=time.perf_counter()
    for step in range(1,base_steps+1):
        idx=torch.randint(0,len(images),(16,),generator=g)
        x=latent[idx];i=ids[idx];c=conds[idx]
        t=torch.randint(0,T,(16,),generator=g)
        eps=torch.randn(x.shape,generator=g)
        table_context=base.context(i,c)
        ref_context=base.context(i,c,reference=encode(references[i]))
        # Eight token-conditioned and eight image-conditioned examples in every batch.
        context=torch.cat([table_context[:8],ref_context[8:]],dim=0)
        drop=torch.rand((16,),generator=g)<.15
        context=context*~drop[:,None,None]
        pred=base.denoiser(add_noise(x,eps,t),t,context)
        loss=objective(pred,eps,fullmask)
        opt.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(base.parameters(),1.)
        opt.step()
        if first_base is None:first_base={"indices":idx.tolist(),"identities":i.tolist(),
            "conditions":c.tolist(),"t":t.tolist(),"dropped":drop.tolist(),"loss":float(loss)}
        if step%100==0:
            h={"step":step,"batch_masked_objective":float(loss),
               "token_condition_loss":evaluate(base,val,fullmask),
               "reference_condition_loss":evaluate(base,valref,fullmask)}
            history.append(h)
            print(json.dumps({"phase":"base",**h}),flush=True)
    base.eval();torch.save(base.state_dict(),OUT/"base.pt")
    base_time=time.perf_counter()-start
    custom_refs=torch.tensor(np.stack([sprite(pal[N_BASE],0,e) for e in [-.03,-.01,.01,.03]]))
    targets=torch.tensor(np.stack([sprite(pal[N_BASE],i) for i in range(4)]))
    arrays={"base_training_examples":images[:32].numpy(),"base_palettes":pal,
            "custom_references":custom_refs.numpy(),"reference_novel_input":references[N_BASE+1:N_BASE+2].numpy(),
            "novel_targets_four_conditions":targets.numpy(),"base_references":references[:N_BASE].numpy()}
    initial_token=base.subjects.weight[0].detach()
    novelids=torch.zeros(4,dtype=torch.long);fourconds=torch.arange(4)
    base_new,base_trace,base_frames=sample(base,novelids,fourconds,new_token=initial_token,capture=True)
    arrays["before_customization"]=base_new.numpy()
    results={"before_customization":scores(base_new,targets)}
    adapted={}
    adaptation=[]
    for mode in ["token_only","token_kv","token_qkvo"]:
        model,token,rec=adapt(base,custom_refs,mode,adapt_steps,SEED+2)
        generated,trace,frames=sample(model,novelids,fourconds,new_token=token,capture=True)
        rec["all_four_condition_scores"]=scores(generated,targets)
        rec["per_condition"]=[{"condition":CONDITIONS[i],**scores(generated[i:i+1],targets[i:i+1])} for i in range(4)]
        oldids=torch.tensor([0,1]);oldcond=torch.tensor([0,1])
        old,_,_=sample(model,oldids,oldcond,seed=82)
        oldtarget=torch.tensor(np.stack([sprite(pal[int(i)],int(c)) for i,c in zip(oldids,oldcond)]))
        rec["two_old_identity_scores"]=scores(old,oldtarget)
        rec["generation_trace"]=trace
        arrays[mode+"_generated"]=generated.numpy();arrays[mode+"_old_generated"]=old.numpy()
        arrays[mode+"_denoising_frames"]=torch.stack(frames).numpy()
        adaptation.append(rec);adapted[mode]=(model,token)
        print(json.dumps({"phase":mode,"score":rec["all_four_condition_scores"],
                          "reload_maxdiff":rec["adapter_reload_prediction_max_difference"]}),flush=True)
    oldbase,_,_=sample(base,torch.tensor([0,1]),torch.tensor([0,1]),seed=82)
    oldtarget=torch.tensor(np.stack([sprite(pal[0],0),sprite(pal[1],1)]))
    results["two_old_identity_base_scores"]=scores(oldbase,oldtarget)
    arrays["old_base_generated"]=oldbase.numpy();arrays["old_targets"]=oldtarget.numpy()
    # Novel reference identity has no parameter updates.
    ref=encode(references[N_BASE+1:N_BASE+2]).repeat(4,1,1,1)
    refout,reftrace,refframes=sample(base,novelids,fourconds,reference=ref,capture=True)
    reftarget=torch.tensor(np.stack([sprite(pal[N_BASE+1],i) for i in range(4)]))
    results["novel_reference"]={"all_four_condition_scores":scores(refout,reftarget),
        "per_condition":[{"condition":CONDITIONS[i],**scores(refout[i:i+1],reftarget[i:i+1])} for i in range(4)],
        "parameter_updates_for_this_identity":0,"trace":reftrace,
        "reference_embedding":tensor_list(base.reference_encoder(ref[:1]))}
    arrays["reference_generated"]=refout.numpy();arrays["reference_targets"]=reftarget.numpy()
    arrays["reference_denoising_frames"]=torch.stack(refframes).numpy()
    model,token=adapted["token_kv"]
    settings=[]
    for guidance,n in [(1.,32),(3.,32),(8.,32),(3.,8),(3.,4)]:
        gen,trace,_=sample(model,novelids,fourconds,new_token=token,guidance=guidance,n=n)
        key=f"guidance_{guidance:g}_steps_{n}"
        arrays[key]=gen.numpy()
        settings.append({"key":key,"guidance":guidance,"steps":n,
                         **scores(gen,targets),
                         "average_x0_clipped_fraction":sum(x["predicted_x0_clipped_fraction"] for x in trace)/len(trace)})
    ar=[]
    arithmetic_target=torch.tensor(sprite(pal[1],2))[None]
    for guidance in [1.,3.,8.]:
        gen,trace,frames=arithmetic(base,guidance)
        direct,_,_=sample(base,torch.tensor([1]),torch.tensor([2]),seed=901,guidance=guidance)
        key=f"arithmetic_guidance_{guidance:g}"
        arrays[key]=gen.numpy();arrays[key+"_direct"]=direct.numpy()
        arrays[key+"_frames"]=torch.stack(frames).numpy()
        ar.append({"guidance":guidance,"trace":trace,
                   "arithmetic_score":scores(gen[3:4],arithmetic_target),
                   "direct_prompt_score":scores(direct,arithmetic_target),
                   "plain_control_score":scores(gen[2:3],arithmetic_target)})
    bankcustom,_,_=sample(model,torch.zeros(30,dtype=torch.long),torch.ones(30,dtype=torch.long),
                          seed=661,new_token=token)
    bankref,_,_=sample(base,torch.zeros(30,dtype=torch.long),torch.full((30,),3,dtype=torch.long),
                      seed=662,reference=encode(references[N_BASE+1:N_BASE+2]).repeat(30,1,1,1))
    arrays["custom_bank_30"]=bankcustom.numpy();arrays["reference_bank_30"]=bankref.numpy()
    exports=[save_jpegs(bankcustom,"results_custom_diffusion",OUT/"local-custom"),
             save_jpegs(bankref,"results_blip_diffusion",OUT/"local-reference")]
    result={"config":{"seed":SEED,"torch":torch.__version__,"cpu_threads":2,"base_identities":N_BASE,
        "novel_identities":2,"conditions":CONDITIONS,"image_shape":[3,16,16],"latent_shape":[4,8,8],
        "codec":"2x2 average + orthonormal RGB-to-four-channel matrix","codec_scale":CODEC_SCALE,
        "Q":tensor_list(Q),"codec_reconstruction_max_difference":float((decode(encode(images))-images).abs().max()),
        "timesteps":T,"betas":BETAS.tolist(),"alpha_bar":ABAR.tolist(),"sampler":"DDIM eta=0 with x0 clipped to [-1,1]",
        "base_updates":base_steps,"base_batch":16,"base_presentations":base_steps*16,
        "training_rows":len(images),"exposure_values":[-.03,-.01,.01,.03],
        "base_token_reference_split_per_batch":[8,8],"condition_drop_probability":.15,
        "base_learning_rate":.001,"base_weight_decay":0.,"base_parameter_count":sum(p.numel() for p in base.parameters()),
        "base_elapsed_seconds":base_time,"adaptation_reference_images":4,
        "adaptation_seen_condition":"plain only","novel_evaluation_use":"score only after all adaptation updates",
        "identity_metric_pixels":int(IDENTITY.sum()),"instruction_metric_pixels":int(INSTRUCTION.sum())},
        "base_first_batch":first_base,"base_history":history,"adaptation":adaptation,
        "generation_scores":results,"sampler_settings":settings,"arithmetic":ar,"exports":exports}
    np.savez_compressed(OUT/"arrays.npz",**arrays)
    (OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"finished":True,"base_seconds":base_time,"scores":results,
                     "sampler_settings":settings,"export_counts":[x["count"] for x in exports]},ensure_ascii=False),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--base-steps",type=int,default=1600)
    parser.add_argument("--adapt-steps",type=int,default=250)
    args=parser.parse_args()
    run(args.base_steps,args.adapt_steps)
