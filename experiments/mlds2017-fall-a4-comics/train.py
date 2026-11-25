"""Matched-only versus matching-aware LSGAN on the original 2017 Fall A4 data."""
from pathlib import Path
import argparse,copy,json,platform,time
import numpy as np
import torch
from models import Generator,Discriminator,NOISE_DIM,encode_labels,parse_description,generator_loss,discriminator_loss
ROOT=Path(__file__).resolve().parent
QUERIES=["blue hair blue eyes","blue hair green eyes","blue hair red eyes","green hair blue eyes"]

def load_data(data=None):
    data=Path(data) if data else ROOT/"data"
    rows=json.loads((data/"manifest-full.json").read_text(encoding="utf-8"))
    images=np.load(data/"images.npy",mmap_mode="r")
    labels=torch.tensor([r["labels"] for r in rows])
    split=np.load(data/"split.npz")
    return rows,images,labels,encode_labels(labels),torch.tensor(split["train"]),torch.tensor(split["val"])

def image_batch(images,indices):
    return torch.from_numpy(np.array(images[indices.numpy()],copy=True)).float()/127.5-1

def wrong_indices(indices,all_labels,train_idx,rng):
    wrong=train_idx[torch.randint(len(train_idx),indices.shape,generator=rng)]
    same=(all_labels[wrong]==all_labels[indices]).all(1)
    while same.any():
        wrong[same]=train_idx[torch.randint(len(train_idx),(int(same.sum()),),generator=rng)]
        same=(all_labels[wrong]==all_labels[indices]).all(1)
    return wrong

def fixed_inputs(seed=20171231):
    z=torch.randn(5,NOISE_DIM,generator=torch.Generator().manual_seed(seed)).repeat(len(QUERIES),1)
    c=encode_labels(torch.tensor([parse_description(q) for q in QUERIES]).repeat_interleave(5,0))
    return z,c

@torch.no_grad()
def evaluate(g,d,images,labels,conditions,train_idx,val_idx):
    g.eval();d.eval();z,c=fixed_inputs();fake=g(z,c)
    wrong=wrong_indices(val_idx,labels,train_idx,torch.Generator().manual_seed(20171225))
    rs=[];ws=[]
    for start in range(0,len(val_idx),64):
        idx=val_idx[start:start+64];x=image_batch(images,idx)
        rs.append(d(x,conditions[idx]));ws.append(d(x,conditions[wrong[start:start+64]]))
    real=torch.cat(rs);bad=torch.cat(ws);group=fake.reshape(4,5,3,64,64)
    noise=torch.stack([(group[:,i]-group[:,j]).abs().mean() for i in range(5) for j in range(i+1,5)]).mean()
    eyes=torch.stack([(group[i]-group[j]).abs().mean() for i,j in [(0,1),(0,2),(1,2)]]).mean()
    hair=(group[0]-group[3]).abs().mean()
    return {"val_matching_score":float(real.mean()),"val_wrong_text_score":float(bad.mean()),"val_matching_gap":float((real-bad).mean()),"generated_score":float(d(fake,c).mean()),"same_text_noise_l1":float(noise),"same_z_eye_change_l1":float(eyes),"same_z_hair_change_l1":float(hair)},fake.numpy()

@torch.no_grad()
def nearest_training_images(generated,images,train_idx,rows):
    fake=torch.from_numpy(generated).flatten(1)
    best=torch.full((len(fake),),float("inf"));where=torch.zeros(len(fake),dtype=torch.long)
    for start in range(0,len(train_idx),128):
        ix=train_idx[start:start+128];real=image_batch(images,ix).flatten(1)
        mse=(fake.square().mean(1)[:,None]+real.square().mean(1)[None,:]-2*(fake@real.T)/fake.shape[1]).clamp_min(0)
        value,index=mse.min(1);improved=value<best
        best[improved]=value[improved];where[improved]=ix[index[improved]]
    return {"mean_mse":float(best.mean()),"mse":best.tolist(),"image_ids":[rows[i]["id"] for i in where.tolist()]}

def run_branch(name,initial_g,initial_d,out,data,steps,batch):
    start=time.perf_counter();rows,images,labels,conditions,train_idx,val_idx=load_data(data)
    g=Generator();d=Discriminator();g.load_state_dict(initial_g);d.load_state_dict(initial_d)
    go=torch.optim.Adam(g.parameters(),lr=.0002,betas=(.5,.999));do=torch.optim.Adam(d.parameters(),lr=.0002,betas=(.5,.999))
    rng=torch.Generator().manual_seed(20171215);negative_rng=torch.Generator().manual_seed(20171216)
    history=[];snapshots={};observed={0,100,500,1000,2000,3000,steps}
    m,fake=evaluate(g,d,images,labels,conditions,train_idx,val_idx);history.append({"step":0,**m});snapshots["step_0"]=fake
    for step in range(1,steps+1):
        idx=train_idx[torch.randint(len(train_idx),(batch,),generator=rng)]
        wrong=wrong_indices(idx,labels,train_idx,negative_rng)
        x=image_batch(images,idx);c=conditions[idx]
        g.eval();d.train()
        for p in d.parameters():p.requires_grad_(True)
        do.zero_grad(set_to_none=True);z=torch.randn(batch,NOISE_DIM,generator=rng)
        with torch.no_grad():generated=g(z,c)
        real_score,fake_score=d(x,c),d(generated,c)
        wrong_score=d(x,conditions[wrong]) if name=="mismatch" else None
        dl=discriminator_loss(real_score,fake_score,wrong_score)
        dl.backward();do.step()
        d.eval();g.train()
        for p in d.parameters():p.requires_grad_(False)
        for _ in range(2):
            go.zero_grad(set_to_none=True);z=torch.randn(batch,NOISE_DIM,generator=rng)
            gl=generator_loss(d(g(z,c),c));gl.backward();go.step()
        if step in observed or step%500==0:
            m,fake=evaluate(g,d,images,labels,conditions,train_idx,val_idx)
            history.append({"step":step,"d_loss":float(dl.detach()),"g_loss_last":float(gl.detach()),**m})
            if step in observed:snapshots["step_"+str(step)]=fake
            print(name,step,"D",round(float(dl.detach()),5),"G",round(float(gl.detach()),5),"gap",round(m["val_matching_gap"],4),"seconds",round(time.perf_counter()-start,1),flush=True)
    for p in d.parameters():p.requires_grad_(True)
    final,generated=evaluate(g,d,images,labels,conditions,train_idx,val_idx)
    nearest=nearest_training_images(generated,images,train_idx,rows)
    state={"generator":g.state_dict(),"discriminator":d.state_dict(),"branch":name,"steps":steps,"base":16,"queries":QUERIES}
    torch.save(state,out/(name+".pt"))
    np.savez_compressed(out/(name+"-arrays.npz"),generated=generated,**snapshots)
    result={"branch":name,"d_updates":steps,"g_updates":2*steps,"elapsed_seconds":time.perf_counter()-start,"history":history,"final":final,"nearest_training_images":nearest}
    (out/(name+"-results.json")).write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result

def run(data=None,out=None,steps=4000,batch=32):
    data=Path(data) if data else ROOT/"data";out=Path(out) if out else ROOT/"outputs";out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);torch.manual_seed(20171214)
    initial_g=copy.deepcopy(Generator().state_dict());initial_d=copy.deepcopy(Discriminator().state_dict())
    rows,images,labels,conditions,train_idx,val_idx=load_data(data)
    result={"environment":{"python":platform.python_version(),"torch":str(torch.__version__),"numpy":np.__version__,"device":"cpu","threads":torch.get_num_threads()},"config":{"image_size":64,"selected_images":len(rows),"train_images":len(train_idx),"validation_images":len(val_idx),"initial_seed":20171214,"training_seed":20171215,"mismatch_seed":20171216,"evaluation_seed":20171231,"steps":steps,"batch":batch,"g_updates_per_d":2,"learning_rate":.0002,"adam_betas":[.5,.999],"noise_dim":100,"condition_dim":23,"g_parameters":sum(p.numel() for p in Generator().parameters()),"d_parameters":sum(p.numel() for p in Discriminator().parameters()),"g_base":16,"d_base":16,"sampling":"uniform with replacement over training image indices","discriminator_negative_weights":{"matched":{"fake":.5},"mismatch":{"fake":.25,"wrong_text_real_image":.25}},"real_weight":.5,"queries":QUERIES,"checkpoint_selection":"fixed final step, identical budget for both branches","validation_usage":"report discriminator matching scores; no gradients or image selection"},"branches":{}}
    for name in ["matched","mismatch"]:
        result["branches"][name]=run_branch(name,initial_g,initial_d,out,data,steps,batch)
        (out/"results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path);p.add_argument("--out",type=Path);p.add_argument("--steps",type=int,default=4000);p.add_argument("--batch",type=int,default=32);a=p.parse_args()
    run(a.data,a.out,a.steps,a.batch)
