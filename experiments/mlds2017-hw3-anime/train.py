"""Run the paired conditional-GAN experiment on the saved 68-image subset."""
from __future__ import annotations
import argparse, copy, json, time, platform
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from models import Generator, Discriminator, NOISE_DIM, parse_description, encode_labels, discriminator_loss, generator_loss

ROOT = Path(__file__).resolve().parent
CONDITIONS = ["blonde hair blue eyes", "red hair green eyes", "blue hair blue eyes", "black hair purple eyes", "green hair green eyes", "pink hair red eyes"]

def load_data(root=ROOT):
    rows = json.loads((root/"data/manifest.json").read_text(encoding="utf-8"))
    arrays = [np.array(Image.open(root/"data/images"/(r["id"]+".jpg")).convert("RGB").resize((64,64), Image.Resampling.BILINEAR), dtype=np.float32)/127.5-1 for r in rows]
    images = torch.from_numpy(np.stack(arrays).transpose(0,3,1,2).copy())
    labels = torch.tensor([parse_description(r["description"]) for r in rows])
    return rows, images, labels, encode_labels(labels)

def mismatch_index_pool(labels):
    return [torch.where(torch.any(labels != label, dim=1))[0] for label in labels]

def choose_mismatch(indices, pool, rng):
    return torch.tensor([int(pool[i][torch.randint(len(pool[i]),(1,),generator=rng)]) for i in indices.tolist()])

def evaluation_inputs(seed=901):
    labels = torch.tensor([parse_description(s) for s in CONDITIONS]).repeat_interleave(5,0)
    # The same five noise vectors are reused across all six descriptions.
    z = torch.randn(5, NOISE_DIM, generator=torch.Generator().manual_seed(seed)).repeat(len(CONDITIONS),1)
    return z, encode_labels(labels)

@torch.no_grad()
def evaluate(g, d, images, labels, conditions, pool):
    g.eval(); d.eval()
    z, c = evaluation_inputs()
    fake = g(z,c)
    # Every real image is paired with the first available different condition.
    wrong = torch.tensor([int(p[0]) for p in pool])
    real_scores = d(images, conditions)
    wrong_scores = d(images, conditions[wrong])
    fake_scores = d(fake,c)
    grouped = fake.reshape(len(CONDITIONS),5,3,64,64)
    per_condition = []
    for batch in grouped:
        per_condition.append(float(torch.stack([(batch[i]-batch[j]).abs().mean() for i in range(5) for j in range(i+1,5)]).mean()))
    condition_shift = float(torch.stack([(grouped[i]-grouped[j]).abs().mean() for i in range(len(CONDITIONS)) for j in range(i+1,len(CONDITIONS))]).mean())
    mse = (fake[:,None]-images[None]).square().mean((2,3,4))
    nearest_mse, nearest_index = mse.min(1)
    return {
        "d_real_mean":float(real_scores.mean()),
        "d_wrong_text_mean":float(wrong_scores.mean()),
        "d_matching_gap":float((real_scores-wrong_scores).mean()),
        "d_fake_mean":float(fake_scores.mean()),
        "noise_diversity_l1":float(np.mean(per_condition)),
        "noise_diversity_l1_by_condition":per_condition,
        "same_noise_condition_shift_l1":condition_shift,
        "nearest_real_mse_mean":float(nearest_mse.mean()),
        "nearest_real_indices":nearest_index.tolist(),
        "nearest_real_mse":nearest_mse.tolist(),
    }, fake.numpy(), {"d_real":real_scores.numpy(),"d_wrong":wrong_scores.numpy(),"d_fake":fake_scores.numpy(),"nearest_mse":mse.numpy()}

def run_branch(name, initial_g, initial_d, out, steps=2000, batch_size=32):
    start = time.perf_counter()
    rows, images, labels, conditions = load_data()
    pool = mismatch_index_pool(labels)
    g, d = Generator(), Discriminator()
    g.load_state_dict(initial_g); d.load_state_dict(initial_d)
    go = torch.optim.Adam(g.parameters(),lr=0.0002,betas=(0.5,0.999))
    do = torch.optim.Adam(d.parameters(),lr=0.0002,betas=(0.5,0.999))
    rng = torch.Generator().manual_seed(202611)
    mismatch_rng = torch.Generator().manual_seed(202612)
    history, snapshots = [], {}
    observed = {0,100,250,500,1000,1500,steps}
    m, fake, raw = evaluate(g,d,images,labels,conditions,pool)
    history.append({"step":0,**m})
    snapshots["step_0"] = fake
    for step in range(1,steps+1):
        idx = torch.randint(len(images),(batch_size,),generator=rng)
        wrong = choose_mismatch(idx,pool,mismatch_rng)
        x,c = images[idx],conditions[idx]
        d.train()
        for parameter in d.parameters(): parameter.requires_grad_(True)
        do.zero_grad(set_to_none=True)
        z = torch.randn(batch_size,NOISE_DIM,generator=rng)
        # Do not update generator BatchNorm statistics in the discriminator step.
        g.eval()
        with torch.no_grad(): fake = g(z,c)
        real_score, fake_score = d(x,c),d(fake,c)
        if name == "mismatch":
            dl = discriminator_loss(real_score,fake_score,d(x,conditions[wrong]),d(images[wrong],c))
        else:
            dl = discriminator_loss(real_score,fake_score)
        dl.backward(); do.step()
        d.eval()
        for parameter in d.parameters(): parameter.requires_grad_(False)
        g.train()
        for _ in range(2):
            go.zero_grad(set_to_none=True)
            z = torch.randn(batch_size,NOISE_DIM,generator=rng)
            gl = generator_loss(d(g(z,c),c))
            gl.backward(); go.step()
        if step in observed or step % 100 == 0:
            m,fake,raw = evaluate(g,d,images,labels,conditions,pool)
            history.append({"step":step,"d_loss":float(dl.detach()),"g_loss_last":float(gl.detach()),**m})
            if step in observed: snapshots[f"step_{step}"]=fake
            print(name,step,"D",round(float(dl.detach()),5),"G",round(float(gl.detach()),5),"match gap",round(m["d_matching_gap"],4),"seconds",round(time.perf_counter()-start,1),flush=True)
    for parameter in d.parameters(): parameter.requires_grad_(True)
    elapsed = time.perf_counter()-start
    final, generated, raw = evaluate(g,d,images,labels,conditions,pool)
    torch.save({"generator":g.state_dict(),"discriminator":d.state_dict(),"steps":steps,"base":16,"branch":name},out/(name+".pt"))
    np.savez_compressed(out/(name+"-arrays.npz"),generated=generated,**raw,**snapshots)
    result={"branch":name,"steps":steps,"g_updates":2*steps,"d_updates":steps,"elapsed_seconds":elapsed,"history":history,"final":final}
    (out/(name+"-results.json")).write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result

def run(out=None, steps=2000, batch_size=32):
    out=Path(out) if out else ROOT/"outputs"
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(202610)
    initial_g = copy.deepcopy(Generator().state_dict())
    initial_d = copy.deepcopy(Discriminator().state_dict())
    rows, images, labels, conditions=load_data()
    result={
        "environment":{"python":platform.python_version(),"torch":torch.__version__,"numpy":np.__version__,"device":"cpu","threads":torch.get_num_threads()},
        "config":{"initial_seed":202610,"training_seed":202611,"mismatch_seed":202612,"evaluation_seed":901,"image_count":len(rows),"image_size":64,"noise_dim":100,"condition_dim":conditions.shape[1],"base_channels":16,"g_parameters":sum(p.numel() for p in Generator().parameters()),"d_parameters":sum(p.numel() for p in Discriminator().parameters()),"batch_size":batch_size,"steps":steps,"learning_rate":0.0002,"adam_betas":[0.5,0.999],"generator_updates_per_d":2,"sampling":"with replacement from all 68 source images","image_scaling":"RGB bilinear 64x64 to [-1,1]","training_split":"all 68 for this controlled training comparison; evaluation uses new fixed noise","conditions":CONDITIONS,"evaluation_noise":"same five z for each of six conditions","negative_weights":{"matched":[0.5,0.5],"mismatch":[0.5,0.25,0.125,0.125]}},
        "branches":{},
    }
    for name in ["matched","mismatch"]:
        result["branches"][name]=run_branch(name,initial_g,initial_d,out,steps,batch_size)
        (out/"results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path)
    parser.add_argument("--steps",type=int,default=2000)
    parser.add_argument("--batch-size",type=int,default=32)
    args=parser.parse_args()
    run(args.out,args.steps,args.batch_size)
