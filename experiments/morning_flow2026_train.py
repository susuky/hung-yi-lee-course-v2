"""Run the 2026 HW9 Swiss Roll experiment with the original notebook models.
Example: python experiments/morning_flow2026_train.py --device cpu --threads 2
"""
from pathlib import Path
import argparse, ast, json, math, random, time, statistics
import numpy as np
import torch
from torch import nn
from torch.func import jvp, functional_call
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "sources/code/morning-flow2026-hw9.ipynb"

def load_original_definitions():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    wanted = {
        10: {"make_swiss_roll"},
        19: {"SinusoidalTimeEmbedding"},
        21: {"FlowNet"},
        23: {"MeanFlowNet"},
        32: {"_to_numpy_samples", "histogram_js_distance_2d"},
    }
    scope = globals()
    for cell, names in wanted.items():
        tree = ast.parse("".join(notebook["cells"][cell]["source"]))
        keep = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
        exec(compile(ast.Module(body=keep, type_ignores=[]), str(NOTEBOOK)+f":cell{cell}", "exec"), scope)

@torch.no_grad()
def sample(model, initial_noise, steps, method="euler"):
    model.eval()
    x = initial_noise.clone()
    h = -1.0 / steps
    def velocity(state, time_value):
        t = torch.full((len(state),), time_value, device=state.device)
        return model(state, t)
    for i in range(steps):
        t = 1.0 + i*h
        if method == "meanflow":
            r = t+h
            ts = torch.full((len(x),), t, device=x.device)
            rs = torch.full((len(x),), r, device=x.device)
            x = x + h * model(x, rs, ts)
        elif method == "euler":
            x = x + h * velocity(x, t)
        elif method == "rk4":
            k1 = velocity(x, t)
            k2 = velocity(x+0.5*h*k1, t+0.5*h)
            k3 = velocity(x+0.5*h*k2, t+0.5*h)
            k4 = velocity(x+h*k3, t+h)
            x = x + h*(k1+2*k2+2*k3+k4)/6
        else:
            raise ValueError(method)
    return x.cpu().numpy()

def outside_fraction(x):
    return float(np.mean(np.any(np.abs(x)>4.0, axis=1)))

def train_one(kind, data, initial_noise, args, out):
    seed = args.seed + (1 if kind=="flow" else 2)
    torch.manual_seed(seed)
    random.seed(seed)
    model_cls = FlowNet if kind=="flow" else MeanFlowNet
    model = model_cls(hidden_dim=128).to(args.device)
    loader_generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(torch.from_numpy(data)),
                        batch_size=512,shuffle=True,drop_last=True,generator=loader_generator)
    optimizer = torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
    max_epochs = args.flow_epochs if kind=="flow" else args.meanflow_epochs
    target = 0.10 if kind=="flow" else 0.40
    inference_steps = 50 if kind=="flow" else 1
    method = "euler" if kind=="flow" else "meanflow"
    history=[]; checkpoints=[]; started=time.perf_counter()
    status={"method":kind,"seed":seed,"parameter_count":sum(p.numel() for p in model.parameters()),
            "batch_size":512,"batches_per_epoch":len(loader),"lr":1e-3,
            "weight_decay":1e-4,"gradient_clip":1.0,"max_epochs":max_epochs,
            "fixed_evaluation_steps":inference_steps,"goal":target}
    def save():
        torch.save({"model":model.state_dict(),"method":kind,"hidden_dim":128,
                    "epochs":len(history),"optimizer":optimizer.state_dict()},
                    out/f"{kind}-checkpoint.pt")
        status.update({"history":history,"checkpoints":checkpoints,
                       "epochs":len(history),"updates":len(history)*len(loader),
                       "elapsed_seconds":time.perf_counter()-started})
        (out/f"{kind}-training.json").write_text(json.dumps(status,indent=2),encoding="utf-8")
    for epoch in range(1,max_epochs+1):
        model.train(); total=0.0
        for (x0,) in loader:
            x0=x0.to(args.device)
            x1=torch.randn_like(x0)
            if kind=="flow":
                t=torch.rand(len(x0),device=args.device)
                xt=(1-t[:,None])*x0+t[:,None]*x1
                loss=nn.functional.mse_loss(model(xt,t),x1-x0)
            else:
                times=torch.rand(len(x0),2,device=args.device)
                r=times.min(dim=1).values; t=times.max(dim=1).values
                z=(1-t[:,None])*x0+t[:,None]*x1
                v=x1-x0
                params=dict(model.named_parameters());buffers=dict(model.named_buffers())
                u,dudt=jvp(lambda zz,rr,tt: functional_call(model,(params,buffers),(zz,rr,tt)),
                           (z,r,t),(v,torch.zeros_like(r),torch.ones_like(t)))
                target_u=v-(t-r)[:,None]*dudt
                loss=nn.functional.mse_loss(u,target_u.detach())
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optimizer.step()
            total+=loss.item()
        history.append(total/len(loader))
        if epoch==1 or epoch%args.check_every==0 or epoch==max_epochs:
            generated=sample(model,initial_noise,inference_steps,method)
            metric=histogram_js_distance_2d(data[:len(generated)],generated)
            row={"epoch":epoch,"loss":history[-1],"histogram_js":metric,
                 "outside_fraction":outside_fraction(generated),
                 "elapsed_seconds":time.perf_counter()-started}
            checkpoints.append(row)
            np.savez_compressed(out/f"{kind}-epoch{epoch:04d}.npz",samples=generated)
            save()
            print(json.dumps({"kind":kind,**row}),flush=True)
            if args.stop_on_goal and metric<=target:
                break
    save()
    return model,status

def synchronize(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--device",default="cpu")
    ap.add_argument("--threads",type=int,default=2)
    ap.add_argument("--seed",type=int,default=2026)
    ap.add_argument("--flow-epochs",type=int,default=1200)
    ap.add_argument("--meanflow-epochs",type=int,default=1200)
    ap.add_argument("--check-every",type=int,default=50)
    ap.add_argument("--stop-on-goal",action="store_true")
    ap.add_argument("--out",default="experiments/output/morning-flow2026")
    args=ap.parse_args()
    torch.set_num_threads(args.threads)
    np.random.seed(args.seed);random.seed(args.seed);torch.manual_seed(args.seed)
    out=ROOT/args.out;out.mkdir(parents=True,exist_ok=True)
    load_original_definitions()
    data=make_swiss_roll(n=20000)
    noise_generator=torch.Generator().manual_seed(7001)
    noise=torch.randn(5000,2,generator=noise_generator).to(args.device)
    np.savez_compressed(out/"inputs.npz",target=data,initial_noise=noise.cpu().numpy())
    print(json.dumps({"torch":torch.__version__,"device":args.device,"threads":args.threads,
        "dataset":list(data.shape),"target_std":data.std(0).tolist(),
        "target_outside_fraction":outside_fraction(data)}),flush=True)
    flow,flow_state=train_one("flow",data,noise,args,out)
    meanflow,mf_state=train_one("meanflow",data,noise,args,out)
    rows=[];sample_arrays={"target":data[:5000],"noise":noise.cpu().numpy()}
    settings=[("flow","euler",s) for s in [1,5,10,20,50]]+[("flow","rk4",5),("flow","rk4",20),("meanflow","meanflow",1)]
    for name,solver,steps in settings:
        model=flow if name=="flow" else meanflow
        sample(model,noise,steps,solver)
        durations=[]
        for repeat in range(3):
            synchronize(args.device);started=time.perf_counter()
            generated=sample(model,noise,steps,solver)
            synchronize(args.device);durations.append(time.perf_counter()-started)
        key=f"{name}_{solver}_{steps}"
        sample_arrays[key]=generated
        row={"key":key,"method":name,"solver":solver,"steps":steps,
             "nfe":steps*(4 if solver=="rk4" else 1),
             "histogram_js":histogram_js_distance_2d(data[:5000],generated),
             "outside_fraction":outside_fraction(generated),
             "sampling_seconds_median":statistics.median(durations),
             "sampling_seconds_repeats":durations}
        rows.append(row);print(json.dumps(row),flush=True)
    np.savez_compressed(out/"samples.npz",**sample_arrays)
    # A fine solver provides the same learned-field numerical reference.
    ref=sample(flow,noise,256,"rk4")
    np.savez_compressed(out/"flow-rk4-256-reference.npz",samples=ref)
    for row in rows:
        if row["method"]=="flow":
            x=sample_arrays[row["key"]]
            row["rms_endpoint_vs_rk4_256"]=float(np.sqrt(np.mean(np.sum((x-ref)**2,axis=1))))
    result={"notebook":NOTEBOOK.relative_to(ROOT).as_posix(),"torch":torch.__version__,
      "device":args.device,"threads":args.threads,"dataset_seed":args.seed,"eval_noise_seed":7001,
      "data_count":20000,"eval_count":5000,"histogram":{"bins":64,"range":[-4,4],"log":"natural","square_root":False},
      "adaptations":["Fixed seeds","Headless training with original model/data/metric definitions",
        "Fixed common initial noise across all samplers","Checkpoint every requested interval",
        "Warmup plus median of 3 timed sampling runs","Optional stop after the official fixed-setting goal"],
      "training":{"flow":flow_state,"meanflow":mf_state},"comparison":rows,
      "reference":{"solver":"rk4","steps":256,"nfe":1024,
                   "histogram_js":histogram_js_distance_2d(data[:5000],ref)}}
    (out/"results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print("COMPLETE",str(out/"results.json"),flush=True)

if __name__=="__main__":
    main()
