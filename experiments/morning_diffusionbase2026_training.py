"""CPU DDPM training on a bimodal distribution; two small learned denoisers."""
from pathlib import Path
import json
import math
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/morning-diffusionbase2026"
SEED, T, STEPS, BATCH = 20261111, 200, 6000, 512
COMPONENT_SD, LR, N_GENERATE = .25, .002, 10000
BETA = torch.linspace(1e-4, .05, T, dtype=torch.float32)
ALPHA = 1-BETA
ABAR = torch.cat([torch.ones(1), ALPHA.cumprod(0)])


class Denoiser(nn.Module):
    def __init__(self, conditional=False):
        super().__init__()
        self.conditional = conditional
        self.layers = nn.Sequential(nn.Linear(4 if conditional else 3, 32), nn.SiLU(),
                                    nn.Linear(32,32), nn.SiLU(), nn.Linear(32,1))

    def forward(self, x, abar, condition=None):
        features = [x, abar.sqrt(), (1-abar).sqrt()]
        if self.conditional:
            features.append(condition)
        return self.layers(torch.cat(features, dim=1))


def exact_epsilon(x, abar, condition=None):
    signal, noise = abar.sqrt(), (1-abar).sqrt()
    variance = abar*COMPONENT_SD**2 + 1-abar
    mean_class = torch.tanh(signal*x/variance) if condition is None else condition
    return noise/variance*(x-signal*mean_class)


def make_batch(generator, size, fixed_t=None):
    condition = (2*torch.randint(0,2,(size,1),generator=generator)-1).float()
    x0 = condition + COMPONENT_SD*torch.randn(size,1,generator=generator)
    time = (torch.randint(1,T+1,(size,),generator=generator) if fixed_t is None
            else torch.full((size,),fixed_t,dtype=torch.long))
    a = ABAR[time].reshape(-1,1)
    epsilon = torch.randn(size,1,generator=generator)
    x = a.sqrt()*x0 + (1-a).sqrt()*epsilon
    return x0, condition, time, epsilon, x, a


@torch.no_grad()
def evaluate(models, batch):
    _,c,_,eps,x,a = batch
    oracle_u, oracle_c = exact_epsilon(x,a), exact_epsilon(x,a,c)
    u, conditional = models["unconditional"](x,a), models["conditional"](x,a,c)
    return {"unconditional_noise_mse":float((u-eps).square().mean()),
            "conditional_noise_mse":float((conditional-eps).square().mean()),
            "oracle_unconditional_noise_mse":float((oracle_u-eps).square().mean()),
            "oracle_conditional_noise_mse":float((oracle_c-eps).square().mean()),
            "copy_input_noise_mse":float((x-eps).square().mean()),
            "zero_noise_mse":float(eps.square().mean()),
            "unconditional_prediction_mse_to_oracle":float((u-oracle_u).square().mean()),
            "conditional_prediction_mse_to_oracle":float((conditional-oracle_c).square().mean())}


@torch.no_grad()
def sample(models, source, condition_value=None):
    # Every sampler resets to the same initial draws and per-step innovations.
    generator = torch.Generator().manual_seed(SEED+300)
    x = torch.randn(N_GENERATE,1,generator=generator)
    initial = x[:5,0].tolist()
    c = None if condition_value is None else torch.full_like(x,condition_value)
    path = [{"t":T,"first_five":initial}]
    for t in range(T,0,-1):
        a = torch.full_like(x,float(ABAR[t]))
        if source == "copy":
            prediction = x
        elif source == "oracle":
            prediction = exact_epsilon(x,a,c)
        elif c is None:
            prediction = models["unconditional"](x,a)
        else:
            prediction = models["conditional"](x,a,c)
        mean = (x-BETA[t-1]/torch.sqrt(1-ABAR[t])*prediction)/torch.sqrt(ALPHA[t-1])
        if t>1:
            x = mean+BETA[t-1].sqrt()*torch.randn(N_GENERATE,1,generator=generator)
        else:
            x = mean
        if (t-1)%10==0 or t==2:
            path.append({"t":t-1,"first_five":x[:5,0].tolist()})
    values = x[:,0].numpy()
    near_modes = np.abs(np.abs(values)-1)<.5
    metrics = {"mean":float(values.mean()),"variance_ddof0":float(values.var()),
               "sd_ddof0":float(values.std()),"positive_fraction":float((values>0).mean()),
               "fraction_in_mode_windows":float(near_modes.mean()),
               "sample_count":len(values),"first_five":values[:5].tolist()}
    if condition_value is not None:
        metrics["correct_condition_side"] = float((values*condition_value>0).mean())
        metrics["within_half_of_condition_center"] = float((np.abs(values-condition_value)<.5).mean())
    return values,{"source":source,"condition":condition_value,"metrics":metrics,"path":path}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(SEED)
    models = {"unconditional":Denoiser(), "conditional":Denoiser(True)}
    optimizers = {name:torch.optim.Adam(model.parameters(),lr=LR) for name,model in models.items()}
    train_generator = torch.Generator().manual_seed(SEED+1)
    evaluation_generator = torch.Generator().manual_seed(SEED+2)
    heldout = make_batch(evaluation_generator,8192)
    history = [{"step":0,**evaluate(models,heldout)}]
    for step in range(1,STEPS+1):
        _,c,_,epsilon,x,a = make_batch(train_generator,BATCH)
        for name,model in models.items():
            optimizers[name].zero_grad()
            prediction = model(x,a,c if model.conditional else None)
            loss = (prediction-epsilon).square().mean()
            loss.backward()
            optimizers[name].step()
        if step in (1,50) or step%200==0:
            history.append({"step":step,**evaluate(models,heldout)})
        if step%1000==0:
            print(json.dumps({"step":step,**history[-1]}),flush=True)
    for name,model in models.items():
        model.eval()
        torch.save(model.state_dict(),OUT/(name+"_mlp.pt"))
    by_time = []
    for t in (1,20,50,100,150,200):
        batch = make_batch(torch.Generator().manual_seed(SEED+100+t),4096,fixed_t=t)
        by_time.append({"t":t,"abar":float(ABAR[t]),**evaluate(models,batch)})
    curves = []
    grid = torch.linspace(-3,3,301).reshape(-1,1)
    with torch.no_grad():
        for av in (.9,.5,.1):
            a = torch.full_like(grid,av)
            curves.append({"abar":av,"x":grid[:,0].tolist(),
                           "oracle":exact_epsilon(grid,a)[:,0].tolist(),
                           "learned":models["unconditional"](grid,a)[:,0].tolist()})
        conditional_curves = []
        for cv in (-1.,1.):
            a, c = torch.full_like(grid,.5), torch.full_like(grid,cv)
            conditional_curves.append({"condition":cv,"abar":.5,"x":grid[:,0].tolist(),
                                      "oracle":exact_epsilon(grid,a,c)[:,0].tolist(),
                                      "learned":models["conditional"](grid,a,c)[:,0].tolist()})
    cases = [("unconditional_mlp","trained",None),("conditional_left_mlp","trained",-1.),
             ("conditional_right_mlp","trained",1.),("unconditional_oracle","oracle",None),
             ("conditional_left_oracle","oracle",-1.),("conditional_right_oracle","oracle",1.),
             ("copy_input","copy",None)]
    all_values, sampling = [],{}
    for name,source,condition in cases:
        values,row=sample(models,source,condition)
        all_values.append(values)
        sampling[name]=row
        print(json.dumps({"sampler":name,**row["metrics"]}),flush=True)
    np.save(OUT/"samples.npy",np.stack(all_values))
    result = {
        "settings":{"torch":torch.__version__,"numpy":np.__version__,"device":"cpu","dtype":"float32",
                    "seed":SEED,"training_seed":SEED+1,"heldout_seed":SEED+2,"sampling_seed":SEED+300,
                    "T":T,"beta_start":float(BETA[0]),"beta_end":float(BETA[-1]),
                    "terminal_abar":float(ABAR[-1]),"component_centers":[-1,1],
                    "component_weights":[.5,.5],"component_sd":COMPONENT_SD,
                    "architecture":"(x,sqrt(abar),sqrt(1-abar)[,c]) -> 32 SiLU -> 32 SiLU -> 1",
                    "parameter_counts":{k:sum(p.numel() for p in v.parameters()) for k,v in models.items()},
                    "batch_size":BATCH,"steps":STEPS,"optimizer":"Adam","learning_rate":LR,
                    "loss":"mean of squared noise errors; one t per sample, uniform 1..T",
                    "training_draws":"fresh c, within-class x0, t and epsilon each update; paired across models",
                    "heldout_examples":8192,"sample_count_per_case":N_GENERATE,
                    "sampling":"fixed variance beta_t for t>1; final t=1 returns mean; no clipping",
                    "sampling_pairing":"all cases use identical initial x_T and identical innovations at each t"},
        "history":history,"per_time":by_time,
        "curves":curves,"conditional_curves":conditional_curves,"sampling":sampling,
        "samples":{"path":"experiments/output/morning-diffusionbase2026/samples.npy",
                   "row_order":[case[0] for case in cases],"shape":[len(cases),N_GENERATE]},
        "weights":{name:str((OUT/(name+"_mlp.pt")).relative_to(ROOT)).replace("\\","/") for name in models},
    }
    (OUT/"training.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"final":history[-1],"result":str(OUT/"training.json")}),flush=True)


if __name__ == "__main__":
    main()
