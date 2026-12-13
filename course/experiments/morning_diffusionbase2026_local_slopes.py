"""Inspect local reverse-mean slopes of existing weights; no training or sampling."""
from pathlib import Path
import json
import torch
from morning_diffusionbase2026_training import Denoiser, ABAR, ALPHA, BETA, exact_epsilon

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"experiments/output/morning-diffusionbase2026"
torch.set_num_threads(2)
torch.set_default_dtype(torch.float32)
model = Denoiser(True)
model.load_state_dict(torch.load(OUT/"conditional_mlp.pt",map_location="cpu",weights_only=True))
model.eval()
rows = []
for t in (1,20,50):
    for c_value in (-1.,1.):
        for offset in (-.25,0.,.25):
            x = torch.tensor([[c_value+offset]],requires_grad=True)
            a = torch.full_like(x,float(ABAR[t]))
            c = torch.full_like(x,c_value)
            learned, exact = model(x,a,c), exact_epsilon(x,a,c)
            learned_slope = torch.autograd.grad(learned,x,retain_graph=True)[0]
            exact_slope = torch.autograd.grad(exact,x)[0]
            coefficient = BETA[t-1]/torch.sqrt(1-ABAR[t])
            root_alpha = torch.sqrt(ALPHA[t-1])
            learned_mean = (x-coefficient*learned)/root_alpha
            exact_mean = (x-coefficient*exact)/root_alpha
            rows.append({"t":t,"condition":c_value,"x":float(x.detach()),
                         "epsilon_learned":float(learned.detach()),
                         "epsilon_exact":float(exact.detach()),
                         "epsilon_learned_dx":float(learned_slope),
                         "epsilon_exact_dx":float(exact_slope),
                         "reverse_mean_learned":float(learned_mean.detach()),
                         "reverse_mean_exact":float(exact_mean.detach()),
                         "reverse_mean_learned_dx":float((1-coefficient*learned_slope)/root_alpha),
                         "reverse_mean_exact_dx":float((1-coefficient*exact_slope)/root_alpha)})
result = {"settings":{"torch":torch.__version__,"dtype":"float32",
                      "checkpoint":"conditional_mlp.pt from step 6000",
                      "positions":"c-0.25, c, c+0.25; c=-1,+1",
                      "derivative":"autograd for epsilon; chain rule for reverse mean",
                      "scope":"local mean-update derivatives; uses existing weights only"},
          "rows":rows}
(OUT/"local-slopes.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(result,ensure_ascii=False,indent=2))
