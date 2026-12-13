"""Small exact calculations used in the A4 lesson and notebook."""
from pathlib import Path
import json,itertools
import numpy as np
import torch
from models import *
ROOT=Path(__file__).resolve().parent

def run():
    torch.set_num_threads(2);torch.manual_seed(20171214)
    real=torch.tensor([.8],dtype=torch.float64,requires_grad=True)
    fake=torch.tensor([.3],dtype=torch.float64,requires_grad=True)
    wrong=torch.tensor([.7],dtype=torch.float64,requires_grad=True)
    matched=discriminator_loss(real,fake)
    mismatch=discriminator_loss(real,fake,wrong)
    dg=torch.autograd.grad(mismatch,(real,fake,wrong))
    gl=generator_loss(fake);gg=torch.autograd.grad(gl,fake)[0]
    labels=torch.tensor([parse_description(s) for s in [
        "blue hair blue eyes","blue hair green eyes","blue hair red eyes","green hair blue eyes"]])
    c=encode_labels(labels);g=Generator();d=Discriminator();g.eval();d.eval()
    shape={}
    def hook(name):
        def save(module,inputs,output):shape[name]=list(output.shape)
        return save
    handles=[]
    for name,module in g.named_modules():
        if name and isinstance(module,(torch.nn.Linear,torch.nn.ConvTranspose2d)):
            handles.append(module.register_forward_hook(hook("G."+name)))
    for name,module in d.named_modules():
        if name and isinstance(module,(torch.nn.Linear,torch.nn.Conv2d)):
            handles.append(module.register_forward_hook(hook("D."+name)))
    with torch.no_grad():
        images=g(torch.zeros(4,100),c);score=d(images,c)
    for h in handles:h.remove()
    # Finite sets: each permutation has its own inverse and preserves uniform mass.
    x=np.array([-2.,-1.,1.,2.]);y=np.array([8.,9.,11.,12.])
    permutations=[]
    for perm in itertools.permutations(range(4)):
        inverse=np.argsort(perm)
        cycle_x=x[inverse[np.array(perm)]]
        cycle_y=y[np.array(perm)[inverse]]
        permutations.append({"permutation":list(perm),"cycle_l1":float(np.abs(cycle_x-x).mean()+np.abs(cycle_y-y).mean())})
    # One cycle: F(G(x)) = .8 * (1.2*2+.3) -.1 = 2.06.
    a=torch.tensor(1.2,dtype=torch.float64,requires_grad=True)
    b=torch.tensor(.3,dtype=torch.float64,requires_grad=True)
    cc=torch.tensor(.8,dtype=torch.float64,requires_grad=True)
    dd=torch.tensor(-.1,dtype=torch.float64,requires_grad=True)
    reconstructed=cc*(a*2+b)+dd;cycle=(reconstructed-2).abs()
    gradient=torch.autograd.grad(cycle,(a,b,cc,dd))
    result={"loss_example":{"real_score":.8,"fake_score":.3,"wrong_score":.7,
      "matched_d":float(matched.detach()),"mismatch_d":float(mismatch.detach()),
      "generator":float(gl.detach()),"d_derivatives":[float(v) for v in dg],
      "g_derivative_wrt_fake":float(gg)},
      "labels":labels.tolist(),"conditions":c.int().tolist(),"condition_dim":COND_DIM,
      "g_parameters":sum(p.numel() for p in g.parameters()),
      "d_parameters":sum(p.numel() for p in d.parameters()),"shapes":shape,
      "image_shape":list(images.shape),"score_shape":list(score.shape),
      "pixels":{"source":[0,127.5,255],"normalized":[-1,0,1]},
      "cycle":{"reconstructed":float(reconstructed.detach()),"l1":float(cycle.detach()),
               "gradients_a_b_c_d":[float(v) for v in gradient],
               "permutations":permutations,
               "constant_map_two_way_cycle":float(np.abs(x).mean()+np.abs(y-10).mean())}}
    (ROOT/"outputs").mkdir(exist_ok=True)
    (ROOT/"outputs/mechanics.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result

if __name__=="__main__":print(json.dumps(run(),indent=2))
