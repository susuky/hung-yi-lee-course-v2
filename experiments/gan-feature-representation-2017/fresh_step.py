"""Small fresh computations using copies of the saved weights, without full retraining."""
import json, numpy as np, torch
from core import ROOT, load_trained, tensor, pixel_mse, invert

def run():
    torch.set_num_threads(2);torch.manual_seed(20170514)
    raw=np.load(ROOT/"data/mnist-subset.npz");g,e=load_trained()
    # Keep normalization statistics fixed to isolate this parameter update.
    batch=tensor(raw["x_train"][:16])
    original_g={k:v.clone() for k,v in g.state_dict().items()}
    original_e={k:v.clone() for k,v in e.state_dict().items()}
    opt=torch.optim.SGD(e.parameters(),lr=.001)
    before=pixel_mse(g,e(batch),batch).mean()
    opt.zero_grad(set_to_none=True);before.backward()
    enc_grad=float(torch.sqrt(sum(p.grad.square().sum() for p in e.parameters() if p.grad is not None)))
    g_with_grad=sum(p.grad is not None for p in g.parameters())
    opt.step()
    with torch.no_grad():after=float(pixel_mse(g,e(batch),batch).mean())
    result={"encoder_update":{"batch":"first 16 selected training images","mode":"E and G eval; only E parameters in SGD, running statistics fixed","lr":.001,"before":float(before.detach()),"after":after,"encoder_gradient_l2":enc_grad,"generator_parameter_gradients":g_with_grad,"max_generator_change":max(float((g.state_dict()[k]-v).abs().max()) for k,v in original_g.items()),"max_encoder_parameter_change":max(float((e.state_dict()[k]-v).abs().max()) for k,v in original_e.items())}}
    # Reload the selected E, so this inversion starts from the published model.
    g,e=load_trained();target=tensor(raw["x_test"][[0,60,120,180]])
    with torch.no_grad():z0=e(target)
    z,h,imgs=invert(g,target,z0,steps=10,keep=(0,1,10))
    result["four_image_latent_update"]={"test_indices":[0,60,120,180],"steps":10,"history":h,"image_shape":list(imgs["10"].shape)}
    return result
if __name__=="__main__":
    r=run();(ROOT/"results/fresh-step.json").write_text(json.dumps(r,indent=2),encoding="utf-8");print(json.dumps(r,indent=2))
