"""HW10 的小算例：每張圖的動量、logits 的尺度與變換梯度。"""
from pathlib import Path
import json
import numpy as np
import torch
import torch.nn.functional as F
from ml2023_hw10_attack import jpeg_quality

ROOT=Path(__file__).resolve().parents[1]


def momentum_trace(mu):
    raw=torch.tensor([[8.,2.],[-3.,2.],[1.,-5.]],dtype=torch.float64)
    unit=raw/raw.abs().sum(1,keepdim=True)
    g=torch.zeros(2,dtype=torch.float64)
    rows=[]
    for i,u in enumerate(unit):
        g=mu*g+u
        rows.append({"step":i+1,"raw_gradient":raw[i].tolist(),
                     "unit_gradient":u.tolist(),"velocity":g.tolist(),
                     "direction":g.sign().tolist()})
    return rows


def compute(momentum=.3):
    values={"momentum":float(momentum),
            "traces":{str(mu):momentum_trace(mu) for mu in [0.,float(momentum),1.]}}
    a=torch.tensor([[[8.,2.],[800.,200.]],[[-3.,2.],[-.3,.2]]],dtype=torch.float64)
    per=a/a.abs().sum(2,keepdim=True)
    pooled=a/a.abs().sum((1,2),keepdim=True)
    values["normalization_scope"]={
        "raw_two_steps_two_images":a.tolist(),
        "per_image_normalized":per.tolist(),"whole_batch_normalized":pooled.tolist(),
        "mu_one_per_image_velocity":per.sum(0).tolist(),
        "mu_one_batch_velocity":pooled.sum(0).tolist()}
    sums={}
    for kind in ["sum_logits","mean_logits"]:
        t=torch.tensor(0.,dtype=torch.float64,requires_grad=True)
        one=torch.stack([torch.tensor(1.,dtype=torch.float64),.5+.5*t,-t]).view(1,3)
        members=torch.stack([one,one])
        logits=members.sum(0) if kind=="sum_logits" else members.mean(0)
        loss=F.cross_entropy(logits,torch.tensor([0]))
        grad,=torch.autograd.grad(loss,t)
        sums[kind]={"member_logits":one.detach().tolist()[0],
                    "combined_logits":logits.detach().tolist()[0],
                    "probabilities":logits.softmax(1).detach().tolist()[0],
                    "prediction":int(logits.argmax(1)),
                    "loss":float(loss.detach()),"input_gradient":float(grad)}
    values["sum_versus_mean"]=sums
    x=torch.arange(1.,10.,dtype=torch.float64).view(1,1,3,3).requires_grad_()
    resized=F.interpolate(x,size=(2,2),mode="nearest")
    view=F.pad(resized,(1,0,0,1),value=0)
    loss=(view**2).sum()
    grad,=torch.autograd.grad(loss,x)
    values["transform_gradient"]={"original":x.detach().squeeze().tolist(),
                                   "resized":resized.detach().squeeze().tolist(),
                                   "padded":view.detach().squeeze().tolist(),
                                   "loss":float(loss.detach()),
                                   "gradient_original_grid":grad.squeeze().tolist(),
                                   "zero_gradient_original_pixels":int((grad==0).sum())}
    mean=np.array([.491,.482,.447])
    std=np.array([.202,.199,.201])
    values["padding_units"]={"mean":mean.tolist(),"std":std.tolist(),
                             "normalized_zero_raw_pixels":(255*mean).tolist(),
                             "raw_black_normalized":(-mean/std).tolist()}
    compressions=[0,30,50,70,90,100]
    values["jpeg_quality"]=[{"compression":c,"unrounded":1+99*(1-c/101),
                            "pillow_quality":jpeg_quality(c)} for c in compressions]
    values["projection_budget"]=[{"step":i,"unclipped_same_sign_delta":.8*i,
                                  "projected_delta":min(.8*i,8)} for i in range(21)]
    return values


def save(output,momentum=.3):
    result=compute(momentum)
    p=Path(output);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return result


if __name__=="__main__":
    print(json.dumps(compute(),ensure_ascii=False,indent=2))
