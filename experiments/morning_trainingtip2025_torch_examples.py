"""PyTorch 2.15 的小算例：python experiments/morning_trainingtip2025_torch_examples.py"""
from pathlib import Path
import json
import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)
torch.manual_seed(7)
out={"torch":torch.__version__}

z=torch.tensor([[2.,1.]],requires_grad=True)
loss=F.cross_entropy(z,torch.tensor([1]))
loss.backward()
out["cross_entropy"]={"loss":loss.item(),"gradient":z.grad.tolist(),"probabilities":z.detach().softmax(-1).tolist()}
q=torch.tensor([[.3,.7]])
out["mixup"]={"loss":F.cross_entropy(torch.log(torch.tensor([[.4,.6]])),q).item()}

x=torch.tensor([1.,2.,3.,4.])
drop=torch.nn.Dropout(p=.5)
drop.train(); training=drop(x)
drop.eval(); evaluation=drop(x)
out["dropout"]={"input":x.tolist(),"train":training.tolist(),"eval":evaluation.tolist(),
                "retained_scale":2.}

batch=torch.tensor([[1.,10.],[3.,14.],[5.,18.]])
bn=torch.nn.BatchNorm1d(2,affine=False)
bn.train(); normalized=bn(batch)
out["batch_norm"]={"input":batch.tolist(),"train_output":normalized.tolist(),
 "batch_mean":batch.mean(0).tolist(),"batch_variance":batch.var(0,unbiased=False).tolist(),
 "running_mean_after_one_batch":bn.running_mean.tolist(),"running_variance_after_one_batch":bn.running_var.tolist()}
bn.eval();out["batch_norm"]["eval_output_after_one_batch"]=bn(batch).tolist()
ln=torch.nn.LayerNorm(2,elementwise_affine=False)
out["layer_norm"]={"output":ln(batch).tolist(),"row_means":batch.mean(-1).tolist()}

img=torch.tensor([[[[1.,1.,0.,0.],[1.,1.,0.,0.],[1.,1.,0.,0.],[1.,1.,0.,0.]]]])
kernel=torch.tensor([[[[1.,-1.],[1.,-1.]]]])
out["convolution"]={"input":img[0,0].tolist(),"kernel":kernel[0,0].tolist(),
 "output":F.conv2d(img,kernel)[0,0].tolist()}
conv=torch.nn.Conv2d(3,64,kernel_size=3,stride=2,padding=1)
out["convolution"]["parameter_count"]=sum(p.numel() for p in conv.parameters())
out["convolution"]["output_shape_for_10x10"]=list(conv(torch.zeros(1,3,10,10)).shape)

a=torch.tensor(1.,requires_grad=True); b=torch.tensor(1.,requires_grad=True)
plain=a;residual=b
for _ in range(10):
    plain=.1*plain
    residual=residual+.1*residual
plain.backward();residual.backward()
out["skip_connection"]={"plain_input_gradient":a.grad.item(),"residual_input_gradient":b.grad.item(),
 "interpretation":"10 scalar blocks: plain f(x)=0.1*x; residual f(x)=x+0.1*x. Different forward maps, direct local derivative comparison."}

decay={}
for name,cls,extra in [
 ("Adam with L2",torch.optim.Adam,{}),
 ("AdamW",torch.optim.AdamW,{}),
 ("Adam decoupled",torch.optim.Adam,{"decoupled_weight_decay":True})]:
    w=torch.tensor([1.],requires_grad=True)
    optimizer=cls([w],lr=.1,weight_decay=.1,betas=(.9,.999),eps=1e-8,**extra)
    w.grad=torch.zeros_like(w)
    optimizer.step()
    state=optimizer.state[w]
    decay[name]={"parameter_after_step":w.item(),"first_moment":state["exp_avg"].item(),
                 "second_moment":state["exp_avg_sq"].item()}
out["weight_decay"]=decay
assert abs(decay["AdamW"]["parameter_after_step"]-.99)<1e-12
assert abs(decay["Adam with L2"]["parameter_after_step"]-.90000001)<1e-10

w=torch.tensor([1.],requires_grad=True)
optimizer=torch.optim.SGD([w],lr=.01*(1-.995),momentum=.995)
theta=1.;m=0.;history=[]
for g in [4.,-2.,1.]:
    m=.995*m+.005*g
    theta-=.01*m
    w.grad=torch.tensor([g]);optimizer.step()
    history.append({"gradient":g,"ema_parameter":theta,"torch_sgd_parameter":w.item()})
out["momentum_convention"]={"ema_lr":.01,"torch_sgd_lr":.01*(1-.995),"beta":.995,"history":history}
assert max(abs(r["ema_parameter"]-r["torch_sgd_parameter"]) for r in history)<1e-12

p=Path(__file__).resolve().parents[1]/"experiments/morning_trainingtip2025/torch_results.json"
p.parent.mkdir(parents=True,exist_ok=True)
p.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(out,ensure_ascii=False))
