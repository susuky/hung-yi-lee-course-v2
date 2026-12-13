"""Independent scalar and autograd calculations for the lesson's examples."""
from pathlib import Path
import json
import numpy as np
import torch
import numerics as n

torch.set_default_dtype(torch.float64)
checks=[]
def check(name,actual,expected,atol=1e-10):
    a=np.asarray(actual,dtype=float);b=np.asarray(expected,dtype=float)
    err=float(np.max(np.abs(a-b))) if a.size else 0.
    ok=bool(np.allclose(a,b,rtol=1e-10,atol=atol))
    checks.append({'name':name,'values':int(a.size),'max_abs_error':err,'passed':ok})
    if not ok:raise AssertionError((name,a,b,err))

v=n.all_examples()
check('structured score',v['structured_perceptron']['scores'],[.2,.6,.1])
check('structured updated weight',v['structured_perceptron']['updated_weights'],[.7,-.7])
check('structured updated scores',v['structured_perceptron']['updated_scores'],[.7,-1.4,-1.4])
r=torch.tensor([3.,4.],requires_grad=True)
energies=[torch.linalg.vector_norm(r),r.abs().sum(),r.square().sum(),r.square().mean(),r.abs().mean()]
keys=['l2_norm','l1_norm','squared_sum','squared_mean','absolute_mean']
for key,val in zip(keys,energies):
    check('energy '+key,v['energy'][key],val.detach().numpy())
    grad=torch.autograd.grad(val,r,retain_graph=True)[0].numpy()
    check('energy derivative '+key,v['energy']['gradients_wrt_residual'][key],grad)
a=torch.tensor(.5,requires_grad=True);fake=torch.tensor(3.,requires_grad=True)
real_error=torch.abs(1-a);fake_error=torch.abs((1-a)*fake.detach())
ld=real_error+torch.relu(2-fake_error)
da=torch.autograd.grad(ld,a)[0]
check('EBGAN D loss',v['one_step']['d_loss'],ld.item())
check('EBGAN D derivative',v['one_step']['d_gradient'],da.item())
anew=(a-.1*da).detach()
lg=torch.abs((1-anew)*fake)
dg=torch.autograd.grad(lg,fake)[0]
check('EBGAN G derivative',v['one_step']['g_gradient'],dg.item())
check('EBGAN D update',v['one_step']['a_after_d'],anew.item())
check('EBGAN G update',v['one_step']['fake_after_g'],(fake-.1*dg).item())
check('EBGAN after loss',v['one_step']['g_loss_after_g'],2.051)
for key in ['loss_sensitive_near','loss_sensitive_far']:
    d=v[key];real=torch.tensor(d['real_energy'],requires_grad=True);fake=torch.tensor(d['fake_energy'],requires_grad=True)
    loss=real+d['weight']*torch.relu(d['distance']+real-fake)
    grad=torch.autograd.grad(loss,(real,fake))
    check(key+' loss',d['d_loss'],loss.item())
    check(key+' gradients',[d['d_real_derivative'],d['d_fake_derivative']],[g.item() for g in grad])
e=torch.tensor(v['pull_away_gradient']['embeddings'],requires_grad=True)
u=e/torch.linalg.vector_norm(e,dim=1,keepdim=True)
c=u@u.T;mask=~torch.eye(len(e),dtype=torch.bool)
pt=c[mask].square().mean();grad=torch.autograd.grad(pt,e)[0]
check('PT value',v['pull_away_gradient']['paper_pt'],pt.item())
check('PT six gradients',v['pull_away_gradient']['gradient'],grad.numpy())
check('PT finite differences',v['pull_away_gradient']['finite_difference'],grad.numpy(),atol=1e-8)
check('PT parallel/opposite/orthogonal/triangle',[v['pull_away_cases'][k]['paper_pt'] for k in ['parallel','opposite','orthogonal','three_in_two_dimensions']],[1,1,0,.25])
check('pointwise optimal energies',v['pointwise']['ebgan_optimal_d'],[2,0,0,0])
check('pointwise TV',v['pointwise']['total_variation'],.3)
check('pointwise gap',v['pointwise']['gap'],.6)
check('pointwise D loss',v['pointwise']['discriminator_loss'],1.4)
check('moving discriminator',[v['moving_d'][k] for k in ['old_generator_old_d','new_generator_old_d','new_generator_new_d']],[1.2,.8,1.2])
check('MAGAN v3 margins',[q['margin_after'] for q in v['magan_v3']['epochs']],[5,5,3.6,3.6,3.6,3,3,2.7])
check('MAGAN v1 margins',[q['margin_after'] for q in v['magan_v1']['epochs']],[5,5,3.6,3.6,3.6,3,3,3])
check('box IoU',v['boxes']['iou'],9/23)
check('box margin',v['boxes']['structured_hinge'],14/23-.3)
check('BEGAN k chain',[q['k_after'] for q in v['began']['steps']],[.22,.21,.21,.19,.2,.2])
check('BEGAN M global',[q['global_measure'] for q in v['began']['steps']],[1,.9,.6,.6,.5,.2])
check('BEGAN clipping',[v['began_clip_low']['steps'][0]['k_after'],v['began_clip_high']['steps'][0]['k_after']],[0,1])
check('mean gap and W1',[v['distributions']['mean_gap'],v['distributions']['exact_one_dimensional_w1']],[0,1])
check('interpolation midpoint',v['interpolation']['generated_points'][2],[0,0])
out={'status':'passed','torch_version':torch.__version__,'groups':len(checks),'scalar_values':sum(x['values'] for x in checks),'checks':checks}
dest=Path(__file__).resolve().parent/'outputs/independent-numerics.json'
dest.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(out))
