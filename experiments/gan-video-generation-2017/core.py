from __future__ import annotations
import copy,json,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def risk_curves(prob_right=0.5,n=201):
    q=np.linspace(0,1,n)
    return {'q':q,'mse':(1-prob_right)*q*q+prob_right*(1-q)**2,'mae':(1-prob_right)*q+prob_right*(1-q),'mean':prob_right,'median':(0.0 if prob_right<0.5 else 1.0 if prob_right>0.5 else [0.0,1.0])}


def gdl(pred,target,alpha=1.0,reduction='mean'):
    dx=(pred[...,1:]-pred[...,:-1]).abs()
    tx=(target[...,1:]-target[...,:-1]).abs()
    dy=(pred[...,1:,:]-pred[...,:-1,:]).abs()
    ty=(target[...,1:,:]-target[...,:-1,:]).abs()
    ex=(dx-tx).abs().pow(alpha)
    ey=(dy-ty).abs().pow(alpha)
    if reduction=='sum': return ex.sum()+ey.sum()
    return ex.mean()+ey.mean()


def psnr(pred,target,data_range=2.0,mask=None,denominator='all'):
    e=(pred-target).square()
    if mask is not None:
        e=e*mask
        mse=e.sum()/mask.expand_as(e).sum() if denominator=='active' else e.mean()
    else:mse=e.mean()
    return float('inf') if float(mse)==0 else float(10*torch.log10(torch.as_tensor(data_range**2)/mse))


def make_batch(batch_size,seed,size=16,device='cpu'):
    rng=np.random.default_rng(seed)
    # A 3x3 square moves left/right by two pixels on a periodic board.
    x=rng.integers(0,size,batch_size);y=rng.integers(2,size-4,batch_size)
    history=np.empty((batch_size,4,size,size),np.float32)
    targets=np.empty((batch_size,2,size,size),np.float32)
    def paint(xx):
        out=np.full((batch_size,size,size),-1,np.float32)
        for b in range(batch_size):
            for dy in range(3):
                for dx in range(3):out[b,y[b]+dy,(xx[b]+dx)%size]=1
        return out
    history[:,3]=paint(x)
    xp=x.copy()
    for t in [2,1,0]:
        xp=(xp+rng.choice([-2,2],batch_size))%size
        history[:,t]=paint(xp)
    targets[:,0]=paint((x-2)%size);targets[:,1]=paint((x+2)%size)
    chosen=rng.integers(0,2,batch_size)
    return (torch.tensor(history,device=device),torch.tensor(targets[np.arange(batch_size),chosen,None],device=device),torch.tensor(targets[:,:,None],device=device))


class PyramidGenerator(nn.Module):
    def __init__(self,width=16):
        super().__init__()
        def block(c):return nn.Sequential(nn.Conv2d(c,width,3,padding=1),nn.ReLU(),nn.Conv2d(width,width,3,padding=1),nn.ReLU(),nn.Conv2d(width,1,3,padding=1))
        self.coarse=block(4);self.fine=block(5)
    def forward(self,history,all_scales=False):
        low=F.avg_pool2d(history,2);coarse=torch.tanh(self.coarse(low))
        guess=F.interpolate(coarse,size=history.shape[-2:],mode='nearest')
        fine=torch.tanh(guess+self.fine(torch.cat([history,guess],1)))
        return [coarse,fine] if all_scales else fine


class ScaleDiscriminator(nn.Module):
    def __init__(self,size,width=16):
        super().__init__();self.net=nn.Sequential(nn.Conv2d(5,width,3,stride=2,padding=1),nn.LeakyReLU(0.2),nn.Conv2d(width,width*2,3,stride=2,padding=1),nn.LeakyReLU(0.2),nn.Flatten(),nn.Linear(width*2*(size//4)**2,1))
    def forward(self,history,frame):return self.net(torch.cat([history,frame],1))


class PyramidDiscriminator(nn.Module):
    def __init__(self,size=16,width=16):
        super().__init__();self.scales=nn.ModuleList([ScaleDiscriminator(size//2,width),ScaleDiscriminator(size,width)])
    def forward(self,history,frames):
        contexts=[F.avg_pool2d(history,2),history]
        return [d(x,y) for d,x,y in zip(self.scales,contexts,frames)]


def pixel_losses(preds,target,p=1,alpha=1):
    targets=[F.avg_pool2d(target,2),target]
    lp=sum((a-b).abs().pow(p).mean() for a,b in zip(preds,targets))/len(preds)
    edge=sum(gdl(a,b,alpha) for a,b in zip(preds,targets))/len(preds)
    return lp,edge


def bce_logits(logits,label):return sum(F.binary_cross_entropy_with_logits(z,torch.full_like(z,float(label))) for z in logits)/len(logits)


def gradient_path_example():
    # The two losses have equal displayed numbers; only one carries dD/dG.
    w=torch.tensor(0.3,dtype=torch.float64,requires_grad=True);x=torch.tensor(2.0,dtype=torch.float64)
    output=w*x;logit=1.7*output-0.4
    connected=F.softplus(-logit)
    grad=torch.autograd.grad(connected,w)[0]
    analytic=-1.7*2.0*torch.sigmoid(-logit)
    q=torch.tensor(0.3,dtype=torch.float64,requires_grad=True)
    fixed_score=(1.7*(q*2)-0.4).detach()
    disconnected=F.softplus(-fixed_score)+0*q
    detached_grad=torch.autograd.grad(disconnected,q)[0]
    return {'output':float(output.detach()),'logit':float(logit.detach()),'loss_connected':float(connected.detach()),'loss_detached':float(disconnected.detach()),'gradient_connected':float(grad),'gradient_formula':float(analytic.detach()),'gradient_detached':float(detached_grad)}


def one_step_example(seed=2017):
    torch.manual_seed(seed);g=PyramidGenerator();d=PyramidDiscriminator();x,y,_=make_batch(8,seed)
    og=torch.optim.Adam(g.parameters(),lr=0.0003);od=torch.optim.Adam(d.parameters(),lr=0.0003)
    oldg=[v.detach().clone() for v in g.parameters()];oldd=[v.detach().clone() for v in d.parameters()]
    od.zero_grad(set_to_none=True)
    with torch.no_grad():fake=g(x,True)
    dloss=(bce_logits(d(x,[F.avg_pool2d(y,2),y]),1)+bce_logits(d(x,fake),0))/2
    dloss.backward();od.step()
    delta_d=float(sum((a.detach()-b).square().sum() for a,b in zip(d.parameters(),oldd)).sqrt())
    delta_g_after_d=float(sum((a.detach()-b).square().sum() for a,b in zip(g.parameters(),oldg)).sqrt())
    oldd2=[v.detach().clone() for v in d.parameters()]
    od.zero_grad(set_to_none=True)
    for p in d.parameters():p.requires_grad_(False)
    og.zero_grad(set_to_none=True);fake=g(x,True);lp,edge=pixel_losses(fake,y);adv=bce_logits(d(x,fake),1)
    adversarial_gradient=torch.autograd.grad(adv,tuple(g.parameters()),retain_graph=True)
    adv_norm=float(sum(t.square().sum() for t in adversarial_gradient).sqrt())
    gloss=lp+edge+0.05*adv;gloss.backward();og.step()
    delta_g=float(sum((a.detach()-b).square().sum() for a,b in zip(g.parameters(),oldg)).sqrt())
    delta_d_after_g=float(sum((a.detach()-b).square().sum() for a,b in zip(d.parameters(),oldd2)).sqrt())
    for p in d.parameters():p.requires_grad_(True)
    return {'d_loss':float(dloss.detach()),'g_lp':float(lp.detach()),'g_gdl':float(edge.detach()),'g_adv':float(adv.detach()),'g_total':float(gloss.detach()),'adversarial_gradient_norm':adv_norm,'d_parameter_change':delta_d,'g_change_during_d_step':delta_g_after_d,'g_parameter_change':delta_g,'d_change_during_g_step':delta_d_after_g,'coarse_shape':list(fake[0].shape),'fine_shape':list(fake[1].shape)}


def rollout(g,history,steps=12):
    out=[];working=history.clone()
    with torch.no_grad():
        for _ in range(steps):
            y=g(working);out.append(y);working=torch.cat([working[:,1:],y],1)
    return torch.stack(out,1)


def evaluate(g,seed=6712,batch=160):
    x,_,pair=make_batch(batch,seed)
    with torch.no_grad():pred=g(x)
    errors=(pred[:,None]-pair).square().mean(dim=(2,3,4))
    edge=sum(float(gdl(pred,pair[:,i])) for i in range(2))/2
    pixel_variance=float((((pred+1)/2)*(1-(pred+1)/2)).mean())
    return {'expected_mse':float(errors.mean()),'nearest_mode_mse':float(errors.min(1).values.mean()),'mean_gdl':edge,'pixel_softness':pixel_variance,'mean_pixel_value':float(pred.mean()),'left_closer_fraction':float((errors[:,0]<errors[:,1]).float().mean()),'max_abs_value':float(pred.abs().max())}


def train_comparison(output='results/reference',steps=3000,seed=2017,batch=32,log_every=250):
    torch.set_num_threads(2);torch.manual_seed(seed);out=Path(output);out.mkdir(parents=True,exist_ok=True)
    initial=PyramidGenerator();models={k:copy.deepcopy(initial) for k in ['mse','l1_gdl','l1_gdl_adv']}
    d=PyramidDiscriminator();opts={k:torch.optim.Adam(m.parameters(),lr=0.0003,betas=(0.5,0.999)) for k,m in models.items()};od=torch.optim.Adam(d.parameters(),lr=0.0003,betas=(0.5,0.999))
    records=[]
    for step in range(1,steps+1):
        x,y,_=make_batch(batch,seed+step)
        od.zero_grad(set_to_none=True)
        with torch.no_grad():fake=models['l1_gdl_adv'](x,True)
        dl=(bce_logits(d(x,[F.avg_pool2d(y,2),y]),1)+bce_logits(d(x,fake),0))/2;dl.backward();od.step()
        for p in d.parameters():p.requires_grad_(False)
        values={}
        for name,g in models.items():
            opts[name].zero_grad(set_to_none=True);preds=g(x,True)
            lp,edge=pixel_losses(preds,y,p=(2 if name=='mse' else 1));adv=bce_logits(d(x,preds),1) if name=='l1_gdl_adv' else lp.new_zeros(())
            loss=lp if name=='mse' else lp+edge+(0.05*adv if name=='l1_gdl_adv' else 0)
            loss.backward();opts[name].step();values[name]={'lp':float(lp.detach()),'gdl':float(edge.detach()),'adv':float(adv.detach()),'total':float(loss.detach())}
        for p in d.parameters():p.requires_grad_(True)
        if step==1 or step%log_every==0 or step==steps:
            rec={'step':step,'d_loss':float(dl.detach()),'train':values,'evaluation':{k:evaluate(v) for k,v in models.items()}};records.append(rec);print(json.dumps(rec,ensure_ascii=False),flush=True)
            (out/'training-log.json').write_text(json.dumps(records,indent=2)+'\n',encoding='utf-8')
    bundle={'settings':{'seed':seed,'steps':steps,'batch':batch,'lr_g':0.0003,'lr_d':0.0003,'adam_betas':[0.5,0.999],'lambda_adv':0.05,'data_range':2,'history':4,'sizes':[8,16],'hidden_width':16,'loss_reduction':'mean within each scale; mean across scales; GDL means horizontal and vertical errors separately then adds','training_target':'equal probability left/right by two pixels; no action input; periodic horizontal boundary','evaluation_seed':6712,'evaluation_contexts':160},'models':{k:v.state_dict() for k,v in models.items()},'discriminator':d.state_dict()}
    torch.save(bundle,out/'models.pt');summary={'settings':bundle['settings'],'steps':steps,'metrics':{k:evaluate(v) for k,v in models.items()},'gradient_path':gradient_path_example(),'one_step':one_step_example()};(out/'metrics.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8');return summary


def load_models(path='results/reference/models.pt'):
    saved=torch.load(path,map_location='cpu',weights_only=True);models={}
    for k,state in saved['models'].items():g=PyramidGenerator();g.load_state_dict(state);g.eval();models[k]=g
    return models,saved['settings']
