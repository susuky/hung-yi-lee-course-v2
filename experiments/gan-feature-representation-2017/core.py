"""Frozen-generator inverse mapping, following MLDS 2017 Feature Representation."""
from pathlib import Path
import json, numpy as np, torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parent
class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.ConvTranspose2d(100,128,7,1,0,bias=False),nn.BatchNorm2d(128),nn.ReLU(),
            nn.ConvTranspose2d(128,64,4,2,1,bias=False),nn.BatchNorm2d(64),nn.ReLU(),
            nn.ConvTranspose2d(64,1,4,2,1,bias=False),nn.Tanh())
    def forward(self,z):return self.net(z.reshape(-1,100,1,1))
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(1,64,4,2,1,bias=False),nn.LeakyReLU(.2),
            nn.Conv2d(64,128,4,2,1,bias=False),nn.BatchNorm2d(128),nn.LeakyReLU(.2),
            nn.Conv2d(128,100,7,1,0,bias=True))
    def forward(self,x):return self.net(x).flatten(1)
def models():
    cp=torch.load(ROOT/'weights'/'dcgan-weights.pt',map_location='cpu',weights_only=True)
    g=Generator();g.load_state_dict(cp['generator']);g.eval().requires_grad_(False)
    e=Encoder();es=e.state_dict()
    for k,v in cp['discriminator'].items():
        if k in es and es[k].shape==v.shape:es[k]=v
    e.load_state_dict(es)
    return g,e
def tensor(raw):return torch.from_numpy(raw.copy()).unsqueeze(1).float()/127.5-1
def load_trained():
    g,e=models();e.load_state_dict(torch.load(ROOT/'weights'/'encoder-best.pt',map_location='cpu',weights_only=True)['encoder']);e.eval()
    return g,e
def pixel_mse(g,z,target):
    return ((g(z)-target)/2).square().mean(dim=(1,2,3))
def invert(g,target,z_start,steps=100,lr=.05,keep=(0,1,10,25,50,100)):
    """G stays frozen/eval; only z is in Adam. Loss uses [0,1] image scale."""
    z=z_start.detach().clone().requires_grad_(True)
    opt=torch.optim.Adam([z],lr=lr);history=[];images={}
    for t in range(steps+1):
        prediction=g(z);per=((prediction-target)/2).square().mean((1,2,3))
        if t in keep:
            history.append({'step':t,'mean_mse':float(per.detach().mean()),'per_mse':per.detach().tolist(),'latent_norm':z.detach().norm(dim=1).tolist()})
            images[str(t)]=prediction.detach().numpy()
        if t==steps:break
        opt.zero_grad(set_to_none=True);per.sum().backward();opt.step()
    return z.detach(),history,images
def joint_example():
    p=np.array([[.4,.1],[.1,.4]]);q=np.array([[.1,.4],[.4,.1]]);m=(p+q)/2;d=p/(p+q)
    kl=lambda a,b:float((a*np.log(a/b)).sum())
    js=(kl(p,m)+kl(q,m))/2
    value=float((p*np.log(d)+q*np.log(1-d)).sum())
    independent=np.full((2,2),.25)
    return {'P':p.tolist(),'Q':q.tolist(),'D_star':d.tolist(),'JS_nats':js,'V_star':value,'minus_log4_plus_2JS':float(-np.log(4)+2*js),'P_marginal':p.sum(0).tolist(),'Q_marginal':q.sum(0).tolist(),'stochastic_joint':independent.tolist(),'stochastic_round_trip_probability':.5}
def information_example():
    p_correct=np.array([.1,.25,.5,.8,1.])
    return {'p_correct':p_correct.tolist(),'CE_nats':(-np.log(p_correct)).tolist(),'lower_bound_nats':(np.log(10)+np.log(p_correct)).tolist(),'H_c_nats':float(np.log(10)),'xor':[{'c1':a,'c2':b,'x1':a^b,'x2':b,'decoded_c1':(a^b)^b,'decoded_c2':b} for a in (0,1) for b in (0,1)],'xor_joint_MI_bits':2.}
def gradient_example():
    """A small differentiable VAE-GAN feature-loss update, with fixed explicit noise."""
    mu=nn.Parameter(torch.tensor([.5]));logvar=nn.Parameter(torch.tensor([0.]));w=nn.Parameter(torch.tensor([.8]))
    noise=torch.tensor([.25]);target=torch.tensor([1.]);z=mu+(.5*logvar).exp()*noise
    recon=w*z
    feature=lambda x:torch.stack((x,2*x),dim=-1)
    feature_loss=(feature(recon)-feature(target)).square().sum()
    kl=.5*(mu.square()+logvar.exp()-1-logvar).sum()
    logit=1.2*recon-.3;adv=F.softplus(-logit).sum()
    encoder=feature_loss+kl;decoder=feature_loss+.1*adv
    ge=torch.autograd.grad(encoder,(mu,logvar),retain_graph=True)
    gw=torch.autograd.grad(decoder,(w,),retain_graph=True)[0]
    return {'mu':.5,'logvar':0.,'fixed_epsilon':.25,'decoder_weight':.8,'z':float(z.detach()),'reconstruction':float(recon.detach()),'feature_loss':float(feature_loss.detach()),'KL':float(kl.detach()),'G_non_saturating_loss':float(adv.detach()),'encoder_grads':[float(v) for v in ge],'decoder_grad':float(gw),'lr':.01,'encoder_after_step':[float(mu.detach()-.01*ge[0]),float(logvar.detach()-.01*ge[1])],'decoder_after_step':float(w.detach()-.01*gw)}
