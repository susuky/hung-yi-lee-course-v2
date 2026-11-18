"""Small exact derivative calculations accompanying the actual sine experiments."""
from pathlib import Path
import json
import numpy as np
import torch
torch.set_num_threads(1)
D=torch.float64
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/maml-2019"
def ar(x):return x.detach().numpy()
def val(x):return float(x.detach())
def pred(w,x):return torch.tanh(x[:,None]*w[:3]+w[3:6])@w[6:9]+w[9]
def loss(w,x,y):return ((pred(w,x)-y)**2).mean()
def fd(fn,w,eps=1e-6):
 a=ar(w).copy();res=[]
 for i in range(len(a)):
  p=a.copy();m=a.copy();p[i]+=eps;m[i]-=eps
  res.append((fn(torch.tensor(p,dtype=D,requires_grad=True))-fn(torch.tensor(m,dtype=D,requires_grad=True)))/(2*eps))
 return np.array(res)
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 w=torch.tensor(np.random.default_rng(2019).normal(0,.3,10),dtype=D,requires_grad=True)
 xs=torch.tensor([-4.4,-2.2,-.5,1.1,3.7],dtype=D);xq=torch.tensor([-3.8,-1.5,.4,2.5,4.8],dtype=D)
 ys=1.7*torch.sin(xs+.8);yq=1.7*torch.sin(xq+.8)
 l1=loss(w,xs,ys);l2=loss(w,xq,yq)
 g1=torch.autograd.grad(l1,w,create_graph=True)[0]
 g2=torch.autograd.grad(l2,w,create_graph=True)[0]
 H1=torch.autograd.functional.hessian(lambda q:loss(q,xs,ys),w)
 H2=torch.autograd.functional.hessian(lambda q:loss(q,xq,yq),w)
 alignment_grad=torch.autograd.grad((g1*g2).sum(),w)[0]
 alpha=np.array([.1,.03,.01,.003,.001,.0003,.0001,.00003,.00001])
 exact=[];approx=[];error=[];query=[]
 for a in alpha:
  z=w.detach().clone().requires_grad_(True)
  gs=torch.autograd.grad(loss(z,xs,ys),z,create_graph=True)[0]
  z1=z-a*gs
  qloss=loss(z1,xq,yq)
  gq=torch.autograd.grad(qloss,z1,retain_graph=True)[0]
  gm=torch.autograd.grad(qloss,z)[0]
  gre=(gs.detach()+gq.detach())/2
  gg=torch.stack([gm,gq,gre])
  ap=torch.stack([g2.detach()-a*(H2@g1.detach()+H1@g2.detach()),
      g2.detach()-a*(H2@g1.detach()),
      (g1.detach()+g2.detach()-a*(H2@g1.detach()))/2])
  exact.append(ar(gg));approx.append(ar(ap));error.append(ar(torch.linalg.vector_norm(gg-ap,dim=1)));query.append(val(qloss))
 def inner_product(z):
  aa=torch.autograd.grad(loss(z,xs,ys),z,create_graph=True)[0]
  bb=torch.autograd.grad(loss(z,xq,yq),z,create_graph=True)[0]
  return val((aa*bb).sum())
 align_fd=fd(inner_product,w)
 zplus=(w.detach()+.001*alignment_grad.detach()).requires_grad_(True)
 before=inner_product(w.detach().clone().requires_grad_(True));after=inner_product(zplus)
 # Exact one-step chain rule and coordinate finite differences.
 a=.01
 z=w.detach().clone().requires_grad_(True)
 gs=torch.autograd.grad(loss(z,xs,ys),z,create_graph=True)[0]
 z1=z-a*gs;Lq=loss(z1,xq,yq)
 qg=torch.autograd.grad(Lq,z1,retain_graph=True)[0]
 mg=torch.autograd.grad(Lq,z)[0]
 def one_objective(v):
  gg=torch.autograd.grad(loss(v,xs,ys),v,create_graph=True)[0]
  return val(loss(v-a*gg,xq,yq))
 meta_fd=fd(one_objective,w)
 # Five functional Adagrad steps; accumulator remains in the outer graph.
 def adagrad(v,mode="full",record=False):
  cur=v;acc=torch.zeros_like(v);ws=[ar(v).copy()];acs=[ar(acc).copy()];ggs=[];ql=[]
  for j in range(5):
   gg=torch.autograd.grad(loss(cur,xs,ys),cur,create_graph=(mode!="first_order"))[0]
   if mode=="first_order":gg=gg.detach()
   acc=acc+gg*gg
   den=(acc.detach() if mode=="stop_accumulator" else acc).sqrt()+1e-8
   cur=cur-.05*gg/den
   ws.append(ar(cur).copy());acs.append(ar(acc).copy());ggs.append(ar(gg));ql.append(val(loss(cur,xq,yq)))
  end=loss(cur,xq,yq)
  gradient=torch.autograd.grad(end,v)[0]
  return {"value":val(end),"gradient":ar(gradient),"weights":np.array(ws),"accumulator":np.array(acs),"inner_gradient":np.array(ggs),"query_loss":np.array(ql)}
 ads={k:adagrad(w.detach().clone().requires_grad_(True),k) for k in ("full","first_order","stop_accumulator")}
 adfd=fd(lambda v:adagrad(v)["value"],w)
 # Multi-step loss: six query evaluations, including the initial state (paper Eq4).
 def msl(v,weights):
  cur=v;queries=[loss(cur,xq,yq)];ws=[ar(cur).copy()]
  for j in range(5):
   gg=torch.autograd.grad(loss(cur,xs,ys),cur,create_graph=True)[0]
   cur=cur-.01*gg;queries.append(loss(cur,xq,yq));ws.append(ar(cur).copy())
  objective=sum(float(c)*q for c,q in zip(weights,queries))
  gradient=torch.autograd.grad(objective,v)[0]
  return val(objective),ar(gradient),np.array([val(q) for q in queries]),np.array(ws)
 mw=np.ones(6)/6;tail=np.array([0,0,0,0,0,1.])
 m1=msl(w.detach().clone().requires_grad_(True),mw)
 m2=msl(w.detach().clone().requires_grad_(True),tail)
 mfd=fd(lambda v:msl(v,mw)[0],w)
 # ReLU output is piecewise linear in input, but bilinear in its two weights.
 rw=torch.tensor([1.,1.],dtype=D,requires_grad=True)
 rloss=lambda z:.5*(z[1]*torch.relu(z[0]))**2
 rh=torch.autograd.functional.hessian(rloss,rw);rg=torch.autograd.grad(rloss(rw),rw)[0]
 # Population mean under the two source phase conventions.
 grid=np.linspace(-5,5,101);ea=2.55;ea2=(.1**2+.1*5+5**2)/3
 phases=np.linspace(0,np.pi,10001);fullph=np.linspace(0,2*np.pi,10001)
 half_plus=ea*np.trapezoid(np.sin(grid[:,None]+phases),phases,axis=1)/np.pi
 half_minus=ea*np.trapezoid(np.sin(grid[:,None]-phases),phases,axis=1)/np.pi
 full=ea*np.trapezoid(np.sin(grid[:,None]+fullph),fullph,axis=1)/(2*np.pi)
 payload={"theta":ar(w),"support_x":ar(xs),"support_y":ar(ys),"query_x":ar(xq),"query_y":ar(yq),
   "g_support":ar(g1),"g_query_at_initial":ar(g2),"H_support":ar(H1),"H_query":ar(H2),
   "alignment_gradient":ar(alignment_grad),"alignment_fd":align_fd,"alpha":alpha,"exact_gradients":np.asarray(exact),
   "taylor_gradients":np.asarray(approx),"taylor_error_norm":np.asarray(error),"query_after_one":query,
   "one_step_full_gradient":ar(mg),"one_step_query_gradient":ar(qg),"one_step_fd":meta_fd,
   "one_step_hvp":ar(H1@qg.detach()),"adagrad_fd":adfd,
   "msl_weights":mw,"msl_gradient":m1[1],"msl_query_loss":m1[2],"msl_parameters":m1[3],
   "final_only_gradient":m2[1],"msl_fd":mfd,"relu_hessian":ar(rh),"relu_gradient":ar(rg),
   "phase_grid_x":grid,"phase_half_plus_quadrature":half_plus,"phase_half_minus_quadrature":half_minus,
   "phase_full_quadrature":full,"phase_half_plus_analytic":2*ea/np.pi*np.cos(grid),
   "phase_half_minus_analytic":-2*ea/np.pi*np.cos(grid),"phase_full_analytic":np.zeros_like(grid)}
 for name,rec in ads.items():
  for key,v in rec.items():payload["adagrad_"+name+"_"+key]=v
 np.savez_compressed(OUT/"mechanisms.npz",**payload)
 rep={"tiny_network":[1,3,1],"tiny_parameters":10,"dtype":"float64",
      "one_step_meta_fd_max_abs":float(np.max(np.abs(ar(mg)-meta_fd))),
      "one_step_chain_rule_max_abs":float(np.max(np.abs(ar(mg)-(ar(qg)-.01*ar(H1@qg.detach()))))),
      "alignment_derivative_max_abs":float(np.max(np.abs(ar(alignment_grad)-(ar(H1)@ar(g2)+ar(H2)@ar(g1))))),
      "alignment_fd_max_abs":float(np.max(np.abs(ar(alignment_grad)-align_fd))),
      "alignment_inner_product_before":before,"alignment_inner_product_after_positive_gradient_step":after,
      "taylor_errors":np.asarray(error).tolist(),"taylor_methods":["maml","fomaml","reptile2_normalized"],
      "adagrad":{"alpha":.05,"eps":1e-8,"steps":5,"final_query_loss":ads["full"]["value"],
        "full_fd_max_abs":float(np.max(np.abs(ads["full"]["gradient"]-adfd))),
        "first_order_gradient_difference_norm":float(np.linalg.norm(ads["first_order"]["gradient"]-ads["full"]["gradient"])),
        "stopped_accumulator_gradient_difference_norm":float(np.linalg.norm(ads["stop_accumulator"]["gradient"]-ads["full"]["gradient"]))},
      "msl":{"query_step_weights":mw.tolist(),"value":m1[0],"final_only_value":m2[0],
         "fd_max_abs":float(np.max(np.abs(m1[1]-mfd))),"query_losses":m1[2].tolist()},
      "relu_hessian":ar(rh).tolist(),"relu_eigenvalues":np.linalg.eigvalsh(ar(rh)).tolist(),
      "phase_full_population_zero_predictor_mse":ea2/2,"phase_half_mean_cosine_amplitude":2*ea/np.pi,
      "training_updates":0}
 (OUT/"mechanisms.json").write_text(json.dumps(rep,ensure_ascii=False,indent=2),encoding="utf8")
 print(json.dumps(rep),flush=True)
if __name__=="__main__":main()
