"""Neural Network Introduction (2015): explicit local-geometry examples.
Original course inputs are identified per group. No external downloads.
"""
from pathlib import Path
import json,math
import numpy as np
HERE=Path(__file__).resolve().parent
def plain(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [plain(v) for v in x]
 return x
def taylor_sin(x0=math.pi/4,offsets=(-1,-.5,-.1,0,.1,.5,1),orders=(0,1,2,3,10)):
 rows=[]
 for h in offsets:
  exact=math.sin(x0+h);values=[]
  for n in orders:
   terms=[math.sin(x0+k*math.pi/2)*float(h)**k/math.factorial(k) for k in range(n+1)]
   value=math.fsum(terms)
   values.append(dict(order=n,terms=terms,approximation=value,absolute_error=abs(value-exact),
                      remainder_bound=abs(float(h))**(n+1)/math.factorial(n+1)))
  rows.append(dict(offset=h,x=x0+h,sin=exact,polynomials=values))
 return dict(source="DNN v4 pp27–30: sin around pi/4; order0,1,2,3,10",x0=x0,offsets=list(offsets),orders=list(orders),
             coefficients=[math.sin(x0+k*math.pi/2)/math.factorial(k) for k in range(max(orders)+1)],rows=rows)
def quadratic_value(theta,curvature,minimum):
 e=np.asarray(theta,float)-np.asarray(minimum,float)
 return float(.5*np.sum(np.asarray(curvature,float)*e*e))
def local_geometry(center=(1.,2.),curvature=(3.,2.),minimum=(0.,4.),radius=.2,eta=.1):
 theta=np.asarray(center,float);h=np.asarray(curvature,float);mu=np.asarray(minimum,float)
 g=h*(theta-mu);norm=float(np.linalg.norm(g));delta=-radius*g/norm
 before=quadratic_value(theta,h,mu)
 at=theta+delta;affine=before+float(g@delta);actual=quadratic_value(at,h,mu)
 directions=[]
 for d in [(-radius,0),(0,radius),(radius,0),(0,-radius),tuple(delta)]:
  d=np.asarray(d,float);directions.append(dict(delta=d,linear_change=float(g@d),actual_loss=quadratic_value(theta+d,h,mu)))
 # The default small circle lies inside the distance to the quadratic minimum.
 # Its exact constrained minimizer satisfies (diag(h)+lambda I)delta=-g.
 if 0<radius<float(np.linalg.norm(theta-mu)):
  lo=0.;hi=max(1.,norm/radius)
  while np.linalg.norm(g/(h+hi))>radius:hi*=2
  for _ in range(100):
   mid=(lo+hi)/2
   if np.linalg.norm(g/(h+mid))>radius:lo=mid
   else:hi=mid
  lam=(lo+hi)/2;true_delta=-g/(h+lam)
  exact_circle=dict(lagrange_lambda=lam,delta=true_delta,point=theta+true_delta,
                    norm=float(np.linalg.norm(true_delta)),loss=quadratic_value(theta+true_delta,h,mu))
 else:exact_circle=None
 fixed_delta=-eta*g
 return dict(source="Teaching numbers for original pp31–36; C=half sum h_i(theta_i-minimum_i)^2",
  center=theta,curvature=h,minimum=mu,gradient=g,gradient_norm=norm,radius=radius,
  normalized_eta=radius/norm,delta=delta,next_point=at,before=before,linear_prediction=affine,
  actual_after=actual,linear_change=float(g@delta),quadratic_remainder=float(.5*np.sum(h*delta*delta)),
  directions=directions,exact_quadratic_circle=exact_circle,
  fixed_eta=eta,fixed_eta_delta=fixed_delta,fixed_eta_radius=float(np.linalg.norm(fixed_delta)),
  fixed_eta_after=quadratic_value(theta+fixed_delta,h,mu))
def quadratic_runs(initial=(1.,2.),curvature=(3.,2.),minimum=(0.,4.),rates=(.02,.1,2/3,.7),steps=40):
 init=np.asarray(initial,float);h=np.asarray(curvature,float);mu=np.asarray(minimum,float);runs=[]
 for eta in rates:
  theta=init.copy();hist=[]
  for t in range(steps):
   g=h*(theta-mu);after=theta-eta*g
   hist.append(dict(step=t,theta=theta.copy(),loss=quadratic_value(theta,h,mu),gradient=g,
                    eta=eta,delta=-eta*g,after=after.copy(),after_loss=quadratic_value(after,h,mu)))
   theta=after
  runs.append(dict(eta=eta,factors=1-eta*h,history=hist,final=theta,
                   final_loss=quadratic_value(theta,h,mu),
                   closed_form=mu+(1-eta*h)**steps*(init-mu)))
 return dict(source="Teaching continuation of original p36 learning-rate discussion",
   initial=init,curvature=h,minimum=mu,steps=steps,rates=list(rates),stability_upper_bound=2/float(max(h)),runs=runs)
def initializations(initial=(-1.5,0.,1.5),eta=.05,steps=80,tilt=.2,shift=.25):
 def value(t):return (t*t-1)**2+tilt*t+shift
 def grad(t):return 4*t*(t*t-1)+tilt
 runs=[]
 for start in initial:
  theta=float(start);hist=[]
  for t in range(steps):
   g=grad(theta);after=theta-eta*g
   hist.append(dict(step=t,theta=theta,loss=value(theta),gradient=g,delta=-eta*g,after=after,after_loss=value(after)))
   theta=after
  runs.append(dict(initial=start,history=hist,final_theta=theta,final_loss=value(theta),final_gradient=grad(theta),
                   final_curvature=12*theta*theta-4))
 return dict(source="Teaching 1D nonconvex illustration for pp37–38; Miku original three runs stay in original images",
  objective="(theta^2-1)^2 + tilt*theta + shift",initial=list(initial),eta=eta,steps=steps,tilt=tilt,shift=shift,runs=runs)
def chain_rule(s=1.,t=2.):
 x=s*s+t;y=s*t;z=x*x+3*x*y
 zx=2*x+3*y;zy=3*x
 return dict(source="Teaching numbers for original p41/p60 branched chain rule",s=s,t=t,x=x,y=y,z=z,
  definitions={"x":"s^2+t","y":"s*t","z":"x^2+3*x*y"},dz_dx=zx,dz_dy=zy,
  dx_ds=2*s,dy_ds=t,dx_dt=1.,dy_dt=s,
  s_path_x=zx*2*s,s_path_y=zy*t,dz_ds=zx*2*s+zy*t,
  t_path_x=zx,t_path_y=zy*s,dz_dt=zx+zy*s)
def classification(p_correct=.01,classes=3):
 A=np.array([[.3,.3,.4],[.3,.4,.3],[.1,.2,.7]])
 B=np.array([[.1,.2,.7],[.1,.7,.2],[.3,.4,.3]])
 target=np.array([[0.,0.,1.],[0.,1.,0.],[1.,0.,0.]])
 out=[]
 for name,q in [("A",A),("B",B)]:
  per_sse=np.sum((q-target)**2,axis=1);correct=np.argmax(q,axis=1)==np.argmax(target,axis=1)
  probs=np.sum(q*target,axis=1);ce=-np.log(probs)
  out.append(dict(model=name,probabilities=q,targets=target,correct=correct,
    class_error=float(1-np.mean(correct)),per_sse=per_sse,mean_sse=float(np.mean(per_sse)),
    per_ce=ce,mean_ce=float(np.mean(ce))))
 q=np.array([p_correct,1-p_correct]);y=np.array([1.,0.]);e=q-y;J=np.diag(q)-np.outer(q,q)
 uniform=np.concatenate(([p_correct],np.repeat((1-p_correct)/(classes-1),classes-1)))
 concentrated=np.zeros(classes);concentrated[0]=p_correct;concentrated[1]=1-p_correct
 target_bound=np.zeros(classes);target_bound[0]=1
 return dict(source="DNN v4 p20 notes: McCaffrey2013 original tables; Golik2013 pp1–2 normalized softmax analysis",
   tables=out,normalization="SSE summed over output coordinates, then averaged over examples",
   softmax=dict(probabilities=q,target=y,logits=np.log(q),jacobian=J,residual=e,
       sse=float(e@e),half_sse=float(.5*(e@e)),cross_entropy=float(-math.log(p_correct)),
       grad_sse=2*J@e,grad_half_sse=J@e,grad_ce=e),
   squared_error_bounds=dict(classes=classes,p_correct=p_correct,uniform_rivals=uniform,
       concentrated_rival=concentrated,lower=classes/(classes-1)*(1-p_correct)**2,
       upper=2*(1-p_correct)**2,uniform_sse=float(np.sum((uniform-target_bound)**2)),
       concentrated_sse=float(np.sum((concentrated-target_bound)**2))))
def evaluate():
 return plain(dict(taylor=taylor_sin(),local_geometry=local_geometry(),quadratic_runs=quadratic_runs(),
                   initializations=initializations(),chain_rule=chain_rule(),classification=classification()))
if __name__=="__main__":
 r=evaluate();(HERE/"results.json").write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding="utf-8")
 print(json.dumps({"groups":list(r),"local":r["local_geometry"],
  "quadratic_final":[[x["eta"],x["final_loss"]] for x in r["quadratic_runs"]["runs"]],
  "initialization_final":[[x["initial"],x["final_theta"],x["final_loss"]] for x in r["initializations"]["runs"]],
  "chain":r["chain_rule"],"classification":[[x["model"],x["class_error"],x["mean_sse"],x["mean_ce"]] for x in r["classification"]["tables"]]},ensure_ascii=False))
