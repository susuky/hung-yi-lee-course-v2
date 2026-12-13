"""Small numerical examples for the HW9 MeanFlow and Histogram JS lesson."""
from pathlib import Path
import json,math
import numpy as np
import torch
from torch.func import jvp
import morning_flow2026_train as lab

ROOT=Path(__file__).resolve().parents[1]
out=ROOT/"experiments/output/morning-flow2026"
out.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(2)
lab.load_original_definitions()
dtype=torch.float64
z=torch.tensor([[.4,-.2]],dtype=dtype)
r=torch.tensor([.1],dtype=dtype)
t=torch.tensor([.7],dtype=dtype)
v=torch.tensor([[1.2,-.5]],dtype=dtype)
def toy(z,r,t):
    return torch.stack([z[:,0]**2+t*z[:,1]+r,z[:,0]*z[:,1]+t**2-r],dim=1)
u,dudt=jvp(toy,(z,r,t),(v,torch.zeros_like(r),torch.ones_like(t)))
epsilon=1e-5
finite=(toy(z+epsilon*v,r,t+epsilon)-toy(z-epsilon*v,r,t-epsilon))/(2*epsilon)
theta=torch.tensor(.8,dtype=dtype,requires_grad=True)
a=theta*.3
b=1.2-.5*theta*1.2
semi=(a-b.detach())**2
semi_grad=torch.autograd.grad(semi,theta,retain_graph=True)[0]
full_grad=torch.autograd.grad((a-b)**2,theta)[0]
z2=torch.tensor([[1.7],[.9],[-2.1]],dtype=dtype)
r2=torch.tensor([.1,.2,.3],dtype=dtype)
t2=torch.tensor([.9,.7,.8],dtype=dtype)
def exact_average(z,r,t):
    h=(t-r)[:,None]
    return z*(-torch.expm1(-h))/h
exact_u,exact_dudt=jvp(exact_average,(z2,r2,t2),(z2,torch.zeros_like(r2),torch.ones_like(t2)))
identity_rhs=z2-(t2-r2)[:,None]*exact_dudt
predicted_endpoint=z2-(t2-r2)[:,None]*exact_u
actual_endpoint=torch.exp((r2-t2)[:,None])*z2
rows=[]
for n in [1,5,10,20,50]:
    h=-1/n
    euler=2*(1+h)**n
    rk4=2*(1+h+h*h/2+h**3/6+h**4/24)**n
    rows.append({"steps":n,"euler_nfe":n,"euler":euler,"rk4_nfe":4*n,"rk4":rk4,"exact":2/math.e})
p=np.tile(np.array([[-1.,-1.]],dtype=np.float32),(100,1))
q=np.tile(np.array([[1.,1.]],dtype=np.float32),(100,1))
outside=np.tile(np.array([[9.,9.]],dtype=np.float32),(100,1))
result={
 "jvp":{"u":u.tolist(),"direction":v.tolist(),"dudt":dudt.tolist(),"expected":[[.41,.96]],
         "central_difference":finite.tolist(),"max_difference":float((dudt-finite).abs().max()),
         "target":(v-(t-r)[:,None]*dudt).tolist()},
 "stop_gradient":{"theta":.8,"z":.3,"v":1.2,"interval":.5,"prediction":float(a.detach()),
                  "target":float(b.detach()),"semi_gradient":float(semi_grad),"full_gradient":float(full_grad)},
 "average_velocity_identity":{"field":"dz/dt=z","u":exact_u.tolist(),"identity_rhs":identity_rhs.tolist(),
                              "max_identity_error":float((exact_u-identity_rhs).abs().max()),
                              "endpoint_error":float((predicted_endpoint-actual_endpoint).abs().max())},
 "backward_solver":{"initial":2.0,"time":[1,0],"rows":rows,"exact_meanflow_one_step":2/math.e},
 "histogram_js":{"identical":lab.histogram_js_distance_2d(p,p),
                 "disjoint":lab.histogram_js_distance_2d(p,q),"ln2":math.log(2),
                 "half_generated_outside":lab.histogram_js_distance_2d(p,np.concatenate([p,outside])),
                 "all_generated_outside":lab.histogram_js_distance_2d(p,outside)},
 "model_parameters":{"FlowNet":sum(p.numel() for p in lab.FlowNet(128).parameters()),
                     "MeanFlowNet":sum(p.numel() for p in lab.MeanFlowNet(128).parameters())}}
(out/"examples.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
print(json.dumps(result,indent=2))
