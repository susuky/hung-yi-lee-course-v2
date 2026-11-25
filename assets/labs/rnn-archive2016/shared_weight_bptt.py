"""Three-step shared-weight BPTT example. Python standard library only."""
import json
def forward(w):
    h=[0.0]
    for x in [1.0,0.0,0.0]: h.append(x+w*h[-1])
    return h,[0.5*x*x for x in h[1:]]
w=0.5
h,losses=forward(w)
delta=[0.0]*4
future=0.0
for t in [3,2,1]:
    delta[t]=h[t]+w*future
    future=delta[t]
edge_contributions=[delta[t]*h[t-1] for t in [1,2,3]]
dh_dw=[0.0]
for t in [1,2,3]: dh_dw.append(h[t-1]+w*dh_dw[-1])
loss_contributions=[h[t]*dh_dw[t] for t in [1,2,3]]
eps=1e-6
difference=(sum(forward(w+eps)[1])-sum(forward(w-eps)[1]))/(2*eps)
result=dict(w=w,inputs=[1,0,0],targets=[0,0,0],h=h,losses=losses,
 loss=sum(losses),delta=delta[1:],edge_contributions=edge_contributions,
 loss_contributions=loss_contributions,gradient=sum(edge_contributions),
 central_difference=difference,direct_polynomial_gradient=w+2*w**3,
 updated_w=w-0.1*sum(edge_contributions))
print(json.dumps(result,indent=2))
