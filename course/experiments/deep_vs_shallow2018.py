from pathlib import Path
import json, time, sys
import numpy as np
import torch
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
BASE="20261114-twentieth-deep-vs-shallow2018"
OUT=Path("experiments/results/deep_vs_shallow2018")
OUT.mkdir(parents=True,exist_ok=True)
gx,gw=np.polynomial.legendre.leggauss(8)
U=torch.tensor((gx+1)/2)
W=torch.tensor(gw/2)

def continuous_fit(z,power):
    lengths=torch.softmax(z,dim=0)
    knots=torch.cat([lengths.new_zeros(1),lengths.cumsum(0)])
    x=knots[:-1,None]+lengths[:,None]*U[None,:]
    target=x**power
    left=lengths*torch.sum(W*(1-U)*target,dim=1)
    right=lengths*torch.sum(W*U*target,dim=1)
    rhs=torch.cat([left,left.new_zeros(1)])+torch.cat([right.new_zeros(1),right])
    diag=torch.cat([lengths/3,lengths.new_zeros(1)])+torch.cat([lengths.new_zeros(1),lengths/3])
    mass=torch.diag(diag)+torch.diag(lengths/6,1)+torch.diag(lengths/6,-1)
    values=torch.linalg.solve(mass,rhs)
    pred=values[:-1,None]*(1-U)+values[1:,None]*U
    error2=torch.sum(lengths[:,None]*W*(pred-target)**2)
    return error2,knots,values,lengths

def independent_fit(knots,power):
    knots=np.asarray(knots)
    lengths=np.diff(knots)
    u=(gx+1)/2
    x=knots[:-1,None]+lengths[:,None]*u
    y=x**power
    mean=np.sum(gw[None,:]/2*y,axis=1)
    beta=12*np.sum(gw[None,:]/2*(u-.5)*y,axis=1)
    residual=y-mean[:,None]-beta[:,None]*(u-.5)
    e2=np.sum(lengths[:,None]*(gw[None,:]/2)*residual**2)
    return float(e2),mean,beta

def shallow_forward(x,n,shift="l2"):
    x=np.asarray(x)
    y=x/n+sum((2/n)*np.maximum(x-k/n,0) for k in range(1,n))
    if shift=="l2": y=y-1/(6*n*n)
    if shift=="minimax": y=y-1/(8*n*n)
    return y

def dyadic_recurrent(x,depth):
    x=np.asarray(x)
    tent=x.copy()
    total=x.copy()
    states=[]
    for s in range(1,depth+1):
        tent=2*np.maximum(tent,0)-4*np.maximum(tent-.5,0)+2*np.maximum(tent-1,0)
        total=total-tent/(4**s)
        states.append([tent.copy(),total.copy()])
    return total-1/(6*4**depth),np.asarray(states)

def dyadic_dense(x,depth):
    # Two ReLU layers per refinement. Width 3 followed by width 2.
    # h=(g_{s-1}, interpolant_{s-1}); all h entries are nonnegative on [0,1].
    h=np.stack([x,x],axis=1)
    weights=[]
    for s in range(1,depth+1):
        A=np.array([[1.,0.],[1.,0.],[0.,1.]])
        a=np.array([0.,-.5,0.])
        B=np.array([[2.,-4.,0.],[-2/4**s,4/4**s,1.]])
        b=np.zeros(2)
        h=np.maximum(h@A.T+a,0)
        h=np.maximum(h@B.T+b,0)
        weights.append({"A":A.tolist(),"a":a.tolist(),"B":B.tolist(),"b":b.tolist()})
    return h[:,1]-1/(6*4**depth),weights

def analytic_report():
    cases=[]
    for a in [-2.,-.1,0.,.3,2.]:
        for ell in [.02,.1,.3,1.,2.]:
            x=a+ell*(gx+1)/2
            q=(2*a+ell)*x-a*a-a*ell-ell*ell/6
            e2=ell*np.sum(gw/2*(x*x-q)**2)
            orth0=ell*np.sum(gw/2*(x*x-q))
            orth1=ell*np.sum(gw/2*(x*x-q)*(x-(a+ell/2)))
            cases.append({"left":a,"length":ell,"quad_error2":float(e2),"formula_error2":ell**5/180,"orthogonal_constant":float(orth0),"orthogonal_centered_x":float(orth1)})
    uniform=[]
    for n in [1,2,3,4,8,16,32,64]:
        knots=np.linspace(0,1,n+1)
        x=(knots[:-1,None]+np.diff(knots)[:,None]*(gx+1)/2).ravel()
        weights=(np.diff(knots)[:,None]*(gw/2)).ravel()
        rows={}
        for mode in ["interpolation","l2","minimax"]:
            pred=shallow_forward(x,n,mode)
            rows[mode]={"error2":float(np.sum(weights*(pred-x*x)**2))}
        rows["l2"]["continuous_solver_error2"]=float(continuous_fit(torch.zeros(n),2)[0])
        rows["l2"]["max_gap_at_nodes"]=float(np.max(np.abs(shallow_forward(knots,n)-knots**2)))
        rows["independent_error2"]=independent_fit(knots,2)[0]
        uniform.append({"segments":n,"methods":rows})
    deep=[]
    xx=np.linspace(0,1,65537)
    for depth in range(1,11):
        y,states=dyadic_recurrent(xx,depth)
        dense,weights=dyadic_dense(xx,depth)
        n=2**depth
        shallow=shallow_forward(xx,n)
        counts={"hidden_layers":1+2*depth,"hidden_units":2+5*depth,"dense_parameter_slots":4+17*depth+3}
        # Input layer x -> (x,x), then m blocks 2->3->2, scalar readout.
        nonzero=2+2
        for block in weights:
            nonzero+=sum(np.count_nonzero(np.asarray(block[k])) for k in ["A","a","B","b"])
        counts["nonzero_weight_or_bias_entries"]=int(nonzero)
        deep.append({"depth_refinements":depth,"segments":n,"forward_max_difference":float(np.max(np.abs(y-shallow))),"dense_forward_max_difference":float(np.max(np.abs(dense-shallow))),"error2_formula":1/(180*n**4),"error_infinity_formula":1/(6*n*n),"shallow_noskip_dense_parameters":3*n+1,"deep_counts":counts,"weights":weights})
    return {"local_projection_cases":cases,"uniform_cases":uniform,"dyadic_networks":deep}

def train_all():
    manifest=[]
    nsteps=1600
    for power in [2,4]:
        for n in [4,8,16]:
            uniform_e2=float(continuous_fit(torch.zeros(n),power)[0])
            for seed in [11,29,47]:
                gen=torch.Generator().manual_seed(seed)
                z=torch.randn(n,generator=gen)*.65
                z.requires_grad_(True)
                opt=torch.optim.Adam([z],lr=.025,betas=(.9,.999),eps=1e-8)
                zs=[]; grads=[]; losses=[]; coeffs=[]
                started=time.time()
                for step in range(nsteps+1):
                    opt.zero_grad()
                    e2,knots,values,lengths=continuous_fit(z,power)
                    objective=e2/uniform_e2
                    if step<nsteps:
                        objective.backward()
                        grads.append(z.grad.detach().numpy().copy())
                    zs.append(z.detach().numpy().copy())
                    losses.append([float(e2.detach()),float(objective.detach())])
                    coeffs.append(values.detach().numpy().copy())
                    if step<nsteps: opt.step()
                ident=f"x{power}-n{n}-s{seed}"
                final_e2,knots,values,lengths=continuous_fit(z,power)
                knots=knots.detach().numpy()
                np.savez_compressed(OUT/(ident+".npz"),logits=np.asarray(zs),gradients=np.asarray(grads),losses=np.asarray(losses),values=np.asarray(coeffs),knots=knots,final_values=values.detach().numpy(),uniform_e2=uniform_e2,power=power,segments=n,seed=seed,lr=.025,steps=nsteps,beta1=.9,beta2=.999,eps=1e-8)
                relaxed=independent_fit(knots,power)[0]
                row={"id":ident,"power":power,"segments":n,"seed":seed,"steps":nsteps,"initial_e2":losses[0][0],"final_e2":losses[-1][0],"uniform_e2":uniform_e2,"ratio_to_uniform":losses[-1][0]/uniform_e2,"knots":knots.tolist(),"values":values.detach().tolist(),"relaxed_e2_at_final_knots":relaxed,"max_length_minus_uniform":float(np.max(np.abs(np.diff(knots)-1/n))),"elapsed_seconds":time.time()-started,"npz":str((OUT/(ident+".npz")).as_posix())}
                manifest.append(row)
                print(json.dumps({k:row[k] for k in ["id","final_e2","uniform_e2","ratio_to_uniform","elapsed_seconds"]}),flush=True)
                (OUT/"training.json").write_text(json.dumps({"runs":manifest,"settings":{"steps":nsteps,"optimizer":"Adam","learning_rate":.025,"dtype":"float64","loss":"exact continuous piecewise-linear integrated squared error divided by equal-grid optimum","nodes":"softmax positive interval lengths; endpoint values eliminated by exact tridiagonal least squares","quadrature":"8-point Gauss-Legendre; exact for polynomial x^2/x^4 and their squared residuals","seeds":[11,29,47]}},ensure_ascii=False,indent=2),encoding="utf-8")
    return manifest

def train_coefficients():
    # A real optimization of the n+1 endpoint values. Equivalent ReLU weights follow from slopes.
    n=8
    knots=np.linspace(0,1,n+1)
    u=(gx+1)/2
    x=(knots[:-1,None]+np.diff(knots)[:,None]*u).ravel()
    wt=(np.diff(knots)[:,None]*gw/2).ravel()
    H=np.zeros((n*len(u),n+1))
    for i in range(n):
        H[i*len(u):(i+1)*len(u),i]=1-u
        H[i*len(u):(i+1)*len(u),i+1]=u
    A=torch.tensor(H)
    y=torch.tensor(x*x)
    w=torch.tensor(wt)
    vals=torch.tensor(knots**2+.03*np.sin(np.arange(n+1)),requires_grad=True)
    opt=torch.optim.Adam([vals],lr=.02)
    history=[];states=[];grad=[]
    for step in range(1801):
        opt.zero_grad()
        e2=torch.sum(w*(A@vals-y)**2)
        states.append(vals.detach().numpy().copy())
        history.append(float(e2.detach()))
        if step<1800:
            e2.backward()
            grad.append(vals.grad.detach().numpy().copy())
            opt.step()
    final=vals.detach().numpy()
    slopes=np.diff(final)*n
    weights=np.diff(slopes)
    np.savez_compressed(OUT/"coefficients-x2-n8.npz",values=np.array(states),gradients=np.array(grad),losses=np.array(history),H=H,x=x,weights=wt,lr=.02,beta1=.9,beta2=.999,eps=1e-8)
    row={"segments":n,"steps":1800,"optimizer":"Adam","learning_rate":.02,"initial_e2":history[0],"final_e2":history[-1],"formula_e2":1/(180*n**4),"node_value_max_error":float(np.max(np.abs(final-(knots**2-1/(6*n*n))))),"linear_coefficient":float(slopes[0]),"hinge_weights":weights.tolist(),"bias":float(final[0]),"npz":str((OUT/"coefficients-x2-n8.npz").as_posix())}
    (OUT/"coefficient-training.json").write_text(json.dumps(row,indent=2),encoding="utf-8")
    print(json.dumps({"coefficient_training":row}),flush=True)
    return row

if __name__=="__main__":
    report=analytic_report()
    (OUT/"analytic.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("analytic done",flush=True)
    runs=train_all()
    c=train_coefficients()
    (OUT/"environment.json").write_text(json.dumps({"python":sys.version,"torch":torch.__version__,"numpy":np.__version__,"threads":torch.get_num_threads(),"total_optimizer_updates":sum(r["steps"] for r in runs)+c["steps"]},indent=2),encoding="utf-8")
    print("complete",flush=True)
