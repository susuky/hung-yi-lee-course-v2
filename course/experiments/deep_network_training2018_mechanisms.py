"""Small float64 mechanisms for MLDS 2018 ForDeep."""
from pathlib import Path
import json, math
import numpy as np
from scipy.special import ndtr, log_ndtr, expit
from scipy.integrate import quad
import torch
from deep_network_training2018 import ALPHA, SCALE, ALPHA_NEG, OUT, save_json
torch.set_num_threads(1)
MECH=OUT/"mechanisms"

def selu(z):
    z=np.asarray(z)
    return SCALE*np.where(z>0,z,ALPHA*np.expm1(np.minimum(z,0)))

def gaussian_moments(mu,nu,omega=0.,tau=1.,alpha=ALPHA,scale=SCALE):
    m=mu*omega;s2=nu*tau;s=np.sqrt(s2);a=m/s
    phi=np.exp(-.5*a*a)/np.sqrt(2*np.pi)
    pos1=m*ndtr(a)+s*phi
    pos2=(m*m+s2)*ndtr(a)+m*s*phi
    pneg=ndtr(-a)
    e1=np.exp(m+s2/2+log_ndtr((-m-s2)/s))
    e2=np.exp(2*m+2*s2+log_ndtr((-m-2*s2)/s))
    mean=scale*(pos1+alpha*(e1-pneg))
    second=scale**2*(pos2+alpha**2*(e2-2*e1+pneg))
    return np.array([mean,second-mean*mean])

def jacobian(fun,x,h=1e-5):
    x=np.array(x,dtype=np.float64);cols=[]
    for k in range(len(x)):
        d=np.zeros_like(x);d[k]=h
        cols.append((fun(x+d)-fun(x-d))/(2*h))
    return np.stack(cols,axis=1)

def feature_scaling():
    X=np.array([[-1,-100],[-1,100],[1,-100],[1,100]],float)
    target=X@np.array([3.,.05])
    paths={}
    for name,xx,w0,lr in [("raw",X,[-3,.15],1.5e-4),("scaled",X/np.array([1.,100.]),[-3,15],.5)]:
        w=np.array(w0,float);ws=[w.copy()];loss=[.5*np.mean((xx@w-target)**2)]
        for t in range(100):
            w-=lr*xx.T@(xx@w-target)/len(xx)
            ws.append(w.copy());loss.append(.5*np.mean((xx@w-target)**2))
        paths[name+"_weights"]=np.array(ws);paths[name+"_loss"]=np.array(loss)
        paths[name+"_hessian"]=xx.T@xx/len(xx)
    np.savez_compressed(MECH/"feature-scaling.npz",X=X,target=target,**paths)
    return {"initial_loss":float(paths["raw_loss"][0]),"raw_condition":10000,"scaled_condition":1,
      "raw_loss_100":float(paths["raw_loss"][-1]),"scaled_loss_100":float(paths["scaled_loss"][-1]),
      "raw_lr":.00015,"scaled_lr":.5,"same_initial_predictions":bool(np.allclose(X@np.array([-3,.15]),(X/[1,100])@[-3,15]))}

def batch_normalization():
    z=np.array([1.,2.,4.]);up=np.array([.3,-.2,.7]);gamma=1.5;beta=-.2;eps=1e-5;m=len(z)
    mean=z.mean();var=z.var();std=np.sqrt(var+eps);hat=(z-mean)/std;y=gamma*hat+beta
    J=gamma/std*(np.eye(m)-np.ones((m,m))/m-np.outer(hat,hat)/m)
    dz=J.T@up
    zt=torch.tensor(z,requires_grad=True);gt=torch.tensor(gamma,requires_grad=True,dtype=torch.float64);bt=torch.tensor(beta,requires_grad=True,dtype=torch.float64)
    yt=gt*(zt-zt.mean())/torch.sqrt(zt.var(unbiased=False)+eps)+bt
    (yt*torch.tensor(up)).sum().backward()
    fd=jacobian(lambda q:gamma*(q-q.mean())/np.sqrt(q.var()+eps)+beta,z,1e-5)
    simple=gamma/std*up
    companions={}
    for name,batch in [("near",np.array([1.,2.,4.])),("far",np.array([-100.,2.,100.]))]:
        companions[name]=gamma*(batch-batch.mean())/np.sqrt(batch.var()+eps)+beta
    batches=[z,np.array([3.,6.,9.])]
    norm=torch.nn.BatchNorm1d(1,eps=eps,momentum=.1).double()
    with torch.no_grad():norm.weight.fill_(gamma);norm.bias.fill_(beta)
    bnrows=[]
    for batch in batches:
        norm.train();values=norm(torch.tensor(batch[:,None])).detach().numpy().ravel()
        bnrows.append({"batch":batch.tolist(),"biased_variance":float(batch.var()),"unbiased_variance":float(batch.var(ddof=1)),
          "running_mean":float(norm.running_mean.item()),"running_variance":float(norm.running_var.item()),"outputs":values.tolist()})
    norm.eval();frozen=norm(torch.tensor([[2.]],dtype=torch.float64)).detach().numpy().ravel()
    W=np.array([[.2,-.4],[1.3,.7]]);b=np.array([.3,-.1]);mu=np.array([.1,.8]);v=np.array([.7,1.2])
    gg=np.array([1.5,.6]);bb=np.array([-.2,.4]);inputs=np.array([[1.,-2.],[.3,.8],[-.2,1.7]])
    scale=gg/np.sqrt(v+eps);wf=scale[:,None]*W;bf=scale*(b-mu)+bb
    fold_a=gg*((inputs@W.T+b)-mu)/np.sqrt(v+eps)+bb;fold_b=inputs@wf.T+bf
    # Positive weight scaling, epsilon exactly zero, shared fixed upstream derivative.
    xx=np.array([[1.,0.],[0.,2.],[-1.,1.],[2.,-1.]])
    ww=np.array([.6,-.8]);u=np.array([.2,-.1,.4,.3])
    rows=[]
    for k in [1.,3.]:
        w=torch.tensor(k*ww,requires_grad=True,dtype=torch.float64)
        q=torch.tensor(xx)@w;hh=(q-q.mean())/torch.sqrt(q.var(unbiased=False))
        (hh*torch.tensor(u)).sum().backward()
        updated=w.detach().numpy()-.1*w.grad.numpy()
        qnew=xx@updated
        yn=(qnew-qnew.mean())/qnew.std()
        rows.append({"kappa":k,"outputs":hh.detach().numpy().tolist(),"gradient":w.grad.numpy().tolist(),
          "sgd_weights":updated.tolist(),"output_after_same_lr":yn.tolist()})
    one_z=torch.tensor([2.],requires_grad=True,dtype=torch.float64)
    one_y=gamma*(one_z-one_z.mean())/torch.sqrt(one_z.var(unbiased=False)+eps)+beta
    one_y.sum().backward()
    arrays={"z":z,"upstream":up,"mean":mean,"variance":var,"normalized":hat,"output":y,"jacobian":J,
      "gradient":dz,"naive_gradient":simple,"torch_gradient":zt.grad.numpy(),"finite_difference_jacobian":fd,
      "gamma_gradient":gt.grad.numpy(),"beta_gradient":bt.grad.numpy(),"frozen_output_for_2":frozen,
      "fold_W":W,"fold_b":b,"fold_mu":mu,"fold_variance":v,"fold_gamma":gg,"fold_beta":bb,"fold_inputs":inputs,
      "folded_W":wf,"folded_b":bf,"unfolded_output":fold_a,"folded_output":fold_b}
    arrays.update({"companion_"+k:a for k,a in companions.items()})
    np.savez_compressed(MECH/"batch-normalization.npz",**arrays)
    return {"batch_mean":float(mean),"batch_population_variance":float(var),"outputs":y.tolist(),"gradient":dz.tolist(),
      "gamma_gradient":float(gt.grad),"beta_gradient":float(bt.grad),"naive_gradient":simple.tolist(),
      "gradient_sum":float(dz.sum()),"jacobian_eigenvalues":np.linalg.eigvalsh(J).tolist(),
      "autograd_error":float(abs(zt.grad.numpy()-dz).max()),"fd_error":float(abs(fd-J).max()),
      "translation_null_error":float(abs(J@np.ones(m)).max()),"scale_direction_residual":float(np.linalg.norm(J@(z-mean))),
      "companions":{k:a.tolist() for k,a in companions.items()},"ema_batches":bnrows,
      "frozen_output_for_2":float(frozen[0]),"fold_max_error":float(abs(fold_a-fold_b).max()),
      "one_example_output":float(one_y.item()),"one_example_input_gradient":float(one_z.grad.item()),
      "weight_scaling_epsilon_zero":rows,"eps":eps}

def self_normalization():
    phi0=1/np.sqrt(2*np.pi);negative_e=np.exp(.5)*ndtr(-1)-.5
    alpha=-phi0/negative_e
    neg2=np.exp(2)*ndtr(-2)-2*np.exp(.5)*ndtr(-1)+.5
    scale=1/np.sqrt(.5+alpha**2*neg2)
    checks=[]
    for mu,nu,omega,tau in [(0,1,0,1),(.1,.8,.1,.95),(-.1,1.5,-.1,1.1),(.4,2.5,.2,1.2)]:
        m=mu*omega;s=np.sqrt(nu*tau)
        density=lambda q:np.exp(-.5*((q-m)/s)**2)/(np.sqrt(2*np.pi)*s)
        f=lambda q:SCALE*(q if q>0 else ALPHA*np.expm1(q))
        mm=quad(lambda q:f(q)*density(q),-np.inf,0,epsabs=1e-11)[0]+quad(lambda q:f(q)*density(q),0,np.inf,epsabs=1e-11)[0]
        ss=quad(lambda q:f(q)**2*density(q),-np.inf,0,epsabs=1e-11)[0]+quad(lambda q:f(q)**2*density(q),0,np.inf,epsabs=1e-11)[0]
        val=gaussian_moments(mu,nu,omega,tau)
        checks.append({"input":[mu,nu,omega,tau],"analytic":val.tolist(),"quadrature":[mm,ss-mm*mm],"max_error":float(abs(val-[mm,ss-mm*mm]).max())})
    J=jacobian(lambda q:gaussian_moments(*q),[0,1],1e-5)
    starts=[(-.8,.05),(.8,.2),(-.3,.8),(.3,1.5),(.8,5),(-.8,20)]
    arrays={"jacobian":J};trajectories=[]
    for i,(mu,nu) in enumerate(starts):
        values=[[mu,nu]]
        for j in range(50):
            mu,nu=gaussian_moments(mu,nu)
            values.append([mu,nu])
        arrays[f"trajectory_{i}"]=np.array(values)
        trajectories.append({"start":list(starts[i]),"end":values[-1]})
    fixed=[]
    for omega,tau in [(0,1),(.1,.95),(-.1,1.1),(.5,1),(.1,.7),(.1,1.4)]:
        q=np.array([.03,1.1])
        for step in range(500):q=gaussian_moments(*q,omega,tau)
        fixed.append({"omega":omega,"tau":tau,"fixed":q.tolist(),
          "jacobian_singular_max":float(np.linalg.svd(jacobian(lambda t:gaussian_moments(*t,omega,tau),q),compute_uv=False)[0])})
    vg=np.geomspace(.01,30,400);maps=np.stack([gaussian_moments(0,v) for v in vg])
    arrays.update(variance_grid=vg,mapped_moments=maps)
    np.savez_compressed(MECH/"selu-moments.npz",**arrays)
    return {"derived_alpha":float(alpha),"derived_scale":float(scale),"fixed_point":gaussian_moments(0,1).tolist(),
      "jacobian":J.tolist(),"largest_singular_value":float(np.linalg.svd(J,compute_uv=False)[0]),
      "quadrature_checks":checks,"trajectories":trajectories,"perturbed_fixed_points":fixed}

def alpha_dropout():
    rng=np.random.default_rng(2026111524);x=rng.normal(size=1000000);uniform=rng.random(len(x))
    arrays={"inputs":x[:10000],"uniform":uniform[:10000]};rows=[]
    for p in [.05,.1,.3]:
        q=1-p;mask=uniform>=p;a=1/np.sqrt(q+q*p*ALPHA_NEG**2);b=-a*p*ALPHA_NEG
        ordinary=x*mask/q;alpha=a*np.where(mask,x,ALPHA_NEG)+b
        rows.append({"p":p,"alpha_affine_a":float(a),"alpha_affine_b":float(b),
          "ordinary_expected_mean":0,"ordinary_expected_variance":1/q,
          "ordinary_sample_mean":float(ordinary.mean()),"ordinary_sample_variance":float(ordinary.var()),
          "alpha_expected_mean":0,"alpha_expected_variance":1,
          "alpha_sample_mean":float(alpha.mean()),"alpha_sample_variance":float(alpha.var())})
        arrays[f"ordinary_p{int(p*100)}"]=ordinary[:10000];arrays[f"alpha_p{int(p*100)}"]=alpha[:10000]
    mu=.4;nu=1.7;p=.1;q=1-p;a=1/np.sqrt(q+q*p*ALPHA_NEG**2)
    other={"input_mean":mu,"input_variance":nu,"output_mean":float(a*q*mu),
      "output_variance":float(a*a*q*(nu+p*(mu-ALPHA_NEG)**2))}
    np.savez_compressed(MECH/"alpha-dropout.npz",**arrays)
    return {"n":len(x),"input_mean":float(x.mean()),"input_variance":float(x.var()),"rows":rows,"nonstandard_input":other}

def random_propagation():
    rng=np.random.default_rng(2026111525);n=4096;width=128;depth=50
    x=rng.normal(size=(n,width));unit=rng.normal(size=(depth,width,width))
    arrays={"input":x.copy(),"unit_weights":unit.copy()};rows=[]
    for route in ["selu_lecun","selu_smallinit","relu_he","relu_lecun"]:
        a=x.copy();means=[];variances=[];pooled=[];gradlogs=[]
        for j in range(depth):
            st=.05 if route=="selu_smallinit" else np.sqrt((2 if route=="relu_he" else 1)/width)
            z=a@(unit[j]*st).T
            a=selu(z) if route.startswith("selu") else np.maximum(z,0)
            means.append(a.mean(0));variances.append(a.var(0));pooled.append([float(a.mean()),float(a.var())])
        arrays[route+"_unit_mean"]=np.array(means);arrays[route+"_unit_variance"]=np.array(variances)
        arrays[route+"_pooled"]=np.array(pooled);arrays[route+"_final"]=a[:256]
        rows.append({"route":route,"final_pooled_mean":float(a.mean()),"final_pooled_variance":float(a.var()),
          "final_mean_unit_variance":float(a.var(0).mean())})
    np.savez_compressed(MECH/"random-propagation.npz",**arrays)
    return {"seed":2026111525,"n":n,"width":width,"depth":depth,"dtype":"float64 computations and saved input/unit weights","rows":rows}

def highway():
    x=np.array([.2,-.4]);WH=np.array([[.7,-.2],[.3,.6]]);bh=np.array([.1,-.05])
    WT=np.array([[.4,-.3],[-.2,.5]])
    arrays={"input":x,"W_H":WH,"b_H":bh,"W_T":WT};rows=[]
    H=np.tanh(WH@x+bh);JH=np.diag(1-H*H)@WH
    for bias in [-3.,0.]:
        bt=np.ones(2)*bias;t=expit(WT@x+bt);JT=np.diag(t*(1-t))@WT
        transformed=np.diag(t)@JH;carry=np.diag(1-t);gate=np.diag(H-x)@JT
        J=transformed+carry+gate
        fn=lambda q:expit(WT@q+bt)*np.tanh(WH@q+bh)+(1-expit(WT@q+bt))*q
        fd=jacobian(fn,x,1e-6)
        label="carry" if bias<0 else "neutral"
        arrays.update({label+"_gate":t,label+"_output":fn(x),label+"_jacobian":J,
          label+"_transform_term":transformed,label+"_carry_term":carry,label+"_gate_term":gate,label+"_finite_difference":fd})
        rows.append({"bias":bias,"gate":t.tolist(),"output":fn(x).tolist(),"jacobian":J.tolist(),
          "fd_max_error":float(abs(J-fd).max()),"min_singular_value":float(np.linalg.svd(J,compute_uv=False)[-1])})
    residual=x+H;averaged=.5*(x+H)
    np.savez_compressed(MECH/"highway.npz",**arrays,residual_output=residual,averaged_output=averaged,
      residual_jacobian=np.eye(2)+JH,post_relu_output=np.maximum(residual,0),
      post_relu_jacobian=np.diag(residual>0)@(np.eye(2)+JH))
    return {"rows":rows,"residual":residual.tolist(),"half_sum":averaged.tolist(),
      "hard_zero_transform_gate_output":x.tolist(),"residual_post_relu":np.maximum(residual,0).tolist()}

def grid_lstm():
    rng=np.random.default_rng(2026111526);width=2;axes=2
    W=rng.normal(0,.35,size=(axes,4*width,axes*width));b=rng.normal(0,.1,size=(axes,4*width))
    b[:,width:2*width]+=1 # forget gate bias, explicit toy choice
    def block(h_in,c_in):
        H=np.concatenate(h_in);hs=[];cs=[];gg=[]
        for axis in range(axes):
            raw=W[axis]@H+b[axis]
            i,f,o=expit(raw[:width]),expit(raw[width:2*width]),expit(raw[2*width:3*width])
            candidate=np.tanh(raw[3*width:])
            c=f*c_in[axis]+i*candidate
            h=o*np.tanh(c)
            hs.append(h);cs.append(c);gg.append(np.stack([i,f,o,candidate]))
        return np.array(hs),np.array(cs),np.array(gg)
    hin=np.array([[.1,-.3],[.4,.2]]);cin=np.array([[.7,-.2],[-.5,.8]])
    h,c,gates=block(hin,cin)
    original_printed=np.tanh(gates[:,2,:]*c)
    timesteps=4;depth=3;sequence=np.array([[1.,0.],[0.,1.],[1.,1.],[-1.,.5]])
    hs=np.zeros((timesteps,depth,axes,width));cs=np.zeros_like(hs);gs=np.zeros((timesteps,depth,axes,4,width))
    for t in range(timesteps):
        for d in range(depth):
            htime=hs[t-1,d,0] if t else np.zeros(width)
            ctime=cs[t-1,d,0] if t else np.zeros(width)
            hdepth=hs[t,d-1,1] if d else sequence[t]
            cdepth=cs[t,d-1,1] if d else np.zeros(width)
            hs[t,d],cs[t,d],gs[t,d]=block([htime,hdepth],[ctime,cdepth])
    np.savez_compressed(MECH/"grid-lstm.npz",W=W,b=b,input_hidden=hin,input_memory=cin,output_hidden=h,output_memory=c,
      gates=gates,original_printed_hidden=original_printed,sequence=sequence,grid_hidden=hs,grid_memory=cs,grid_gates=gs)
    return {"seed":2026111526,"axes":2,"width":2,"timesteps":timesteps,"depth":depth,
      "update":"parallel axis updates from concatenated incoming hidden values; each axis has its own previous memory",
      "hidden_convention":"o * tanh(c), matching the lecture diagram; paper v3 Eq.(1) prints tanh(o*c)",
      "output_hidden":h.tolist(),"output_memory":c.tolist(),"printed_paper_hidden":original_printed.tolist(),
      "two_conventions_max_difference":float(abs(h-original_printed).max()),"last_time_top_depth_hidden":hs[-1,-1].tolist()}

def main():
    MECH.mkdir(parents=True,exist_ok=True);results={}
    for name,fn in [("feature_scaling",feature_scaling),("batch_normalization",batch_normalization),
      ("self_normalization",self_normalization),("alpha_dropout",alpha_dropout),
      ("random_propagation",random_propagation),("highway",highway),("grid_lstm",grid_lstm)]:
        results[name]=fn();save_json(MECH/"results.json",results);print(name,json.dumps(results[name])[:350],flush=True)
if __name__=="__main__":main()
