"""Numerical companion for ADL x MLDS 2017 Neural Network Basics."""
from pathlib import Path
from itertools import combinations
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json, time, platform
import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"outputs"
XOR_X=np.array([[0.,0.],[0.,1.],[1.,0.],[1.,1.]])
XOR_Y=np.array([0.,1.,1.,0.])

def sigmoid(z):
    z=np.asarray(z,dtype=np.float64)
    return np.exp(-np.logaddexp(0.,-z))

def softmax(z):
    z=np.asarray(z,dtype=np.float64)
    e=np.exp(z-z.max(axis=-1,keepdims=True))
    return e/e.sum(axis=-1,keepdims=True)

def plain(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:plain(v)for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [plain(v)for v in x]
    return x

def single_neuron():
    x=np.array([2.,-1.]);w=np.array([.4,-.7]);b=-.2;y=1.
    z=float(w@x+b);p=float(sigmoid(z));loss=(p-y)**2
    chain=2*(p-y)*p*(1-p)
    grad=chain*np.r_[x,1.]
    theta=np.r_[w,b]
    def objective(t):return float((sigmoid(t[:2]@x+t[2])-y)**2)
    eps=1e-6
    numerical=np.array([(objective(theta+eps*np.eye(3)[i])-objective(theta-eps*np.eye(3)[i]))/(2*eps)for i in range(3)])
    eta=.5;after=theta-eta*grad
    return dict(x=x,w=w,b=b,target=y,z=z,p=p,squared_loss=loss,chain=chain,
                gradient=grad,finite_difference=numerical,
                finite_difference_max_error=float(np.max(np.abs(grad-numerical))),
                learning_rate=eta,parameters_after=after,
                p_after=float(sigmoid(after[:2]@x+after[2])),
                loss_after=objective(after),
                bce_logit_gradient=(p-y)*np.r_[x,1.])

def bias_example():
    pi=.8;b=float(np.log(pi/(1-pi)))
    feature_x=np.array([-2.,-1.,1.,2.]);feature_w=1.7;feature_b=.4
    return dict(positive_fraction=pi,intercept_optimum=b,intercept_probability=float(sigmoid(b)),
                feature_x=feature_x,feature_w=feature_w,feature_b=feature_b,
                probability_at_zero=float(sigmoid(feature_b)),
                mean_feature_probability=float(sigmoid(feature_w*feature_x+feature_b).mean()))

def gates():
    A=XOR_X[:,0].astype(int);B=XOR_X[:,1].astype(int)
    not_a=1-A;not_b=1-B
    upper=1-not_a*B;lower=1-A*not_b;out=1-upper*lower
    hard_hidden=np.column_stack([(A+B>=.5).astype(int),(A+B>=1.5).astype(int)])
    hard_out=(hard_hidden[:,0]-2*hard_hidden[:,1]-.5>=0).astype(int)
    W1=np.array([[20.,20.],[20.,20.]]);b1=np.array([-10.,-30.])
    w2=np.array([20.,-40.]);b2=-10.
    a=sigmoid(XOR_X@W1.T+b1);p=sigmoid(a@w2+b2)
    return dict(inputs=XOR_X,targets=XOR_Y,not_a=not_a,not_b=not_b,
                nand_upper=upper,nand_lower=lower,nand_output=out,
                hard_hidden=hard_hidden,hard_output=hard_out,
                W1=W1,b1=b1,w2=w2,b2=b2,soft_hidden=a,soft_probabilities=p)

def matrix_example():
    x=np.array([.6,-.4]);W1=np.array([[1.,2.],[-1.,.5],[.25,-.75]])
    b1=np.array([.1,-.2,.3]);W2=np.array([[.5,-.4,1.2],[-.3,.8,-.7]])
    b2=np.array([-.1,.2]);z1=W1@x+b1;a1=sigmoid(z1);z2=W2@a1+b2
    Weff=W2@W1;beff=W2@b1+b2
    linear_two=W2@(W1@x+b1)+b2;linear_one=Weff@x+beff
    return dict(x=x,W1=W1,b1=b1,W2=W2,b2=b2,z1=z1,a1=a1,z2=z2,
                sigmoid_outputs=sigmoid(z2),sigmoid_sum=float(sigmoid(z2).sum()),
                softmax_outputs=softmax(z2),effective_W=Weff,effective_b=beff,
                affine_two=linear_two,affine_one=linear_one,
                affine_max_difference=float(np.abs(linear_two-linear_one).max()),
                parameter_count=int(W1.size+b1.size+W2.size+b2.size))

def loss_examples():
    z=np.linspace(-8,8,129);y01=np.array([0.,1.])
    rows=[]
    for y in y01:
        p=sigmoid(z)
        probability=-(y*np.log(p)+(1-y)*np.log1p(-p))
        logits=np.logaddexp(0.,z)-y*z
        margin=np.logaddexp(0.,-(2*y-1)*z)
        rows.append(dict(target=y,probability_vs_logits_max=float(np.max(np.abs(probability-logits))),
                         logits_vs_margin_max=float(np.max(np.abs(logits-margin)))))
    ps=np.array([.1,.5,.9,.99])
    return dict(probabilities=ps,positive_loss=-np.log(ps),negative_loss=-np.log1p(-ps),
                equivalence=rows,margin_labels=[-1,1],bce_labels=[0,1],
                multiclass_target=[0,1,0],multiclass_probabilities=[.1,.7,.2],
                multiclass_loss=float(-np.log(.7)))

def xor_init(seed=3,zero=False):
    rng=np.random.default_rng(seed)
    return {"W1":np.zeros((2,2))if zero else rng.normal(0,1,(2,2)),
            "b1":np.zeros(2),
            "w2":np.zeros(2)if zero else rng.normal(0,1,2),
            "b2":np.zeros(1)}

def xor_forward(params,X=XOR_X):
    a=sigmoid(X@params["W1"].T+params["b1"])
    z=a@params["w2"]+params["b2"][0]
    return a,z,sigmoid(z)

def xor_loss_grad(params,X=XOR_X,y=XOR_Y):
    a,z,p=xor_forward(params,X)
    loss=float(np.mean(np.logaddexp(0.,z)-y*z))
    dz=(p-y)/len(X)
    dh=(dz[:,None]*params["w2"][None,:])*a*(1-a)
    grad={"W1":dh.T@X,"b1":dh.sum(axis=0),"w2":a.T@dz,"b2":np.array([dz.sum()])}
    return loss,grad

def xor_gradient_example():
    p=xor_init(3);loss,g=xor_loss_grad(p);rows=[];eps=1e-6
    for key in p:
        for idx in np.ndindex(p[key].shape):
            before=p[key][idx]
            p[key][idx]=before+eps;hi=xor_loss_grad(p)[0]
            p[key][idx]=before-eps;lo=xor_loss_grad(p)[0]
            p[key][idx]=before
            numeric=(hi-lo)/(2*eps)
            rows.append(dict(parameter=key,index=list(idx),analytic=float(g[key][idx]),finite_difference=float(numeric),error=float(abs(g[key][idx]-numeric))))
    return dict(seed=3,loss=loss,parameters=p,gradient=g,checks=rows,
                maximum_error=max(r["error"]for r in rows))

def train_xor(seed=3,zero=False,steps=2000,lr=.05):
    p=xor_init(seed,zero);initial={k:v.copy()for k,v in p.items()}
    m={k:np.zeros_like(v)for k,v in p.items()};v={k:np.zeros_like(w)for k,w in p.items()}
    trace=[];started=time.perf_counter()
    for step in range(steps+1):
        loss,g=xor_loss_grad(p)
        if step in [0,1,2,5,10]or step%25==0:
            a,z,prob=xor_forward(p)
            trace.append(dict(step=step,loss=loss,probabilities=prob.copy(),
                              accuracy=float(((prob>=.5)==XOR_Y).mean()),
                              hidden_weight_row_difference=float(np.max(np.abs(p["W1"][0]-p["W1"][1]))),
                              hidden_bias_difference=float(abs(p["b1"][0]-p["b1"][1]))))
        if step==steps:break
        t=step+1
        for k in p:
            m[k]=.9*m[k]+.1*g[k];v[k]=.999*v[k]+.001*g[k]**2
            p[k]-=lr*(m[k]/(1-.9**t))/(np.sqrt(v[k]/(1-.999**t))+1e-8)
    a,z,prob=xor_forward(p)
    return dict(seed=seed,zero_initialization=zero,initial=initial,final=p,updates=steps,
                optimizer="Adam",learning_rate=lr,batch_size=4,parameters=9,
                initial_biases_zero=True,training_seconds=time.perf_counter()-started,
                loss=loss,probabilities=prob,accuracy=float(((prob>=.5)==XOR_Y).mean()),trace=trace)

def gradient_descent():
    one=[]
    for eta in [.05,.5,.9,1.,1.05]:
        theta=-2.;trace=[]
        for i in range(25):
            trace.append([i,theta,(theta-3)**2])
            if i<24:theta-=eta*2*(theta-3)
        one.append(dict(learning_rate=eta,distance_multiplier=1-2*eta,updates=24,trace=trace))
    two=[]
    for eta in [.04,.09,.11]:
        t=np.array([3.,1.]);trace=[]
        for i in range(41):
            trace.append([i,*t,.5*t[0]**2+10*t[1]**2])
            if i<40:t-=eta*np.array([t[0],20*t[1]])
        two.append(dict(learning_rate=eta,updates=40,trace=trace))
    nonconvex=[]
    for initial in [-1.6,0.,1.6]:
        t=initial;trace=[]
        for i in range(201):
            trace.append([i,t,.25*t**4-.5*t**2+.15*t])
            if i<200:t-=.05*(t**3-t+.15)
        nonconvex.append(dict(initial=initial,learning_rate=.05,updates=200,trace=trace))
    stationary=np.sort(np.roots([1,0,-1,.15]))
    return dict(one_dimension=one,two_dimension=two,nonconvex=nonconvex,
                nonconvex_stationary=[dict(theta=float(t),cost=float(.25*t**4-.5*t**2+.15*t),curvature=float(3*t*t-1))for t in stationary])

def batch_example():
    rng=np.random.default_rng(42);X=rng.normal(size=(8,2))
    y=np.array([0.,1.,1.,0.,1.,0.,1.,0.]);theta=np.array([.4,-.7,-.2])
    p=sigmoid(X@theta[:2]+theta[2]);per=(p-y)[:,None]*np.column_stack([X,np.ones(len(X))])
    full=per.mean(axis=0);rows=[]
    for B in [1,2,4,8]:
        gs=np.array([per[list(c)].mean(axis=0)for c in combinations(range(8),B)])
        rows.append(dict(batch_size=B,subsets=len(gs),mean_gradient=gs.mean(axis=0),
                         maximum_mean_error=float(np.abs(gs.mean(axis=0)-full).max()),
                         variance_by_parameter=gs.var(axis=0),mean_squared_gradient_error=float(np.mean(np.sum((gs-full)**2,axis=1)))))
    chosen=per[:4];eta=.1
    update_mean=theta-eta*chosen.mean(axis=0)
    update_sum=theta-(eta/4)*chosen.sum(axis=0)
    return dict(X=X,y=y,theta=theta,probabilities=p,per_example_gradient=per,
                full_mean_gradient=full,uniform_subsets=rows,
                chosen_indices=[0,1,2,3],chosen_sum_gradient=chosen.sum(axis=0),
                chosen_mean_gradient=chosen.mean(axis=0),mean_learning_rate=eta,
                sum_learning_rate=eta/4,parameters_after_mean=update_mean,
                parameters_after_sum=update_sum,equivalent_update_difference=float(np.abs(update_mean-update_sum).max()),
                epoch_examples=20,epoch_update_counts=[dict(batch_size=B,updates=20//B)for B in [1,4,5,20]])

def matrix_benchmark():
    rng=np.random.default_rng(17);W=rng.normal(size=(256,128));X=rng.normal(size=(128,64))
    def columns():return np.column_stack([W@X[:,i]for i in range(X.shape[1])])
    def batch():return W@X
    a=columns();b=batch()
    timings={}
    for label,fn in [("64_matrix_vector_calls",columns),("one_matrix_matrix_call",batch)]:
        for _ in range(3):fn()
        times=[]
        for _ in range(15):
            t=time.perf_counter();fn();times.append(time.perf_counter()-t)
        timings[label]=dict(median_seconds=float(np.median(times)),measurements=times)
    return dict(W_shape=list(W.shape),X_shape=list(X.shape),dtype="float64",
                max_abs_difference=float(np.abs(a-b).max()),timings=timings,
                numpy_version=np.__version__,system=platform.system(),processor=platform.processor(),
                logical_processors=os.cpu_count(),openblas_threads_env=os.environ.get("OPENBLAS_NUM_THREADS"))

def overfit_example():
    rng=np.random.default_rng(7)
    truth=lambda x:x*x-.2*x+.1
    xt=np.linspace(-1,1,16);yt=truth(xt)+rng.normal(0,.2,len(xt))
    xv=rng.uniform(-1,1,160);yv=truth(xv)+rng.normal(0,.2,len(xv))
    grid=np.linspace(-1,1,401);rows=[]
    for degree in [1,2,10]:
        coef=np.polynomial.polynomial.polyfit(xt,yt,degree)
        pred=lambda x:np.polynomial.polynomial.polyval(x,coef)
        rows.append(dict(degree=degree,coefficients=coef,training_mse=float(np.mean((pred(xt)-yt)**2)),
                         validation_mse=float(np.mean((pred(xv)-yv)**2)),
                         noiseless_curve_mse=float(np.mean((pred(grid)-truth(grid))**2)),
                         grid_prediction=pred(grid)))
    return dict(seed=7,noise_sd=.2,training_x=xt,training_y=yt,
                validation_x=xv,validation_y=yv,grid=grid,truth=truth(grid),
                models=rows,selected_degree=min(rows,key=lambda d:d["validation_mse"])["degree"])

def run_all():
    OUT.mkdir(exist_ok=True)
    result=dict(single_neuron=single_neuron(),bias=bias_example(),gates=gates(),
                matrix=matrix_example(),losses=loss_examples(),xor_gradient=xor_gradient_example(),
                xor_training=[train_xor(s)for s in [3,7,19]]+[train_xor(3,zero=True)],
                descent=gradient_descent(),batch=batch_example(),benchmark=matrix_benchmark(),overfit=overfit_example())
    p=OUT/"results.json";p.write_text(json.dumps(plain(result),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"path":str(p),"single_gradient_error":result["single_neuron"]["finite_difference_max_error"],
          "xor_gradient_error":result["xor_gradient"]["maximum_error"],
          "xor":[{"seed":r["seed"],"zero":r["zero_initialization"],"loss":r["loss"],"accuracy":r["accuracy"],"updates":r["updates"]}for r in result["xor_training"]],
          "selected_polynomial_degree":result["overfit"]["selected_degree"]},ensure_ascii=False))
    return result

if __name__=="__main__":run_all()

