"""Small, executable versions of the mechanisms in the 2017 hyperparameter lecture."""
from pathlib import Path
import json, math
import numpy as np
from scipy.special import ndtr

def probability_demo(n=1000, ks=(10,100), confidence=.9):
    rows=[]
    for k in ks:
        threshold=math.log1p(-confidence)/math.log1p(-k/n)
        trials=math.floor(threshold)+1
        rows.append({"N":n,"K":k,"strict_confidence":confidence,"real_threshold":threshold,
                     "minimum_trials":trials,"previous_success":-math.expm1((trials-1)*math.log1p(-k/n)),
                     "success":-math.expm1(trials*math.log1p(-k/n)),
                     "expected_trials_to_first_success":n/k})
    return rows

def grid_random(seed=20171122, side=5):
    axis=np.linspace(.1,.9,side)
    grid=np.array(np.meshgrid(axis,axis)).reshape(2,-1).T
    random=np.random.default_rng(seed).uniform(0,1,size=(side*side,2))
    def describe(points):
        losses=(points[:,0]-.73)**2
        best=int(losses.argmin())
        return {"points":points.tolist(),"losses":losses.tolist(),
                "distinct_sensitive_values":int(len(np.unique(points[:,0]))),
                "best_index":best,"best_point":points[best].tolist(),"best_loss":float(losses[best])}
    # Only the first coordinate affects this explicitly synthetic objective.
    return {"seed":seed,"objective":"(x-.73)^2; y has no effect","budget":side*side,
            "grid":describe(grid),"random":describe(random)}

def black_box(x):
    x=np.asarray(x)
    return .8*np.sin(6*np.pi*x)+.3*np.cos(11*np.pi*x)+1.5*x

def kernel(a,b,length=.16,amplitude=1.5):
    a=np.asarray(a).reshape(-1,1);b=np.asarray(b).reshape(1,-1)
    return amplitude**2*np.exp(-.5*((a-b)/length)**2)

def gp_posterior(observed_x,observed_y,query,length=.16,amplitude=1.5,noise_variance=1e-6):
    observed_x=np.asarray(observed_x);observed_y=np.asarray(observed_y);query=np.asarray(query)
    covariance=kernel(observed_x,observed_x,length,amplitude)+noise_variance*np.eye(len(observed_x))
    cross=kernel(observed_x,query,length,amplitude)
    chol=np.linalg.cholesky(covariance)
    alpha=np.linalg.solve(chol.T,np.linalg.solve(chol,observed_y))
    mean=cross.T@alpha
    projection=np.linalg.solve(chol,cross)
    variance=np.maximum(amplitude**2-(projection**2).sum(axis=0),0)
    return mean,np.sqrt(variance)

def expected_improvement(mean,sd,best,xi=.01):
    improvement=np.asarray(mean)-best-xi
    z=np.divide(improvement,sd,out=np.zeros_like(improvement),where=sd>0)
    ei=improvement*ndtr(z)+sd*np.exp(-.5*z*z)/np.sqrt(2*np.pi)
    return np.where(sd>0,ei,np.maximum(improvement,0))

def bo_run(steps=6,xi=.01,length=.16):
    grid=np.linspace(0,1,201)
    xs=[.1,.8];ys=black_box(xs).tolist();trace=[]
    for step in range(steps):
        mean,sd=gp_posterior(xs,ys,grid,length=length)
        acquisition=expected_improvement(mean,sd,max(ys),xi)
        # Each grid location is measured once; this teaching function is deterministic.
        eligible=acquisition.copy()
        for x in xs:eligible[np.isclose(grid,x,atol=1e-12,rtol=0)]=-np.inf
        ix=int(eligible.argmax());x=float(grid[ix]);y=float(black_box(x))
        trace.append({"step":step+1,"observed_x":xs.copy(),"observed_y":ys.copy(),
                      "posterior_mean":mean.tolist(),"posterior_sd":sd.tolist(),"ei":acquisition.tolist(),
                      "chosen_x":x,"chosen_ei":float(acquisition[ix]),"observed_new_y":y,
                      "best_before":max(ys),"best_after":max(max(ys),y)})
        xs.append(x);ys.append(y)
    truth=black_box(grid);best=int(np.argmax(ys));oracle=int(truth.argmax())
    return {"scope":"Explicit synthetic function for following the actual GP+EI update loop.",
            "function":".8sin(6pi*x)+.3cos(11pi*x)+1.5x","zero_prior_mean":True,
            "kernel":{"length":length,"amplitude":1.5,"observation_noise_variance":1e-6},
            "xi":xi,"grid":grid.tolist(),"truth_for_plot_only":truth.tolist(),"trace":trace,
            "all_x":xs,"all_y":ys,"best_observed":{"x":xs[best],"y":ys[best]},
            "grid_oracle_for_plot_only":{"x":float(grid[oracle]),"y":float(truth[oracle])}}

def powersign_sequence(gradients=(.7,.5,-.2,-.4,.3,0),beta=.9,lr=.1):
    momentum=0.;theta=1.;rows=[]
    for t,g in enumerate(gradients,1):
        previous=momentum;momentum=beta*momentum+(1-beta)*g
        sign_product=float(np.sign(g)*np.sign(momentum));multiplier=math.exp(sign_product)
        direction=multiplier*g;old_theta=theta;theta-=lr*direction
        rows.append({"step":t,"gradient":g,"momentum_before":previous,"momentum_after":momentum,
                     "sign_product":sign_product,"multiplier":multiplier,"direction":direction,
                     "theta_before":old_theta,"theta_after":theta})
    return {"beta":beta,"learning_rate":lr,"initial_theta":1.,"rows":rows}

def rosenbrock_value(z):
    x,y=z
    return (1-x)**2+100*(y-x*x)**2

def rosenbrock_gradient(z):
    x,y=z
    return np.array([2*(x-1)-400*x*(y-x*x),200*(y-x*x)],dtype=np.float64)

def optimize_rosenbrock(method,lr,steps=4000,eps=1e-8):
    z=np.array([-1.2,1.],dtype=np.float64);m=np.zeros(2);v=np.zeros(2)
    trajectory=[z.copy()];losses=[float(rosenbrock_value(z))];diverged_at=None
    with np.errstate(over="ignore",invalid="ignore",divide="ignore"):
        for t in range(1,steps+1):
            g=rosenbrock_gradient(z)
            if method=="SGD":direction=g
            elif method=="Momentum":
                m=.9*m+g;direction=m
            elif method=="RMSProp":
                v=.9*v+.1*g*g;direction=g/(np.sqrt(v)+eps)
            elif method=="Adam":
                m=.9*m+.1*g;v=.999*v+.001*g*g
                direction=(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+eps)
            elif method=="PowerSign":
                m=.9*m+.1*g;direction=np.exp(np.sign(g)*np.sign(m))*g
            else:raise ValueError(method)
            candidate=z-lr*direction;value=float(rosenbrock_value(candidate))
            if not np.isfinite(candidate).all() or not np.isfinite(value):
                diverged_at=t;break
            z=candidate;trajectory.append(z.copy());losses.append(value)
    record={"method":method,"learning_rate":float(lr),"epsilon":float(eps),"requested_steps":steps,
            "completed_finite_steps":len(losses)-1,"diverged_at":diverged_at,
            "final":z.tolist(),"final_loss":losses[-1],"lowest_observed_loss":min(losses)}
    return record,np.array(trajectory),np.array(losses)

def rosenbrock_sweep(output,steps=4000):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    methods=["SGD","Momentum","RMSProp","Adam","PowerSign"]
    learning_rates=[1e-4,1e-3,1e-2,1e-1]
    rows=[];arrays={};chosen={}
    for method in methods:
        epsilons=[10.**(-i) for i in range(3,9)] if method=="Adam" else [1e-8]
        candidates=[]
        for li,lr in enumerate(learning_rates):
            for ei,eps in enumerate(epsilons):
                row,path,losses=optimize_rosenbrock(method,lr,steps,eps)
                key=f"{method}_lr{li}_eps{ei}";row["trace_key"]=key
                arrays[key+"_xy"]=path;arrays[key+"_loss"]=losses;rows.append(row)
                if row["diverged_at"] is None:candidates.append(row)
        chosen[method]=min(candidates,key=lambda x:x["final_loss"])["trace_key"]
    np.savez_compressed(output/"rosenbrock-traces.npz",**arrays)
    return {"initial":[-1.2,1.],"optimum":[1.,1.],"steps":steps,"learning_rates":learning_rates,
            "selection":f"Smallest final objective among finite full{steps}step runs;divergent runs retained.",
            "momentum_beta":.9,"rmsprop_alpha":.9,"adam_betas":[.9,.999],
            "powersign_beta":.9,"adam_epsilon_candidates":[10.**(-i) for i in range(3,9)],
            "all_runs":rows,"selected":chosen}

def run_mechanics(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    result={"probability":probability_demo(),"grid_random":grid_random(),"bayesian":bo_run(),
            "powersign":powersign_sequence(),"rosenbrock":rosenbrock_sweep(output)}
    (output/"mechanics.json").write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    return result
