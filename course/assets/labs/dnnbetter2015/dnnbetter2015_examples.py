"""2015 training tips: exact displayed data and explicit teaching objectives."""
from pathlib import Path
from fractions import Fraction
from itertools import combinations, product
import json, math
import numpy as np

DEFAULT_X=np.arange(20,dtype=float)/2
DEFAULT_Y=np.array([.1,.4,.9,1.6,2.2,2.5,2.8,3.5,3.9,4.7,5.1,5.3,6.3,6.5,6.7,7.5,8.1,8.5,8.9,9.5])
DEFAULT_THETA=np.array([1.5,.5]) # order w,b
ROOT=Path(__file__).resolve().parent

def plain(a):
    if isinstance(a,np.ndarray): return a.tolist()
    if isinstance(a,np.generic): return a.item()
    if isinstance(a,dict): return {k:plain(v) for k,v in a.items()}
    if isinstance(a,(tuple,list)): return [plain(v) for v in a]
    return a

def losses(theta,x,y):
    residual=np.asarray(x)*theta[0]+theta[1]-np.asarray(y)
    return {'residual':residual,'mae':np.abs(residual).mean(),'mse':np.mean(residual**2)}

def gradients(theta,x,y):
    x=np.asarray(x);residual=x*theta[0]+theta[1]-np.asarray(y)
    return 2*residual[:,None]*np.stack([x,np.ones(len(x))],axis=1)

def fit_original(x=DEFAULT_X,y=DEFAULT_Y):
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    xf=list(map(lambda a:Fraction(str(a)),x));yf=list(map(lambda a:Fraction(str(a)),y))
    n=Fraction(len(xf));sx=sum(xf);sy=sum(yf);sxx=sum(t*t for t in xf);sxy=sum(a*b for a,b in zip(xf,yf))
    w=(n*sxy-sx*sy)/(n*sxx-sx*sx);b=(sy-w*sx)/n
    candidates=[]
    for i,j in combinations(range(len(x)),2):
        if xf[i]==xf[j]: continue
        a=(yf[j]-yf[i])/(xf[j]-xf[i]);c=yf[i]-a*xf[i]
        cost=sum(abs(a*u+c-v) for u,v in zip(xf,yf))/n
        candidates.append({'i':i,'j':j,'w':str(a),'b':str(c),'mae_fraction':str(cost),'mae':float(cost)})
    best=min(Fraction(t['mae_fraction']) for t in candidates)
    vertices=sorted(set((Fraction(t['w']),Fraction(t['b'])) for t in candidates if Fraction(t['mae_fraction'])==best))
    H=2*np.array([[np.mean(x*x),np.mean(x)],[np.mean(x),1.]])
    eig=np.linalg.eigvalsh(H)
    mse_theta=np.array([float(w),float(b)])
    # Sign zero is one admissible scalar subgradient, not necessarily an optimal sum.
    theta=np.array([1.,0.])
    aw,ab=vertices[0]
    rr=[aw*u+ab-v for u,v in zip(xf,yf)]
    zeros=[i for i,r in enumerate(rr) if r==0]
    sg=[Fraction(1) if r>0 else Fraction(-1) if r<0 else Fraction(0) for r in rr]
    t0=-sum(u*v for u,v in zip(xf,sg));t1=-sum(sg)
    aa=sum(xf[i]**2 for i in zeros);bb=sum(xf[i] for i in zeros);cc=Fraction(len(zeros))
    l0=(cc*t0-bb*t1)/(aa*cc-bb*bb);l1=(aa*t1-bb*t0)/(aa*cc-bb*bb)
    free=[l0*xf[i]+l1 for i in zeros]
    if any(abs(a)>1 for a in free):
        found=False
        for i,j in combinations(zeros,2):
            if xf[i]==xf[j]:continue
            rest=[k for k in zeros if k not in [i,j]]
            for signs in product([-1,1],repeat=len(rest)):
                q0=t0-sum(xf[k]*v for k,v in zip(rest,signs));q1=t1-sum(signs)
                ai=(q0-xf[j]*q1)/(xf[i]-xf[j]);aj=q1-ai
                if max(abs(ai),abs(aj))<=1:
                    d=dict(zip(rest,signs));d.update({i:ai,j:aj});free=[Fraction(d[k]) for k in zeros];found=True;break
            if found:break
        if not found:raise RuntimeError('No LAD subgradient certificate')
    for i,v in zip(zeros,free):sg[i]=v
    certificate={'theta_fraction':[str(aw),str(ab)],'zero_residual_indices':zeros,
        'subgradient_fraction':[str(v) for v in sg],
        'gradient_w_fraction':str(sum(u*v for u,v in zip(xf,sg))/n),
        'gradient_b_fraction':str(sum(sg)/n),
        'zero_residual_subgradient_max_abs':float(max(abs(v) for v in free))}
    return plain({'x':x,'y':y,'parameter_order':['w','b'],'fraction_moments':{'n':str(n),'sum_x':str(sx),'sum_y':str(sy),'sum_x2':str(sxx),'sum_xy':str(sxy)},
        'reference':{'theta':theta,**losses(theta,x,y)},'mse_optimum':{'theta':mse_theta,'fractions':[str(w),str(b)],**losses(mse_theta,x,y)},
        'lad_subgradient_certificate':certificate,'mae_min':float(best),'mae_min_fraction':str(best),'mae_min_vertices':[[float(a),float(c)] for a,c in vertices],
        'mae_min_vertices_fraction':[[str(a),str(c)] for a,c in vertices],'lad_pair_candidates':candidates,
        'hessian_mse':H,'hessian_eigenvalues':eig,'mse_constant_step_upper_bound':2/eig[-1]})

def gd(theta=DEFAULT_THETA,eta=.01,steps=3000,x=DEFAULT_X,y=DEFAULT_Y,objective='mse'):
    theta=np.asarray(theta,dtype=float).copy();x=np.asarray(x);y=np.asarray(y);trace=[]
    for t in range(steps):
        before=theta.copy();r=x*theta[0]+theta[1]-y
        if objective=='mse': g=gradients(theta,x,y).mean(axis=0)
        elif objective=='mae':g=(np.sign(r)[:,None]*np.stack([x,np.ones(len(x))],axis=1)).mean(axis=0)
        else: raise ValueError(objective)
        theta=theta-eta*g
        trace.append({'step':t+1,'before':before,'gradient':g,'eta':eta,'after':theta.copy(),'loss_before':losses(before,x,y)[objective],'loss_after':losses(theta,x,y)[objective]})
    return plain({'objective':objective,'initial':np.asarray(trace[0]['before']),'eta':eta,'steps':steps,'final':theta,'final_losses':losses(theta,x,y),'trace':trace})

def learning_rates(x=DEFAULT_X,y=DEFAULT_Y,theta=DEFAULT_THETA):
    fits=fit_original(x,y);runs={}
    for eta,steps in [(.1,40),(.01,3000),(.001,3000)]:
        runs[str(eta)]=gd(theta,eta,steps,x,y)
    nonsmooth=gd(theta,.01,3000,x,y,'mae')
    return {'cost':'mean squared error, without factor1/2','mse_optimum':fits['mse_optimum'],'hessian':fits['hessian_mse'],'eigenvalues':fits['hessian_eigenvalues'],'eta_upper_bound':fits['mse_constant_step_upper_bound'],'runs':runs,'mae_subgradient_run':nonsmooth}

def fixed_theta_sampling(theta=DEFAULT_THETA,x=DEFAULT_X,y=DEFAULT_Y):
    g=gradients(np.asarray(theta),x,y);n=len(g);mean=g.mean(axis=0);centered=g-mean;cov=centered.T@centered/n
    bs=sorted(set([1,min(2,n),min(4,n),n]));batches=[]
    for b in bs:
        factor=(n-b)/(b*(n-1)) if n>1 else 0.
        # Enumerate small batches; full batch has one member.
        allmeans=np.array([g[list(ix)].mean(axis=0) for ix in combinations(range(n),b)])
        cc=allmeans-allmeans.mean(axis=0)
        batches.append({'batch_size':b,'subset_count':len(allmeans),'expected_gradient':allmeans.mean(axis=0),'covariance_enumerated':cc.T@cc/len(allmeans),'finite_population_factor':factor,'covariance_formula':factor*cov})
    return plain({'theta':np.asarray(theta),'all_example_gradients':g,'full_gradient':mean,'uniform_expectation':mean,'population_covariance':cov,'without_replacement_uniform_subsets':batches})

def batch_epoch(theta,order,batch_size,eta,x=DEFAULT_X,y=DEFAULT_Y,epoch=1):
    theta=np.asarray(theta,dtype=float).copy();x=np.asarray(x);y=np.asarray(y);trace=[]
    for start in range(0,len(order),batch_size):
        ix=np.array(order[start:start+batch_size],dtype=int)
        before=theta.copy();gs=gradients(theta,x[ix],y[ix]);g=gs.mean(axis=0);theta-=eta*g
        trace.append({'epoch':epoch,'batch_number':len(trace)+1,'indices':ix,'before':before,'example_gradients_at_before':gs,'gradient_mean':g,'eta':eta,'after':theta.copy(),'full_mse_after':losses(theta,x,y)['mse']})
    return theta,trace

def batch_comparison(x=DEFAULT_X,y=DEFAULT_Y,theta=DEFAULT_THETA,eta=.01,seed=2015,epochs=100):
    x=np.asarray(x);y=np.asarray(y);n=len(x);rng=np.random.default_rng(seed)
    orders=[rng.permutation(n).tolist() for _ in range(epochs)]
    methods={}
    for name,b in [('full',n),('minibatch4',min(4,n)),('sgd',1)]:
        current=np.asarray(theta,dtype=float).copy();trace=[]
        for e,order in enumerate(orders):
            current,part=batch_epoch(current,order,b,eta,x,y,e+1);trace+=part
        first=[t for t in trace if t['epoch']==1]
        methods[name]={'batch_size':b,'updates':len(trace),'processed_examples':n*epochs,'first_epoch_updates':len(first),'first_epoch_final':first[-1]['after'],'first_epoch_mse':first[-1]['full_mse_after'],'final':current,'final_mse':losses(current,x,y)['mse'],'trace':trace}
    bigtheta,bigtrace=batch_epoch(theta,orders[0],n,eta*n,x,y)
    ascending,ascendingtrace=batch_epoch(theta,list(range(n)),1,eta,x,y)
    return plain({'cost':'mean squared error','initial':np.asarray(theta),'eta':eta,'seed':seed,'epochs':epochs,'orders':orders,'methods':methods,
        'full_step_eta_times_n':{'eta':eta*n,'after':bigtheta,'trace':bigtrace},
        'ascending_sgd_first_epoch':{'order':list(range(n)),'after':ascending,'trace':ascendingtrace}})

def symmetric_net_step(W,b,v,c,x,target,eta):
    z=W@x+b;a=1/(1+np.exp(-z));prediction=v@a+c;e=prediction-target
    dv=e*a;dc=e;delta=e*v*a*(1-a);dW=np.outer(delta,x);db=delta
    return {'z':z,'a':a,'prediction':prediction,'half_sse':.5*e*e,'grad_W':dW,'grad_b':db,'grad_v':dv,'grad_c':dc,
        'new_W':W-eta*dW,'new_b':b-eta*db,'new_v':v-eta*dv,'new_c':c-eta*dc}

def symmetry(x=np.array([1.,2.]),target=1.,eta=.1,steps=10):
    configs={'all_zero':(np.zeros((2,2)),np.zeros(2),np.zeros(2),0.),
        'identical_hidden':(np.array([[.1,.2],[.1,.2]]),np.zeros(2),np.array([.3,.3]),.1),
        'different_weights_zero_bias':(np.array([[.1,.2],[-.2,.1]]),np.zeros(2),np.array([.3,.3]),.1)}
    out={}
    for name,(W,b,v,c) in configs.items():
        initial={'W':W.copy(),'b':b.copy(),'v':v.copy(),'c':c};trace=[]
        for t in range(steps):
            r=symmetric_net_step(W,b,v,c,np.asarray(x),target,eta)
            trace.append({'step':t+1,**r})
            W,b,v,c=r['new_W'],r['new_b'],r['new_v'],r['new_c']
        out[name]={'initial':initial,'trace':trace,'final_hidden_row_difference':W[0]-W[1]}
    return plain({'x':x,'target':target,'eta':eta,'steps':steps,'activation':'sigmoid hidden; linear output','cost':'half squared error','configs':out})

def initialization(fanins=(4,100,784)):
    rows=[]
    for n in fanins:
        std=1/math.sqrt(n);limit=std
        rows.append({'fan_in':n,'normal_std':std,'normal_variance':1/n,
            'uniform_lower':-limit,'uniform_upper':limit,'uniform_variance':1/(3*n),
            'sum_variance_normal':1.,'sum_variance_uniform':1/3,
            'unscaled_normal_sum_std':math.sqrt(n),'scaled_normal_sum_std':1.,
            'unscaled_normal_prob_abs_z_gt4':math.erfc(4/math.sqrt(2*n)),
            'scaled_normal_prob_abs_z_gt4':math.erfc(4/math.sqrt(2))})
    return {'assumptions':'fixed x_i=1, independent zero-mean weights; bias0. Gaussian probabilities only for normal weights.','rows':rows}

def early_stopping(validation_target=.8,best_step=80,last_step=100,training_target=1.,initial=0.):
    # Set the rate so this transparent teaching run reaches the validation target at best_step.
    ratio=(training_target-validation_target)/(training_target-initial)
    eta=1-ratio**(1/best_step);theta=float(initial);trace=[]
    for t in range(last_step+1):
        trace.append({'step':t,'theta':theta,'train_half_sse':.5*(theta-training_target)**2,'validation_half_sse':.5*(theta-validation_target)**2})
        theta-=eta*(theta-training_target)
    selected=min(trace,key=lambda r:r['validation_half_sse'])
    return plain({'model':'constant prediction theta','loss':'half squared error','initial':initial,'training_target':training_target,'validation_target':validation_target,
        'rate_chosen_to_reach_validation_at_step':best_step,'eta':eta,'last_step':last_step,'selected':selected,'last':trace[-1],'trace':trace})

def shallow_cost(t):
    t=np.asarray(t)
    return t**4/4-4*t**3/3+1.5*t*t+2.25

def shallow_gradient(t): return t*(t-1)*(t-3)

def local_minimum_noise(eta=.2,tilt=4.,recovery_steps=40):
    # C_0=C+10+tilt*t and C_1=C+10-tilt*t; their mean is C+10.
    theta=0.;noisy=[];uniforms=[.75,.75]
    for j,u in enumerate(uniforms):
        index=0 if u<.5 else 1
        g=shallow_gradient(theta)+(tilt if index==0 else -tilt)
        before=theta;theta-=eta*g
        noisy.append({'step':j+1,'uniform':u,'sample_index':index,'before':before,'gradient':g,'after':theta,'mean_cost_shifted':float(shallow_cost(theta)+10)})
    recovery=[]
    for j in range(recovery_steps):
        before=theta;g=shallow_gradient(theta);theta-=eta*g
        recovery.append({'step':j+1,'before':before,'gradient':g,'after':theta,'mean_cost_shifted':float(shallow_cost(theta)+10)})
    return {'construction':'two polynomial example losses C(t)+10±tilt*t','eta':eta,'tilt':tilt,
        'stationary_points':[{'theta':0.,'C':2.25,'second_derivative':3.},{'theta':1.,'C':float(shallow_cost(1.)),'second_derivative':-2.},{'theta':3.,'C':0.,'second_derivative':6.}],
        'full_gradient_at_zero':0.,'individual_gradients_at_zero':[tilt,-tilt],'two_negative_tilt_draws_probability':.25,
        'noisy_steps':noisy,'subsequent_full_gradient_steps':recovery,'final_theta':theta,
        'phase_description':'two specified SGD draws, then full gradient descent; not claimed as a typical random run'}

def reference_calculations():
    z=4.;a=1/(1+math.exp(-z));target=0.
    cases=[]
    for n,lam in [(1000,.1),(50000,5.)]:
        eta=.5;m=10;w=2.;mean_data_gradient=.3
        cases.append({'n_training':n,'lambda':lam,'eta':eta,'batch_size':m,'old_weight':w,'mean_data_gradient':mean_data_gradient,'l2_cost':lam*w*w/(2*n),'l2_gradient':lam*w/n,'decay_multiplier':1-eta*lam/n,'updated_weight':(1-eta*lam/n)*w-eta*mean_data_gradient})
    w=2.;v=0.;trace=[];eta=.1;mu=.9
    for t in range(5):
        old=w;g=w;oldv=v;v=mu*v-eta*g;w+=v
        trace.append({'step':t+1,'w_before':old,'gradient':g,'velocity_before':oldv,'velocity_after':v,'w_after':w,'half_sse':.5*w*w})
    return {'sigmoid_output':{'z':z,'target':target,'a':a,'sigmoid_derivative':a*(1-a),
        'half_sse':.5*(a-target)**2,'half_sse_grad_z':(a-target)*a*(1-a),
        'binary_ce':-math.log1p(-a),'binary_ce_grad_z':a-target},
        'l2_minibatch_cases':cases,
        'momentum':{'cost':'w^2/2','eta':eta,'mu':mu,'initial_weight':2.,'initial_velocity':0.,'trace':trace},
        'mnist_2013':{'correct':9979,'total':10000,'errors':21,'accuracy_percent':99.79,'error_percent':.21}}

def evaluate():
    return plain({'metadata':{'parameter_order':['w','b'],'source_pdf':'sources/pdf/dnnbetter2015.pdf','source_pages':[4,5,6,7,8,9,10,11,19,21,22],
        'data':'twenty displayed points from p4','source_cost':'mean unsquared L2; scalar MAE','learning_rate_lab_cost':'mean squared error',
        'new_examples':'symmetry, exact LAD enumeration, fixed-theta covariance, polynomial escape, 80/100 early stopping, reference arithmetic'},
        'groups':{'original_data':fit_original(),'learning_rates':learning_rates(),
            'fixed_theta_sampling':fixed_theta_sampling(),'batch_comparison':batch_comparison(),
            'symmetry':symmetry(),'initialization':initialization(),'early_stopping':early_stopping(),
            'local_minimum_noise':local_minimum_noise(),'reference_calculations':reference_calculations()}})

if __name__=='__main__':
    result=evaluate()
    (ROOT/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    g=result['groups']
    print(json.dumps({'groups':list(g),'mse_optimum':g['original_data']['mse_optimum'],
        'mae_min':g['original_data']['mae_min'],'mae_vertices':g['original_data']['mae_min_vertices'],
        'eta_bound':g['learning_rates']['eta_upper_bound'],
        'epochs':{k:{q:v[q] for q in ['updates','first_epoch_final','first_epoch_mse','final','final_mse']} for k,v in g['batch_comparison']['methods'].items()},
        'early_stopping':{'selected':g['early_stopping']['selected'],'last':g['early_stopping']['last']},
        'noise_final':g['local_minimum_noise']['final_theta']},ensure_ascii=False))
