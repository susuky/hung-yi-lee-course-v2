from example_tools import *
def g16(a):
    rows=[]
    for eta in a['learning_rates']:
        x=a['initial'];states=[]
        for t in range(a['steps']+1):
            grad=a['curvature']*(x-a['minimum']);loss=.5*a['curvature']*(x-a['minimum'])**2
            states.append(dict(step=t,x=x,loss=loss,gradient=grad,update=-eta*grad));x-=eta*grad
        rows.append(dict(learning_rate=eta,error_multiplier=1-eta*a['curvature'],states=states))
    return dict(stability_interval=[0,2/a['curvature']],runs=rows)
def adagrad_history(grads,eta,epsilon=0):
    S=0.;w=0.;rows=[]
    for t,g in enumerate(grads):
        S+=g*g;rms=math.sqrt(S/(t+1));decay=eta/math.sqrt(t+1)
        delta=-eta*g/(math.sqrt(S)+epsilon) if S>0 else 0.
        rows.append(dict(t=t,gradient=g,sum_squares=S,rms=rms,time_decayed_rate=decay,decay_over_rms=(decay/rms if rms else None),effective_rate=(eta/(math.sqrt(S)+epsilon) if S>0 else None),before=w,update=delta,after=w+delta))
        w+=delta
    return rows
def g17(a):
    return dict(no_epsilon=adagrad_history(a['gradients'],a['learning_rate']),with_epsilon=adagrad_history(a['gradients'],a['learning_rate'],a['epsilon']))
def g18(a):
    rows=[dict(name=n,trace=adagrad_history(g,a['learning_rate'])) for n,g in zip(a['names'],a['histories'])]
    return dict(histories=rows,last_update_ratio=rows[0]['trace'][-1]['update']/rows[1]['trace'][-1]['update'])
def g19(a):
    X=arr(a['X']);y=(arr(a['labels_pm'])+1)/2;w=arr(a['initial']);s=np.zeros_like(w);rows=[]
    for t,(x,yi) in enumerate(zip(X,y),1):
        xx=np.r_[x,1.];before=w.copy();score=float(w@xx);p=float(sigmoid(score));raw=(p-yi)*xx;reg=a['l2']*w;reg[-1]=0
        grad=raw+reg;s+=grad*grad;update=-a['learning_rate']*grad/(np.sqrt(s)+a['epsilon']);w+=update
        rows.append(dict(step=t,x=xx,label=yi,before=before,score=score,probability=p,cross_entropy=float(np.logaddexp(0,score)-yi*score),raw_gradient=raw,regularizer_gradient=reg,gradient=grad,sum_squares=s.copy(),effective_rates=a['learning_rate']/(np.sqrt(s)+a['epsilon']),update=update,after=w.copy()))
    return dict(steps=rows,final=w)
def g20(a):
    sequence=[0]*a['warmup']+list(a['rare_order'])*a['repeats'];runs=[]
    for mode in ['time_decay','adagrad']:
        w=np.zeros(a['dimension']);s=np.zeros_like(w);rows=[]
        for t,i in enumerate(sequence,1):
            x=np.eye(a['dimension'])[i];margin=float(w@x);loss=max(0.,1-margin);g=-x if margin<1 else np.zeros_like(x);s+=g*g;before=w.copy()
            if mode=='time_decay':delta=-a['learning_rate']/math.sqrt(t)*g
            else:
                delta=np.zeros_like(g);nz=s>0;delta[nz]=-a['adagrad_rate']*g[nz]/np.sqrt(s[nz])
            proposal=w+delta;w=np.clip(proposal,-1,1)
            rows.append(dict(t=t,coordinate=i,x=x,label=1,before=before,margin=margin,hinge=loss,gradient=g,sum_squares=s.copy(),proposal=proposal,after=w.copy()))
        runs.append(dict(method=mode,states=rows,total_hinge=sum(r['hinge'] for r in rows),positive_loss_rounds=sum(r['hinge']>0 for r in rows),final=w))
    return dict(comparator=np.ones(a['dimension']),comparator_total_loss=0.,runs=runs)
def project_box(y,A,low,high):
    candidates=[];d=len(y)
    for status in itertools.product((-1,0,1),repeat=d):
        status=np.asarray(status);free=np.flatnonzero(status==0);bound=np.flatnonzero(status!=0);x=y.copy()
        x[bound]=np.where(status[bound]<0,low[bound],high[bound])
        if len(free):
            x[free]=y[free]-np.linalg.solve(A[np.ix_(free,free)],A[np.ix_(free,bound)]@(x[bound]-y[bound]))
        if np.all(x>=low-1e-12) and np.all(x<=high+1e-12):
            x=np.maximum(low,np.minimum(high,x));delta=x-y;candidates.append(dict(status=status,x=x,distance=float(delta@A@delta)))
    return min(candidates,key=lambda r:r['distance'])['x'],candidates
def g21(a):
    A=arr(a['A']);ai=np.linalg.inv(A);w=arr(a['initial']);star=arr(a['comparator']);low=arr(a['lower']);hi=arr(a['upper']);eta=a['learning_rate'];rows=[];initial=w.copy();gsum=0
    for t,g in enumerate(arr(a['gradients']),1):
        before=w.copy();proposal=w-eta*ai@g;w,cands=project_box(proposal,A,low,hi);e=before-star;new=w-star
        gsum+=g@ai@g
        rows.append(dict(t=t,before=before,gradient=g,proposal=proposal,projection_candidates=cands,after=w.copy(),loss_difference=g@e,distance_before=e@A@e,distance_after=new@A@new,projection_bound=e@A@e-2*eta*g@e+eta**2*(g@ai@g)))
    R=sum(r['loss_difference'] for r in rows);e=initial-star;term1=e@A@e/(2*eta);term2=eta*gsum/2
    return dict(inverse_A=ai,states=rows,regret=R,bound_initial=term1,bound_gradient=term2,bound=term1+term2,final=w)
def root_psd(G):
    val,U=np.linalg.eigh(G);return (U*np.sqrt(np.maximum(0,val)))@U.T
def g22(a):
    grads=arr(a['gradients']);G=grads.T@grads;R=root_psd(G);D=np.diag(np.sqrt(np.diag(G)));A=a['trace_budget']*R/np.trace(R)
    v=arr(a['counterexample']);Gc=np.outer(v,v);Rc=root_psd(Gc)
    return dict(G=G,sqrt_G=R,sqrt_diagonal_G=D,diagonal_sqrt_G=np.diag(np.diag(R)),full_inverse_sqrt=np.linalg.inv(R),diagonal_inverse=np.linalg.inv(D),last_gradient=grads[-1],full_update=-np.linalg.solve(R,grads[-1]),diagonal_update=-np.linalg.solve(D,grads[-1]),optimal_A=A,trace_A=np.trace(A),objective=np.trace(np.linalg.solve(A,G)),closed_form_objective=np.trace(R)**2/a['trace_budget'],counterexample=dict(g=v,G=Gc,sqrt_G=Rc,diagonal_sqrt_G=np.diag(np.diag(Rc)),sqrt_diagonal_G=np.diag(np.sqrt(np.diag(Gc)))))
def g23(a):
    rows=[]
    for alpha in a['alphas']:
        for d in a['dimensions']:
            pi=np.minimum(1,a['constant']*np.arange(1,d+1,dtype=float)**(-alpha))
            coordinate_norm_bound=np.sqrt(a['T']*pi)
            # Both displayed bounds use the corresponding Euclidean/infinity box diameters.
            ad=math.sqrt(2)*2*coordinate_norm_bound.sum()
            gd=math.sqrt(2)*(2*math.sqrt(d))*math.sqrt(a['T']*pi.sum())
            rows.append(dict(alpha=alpha,dimension=d,probabilities=pi,coordinate_expected_norm_upper_bounds=coordinate_norm_bound,sum_sqrt_probabilities=np.sqrt(pi).sum(),adagrad_expected_regret_upper_bound=ad,ogd_expected_regret_upper_bound=gd,ratio=ad/gd))
    return rows
def g24(a):
    rows=[]
    for c in a['quadratics']:
        aa=c['a'];b=c['b'];cc=c['c'];xx=arr(c['positions']);g=2*aa*xx+b;opt=-b/(2*aa)
        rows.append(dict(coefficients=c,minimum=opt,hessian=2*aa,gradients=g,distances=abs(xx-opt),gradient_over_hessian=abs(g)/(2*aa),rms_gradient=math.sqrt(np.mean(g*g)),rms_distance=math.sqrt(np.mean((xx-opt)**2))))
    t=math.radians(a['angle_degrees']);R=arr([[math.cos(t),-math.sin(t)],[math.sin(t),math.cos(t)]]);H=R@np.diag(a['eigenvalues'])@R.T;x=arr(a['x']);g=H@x;new=x-np.linalg.solve(H,g)
    return dict(one_dimensional=rows,rotation=R,H=H,x=x,gradient=g,loss=.5*x@H@x,newton_update=-np.linalg.solve(H,g),newton_point=new,steepest_update=-a['learning_rate']*g,diagonal_curvature_update=-g/np.diag(H))
def quad(H,x):return .5*x@H@x,H@x
def g25(a):
    H=arr(a['H']);runs=[]
    for method in ['sgd','momentum','nag']:
        x=arr(a['initial']);v=arr(a['initial_velocity']);rows=[];grad_history=[]
        for t in range(a['steps']):
            old=x.copy();vb=v.copy();look=x+a['momentum']*v if method=='nag' else x.copy();loss,g=quad(H,look)
            if method=='sgd':v=-a['learning_rate']*g
            else:v=a['momentum']*v-a['learning_rate']*g
            x=x+v;grad_history.append(g.copy())
            contributions=[-a['learning_rate']*a['momentum']**(t-j)*gg for j,gg in enumerate(grad_history)] if method!='sgd' else [-a['learning_rate']*g]
            initial_term=a['momentum']**(t+1)*arr(a['initial_velocity']) if method!='sgd' else np.zeros_like(v)
            rows.append(dict(step=t+1,before=old,velocity_before=vb,gradient_point=look,gradient=g,velocity_after=v.copy(),after=x.copy(),loss_before=quad(H,old)[0],loss_after=quad(H,x)[0],gradient_contributions=contributions,initial_velocity_contribution=initial_term,unrolled_velocity=initial_term+np.sum(contributions,axis=0)))
        runs.append(dict(method=method,states=rows))
    return runs
def saddle(x):return .25*x[0]**4-.5*x[0]**2+.5*x[1]**2,arr([x[0]**3-x[0],x[1]])
def g26(a):
    runs=[]
    for cfg in a['runs']:
        x=arr(cfg['initial']);v=arr(cfg['velocity']);states=[]
        for t in range(a['steps']+1):
            loss,g=saddle(x);states.append(dict(step=t,point=x.copy(),loss=loss,gradient=g,velocity=v.copy(),hessian=np.diag([3*x[0]**2-1,1.])))
            v=cfg['momentum']*v-a['learning_rate']*g;x=x+v
        runs.append(dict(name=cfg['name'],states=states))
    xx=arr(a['inflection_x'])
    return dict(saddle_runs=runs,stationary_inflection=dict(x=xx,f=xx**3,gradient=3*xx**2,second_derivative=6*xx))
def beale(x):
    u,v=x;k=np.arange(1,4);c=arr([1.5,2.25,2.625]);r=c-u+u*v**k
    J=np.column_stack([-1+v**k,u*k*v**(k-1)])
    return float(r@r),2*J.T@r,r,J
def g27(a):
    runs=[]
    for cfg in a['methods']:
        x=arr(a['initial']);v=np.zeros(2);S=np.zeros(2);states=[]
        for t in range(a['steps']+1):
            f,g,r,J=beale(x);states.append(dict(step=t,point=x.copy(),loss=f,gradient=g,residuals=r,residual_jacobian=J,velocity=v.copy(),accumulator=S.copy()))
            if t==a['steps']:break
            eta=cfg['learning_rate'];method=cfg['name']
            if method=='sgd':delta=-eta*g
            elif method=='momentum':v=cfg['momentum']*v-eta*g;delta=v
            elif method=='nag':gg=beale(x+cfg['momentum']*v)[1];v=cfg['momentum']*v-eta*gg;delta=v
            elif method=='adagrad':S+=g*g;delta=-eta*g/(np.sqrt(S)+cfg['epsilon'])
            elif method=='rmsprop':S=cfg['decay']*S+(1-cfg['decay'])*g*g;delta=-eta*g/(np.sqrt(S)+cfg['epsilon'])
            else:raise ValueError(method)
            x=x+delta
        runs.append(dict(config=cfg,states=states))
    return dict(reference_point=[3.,.5],reference_loss=beale(arr([3,.5]))[0],runs=runs)
GROUPS={str(i):globals()['g'+str(i)] for i in range(16,28)}
