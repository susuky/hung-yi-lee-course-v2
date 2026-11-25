"""Optimization examples for the 2015 Basic DNN lecture."""
import math, itertools
import numpy as np
from basic_examples import array, sigmoid
def quad(theta,d):
    t=array(theta);H=array(d['H']);lin=array(d['linear'])
    return float(.5*t@H@t+lin@t+d['constant']),H@t+lin,H
def regression(theta,d):
    X=np.c_[array(d['x']),np.ones(len(d['x']))];e=X@array(theta)-array(d['y']);return float(np.mean(e*e)),2*X.T@e/len(X),2*X.T@X/len(X),e
def regression_trace(d,eta,steps):
    theta=array(d['theta_start']);rows=[]
    for k in range(steps+1):
        cost,g,H,e=regression(theta,d)
        rows.append({'step':k,'theta':theta.copy(),'cost':cost,'gradient':g,'gradient_norm':float(np.linalg.norm(g))})
        if k<steps:theta=theta-eta*g
    return rows
def nn9(theta,X,y):
    W,b,v,c=theta;h=sigmoid(X@W.T+b);o=sigmoid(h@v+c);e=o-y
    up=2*e/len(y)*o*(1-o);dh=up[:,None]*v;dz=dh*h*(1-h)
    grad=[dz.T@X,dz.sum(0),h.T@up,float(up.sum())]
    return {'hidden':h,'output':o,'loss':float(np.mean(e*e)),'output_logit_gradient':up,'hidden_logit_gradient':dz,'gradients':grad}
def nn9_state(theta):return {'W':theta[0].copy(),'b':theta[1].copy(),'v':theta[2].copy(),'c':float(theta[3])}
def lecun(theta,d):
    w0,w1=array(theta);x=float(d['input']);target=float(d['target']);h=np.tanh(w0*x);yp=np.tanh(w1*h)
    hp=x*(1-h*h);hpp=-2*x*x*h*(1-h*h)
    ds=np.array([w1*hp,h]);Hs=np.array([[w1*hpp,hp],[hp,0.]])
    Jy=(1-yp*yp)*ds;Hy=(-2*yp*(1-yp*yp))*np.outer(ds,ds)+(1-yp*yp)*Hs
    GN=2*np.outer(Jy,Jy);remainder=2*(yp-target)*Hy
    return {'hidden':float(h),'output':float(yp),'loss':float((yp-target)**2),'output_jacobian':Jy,'output_hessian':Hy,'gradient':2*(yp-target)*Jy,'gauss_newton':GN,'residual_hessian_term':remainder,'hessian':GN+remainder,'hessian_eigenvalues':np.linalg.eigvalsh(GN+remainder)}
def groups_optimization(D):
    out={}
    def put(k,x):out[str(k)]={'inputs':D[str(k)],'outputs':x}
    d=D['13'];a=d['center'];rows=[]
    for h in d['offsets']:
        for n in d['orders']:
            terms=[math.sin(a+j*math.pi/2)*h**j/math.factorial(j) for j in range(n+1)]
            pred=sum(terms);truth=math.sin(a+h);rows.append({'offset':h,'order':n,'terms':terms,'approximation':pred,'actual':truth,'error':pred-truth,'absolute_error_bound':abs(h)**(n+1)/math.factorial(n+1)})
    put(13,{'center_value':math.sin(a),'derivatives':[math.sin(a+j*math.pi/2) for j in range(max(d['orders'])+1)],'rows':rows})
    d=D['14'];rows=[]
    for x in d['x']:
        val=0. if x==0 else math.exp(-1/(x*x));der=0. if x==0 else 2*val/x**3
        rows.append({'x':x,'value':val,'first_derivative':der,'taylor_at_zero':0.})
    put(14,{'rows':rows,'derivatives_at_zero':[{'order':k,'value':0.} for k in d['taylor_orders']]})
    d=D['15'];theta=array(d['theta']);cost,g,H=quad(theta,d);rho=d['radius'];step=-rho*g/np.linalg.norm(g);newcost,_,_=quad(theta+step,d)
    rows=[]
    for angle in d['angle_degrees']:
        v=rho*np.array([math.cos(math.radians(angle)),math.sin(math.radians(angle))]);c,_,_=quad(theta+v,d);rows.append({'angle_degrees':angle,'delta':v,'linear_change':float(g@v),'quadratic_change':float(.5*v@H@v),'actual_cost':c})
    uncon=-np.linalg.solve(H,g)
    if np.linalg.norm(uncon)<=rho:lam=0.;exact=uncon
    else:
        lo,hi=0.,1.
        while np.linalg.norm(np.linalg.solve(H+hi*np.eye(2),-g))>rho:hi*=2
        for _ in range(100):
            mid=(lo+hi)/2
            if np.linalg.norm(np.linalg.solve(H+mid*np.eye(2),-g))>rho:lo=mid
            else:hi=mid
        lam=hi;exact=np.linalg.solve(H+lam*np.eye(2),-g)
    put(15,{'cost':cost,'gradient':g,'hessian':H,'gradient_norm':float(np.linalg.norm(g)),'steepest_delta':step,'equivalent_eta':float(rho/np.linalg.norm(g)),'linear_prediction':float(cost+g@step),'quadratic_remainder':float(.5*step@H@step),'actual_after_steepest':newcost,'circle_candidates':rows,'exact_ball_delta':exact,'exact_ball_multiplier':lam,'exact_ball_cost':quad(theta+exact,d)[0],'exact_ball_stationarity':H@exact+g+lam*exact})
    d=D['16'];ref=D[d['reference_group']];theta=array(ref['theta']);cost,g,H=quad(theta,ref)
    put(16,{'before':cost,'gradient':g,'rows':[{'learning_rate':eta,'theta_after':theta-eta*g,'linear_prediction':float(cost-eta*g@g),'quadratic_remainder':float(.5*eta**2*g@H@g),'cost_after':quad(theta-eta*g,ref)[0]} for eta in d['learning_rates']]})
    d=D['17'];q=[{'x':x,'value':x**4-2*x*x,'gradient':4*x**3-4*x,'second_derivative':12*x*x-4} for x in d['quartic_points']];traces=[]
    for start in d['saddle_starts']:
        t=array(start);rows=[]
        for k in range(d['steps']+1):
            g=np.array([2*t[0],-2*t[1]]);rows.append({'step':k,'theta':t.copy(),'cost':float(t[0]**2-t[1]**2),'gradient':g});t=t-d['learning_rate']*g
        traces.append({'start':start,'rows':rows})
    put(17,{'quartic_stationary_points':q,'saddle_hessian':[[2.,0.],[0.,-2.]],'saddle_trajectories':traces})
    d=D['18'];X=np.c_[array(d['x']),np.ones(len(d['x']))];y=array(d['y']);G=X.T@X;rhs=X.T@y;opt=np.linalg.solve(G,rhs);cost,g,H,e=regression(opt,d);eig=np.linalg.eigvalsh(H)
    put(18,{'design_matrix':X,'normal_matrix':G,'normal_rhs':rhs,'optimum_theta':opt,'optimum_cost':cost,'optimum_gradient':g,'optimum_predictions':X@opt,'optimum_residuals':e,'hessian':H,'hessian_eigenvalues':eig,'stable_eta_open_upper_bound':float(2/eig[-1]),'original_target_cost':regression(d['original_target'],d)[0],'original_target_gradient':regression(d['original_target'],d)[1],'start_cost':regression(d['theta_start'],d)[0],'start_gradient':regression(d['theta_start'],d)[1]})
    d=D['19'];ref=D[d['reference_group']];put(19,{'runs':[{'learning_rate':r['learning_rate'],'updates':r['steps'],'trace':regression_trace(ref,r['learning_rate'],r['steps'])} for r in d['runs']]})
    d=D['20'];ref=D[d['reference_group']];X=np.c_[array(ref['x']),np.ones(len(ref['x']))];y=array(ref['y']);t0=array(ref['theta_start']);e=X@t0-y;each=2*e[:,None]*X;mean=each.mean(0);centered=each-mean
    modes=[]
    for name in ['ordered','shuffled']:
        t=t0.copy();rng=np.random.default_rng(d['shuffle_seed']);rows=[];orders=[]
        for epoch in range(d['epochs']):
            order=np.arange(len(y)) if name=='ordered' else rng.permutation(len(y));orders.append(order.copy())
            for within,i in enumerate(order):
                before=t.copy();pred=float(X[i]@t);err=pred-y[i];g=2*err*X[i];t=t-d['learning_rate']*g
                rows.append({'epoch':epoch+1,'within_epoch':within+1,'example_index':int(i),'theta_before':before,'prediction':pred,'target':float(y[i]),'gradient':g,'theta_after':t.copy(),'full_cost_after':regression(t,ref)[0]})
        modes.append({'mode':name,'orders':orders,'events':rows,'theta_final':t,'final_cost':regression(t,ref)[0]})
    put(20,{'fixed_theta':t0,'per_example_gradient':each,'mean_gradient':mean,'full_gradient':regression(t0,ref)[1],'gradient_covariance':centered.T@centered/len(y),'traces':modes,'full_batch_one_epoch':regression_trace(ref,d['learning_rate'],1)})
    d=D['21'];ref=D[d['reference_group']];X=np.c_[array(ref['x']),np.ones(len(ref['x']))];y=array(ref['y']);order=np.random.default_rng(d['order_seed']).permutation(len(y));runs=[]
    for size in d['batch_sizes']:
        t=array(ref['theta_start']);rows=[]
        for k in range(0,len(y),size):
            ids=order[k:k+size];before=t.copy();err=X[ids]@t-y[ids];individual=2*err[:,None]*X[ids];g=individual.mean(0);t=t-d['learning_rate']*g
            rows.append({'update':len(rows)+1,'indices':ids,'actual_batch_size':len(ids),'theta_before':before,'residuals':err,'individual_gradients':individual,'mean_gradient':g,'theta_after':t.copy(),'full_cost_after':regression(t,ref)[0]})
        runs.append({'batch_size':size,'updates_in_epoch':len(rows),'events':rows,'theta_final':t,'final_cost':regression(t,ref)[0]})
    put(21,{'order':order,'runs':runs})
    d=D['22'];X=array(d['X']);y=array(d['y']);rng=np.random.default_rng(d['random_seed']);cases={'zero':[np.zeros((2,2)),np.zeros(2),np.zeros(2),0.],'identical_nonzero':[np.full((2,2),.2),np.full(2,-.1),np.full(2,.3),0.],'random':[rng.normal(0,.5,(2,2)),rng.normal(0,.5,2),rng.normal(0,.5,2),float(rng.normal(0,.5))]};runs=[]
    for name,theta in cases.items():
        initial=nn9_state(theta);rows=[]
        for step in range(d['steps']+1):
            state=nn9(theta,X,y);rows.append({'step':step,'parameters':nn9_state(theta),'hidden_parameter_difference':float(np.max(np.abs(theta[0][0]-theta[0][1]))),'output_weight_difference':float(theta[2][0]-theta[2][1]),**state})
            if step<d['steps']:theta=[a-d['learning_rate']*g for a,g in zip(theta,state['gradients'])]
        runs.append({'initialization':name,'initial':initial,'trace':rows})
    put(22,{'runs':runs,'parameter_count':9})
    d=D['23'];c=d['candidates'];idx=min(range(len(c)),key=lambda i:(c[i]['validation_loss'],c[i]['epoch'],c[i]['seed']));best={}
    for i,r in enumerate(c):
        key=(r['name'],r['seed'])
        if key not in best or (r['validation_loss'],r['epoch'])<(c[best[key]]['validation_loss'],c[best[key]]['epoch']):best[key]=i
    put(23,{'candidate_indices_in_validation_order':sorted(range(len(c)),key=lambda i:(c[i]['validation_loss'],c[i]['epoch'],c[i]['seed'])),'best_checkpoint_indices':list(best.values()),'selected_index':idx,'selected':c[idx],'selection_fields':['validation_loss','epoch','seed'],'test_accuracy_reported_after_selection':c[idx]['test_accuracy']})
    d=D['24'];original=np.asarray(D[d['reference_group']]['image'],dtype=int);im=np.pad(original,d['padding']);rows=[]
    for dy,dx in d['shifts']:
        shifted=np.zeros_like(im)
        for r in range(im.shape[0]):
            for c in range(im.shape[1]):
                rr,cc=r+dy,c+dx
                if 0<=rr<im.shape[0] and 0<=cc<im.shape[1]:shifted[rr,cc]=im[r,c]
        rows.append({'dy':dy,'dx':dx,'image':shifted,'flat':shifted.ravel(),'ink_count':int(shifted.sum()),'probe_value':int(shifted[tuple(d['probe_pixel'])])})
    put(24,{'padded_original':im,'original_ink_count':int(im.sum()),'transforms':rows})
    d=D['25'];points=[{'theta':p,**lecun(p,d)} for p in d['points']];zeros=[]
    for w0 in d['zero_loss_w0']:
        w1=math.atanh(d['target'])/math.tanh(w0*d['input']);zeros.append({'theta':[w0,w1],**lecun([w0,w1],d)})
    runs=[]
    for start in d['points']:
        t=array(start);rows=[]
        for step in range(d['steps']+1):
            r=lecun(t,d);rows.append({'step':step,'theta':t.copy(),**r})
            if step<d['steps']:t=t-d['learning_rate']*r['gradient']
        runs.append({'start':start,'trace':rows})
    put(25,{'points':points,'zero_loss_curve':zeros,'runs':runs})
    d=D['26'];ref=D[d['reference_group']];X=array(ref['X']);Y=array(ref['y']);W=array(ref['W']);b=array(ref['b']);v=array(ref['v']);c=ref['c'];states=[]
    for order in d['permutations']:
        pp=np.asarray(order);theta=[W[pp],b[pp],v[pp],c];states.append({'permutation':order,'parameters':nn9_state(theta),'forward':nn9(theta,X,Y)})
    A=[W,b,v,c];pp=np.asarray(d['permutations'][-1]);B=[W[pp],b[pp],v[pp],c];rows=[]
    for alpha in d['interpolation']:
        theta=[(1-alpha)*a+alpha*z for a,z in zip(A,B)];rows.append({'alpha':alpha,'parameters':nn9_state(theta),'forward':nn9(theta,X,Y)})
    put(26,{'permuted_states':states,'parameter_line':rows})
    d=D['27'];X=np.asarray(list(itertools.product([0,1],repeat=len(d['weights']))));y=X@array(d['weights'])+d['bias'];put(27,{'features':X,'outputs':y,'configurations':len(X),'binary_coordinates':X.shape[1],'lookup_output_parameters':len(X),'linear_output_parameters':len(d['weights'])+1})
    d=D['28'];H=array(d['H']);t=array(d['theta']);g=H@t;vals,vec=np.linalg.eigh(H);absH=(vec*np.abs(vals))@vec.T;steps={'gradient_descent':-d['learning_rate']*g,'newton':-np.linalg.solve(H,g),'saddle_free_newton':-np.linalg.solve(absH,g)}
    put(28,{'cost_before':float(.5*t@H@t),'gradient':g,'hessian_eigenvalues':vals,'absolute_hessian':absH,'methods':[{'method':name,'delta':delta,'theta_after':t+delta,'cost_after':float(.5*(t+delta)@H@(t+delta))} for name,delta in steps.items()]})
    return out
