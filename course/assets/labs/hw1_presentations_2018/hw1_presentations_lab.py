"""Small, editable examples accompanying three 2018 HW1 presentations.

All configurations are new teaching experiments.  The original student
screenshots keep their own stated conditions and measured results.
"""
from pathlib import Path
import json,math,itertools,csv
import numpy as np

def plain(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [plain(v) for v in x]
    return x

def softmax(z):
    a=np.asarray(z,dtype=float);e=np.exp(a-a.max());return e/e.sum()

def predict7(theta,x):
    w=np.array(theta[:2]);b=np.array(theta[2:4]);v=np.array(theta[4:6]);return np.maximum(np.outer(x,w)+b,0)@v+theta[6]

def pca(a):
    a=np.asarray(a);mean=a.mean(0);centered=a-mean
    _,s,v=np.linalg.svd(centered,full_matrices=False)
    for row in v:
        k=np.argmax(np.abs(row))
        if row[k]<0:row*=-1
    coords=centered@v.T;var=s*s/(len(a)-1)
    return dict(mean=mean,components=v,coordinates=coords,eigenvalues=var,explained_variance_ratio=var/var.sum(),reconstructed_first_two=coords[:,:2]@v[:2]+mean)

def rescale_details(theta,x,target):
    w,b,v,c=map(float,theta);x=np.asarray(x);y=np.asarray(target)
    z=w*x+b;active=(z>0).astype(float);pred=v*np.maximum(z,0)+c;r=pred-y
    J=np.column_stack([v*x*active,v*active,np.maximum(z,0),np.ones(len(x))])
    H0=J.T@J/len(x);H1=np.zeros((4,4))
    for xi,ri,ai in zip(x,r,active):
        H1[0,2]+=ri*xi*ai/len(x);H1[2,0]+=ri*xi*ai/len(x)
        H1[1,2]+=ri*ai/len(x);H1[2,1]+=ri*ai/len(x)
    H=H0+H1
    return dict(theta=theta,preactivation=z,predictions=pred,residuals=r,loss=.5*np.mean(r*r),jacobian=J,gradient=J.T@r/len(x),hessian=H,eigenvalues=np.linalg.eigvalsh(H))

def route_energy(route,cities):
    return sum(float(np.linalg.norm(cities[route[i]]-cities[route[(i+1)%len(route)]])) for i in range(len(route)))

def fixed_examples(c):
    out={};g=c['permutation'];x=np.array(g['x']);w=np.array(g['w']);b=np.array(g['b']);v=np.array(g['v']);perm=g['permutation']
    h=np.tanh(np.outer(x,w)+b);h2=np.tanh(np.outer(x,w[perm])+b[perm])
    theta=np.r_[w,b,v,g['c']];theta2=np.r_[w[perm],b[perm],v[perm],g['c']]
    out['A1_permutation_31']=dict(inputs=g,parameter_order='w[0:10], b[0:10], v[0:10], c',theta=theta,permuted_theta=theta2,hidden=h,permuted_hidden=h2,predictions=h@v+g['c'],permuted_predictions=h2@v[perm]+g['c'],parameter_distance=np.linalg.norm(theta-theta2),parameter_count=len(theta))
    g=c['relu_interpolation'];a=np.array(g['theta']);b=a[[1,0,3,2,5,4,6]];x=np.array(g['x']);target=predict7(a,x)
    out['A2_permutation_path']=dict(inputs=g,swapped_theta=b,target=target,endpoint_distance=np.linalg.norm(a-b),rows=[dict(alpha=t,theta=(1-t)*a+t*b,prediction=predict7((1-t)*a+t*b,x),mse=np.mean((predict7((1-t)*a+t*b,x)-target)**2)) for t in g['alphas']])
    g=c['projection'];xy=np.array(g['same_xy']);out['A3_projection']=dict(inputs=g,pca=pca(g['checkpoints']),fiber=[dict(theta=[*xy,z],projected=xy,loss=float(xy@xy+(z-1)**2)) for z in g['z']],fixed_plane_z_zero_loss=float(xy@xy+1))
    g=c['rescaling'];a=np.array(g['theta']);k=g['scale'];b=a*np.array([k,k,1/k,1])
    out['A4_relu_rescaling']=dict(inputs=g,original=rescale_details(a,g['x'],g['target']),rescaled=rescale_details(b,g['x'],g['target']))
    g=c['barker'];cities=np.array(g['cities']);route=g['initial_route'][:];rows=[]
    for swap,u,T in zip(g['proposal_swaps'],g['draws'],g['route_temperatures']):
        candidate=route[:];i,j=swap;candidate[i],candidate[j]=candidate[j],candidate[i]
        old=route_energy(route,cities);new=route_energy(candidate,cities);prob=1/(1+math.exp((new-old)/T));accepted=u<prob
        rows.append(dict(old_route=route[:],candidate=candidate,old_energy=old,new_energy=new,delta=new-old,temperature=T,accept_probability=prob,draw=u,accepted=accepted,new_route=candidate[:] if accepted else route[:]))
        if accepted:route=candidate
    out['A5_barker']=dict(inputs=g,acceptance_table=[dict(temperature=T,delta=d,barker=1/(1+math.exp(d/T)),metropolis=min(1,math.exp(-d/T))) for T in g['temperatures'] for d in g['deltas']],routes=rows)
    g=c['gradient_noise'];grad=np.array(g['gradient']);theta=np.array(g['theta']);norm=np.linalg.norm(grad);clipped=grad*min(1,g['clip_norm']/norm);var=g['noise_eta']/(1+g['selected_time'])**g['gamma'];noise=math.sqrt(var)*np.array(g['standard_normal_draw']);ng=clipped+noise;nc=grad+noise;nc*=min(1,g['clip_norm']/np.linalg.norm(nc))
    out['A6_gradient_noise']=dict(inputs=g,schedule=[dict(t=t,variance=g['noise_eta']/(1+t)**g['gamma'],standard_deviation=math.sqrt(g['noise_eta']/(1+t)**g['gamma'])) for t in g['times']],raw_norm=norm,clipped_gradient=clipped,noise=noise,clip_then_noise_gradient=ng,clip_then_noise_updated=theta-g['learning_rate']*ng,noise_then_clip_gradient=nc,noise_then_clip_updated=theta-g['learning_rate']*nc,sgd_parameter_noise_variance=g['learning_rate']**2*var)
    g=c['activation_noise'];x=g['x'];w=g['w'];bias=g['b'];y=g['target'];a=x+g['input_noise'];r=w*x+bias-y;rn=w*a+bias-y
    out['A7_noise_location']=dict(inputs=g,clean_prediction=w*x+bias,clean_gradient_w=r*x,noisy_input=a,noisy_prediction=w*a+bias,input_noise_gradient_w=rn*a,additive_gradient_noise_gradient_w=r*x+g['gradient_noise'],expected_input_noise_gradient_w=r*x+w*g['sigma']**2,expected_extra_half_squared_loss=.5*w*w*g['sigma']**2)
    g=c['distillation'];x=np.array(g['x']);W=np.array(g['W']);b=np.array(g['b']);t=np.array(g['teacher_logits']);z=W@x+b;delta=z-t;gw=np.outer(delta,x);gb=delta;W2=W-g['learning_rate']*gw;b2=b-g['learning_rate']*gb;z2=W2@x+b2
    out['B1_distillation']=dict(inputs=g,student_logits=z,teacher_softmax=softmax(t),student_softmax=softmax(z),half_squared_loss=.5*np.sum(delta**2),gradient_logits=delta,gradient_W=gw,gradient_b=gb,updated_W=W2,updated_b=b2,updated_logits=z2,updated_softmax=softmax(z2),updated_loss=.5*np.sum((z2-t)**2),shifted_teacher_logits=t+g['teacher_shift'],shifted_teacher_softmax=softmax(t+g['teacher_shift']),shifted_target_loss=.5*np.sum((z-t-g['teacher_shift'])**2))
    g=c['bottleneck'];out['B2_bottleneck']=dict(inputs=g,direct_weights=g['input_dim']*g['hidden_dim'],factor_weights=g['rank']*(g['input_dim']+g['hidden_dim']),maximum_rank=min(g.values()),linear_hidden_bias_can_be_absorbed=True)
    g=c['bootstrap'];r=g['rewards'];V=g['values'];gamma=g['discount'];rows=[]
    for i in range(len(r)):
        mc=sum(gamma**j*r[i+j] for j in range(len(r)-i));td=r[i]+gamma*V[i+1]
        rows.append(dict(t=i,value=V[i],monte_carlo_return=mc,td_target=td,td_error=td-V[i],updated_value=V[i]+g['learning_rate']*(td-V[i])))
    out['B3_bootstrap']=dict(inputs=g,rows=rows)
    g=c['batch_scale'];N=g['dataset_size'];B=g['batch_size'];lr=g['learning_rate'];f=g['decay_factor'];m=g['momentum'];m2=g['new_momentum'];noise=lambda e,b,m=0:e*(N/b-1)/(1-m)
    desired=noise(lr/f,B);exact=N/(1+(N/B-1)/f);momentum_B=B*(1-m)/(1-m2)
    velocity=0;momentum=[]
    for i in range(1,g['momentum_steps']+1):
        velocity=m*velocity+g['gradient'];momentum.append(dict(step=i,velocity=velocity,exact_geometric=g['gradient']*(1-m**i)/(1-m),limit=g['gradient']/(1-m)))
    out['B4_batch_noise_scale']=dict(inputs=g,original_exact_g=noise(lr,B),original_approx_g=lr*N/B,decayed_lr_g=desired,scaled_batch=B*f,scaled_batch_exact_g=noise(lr,B*f),exact_real_batch_matching_lr_decay=exact,original_momentum_scale=noise(lr,B,m),momentum_scaled_batch=momentum_B,new_momentum_exact_scale=noise(lr,momentum_B,m2),lost_transient_epochs=B/(N*(1-m)),momentum=momentum)
    g=c['stationary'];details=[]
    def stationary(theta):
        a,b=theta;grad=np.array([a**3-a,b]);H=np.diag([3*a*a-1,1]);L=.25*a**4-.5*a*a+.5*b*b+1
        return dict(theta=np.array(theta),loss=L,gradient=grad,hessian=H,gradient_norm=np.linalg.norm(grad),half_gradient_norm_squared=.5*float(grad@grad),gradient_of_half_norm_squared=H@grad,positive_eigenvalue_ratio=float(np.mean(np.linalg.eigvalsh(H)>0)))
    for pt in g['points']:details.append(stationary(pt))
    histories=[]
    for pt in g['gradient_norm_starts']:
        theta=np.array(pt,dtype=float);hist=[]
        for step in range(g['steps']+1):
            d=stationary(theta);hist.append(dict(step=step,**d));theta=theta-g['learning_rate']*d['gradient_of_half_norm_squared']
        histories.append(hist)
    out['B5_gradient_norm_objective']=dict(inputs=g,points=details,histories=histories,nonzero_gradient_example=dict(domain=[-1,1],theta=0,loss=2,gradient=1,hessian=0,half_gradient_norm_squared=.5,gradient_of_half_norm_squared=0,formula='L(theta)=2+theta+theta^3/3'))
    g=c['classification'];labels=np.array(g['labels']);rows=[]
    for p in g['probability_models']:
        p=np.array(p);q=p[np.arange(len(labels)),labels];rows.append(dict(probabilities=p,true_class_probabilities=q,per_example_nll=-np.log(q),mean_nll=float(-np.log(q).mean()),predictions=np.argmax(p,axis=1),accuracy=float(np.mean(np.argmax(p,axis=1)==labels))))
    interpretations=[]
    for a in g['two_inputs']:
        p=softmax(a);y=g['target'];grad=p.copy();grad[y]-=1;interpretations.append(dict(input=a,softmax=p,logits_cross_entropy=-math.log(p[y]),probability_nll=-math.log(a[y]),logit_gradient=grad))
    out['C1_accuracy_and_cross_entropy']=dict(inputs=g,models=rows,logits_versus_probabilities=interpretations)
    g=c['sharpness'];H=np.array(g['diagonal_hessian']);eps=g['radius'];samples=[]
    for angle in g['probe_angles_degrees']:
        d=eps*np.array([math.cos(math.radians(angle)),math.sin(math.radians(angle))]);diff=.5*np.sum(H*d*d);samples.append(dict(angle_degrees=angle,delta=d,loss_increase=diff,normalized=diff/(1+g['base_loss'])))
    exact=.5*eps*eps*H.max();linear=eps*g['linear_gradient'][0]+.5*eps*eps*g['linear_hessian'][0]
    out['C2_sharpness']=dict(inputs=g,probes=samples,probe_max=max(x['loss_increase'] for x in samples),exact_ball_loss_increase=exact,exact_normalized=exact/(1+g['base_loss']),linear_case_exact_increase=linear,linear_case_hessian_only=.5*eps*eps*g['linear_hessian'][0])
    g=c['parameter_counts'];models=[]
    for widths,printed in zip(g['widths'],g['printed_counts']):
        layers=[dict(input=i,output=o,weights=i*o,bias=o,total=(i+1)*o) for i,o in zip(widths,widths[1:])];models.append(dict(widths=widths,layers=layers,total=sum(l['total'] for l in layers),original_printed_label=printed))
    out['C3_parameter_counts']=dict(inputs=g,models=models)
    g=c['matrix_hessian'];X=np.array(g['X']);y=np.array(g['y']);rows,cols=X.shape;H=np.zeros((X.size+len(y),)*2)
    for i in range(rows):
        for j in range(cols):H[i*cols+j,X.size+j]=H[X.size+j,i*cols+j]=1
    out['C4_full_matrix_hessian']=dict(inputs=g,parameter_order=[f'X[{i},{j}]' for i in range(rows) for j in range(cols)]+[f'y[{j}]' for j in range(cols)],product=X@y,sum=float((X@y).sum()),gradient_X=np.tile(y,(rows,1)),gradient_y=X.sum(0),gradient_full=np.r_[np.tile(y,rows),X.sum(0)],first_grad_y_derivative_X=np.tile([1,0,0],(rows,1)),hessian=H,eigenvalues=np.linalg.eigvalsh(H))
    g=c['minimum_ratio'];points=[g['radius']*np.array([math.cos(math.radians(a)),math.sin(math.radians(a))]) for a in g['angles_degrees']];cases=[]
    for name,H,fn in [('quadratic_minimum',np.diag([2,4]),lambda x,y:x*x+2*y*y),('quadratic_saddle',np.diag([-2,4]),lambda x,y:-x*x+2*y*y),('quartic_minimum',np.diag([0,2]),lambda x,y:x**4+y*y),('quartic_saddle',np.diag([0,2]),lambda x,y:-x**4+y*y)]:
        vals=np.array([fn(*p) for p in points]);eig=np.linalg.eigvalsh(H);cases.append(dict(name=name,hessian=H,eigenvalues=eig,positive_fraction=float(np.mean(eig>g['zero_tolerance'])),zero_fraction=float(np.mean(np.abs(eig)<=g['zero_tolerance'])),probe_deltas=points,probe_loss_increases=vals,higher_loss_fraction=float(np.mean(vals>1e-15))))
    out['C5_minimum_ratios']=dict(inputs=g,cases=cases)
    g=c['hessian_decomposition'];a,b,t=g['a'],g['b'],g['target'];r=a*b-t;J=np.array([b,a]);H0=np.outer(J,J);H1=r*np.array([[0,1],[1,0]])
    out['C6_hessian_decomposition']=dict(inputs=g,prediction=a*b,residual=r,half_squared_loss=.5*r*r,jacobian=J,gradient=r*J,H0=H0,H1=H1,hessian=H0+H1,eigenvalues=np.linalg.eigvalsh(H0+H1))
    return plain(out)

def save_json(path,obj):path.write_text(json.dumps(plain(obj),ensure_ascii=False,indent=2)+'\n')

def run_fixed(config,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True);result=fixed_examples(config);save_json(output/('math-results-'+config['name']+'.json'),result);return result

def function_target(name,x):
    if name=='sinc':return np.sinc(5*x)
    if name=='step':return (x>=0).astype(float)
    if name=='sum_sines':return np.sin(2*np.pi*x)+.5*np.sin(6*np.pi*x)
    if name=='fourier_square':return (4/np.pi)*sum(np.sin(k*np.pi*x)/k for k in [1,3,5,7,9])
    if name=='x_squared':return x*x
    raise ValueError(name)

def make_network(widths,activation,seed):
    rng=np.random.default_rng(seed); layers=[]
    for i,(n,m) in enumerate(zip(widths,widths[1:])):
        gain=2.0 if activation=='ReLU' and i<len(widths)-2 else 1.0
        layers.append({'W':rng.normal(0,math.sqrt(gain/n),(m,n)), 'b':rng.normal(0,.05,m)})
    return {'layers':layers,'activation':activation}

def network_forward(network,x,cache=False):
    a=np.asarray(x).reshape(-1,1);activations=[a];preactivations=[]
    for i,layer in enumerate(network['layers']):
        z=a@layer['W'].T+layer['b'];preactivations.append(z)
        a=(np.maximum(z,0) if network['activation']=='ReLU' else np.tanh(z)) if i<len(network['layers'])-1 else z
        activations.append(a)
    return (a,activations,preactivations) if cache else a

def network_mse_gradient(network,x,y):
    pred,activations,zs=network_forward(network,x,True);residual=pred-np.asarray(y).reshape(-1,1)
    delta=2*residual/len(residual);grads=[]
    for i in range(len(network['layers'])-1,-1,-1):
        layer=network['layers'][i];gW=delta.T@activations[i];gb=delta.sum(0);grads.insert(0,(gW,gb))
        if i:
            delta=delta@layer['W']
            delta*= (zs[i-1]>0) if network['activation']=='ReLU' else 1-np.tanh(zs[i-1])**2
    return float(np.mean(residual**2)),[g for pair in grads for g in pair]

def train_network(run_name,network,x,y,steps,learning_rate,optimizer,output,checkpoint_every=1,betas=(.9,.999),epsilon=1e-8):
    params=[p for layer in network['layers'] for p in [layer['W'],layer['b']]]
    names=[f'layers.{i}.{kind}' for i in range(len(network['layers'])) for kind in ['weight','bias']];shapes=[list(p.shape) for p in params]
    initial=np.concatenate([p.ravel() for p in params]);history=[];thetas=[];gradients=[];checkpoints=[]
    first=[np.zeros_like(p) for p in params];second=[np.zeros_like(p) for p in params]
    for step in range(steps+1):
        loss,grads=network_mse_gradient(network,x,y);theta=np.concatenate([p.ravel() for p in params]);grad=np.concatenate([g.ravel() for g in grads]);thetas.append(theta.copy());gradients.append(grad)
        history.append(dict(step=step,mse=loss,gradient_norm=float(np.linalg.norm(grad))))
        if step%checkpoint_every==0 or step==steps:checkpoints.append(dict(step=step,parameters=theta.copy(),mse=loss))
        if step<steps:
            for i,(param,g) in enumerate(zip(params,grads)):
                if optimizer=='Adam':
                    b1,b2=betas;first[i]=b1*first[i]+(1-b1)*g;second[i]=b2*second[i]+(1-b2)*g*g
                    param-=learning_rate*(first[i]/(1-b1**(step+1)))/(np.sqrt(second[i]/(1-b2**(step+1)))+epsilon)
                else:param-=learning_rate*g
    diary=output/'diaries'/f'{run_name}.npz';diary.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(diary,parameters=np.array(thetas),gradients=np.array(gradients),x=np.asarray(x),y=np.asarray(y))
    csv_path=output/'diaries'/f'{run_name}.csv'
    with csv_path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['step','mse','gradient_norm']);writer.writeheader();writer.writerows(history)
    return dict(run=run_name,parameter_names=names,parameter_shapes=shapes,parameter_count=len(initial),initial_parameters=initial,final_parameters=thetas[-1],training_predictions=network_forward(network,x).ravel(),history=history,checkpoints=checkpoints,diary='diaries/'+diary.name,history_csv='diaries/'+csv_path.name)

def run_training(config,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True);setting=config['name'];spec=config['training'];result={'setting':setting,'experiments':{}}
    g=spec['permutation_pca'];x=np.linspace(g['low'],g['high'],g['points']);y=function_target(g['target'],x);runs=[]
    for seed in g['seeds']:
        net=make_network([1,g['hidden'],1],g['activation'],seed)
        run=train_network(f'{setting}-pca-{seed}',net,x,y,g['steps'],g['learning_rate'],g['optimizer'],output,g['checkpoint_every']);runs.append(run)
    all_points=np.array([row['parameters'] for run in runs for row in run['checkpoints']]);projection=pca(all_points)
    result['experiments']['permutation_pca']=dict(config=g,x=x,y=y,runs=runs,pca=projection,point_labels=[dict(run=i,step=row['step']) for i,run in enumerate(runs) for row in run['checkpoints']])
    g=spec['batch_schedules'];N=g['dataset_size'];x=np.linspace(-1,1,N);X=np.column_stack([x,np.cos(np.pi*x),np.ones(N)]);target=.7*x-.4*np.cos(np.pi*x)+.2+.05*np.sin(7*x);rng=np.random.default_rng(g['seed']);orders=[rng.permutation(N) for _ in range(g['epochs'])];runs=[]
    for policy in ['constant','learning_rate_decay','batch_growth']:
        theta=np.array(g['initial_theta'],dtype=float);history=[];step=0
        for epoch,order in enumerate(orders):
            changes=sum(epoch>=k for k in g['change_epochs']);factor=g['factor']**changes
            batch=g['initial_batch']*factor if policy=='batch_growth' else g['initial_batch'];lr=g['learning_rate']/factor if policy=='learning_rate_decay' else g['learning_rate']
            for start in range(0,N,batch):
                ids=order[start:start+batch];r=X[ids]@theta-target[ids];grad=X[ids].T@r/len(ids);new=theta-lr*grad
                history.append(dict(step=step,epoch=epoch,batch_size=len(ids),learning_rate=lr,indices=ids,parameters=theta.copy(),gradient=grad,updated_parameters=new,batch_half_mse=.5*float(np.mean(r*r)),full_half_mse=.5*float(np.mean((X@theta-target)**2))))
                theta=new;step+=1
        runs.append(dict(policy=policy,updates=step,history=history,final_parameters=theta,final_half_mse=.5*float(np.mean((X@theta-target)**2)),predictions=X@theta))
    result['experiments']['batch_schedules']=dict(config=g,design_matrix=X,target=target,epoch_permutations=orders,runs=runs)
    g=spec['function_architectures'];x=np.linspace(g['low'],g['high'],g['train_points']);ev=np.linspace(g['low'],g['high'],g['eval_points']);runs=[]
    for fi,name in enumerate(g['functions']):
        y=function_target(name,x)
        for ai,widths in enumerate(g['widths']):
            seed=g['seed']+fi*10+ai;net=make_network(widths,g['activation'],seed)
            run=train_network(f'{setting}-{name}-architecture-{ai}',net,x,y,g['steps'],g['learning_rate'],g['optimizer'],output,max(1,g['steps']//6),tuple(g['betas']),g['epsilon'])
            prediction=network_forward(net,ev).ravel()
            run.update(function=name,architecture_index=ai,widths=widths,seed=seed,evaluation_predictions=prediction,evaluation_mse=float(np.mean((prediction-function_target(name,ev))**2)));runs.append(run)
    result['experiments']['function_architectures']=dict(config=g,train_x=x,evaluation_x=ev,train_targets={name:function_target(name,x) for name in g['functions']},evaluation_targets={name:function_target(name,ev) for name in g['functions']},runs=runs)
    result=plain(result);save_json(output/f'training-results-{setting}.json',result);return result

def plot_training(result,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output=Path(output)/'plots';output.mkdir(parents=True,exist_ok=True);setting=result['setting'];paths=[]
    p=result['experiments']['permutation_pca'];coords=np.array(p['pca']['coordinates']);labels=p['point_labels'];fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for i,run in enumerate(p['runs']):
        mask=np.array([l['run']==i for l in labels]);axes[0].plot(coords[mask,0],coords[mask,1],'.-',label=str(run['run'].split('-')[-1]));axes[1].semilogy([x['step'] for x in run['history']],[x['mse'] for x in run['history']],label=str(i))
    axes[0].set(xlabel='PC 1',ylabel='PC 2',title='All 31 parameters, common fitted PCA');axes[1].set(xlabel='SGD update',ylabel='MSE',title='Eight initializations');axes[0].legend(title='seed',fontsize=7,ncol=2);path=output/f'{setting}-pca.png';fig.savefig(path,dpi=160);plt.close(fig);paths.append(str(path))
    p=result['experiments']['batch_schedules'];fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for run in p['runs']:
        h=run['history'];epochs=np.r_[0,np.cumsum([x['batch_size'] for x in h[:-1]])]/p['config']['dataset_size'];axes[0].semilogy([x['step'] for x in h],[x['full_half_mse'] for x in h],label=run['policy']);axes[1].semilogy(epochs,[x['full_half_mse'] for x in h],label=run['policy'])
    axes[0].set(xlabel='SGD update',ylabel='Full-data half MSE');axes[1].set(xlabel='Epochs processed',ylabel='Full-data half MSE');axes[0].legend(fontsize=8);path=output/f'{setting}-batch-schedules.png';fig.savefig(path,dpi=160);plt.close(fig);paths.append(str(path))
    p=result['experiments']['function_architectures'];fig,axes=plt.subplots(4,3,figsize=(12,12),constrained_layout=True)
    for fi,name in enumerate(p['config']['functions']):
        axes[fi,0].plot(p['evaluation_x'],p['evaluation_targets'][name],color='black',lw=2,label='target')
        for run in [r for r in p['runs'] if r['function']==name]:
            label='/'.join(map(str,run['widths'][1:-1]));h=run['history'];axes[fi,0].plot(p['evaluation_x'],run['evaluation_predictions'],label=label);axes[fi,1].semilogy([x['step'] for x in h],[x['mse'] for x in h],label=label);axes[fi,2].semilogy([x['step'] for x in h],[max(x['gradient_norm'],1e-15) for x in h],label=label)
        axes[fi,0].set(title=name,xlabel='x',ylabel='prediction');axes[fi,1].set(xlabel='Adam update',ylabel='MSE');axes[fi,2].set(xlabel='Adam update',ylabel='Gradient norm');axes[fi,0].legend(fontsize=7)
    path=output/f'{setting}-function-architectures.png';fig.savefig(path,dpi=150);plt.close(fig);paths.append(str(path));return paths

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--output',required=True);ap.add_argument('--training',action='store_true');args=ap.parse_args()
    cfg=json.loads(Path(args.config).read_text())
    if args.training:
        result=run_training(cfg,args.output);paths=plot_training(result,args.output);print(json.dumps({'setting':cfg['name'],'experiments':len(result['experiments']),'plots':paths}))
    else:
        result=run_fixed(cfg,args.output);print(json.dumps({'setting':cfg['name'],'groups':len(result)}))
