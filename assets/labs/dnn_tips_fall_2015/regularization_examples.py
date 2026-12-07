from example_tools import *
def g28(a):
    best=float('inf');best_epoch=None;bad=0;rows=[];stopped=None
    for e,(tr,va) in enumerate(zip(a['train_loss'],a['validation_loss']),1):
        improved=va<best-a['min_delta']
        if improved:best=va;best_epoch=e;bad=0
        else:bad+=1
        stop=bad>=a['patience'];rows.append(dict(epoch=e,train_loss=tr,validation_loss=va,improved=improved,best_epoch=best_epoch,best_validation=best,bad_epochs=bad,stop=stop))
        if stop:stopped=e;break
    candidates=a['models'];chosen=min(candidates,key=lambda x:x['validation_loss'])
    return dict(history=rows,stopped_epoch=stopped,restored_epoch=best_epoch,restored_validation=best,selected_model=chosen['name'],selected_validation=chosen['validation_loss'],selected_test=chosen['test_loss'],selection_uses_test=False)
def g29(a):
    p=arr(a['positive_probabilities']);labels=np.asarray(a['labels']);hard=(p>=.5).astype(int);mean=p.mean(0);votes=hard.sum(0);vote=(votes>len(p)/2).astype(int)
    def ce(q):return -(labels*np.log(q)+(1-labels)*np.log1p(-q)).mean()
    return dict(model_hard_predictions=hard,votes_for_positive=votes,majority_predictions=vote,mean_probability=mean,probability_average_predictions=(mean>=.5).astype(int),model_losses=np.array([ce(q) for q in p]),average_model_loss=np.mean([ce(q) for q in p]),ensemble_loss=ce(mean),tie_rule='majority ties choose class0; probability ties choose class1 by >=.5')
def rotation_example(image,angle):
    image=arr(image);n=image.shape[0];center=(n-1)/2;th=math.radians(angle);out=np.zeros_like(image);records=[]
    for i,j in np.ndindex(image.shape):
        xx=j-center;yy=i-center;sx=math.cos(th)*xx+math.sin(th)*yy+center;sy=-math.sin(th)*xx+math.cos(th)*yy+center
        x0=math.floor(sx);y0=math.floor(sy);dx=sx-x0;dy=sy-y0;parts=[]
        for ox,oy,wt in [(0,0,(1-dx)*(1-dy)),(1,0,dx*(1-dy)),(0,1,(1-dx)*dy),(1,1,dx*dy)]:
            x=x0+ox;y=y0+oy;inside=0<=x<n and 0<=y<n;v=image[y,x] if inside else 0.;parts.append(dict(source_row=y,source_column=x,inside=inside,pixel=v,weight=wt,contribution=v*wt))
        out[i,j]=sum(p['contribution'] for p in parts);records.append(dict(row=i,column=j,inverse_x=sx,inverse_y=sy,neighbors=parts,value=out[i,j]))
    return dict(angle=angle,output=out,interpolation=records)
def g30(a):
    return dict(original=arr(a['image']),rotations=[rotation_example(a['image'],t) for t in a['angles']],count_multiplier=1+len(a['angles']),label=a['label'])
def g31(a):
    x=arr(a['x']);w=arr(a['w']);sigma=arr(a['sigma']);rows=[]
    for signs in itertools.product((-1,1),repeat=len(x)):
        e=arr(signs)*sigma;z=w@(x+e)+a['bias'];err=z-a['target']
        rows.append(dict(noise=e,noisy_input=x+e,prediction=z,loss=.5*err**2,gradient_w=err*(x+e),gradient_bias=err))
    base=w@x+a['bias'];base_loss=.5*(base-a['target'])**2;penalty=.5*np.sum(w*w*sigma*sigma)
    return dict(states=rows,noise_covariance=np.diag(sigma*sigma),mean_prediction=np.mean([r['prediction'] for r in rows]),base_prediction=base,base_loss=base_loss,penalty=penalty,expected_loss=np.mean([r['loss'] for r in rows]),base_plus_penalty=base_loss+penalty,expected_gradient=np.mean([r['gradient_w'] for r in rows],0),closed_form_gradient=(base-a['target'])*x+w*sigma*sigma,bias_gradient=base-a['target'])
def g32(a):
    X=arr(a['X']);y=arr(a['y']);w=arr(a['w']);b=a['bias'];r=X@w+b-y;n=len(X);raw=X.T@r/n;gb=r.mean();reg=a['l2']*w;g=raw+reg;new=w-a['learning_rate']*g;nb=b-a['learning_rate']*gb
    objective=lambda ww,bb:float(.5*np.mean((X@ww+bb-y)**2)+a['l2']/2*(ww@ww))
    return dict(predictions=X@w+b,residual=r,per_example_gradient=r[:,None]*X,raw_gradient=raw,bias_gradient=gb,l2_gradient=reg,gradient=g,multiplicative_decay=1-a['learning_rate']*a['l2'],after_weights=new,after_bias=nb,objective_before=objective(w,b),objective_after=objective(new,nb),mean_l2=a['l2'],equivalent_sum_l2=n*a['l2'],sum_objective_before=n*objective(w,b),sum_gradient=n*g)
def g33(a):
    X=arr(a['X']);W=arr(a['W']);b=arr(a['b']);z=X@W.T+b;h=np.maximum(z,0);up=a['lambda']/len(X)*(z>0)
    return dict(preactivations=z,activations=h,activation_l1_penalty=a['lambda']*np.sum(abs(h))/len(X),activation_l1_gradient_W=up.T@X,activation_l1_gradient_b=up.sum(0),weight_l1_penalty=a['lambda']*np.sum(abs(W)),weight_l1_gradient_W=a['lambda']*np.sign(W),active_fraction=np.mean(z>0))
def g34(a):
    x=arr(a['x']);w=arr(a['w']);q=arr(a['keep']);rows=[]
    for m,p in masks(q):
        z=w@(m*x)+a['bias'];zi=w@(m*x/q)+a['bias'];rows.append(dict(mask=m,probability=p,ordinary_pre_activation=z,inverted_pre_activation=zi))
    return dict(states=rows,ordinary_expectation=sum(r['probability']*r['ordinary_pre_activation'] for r in rows),ordinary_scaled_test=w@(q*x)+a['bias'],inverted_expectation=sum(r['probability']*r['inverted_pre_activation'] for r in rows),inverted_test=w@x+a['bias'])
def mask_net(a,m):
    x=arr(a['x']);W=arr(a['W']);b=arr(a['b']);U=arr(a['U']);c=arr(a['c']);mi=m[:len(x)];mh=m[len(x):]
    xd=x*mi;z=W@xd+b;h=np.maximum(z,0);hd=h*mh;s=U@hd+c;p,lp=softmax(s);ds=p.copy();ds[a['label']]-=1;dh=U.T@ds*mh;dz=dh*(z>0)
    return dict(mask=m,masked_input=xd,z=z,h=h,masked_hidden=hd,scores=s,probabilities=p,loss=-lp[a['label']],ds=ds,dh=dh,dz=dz,gradients=dict(W=np.outer(dz,xd),b=dz,U=np.outer(ds,hd),c=ds))
def all_mask_net(a):
    rows=[]
    for m,p in masks(a['keep']):
        r=mask_net(a,m);r['mask_probability']=p;rows.append(r)
    return rows
def g35(a):
    rows=all_mask_net(a);prob=np.sum([r['mask_probability']*r['probabilities'] for r in rows],axis=0)
    mean_scores=np.sum([r['mask_probability']*r['scores'] for r in rows],axis=0)
    logmean=np.sum([r['mask_probability']*np.log(r['probabilities']) for r in rows],axis=0);gm,_=softmax(logmean)
    deterministic=mask_net(a,arr(a['keep']))
    return dict(states=rows,arithmetic_mean_probability=prob,mean_scores=mean_scores,normalized_geometric_mean=gm,deterministic_scaled_network=deterministic,average_loss=sum(r['mask_probability']*r['loss'] for r in rows),mixture_loss=-math.log(prob[a['label']]))
def g36(a):
    x=arr(a['x']);w=arr(a['w']);rows=[]
    for m,p in masks(a['keep']):
        z=w@(m*x)+a['bias'];rows.append(dict(mask=m,probability=p,z=z,relu=max(z,0),sigmoid=float(sigmoid(z)),softplus=float(np.logaddexp(0,z))))
    ez=sum(r['probability']*r['z'] for r in rows);out={}
    for name,fn in [('relu',lambda z:max(z,0)),('sigmoid',lambda z:float(sigmoid(z))),('softplus',lambda z:float(np.logaddexp(0,z)))]:
        e=sum(r['probability']*r[name] for r in rows);out[name]=dict(expected_activation=e,activation_of_expected=fn(ez),gap=e-fn(ez))
    return dict(states=rows,expected_z=ez,comparisons=out)
def g37(a):
    x=arr(a['x']);W=arr(a['W']);b=arr(a['b']);rows=[]
    for m,p in masks(a['keep']):
        s=W@(m*x)+b;pro,lp=softmax(s);rows.append(dict(mask=m,probability=p,scores=s,probabilities=pro,log_probabilities=lp))
    lp=sum(r['probability']*r['log_probabilities'] for r in rows);gm,glp=softmax(lp);arith=sum(r['probability']*r['probabilities'] for r in rows);s=W@(x*arr(a['keep']))+b;det,dlp=softmax(s)
    return dict(states=rows,weighted_mean_log_probabilities=lp,normalized_geometric_mean=gm,arithmetic_mean=arith,expected_logits=s,scaled_softmax=det,identity_error=gm-det,arithmetic_difference=arith-det)
def g38(a):
    rows=all_mask_net(a);gr={k:sum(r['mask_probability']*r['gradients'][k] for r in rows) for k in ['W','b','U','c']}
    p=dict(a)
    for k,g in gr.items():p[k]=arr(a[k])-a['learning_rate']*g
    after=all_mask_net(p);det=mask_net(a,arr(a['keep']))
    return dict(states=rows,expected_loss=sum(r['mask_probability']*r['loss'] for r in rows),expected_gradient=gr,deterministic_gradient=det['gradients'],parameters_after={k:p[k] for k in gr},expected_loss_after=sum(r['mask_probability']*r['loss'] for r in after),after_states=after)
def g39(a):
    n=a['eligible'];q=a['keep_probability'];rows=[dict(active=k,masks=math.comb(n,k),probability=math.comb(n,k)*q**k*(1-q)**(n-k)) for k in range(n+1)]
    wide=math.ceil(a['baseline_width']/q)
    def count(h):return a['input_dim']*h+h+h*a['output_dim']+a['output_dim']
    return dict(mask_count=2**n,active_count_distribution=rows,expected_active=n*q,variance_active=n*q*(1-q),baseline_width=a['baseline_width'],expanded_width=wide,expanded_expected_active=wide*q,baseline_parameter_count=count(a['baseline_width']),expanded_parameter_count=count(wide),shared_parameter_count=count(n),independent_ensemble_parameter_count=count(n)*2**n)
def g40(a):
    X=arr(a['X']);y=arr(a['y']);w=arr(a['w']);b=a['bias'];q=arr(a['keep']);n=len(X);methods={}
    for mode in ['ordinary','inverted']:
        rows=[];gw=np.zeros_like(w);gb=0.;loss=0.
        for i,(x,target) in enumerate(zip(X,y)):
            for m,p in masks(q):
                mul=m if mode=='ordinary' else m/q;xx=x*mul;pred=w@xx+b;r=pred-target;lo=.5*r*r
                rows.append(dict(example=i,mask=m,probability=p,input=xx,prediction=pred,residual=r,loss=lo,gradient_w=r*xx,gradient_bias=r))
                loss+=p*lo/n;gw+=p*r*xx/n;gb+=p*r/n
        effective=q if mode=='ordinary' else np.ones_like(q);variance=q*(1-q) if mode=='ordinary' else (1-q)/q
        mean_pred=(X*effective)@w+b;resid=mean_pred-y;penalty=.5*np.sum(np.mean(X*X,0)*variance*w*w);base=.5*np.mean(resid*resid)
        closed=(X*effective).T@resid/n+np.mean(X*X,0)*variance*w
        methods[mode]=dict(states=rows,expected_loss=loss,mean_network_predictions=mean_pred,mean_network_loss=base,penalty=penalty,closed_form_loss=base+penalty,expected_gradient_w=gw,closed_form_gradient_w=closed,bias_gradient=gb,raw_second_moment=np.mean(X*X,axis=0),variance_multiplier=variance)
    return methods
GROUPS={str(i):globals()['g'+str(i)] for i in range(28,41)}
