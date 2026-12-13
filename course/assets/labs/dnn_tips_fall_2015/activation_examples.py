from example_tools import *
def g1(a):
    z=arr(a['z']);o={}
    for name in ['sigmoid','tanh','relu','softplus','leaky']:
        y,d=activation(z,name,a['leaky_alpha']);o[name]={'values':y,'derivatives':d}
    al=a['prelu_alpha'];o['prelu']={'values':np.where(z>=0,z,al*z),'dz':np.where(z>=0,1.,al),'dalpha':np.where(z<0,z,0.)}
    o['relu_at_zero']='derivative selected as zero';return o
def g2(a):
    r=network(a['parameters'],a['X'],a['labels']);p={k:arr(v)-a['learning_rate']*r['gradients'][k] for k,v in a['parameters'].items()}
    return {'before':r,'parameters_after':p,'after':network(p,a['X'],a['labels'])}
def g3(a):
    rows=[]
    for name in a['activations']:
        for scale in a['weight_scales']:
            W=arr(a['W'])*scale;b=arr(a['b']);x=arr(a['x']);states=[];h=x.copy()
            for l in range(a['depth']):
                z=W@h+b;y,d=activation(z,name);states.append(dict(layer=l+1,input=h.copy(),z=z,h=y,activation_derivative=d));h=y
            up=arr(a['upstream']);grad=[]
            for s in reversed(states):
                dz=up*s['activation_derivative'];grad.append(dict(layer=s['layer'],upstream=up,dz=dz,dW=np.outer(dz,s['input']),db=dz,dinput=W.T@dz));up=W.T@dz
            rows.append(dict(activation=name,scale=scale,W=W,states=states,backward=list(reversed(grad)),input_gradient=up,input_gradient_norm=np.linalg.norm(up),objective=arr(a['upstream'])@h))
    return rows
def one_unit(a,name,alpha):
    X=arr(a['X']);y=arr(a['y']);w=arr(a['w']);z=X@w+a['b'];h,d=activation(z,name,alpha);out=a['v']*h+a['c'];e=out-y;do=e/len(X);dz=do*a['v']*d
    return dict(z=z,h=h,predictions=out,residual=e,loss=.5*np.mean(e*e),dz=dz,gradients=dict(w=X.T@dz,b=dz.sum(),v=do@h,c=do.sum()))
def g4(a):
    rows=[]
    for name in ['relu','leaky']:
        r=one_unit(a,name,a['alpha']);p=dict(a)
        for k,g in r['gradients'].items():p[k]=arr(a[k])-a['learning_rate']*g
        rows.append(dict(activation=name,before=r,after_parameters={k:p[k] for k in ['w','b','v','c']},after=one_unit(p,name,a['alpha'])))
    return rows
def prelu(a):
    x=arr(a['x']);z=a['w']*x+a['b'];h=np.where(z>=0,z,a['alpha']*z);out=a['v']*h+a['c'];e=out-arr(a['y']);do=e/len(x);dz=do*a['v']*np.where(z>=0,1,a['alpha'])
    return dict(z=z,h=h,predictions=out,loss=.5*np.mean(e*e),do=do,dz=dz,gradients=dict(w=dz@x,b=dz.sum(),v=do@h,c=do.sum(),alpha=np.sum(do*a['v']*np.where(z<0,z,0))))
def g5(a):
    r=prelu(a);p=dict(a)
    for k,g in r['gradients'].items():p[k]-=a['learning_rate']*g
    return dict(before=r,parameters_after={k:p[k] for k in r['gradients']},after=prelu(p))
def g6(a):
    lines=arr(a['lines']);xx=arr(a['x']);scores=xx[:,None]*lines[:,0]+lines[:,1];w=(scores>=scores.max(axis=1,keepdims=True)-a['tie_tolerance']).argmax(1)
    cross=[]
    for i,j in itertools.combinations(range(len(lines)),2):
        if lines[i,0]!=lines[j,0]:
            x=(lines[j,1]-lines[i,1])/(lines[i,0]-lines[j,0]);v=lines[:,0]*x+lines[:,1]
            cross.append(dict(i=i,j=j,x=x,values=v,on_upper_envelope=bool(abs(v[i]-v.max())<1e-12)))
    points=sorted(set([a['range'][0],a['range'][1]]+[q['x'] for q in cross if a['range'][0]<q['x']<a['range'][1]]))
    intervals=[]
    for lo,hi in zip(points[:-1],points[1:]):
        m=(lo+hi)/2;k=int(np.argmax(m*lines[:,0]+lines[:,1]));intervals.append(dict(left=lo,right=hi,winner=k,slope=lines[k,0],intercept=lines[k,1]))
    return dict(branch_values=scores,winner=w,outputs=scores[np.arange(len(xx)),w],intersections=cross,intervals=intervals,tie_rule='first branch within the declared absolute tolerance of the maximum')
def maxnet(a):
    X=arr(a['X']);W=arr(a['W']);b=arr(a['b']);U=arr(a['U']);c=arr(a['c']);n=len(X);groups=a['groups'];k=len(W)//groups
    z=X@W.T+b;zg=z.reshape(n,groups,k);win=zg.argmax(2);h=np.take_along_axis(zg,win[:,:,None],2)[:,:,0]
    s=h@U.T+c;p,lp=softmax(s);y=np.asarray(a['labels']);ds=p.copy();ds[np.arange(n),y]-=1;ds/=n
    dh=ds@U;dz=np.zeros_like(zg);np.put_along_axis(dz,win[:,:,None],dh[:,:,None],2);dz=dz.reshape(n,-1)
    return dict(z=z,winners=win,h=h,scores=s,probabilities=p,loss=-lp[np.arange(n),y].mean(),ds=ds,dh=dh,dz=dz,gradients=dict(W=dz.T@X,b=dz.sum(0),U=ds.T@h,c=ds.sum(0)),dX=dz@W)
def g7(a):
    r=maxnet(a);p=dict(a)
    for k,g in r['gradients'].items():p[k]=arr(a[k])-a['learning_rate']*g
    return dict(before=r,parameters_after={k:p[k] for k in r['gradients']},after=maxnet(p))
def g8(a):
    z=arr(a['z']);out=[]
    for al in a['alphas']:
        v=np.where(z>=0,z,al*z)
        out.append(dict(alpha=al,piecewise=v,max_of_branches=np.maximum(z,al*z),min_of_branches=np.minimum(z,al*z),matching_operation='max' if al<=1 else 'min'))
    return dict(relu=np.maximum(z,0),relu_as_maxout=np.maximum(z,np.zeros_like(z)),prelu=out)
def g9(a):
    r=network(a['parameters'],a['X'],a['labels']);p={k:arr(v) for k,v in a['parameters'].items()};rows=[]
    for i,x in enumerate(arr(a['X'])):
        D1=np.diag(r['mask1'][i].astype(float));D2=np.diag(r['mask2'][i].astype(float))
        A=p['U']@D2@p['W2']@D1@p['W1'];b=p['U']@D2@(p['W2']@D1@p['b1']+p['b2'])+p['c']
        rows.append(dict(example=i,D1=D1,D2=D2,A=A,intercept=b,affine_scores=A@x+b,network_scores=r['scores'][i]))
    return rows
def g10(a):
    p={k:arr(v) for k,v in a['parameters'].items()};base=network(p,a['X'],a['labels']);rows=[]
    for scale in a['scales']:
        q={k:v.copy() for k,v in p.items()};q['W1']*=scale;q['b1']*=scale;q['W2']/=scale
        r=network(q,a['X'],a['labels']);rows.append(dict(scale=scale,parameters=q,results=r,score_difference=r['scores']-base['scores']))
    return dict(base=base,scaled=rows)
def g11(a):
    z=arr(a['logits']);p,lp=softmax(z);t=np.eye(len(z))[a['label']];J=np.diag(p)-np.outer(p,p)
    after=z-a['learning_rate']*(p-t);pa,lpa=softmax(after);ps,lps=softmax(z+a['offset'])
    return dict(probabilities=p,log_probabilities=lp,exponentials=np.exp(z),normalizer=np.exp(z).sum(),one_hot=t,cross_entropy=-lp[a['label']],jacobian=J,gradient=p-t,hessian=J,gradient_sum=(p-t).sum(),logits_after=after,probabilities_after=pa,cross_entropy_after=-lpa[a['label']],offset_probabilities=ps,offset_log_probabilities=lps)
def g12(a):
    rows=[]
    for z,y in zip(arr(a['logits']),a['labels']):
        p,lp=softmax(z);t=np.eye(len(z))[y];r=p-t;J=np.diag(p)-np.outer(p,p);gc=r;gs=J.T@r
        rows.append(dict(logits=z,probabilities=p,one_hot=t,jacobian=J,squared_loss=.5*(r@r),cross_entropy=-lp[y],cross_entropy_gradient=gc,squared_gradient=gs,squared_each_output_contribution=r[:,None]*J,target_only_contribution=r[y]*J[y],ce_gradient_norm=np.linalg.norm(gc),squared_gradient_norm=np.linalg.norm(gs)))
    return rows
def g13(a):
    table=arr(a['image_test_errors']);pre=table[:3];no=table[3:]
    return dict(image_rows=a['rows'],image_test_errors=table,without_minus_with_pretraining=no-pre,lowest_without_per_dataset=np.argmin(no,axis=0),lowest_with_per_dataset=np.argmin(pre,axis=0),softplus_sweep=arr(a['softplus_sweep']),text_rmse=arr(a['text_rmse']),amazon_accuracy_gain=a['amazon'][1]-a['amazon'][0])
def g14(a):
    X=arr(a['X']);T=arr(a['test_X']);mu=X.mean(0);xc=X-mu;cov=xc.T@xc/len(X);std=np.sqrt(np.diag(cov));z=xc/std
    val,U=np.linalg.eigh(cov);ix=val.argsort()[::-1];val=val[ix];U=U[:,ix]
    for j in range(U.shape[1]):
        if U[np.argmax(abs(U[:,j])),j]<0:U[:,j]*=-1
    rot=xc@U;white=rot/np.sqrt(val+a['epsilon']);recon=rot[:,:1]@U[:,:1].T+mu
    return dict(mean=mu,std=std,centered=xc,covariance=cov,standardized=z,standardized_covariance=z.T@z/len(X),eigenvalues=val,eigenvectors=U,rotated=rot,rotated_covariance=rot.T@rot/len(X),whitened=white,whitened_covariance=white.T@white/len(X),rank_one_reconstruction=recon,rank_one_mse=np.mean((X-recon)**2),test_centered=T-mu,test_standardized=(T-mu)/std,test_pca=(T-mu)@U,test_whitened=((T-mu)@U)/np.sqrt(val+a['epsilon']),whitening_gains=1/np.sqrt(val+a['epsilon']))
def g15(a):
    X=arr(a['X']);up=arr(a['upstream']);ga=arr(a['gamma']);be=arr(a['beta']);eps=a['epsilon'];n=len(X)
    mu=X.mean(0);xc=X-mu;var=(xc*xc).mean(0);inv=1/np.sqrt(var+eps);xh=xc*inv;y=xh*ga+be
    dxh=up*ga;dv=np.sum(dxh*xc*(-.5)*(var+eps)**(-1.5),axis=0);dm=np.sum(-dxh*inv,axis=0)+dv*np.mean(-2*xc,axis=0);dx=dxh*inv+dv*2*xc/n+dm/n
    full=arr(a['reference_X']);fm=full.mean(0);fv=np.mean((full-fm)**2,axis=0)
    return dict(mean=mu,variance=var,centered=xc,inverse_std=inv,xhat=xh,output=y,objective=np.sum(up*y),dxhat=dxh,dvariance=dv,dmean=dm,dx=dx,dgamma=np.sum(up*xh,axis=0),dbeta=up.sum(0),dx_column_sum=dx.sum(0),reference_mean=fm,reference_variance=fv,test_output=(arr(a['test_X'])-fm)/np.sqrt(fv+eps)*ga+be)
GROUPS={str(i):globals()['g'+str(i)] for i in range(1,16)}
