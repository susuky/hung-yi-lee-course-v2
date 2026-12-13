"""Backpropagation, Fall 2017: small, executable numerical examples.
Run: python backprop_lab.py
Requires: numpy, matplotlib.
All inputs are local and fixed. Outputs are written beside this file.
"""
from pathlib import Path
import csv, itertools, json
import numpy as np

OUT=Path(__file__).resolve().parent

def sigmoid(z):
    z=np.asarray(z,dtype=np.float64)
    ans=np.empty_like(z)
    pos=z>=0
    ans[pos]=1/(1+np.exp(-z[pos]))
    ez=np.exp(z[~pos]);ans[~pos]=ez/(1+ez)
    return ans

def scalar_difference(fn, value, h=1e-6):
    return float((fn(value+h)-fn(value-h))/(2*h))

def initial_parameters():
    return {
        'W1':np.array([[.4,-.2],[-.3,.5],[.2,.1]],dtype=float),
        'b1':np.array([.1,-.1,.05],dtype=float),
        'W2':np.array([[.3,-.4,.2],[-.2,.1,.5]],dtype=float),
        'b2':np.array([-.05,.1],dtype=float),
    }

def forward(p,x,target):
    z1=p['W1']@x+p['b1'];a1=sigmoid(z1)
    z2=p['W2']@a1+p['b2'];y=sigmoid(z2)
    cost=float(np.sum((y-target)**2))
    return dict(z1=z1,a1=a1,z2=z2,y=y,cost=cost)

def backward(p,x,target,cache=None):
    c=forward(p,x,target) if cache is None else cache
    d2=2*(c['y']-target)*c['y']*(1-c['y'])
    branches=p['W2'].T*d2[None,:]
    d1=branches.sum(axis=1)*c['a1']*(1-c['a1'])
    grads={'W1':np.outer(d1,x),'b1':d1.copy(),
           'W2':np.outer(d2,c['a1']),'b2':d2.copy()}
    return dict(delta2=d2,branch_contributions=branches,
                upstream_a1=branches.sum(axis=1),delta1=d1,grads=grads)

def batch_forward_backward(p,X,targets):
    """Columns are examples. Loss: mean over examples, sum over outputs."""
    N=X.shape[1]
    z1=p['W1']@X+p['b1'][:,None];A1=sigmoid(z1)
    z2=p['W2']@A1+p['b2'][:,None];Y=sigmoid(z2)
    cost=float(np.sum((Y-targets)**2)/N)
    D2=2*(Y-targets)*Y*(1-Y)/N
    D1=(p['W2'].T@D2)*A1*(1-A1)
    grads={'W1':D1@X.T,'b1':D1.sum(axis=1),
           'W2':D2@A1.T,'b2':D2.sum(axis=1)}
    return dict(cost=cost,z1=z1,A1=A1,z2=z2,Y=Y,D2=D2,D1=D1,grads=grads)

def single_neuron():
    x=np.array([2.,-1.]);w=np.array([.25,.5]);b=0.;target=1.;eta=.1
    z=float(w@x+b);y=float(sigmoid(z));delta=2*(y-target)*y*(1-y)
    grads=np.r_[delta*x,delta]
    updated=np.r_[w,b]-eta*grads
    znew=float(updated[:2]@x+updated[2]);ynew=float(sigmoid(znew))
    return dict(x=x,w=w,b=b,target=target,z=z,y=y,cost=(y-target)**2,
                delta=delta,grads=grads,eta=eta,updated=updated,z_new=znew,
                y_new=ynew,cost_new=(ynew-target)**2)

def chain_example():
    w=.5;x=w*w;y=2*x+1;z=y**3
    local=[2*w,2.,3*y*y]
    analytic=float(np.prod(local))
    numeric=scalar_difference(lambda u:(2*u*u+1)**3,w)
    return dict(w=w,x=x,y=y,z=z,local_derivatives=local,
                derivative=analytic,finite_difference=numeric)

def rectangular_network():
    p=initial_parameters();x=np.array([1.,-2.]);target=np.array([1.,0.])
    c=forward(p,x,target);b=backward(p,x,target,c)
    rows=[]
    for key,param in p.items():
        for index in np.ndindex(param.shape):
            plus={k:v.copy() for k,v in p.items()}
            minus={k:v.copy() for k,v in p.items()}
            plus[key][index]+=1e-6;minus[key][index]-=1e-6
            fd=(forward(plus,x,target)['cost']-forward(minus,x,target)['cost'])/(2e-6)
            analytic=float(b['grads'][key][index])
            rows.append(dict(parameter=key,index=list(index),analytic=analytic,
                             finite_difference=float(fd),absolute_error=abs(analytic-fd)))
    eta=.5
    new={k:p[k]-eta*b['grads'][k] for k in p}
    after=forward(new,x,target)
    wrong_d1=(new['W2'].T@b['delta2'])*c['a1']*(1-c['a1'])
    wrong_W1=np.outer(wrong_d1,x)
    return dict(parameters=p,x=x,target=target,forward=c,backward=b,
                gradient_table=rows,max_absolute_error=max(r['absolute_error'] for r in rows),
                eta=eta,updated_parameters=new,after_update=after,
                premature_update=dict(delta1=wrong_d1,W1_gradient=wrong_W1,
                  maximum_gradient_change=float(np.max(np.abs(wrong_W1-b['grads']['W1'])))))

def branch_and_partial():
    u=1.;a=u*u;z1=3*a;z2=-2*a
    contributions=[2*z1*3,2*(-2)]
    # The first partial keeps v independent; the total derivative follows v=2u.
    u2=2.;v=2*u2
    du=2*u2*v+v*v;dv=u2*u2+2*u2*v
    return dict(branch=dict(u=u,a=a,z1=z1,z2=z2,cost=z1*z1+2*z2,
      contributions_to_a=contributions,gradient_a=sum(contributions),
      gradient_u=sum(contributions)*2*u,
      finite_difference=scalar_difference(lambda t:9*t**4-4*t**2,u)),
      partial_total=dict(u=u2,v=v,partial_u=du,partial_v=dv,dv_du=2.,
      total=du+dv*2,finite_difference=scalar_difference(lambda t:6*t**3,u2)))

def shared_parameter():
    w=.7;b=.1;x1=.4;x2=-.2;target=.3
    def f(w,b):
        h1=float(np.tanh(w*x1+b));h2=float(np.tanh(w*h1+x2+b))
        return h1,h2,.5*(h2-target)**2
    h1,h2,cost=f(w,b)
    d2=(h2-target)*(1-h2*h2)
    d1=d2*w*(1-h1*h1)
    terms=[d1*x1,d2*h1]
    return dict(w=w,b=b,x1=x1,x2=x2,target=target,h1=h1,h2=h2,cost=cost,
      delta2=d2,delta1=d1,weight_terms=terms,weight_gradient=sum(terms),
      bias_gradient=d1+d2,weight_finite_difference=scalar_difference(lambda v:f(v,b)[2],w),
      bias_finite_difference=scalar_difference(lambda v:f(w,v)[2],b),
      last_use_only=terms[1],average_of_two_copies=sum(terms)/2)

def batch_example():
    p=initial_parameters()
    X=np.array([[1.,.5,-1.],[-2.,.25,1.5]])
    target=np.array([[1.,0.,1.],[0.,1.,0.]])
    full=batch_forward_backward(p,X,target)
    individual=[backward(p,X[:,i],target[:,i])['grads'] for i in range(3)]
    average={k:sum(d[k] for d in individual)/3 for k in p}
    first=batch_forward_backward(p,X[:,:2],target[:,:2])
    last=batch_forward_backward(p,X[:,2:],target[:,2:])
    weighted={k:(2*first['grads'][k]+last['grads'][k])/3 for k in p}
    wrong={k:(first['grads'][k]+last['grads'][k])/2 for k in p}
    maxerr=lambda g:float(max(np.max(np.abs(full['grads'][k]-g[k])) for k in p))
    return dict(X=X,targets=target,full=full,single_mean_error=maxerr(average),
      weighted_microbatch_error=maxerr(weighted),equal_microbatch_error=maxerr(wrong),
      weighted_microbatch_gradients=weighted,equal_microbatch_gradients=wrong,
      batch_sizes=[2,1])

def loss_examples():
    zs=np.array([-8.,-2.,0.,2.,8.]);p=sigmoid(zs)
    table=[dict(z=float(z),p=float(y),mse=float((y-1)**2),
      mse_gradient=float(2*(y-1)*y*(1-y)),bce=float(np.logaddexp(0,z)-z),
      bce_gradient=float(y-1)) for z,y in zip(zs,p)]
    logits=np.array([1.2,-.4,.7]);q=np.array([.2,.3,.5])
    shift=logits-np.max(logits);logp=shift-np.log(np.exp(shift).sum());probs=np.exp(logp)
    J=np.diag(probs)-np.outer(probs,probs)
    chain=J.T@(-q/probs);short=probs-q
    fd=[]
    for i in range(3):
        def fn(v):
            zz=logits.copy();zz[i]=v
            zz=zz-zz.max()
            return float(-q@(zz-np.log(np.exp(zz).sum())))
        fd.append(scalar_difference(fn,logits[i]))
    return dict(binary=table,softmax=dict(logits=logits,target=q,probabilities=probs,
      jacobian=J,cost=float(-q@logp),via_chain_rule=chain,gradient=short,
      finite_difference=fd,max_difference=float(np.max(np.abs(chain-short)))),
      extreme_bce=[dict(z=z,target=target,loss=float(np.logaddexp(0,z)-target*z))
                   for z,target in [(1000.,0.),(1000.,1.),(-1000.,0.),(-1000.,1.)]])

def original_mirror():
    W=np.array([[14.2,-3.6,7.2,-7.2,3.6,-14.2],
                [-14.2,3.6,-7.1,7.1,-3.6,14.2]])
    b=np.array([-1.1,-1.1]);v=np.array([-8.8,-8.8]);c=6.4
    X=np.array(list(itertools.product([0.,1.],repeat=6)))
    H=sigmoid(X@W.T+b);Y=sigmoid(H@v+c)
    target=np.all(X==X[:,::-1],axis=1).astype(int)
    rows=[dict(bits=''.join(str(int(v)) for v in xx),target=int(t),
        hidden_left=float(h[0]),hidden_right=float(h[1]),output=float(y),
        prediction=int(y>=.5)) for xx,t,h,y in zip(X,target,H,Y)]
    positive=Y[target==1];negative=Y[target==0]
    return dict(source='Rumelhart, Hinton, Williams (1986), Fig. 1, rounded published weights',
      mode='forward evaluation of all 64 inputs; no retraining',weights=W,bias=b,
      output_weights=v,output_bias=c,rows=rows,correct=int(np.sum((Y>=.5)==target)),
      examples=64,symmetric_count=int(target.sum()),symmetric_output_range=[float(positive.min()),float(positive.max())],
      asymmetric_output_range=[float(negative.min()),float(negative.max())],
      selected=[r for r in rows if r['bits'] in ['101101','101001','000000','111111']])

def to_plain(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:to_plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [to_plain(v) for v in x]
    return x

def run_all():
    results=dict(single_neuron=single_neuron(),chain=chain_example(),
      network=rectangular_network(),branch_and_partial=branch_and_partial(),
      shared=shared_parameter(),batch=batch_example(),losses=loss_examples(),mirror=original_mirror())
    # Numerical checks target independent derivative calculations and source figure behavior.
    n=results['network'];s=results['shared'];b=results['batch'];sm=results['losses']['softmax']
    assert n['max_absolute_error']<1e-8
    assert n['after_update']['cost']<n['forward']['cost']
    assert abs(s['weight_gradient']-s['weight_finite_difference'])<1e-8
    assert abs(s['bias_gradient']-s['bias_finite_difference'])<1e-8
    assert b['single_mean_error']<1e-12 and b['weighted_microbatch_error']<1e-12
    assert b['equal_microbatch_error']>1e-5
    assert np.max(np.abs(sm['gradient']-np.array(sm['finite_difference'])))<1e-8
    assert results['mirror']['correct']==64
    return results

def save_artifacts(results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'results.json').write_text(json.dumps(to_plain(results),ensure_ascii=False,indent=2),encoding='utf-8')
    for name,rows in [('gradient-table',results['network']['gradient_table']),('mirror-64',results['mirror']['rows'])]:
        with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(to_plain(rows))
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(10,4.4),layout='constrained')
    rows=results['mirror']['rows'];xx=np.arange(64);ys=np.array([r['output'] for r in rows]);target=np.array([r['target'] for r in rows])
    for val,color,label in [(0,'#776e66','Asymmetric (56)'),(1,'#16706f','Mirror symmetric (8)')]:
        m=target==val;ax.scatter(xx[m],ys[m],s=42,c=color,label=label)
    ax.axhline(.5,color='#b45309',linestyle='--',linewidth=1,label='Decision threshold 0.5')
    ax.set(xlabel='Binary input index (000000 to 111111)',ylabel='Output',ylim=(-.03,1.03),title='1986 Fig. 1: all 64 inputs, published rounded weights')
    ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.19));fig.savefig(OUT/'mirror-outputs.png',dpi=150);plt.close(fig)
    z=np.linspace(-8,8,321);p=sigmoid(z)
    fig,ax=plt.subplots(figsize=(9,4.6),layout='constrained')
    ax.plot(z,2*(p-1)*p*(1-p),label='Squared error: 2(p - 1)p(1 - p)',color='#16706f',linewidth=2.3)
    ax.plot(z,p-1,label='Binary cross entropy: p - 1',color='#b45309',linewidth=2.3)
    ax.set(xlabel='Logit z',ylabel='dC / dz',title='Same sigmoid output, target = 1; different loss gradients')
    ax.legend();fig.savefig(OUT/'loss-gradients.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.8),layout='constrained')
    terms=results['network']['backward']['branch_contributions'];loc=np.arange(3)
    ax.bar(loc-.18,terms[:,0],width=.36,label='Through output 1',color='#16706f')
    ax.bar(loc+.18,terms[:,1],width=.36,label='Through output 2',color='#b45309')
    ax.scatter(loc,terms.sum(axis=1),c='#27272a',marker='D',s=50,label='Sum before local sigmoid slope',zorder=3)
    ax.axhline(0,color='#737373',linewidth=.8);ax.set(xticks=loc,xticklabels=['Hidden 1','Hidden 2','Hidden 3'],ylabel='Contribution to dC / da1',title='Add all downstream paths before applying the local slope')
    ax.legend();fig.savefig(OUT/'branch-contributions.png',dpi=150);plt.close(fig)

if __name__=='__main__':
    result=run_all();save_artifacts(result)
    print(json.dumps(to_plain(result),ensure_ascii=False,indent=2))
