"""可重算的 Theano 2015 DNN／scan 算例。Python 3 + NumPy。
原課公式與新增固定輸入並列；不需要安裝 Theano。
"""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent

def sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-x))

def plain(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, dict): return {k: plain(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)): return [plain(v) for v in x]
    return x

def basics():
    A=np.array([[1.,2.],[3.,4.]])
    B=np.array([[2.,4.],[6.,8.]])
    C=np.array([[1.,2.],[3.,4.],[5.,6.]])
    return dict(input=dict(x=-2.,x1=2.,x2=4.,A=A,B=B,C=C),
      square=4.,square_gradient=-4.,multiple_outputs=[8.,6.],
      product_gradient=[4.,2.],elementwise=A*B,matrix=C@B,
      scalar_sum=float(np.sum(A*B)),scalar_sum_gradient=B,
      original_dnn_parameters=2*1000+1000+1000*1000+1000+1000+1,
      original_rnn_parameters=2*100+100*100+100+100+1,
      original_gpu_seconds=[21.249996,21.045571,.843893],
      original_observed_ratio=21.249996/.843893,
      matrix_bytes_float32=10000*10000*4,matrix_bytes_float64=10000*10000*8)

def neuron_training(x=(1.,-1.),target=1.,w0=(-1.,1.),b0=0.,eta=.1,steps=100):
    x=np.asarray(x,dtype=float);w=np.asarray(w0,dtype=float).copy();b=float(b0)
    states=[];updates=[]
    for k in range(steps+1):
        z=float(w@x+b);y=float(sigmoid(z));cost=(y-target)**2
        states.append(dict(step=k,w=w.copy(),b=b,z=z,y=y,cost=cost))
        if k==steps:break
        dz=2*(y-target)*y*(1-y);dw=dz*x;db=dz
        updates.append(dict(step=k+1,dz=dz,dw=dw,db=db))
        w=w-eta*dw;b=b-eta*db
    return dict(input=dict(x=x,target=target,w0=w0,b0=b0,eta=eta,steps=steps),states=states,updates=updates)

def shared_updates():
    p,q,eta=2.,3.,.1
    gp,gq=q,p
    correct=[p-eta*gp,q-eta*gq]
    sequential=[correct[0],q-eta*correct[0]]
    return dict(input=dict(p=p,q=q,eta=eta,cost="p*q"),
        output_before_update=p*q,gradient=[gp,gq],
        simultaneous=correct,sequential_recomputed_gradient=sequential,
        swap_old_state=[q,p],
        shared_neuron=dict(w_before=[1.,1.],w_after=[0.,0.],b=0.,output_after_set=.5))

def xor_forward_backward(params=None,x=(0.,1.),target=1.):
    if params is None:params={'W':np.array([[.2,-.4],[.7,.1]]),'bh':np.array([.1,-.2]),'v':np.array([.5,-.3]),'bo':np.array(.2)}
    p={k:np.asarray(v,dtype=float).copy() for k,v in params.items()};x=np.asarray(x,dtype=float)
    z=p['W']@x+p['bh'];h=sigmoid(z);o=float(p['v']@h+p['bo']);y=float(sigmoid(o))
    loss=float(np.logaddexp(0.,o)-target*o)
    do=y-target;dh=do*p['v'];dz=dh*h*(1-h)
    g={'W':np.outer(dz,x),'bh':dz,'v':do*h,'bo':np.asarray(do)}
    return p,dict(x=x,target=target,hidden_pre=z,hidden=h,output_pre=o,output=y,bce=loss,
      output_pre_gradient=do,hidden_gradient=dh,hidden_pre_gradient=dz,gradients=g)

def xor_example():
    p,t=xor_forward_backward();eta=.01
    return dict(input=dict(params=p,x=t['x'],target=t['target'],eta=eta),trace=t,
        after_update={k:p[k]-eta*t['gradients'][k] for k in p})

def minibatch():
    X=np.array([[1.,0.,-1.],[.5,1.,2.]])
    W=np.array([[.2,-.3],[.4,.1]]);b=np.array([.1,-.2])
    target=np.array([[1.,0.,1.],[0.,1.,0.]])
    Z=W@X+b[:,None];Y=sigmoid(Z);E=Y-target;B=X.shape[1]
    dY=2*E/B;dZ=dY*Y*(1-Y);dW=dZ@X.T;db=dZ.sum(axis=1);eta=.1
    return dict(input=dict(X=X,W=W,b=b,target=target,eta=eta),
        shapes=dict(X=list(X.shape),W=list(W.shape),b=[2],broadcast_bias=[2,1],Y=list(Y.shape)),
        WX=W@X,Z=Z,Y=Y,residual=E,squared_sum=float((E**2).sum()),
        cost_per_sample=float((E**2).sum()/B),mean_over_all_entries=float((E**2).mean()),
        dY=dY,dZ=dZ,dW=dW,db=db,after_W=W-eta*dW,after_b=b-eta*db,
        duplicated_batch_same_cost=float(np.tile(E,(1,2)).__pow__(2).sum()/(2*B)))

def relu():
    z=np.array([-2.,-.5,0.,.5,2.])
    return dict(z=z,switch=np.where(z<0,0.,z),maximum=np.maximum(z,0.),
      multiply=z*(z>0),lab_gradient=np.where(z>0,1.,0.),
      zero_note="此處採0作為原點的反傳值；z=0的ReLU沒有唯一導數。")

def rnn_scalar(params=None,x=(1.,-1.,.5),targets=(.3,.8,.2),a0=.2,last_only=False,last_target=1.2):
    if params is None:params=dict(wi=.4,wh=.3,bh=-.1,wo=1.2,bo=.05)
    p=dict(params);x=np.asarray(x,dtype=float);targets=np.asarray(targets,dtype=float)
    h=[float(a0)];z=[];y=[]
    for v in x:
        z.append(p['wi']*v+p['wh']*h[-1]+p['bh'])
        h.append(float(sigmoid(z[-1])));y.append(p['wo']*h[-1]+p['bo'])
    h=np.asarray(h);y=np.asarray(y);z=np.asarray(z)
    dy=2*(y-targets)
    if last_only:dy[:]=0.;dy[-1]=2*(y[-1]-last_target)
    cost=(y[-1]-last_target)**2 if last_only else np.sum((y-targets)**2)
    dz=np.zeros(len(x));hidden_total=np.zeros(len(x));future=0.
    contributions=[]
    grads={k:0. for k in p}
    for t in range(len(x)-1,-1,-1):
        hidden_total[t]=dy[t]*p['wo']+future
        dz[t]=hidden_total[t]*h[t+1]*(1-h[t+1])
        c=dict(wi=dz[t]*x[t],wh=dz[t]*h[t],bh=dz[t],wo=dy[t]*h[t+1],bo=dy[t])
        contributions.append(dict(time=t+1,**c))
        for k in grads:grads[k]+=c[k]
        future=dz[t]*p['wh']
    local_dz=dy*p['wo']*h[1:]*(1-h[1:])
    local_only=dict(wi=float(local_dz@x),wh=float(local_dz@h[:-1]),bh=float(local_dz.sum()),
      wo=float(dy@h[1:]),bo=float(dy.sum()))
    return dict(input=dict(params=p,x=x,targets=targets,a0=a0,last_only=last_only,last_target=last_target),
      z=z,hidden_with_initial=h,output=y,cost=float(cost),dy=dy,hidden_total_gradient=hidden_total,dz=dz,
      parameter_contributions=sorted(contributions,key=lambda r:r['time']),gradients=grads,
      initial_hidden_gradient=future,local_detached_previous_hidden_gradient=local_only,
      after_eta_01={k:p[k]-.1*grads[k] for k in p})

def rnn_examples():
    return dict(all_times=rnn_scalar(),last_only=rnn_scalar(last_only=True),
      singleton_softmax=dict(logits=[-.3,0.,1.2,5.],outputs=[1.,1.,1.,1.],derivatives=[0.,0.,0.,0.]))

def masked_batch():
    X=np.array([[1.,4.],[2.,5.],[3.,99.]])
    mask=np.array([[1.,1.],[1.,1.],[1.,0.]])
    alpha=.5;h=np.zeros(2);hs=[];raws=[]
    for x,m in zip(X,mask):
        raw=alpha*h+x;h=m*raw+(1-m)*h
        raws.append(raw.copy());hs.append(h.copy())
    hs=np.asarray(hs)
    backward=np.zeros_like(X);h=np.zeros(2)
    for t in range(len(X)-1,-1,-1):
        raw=alpha*h+X[t];h=mask[t]*raw+(1-mask[t])*h
        backward[t]=h
    unmasked=np.zeros(2);bad=[]
    for x in X:unmasked=alpha*unmasked+x;bad.append(unmasked.copy())
    # Additional pedagogical example: loss average over five real positions.
    target=np.zeros_like(hs)
    masked_loss=float(np.sum(mask*(hs-target)**2)/mask.sum())
    return dict(input=dict(X=X,mask=mask,lengths=[3,2],alpha=alpha),
      candidate_states=raws,forward=hs,backward_aligned=backward,
      bidirectional=np.stack([hs,backward],axis=-1),last_valid=hs[[2,1],[0,1]],
      unmasked=bad,masked_position_loss=masked_loss,valid_positions=int(mask.sum()))

def adding():
    vals=np.array([.5,.3,.1,.2,.9,.8]);mark=np.array([0.,1.,0.,0.,1.,0.])
    selected=vals*mark;running=np.cumsum(selected)
    return dict(input=dict(values=vals,marker=mark),selected=selected,running_sum=running,
       target=float(running[-1]),data_rule=dict(min_length=50,max_length_exclusive=55,lengths=[50,51,52,53,54],
       length50_first_marker_indices=list(range(5)),length50_second_marker_indices=list(range(25,50))),
       population_constant_mean=1.,population_constant_mse=1/6)

def evaluate():
    return plain(dict(basics=basics(),neuron=neuron_training(),updates=shared_updates(),
      xor=xor_example(),minibatch=minibatch(),relu=relu(),rnn=rnn_examples(),
      masked_batch=masked_batch(),adding=adding()))

if __name__=='__main__':
    r=evaluate();(ROOT/'results.json').write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'groups':list(r),'neuron_initial':r['neuron']['states'][0],'neuron_final':r['neuron']['states'][-1],
      'xor':r['xor']['trace'],'minibatch_cost':r['minibatch']['cost_per_sample'],
      'rnn_full_gradient':r['rnn']['all_times']['gradients'],'rnn_last_gradient':r['rnn']['last_only']['gradients']},ensure_ascii=False,indent=2))
