"""Two-head self-attention: exact batch/backprop trace and a small lookup task.
Run from project root with .qa/torch-env/Scripts/python.exe.
All numeric results are computed on CPU in float64; no downloads.
"""
from pathlib import Path
import argparse, copy, json, math
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/output/morning-attentionbase2026'
FIG=ROOT/'assets/experiments/morning-attentionbase2026'
OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
NAMES=['Wq','Wk','Wv','Wo']
def plain(x):
    if isinstance(x,torch.Tensor):return x.detach().cpu().tolist()
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [plain(v) for v in x]
    return x
def init_weights():
    arrays={
        'Wq':[[0,1,0,0],[0,0,1,0],[0,0,1,0],[0,1,0,0]],
        'Wk':[[0,1,0,.25],[0,0,1,0],[0,1,0,0],[0,0,1,-.25]],
        'Wv':[[0,0,0,1],[0,1,0,0],[0,0,0,1],[0,0,1,0]],
        'Wo':[[1,.1,0,0],[0,0,1,-.1]],
    }
    return {k:torch.tensor(v,dtype=torch.float64,requires_grad=True) for k,v in arrays.items()}
def forward(x,w,allowed,wrong_layout=False):
    b,n,d=x.shape;h=2;dh=2
    raw={a:x@w['W'+a].T for a in ['q','k','v']}
    if wrong_layout:
        heads={a:t.reshape(b,h,n,dh) for a,t in raw.items()}
    else:
        heads={a:t.reshape(b,n,h,dh).transpose(1,2) for a,t in raw.items()}
    q,k,v=[heads[a] for a in ['q','k','v']]
    raw_scores=q@k.transpose(-2,-1)/math.sqrt(dh)
    scores=raw_scores.masked_fill(~allowed[:,None,None,:],-float('inf'))
    a=torch.softmax(scores,dim=-1)
    head_out=a@v
    z=head_out.transpose(1,2).reshape(b,n,h*dh)
    y=z@w['Wo'].T
    return {'x':x,'raw_q':raw['q'],'raw_k':raw['k'],'raw_v':raw['v'],
            'q':q,'k':k,'v':v,'raw_scores':raw_scores,
            'weights':a,'head_out':head_out,'z':z,'y':y,
            'prediction':y[:,0,:]}
def objective(pred,target):
    return .5*((pred-target)**2).mean()
def manual_backward(trace,w,target):
    x=trace['x'];b,n,d=x.shape
    dy=torch.zeros_like(trace['y'])
    dy[:,0,:]=(trace['prediction']-target)/target.numel()
    dwo=dy.reshape(-1,2).T@trace['z'].reshape(-1,4)
    dz=dy@w['Wo']
    dh=dz.reshape(b,n,2,2).transpose(1,2)
    da=dh@trace['v'].transpose(-2,-1)
    dv=trace['weights'].transpose(-2,-1)@dh
    a=trace['weights']
    ds=a*(da-(da*a).sum(dim=-1,keepdim=True))
    dq=ds@trace['k']/math.sqrt(2)
    dk=ds.transpose(-2,-1)@trace['q']/math.sqrt(2)
    merged={k:v.transpose(1,2).reshape(b,n,4)
            for k,v in [('q',dq),('k',dk),('v',dv)]}
    grads={'W'+k:v.reshape(-1,4).T@x.reshape(-1,4)
           for k,v in merged.items()}
    grads['Wo']=dwo
    dx=sum(merged[a]@w['W'+a] for a in ['q','k','v'])
    dx_roles={a:merged[a]@w['W'+a] for a in ['q','k','v']}
    return {'dy':dy,'dz':dz,'dhead_out':dh,'dweights':da,'dscores':ds,
            'dq':dq,'dk':dk,'dv':dv,'parameter_gradients':grads,
            'dx':dx,'dx_roles':dx_roles}
def finite_difference(x,w,allowed,target,epsilon=1e-6):
    copied={k:v.detach().clone() for k,v in w.items()}
    def loss(xx,ww):
        return objective(forward(xx,ww,allowed)['prediction'],target).item()
    gradients={}
    with torch.no_grad():
        for name,p in copied.items():
            g=torch.zeros_like(p)
            for idx in np.ndindex(tuple(p.shape)):
                old=p[idx].item()
                p[idx]=old+epsilon;lp=loss(x,copied)
                p[idx]=old-epsilon;lm=loss(x,copied)
                p[idx]=old;g[idx]=(lp-lm)/(2*epsilon)
            gradients[name]=g
        xx=x.detach().clone();gx=torch.zeros_like(xx)
        for idx in np.ndindex(tuple(xx.shape)):
            old=xx[idx].item()
            xx[idx]=old+epsilon;lp=loss(xx,copied)
            xx[idx]=old-epsilon;lm=loss(xx,copied)
            xx[idx]=old;gx[idx]=(lp-lm)/(2*epsilon)
    return gradients,gx
def one_batch():
    x=torch.tensor([
        [[1,1,0,0],[0,1,0,1],[0,0,1,-1],[0,0,0,0]],
        [[1,0,1,0],[0,0,1,.5],[0,1,0,2],[0,0,0,-.5]]
    ],requires_grad=True)
    allowed=torch.tensor([[False,True,True,False],[False,True,True,True]])
    target=torch.tensor([[1,-1],[.5,2]])
    w=init_weights();t=forward(x,w,allowed)
    loss=objective(t['prediction'],target);loss.backward()
    auto={k:v.grad.detach().clone() for k,v in w.items()}
    auto_x=x.grad.detach().clone()
    with torch.no_grad():
        manual=manual_backward(t,w,target)
        finite,finite_x=finite_difference(x,w,allowed,target)
        sdpa=F.scaled_dot_product_attention(
            t['q'],t['k'],t['v'],
            attn_mask=allowed[:,None,None,:],dropout_p=0.0)
        updated={k:v-.2*auto[k] for k,v in w.items()}
        after=forward(x,updated,allowed)
        wrong=forward(x,w,allowed,wrong_layout=True)
        pad_allowed=allowed.clone();pad_allowed[0,3]=True
        pad_included=forward(x,w,pad_allowed)
        large_pad=x.detach().clone();large_pad[0,3]=torch.tensor([900.,-700.,500.,300.])
        ignored_large=forward(large_pad,w,allowed)
        unmasked_large=forward(large_pad,w,pad_allowed)
        # Move memory slots while retaining the query slot.
        perm=torch.tensor([0,2,1,3])
        moved=forward(x[:,perm],w,allowed[:,perm])
        checks={
            'manual_vs_autograd_parameters':{k:(manual['parameter_gradients'][k]-auto[k]).abs().max().item() for k in NAMES},
            'manual_vs_autograd_input':(manual['dx']-auto_x).abs().max().item(),
            'finite_vs_autograd_parameters':{k:(finite[k]-auto[k]).abs().max().item() for k in NAMES},
            'finite_vs_autograd_input':(finite_x-auto_x).abs().max().item(),
            'sdpa_vs_manual_head_outputs':(sdpa-t['head_out']).abs().max().item(),
            'memory_permutation_prediction':(moved['prediction']-t['prediction']).abs().max().item(),
            'masked_large_pad_prediction':(ignored_large['prediction']-t['prediction']).abs().max().item(),
            'masked_pad_input_gradient':auto_x[0,3].abs().max().item(),
            'softmax_score_gradient_row_sum':manual['dscores'].sum(-1).abs().max().item(),
        }
    return plain({
        'input_features':['is_query','key_A','key_B','value'],
        'query_labels':['request A','request B'],
        'token_labels':[['query A','A = 1','B = -1','PAD'],
                        ['query B','B = .5','A = 2','irrelevant = -.5']],
        'shape':{'X':[2,4,4],'Q_K_V':[2,2,4,2],'scores':[2,2,4,4],'Y':[2,4,2]},
        'allowed_keys':allowed,'target':target,'initial_parameters':w,
        'forward':t,'loss':loss,'loss_definition':'.5 * mean over 2 samples x 2 target coordinates',
        'manual_backward':manual,'autograd':auto,'input_autograd':auto_x,
        'finite_difference':finite,'input_finite_difference':finite_x,
        'finite_difference_epsilon':1e-6,'checks':checks,
        'one_update':{'optimizer':'SGD','learning_rate':.2,'parameters':updated,
                      'prediction':after['prediction'],'loss':objective(after['prediction'],target)},
        'faults':{
            'wrong_head_layout':{'q':wrong['q'],'prediction':wrong['prediction'],
                                'max_prediction_difference':(wrong['prediction']-t['prediction']).abs().max().item()},
            'include_zero_pad':{'prediction':pad_included['prediction'],
                               'query_weights':pad_included['weights'][:,:,0,:]},
            'include_large_pad':{'prediction':unmasked_large['prediction'],
                                'query_weights':unmasked_large['weights'][:,:,0,:]},
        }
    })
def dataset(seed,count):
    rng=np.random.default_rng(seed);xs=[];ys=[];masks=[];meta=[]
    for _ in range(count):
        a,b=rng.uniform(-2,2,2);req=int(rng.integers(0,2))
        slots=[('A',[0,1,0,float(a)]),('B',[0,0,1,float(b)])]
        has_junk=bool(rng.random()<.5)
        if has_junk:slots.append(('irrelevant',[0,0,0,float(rng.uniform(-2,2))]))
        order=rng.permutation(len(slots));slots=[slots[j] for j in order]
        rows=[[1,int(req==0),int(req==1),0]]+[v for _,v in slots]
        mask=[False]+[True]*len(slots)
        labels=['query']+[name for name,_ in slots]
        while len(rows)<4:rows.append([0,0,0,0]);mask.append(False);labels.append('PAD')
        xs.append(rows);ys.append([a,b] if req==0 else [b,a]);masks.append(mask)
        meta.append({'requested':'A' if req==0 else 'B','A':float(a),'B':float(b),
                     'slots':labels,'has_distractor':has_junk})
    return {'x':torch.tensor(xs),'target':torch.tensor(ys),
            'allowed':torch.tensor(masks),'meta':meta}
def evaluate(w,data,details=False):
    with torch.no_grad():
        t=forward(data['x'],w,data['allowed'])
        error=t['prediction']-data['target']
        out={'loss':objective(t['prediction'],data['target']).item(),
             'mse':(error**2).mean().item(),
             'rmse':torch.sqrt((error**2).mean()).item(),
             'mae':error.abs().mean().item(),
             'max_absolute_error':error.abs().max().item()}
        if details:
            out.update({'prediction':plain(t['prediction']),'target':plain(data['target']),
                        'query_attention':plain(t['weights'][:,:,0,:]),'meta':data['meta']})
        return out
def train_lookup():
    torch.manual_seed(20261111)
    data={name:dataset(seed,n) for name,seed,n in
          [('train',20261111,256),('validation',20261112,64),('test',20261113,128)]}
    w=init_weights()
    opt=torch.optim.SGD(list(w.values()),lr=.2,momentum=.9)
    generator=torch.Generator().manual_seed(20261114)
    initial_test=evaluate(w,data['test'],True)
    trace=[];best_value=float('inf');best_epoch=-1;best=None
    for epoch in range(401):
        if epoch>0:
            order=torch.randperm(256,generator=generator)
            for at in range(0,256,32):
                ids=order[at:at+32]
                opt.zero_grad(set_to_none=True)
                t=forward(data['train']['x'][ids],w,data['train']['allowed'][ids])
                objective(t['prediction'],data['train']['target'][ids]).backward()
                opt.step()
        tr=evaluate(w,data['train']);va=evaluate(w,data['validation'])
        if va['loss']<best_value:
            best_value=va['loss'];best_epoch=epoch
            best={k:v.detach().clone() for k,v in w.items()}
        if epoch%10==0 or epoch==1:
            trace.append({'epoch':epoch,'updates':epoch*8,'train':tr,'validation':va})
    final_train=evaluate(best,data['train'])
    final_validation=evaluate(best,data['validation'])
    final_test=evaluate(best,data['test'],True)
    # Baseline: read both named memory values without their query-dependent order.
    baseline=[]
    for m in data['test']['meta']:
        baseline.append([(m['A']+m['B'])/2]*2)
    baseline=torch.tensor(baseline)
    routing={}
    att=np.array(final_test['query_attention'])
    for head in range(2):
        buckets={'requested':[],'other':[],'irrelevant':[],'query':[],'PAD':[]}
        for i,m in enumerate(data['test']['meta']):
            for slot,label in enumerate(m['slots']):
                category=('requested' if label==m['requested'] else 'other') if label in ['A','B'] else label
                buckets[category].append(float(att[i,head,slot]))
        routing[str(head)]={k:{'mean':float(np.mean(v)),'count':len(v)} for k,v in buckets.items() if v}
    error=np.abs(np.array(final_test['prediction'])-np.array(final_test['target']))
    worst=np.argsort(error.max(axis=1))[-5:][::-1]
    permutation=torch.tensor([0,3,1,2])
    with torch.no_grad():
        base_t=forward(data['test']['x'],best,data['test']['allowed'])
        moved=forward(data['test']['x'][:,permutation],best,data['test']['allowed'][:,permutation])
        eq=(moved['prediction']-base_t['prediction']).abs().max().item()
        # A single declared counterfactual, same request/keys, A changes by +1.
        probe=dataset(20261115,1)
        probe['x'][0]=torch.tensor([[1,1,0,0],[0,1,0,.25],[0,0,1,-.75],[0,0,0,0]])
        probe['allowed'][0]=torch.tensor([False,True,True,False])
        before=forward(probe['x'],best,probe['allowed'])
        changed=probe['x'].clone();changed[0,1,3]+=1
        after=forward(changed,best,probe['allowed'])
    state={k:v.detach() for k,v in best.items()}
    torch.save({'parameters':state,'selected_epoch':best_epoch,
                'config':{'heads':2,'head_dim':2,'feature_dim':4}},OUT/'lookup-checkpoint.pt')
    return plain({
        'dataset':{'seeds':{'train':20261111,'validation':20261112,'test':20261113,'shuffle':20261114},
                   'counts':{'train':256,'validation':64,'test':128},
                   'value_range':[-2,2],'distractor_probability':.5,
                   'train_data':data['train'],'validation_data':data['validation'],'test_data':data['test']},
        'optimizer':{'name':'SGD','learning_rate':.2,'momentum':.9,'batch_size':32},
        'epochs':400,'total_parameter_updates':3200,'presentations':102400,
        'parameter_count':56,'selection':'lowest validation loss across epochs 0 through 400',
        'selected_epoch':best_epoch,'trace':trace,
        'initial_test':initial_test,'final_train':final_train,
        'final_validation':final_validation,'final_test':final_test,
        'final_parameters':best,'routing':routing,
        'mean_memory_baseline':{'test_mse':((baseline-data['test']['target'])**2).mean().item(),
                                'test_rmse':torch.sqrt(((baseline-data['test']['target'])**2).mean()).item()},
        'worst_test_rows':[{'row':int(i),'meta':data['test']['meta'][i],
                            'target':final_test['target'][i],
                            'prediction':final_test['prediction'][i],
                            'max_error':float(error[i].max()),
                            'attention':final_test['query_attention'][i]} for i in worst],
        'permutation_test':{'permutation':plain(permutation),'max_prediction_difference':eq},
        'counterfactual':{'before_input':probe['x'],'after_input':changed,
                          'before_prediction':before['prediction'],'after_prediction':after['prediction'],
                          'before_weights':before['weights'][:,:,0,:],'after_weights':after['weights'][:,:,0,:],
                          'expected_targets':[[.25,-.75],[1.25,-.75]]}
    })
def scale_probe():
    query=torch.tensor([1.,0.])
    key=torch.tensor([[1.,0.],[0.,1.],[1.,1.]])
    value=torch.tensor([[2.,0.],[0.,2.],[1.,1.]])
    target=torch.tensor([0.,2.])
    rows=[]
    for scale in [1/math.sqrt(2),1.,4.,16.]:
        scores=(query@key.T)*scale
        a=scores.softmax(-1);y=a@value
        dy=y-target;da=value@dy;ds=a*(da-(da*a).sum())
        jac=torch.diag(a)-a[:,None]*a[None,:]
        rows.append({'logit_multiplier':scale,'scores':scores,'weights':a,'output':y,
                     'loss':.5*((y-target)**2).sum(),'softmax_jacobian':jac,
                     'query_gradient':(ds@key)*scale})
    # To show true saturation, the largest logit is unique.
    saturated=[]
    for scale in [1.,4.,16.]:
        logits=torch.tensor([1.,0.,-.5])*scale
        a=logits.softmax(-1);jac=torch.diag(a)-a[:,None]*a[None,:]
        saturated.append({'multiplier':scale,'logits':logits,'weights':a,'jacobian_max_abs':jac.abs().max().item()})
    return plain({'hand_example':rows,'unique_maximum':saturated})
def collect():
    old=json.loads((ROOT/'experiments/output/attention/results.json').read_text(encoding='utf-8'))
    return {'experiment':'morning-attentionbase2026','date':'2026-11-11',
            'runtime':{'torch':torch.__version__,'numpy':np.__version__,'device':'cpu','dtype':'float64','threads':1},
            'one_batch':one_batch(),'training':train_lookup(),'scale_probe':scale_probe(),
            'previous_examples_source':'experiments/output/attention/results.json',
            'previous_example_keys':list(old['examples'])}
def make_plots(r):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import colors
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,
                         'axes.spines.top':False,'axes.spines.right':False,
                         'figure.facecolor':'white','savefig.facecolor':'white'})
    def save(fig,name):
        fig.savefig(FIG/name,dpi=160,bbox_inches='tight')
        plt.close(fig)
    def matrix(ax,values,title,rows=None,cols=None,limits=None,cmap='Blues',digits=3):
        a=np.array(values,dtype=float)
        cm=plt.get_cmap(cmap).copy();cm.set_bad('#d8dce1')
        kwargs={'vmin':limits[0],'vmax':limits[1]} if limits else {}
        im=ax.imshow(np.ma.masked_invalid(a),cmap=cm,aspect='auto',**kwargs)
        ax.set_title(title,pad=12)
        ax.set_xticks(range(a.shape[1]),cols or [str(i) for i in range(a.shape[1])])
        ax.set_yticks(range(a.shape[0]),rows or [str(i) for i in range(a.shape[0])])
        ax.set_xticks(np.arange(-.5,a.shape[1],1),minor=True)
        ax.set_yticks(np.arange(-.5,a.shape[0],1),minor=True)
        ax.grid(which='minor',color='white',linewidth=2)
        ax.tick_params(which='minor',bottom=False,left=False)
        for i,j in np.ndindex(a.shape):
            val=a[i,j]
            if not np.isfinite(val):label='MASK';color='#505860'
            else:
                label=f'{val:.{digits}f}' if digits else f'{val:g}'
                norm=im.norm(val)
                color='white' if (cmap=='Blues' and norm>.6) or (cmap=='RdBu_r' and (norm<.15 or norm>.85)) else '#172433'
            ax.text(j,i,label,ha='center',va='center',color=color,fontsize=10)
        return im
    b=r['one_batch'];f=b['forward'];g=b['manual_backward'];t=r['training']
    rows=b['token_labels'];features=['query?','key A','key B','value']
    fig,ax=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for i in range(2):
        matrix(ax[i],f['x'][i],f'Sample {i}: input X',rows[i],features,(-2,2),'RdBu_r',1)
    save(fig,'lookup-inputs.png')
    fig,ax=plt.subplots(1,3,figsize=(13,4.4),layout='constrained')
    for a,key,title in zip(ax,['raw_q','raw_k','raw_v'],['Q before head split','K before head split','V before head split']):
        matrix(a,f[key][0],title,rows[0],['H1:0','H1:1','H2:0','H2:1'],(-1.25,1.25),'RdBu_r',2)
    save(fig,'lookup-projections.png')
    fig,ax=plt.subplots(2,2,figsize=(11,6.6),layout='constrained')
    for i in range(2):
        s=np.array(f['raw_scores'])[i,:,0,:].copy()
        s[:,~np.array(b['allowed_keys'][i])]=np.nan
        matrix(ax[i,0],s,f'Sample {i}: masked query scores',['Head 1','Head 2'],rows[i],(-.9,.9),'RdBu_r')
        matrix(ax[i,1],np.array(f['weights'])[i,:,0,:],f'Sample {i}: query weights',['Head 1','Head 2'],rows[i],(0,1))
    save(fig,'lookup-attention.png')
    fig,ax=plt.subplots(1,2,figsize=(9,6.3),layout='constrained')
    labelrows=[f'H{h+1} / token {j}' for h in range(2) for j in range(4)]
    for a,arr,title in [(ax[0],f['q'][0],'reshape B,N,H,D; then transpose'),
                       (ax[1],b['faults']['wrong_head_layout']['q'][0],'Wrong: reshape directly to B,H,N,D')]:
        matrix(a,np.array(arr).reshape(8,2),title,labelrows,['feature 0','feature 1'],(0,1),digits=0)
    save(fig,'head-layout.png')
    good=np.array(f['weights'])[0,:,0,:]
    zero=np.array(b['faults']['include_zero_pad']['query_weights'])[0]
    large=np.array(b['faults']['include_large_pad']['query_weights'])[0]
    fig,ax=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
    for h in range(2):
        matrix(ax[h],np.stack([good[h],zero[h],large[h]]),f'Head {h+1}: query weights',
               ['PAD excluded','Zero PAD included','Large PAD included'],rows[0],(0,1))
    save(fig,'padding-weights.png')
    fig,ax=plt.subplots(2,2,figsize=(10,8),layout='constrained')
    for a,role in zip(ax.flat,['q','k','v','sum']):
        arr=g['dx'][0] if role=='sum' else g['dx_roles'][role][0]
        matrix(a,arr,'dX: all paths summed' if role=='sum' else f'dX through {role.upper()}',
               rows[0],features,(-.1,.1),'RdBu_r')
    save(fig,'gradient-paths.png')
    fig,ax=plt.subplots(2,2,figsize=(10,8),layout='constrained')
    for a,name in zip(ax.flat,NAMES):
        arr=g['parameter_gradients'][name]
        cols=['H1:0','H1:1','H2:0','H2:1'] if name=='Wo' else features
        matrix(a,arr,'Gradient of '+name,None,cols,(-.31,.31),'RdBu_r')
    save(fig,'parameter-gradients.png')
    unique=r['scale_probe']['unique_maximum']
    tied=[p for p in r['scale_probe']['hand_example'] if p['logit_multiplier'] in [1.,4.,16.]]
    fig,ax=plt.subplots(1,2,figsize=(10,4.4),layout='constrained')
    matrix(ax[0],[x['weights'] for x in unique],'Unique maximum: [1, 0, -0.5] x scale',
           ['x 1','x 4','x 16'],['Key 1','Key 2','Key 3'],(0,1),digits=6)
    matrix(ax[1],[x['weights'] for x in tied],'Tied maxima: [1, 0, 1] x scale',
           ['x 1','x 4','x 16'],['Key 1','Key 2','Key 3'],(0,1),digits=6)
    save(fig,'softmax-scale.png')
    tr=t['trace']
    fig,ax=plt.subplots(figsize=(9,4.7),layout='constrained')
    for key,c in [('train','#276c9c'),('validation','#db7239')]:
        ax.semilogy([z['epoch'] for z in tr],[z[key]['loss'] for z in tr],
                    label=key,color=c,linewidth=2)
    ax.scatter([t['selected_epoch']],[t['final_validation']['loss']],
               marker='*',s=160,color='#d4512b',zorder=5,label=f"selected epoch {t['selected_epoch']}")
    ax.set(xlabel='Epoch (8 parameter updates per epoch)',ylabel='0.5 x mean squared error',
           title='256 training rows; 64 independent validation rows')
    ax.grid(alpha=.2);ax.legend()
    save(fig,'lookup-training.png')
    target=np.array(t['final_test']['target'])
    initial=np.array(t['initial_test']['prediction']);pred=np.array(t['final_test']['prediction'])
    extent=max(2.1,float(np.abs(np.concatenate([target,initial,pred])).max())+.1)
    fig,ax=plt.subplots(1,2,figsize=(10,5.1))
    handles=[]
    for a,values,title in [(ax[0],initial,'Specified initialization'),(ax[1],pred,'Validation-selected checkpoint')]:
        for j,(label,c,marker) in enumerate([('Requested value','#276c9c','o'),('Other value','#db7239','x')]):
            sc=a.scatter(target[:,j],values[:,j],s=20,alpha=.65,color=c,marker=marker,label=label)
            if a is ax[0]:handles.append(sc)
        a.plot([-extent,extent],[-extent,extent],color='#77808a',linestyle='--',linewidth=1)
        a.set(xlim=(-extent,extent),ylim=(-extent,extent),xlabel='Target',ylabel='Prediction',title=title)
        a.set_aspect('equal');a.grid(alpha=.2)
    fig.legend(handles=handles,labels=['Requested value','Other value'],loc='lower center',ncol=2)
    fig.tight_layout(rect=(0,.07,1,1));save(fig,'lookup-predictions.png')
    def marginal_weights(field):
        a=np.array(t[field]['query_attention'])
        totals=np.zeros((2,3))
        for i,m in enumerate(t[field]['meta']):
            for slot,label in enumerate(m['slots']):
                cat=(0 if label==m['requested'] else 1) if label in ['A','B'] else (2 if label=='irrelevant' else None)
                if cat is not None:totals[:,cat]+=a[i,:,slot]
        return totals/len(a)
    initial_mean=marginal_weights('initial_test');final_mean=marginal_weights('final_test')
    fig,ax=plt.subplots(1,2,figsize=(10,4.8))
    for h in range(2):
        xx=np.arange(3)
        ax[h].bar(xx-.18,initial_mean[h],.36,label='Initial',color='#89b5d1')
        ax[h].bar(xx+.18,final_mean[h],.36,label='Trained',color='#db7239')
        for j,y in enumerate(final_mean[h]):ax[h].text(j+.18,y+.018,f'{y:.3f}',ha='center',fontsize=10)
        ax[h].set(xticks=xx,xticklabels=['Requested','Other','Distractor'],ylim=(0,1.1),
                  ylabel='Mean weight over all 128 test rows',title=f'Head {h+1}')
        ax[h].grid(axis='y',alpha=.2)
    fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',ncol=2)
    fig.tight_layout(rect=(0,.06,1,1));save(fig,'lookup-routing.png')
    old=json.loads((ROOT/'experiments/output/attention/results.json').read_text(encoding='utf-8'))
    p=old['examples']['same_word_positions']
    fig,ax=plt.subplots(1,2,figsize=(10,5.2),layout='constrained')
    for a,key,title in [(ax[0],'unpositioned_weights','Identical saw vectors'),
                        (ax[1],'positioned_weights','Add distinct position vectors')]:
        matrix(a,p[key],title,['I','saw (1)','a','saw (2)'],
               ['I','saw (1)','a','saw (2)'],(0,.75),digits=3)
        a.set(xlabel='Key',ylabel='Query')
    save(fig,'saw-position.png')
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--plots-only',action='store_true')
    args=parser.parse_args()
    if args.plots_only:r=json.loads((OUT/'results.json').read_text(encoding='utf-8'))
    else:
        r=collect();(OUT/'results.json').write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    make_plots(r)
    print(json.dumps({'result':str((OUT/'results.json').relative_to(ROOT)),
                      'batch_loss':r['one_batch']['loss'],'after_update_loss':r['one_batch']['one_update']['loss'],
                      'gradient_checks':r['one_batch']['checks'],
                      'selected_epoch':r['training']['selected_epoch'],
                      'initial_test_rmse':r['training']['initial_test']['rmse'],
                      'final_test_rmse':r['training']['final_test']['rmse'],
                      'routing':r['training']['routing']},ensure_ascii=False))
