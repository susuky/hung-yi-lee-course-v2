"""Small float64 calculations for the 2015 fall attention lecture.

All vectors are row vectors unless a function explicitly returns a column.
Inputs and every intermediate used by the lessons are serialized by build_results.
"""
from __future__ import annotations
import math
import numpy as np

def arr(x):
    return np.asarray(x, dtype=np.float64)

def sigmoid(x):
    x=arr(x)
    return np.exp(-np.logaddexp(0., -x))

def softmax(x, axis=-1):
    x=arr(x); z=x-np.max(x,axis=axis,keepdims=True); q=np.exp(z)
    return q/q.sum(axis=axis,keepdims=True)

def logsoftmax(x, axis=-1):
    x=arr(x); z=x-np.max(x,axis=axis,keepdims=True)
    return z-np.log(np.exp(z).sum(axis=axis,keepdims=True))

def softmax_backward(p, dp):
    p=arr(p); dp=arr(dp)
    return p*(dp-np.sum(p*dp,axis=-1,keepdims=True))

def ce(logits, target):
    lp=logsoftmax(logits)
    return float(-lp[int(target)]), np.exp(lp)

def first_max(x, atol=1e-12):
    x=arr(x); return int(np.flatnonzero(x >= np.max(x)-atol)[0])

def jsonable(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, dict): return {str(k):jsonable(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)): return [jsonable(v) for v in x]
    return x

def cosine_scores(q, K):
    q=arr(q); K=arr(K)
    qn=np.linalg.norm(q); kn=np.linalg.norm(K,axis=1)
    return (K@q)/(kn*qn)

def cosine_backward(q,K,de):
    q=arr(q); K=arr(K); de=arr(de)
    qn=np.linalg.norm(q); kn=np.linalg.norm(K,axis=1); s=cosine_scores(q,K)
    dq=np.sum(de[:,None]*(K/(kn*qn)[:,None]-s[:,None]*q/(qn*qn)),axis=0)
    dK=de[:,None]*(q/(kn*qn)[:,None]-s[:,None]*K/(kn*kn)[:,None])
    return dq,dK

def attention(q,K,V,beta=1.):
    q=arr(q); K=arr(K); V=arr(V)
    scores=float(beta)*(K@q); alpha=softmax(scores); context=alpha@V
    return {'scores':scores,'alpha':alpha,'context':context}

def attention_backward(q,K,V,alpha,dc,beta=1.):
    q=arr(q); K=arr(K); V=arr(V); alpha=arr(alpha); dc=arr(dc)
    dp=V@dc; de=softmax_backward(alpha,dp)
    return {'dcontext':dc,'dalpha':dp,'dscores':de,
            'dq':float(beta)*(K.T@de),
            'dK':float(beta)*np.outer(de,q),'dV':np.outer(alpha,dc),
            'dbeta':float(de@(K@q))}

def additive(q,K,Wq,Wk,b,v):
    q,K,Wq,Wk,b,v=map(arr,[q,K,Wq,Wk,b,v])
    pre=K@Wk+q@Wq+b
    hidden=np.tanh(pre); scores=hidden@v
    return {'preactivation':pre,'hidden':hidden,'scores':scores,'alpha':softmax(scores)}

def additive_backward(q,K,Wq,Wk,b,v,hidden,de):
    q,K,Wq,Wk,b,v,hidden,de=map(arr,[q,K,Wq,Wk,b,v,hidden,de])
    dz=de[:,None]*v*(1-hidden*hidden)
    return {'dv':hidden.T@de,'db':dz.sum(0),'dWk':K.T@dz,
            'dWq':np.outer(q,dz.sum(0)),'dK':dz@Wk.T,
            'dq':dz.sum(0)@Wq.T,'dpreactivation':dz}

def attention_loss(q,K,V,W,b,target,beta=1.):
    W,b=map(arr,[W,b]); f=attention(q,K,V,beta)
    logits=f['context']@W+b; loss,p=ce(logits,target)
    dy=p.copy();dy[int(target)]-=1
    back=attention_backward(q,K,V,f['alpha'],dy@W.T,beta)
    back.update(dW=np.outer(f['context'],dy),db=dy)
    return {**f,'logits':logits,'probabilities':p,'loss':loss,'gradients':back}

def tanh_decoder(X,K,V,h0,Wx,Wh,Wc,b,Wo,bo,targets):
    X,K,V,h0,Wx,Wh,Wc,b,Wo,bo=map(arr,[X,K,V,h0,Wx,Wh,Wc,b,Wo,bo])
    h=h0.copy(); rows=[]; loss=0.
    for t,x in enumerate(X):
        a=attention(h,K,V); hp=h.copy()
        z=x@Wx+hp@Wh+a['context']@Wc+b
        h=np.tanh(z); logits=h@Wo+bo; ell,p=ce(logits,targets[t]);loss+=ell
        rows.append({'time':t,'previous_hidden':hp,'input':x,'attention':a,
                     'preactivation':z,'hidden':h.copy(),'logits':logits,
                     'probabilities':p,'target':int(targets[t]),'loss':ell})
    grad={k:np.zeros_like(v) for k,v in
          [('Wx',Wx),('Wh',Wh),('Wc',Wc),('b',b),('Wo',Wo),('bo',bo),('K',K),('V',V),('X',X)]}
    dhnext=np.zeros_like(h0); reverse=[]
    for t in range(len(X)-1,-1,-1):
        r=rows[t];dy=r['probabilities'].copy();dy[r['target']]-=1.
        grad['Wo']+=np.outer(r['hidden'],dy);grad['bo']+=dy
        dh=dy@Wo.T+dhnext;dz=dh*(1-r['hidden']**2)
        grad['Wx']+=np.outer(X[t],dz);grad['Wh']+=np.outer(r['previous_hidden'],dz)
        grad['Wc']+=np.outer(r['attention']['context'],dz);grad['b']+=dz
        grad['X'][t]=dz@Wx.T
        ba=attention_backward(r['previous_hidden'],K,V,r['attention']['alpha'],dz@Wc.T)
        grad['K']+=ba['dK'];grad['V']+=ba['dV'];dhnext=dz@Wh.T+ba['dq']
        reverse.append({'time':t,'dlogits':dy,'dhidden':dh,'dpreactivation':dz,
                        'attention_backward':ba,'dprevious_hidden':dhnext.copy()})
    grad['h0']=dhnext
    return {'steps':rows,'total_loss':loss,'gradients':grad,'backward_steps':reverse}

def simple_rnn(X,Wx,Wh,b,h0):
    X,Wx,Wh,b,h0=map(arr,[X,Wx,Wh,b,h0]);h=h0.copy();rows=[]
    for x in X:
        z=x@Wx+h@Wh+b;h=np.tanh(z);rows.append({'preactivation':z,'hidden':h.copy()})
    return rows

def birnn(X,forward,backward):
    X=arr(X)
    f=simple_rnn(X,**forward);b_rev=simple_rnn(X[::-1],**backward)
    b=list(reversed(b_rev))
    return {'forward':f,'backward_in_original_order':b,
            'annotations':np.array([np.r_[a['hidden'],z['hidden']] for a,z in zip(f,b)])}

def lstm_step(x,hprev,cprev,W,b):
    x,hprev,cprev,W,b=map(arr,[x,hprev,cprev,W,b])
    joined=np.r_[x,hprev];z=joined@W+b;H=hprev.size
    i=sigmoid(z[:H]);f=sigmoid(z[H:2*H]);o=sigmoid(z[2*H:3*H]);g=np.tanh(z[3*H:])
    cell=f*cprev+i*g;hidden=o*np.tanh(cell)
    return {'joined':joined,'preactivation':z,'i':i,'f':f,'o':o,'g':g,
            'cell':cell,'hidden':hidden}

def lstm_sequence(X,W,b,h0,c0):
    h,c=arr(h0).copy(),arr(c0).copy();rows=[]
    for x in arr(X):
        r=lstm_step(x,h,c,W,b);rows.append(r);h=r['hidden'];c=r['cell']
    return rows

def bilstm(X,forward,backward):
    X=arr(X);f=lstm_sequence(X,**forward)
    br=lstm_sequence(X[::-1],**backward);b=list(reversed(br))
    return {'forward':f,'backward_in_original_order':b,
            'annotations':np.array([np.r_[a['hidden'],z['hidden']] for a,z in zip(f,b)])}

def pyramidal_listener(X,layers):
    cur=arr(X);rows=[]
    for k,layer in enumerate(layers):
        if k:
            if len(cur)%2: cur=np.vstack([cur,np.zeros_like(cur[0])])
            cur=cur.reshape(len(cur)//2,cur.shape[1]*2)
        inp=cur.copy();r=bilstm(cur,**layer);cur=r['annotations']
        rows.append({'layer':k,'input':inp,**r})
    return {'layers':rows,'annotations':cur}

def caption_lstm(x,hprev,cprev,K,V,W,b,Wo,bo,target):
    x,hprev,cprev,K,V,W,b,Wo,bo=map(arr,[x,hprev,cprev,K,V,W,b,Wo,bo])
    a=attention(hprev,K,V);fullx=np.r_[x,a['context']]
    r=lstm_step(fullx,hprev,cprev,W,b);logits=r['hidden']@Wo+bo;loss,p=ce(logits,target)
    dy=p.copy();dy[int(target)]-=1
    dh=dy@Wo.T;tc=np.tanh(r['cell']);dc=dh*r['o']*(1-tc*tc)
    di=dc*r['g'];df=dc*cprev;do=dh*tc;dg=dc*r['i']
    dz=np.r_[di*r['i']*(1-r['i']),df*r['f']*(1-r['f']),
             do*r['o']*(1-r['o']),dg*(1-r['g']**2)]
    djoined=dz@W.T;dx=djoined[:x.size];dctx=djoined[x.size:x.size+V.shape[1]]
    dh_direct=djoined[-hprev.size:]
    ba=attention_backward(hprev,K,V,a['alpha'],dctx)
    return {'attention':a,'lstm':r,'logits':logits,'probabilities':p,'loss':loss,
            'gradients':{'W':np.outer(r['joined'],dz),'b':dz,
              'Wo':np.outer(r['hidden'],dy),'bo':dy,'x':dx,'hprev':dh_direct+ba['dq'],
              'cprev':dc*r['f'],'K':ba['dK'],'V':ba['dV']},
            'backward':{'dhidden':dh,'dcell':dc,'dpreactivation':dz,
                        'djoined':djoined,'attention':ba}}

def decode_finite(table,start,eos,max_steps,beam_size):
    """A row of table is P(next|last); prefix log score counted once."""
    P=arr(table);beams=[{'tokens':[],'score':0.,'last':int(start),'ended':False}]
    trace=[]
    for t in range(max_steps):
        candidates=[]
        for old in beams:
            if old['ended']:
                candidates.append(dict(old));continue
            for y,p in enumerate(P[old['last']]):
                if p<=0:continue
                candidates.append({'tokens':old['tokens']+[y],
                    'score':old['score']+math.log(float(p)),'last':y,'ended':y==eos})
        candidates.sort(key=lambda z:(-z['score'],z['tokens']))
        beams=candidates[:beam_size]
        trace.append({'time':t,'candidates':candidates,'kept':[dict(z) for z in beams]})
        if all(z['ended'] for z in beams):break
    return {'trace':trace,'final':beams}

def location_scores(q,K,previous_alpha,filters,Wq,Wk,Wf,b,v):
    q,K,previous_alpha,filters,Wq,Wk,Wf,b,v=map(arr,[q,K,previous_alpha,filters,Wq,Wk,Wf,b,v])
    # Explicit cross-correlation convention, centered and zero padded.
    radius=filters.shape[1]//2
    padded=np.pad(previous_alpha,(radius,radius))
    loc=np.array([[np.dot(f,padded[j:j+filters.shape[1]]) for f in filters] for j in range(len(K))])
    z=K@Wk+q@Wq+loc@Wf+b;h=np.tanh(z);e=h@v
    smooth=sigmoid(e);smooth/=smooth.sum()
    return {'location_features':loc,'preactivation':z,'hidden':h,'scores':e,
            'softmax':softmax(e),'sigmoid_renormalized':smooth}

def gru_step(x,hprev,Wz,Uz,bz,Wr,Ur,br,Wg,Ug,bg):
    # DMN convention: z retains previous hidden; reset multiplies the transformed recurrent vector.
    x,hprev,Wz,Uz,bz,Wr,Ur,br,Wg,Ug,bg=map(arr,[x,hprev,Wz,Uz,bz,Wr,Ur,br,Wg,Ug,bg])
    z=sigmoid(x@Wz+hprev@Uz+bz);r=sigmoid(x@Wr+hprev@Ur+br)
    g=np.tanh(x@Wg+r*(hprev@Ug)+bg);h=z*hprev+(1-z)*g
    return {'z':z,'r':r,'candidate':g,'hidden':h}

def multi_hop(q, keys, values, W, b, target, transforms=None):
    q,W,b=map(arr,[q,W,b]);keys=list(map(arr,keys));values=list(map(arr,values))
    if transforms is None:transforms=[np.eye(q.size) for _ in keys]
    transforms=list(map(arr,transforms));u=q.copy();steps=[]
    for K,V,H in zip(keys,values,transforms):
        a=attention(u,K,V);unew=u@H+a['context']
        steps.append({'query':u.copy(),'attention':a,'next_query':unew.copy()});u=unew
    logits=u@W+b;loss,p=ce(logits,target);dy=p.copy();dy[int(target)]-=1
    du=dy@W.T;backs=[];dK=[];dV=[];dH=[]
    for j in range(len(keys)-1,-1,-1):
        st=steps[j];ba=attention_backward(st['query'],keys[j],values[j],st['attention']['alpha'],du)
        dK.append(ba['dK']);dV.append(ba['dV']);dH.append(np.outer(st['query'],du))
        du=du@transforms[j].T+ba['dq']
        backs.append({'hop':j,'attention':ba,'dquery':du.copy()})
    return {'steps':steps,'final_query':u,'logits':logits,'probabilities':p,'loss':loss,
            'gradients':{'q':du,'keys':dK[::-1],'values':dV[::-1],'transforms':dH[::-1],
                         'W':np.outer(u,dy),'b':dy},'backward_steps':backs}

def adjacent_memory(facts,query,A,C1,C2,b,target):
    facts,query,A,C1,C2,b=map(arr,[facts,query,A,C1,C2,b])
    r=multi_hop(query@A,[facts@A,facts@C1],[facts@C1,facts@C2],C2.T,b,target)
    g=r['gradients']
    r['embedding_gradients']={
        'A':np.outer(query,g['q'])+facts.T@g['keys'][0],
        'C1':facts.T@(g['values'][0]+g['keys'][1]),
        'C2':facts.T@g['values'][1]+g['W'].T,
        'b':g['b']}
    r['embedding_gradient_paths']={
        'A_from_query':np.outer(query,g['q']),'A_from_hop1_keys':facts.T@g['keys'][0],
        'C1_from_hop1_values':facts.T@g['values'][0],'C1_from_hop2_keys':facts.T@g['keys'][1],
        'C2_from_hop2_values':facts.T@g['values'][1],'C2_from_output':g['W'].T}
    return r

def position_encoding(length,dimension):
    j=np.arange(1,length+1,dtype=float)[:,None]
    k=np.arange(1,dimension+1,dtype=float)[None,:]
    return (1-j/length)-(k/dimension)*(1-2*j/length)

def dmn(c,q,m0,Wbilinear,gate_W,gate_b,gate_v,gate_bias,episode_gru,memory_gru,passes):
    c,q,m0,Wbilinear,gate_W,gate_b,gate_v=map(arr,[c,q,m0,Wbilinear,gate_W,gate_b,gate_v])
    m=m0.copy();rows=[]
    for k in range(passes):
        h=np.zeros_like(m);facts=[]
        for v in c:
            z=np.r_[v,m,q,v*q,v*m,np.abs(v-q),np.abs(v-m),v@Wbilinear@q,v@Wbilinear@m]
            gh=np.tanh(z@gate_W+gate_b);gate=float(sigmoid(gh@gate_v+gate_bias))
            proposal=gru_step(v,h,**episode_gru)
            newh=gate*proposal['hidden']+(1-gate)*h
            facts.append({'features':z,'gate_hidden':gh,'gate':gate,'previous_episode_hidden':h.copy(),
                          'gru_proposal':proposal,'episode_hidden':newh.copy()});h=newh
        mr=gru_step(h,m,**memory_gru)
        rows.append({'pass':k,'previous_memory':m.copy(),'facts':facts,'episode':h.copy(),'memory_gru':mr})
        m=mr['hidden']
    return {'passes':rows,'final_memory':m}

def attentive_reader(document,query,Wd,Wq,b,v,Wr,Wu,bo,Wout,bout,target):
    document,query,Wd,Wq,b,v,Wr,Wu,bo,Wout,bout=map(arr,[document,query,Wd,Wq,b,v,Wr,Wu,bo,Wout,bout])
    a=additive(query,document,Wq,Wd,b,v);read=a['alpha']@document
    out_hidden=np.tanh(read@Wr+query@Wu+bo);logits=out_hidden@Wout+bout
    loss,p=ce(logits,target)
    return {'attention':a,'read':read,'output_hidden':out_hidden,'logits':logits,
            'probabilities':p,'loss':loss}

def impatient_reader(document,query_annotations,query_global,Wd,Wq,Wprevious,b,v,Wrec,Wr,Wu,bo,Wout,bout,target):
    document,query_annotations,query_global,Wd,Wq,Wprevious,b,v,Wrec,Wr,Wu,bo,Wout,bout=map(
        arr,[document,query_annotations,query_global,Wd,Wq,Wprevious,b,v,Wrec,Wr,Wu,bo,Wout,bout])
    read=np.zeros(document.shape[1]);rows=[]
    for i,qi in enumerate(query_annotations):
        z=document@Wd+qi@Wq+read@Wprevious+b;hidden=np.tanh(z);scores=hidden@v;alpha=softmax(scores)
        content=alpha@document;recurrent=np.tanh(read@Wrec);new=content+recurrent
        rows.append({'query_index':i,'query_annotation':qi,'previous_read':read.copy(),
                     'preactivation':z,'score_hidden':hidden,'scores':scores,'alpha':alpha,
                     'content_read':content,'recurrent_part':recurrent,'read':new.copy()});read=new
    h=np.tanh(read@Wr+query_global@Wu+bo);logits=h@Wout+bout;loss,p=ce(logits,target)
    return {'steps':rows,'output_hidden':h,'logits':logits,'probabilities':p,'loss':loss}

def smoothing_matrix(length,radius):
    A=np.zeros((length,length))
    for i in range(length):
        for j in range(max(0,i-radius),min(length,i+radius+1)):A[i,j]=1/(2*radius+1)
    return A

def rush_forward(match_embeddings,value_embeddings,context_lm,context_attention,P,U,V,W,bh,bo,radius,target=None):
    match_embeddings,value_embeddings,context_lm,context_attention,P,U,V,W,bh,bo=map(
        arr,[match_embeddings,value_embeddings,context_lm,context_attention,P,U,V,W,bh,bo])
    pooled=smoothing_matrix(len(value_embeddings),radius)@value_embeddings
    query=context_attention.reshape(-1)@P
    a=attention(query,match_embeddings,pooled)
    lm_pre=context_lm.reshape(-1)@U+bh;lm=np.tanh(lm_pre)
    logits=lm@V+a['context']@W+bo;p=softmax(logits)
    out={'pooling_matrix':smoothing_matrix(len(value_embeddings),radius),'pooled_values':pooled,
         'query':query,'attention':a,'lm_preactivation':lm_pre,'lm_hidden':lm,
         'logits':logits,'probabilities':p}
    if target is not None:
        ell,p=ce(logits,target);dy=p.copy();dy[int(target)]-=1.
        ba=attention_backward(query,match_embeddings,pooled,a['alpha'],dy@W.T)
        dz=(dy@V.T)*(1-lm*lm)
        out.update(loss=ell,gradients={
            'match_embeddings':ba['dK'],'value_embeddings':out['pooling_matrix'].T@ba['dV'],
            'context_lm':(dz@U.T).reshape(context_lm.shape),
            'context_attention':(ba['dq']@P.T).reshape(context_attention.shape),
            'P':np.outer(context_attention.reshape(-1),ba['dq']),
            'U':np.outer(context_lm.reshape(-1),dz),'V':np.outer(lm,dy),
            'W':np.outer(a['context'],dy),'bh':dz,'bo':dy})
    return out

def rush_beam(model, lm_table, attention_table, start, eos, context_size, max_steps, beam_size, fixed_length=False):
    lm_table,attention_table=map(arr,[lm_table,attention_table])
    beams=[{'tokens':[],'score':0.,'ended':False}];trace=[]
    for t in range(max_steps):
        candidates=[];evaluated=[]
        for parent in beams:
            if parent['ended']:
                candidates.append(dict(parent));continue
            context=([start]*context_size+parent['tokens'])[-context_size:]
            r=rush_forward(context_lm=lm_table[context],context_attention=attention_table[context],**model)
            lp=logsoftmax(r['logits'])
            evaluated.append({'parent':dict(parent),'context':context,'forward':r})
            for y in range(len(lp)):
                if y==start:continue
                if fixed_length and ((t<max_steps-1 and y==eos) or (t==max_steps-1 and y!=eos)):continue
                candidates.append({'tokens':parent['tokens']+[y],
                                   'score':parent['score']+float(lp[y]),'ended':y==eos})
        candidates.sort(key=lambda z:(-z['score'],z['tokens']))
        beams=candidates[:beam_size]
        trace.append({'time':t,'evaluated':evaluated,'candidates':candidates,'kept':[dict(v) for v in beams]})
        if all(b['ended'] for b in beams):break
    return {'trace':trace,'final':beams}

def affine_grid(theta,out_h,out_w):
    theta=arr(theta);ys=np.linspace(-1,1,out_h);xs=np.linspace(-1,1,out_w)
    targets=np.array([[x,y,1.] for y in ys for x in xs])
    return {'target_homogeneous':targets,'source_normalized':targets@theta.T}

def triangular(t):
    t=arr(t);return np.maximum(0.,1-np.abs(t))

def triangular_derivative(t):
    t=arr(t);return np.where((np.abs(t)>0)&(np.abs(t)<1),-np.sign(t),0.)

def bilinear(U,coords,normalized=True):
    U,coords=map(arr,[U,coords]);H,W=U.shape[-2:]
    scale=np.array([(W-1)/2,(H-1)/2]) if normalized else np.ones(2)
    pixel=(coords+1)*scale if normalized else coords.copy()
    rows=[];values=[]
    for x,y in pixel:
        wx=triangular(x-np.arange(W));wy=triangular(y-np.arange(H))
        dx=triangular_derivative(x-np.arange(W));dy=triangular_derivative(y-np.arange(H))
        coeff=np.outer(wy,wx);cx=np.outer(wy,dx);cy=np.outer(dy,wx)
        val=np.sum(U*coeff,axis=(-2,-1));gx=np.sum(U*cx,axis=(-2,-1))*scale[0];gy=np.sum(U*cy,axis=(-2,-1))*scale[1]
        values.append(val);rows.append({'pixel_xy':[x,y],'coefficients':coeff,
                    'dcoefficients_dx':cx*scale[0],'dcoefficients_dy':cy*scale[1],
                    'value':val,'dvalue_dx':gx,'dvalue_dy':gy})
    return {'pixel_xy':pixel,'samples':rows,'values':np.array(values)}

def spatial_loss(U,theta,out_h,out_w,Wout,bout,target):
    U,theta,Wout,bout=map(arr,[U,theta,Wout,bout])
    grid=affine_grid(theta,out_h,out_w);s=bilinear(U,grid['source_normalized'])
    flat=s['values'].reshape(-1);logits=flat@Wout+bout;loss,p=ce(logits,target)
    dy=p.copy();dy[int(target)]-=1;dv=dy@Wout.T
    dcoords=np.array([[d*row['dvalue_dx'],d*row['dvalue_dy']] for d,row in zip(dv,s['samples'])])
    dU=sum(d*row['coefficients'] for d,row in zip(dv,s['samples']))
    return {'grid':grid,'sampling':s,'logits':logits,'probabilities':p,'loss':loss,
            'gradients':{'U':dU,'theta':dcoords.T@grid['target_homogeneous'],
                         'Wout':np.outer(flat,dy),'bout':dy},
            'dvalues':dv,'dsource_normalized':dcoords}

def ntm_address(M,key,beta,gate,previous,shift,offsets,gamma):
    M,key,previous,shift=map(arr,[M,key,previous,shift])
    cosine=cosine_scores(key,M);content=softmax(beta*cosine)
    gated=gate*content+(1-gate)*previous
    shifted=sum(s*np.roll(gated,int(o)) for s,o in zip(shift,offsets))
    powered=shifted**gamma;weights=powered/powered.sum()
    return {'cosine':cosine,'content_logits':beta*cosine,'content':content,
            'gated':gated,'shifted':shifted,'powered':powered,'weights':weights}

def ntm_address_backward(M,key,beta,gate,previous,shift,offsets,gamma,forward,dweights):
    M,key,previous,shift,dweights=map(arr,[M,key,previous,shift,dweights])
    f=forward;p=f['weights'];a=f['shifted'];norm=f['powered'].sum()
    dshifted=gamma*a**(gamma-1)*(dweights-dweights@p)/norm
    dgamma=float(np.sum(p*(dweights-dweights@p)*np.log(a)))
    dshift=np.array([dshifted@np.roll(f['gated'],int(o)) for o in offsets])
    dgated=sum(s*np.roll(dshifted,-int(o)) for s,o in zip(shift,offsets))
    dgate=float(dgated@(f['content']-previous))
    dc=gate*dgated;dprev=(1-gate)*dgated
    de=softmax_backward(f['content'],dc);dbeta=float(de@f['cosine'])
    dkey,dM=cosine_backward(key,M,beta*de)
    return {'M':dM,'key':dkey,'beta':dbeta,'gate':dgate,'previous':dprev,
            'shift':dshift,'gamma':dgamma,'dshifted':dshifted,'dgated':dgated,'dcontent_logits':de}

def ntm_write(M,weights,erase,add):
    M,weights,erase,add=map(arr,[M,weights,erase,add])
    mask=1-np.outer(weights,erase);erased=M*mask;addition=np.outer(weights,add)
    return {'erase_mask':mask,'erased':erased,'addition':addition,'memory':erased+addition}

def ntm_write_backward(M,weights,erase,add,dMnew):
    M,weights,erase,add,dMnew=map(arr,[M,weights,erase,add,dMnew])
    return {'M':dMnew*(1-np.outer(weights,erase)),
            'weights':np.sum(dMnew*(add-M*erase),axis=1),
            'erase':np.sum(-dMnew*M*weights[:,None],axis=0),
            'add':np.sum(dMnew*weights[:,None],axis=0)}

def ntm_multihead(M,weights,erases,adds):
    M,weights,erases,adds=map(arr,[M,weights,erases,adds])
    masks=np.array([1-np.outer(w,e) for w,e in zip(weights,erases)])
    erased=M*np.prod(masks,axis=0)
    addition=sum(np.outer(w,a) for w,a in zip(weights,adds))
    sequential=M.copy();seqrows=[]
    for w,e,a in zip(weights,erases,adds):
        sequential=ntm_write(sequential,w,e,a)['memory'];seqrows.append(sequential.copy())
    return {'erase_masks':masks,'erased':erased,'addition':addition,'memory':erased+addition,
            'sequential_erase_add_variant':seqrows}

def softplus(x):
    return np.logaddexp(0.,arr(x))

def tiny_ntm(X,M0,w0,h0,r0,params,targets):
    X,M0,w0,h0,r0=map(arr,[X,M0,w0,h0,r0]);p={k:arr(v) for k,v in params.items()}
    M,w,h,r=M0.copy(),w0.copy(),h0.copy(),r0.copy();steps=[];total=0.
    for t,x in enumerate(X):
        joined=np.r_[x,r];hp=h.copy();z=joined@p['Wi']+hp@p['Wh']+p['bh'];h=np.tanh(z)
        key=h@p['Wk']+p['bk'];bp=h@p['wb']+p['bb'];beta=float(softplus(bp)+.1)
        gp=h@p['wg']+p['bg'];gate=float(sigmoid(gp))
        sl=h@p['Ws']+p['bs'];shift=softmax(sl)
        yp=h@p['wy']+p['by'];gamma=float(1+softplus(yp))
        ep=h@p['We']+p['be'];erase=sigmoid(ep)
        ap=h@p['Wa']+p['ba'];add=np.tanh(ap)
        address=ntm_address(M,key,beta,gate,w,shift,[-1,0,1],gamma)
        write=ntm_write(M,address['weights'],erase,add)
        newM=write['memory'];neww=address['weights'];newr=neww@newM
        output_input=np.r_[h,newr];logits=output_input@p['Wo']+p['bo'];ell,prob=ce(logits,targets[t]);total+=ell
        steps.append({'time':t,'previous_memory':M.copy(),'previous_weights':w.copy(),'previous_hidden':hp,
                      'previous_read':r.copy(),'controller_input':joined,'controller_pre':z,'hidden':h.copy(),
                      'key':key,'beta_pre':bp,'beta':beta,'gate_pre':gp,'gate':gate,
                      'shift_logits':sl,'shift':shift,'gamma_pre':yp,'gamma':gamma,
                      'erase_pre':ep,'erase':erase,'add_pre':ap,'add':add,
                      'address':address,'write':write,'read':newr,'output_input':output_input,
                      'logits':logits,'probabilities':prob,'loss':ell,'target':int(targets[t])})
        M,w,r=newM,neww,newr
    grads={k:np.zeros_like(v) for k,v in p.items()}
    dM=np.zeros_like(M0);dw=np.zeros_like(w0);dhnext=np.zeros_like(h0);drnext=np.zeros_like(r0);dX=np.zeros_like(X);backs=[]
    for st in steps[::-1]:
        dy=st['probabilities'].copy();dy[st['target']]-=1
        grads['Wo']+=np.outer(st['output_input'],dy);grads['bo']+=dy
        dout=dy@p['Wo'].T;dh=dhnext+dout[:len(h0)];dr=drnext+dout[len(h0):]
        dmemory=dM+np.outer(st['address']['weights'],dr)
        dweight=dw+st['write']['memory']@dr
        bw=ntm_write_backward(st['previous_memory'],st['address']['weights'],st['erase'],st['add'],dmemory)
        dweight+=bw['weights']
        ba=ntm_address_backward(st['previous_memory'],st['key'],st['beta'],st['gate'],
            st['previous_weights'],st['shift'],[-1,0,1],st['gamma'],st['address'],dweight)
        head_derivatives={
            'k':ba['key'],'b':ba['beta']*sigmoid(st['beta_pre']),
            'g':ba['gate']*st['gate']*(1-st['gate']),
            's':softmax_backward(st['shift'],ba['shift']),
            'y':ba['gamma']*sigmoid(st['gamma_pre']),
            'e':bw['erase']*st['erase']*(1-st['erase']),
            'a':bw['add']*(1-st['add']**2)}
        for head,dpre in head_derivatives.items():
            wk={'k':'Wk','b':'wb','g':'wg','s':'Ws','y':'wy','e':'We','a':'Wa'}[head]
            bk={'k':'bk','b':'bb','g':'bg','s':'bs','y':'by','e':'be','a':'ba'}[head]
            if np.ndim(dpre)==0:
                grads[wk]+=st['hidden']*dpre;dh+=p[wk]*dpre
            else:
                grads[wk]+=np.outer(st['hidden'],dpre);dh+=dpre@p[wk].T
            grads[bk]+=dpre
        dz=dh*(1-st['hidden']**2)
        grads['Wi']+=np.outer(st['controller_input'],dz)
        grads['Wh']+=np.outer(st['previous_hidden'],dz);grads['bh']+=dz
        dj=dz@p['Wi'].T;dX[st['time']]=dj[:X.shape[1]]
        dhnext=dz@p['Wh'].T;drnext=dj[X.shape[1]:];dM=bw['M']+ba['M'];dw=ba['previous']
        backs.append({'time':st['time'],'dlogits':dy,'dread':dr,'dmemory':dmemory,'dweights':dweight,
                      'write_backward':bw,'address_backward':ba,'head_preactivation_gradients':head_derivatives,
                      'dcontroller_pre':dz,'dprevious_hidden':dhnext.copy(),'dprevious_read':drnext.copy(),
                      'dprevious_memory':dM.copy(),'dprevious_weights':dw.copy()})
    return {'steps':steps,'total_loss':total,'parameter_gradients':grads,'input_gradients':
            {'X':dX,'M0':dM,'w0':dw,'h0':dhnext,'r0':drnext},'backward_steps':backs}

def stack_step(previous,probabilities,value,empty=-1.):
    previous,probabilities=map(arr,[previous,probabilities])
    pushed=np.r_[value,previous[:-1]];popped=np.r_[previous[1:],empty]
    state=probabilities[0]*pushed+probabilities[1]*popped+probabilities[2]*previous
    return {'push':pushed,'pop':popped,'noop':previous.copy(),'stack':state}

def stack_backward(previous,probabilities,value,dstack,empty=-1.):
    previous,probabilities,dstack=map(arr,[previous,probabilities,dstack])
    f=stack_step(previous,probabilities,value,empty)
    dp=np.array([dstack@f['push'],dstack@f['pop'],dstack@f['noop']])
    dprev=probabilities[2]*dstack
    dprev[:-1]+=probabilities[0]*dstack[1:]
    dprev[1:]+=probabilities[1]*dstack[:-1]
    return {'previous':dprev,'probabilities':dp,'value':float(probabilities[0]*dstack[0])}

def stack_rnn(X,h0,stack0,params,targets,top_k=2):
    X,h0,stack0=map(arr,[X,h0,stack0]);p={k:arr(v) for k,v in params.items()}
    h,s=h0.copy(),stack0.copy();rows=[];total=0.
    for t,x in enumerate(X):
        hp=h.copy();sp=s.copy();z=x@p['Wi']+hp@p['Wh']+sp[:top_k]@p['Wstack']+p['bh'];h=sigmoid(z)
        action_logits=h@p['Waction']+p['baction'];actions=softmax(action_logits)
        value_pre=h@p['wvalue']+p['bvalue'];value=float(sigmoid(value_pre))
        st=stack_step(sp,actions,value);s=st['stack'];logits=h@p['Wo']+p['bo'];ell,prob=ce(logits,targets[t]);total+=ell
        rows.append({'time':t,'previous_hidden':hp,'previous_stack':sp,'hidden_pre':z,'hidden':h.copy(),
                     'action_logits':action_logits,'actions':actions,'value_pre':value_pre,'value':value,
                     'stack_update':st,'logits':logits,'probabilities':prob,'loss':ell,'target':int(targets[t])})
    g={k:np.zeros_like(v) for k,v in p.items()};ds=np.zeros_like(stack0);dhnext=np.zeros_like(h0);dx=np.zeros_like(X);backs=[]
    for st in rows[::-1]:
        dy=st['probabilities'].copy();dy[st['target']]-=1.
        g['Wo']+=np.outer(st['hidden'],dy);g['bo']+=dy;dh=dhnext+dy@p['Wo'].T
        sb=stack_backward(st['previous_stack'],st['actions'],st['value'],ds)
        da=softmax_backward(st['actions'],sb['probabilities']);dv=sb['value']*st['value']*(1-st['value'])
        g['Waction']+=np.outer(st['hidden'],da);g['baction']+=da
        g['wvalue']+=st['hidden']*dv;g['bvalue']+=dv
        dh+=da@p['Waction'].T+dv*p['wvalue']
        dz=dh*st['hidden']*(1-st['hidden'])
        g['Wi']+=np.outer(X[st['time']],dz);g['Wh']+=np.outer(st['previous_hidden'],dz)
        g['Wstack']+=np.outer(st['previous_stack'][:top_k],dz);g['bh']+=dz
        dx[st['time']]=dz@p['Wi'].T;dhnext=dz@p['Wh'].T
        ds=sb['previous'].copy();ds[:top_k]+=dz@p['Wstack'].T
        backs.append({'time':st['time'],'dstack_transition':sb,'daction_logits':da,'dvalue_pre':dv,
                      'dhidden_pre':dz,'dprevious_stack':ds.copy(),'dprevious_hidden':dhnext.copy()})
    return {'steps':rows,'total_loss':total,'parameter_gradients':g,
            'input_gradients':{'X':dx,'h0':dhnext,'stack0':ds},'backward_steps':backs}
