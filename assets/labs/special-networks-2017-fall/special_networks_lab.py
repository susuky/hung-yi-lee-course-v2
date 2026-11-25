"""Fixed numerical exercises for the 2017 Fall Special Networks lessons.

All numeric arrays below are authored teaching examples, except explicitly labelled
slide coordinates, architecture sizes, and paper metric tables. No training data or
research results are simulated. NumPy float64; optional Matplotlib figures.
Run: python assets/labs/special-networks-2017-fall/special_networks_lab.py
"""
from pathlib import Path
import json
import math
import numpy as np

HERE = Path(__file__).resolve().parent

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))

def softmax(x):
    y = np.asarray(x, dtype=float)
    e = np.exp(y - np.max(y))
    return e / e.sum()

def central_difference(f, x, eps=1e-6):
    x = np.array(x, dtype=float, copy=True)
    g = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        xp, xm = x.copy(), x.copy()
        xp[idx] += eps
        xm[idx] -= eps
        g[idx] = (f(xp) - f(xm)) / (2 * eps)
    return g

def max_error(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))

def convolution_example():
    x = np.array([1., 2., -1., 3., .5])
    W = np.array([[.2, -.3, .4], [-.1, .5, .2]])
    b = np.array([.1, -.2])
    target = np.array([[.4, -.3], [.2, .7]])
    starts = [0, 2]
    def forward(xx, ww, bb):
        windows = np.stack([xx[s:s+3] for s in starts])
        y = windows @ ww.T + bb
        return .5 * np.sum((y-target)**2), windows, y
    loss, windows, y = forward(x, W, b)
    error = y-target
    contributions = np.stack([np.outer(error[i], windows[i]) for i in range(2)])
    dW = contributions.sum(axis=0)
    db = error.sum(axis=0)
    dx = np.zeros_like(x)
    for i, s in enumerate(starts):
        dx[s:s+3] += error[i] @ W
    return dict(x=x, W=W, b=b, target=target, stride=2, windows=windows,
                output=y, loss=loss, dW_each_position=contributions,
                dW_sum=dW, dW_copy_average=dW/2, db=db, dx=dx,
                position_mean=dict(loss=loss/2, dW=dW/2, db=db/2, dx=dx/2),
                finite_difference_errors=dict(
                    W=max_error(dW,central_difference(lambda z:forward(x,z,b)[0],W)),
                    b=max_error(db,central_difference(lambda z:forward(x,W,z)[0],b)),
                    x=max_error(dx,central_difference(lambda z:forward(z,W,b)[0],x))))

def embedding_axis_example():
    eye = np.eye(4)
    def columns(a,b): return np.stack([eye[a],eye[b]],axis=1)
    BA, DC, AA, CC = columns(1,0), columns(3,2), columns(0,0), columns(2,2)
    k2 = np.array([[0.,1.],[1.,0.]])
    def slide_embedding_axis(X):
        return np.array([np.sum(X[r:r+2]*k2) for r in range(3)])
    proper = np.array([[0.,1.],[1.,0.],[0.,0.],[0.,0.]])
    return dict(vocabulary=['A','B','C','D'], BA=BA, DC=DC, AA=AA, CC=CC,
                wrong_axis_filter=k2,
                BA_wrong_responses=slide_embedding_axis(BA),
                DC_wrong_responses=slide_embedding_axis(DC),
                BA_wrong_max=slide_embedding_axis(BA).max(),
                DC_wrong_max=slide_embedding_axis(DC).max(),
                proper_time_filter=proper,
                BA_proper_response=np.sum(BA*proper),
                DC_proper_response=np.sum(DC*proper),
                AA_wrong_row_max=AA.sum(axis=1).max(),
                CC_wrong_row_max=CC.sum(axis=1).max(),
                AA_A_specific=AA[0].sum(), CC_A_specific=CC[0].sum())

def pooling_example():
    values=np.array([1.,2.,3.,4.])
    signal=np.array([1.,3.,2.,4.])
    windows=signal.reshape(2,2)
    switches=windows.argmax(axis=1)
    pooled=windows.max(axis=1)
    unpool=np.zeros_like(windows)
    unpool[np.arange(2),switches]=pooled
    # Maxout compares feature branches at one position.
    branch_weights=np.array([1.,-1.])
    branch_biases=np.array([0.,0.])
    maxout_x=np.array([-2.,-.5,0.,.5,2.])
    responses=maxout_x[:,None]*branch_weights+branch_biases
    return dict(values=values, maximum=values.max(), average=values.mean(),
                lecture_l2=np.linalg.norm(values)/len(values),
                rms=np.sqrt(np.mean(values**2)), signal=signal,
                pooled=pooled, zero_based_switches=switches,
                unpooled=unpool.ravel(), repeated=np.repeat(pooled,2),
                maxout_x=maxout_x, maxout_branches=responses,
                maxout=responses.max(axis=1))

def transpose_example():
    w=np.array([1.,2.,-1.])
    x=np.array([2.,-1.,3.,0.,4.])
    z=np.array([2.,-1.,3.])
    C=np.zeros((3,5))
    for i in range(3):C[i,i:i+3]=w
    scattered=np.zeros((3,5))
    for i in range(3):scattered[i,i:i+3]=z[i]*w
    transposed=C.T@z
    reversed_padding=np.correlate(np.pad(z,(2,2)),w[::-1],mode='valid')
    return dict(kernel=w, x=x, C=C, Cx=C@x, z=z, each_scatter=scattered,
                transposed=transposed, full_padding_reversed_kernel=reversed_padding,
                adjoint_left=np.dot(C@x,z), adjoint_right=np.dot(x,transposed),
                CtCx=C.T@(C@x), ordinary_rank=np.linalg.matrix_rank(C))

def receptive_field_example():
    offsets={0}
    history=[]
    for dilation in [1,2,4,8]:
        offsets={a+b for a in offsets for b in [0,dilation]}
        history.append(dict(dilation=dilation,offsets=sorted(offsets),size=len(offsets)))
    # Four positions; same-padding noncausal width3. Zeros outside the sequence.
    dependencies=[{i} for i in range(4)]
    conv_history=[]
    for layer in range(2):
        dependencies=[set().union(*(dependencies[j] for j in range(max(0,i-1),min(4,i+2)))) for i in range(4)]
        conv_history.append([sorted(v) for v in dependencies])
    A=np.array([2.,-1.,.5]);B=np.array([0.,math.log(3),-math.log(3)])
    gate=sigmoid(B)
    return dict(causal_kernel_width=2,causal_history=history,
                noncausal_k3_dependencies=conv_history,
                raw_cldnn=dict(sample_rate=16000,filter_samples=400,
                               window_samples=560,filters=40,
                               convolution_shape=[161,40],frame_shift_ms=10),
                GLU=dict(A=A,B=B,gate=gate,output=A*gate,
                         sum_gradient_A=gate,sum_gradient_B=A*gate*(1-gate)))

def bilinear(U, row, col):
    """One-based row/column coordinates, zero outside the image."""
    U=np.asarray(U,float)
    r=np.arange(1,U.shape[0]+1)[:,None]
    c=np.arange(1,U.shape[1]+1)[None,:]
    wr=np.maximum(0.,1.-np.abs(row-r))
    wc=np.maximum(0.,1.-np.abs(col-c))
    weights=wr*wc
    dr=np.where(np.abs(row-r)<1.,np.sign(r-row),0.)
    dc=np.where(np.abs(col-c)<1.,np.sign(c-col),0.)
    return float(np.sum(U*weights)),weights,float(np.sum(U*dr*wc)),float(np.sum(U*wr*dc))

def sampler_example():
    U=np.array([[1.,2.,5.,7.],[3.,6.,8.,9.],[4.,10.,11.,13.]])
    q=np.array([2.,2.,1.])
    theta=np.array([[0.,.5,.6],[1.,0.,.4]])
    position=theta@q
    value,weights,dr,dc=bilinear(U,*position)
    target=4.
    upstream=value-target
    dtheta=upstream*np.outer([dr,dc],q)
    direct_U=upstream*weights
    def loss(theta_arg,U_arg=U):
        v=bilinear(U_arg,*(theta_arg@q))[0]
        return .5*(v-target)**2
    # A tiny authored localization net theta(U), centered at this reference image.
    P=(np.arange(72,dtype=float).reshape(6,12)%7-3)*.001
    def localized_loss(U_arg):
        theta_arg=theta+(P@(U_arg-U).ravel()).reshape(2,3)
        return loss(theta_arg,U_arg)
    via_localizer=(P.T@dtheta.ravel()).reshape(U.shape)
    total_U=direct_U+via_localizer
    nearest=float(U[int(np.floor(position[0]+.5))-1,int(np.floor(position[1]+.5))-1])
    return dict(U=U,output_coordinate=q[:2],theta=theta,source_coordinate=position,
                weights=weights,value=value,nearest_value=nearest,
                dvalue_dsource=np.array([dr,dc]),dvalue_dtheta=np.outer([dr,dc],q),
                target=target,loss=loss(theta),dtheta=dtheta,
                direct_dU=direct_U,localizer_P=P,via_localizer_dU=via_localizer,
                total_dU=total_U,
                finite_difference_errors=dict(
                    theta=max_error(dtheta,central_difference(loss,theta)),
                    direct_U=max_error(direct_U,central_difference(lambda z:loss(theta,z),U)),
                    total_U=max_error(total_U,central_difference(localized_loss,U))))

def highway_forward(x,A,bH,B,bT,target):
    H=np.tanh(A@x+bH);T=sigmoid(B@x+bT)
    y=x+T*(H-x)
    return .5*np.sum((y-target)**2),H,T,y

def highway_example():
    x=np.array([.4,-.6,1.2])
    A=np.array([[.3,-.2,.1],[-.4,.2,.5],[.1,.3,-.2]])
    B=np.array([[.2,.1,-.3],[-.1,.4,.2],[.3,-.2,.1]])
    bH=np.array([.1,-.2,.05]);bT=np.array([-1.,-.8,-1.2])
    target=np.array([.1,-.2,.8])
    loss,H,T,y=highway_forward(x,A,bH,B,bT,target)
    gy=y-target
    gH=gy*T;gT=gy*(H-x)
    dHpre=gH*(1-H**2);dTpre=gT*T*(1-T)
    direct=gy*(1-T);viaH=A.T@dHpre;viaT=B.T@dTpre
    grads=dict(x=direct+viaH+viaT,A=np.outer(dHpre,x),bH=dHpre,
               B=np.outer(dTpre,x),bT=dTpre)
    parameters=dict(x=x,A=A,bH=bH,B=B,bT=bT)
    checks={}
    for name,value in parameters.items():
        def f(z,name=name):
            args=parameters.copy();args[name]=z
            return highway_forward(**args,target=target)[0]
        checks[name]=max_error(grads[name],central_difference(f,value))
    return dict(x=x,A=A,bH=bH,B=B,bT=bT,target=target,H=H,
                transform_gate=T,lecture_carry_z=1-T,y=y,loss=loss,
                input_gradient_branches=dict(direct=direct,via_H=viaH,via_T=viaT),
                gradients=grads,finite_difference_errors=checks,
                half_gate_output=.5*x+.5*H,residual_pre_relu=x+H,
                residual_post_relu=np.maximum(0,x+H))

def grid_block(hidden_time, hidden_depth, memory_time, memory_depth,
               W_time, b_time, W_depth, b_depth, output_gate_inside=False):
    H=np.concatenate([hidden_time,hidden_depth])
    d=len(hidden_time)
    def axis(memory,W,b):
        pre=(W@H+b).reshape(4,d)
        i,f,o=sigmoid(pre[0]),sigmoid(pre[1]),sigmoid(pre[2])
        candidate=np.tanh(pre[3])
        new_memory=f*memory+i*candidate
        new_hidden=np.tanh(o*new_memory) if output_gate_inside else o*np.tanh(new_memory)
        return dict(i=i,f=f,o=o,candidate=candidate,
                    memory=new_memory,hidden=new_hidden)
    return dict(concatenated_hidden=H,
                time=axis(memory_time,W_time,b_time),
                depth=axis(memory_depth,W_depth,b_depth))

def grid_example():
    ht=np.array([.1,-.2]);hd=np.array([.3,.4])
    mt=np.array([.5,-.1]);md=np.array([-.2,.6])
    Wt=np.sin(np.arange(32).reshape(8,4)+1)*.2
    Wd=np.cos(np.arange(32).reshape(8,4)+1)*.2
    bt=np.linspace(-.1,.1,8);bd=np.linspace(.1,-.1,8)
    basic=grid_block(ht,hd,mt,md,Wt,bt,Wd,bd)
    inside=grid_block(ht,hd,mt,md,Wt,bt,Wd,bd,True)
    X=np.array([[.4,-.2],[.1,.7]])
    Ph=np.array([[.6,-.2],[.1,.4]])
    Pm=np.array([[.2,.3],[-.4,.5]])
    def unroll(inputs):
        # Time weights shared across time; two depth levels have different weights.
        time_h=[np.zeros(2),np.zeros(2)]
        time_m=[np.zeros(2),np.zeros(2)]
        records=[]
        for t,x in enumerate(inputs):
            dh,dm=Ph@x,Pm@x
            for layer in range(2):
                out=grid_block(time_h[layer],dh,time_m[layer],dm,
                               Wt*(1+.1*layer),bt,Wd*(1-.1*layer),bd)
                time_h[layer]=out['time']['hidden']
                time_m[layer]=out['time']['memory']
                dh,dm=out['depth']['hidden'],out['depth']['memory']
                records.append(dict(time_index=t+1,layer_index=layer+1,**out))
        return records
    changed=X.copy();changed[1]=[.9,-.4]
    return dict(hidden_time=ht,hidden_depth=hd,memory_time=mt,memory_depth=md,
                W_time=Wt,b_time=bt,W_depth=Wd,b_depth=bd,
                lecture_outside_gate=basic,paper_printed_inside_gate=inside,
                sequence=X,boundary_hidden_projection=Ph,boundary_memory_projection=Pm,
                unroll=unroll(X),changed_sequence=changed,changed_unroll=unroll(changed),
                convention='Lecture standard output o*tanh(memory); paper p3 Eq1 prints tanh(o*memory).')

def pointer_example():
    E=np.array([[0.,0.],[1.,0.],[0.,1.],[1.,1.]])
    q=np.array([1.,-.5]);target=2
    scores=E@q;p=softmax(scores)
    ds=p.copy();ds[target]-=1
    dq=E.T@ds;dE=np.outer(ds,q)
    def loss(Q,emb=E):return -np.log(softmax(emb@Q)[target])
    return dict(positions=['END','x1','x2','x3'],encoder_states=E,query=q,
                score_type='Authored dot-product attention; paper uses additive learned scoring.',
                scores=scores,probabilities=p,target_index=target,loss=loss(q),
                dscores=ds,dquery=dq,dencoder=dE,
                finite_difference_errors=dict(
                    query=max_error(dq,central_difference(loss,q)),
                    encoder=max_error(dE,central_difference(lambda z:loss(q,z),E))))

def copy_example():
    source=['Mary','met','Mary','John']
    attention=np.array([.1,.2,.3,.4])
    vocabulary=['Mary','John','said'];pv=np.array([.1,.2,.7]);pgen=.25
    attention_logits=np.log(attention);vocab_logits=np.log(pv)
    gate_logit=math.log(pgen/(1-pgen))
    def distribution(al,vl,gl):
        a=softmax(al);v=softmax(vl);pg=float(sigmoid(gl))
        result={w:pg*float(p) for w,p in zip(vocabulary,v)}
        for w,p in zip(source,a):result[w]=result.get(w,0.)+(1-pg)*float(p)
        return result
    dist=distribution(attention_logits,vocab_logits,gate_logit)
    gold='Mary';prob=dist[gold]
    copy_mass=sum(attention[i] for i,w in enumerate(source) if w==gold)
    da=-(1-pgen)/prob*np.array([w==gold for w in source],dtype=float)
    dal=attention*(da-np.dot(da,attention))
    dv=np.zeros(3);dv[0]=-pgen/prob
    dvl=pv*(dv-np.dot(dv,pv))
    dgl=-(pv[0]-copy_mass)/prob*pgen*(1-pgen)
    coverage=np.array([.2,.1,.4,.3])
    loss=lambda al,vl,gl:-math.log(distribution(al,vl,gl)[gold])
    return dict(source=source,attention=attention,vocabulary=vocabulary,
                vocab_probabilities=pv,p_gen=pgen,distribution=dist,
                gold=gold,loss=loss(attention_logits,vocab_logits,gate_logit),
                repeated_copy_mass=copy_mass,coverage_before=coverage,
                coverage_overlap=np.minimum(attention,coverage).sum(),
                gradients=dict(attention_logits=dal,vocab_logits=dvl,generator_logit=dgl),
                finite_difference_errors=dict(
                    attention=max_error(dal,central_difference(lambda z:loss(z,vocab_logits,gate_logit),attention_logits)),
                    vocabulary=max_error(dvl,central_difference(lambda z:loss(attention_logits,z,gate_logit),vocab_logits)),
                    gate=max_error(dgl,central_difference(lambda z:loss(attention_logits,vocab_logits,z),np.array(gate_logit)))))

def memory_forward(q,M,C,W,target=1,hops=2):
    u=q.copy();cache=[]
    for k in range(hops):
        scores=M@u;alpha=softmax(scores);o=alpha@C
        cache.append(dict(query=u.copy(),scores=scores,attention=alpha,read=o))
        u=u+o
    logits=W@u;p=softmax(logits)
    return -np.log(p[target]),cache,u,logits,p

def memory_example():
    q=np.array([1.,0.])
    M=np.array([[1.,0.],[0.,1.],[-1.,0.]])
    C=np.array([[0.,1.],[1.,0.],[.5,-.5]])
    W=np.array([[1.,0.],[0.,1.],[-1.,-1.]])
    loss,cache,u,logits,p=memory_forward(q,M,C,W)
    ds=p.copy();ds[1]-=1
    dW=np.outer(ds,u);du=W.T@ds
    dM=np.zeros_like(M);dC=np.zeros_like(C)
    for hop in reversed(cache):
        a=hop['attention'];before=hop['query']
        dC+=np.outer(a,du)
        da=C@du
        dscores=a*(da-np.dot(a,da))
        dM+=np.outer(dscores,before)
        du=du+M.T@dscores
    gradients=dict(q=du,M=dM,C=dC,W=dW)
    parameters=dict(q=q,M=M,C=C,W=W)
    checks={}
    for name,value in parameters.items():
        def f(z,name=name):
            args=parameters.copy();args[name]=z
            return memory_forward(**args)[0]
        checks[name]=max_error(gradients[name],central_difference(f,value))
    # Original Appendix Figure4 task16, in original story order.
    hop1=np.array([0.,0.,.07,.07,0.,.04,.06,.76])
    return dict(query=q,key_memory=M,value_memory=C,answer_W=W,hops=cache,
                final_query=u,answer_logits=logits,answer_probabilities=p,
                target=1,loss=loss,gradients=gradients,
                finite_difference_errors=checks,
                paper_task16_hop1_full=hop1,full_sum=hop1.sum(),
                lecture_excerpt_indices=[1,2,3,6,7],
                lecture_excerpt_sum=hop1[[1,2,3,6,7]].sum(),
                omitted_mass=hop1[[0,4,5]].sum())

def ntm_example():
    M=np.array([[1.,0.],[0.,1.],[1.,1.]])
    key=np.array([1.,.5]);beta=2.;gate=.6;gamma=2.
    previous=np.array([.1,.7,.2])
    cosine=(M@key)/(np.linalg.norm(M,axis=1)*np.linalg.norm(key))
    content=softmax(beta*cosine)
    interpolated=gate*content+(1-gate)*previous
    shift_offsets=np.array([-1,0,1]);shift_probs=np.array([.1,.8,.1])
    shifted=np.zeros(3)
    for offset,p in zip(shift_offsets,shift_probs):
        # Destination i receives source (i-offset) modulo N.
        shifted+=p*np.roll(interpolated,int(offset))
    weight=shifted**gamma;weight/=weight.sum()
    erase=np.array([.2,.8]);add=np.array([.4,-.1])
    erased=M*(1-weight[:,None]*erase[None,:])
    updated=erased+weight[:,None]*add[None,:]
    target=np.array([[.7,.1],[.2,.8],[.9,.6]])
    G=updated-target
    dM=G*(1-weight[:,None]*erase)
    de=-np.sum(G*M*weight[:,None],axis=0)
    da=np.sum(G*weight[:,None],axis=0)
    dw=np.sum(G*(add-M*erase),axis=1)
    def write_loss(mm,ww,ee,aa):
        new=mm*(1-ww[:,None]*ee)+ww[:,None]*aa
        return .5*np.sum((new-target)**2)
    # Second head: all erase operations precede all additions.
    w2=np.array([.2,.3,.5]);e2=np.array([.5,.1]);a2=np.array([-.2,.3])
    two_heads=M*(1-weight[:,None]*erase)*(1-w2[:,None]*e2)
    two_heads+=weight[:,None]*add+w2[:,None]*a2
    return dict(old_memory=M,key=key,beta=beta,cosine=cosine,content_weights=content,
                interpolation_gate=gate,previous_weights=previous,interpolated=interpolated,
                shift_offsets=shift_offsets,shift_probabilities=shift_probs,shifted=shifted,
                sharpening_gamma=gamma,weights=weight,old_memory_read=weight@M,
                erase=erase,add=add,after_erase=erased,updated_memory=updated,
                target=target,write_loss=write_loss(M,weight,erase,add),
                write_gradients=dict(memory=dM,weights=dw,erase=de,add=da),
                write_gradient_scope="Local derivatives of erase/add with M, weights, erase, add as independent inputs; addressing weights held fixed for dM.",
                finite_difference_errors=dict(
                    memory=max_error(dM,central_difference(lambda z:write_loss(z,weight,erase,add),M)),
                    weights=max_error(dw,central_difference(lambda z:write_loss(M,z,erase,add),weight)),
                    erase=max_error(de,central_difference(lambda z:write_loss(M,weight,z,add),erase)),
                    add=max_error(da,central_difference(lambda z:write_loss(M,weight,erase,z),add))),
                second_head=dict(weights=w2,erase=e2,add=a2),two_head_memory=two_heads)

def stack_example():
    old=np.array([.2,.4,.6,.8]);value=.9
    action=np.array([.7,.2,.1]);logits=np.log(action)
    push=np.r_[value,old[:-1]];pop=np.r_[old[1:],-1.];stay=old
    candidates=np.stack([push,pop,stay])
    new=action@candidates
    gradient_logits=action*(candidates[:,0]-new[0])
    numeric=central_difference(lambda z:(softmax(z)@candidates)[0],logits)
    return dict(old_top_to_bottom=old,value_to_push=value,
                actions=['push','pop','no-op'],probabilities=action,candidates=candidates,
                next_stack=new,top_gradient_logits=gradient_logits,
                top_gradient_push_value=action[0],
                finite_difference_error=max_error(gradient_logits,numeric),
                empty_sentinel=-1.,
                boundary='Finite four-slot exercise: push discards the bottom; pop fills the last slot with -1.')

def polygon_area(points):
    p=np.asarray(points,float)
    return .5*abs(np.dot(p[:,0],np.roll(p[:,1],-1))-np.dot(p[:,1],np.roll(p[:,0],-1)))

def metric_example():
    hull=np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    predicted=np.array([[0.,0.],[1.,0.],[1.,1.],[.5,.99],[0.,1.]])
    return dict(true_hull=hull,predicted_simple_polygon=predicted,
                true_area=polygon_area(hull),predicted_area=polygon_area(predicted),
                area_coverage=polygon_area(predicted)/polygon_area(hull),
                exact_hull_correct=False,
                paper_pointer_table1=[
                    dict(training_n='5-50',test_n=100,exact_percent=50.3,area_percent=99.9),
                    dict(training_n='5-50',test_n=200,exact_percent=22.1,area_percent=99.9),
                    dict(training_n='5-50',test_n=500,exact_percent=1.3,area_percent=99.2)])

def all_examples():
    return dict(provenance=dict(
        title='2017 Fall Special Networks: fixed authored numerical exercises',
        authoring='Arrays and loss targets are authored exercises; paper tables and slide affine coordinates are explicitly identified.',
        lecture='sources/pdf/mlds2017-fall-special-networks.pdf',
        output_gate='Grid experiments use lecture o*tanh(memory), with the printed paper variant evaluated separately.',
        runtime='NumPy float64; no downloaded dataset or training'),
        convolution=convolution_example(),embedding_axis=embedding_axis_example(),
        pooling=pooling_example(),transpose=transpose_example(),
        receptive_field=receptive_field_example(),sampler=sampler_example(),
        highway=highway_example(),grid=grid_example(),pointer=pointer_example(),
        copy=copy_example(),memory=memory_example(),ntm=ntm_example(),
        stack=stack_example(),metrics=metric_example())

def jsonable(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:jsonable(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [jsonable(v) for v in x]
    return x

def make_figures(r,output_dir=HERE):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    files=[]
    def save(fig,name):
        path=output_dir/name
        fig.savefig(path,dpi=160,bbox_inches='tight',facecolor='white')
        plt.close(fig);files.append(path.name)
    def matrix(ax,X,title):
        X=np.asarray(X);im=ax.imshow(X,cmap='RdBu_r')
        for (i,j),v in np.ndenumerate(X):ax.text(j,i,f'{v:.2f}',ha='center',va='center',fontsize=9,color='black',bbox=dict(facecolor='white',edgecolor='none',alpha=.65,pad=.5))
        ax.set_title(title);ax.set_xticks(range(X.shape[1]));ax.set_yticks(range(X.shape[0]))
        return im
    c=r['transpose']
    fig,axes=plt.subplots(1,3,figsize=(12,3.3))
    matrix(axes[0],c['C'],'Forward matrix C')
    matrix(axes[1],c['each_scatter'],'Each source scatters its kernel')
    matrix(axes[2],np.array(c['transposed'])[None,:],'C transpose @ z: sum overlaps')
    save(fig,'01-transpose-overlap.png')
    s=r['sampler']
    fig,axes=plt.subplots(1,3,figsize=(12,3.6))
    matrix(axes[0],s['U'],'Authored input: row / column')
    axes[0].plot(s['source_coordinate'][1]-1,s['source_coordinate'][0]-1,'ko',mfc='none',mew=2,ms=14)
    matrix(axes[1],s['weights'],'Bilinear weights at (1.6, 2.4)')
    matrix(axes[2],s['total_dU'],'Input gradient: sampler + localizer')
    for ax in axes:
        ax.set_xticks(range(4),range(1,5));ax.set_yticks(range(3),range(1,4))
    save(fig,'02-bilinear-sampling.png')
    h=r['highway']
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for j,key in enumerate(['x','H','y']):
        axes[0].bar(np.arange(3)+(j-1)*.23,h[key],width=.23,label=key)
    axes[0].legend();axes[0].set_title('Highway output');axes[0].set_xticks(range(3))
    for j,(key,values) in enumerate(h['input_gradient_branches'].items()):
        axes[1].bar(np.arange(3)+(j-1)*.23,values,width=.23,label=key)
    axes[1].legend();axes[1].set_title('Three routes into input gradient');axes[1].set_xticks(range(3))
    save(fig,'03-highway-gradients.png')
    g=r['grid'];fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,key in zip(axes,['time','depth']):
        vals=np.array([a[key]['memory'] for a in g['unroll']])
        matrix(ax,vals,f'{key.title()} memory at each block')
        ax.set_yticklabels(['t1/l1','t1/l2','t2/l1','t2/l2'])
    save(fig,'04-grid-memories.png')
    m=r['memory'];n=r['ntm']
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for i,hop in enumerate(m['hops']):axes[0].bar(np.arange(3)+(i-.5)*.3,hop['attention'],width=.3,label=f'Hop {i+1}')
    axes[0].set_title('Two-hop read attention');axes[0].set_xticks(range(3));axes[0].legend();axes[0].set_ylim(0,1)
    for key in ['content_weights','interpolated','shifted','weights']:
        axes[1].plot(range(3),n[key],marker='o',label=key.replace('_',' '))
    axes[1].set_title('NTM addressing stages');axes[1].set_xticks(range(3));axes[1].legend(fontsize=8)
    save(fig,'05-memory-addressing.png')
    st=r['stack'];fig,axes=plt.subplots(1,2,figsize=(10,4))
    matrix(axes[0],st['candidates'],'Push / pop / no-op candidates')
    axes[0].set_yticklabels(st['actions'])
    axes[1].bar(range(4),st['next_stack']);axes[1].set_xticks(range(4),['top','2','3','4']);axes[1].set_ylim(-1,1);axes[1].set_title('0.7 push + 0.2 pop + 0.1 no-op')
    save(fig,'06-soft-stack.png')
    met=r['metrics'];fig,axes=plt.subplots(1,2,figsize=(9,4))
    for ax,key,title in zip(axes,['true_hull','predicted_simple_polygon'],['True convex hull','Extra interior vertex: 99.5% area']):
        p=np.asarray(met[key]);p=np.vstack([p,p[0]])
        ax.fill(p[:,0],p[:,1],alpha=.25,color='#3761a8');ax.plot(p[:,0],p[:,1],'o-',color='#3761a8')
        ax.set_aspect('equal');ax.set_title(title);ax.set_xlim(-.05,1.05);ax.set_ylim(-.05,1.05)
    save(fig,'07-pointer-metrics.png')
    return files

def main():
    r=all_examples()
    r['figures']=make_figures(r)
    (HERE/'results.json').write_text(json.dumps(jsonable(r),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'results':str(HERE/'results.json'),'figures':r['figures'],
        'gradient_errors':{k:v['finite_difference_errors'] for k,v in r.items() if isinstance(v,dict) and 'finite_difference_errors' in v},
        'sampler_value':r['sampler']['value'],'stack':r['stack']['next_stack'].tolist()},indent=2))

if __name__=='__main__':
    main()
