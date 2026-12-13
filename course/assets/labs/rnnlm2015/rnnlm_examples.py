from pathlib import Path
import json, math
import numpy as np

ROOT=Path(__file__).resolve().parent
def arr(x): return np.asarray(x,dtype=np.float64)
def softmax(x):
    z=arr(x); z=z-np.max(z); y=np.exp(z); return y/y.sum()
def logsumexp(x):
    z=arr(x); m=z.max(); return float(m+np.log(np.exp(z-m).sum()))
def sig(x): return 1/(1+np.exp(-arr(x)))
def conv(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:conv(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [conv(v) for v in x]
    return x
def central_gradient(fun,x,eps=1e-6):
    x=arr(x); out=np.empty_like(x)
    for i in range(x.size):
        a=x.copy(); b=x.copy(); a[i]+=eps; b[i]-=eps
        out[i]=(fun(a)-fun(b))/(2*eps)
    return out
def base():
    return arr([1,-2]),arr([[.2,.1],[-.1,.3],[.4,-.2],[.1,.5],[-.3,-.1]]),arr([.1,-.2,0,.2,-.1])
def pack(h,W,b):return np.concatenate([W.ravel(),b,h])
def unpack(z):return z[15:17],z[:10].reshape(5,2),z[10:15]
def hw3():
    rows=[]
    for word,p,suffix in [('very',.3,.01),('was',.001,.02)]:
        product=p*suffix
        rows.append(dict(word=word,blank_probability=p,suffix_probability=suffix,conditional_product=product,conditional_log_score=math.log(p)+math.log(suffix),prefix_probability=.1*.2,full_product=.1*.2*product,full_log_score=math.log(.1)+math.log(.2)+math.log(p)+math.log(suffix)))
    h=0.; trace=[]
    for token,x in [('START',.4),('today',.2),('is',-.1)]:
        old=h; h=.5*h+x; trace.append(dict(token=token,x=x,previous_h=old,h=h))
    return dict(training_inputs=['START','thank','you','very'],training_targets=['thank','you','very','much'],rows=rows,conditional_ratio=rows[0]['conditional_product']/rows[1]['conditional_product'],original_page4_product=.003,page5_and_audio_printed_product=.03,prefix_memory=dict(recurrence='h=.5*h+x',initial_h=0.,trace=trace,skip_prefix_h=-.1,candidate_h={'very':.5*h+.3,'was':.5*h-.2}),ranking_flip=dict(blank_log_scores=[-2.,-3.],suffix_log_scores=[-8.,-4.],total_log_scores=[-10.,-7.],blank_best=0,full_best=1))
def full_softmax():
    h,W,b=base(); z=W@h+b; p=softmax(z); target=0; d=p.copy(); d[target]-=1
    loss=logsumexp(z)-z[target]; gW=d[:,None]*h; gb=d; gh=W.T@d
    eta=.1; W1=W-eta*gW; b1=b-eta*gb; z1=W1@h+b1; p1=softmax(z1)
    analytic=np.concatenate([gW.ravel(),gb,gh])
    def objective(v):
        hh,WW,bb=unpack(v); s=WW@hh+bb
        return logsumexp(s)-s[target]
    numeric=central_gradient(objective,pack(h,W,b))
    return dict(h=h,W=W,b=b,target=target,words=list('ABCDE'),scores=z,probabilities=p,loss=loss,score_gradient=d,W_gradient=gW,b_gradient=gb,h_gradient=gh,parameter_gradient_order='W row-major (10), b (5), h (2)',analytic_gradient=analytic,central_gradient=numeric,max_gradient_error=float(np.max(np.abs(analytic-numeric))),eta=eta,update_h=False,updated_W=W1,updated_b=b1,updated_scores=z1,updated_probabilities=p1,updated_loss=logsumexp(z1)-z1[target])
def nce():
    h,W,b=base(); q=arr([.4,.1,.2,.2,.1]); k=2; target=0
    def calc(h,W,b,noise):
        s=W@h+b; logits=s-np.log(k*q); post=sig(logits); g=np.zeros(5)
        loss=float(np.logaddexp(0,-logits[target])); g[target]+=post[target]-1
        terms=[dict(word=target,label=1,logit=float(logits[target]),posterior=float(post[target]),loss=loss,score_gradient=float(post[target]-1))]
        for w in noise:
            val=float(np.logaddexp(0,logits[w])); loss+=val; g[w]+=post[w]
            terms.append(dict(word=w,label=0,logit=float(logits[w]),posterior=float(post[w]),loss=val,score_gradient=float(post[w])))
        return dict(scores=s,noise=q,k=k,target=target,negative_ids=noise,unnormalized_values=np.exp(s),noise_corrected_logits=logits,data_posteriors=post,terms=terms,loss=loss,score_gradient=g,W_gradient=g[:,None]*h,b_gradient=g,h_gradient=W.T@g,active_rows=np.flatnonzero(g))
    normal=calc(h,W,b,[2,4]); collision=calc(h,W,b,[0,4]); z=pack(h,W,b)
    for item in [normal,collision]:
        noise=item['negative_ids']
        def objective(v):
            hh,WW,bb=unpack(v); return calc(hh,WW,bb,noise)['loss']
        analytic=np.concatenate([item['W_gradient'].ravel(),item['b_gradient'],item['h_gradient']])
        numeric=central_gradient(objective,z)
        item.update(analytic_gradient=analytic,central_gradient=numeric,max_gradient_error=float(np.max(np.abs(analytic-numeric))))
    return dict(h=h,W=W,b=b,noise_distribution=q,k=k,loss_reduction='sum over one data sample and two noise draws',normal=normal,positive_collision=collision,stored_output_rows=5,normal_sample_entries=3,normal_distinct_rows=3,collision_distinct_rows=2)
def class_head():
    h,W,b=base(); C=arr([[.2,.3],[-.2,.1]]); cb=arr([.1,-.1]); ids=np.array([0,0,0,1,1])
    def calc(h,W,b,C,cb,target):
        cs=C@h+cb; pc=softmax(cs); ws=W@h+b; cond=np.zeros(5)
        for c in range(2):cond[ids==c]=softmax(ws[ids==c])
        full=pc[ids]*cond; tc=ids[target]; dc=pc.copy();dc[tc]-=1
        dw=np.zeros(5); dw[ids==tc]=cond[ids==tc]; dw[target]-=1
        loss=-math.log(pc[tc])-math.log(cond[target])
        return dict(target=target,target_class=int(tc),class_scores=cs,class_probabilities=pc,word_scores=ws,within_class_probabilities=cond,word_probabilities=full,probability_sum=full.sum(),class_loss=-math.log(pc[tc]),within_class_loss=-math.log(cond[target]),loss=loss,class_score_gradient=dc,word_score_gradient=dw,C_gradient=dc[:,None]*h,cb_gradient=dc,W_gradient=dw[:,None]*h,b_gradient=dw,h_gradient=C.T@dc+W.T@dw,active_word_rows=np.flatnonzero(dw))
    initial=np.concatenate([W.ravel(),b,C.ravel(),cb,h]); cases=[]
    def unpackall(v):return v[21:23],v[:10].reshape(5,2),v[10:15],v[15:19].reshape(2,2),v[19:21]
    for target in [0,3]:
        d=calc(h,W,b,C,cb,target)
        a=np.concatenate([d['W_gradient'].ravel(),d['b_gradient'],d['C_gradient'].ravel(),d['cb_gradient'],d['h_gradient']])
        numeric=central_gradient(lambda v:calc(*unpackall(v),target)['loss'],initial)
        eta=.1; W1=W-eta*d['W_gradient'];b1=b-eta*d['b_gradient'];C1=C-eta*d['C_gradient'];cb1=cb-eta*d['cb_gradient']
        after=calc(h,W1,b1,C1,cb1,target)
        d.update(analytic_gradient=a,central_gradient=numeric,max_gradient_error=float(np.max(np.abs(a-numeric))),eta=eta,update_h=False,updated_W=W1,updated_b=b1,updated_C=C1,updated_cb=cb1,updated_within_class_probabilities=after['within_class_probabilities'],updated_word_probabilities=after['word_probabilities'],updated_loss=after['loss'])
        cases.append(d)
    return dict(h=h,W=W,b=b,C=C,cb=cb,class_ids=ids,classes=[['A','B','C'],['D','E']],parameter_gradient_order='W(10),b(5),C(4),cb(2),h(2)',cases=cases)
def complexity():
    V=10000; H=200; k=10; full=V*(H+1); rows=[]
    for C in [10,100,1000]:
        size=V//C; active=C+size
        rows.append(dict(classes=C,equal_class_size=size,stored_parameters=(V+C)*(H+1),active_score_count=active,active_linear_units=active*(H+1),score_count_speed_ratio=V/active))
    return dict(vocabulary=V,hidden=H,full_output_parameters=full,full_score_count=V,class_cases=rows,nce_noise_count=k,nce_sample_entries=k+1,nce_max_distinct_rows=k+1,nce_stored_parameters=full,nce_active_linear_units=(k+1)*(H+1),nce_score_count_ratio=V/(k+1),balanced_tree_max_depth=math.ceil(math.log2(V)),counts_include_bias=True,counts_exclude_recurrent_core=True)
def normalization():
    logits=arr([[1,2,0],[.5,-1,1.5],[-.5,.2,.8]]); gamma=.4
    def calc(z):
        logz=np.array([logsumexp(row) for row in z]); mean=logz.mean(); centered=logz-mean; probs=np.array([softmax(row) for row in z])
        loss=gamma/(2*len(z))*float(centered@centered); g=gamma/len(z)*centered[:,None]*probs
        return dict(logits=z,logZ=logz,mean_logZ=mean,population_variance=float(np.mean(centered**2)),penalty=loss,probabilities=probs,logZ_gradient=gamma/len(z)*centered,logit_gradient=g)
    d=calc(logits); shifted=calc(logits+7)
    n=central_gradient(lambda v:calc(v.reshape(3,3))['penalty'],logits.ravel()).reshape(3,3)
    d.update(central_gradient=n,max_gradient_error=float(np.max(np.abs(d['logit_gradient']-n))))
    rows=[]
    for word,blank,target,other in [('A',.6,3.,97.),('B',.4,2.,1.)]:
        Z=target+other;rows.append(dict(candidate=word,blank_probability=blank,target_unnormalized=target,other_unnormalized=other,Z=Z,target_probability=target/Z,raw_product=blank*target,normalized_product=blank*target/Z,constant_Z_approx_product=blank*target/math.sqrt(300)))
    return dict(ranking=rows,raw_best='A',normalized_best='B',constant_normalizer=math.sqrt(300),constant_approx_best='A',gamma=gamma,variance=d,common_shift=7.,shifted=shifted,simple_logZ=arr([2,4,6]),simple_mean=4.,simple_population_variance=8/3,simple_penalty=gamma*.5*(8/3),simple_logZ_gradient=arr([-2,0,2])*gamma/3)
def contraction():
    W=arr([[.3,-.2],[.1,.4]]); WI=arr([1,-.5]); b=arr([.1,0]); xs=arr([.2,-.1,.4,0,.3,-.2,.1,.5]); h=arr([1,-1]); other=arr([-1,1]); initial=float(np.max(np.abs(h-other))); rho=float(np.max(np.sum(np.abs(W),axis=1))); P=np.eye(2);trace=[]
    for t,x in enumerate(xs,1):
        a=W@h+WI*x+b; aa=W@other+WI*x+b;h=np.tanh(a);other=np.tanh(aa)
        J=np.diag(1-h*h)@W;P=J@P
        trace.append(dict(step=t,input=x,preactivation=a,other_preactivation=aa,h=h.copy(),other_h=other.copy(),distance_inf=float(np.max(np.abs(h-other))),bound=initial*rho**t,jacobian=J,jacobian_product=P.copy(),jacobian_product_inf=float(np.max(np.sum(np.abs(P),axis=1))),jacobian_bound=rho**t))
    return dict(W=W,WI=WI,b=b,inputs=xs,initial_h=arr([1,-1]),other_initial_h=arr([-1,1]),activation='tanh',gamma=1.,row_l1=np.sum(np.abs(W),axis=1),rho=rho,initial_distance=initial,trace=trace,boundary_example=dict(activation='identity',W=1.,gamma=1.,rho=1.,initial_states=[1.,-1.],distance_after_any_step=2.))
def primal_dual():
    W=arr([[.7,-.6],[.2,.1]]); g=arr([[.1,-.2],[-.3,.4]]); lam=arr([.5,.2]);eta=.1;bound=1.
    A=W-eta*g;threshold=eta*lam[:,None];new=np.sign(A)*np.maximum(np.abs(A)-threshold,0); oldnorm=np.abs(W).sum(1); newnorm=np.abs(new).sum(1); lnew=np.maximum(0,lam+eta*(oldnorm-bound))
    return dict(W=W,objective_gradient=g,lambda_before=lam,eta=eta,constraint_bound=bound,gradient_step=A,thresholds=threshold,updated_W=new,row_l1_before=oldnorm,row_l1_after=newnorm,constraint_residual_after=newnorm-bound,lambda_increment=eta*(oldnorm-bound),lambda_after=lnew,dual_uses='old W row norms',first_row_feasible_after=bool(newnorm[0]<=bound))
def tree():
    right=arr([.4,.2,.7,.1,.6,.3,.8]); rows=[]
    for leaf in range(8):
        bits=[(leaf>>shift)&1 for shift in [2,1,0]];node=0;nodes=[];factors=[]
        for bit in bits:
            nodes.append(node);factors.append(float(right[node] if bit else 1-right[node]));node=2*node+1+bit
        rows.append(dict(leaf=leaf,bits=bits,nodes=nodes,branch_probabilities=factors,probability=float(np.prod(factors)),log_probability=float(np.log(factors).sum())))
    target=rows[3];g=np.zeros(7)
    for n,bit in zip(target['nodes'],target['bits']):g[n]=right[n]-bit
    logits=np.log(right/(1-right))
    def f(z):
        p=sig(z);loss=0.
        for n,bit in zip(target['nodes'],target['bits']):loss-=math.log(p[n] if bit else 1-p[n])
        return loss
    numeric=central_gradient(f,logits)
    counter=arr([.3,.3,.004,.396])
    return dict(right_probabilities=right,leaves=rows,probability_sum=sum(x['probability'] for x in rows),target_leaf=3,target_path=target,loss=-target['log_probability'],node_logits=logits,node_logit_gradient=g,central_gradient=numeric,max_gradient_error=float(np.max(np.abs(g-numeric))),greedy_counterexample=dict(root_right=.4,left_node_right=.5,right_node_right=.99,leaf_probabilities=counter,greedy_leaf=0,greedy_probability=.3,best_leaf=3,best_probability=.396,greedy_tie_rule='choose left'))
def evaluate():
    return dict(title='RNNLM 2015: exact lecture examples and inspectable mechanisms',status='frozen_defaults',groups=dict(hw3_scores=hw3(),full_softmax=full_softmax(),nce=nce(),class_head=class_head(),complexity=complexity(),normalization=normalization(),contraction=contraction(),primal_dual=primal_dual(),tree=tree()))
if __name__=='__main__':
    result=conv(evaluate()); (ROOT/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'groups':list(result['groups']),'path':str(ROOT/'results.json'),'hw3_ratio':result['groups']['hw3_scores']['conditional_ratio'],'full_loss':result['groups']['full_softmax']['loss'],'nce_loss':result['groups']['nce']['normal']['loss'],'class_loss_A':result['groups']['class_head']['cases'][0]['loss'],'tree_target':result['groups']['tree']['target_path']['probability']},ensure_ascii=False))
