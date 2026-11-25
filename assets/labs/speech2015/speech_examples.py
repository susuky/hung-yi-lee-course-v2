"""Forty reproducible examples for the Speech2015 illustrated lessons.
Run: python speech_examples.py
Results, complete inputs and all intermediate arrays are saved in results.json.
"""
from pathlib import Path
import json, math, itertools
import numpy as np
from speech_core import *
HERE=Path(__file__).resolve().parent

def pack(*arrays):
    return np.concatenate([np.asarray(a,dtype=np.float64).ravel() for a in arrays])

def unpack(theta,shapes):
    out=[];offset=0
    for shape in shapes:
        n=math.prod(shape);out.append(theta[offset:offset+n].reshape(shape));offset+=n
    assert offset==len(theta)
    return out

def ce(z,labels):
    p=softmax(z);y=np.eye(z.shape[-1])[labels]
    return float(-np.log(p[np.arange(len(labels)),labels]).mean()),p,(p-y)/len(labels)

def all_examples():
    G={};checks=[]
    def check(name,a,b,tol=1e-10):
        a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
        err=float(np.max(np.abs(a-b))) if a.size else 0.0
        ok=bool(np.allclose(a,b,atol=tol,rtol=tol))
        checks.append(dict(name=name,values=int(a.size),max_abs_error=err,passed=ok))
        assert ok,(name,err)
    def fd(name,fn,theta,analytic):
        numeric=five_point_gradient(fn,theta)
        check(name,analytic,numeric,2e-8)
        checks[-1].update(kind='five_point_finite_difference',step=1e-4,
                         parameters=theta,analytic=analytic,numeric=numeric)

    # 01: comparing word hypotheses uses both acoustics and language probability.
    names=['what do you think','what did you think','what do youth think']
    acoustic=np.array([.012,.018,.025]);lm=np.array([.5,.3,.02]);joint=acoustic*lm
    G['bayes_words']=dict(phrases=names,acoustic=acoustic,language_probability=lm,
                         joint=joint,posterior_within_candidates=joint/joint.sum(),
                         winner=names[int(joint.argmax())])

    # 02: explicit frame/splice boundary rule: repeat the nearest boundary frame.
    small=np.arange(15,dtype=float).reshape(5,3)/10
    indices=np.clip(np.arange(5)[:,None]+np.array([-1,0,1]),0,4)
    G['framing_splicing']=dict(sample_rate=16000,samples=16000,window=400,hop=160,
        full_frame_count=1+(16000-400)//160,first_frame_start=0,last_frame_start=15520,
        frame_center_milliseconds=(np.arange(98)*160+200)/16,
        features=small,splice_offsets=[-1,0,1],source_indices=indices,
        spliced=small[indices].reshape(5,9),mfcc_dimension=39,
        counts={str(c):39*(2*c+1) for c in [1,4,10]})

    # 03: context-dependent phones retain their place in a word graph.
    words={'what':['hh','w','aa','t'],'do':['d','uw'],'you':['y','uw'],'think':['th','ih','ng','k']}
    phones=sum(words.values(),[]);padded=['sil']+phones+['sil']
    triples=[dict(position=i,phone=padded[i+1],left=padded[i],right=padded[i+2],
                  triphone=padded[i]+'-'+padded[i+1]+'+'+padded[i+2],
                  states=[3*i+j for j in range(3)]) for i in range(len(phones))]
    G['lexicon_triphone']=dict(words=words,phones=phones,triphones=triples,
        illustrative_phone_inventory=40,untied_triphones=40**3,
        untied_three_state_count=3*40**3,logical_states_for_phrase=3*len(phones))

    # 04: a small discrete HMM; all 8 paths are enumerated.
    pi=np.array([.6,.4]);A=np.array([[.7,.3],[.4,.6]])
    B=np.array([[.5,.4,.1],[.1,.3,.6]]);obs=np.array([0,1,2]);E=B[:,obs].T
    paths=hmm_paths(pi,A,E);hr=hmm(pi,A,E)
    G['hmm_paths']=dict(pi=pi,A=A,B=B,observations=obs,emissions=E,paths=paths,**hr)
    check('HMM forward versus all paths',hr['likelihood'],sum(x['joint_probability'] for x in paths))
    check('HMM best path versus all paths',hr['best_path_probability'],max(x['joint_probability'] for x in paths))
    check('HMM posterior row sums',hr['gamma'].sum(1),np.ones(3))

    # 05: one Baum-Welch iteration on that exact observation sequence.
    gamma,xi=hr['gamma'],hr['xi']
    pi2=gamma[0];A2=xi.sum(0)/gamma[:-1].sum(0)[:,None]
    B2=np.stack([gamma[obs==k].sum(0) for k in range(3)],axis=1)/gamma.sum(0)[:,None]
    hr2=hmm(pi2,A2,B2[:,obs].T)
    G['hmm_learning']=dict(pi_before=pi,A_before=A,B_before=B,gamma=gamma,xi=xi,
        expected_transition_count=xi.sum(0),expected_state_occupancy=gamma.sum(0),
        pi_after=pi2,A_after=A2,B_after=B2,
        likelihood_before=hr['likelihood'],likelihood_after=hr2['likelihood'])
    check('EM A row sums',A2.sum(1),np.ones(2))
    check('EM B row sums',B2.sum(1),np.ones(2))
    assert hr2['likelihood']>=hr['likelihood']

    # 06: long sequence; retain local normalization at every frame.
    longobs=np.tile(obs,400);unscaled=pi*B[:,longobs[0]]
    local=unscaled.copy();scales=[float(local.sum())];scaled=local/scales[0]
    for o in longobs[1:]:
        unscaled=(unscaled@A)*B[:,o]
        local=(scaled@A)*B[:,o];scales.append(float(local.sum()));scaled=local/scales[-1]
    lh=hmm(pi,A,B[:,longobs].T)
    G['hmm_long_scaling']=dict(repetitions=400,frames=len(longobs),naive_final=unscaled,
        naive_likelihood=float(unscaled.sum()),local_normalizers=scales,
        last_scaled_alpha=scaled,log_likelihood=float(np.log(scales).sum()),
        log_forward_likelihood=lh['log_likelihood'])
    check('Scaled HMM versus log forward',np.log(scales).sum(),lh['log_likelihood'],2e-11)

    # 07: a Gaussian mixture returns a density, with an explicit value above 1.
    x=np.array([-.4,0,.8]);mix=np.array([.65,.35]);means=np.array([-.4,.8]);std=np.array([.18,.35])
    pdf=np.exp(-.5*((x[:,None]-means)/std)**2)/(std*np.sqrt(2*np.pi))
    weighted=pdf*mix;density=weighted.sum(1)
    G['gaussian_mixture']=dict(x=x,weights=mix,means=means,std=std,
        component_density=pdf,weighted_density=weighted,density=density,
        responsibilities=weighted/density[:,None],
        first_component_mass_within_0p1_of_its_mean=math.erf(.1/(.18*np.sqrt(2))))

    # 08: one complete frame classifier, all 17 parameters and gradients.
    X=np.array([[.2,-.4,.7],[-.5,.3,.1]])
    W=np.array([[.3,-.2],[.1,.4],[-.5,.2]]);b=np.array([.05,-.1])
    V=np.array([[.4,-.3,.2],[-.2,.5,.1]]);c=np.array([.01,-.04,.08]);labels=np.array([0,2])
    theta=pack(W,b,V,c);shapes=[W.shape,b.shape,V.shape,c.shape]
    def frame_fn(th):
        w,bb,v,cc=unpack(th,shapes);z=X@w+bb;h=sigmoid(z);lo=h@v+cc
        loss,p,dlo=ce(lo,labels);dh=dlo@v.T;dz=dh*h*(1-h)
        grad=pack(X.T@dz,dz.sum(0),h.T@dlo,dlo.sum(0))
        return loss,grad,dict(preactivation=z,hidden=h,logits=lo,probabilities=p,
                             logit_gradient=dlo,hidden_gradient=dh,preactivation_gradient=dz)
    loss,grad,cache=frame_fn(theta);newtheta=theta-.1*grad
    G['frame_dnn']=dict(X=X,W=W,b=b,V=V,c=c,labels=labels,parameter_order=['W','b','V','c'],
        theta=theta,loss=loss,gradient=grad,learning_rate=.1,theta_after=newtheta,
        loss_after=frame_fn(newtheta)[0],**cache)
    fd('Frame DNN all17parameters',lambda th:frame_fn(th)[0],theta,grad)

    # 09: SVD linear bottleneck, including the actual cost inequality.
    dense=np.array([[1,.2,.3],[.4,.8,-.2],[-.3,.1,.5],[.7,-.5,.4]])
    u,s,vt=np.linalg.svd(dense,full_matrices=False);ranked=[]
    xv=np.array([.3,-.5,.8])
    for k in [1,2,3]:
        left=u[:,:k]*s[:k];right=vt[:k]
        ranked.append(dict(rank=k,U=left,V=right,approximation=left@right,
            output=left@(right@xv),frobenius_error=float(np.linalg.norm(dense-left@right)),
            dense_multiplications=12,factor_multiplications=k*7))
    G['low_rank']=dict(W=dense,x=xv,dense_output=dense@xv,singular_values=s,cases=ranked,
        large=dict(M=2048,N=2048,K=50,dense=2048**2,factor=50*4096,
                   saving_fraction=1-(50*4096)/(2048**2)))
    check('Full rank SVD reconstructs W',ranked[-1]['approximation'],dense)

    # 10: Tandem retrains its Gaussian statistics on the learned features.
    tx=np.array([[.1,.2],[.2,.35],[.7,.75],[.85,.8]])
    tl=np.array([0,0,1,1]);tstats=[]
    test=np.array([.3,.4])
    for label in [0,1]:
        z=tx[tl==label];mu=z.mean(0);var=((z-mu)**2).mean(0)+.01
        value=float(np.exp(-.5*((test-mu)**2/var).sum())/np.sqrt((2*np.pi)**2*np.prod(var)))
        tstats.append(dict(state=label,mean=mu,population_variance_with_floor=var,density=value))
    G['tandem_features']=dict(training_hidden_features=tx,training_labels=tl,
        variance_added=.01,test_feature=test,state_gaussians=tstats)

    # 11: state priors can reverse the ranking of DNN posteriors.
    q=np.array([[.6,.4],[.7,.3],[.3,.7]]);prior=np.array([.8,.2]);ratio=q/prior
    candidates=[dict(states=[0,0,1],lm=.6),dict(states=[1,1,1],lm=.4)]
    for z in candidates:
        z['raw_posterior_product']=math.prod(q[t,i] for t,i in enumerate(z['states']))
        z['acoustic_ratio_product']=math.prod(ratio[t,i] for t,i in enumerate(z['states']))
        z['joint_score']=z['acoustic_ratio_product']*z['lm']
    G['hybrid_prior']=dict(posterior=q,prior=prior,likelihood_ratio=ratio,candidates=candidates,
        first_frame_posterior_winner=int(q[0].argmax()),first_frame_acoustic_winner=int(ratio[0].argmax()))

    # 12: a finite three-hypothesis sequence objective.
    F=np.array([[2.,1,0,1],[1,2,1,0],[0,1,2,1]])
    w=np.array([.2,-.1,.3,.05]);llm=np.log([.5,.3,.2]);target=0
    def seq_fn(v):
        scores=F@v+llm;p=softmax(scores);loss=-np.log(p[target])
        return float(loss),p@F-F[target],scores,p
    loss,dw,score,post=seq_fn(w);w2=w-.2*dw
    G['sequence_mmi']=dict(features=F,weights=w,log_language=llm,target=target,scores=score,
        posterior=post,loss=loss,gradient=dw,learning_rate=.2,weights_after=w2,
        loss_after=seq_fn(w2)[0],expected_features=post@F,reference_features=F[target])
    fd('Finite sequence MMI4weights',lambda v:seq_fn(v)[0],w,dw)

    # 13: blank removal happens after adjacent repeats are merged.
    alphabet=['_','D','E','P'];raws=[[1,1,0,2,2,0,2,3,3],[1,1,2,2,3],[2,0,2],[2,2],[0,0,0]]
    G['ctc_collapse']=dict(alphabet=alphabet,cases=[dict(path=[alphabet[c] for c in p],
        collapsed=''.join(alphabet[c] for c in ctc_collapse(p))) for p in raws],
        deep_minimum_frames=ctc_min_frames([1,2,2,3]),aa_minimum_frames=ctc_min_frames([1,1]))

    # 14: blank is the largest at each frame, yet empty is not the best label.
    eq=np.array([[.45,.4,.15],[.5,.25,.25],[.4,.35,.25]])
    ep,el=ctc_paths(eq);greedy=eq.argmax(1)
    G['ctc_enumeration']=dict(alphabet=['_','A','B'],probabilities=eq,paths=ep,
        labels=el,greedy_path=greedy,greedy_label=ctc_collapse(greedy),best_label=el[0]['label'])
    check('All CTC paths sum1',sum(p['probability'] for p in ep),1.)

    # 15: a repeated target AA forces a separating blank; all 5 DP states.
    rq=np.array([[.2,.6,.2],[.6,.3,.1],[.2,.65,.15],[.3,.3,.4]]);rt=[1,1]
    rf=ctc_fb(rq,rt);rp,rl=ctc_paths(rq);matching=[p for p in rp if p['label']==rt]
    G['ctc_dynamic_program']=dict(alphabet=['_','A','B'],probabilities=rq,target=rt,
        matching_paths=matching,empty_target=ctc_fb(rq,[]),**rf)
    check('CTC repeated target DP versus enumeration',rf['probability'],sum(p['probability'] for p in matching))
    check('CTC posterior row sums',rf['class_posterior'].sum(1),np.ones(4))

    # 16: train all 9 parameters of a small CTC output layer for one step.
    cx=np.array([[.2,-.3],[.4,.1],[-.2,.5],[.1,.7]])
    cw=np.array([[.3,-.4,.2],[-.2,.5,.1]]);cb=np.array([.1,-.05,.03]);ct=pack(cw,cb)
    def ctc_fn(th):
        ww,bb=unpack(th,[cw.shape,cb.shape]);logits=cx@ww+bb;qq=softmax(logits);res=ctc_fb(qq,[1,1])
        dz=res['logit_gradient'];gr=pack(cx.T@dz,dz.sum(0))
        return res['nll'],gr,dict(logits=logits,probabilities=qq,ctc=res)
    cl,cg,ccache=ctc_fn(ct);ct2=ct-.1*cg
    G['ctc_gradient']=dict(X=cx,W=cw,b=cb,target=[1,1],loss=cl,theta=ct,gradient=cg,
        parameter_order=['W','b'],learning_rate=.1,theta_after=ct2,
        loss_after=ctc_fn(ct2)[0],**ccache)
    fd('CTC output layer9parameters',lambda th:ctc_fn(th)[0],ct,cg)
    fd('CTC12logits',lambda z:ctc_fb(softmax(z.reshape(4,3)),[1,1])['nll'],
        ccache['logits'].ravel(),ccache['ctc']['logit_gradient'].ravel())

    # 17: prefix blank/nonblank accounting; beam pruning changes retained mass.
    exact=ctc_prefix(eq);beams={str(k):ctc_prefix(eq,k) for k in [1,2,3]}
    G['ctc_prefix']=dict(probabilities=eq,exact=exact,beams=beams)
    enumdict={tuple(z['label']):z['probability'] for z in el}
    for z in exact[-1]:check('Prefix '+str(z['label']),z['probability'],enumdict.get(tuple(z['label']),0))

    # 18: preserve an explicit alignment and denominator when reporting errors.
    ref='we need a red door now'.split();hyp='we want red door now please'.split()
    er=edit_distance(ref,hyp)
    G['edit_distance']=dict(reference=ref,hypothesis=hyp,word_result=er,
        character_reference='DEEP',character_hypothesis='DEP',
        character_result=edit_distance('DEEP','DEP'),
        insertion_example=edit_distance(['a'],['a','b','c']))
    
    # 19: fixed-length word crop/pad and an active ranking-loss example.
    short=np.arange(12).reshape(6,2);long=np.arange(24).reshape(12,2)
    a=np.array([.6,.8]);positive=np.array([1.,0]);negative=np.array([0.,1]);margin=.2
    scorep=float(a@positive);scoren=float(a@negative);rankloss=max(0,margin+scoren-scorep)
    def ngrams(word):
        s='['+word+']'
        return [s[i:i+n] for n in [1,2,3] for i in range(len(s)-n+1)]
    G['whole_word']=dict(short_input=short,short_padded=np.pad(short,((1,1),(0,0))),
        long_input=long,long_cropped=long[2:-2],target_frames=8,
        ngrams={w:ngrams(w) for w in ['cat','kat','cats']},
        acoustic_embedding=a,positive_embedding=positive,negative_embedding=negative,
        margin=margin,positive_score=scorep,negative_score=scoren,ranking_loss=rankloss,
        acoustic_gradient=negative-positive,positive_gradient=-a,negative_gradient=a)

    # 20: preserve both original-table and slide numbers without silently replacing the slide.
    layers=np.array([1,2,3,4,5,7,9]);wer=np.array([24.2,20.4,18.4,17.8,17.2,17.1,17.0])
    G['historical_depth']=dict(source='deep2016-seide2011-cd-dnn',hidden_width=2048,
        layers=layers,word_error_rate=wer,single_4634_original_table=22.4,
        single_4634_lecture_slide=22.6,deep7x2048=17.1,
        matched_parameter_relative_reduction=(22.4-17.1)/22.4,
        context_relative_reduction=(26-22.4)/26,
        realigned_sparse=16.1,rt03_baseline=27.4,rt03_dnn=18.5,
        rt03_relative_reduction=(27.4-18.5)/27.4)

    # 21: a transparent factorial representation, all combinations shown.
    phone=np.array([[-1.,.2],[0.,1.],[1.,-.3]])
    speaker=np.array([[.3,-.5],[-.4,.6]])
    combos=[dict(phone=i,speaker=j,observation=phone[i]+speaker[j]) for i in range(3) for j in range(2)]
    G['representation_factors']=dict(phone_effect=phone,speaker_effect=speaker,combinations=combos,
        separate_combination_templates=6,shared_factor_vectors=5,
        condition='Additive independent phone/speaker effects in this constructed example.')

    # 22: KLD direction is teacher || adapted; teacher probabilities are fixed.
    oldz=np.array([[.8,-.2,.1],[-.3,.2,.7],[.1,.6,-.1]])
    labels=np.array([0,2,1]);oldp=softmax(oldz);rho=.4
    newz=oldz+np.array([[.2,-.1,.05],[.1,-.2,.2],[-.1,.1,.2]])
    targetmix=(1-rho)*np.eye(3)[labels]+rho*oldp
    def kl_fn(flat):
        z=flat.reshape(3,3);p=softmax(z)
        ce_loss=-np.log(p[np.arange(3),labels]).mean()
        kl=float(np.sum(oldp*(np.log(oldp)-np.log(p)))/3)
        return (1-rho)*ce_loss+rho*kl,(p-targetmix)/3,p,ce_loss,kl
    kloss,kg,kp,kce,kkl=kl_fn(newz.ravel())
    G['kld_adaptation']=dict(original_logits=oldz,original_probabilities=oldp,
        adapted_logits=newz,adapted_probabilities=kp,labels=labels,rho=rho,
        mixed_targets=targetmix,cross_entropy=kce,kl_teacher_to_adapted=kkl,loss=kloss,
        gradient=kg,mixed_target_cross_entropy=float(-np.sum(targetmix*np.log(kp))/3),
        teacher_entropy=float(-np.sum(oldp*np.log(oldp))/3),
        rho1_initial_gradient=(softmax(oldz)-oldp)/3,
        l2_logit_distance=float(.5*((newz-oldz)**2).sum()),
        l2_logit_gradient=newz-oldz)
    fd('KLD9logits',lambda v:kl_fn(v)[0],newz.ravel(),kg.ravel())
    check('KLD target equivalence',G['kld_adaptation']['mixed_target_cross_entropy']-
        rho*G['kld_adaptation']['teacher_entropy'],kloss)

    # 23: one transform is reused before each frame enters the splice.
    ax=np.array([[.2,-.3],[.4,.5],[-.1,.7]])
    fixed=np.array([[.3,-.2,.1],[-.4,.1,.2],[.2,.3,-.3],[.1,-.5,.4],[-.2,.4,.3],[.5,.1,-.2]])
    wa=np.eye(2);ba=np.zeros(2);at=pack(wa,ba)
    def adapt_fn(th):
        ww,bb=unpack(th,[(2,2),(2,)]);trans=ax@ww+bb;logits=trans.reshape(1,6)@fixed
        loss,p,dz=ce(logits,np.array([2]));dt=(dz@fixed.T).reshape(3,2)
        per=np.stack([np.outer(ax[t],dt[t]) for t in range(3)])
        return loss,pack(per.sum(0),dt.sum(0)),dict(transformed=trans,logits=logits,
            probabilities=p,output_to_transform_gradient=dt,per_frame_weight_gradient=per)
    aloss,agrad,ac=adapt_fn(at)
    G['shared_input_transform']=dict(X=ax,fixed_classifier=fixed,Wa=wa,bias=ba,target=2,
        theta=at,loss=aloss,gradient=agrad,**ac,
        lecture_3frame=dict(frame_dimension=39,shared_weights=39**2,
                           full_splice_weights=(3*39)**2,shared_biases=39,full_splice_biases=117))
    fd('Shared transform6parameters',lambda v:adapt_fn(v)[0],at,agrad)

    # 24: a small adapter inserted between frozen SVD factors.
    su=np.array([[.3,-.2],[.5,.1],[-.4,.6]])
    sv=np.array([[.2,.4,-.1,.3],[-.3,.2,.5,-.2]])
    sx=np.array([[.2,-.3,.7,.1],[.4,.6,-.2,.5]]);sw=np.eye(2);sl=np.array([0,2])
    def svd_fn(v):
        w=v.reshape(2,2);h=sx@sv.T;adapt=h@w.T;z=adapt@su.T
        loss,p,dz=ce(z,sl);dg=dz@su;grad=dg.T@h
        return loss,grad,dict(bottleneck=h,adapted=adapt,logits=z,probabilities=p)
    sloss,sg,sc=svd_fn(sw.ravel())
    G['svd_adaptation']=dict(U=su,V=sv,X=sx,Wa=sw,labels=sl,loss=sloss,
        gradient=sg,frozen_factor_parameters=su.size+sv.size,learned_parameters=sw.size,
        lecture_K50_weights=50**2,**sc)
    fd('SVD adapter4parameters',lambda v:svd_fn(v)[0],sw.ravel(),sg.ravel())

    # 25: a constant speaker vector acts as a conditional first-layer bias.
    ix=np.array([[.2,-.4],[.3,.7],[-.5,.2]])
    iw=np.array([[.3,-.2,.4],[-.1,.5,.2]])
    isw=np.array([[.2,-.3,.1],[.4,.1,-.2]])
    ivec=np.array([.6,-.2]);ib=np.array([.01,-.04,.02]);il=np.array([0,1,2])
    iz=ix@iw+ivec@isw+ib;iloss,ip,idelta=ce(iz,il)
    G['speaker_concat']=dict(X=ix,speaker_vector=ivec,acoustic_weights=iw,
        speaker_weights=isw,bias=ib,conditional_bias=ivec@isw+ib,
        concatenated_input=np.concatenate([ix,np.tile(ivec,(3,1))],axis=1),
        concatenated_weights=np.concatenate([iw,isw],axis=0),logits=iz,
        probabilities=ip,labels=il,loss=iloss,acoustic_weight_gradient=ix.T@idelta,
        speaker_weight_gradient=np.outer(ivec,idelta.sum(0)),
        speaker_vector_gradient=idelta.sum(0)@isw.T)
    check('Concatenation equals conditional bias',
        G['speaker_concat']['concatenated_input']@G['speaker_concat']['concatenated_weights']+ib,iz)

    # 26: shared hidden layer receives a weighted sum; absent head gets zero.
    mx=np.array([[.2,-.3],[.7,.4]]);mw=np.array([[.3,-.2,.1],[-.4,.5,.2]])
    mb=np.array([.02,-.03,.04]);ma=np.array([[.2,-.1,.3],[-.2,.4,.1],[.1,.2,-.3]])
    mca=np.array([.01,.02,-.03]);mB=np.array([[.4,-.2],[.1,.3],[-.3,.2]]);mcb=np.array([.02,-.01])
    yA=np.array([0,2]);yB=np.array([1,0]);weights=np.array([.7,.3])
    mt=pack(mw,mb,ma,mca,mB,mcb);msh=[v.shape for v in [mw,mb,ma,mca,mB,mcb]]
    def multi_fn(th,active=(True,True)):
        w,b,ha,ba,hb,bb=unpack(th,msh);h=sigmoid(mx@w+b)
        la,pa,da=ce(h@ha+ba,yA);lb,pb,db=ce(h@hb+bb,yB)
        da=da*weights[0]*active[0];db=db*weights[1]*active[1]
        dha=da@ha.T;dhb=db@hb.T;dz=(dha+dhb)*h*(1-h)
        gr=pack(mx.T@dz,dz.sum(0),h.T@da,da.sum(0),h.T@db,db.sum(0))
        return weights[0]*la*active[0]+weights[1]*lb*active[1],gr,dict(
            hidden=h,head_A_probabilities=pa,head_B_probabilities=pb,
            head_A_loss=la,head_B_loss=lb,hidden_gradient_A=dha,
            hidden_gradient_B=dhb,hidden_gradient_total=dha+dhb)
    ml,mg,mc=multi_fn(mt);only=multi_fn(mt,(True,False))
    G['multitask']=dict(X=mx,W=mw,b=mb,head_A=ma,bias_A=mca,head_B=mB,bias_B=mcb,
        labels_A=yA,labels_B=yB,loss_weights=weights,theta=mt,
        parameter_order=['W','b','head_A','bias_A','head_B','bias_B'],
        loss=ml,gradient=mg,only_A_loss=only[0],only_A_gradient=only[1],**mc)
    fd('Multitask29parameters',lambda v:multi_fn(v)[0],mt,mg)

    # 27: low-resource Mandarin transfer preserves CER and hours.
    hours=np.array([3,9,36,139]);before=np.array([45.1,40.3,31.7,29.0]);after=np.array([35.6,33.9,28.4,26.6])
    G['multilingual_transfer']=dict(source='transfer2016-huang2013',target_hours=hours,
        baseline_CER=before,transfer_CER=after,percentage_point_gain=before-after,
        relative_error_reduction=(before-after)/before,update_scope=['head','not_explicitly_stated','all','all'],
        update_scope_note='The Mandarin paragraph explicitly says less than 9 hours: output layer only; more than 10 hours: all layers. The 9-hour row does not explicitly state the update scope.',
        label_hours_saved_at_36h_comparison=139-36,
        english_hours=[3,9,36],english_baseline=[38.9,30.9,23.0],
        english_head_only=[28.0,25.3,22.4],english_all_layers=[33.4,28.9,21.6])

    # 28: DB index is computed on coordinates, independent of a visual projection.
    dx=np.array([[-2.1,0.,-2.],[-1.9,.2,2.],[.0,2.,-2.],[.2,2.2,2.],[2.0,0.,-2.],[2.2,.2,2.]])
    dl=np.repeat(np.arange(3),2)
    G['davies_bouldin']=dict(features=dx,phone_labels=dl,
        speaker_labels=np.tile([0,1],3),raw=davies_bouldin(dx,dl),
        content_features=dx[:,:2],content=davies_bouldin(dx[:,:2],dl))

    # 29: exact waveform -> STFT -> mel power -> log -> orthonormal DCT.
    fs=8000;nfft=16;hop=8;n=np.arange(64)
    signal=np.sin(2*np.pi*500*n/fs)+.5*np.sin(2*np.pi*1500*n/fs+.3)
    frames,window,spec=stft(signal,nfft,hop);power=abs(spec)**2/nfft
    edges,freq,H=mel_matrix(fs,nfft,3);mel=power@H.T;logmel=np.log(np.maximum(mel,1e-10))
    D=dct_matrix(3);mfcc=logmel@D.T;full=mfcc@D;trunc=mfcc.copy();trunc[:,2:]=0;partial=trunc@D
    recon=istft(spec,window,hop,len(signal))
    G['stft_mfcc']=dict(sample_rate=fs,nfft=nfft,hop=hop,signal=signal,
        frames=frames,window=window,spectrum_real=spec.real,spectrum_imag=spec.imag,
        power=power,frequencies=freq,mel_edges_hz=edges,mel_weights=H,mel_power=mel,
        log_floor=1e-10,log_mel=logmel,dct=D,mfcc=mfcc,
        full_log_mel_reconstruction=full,truncated_log_mel_reconstruction=partial,
        full_reconstruction_error=float(np.max(abs(full-logmel))),
        two_coefficient_error=float(np.linalg.norm(partial-logmel)),
        waveform_reconstruction=recon,waveform_error=float(np.max(abs(recon-signal))))
    check('Full orthonormal DCT inverse',full,logmel)
    check('STFT overlap-add inverse',recon,signal)

    # 30: positive local trainable filters, with input normalization shown explicitly.
    lp=np.array([[.3,.8,1.2,.4,.2],[.2,.5,.7,1.1,.3],[.6,.3,.4,.8,1.3]])
    mu=np.log(lp).mean(0);sd=np.log(lp).std(0);normalized=np.exp((np.log(lp)-mu)/sd)
    support=np.array([[1,1,1,0,0],[0,0,1,1,1]],dtype=bool)
    logw=np.array([[.1,-.2,.3,0,0],[0,0,-.1,.2,.4]])
    lC=np.array([[.3,-.2,.1],[-.4,.2,.5]]);lb=np.array([.03,-.02,.01]);ly=np.array([0,1,2])
    def filter_fn(th):
        weights=np.exp(th.reshape(2,5))*support;e=normalized@weights.T;lf=np.log(e)
        logits=lf@lC+lb;loss,p,dz=ce(logits,ly);dlf=dz@lC.T;de=dlf/e
        gr=(de.T@normalized)*weights
        return loss,gr,dict(positive_weights=weights,filter_energy=e,log_features=lf,
            logits=logits,probabilities=p,energy_gradient=de,
            normalized_power_gradient=de@weights)
    fl,fg,fc=filter_fn(logw.ravel())
    G['learned_filterbanks']=dict(power=lp,log_power_mean=mu,log_power_std=sd,
        normalized_positive_power=normalized,support=support,log_weights=logw,
        classifier=lC,bias=lb,labels=ly,loss=fl,log_weight_gradient=fg,**fc)
    fd('Learned filter10logweights',lambda v:filter_fn(v)[0],logw.ravel(),fg.ravel())

    # 31: raw-input FIR weights can be signed; they slide across the waveform.
    rn=np.arange(16);rx=np.sin(2*np.pi*rn/8)+.3*np.cos(2*np.pi*rn/3)
    rw=np.stack([np.hamming(8)*np.sin(2*np.pi*np.arange(8)/4),
                 np.hamming(8)*np.cos(2*np.pi*np.arange(8)/2.7)])
    patches=np.stack([rx[t:t+8] for t in range(0,9,2)])
    ry=patches@rw.T;rg=ry.T@patches
    G['raw_filters']=dict(signal=rx,weights=rw,patch_starts=list(range(0,9,2)),
        patches=patches,response=ry,loss=float(.5*(ry**2).sum()),
        weight_gradient=rg,frequency_response=abs(np.fft.rfft(rw,n=32,axis=1)),
        lecture_sample_rate=16000,lecture_duration_ms=170,lecture_input_samples=2720)
    fd('Raw FIR16weights',lambda v:.5*np.square(patches@v.reshape(2,8).T).sum(),
        rw.ravel(),rg.ravel())

    # 32: maximum across position and maximum across filters are distinct axes.
    fx=np.array([[.2,.6,-.1],[.7,-.2,.3],[-.4,.8,.5],[.1,-.3,.9],[.6,.2,-.5],[-.2,.4,.7]])
    fw=np.array([[[.3,-.2,.1],[.4,.1,-.3],[-.1,.2,.5]],
                 [[-.2,.4,.3],[.1,-.5,.2],[.3,.2,-.1]]])
    fb=np.array([.05,-.08]);up=np.array([.3,-.4]);ft=pack(fx,fw,fb)
    def conv_fn(th):
        x,w,b=unpack(th,[fx.shape,fw.shape,fb.shape])
        patch=np.stack([x[t:t+3] for t in range(4)])
        z=np.einsum('tij,kij->tk',patch,w)+b
        spatial=np.stack([z[0:2].max(0),z[2:4].max(0)])
        maxout=z.max(1)
        joint=np.array([z[:2].max(),z[2:].max()])
        dz=np.zeros_like(z);winners=[]
        for block in range(2):
            ii,kk=np.unravel_index(z[2*block:2*block+2].argmax(),(2,2))
            ii+=2*block;dz[ii,kk]+=up[block];winners.append([ii,int(kk)])
        dw=np.einsum('tk,tij->kij',dz,patch);dx=np.zeros_like(x)
        for t in range(4):dx[t:t+3]+=np.einsum('k,kij->ij',dz[t],w)
        return float(joint@up),pack(dx,dw,dz.sum(0)),dict(patches=patch,response=z,
            spatial_pool=spatial,maxout=maxout,joint_max=joint,winners=winners,
            response_gradient=dz,input_gradient=dx,filter_gradient=dw,bias_gradient=dz.sum(0))
    fcl,fcg,fcc=conv_fn(ft)
    G['cnn_pool_maxout']=dict(input=fx,filters=fw,bias=fb,upstream=up,loss=fcl,
        parameter_order=['input','filters','bias'],theta=ft,gradient=fcg,**fcc)
    fd('Convolutional maxout38variables',lambda v:conv_fn(v)[0],ft,fcg)

    # 33: three time-shifted subnets share all lower weights.
    hx=np.arange(14,dtype=float).reshape(7,2)/13-.5
    hw=np.array([[.2,-.3],[.1,.4],[-.2,.5],[.3,.1],[-.4,.2],[.5,-.1]])
    hb=np.array([.04,-.02]);hu=np.linspace(-.3,.4,18).reshape(6,3);hc=np.array([.01,.03,-.04])
    ht=pack(hw,hb,hu,hc);hsh=[hw.shape,hb.shape,hu.shape,hc.shape]
    hstarts=[0,2,4];hpatch=np.stack([hx[s:s+3].ravel() for s in hstarts])
    def hierarchy_fn(th):
        w,b,u,c=unpack(th,hsh);hidden=sigmoid(hpatch@w+b);z=hidden.reshape(1,6)@u+c
        loss,p,dz=ce(z,np.array([1]));dh=(dz@u.T).reshape(3,2)
        dl=dh*hidden*(1-hidden)
        per=np.stack([np.outer(hpatch[i],dl[i]) for i in range(3)])
        gr=pack(per.sum(0),dl.sum(0),hidden.reshape(6,1)@dz,dz.sum(0))
        dx=np.zeros_like(hx)
        for i,s in enumerate(hstarts):dx[s:s+3]+=(dl[i]@w.T).reshape(3,2)
        return loss,gr,dict(patches=hpatch,hidden=hidden,logits=z,probabilities=p,
            hidden_gradient=dh,local_gradient=dl,per_branch_weight_gradient=per,
            input_gradient=dx)
    hl,hg,hcache=hierarchy_fn(ht)
    G['hierarchical_network']=dict(X=hx,W=hw,b=hb,upper=hu,upper_bias=hc,patch_starts=hstarts,
        local_centers=[1,3,5],relative_centers=[-2,0,2],target=1,loss=hl,theta=ht,gradient=hg,
        parameter_order=['W','b','upper','upper_bias'],**hcache,
        paper_local_frames=9,paper_centers=[-10,-5,0,5,10],paper_effective_frames=29)
    fd('Shared hierarchy35parameters',lambda v:hierarchy_fn(v)[0],ht,hg)

    # 34: oracle magnitude substitution isolates the role of noisy phase.
    rng=np.random.default_rng(20150605);noise=rng.normal(size=len(signal))
    noise*=np.linalg.norm(signal)/np.linalg.norm(noise);noisy=signal+noise
    _,ew,clean_spec=stft(signal,nfft,hop);_,_,noisy_spec=stft(noisy,nfft,hop)
    clean_log_power=np.log(np.maximum(abs(clean_spec)**2,1e-12))
    magnitude=np.exp(clean_log_power/2)
    oracle_mag_spec=magnitude*np.exp(1j*np.angle(noisy_spec))
    oracle_mag_wave=istft(oracle_mag_spec,ew,hop,len(signal))
    perfect=istft(clean_spec,ew,hop,len(signal))
    snr=lambda estimate:float(10*np.log10(np.sum(signal**2)/np.sum((estimate-signal)**2)))
    G['enhancement_phase']=dict(clean=signal,noise=noise,noisy=noisy,
        nfft=nfft,hop=hop,window=ew,clean_log_power=clean_log_power,
        recovered_magnitude=magnitude,noisy_phase=np.angle(noisy_spec),
        clean_magnitude_noisy_phase_waveform=oracle_mag_wave,
        clean_spectrum_reconstruction=perfect,input_snr_db=snr(noisy),
        oracle_magnitude_output_snr_db=snr(oracle_mag_wave),
        output_mse=float(np.mean((oracle_mag_wave-signal)**2)),
        experiment_type='Arithmetic diagnostic with known clean magnitude, not a trained denoiser.')
    check('Constructed input SNR0dB',G['enhancement_phase']['input_snr_db'],0.)
    check('Log-power to magnitude',magnitude,abs(clean_spec),1e-6)

    # 35: parallel recordings have unequal lengths; DTW supplies paired frames.
    vx=np.array([[0.,.2],[.2,.3],[.8,.7],[1.,.8],[1.2,.9]])
    vy=np.array([[.1,.25],[.3,.4],[.9,.8],[1.3,1.1]])
    dt=dtw(vx,vy);pairs=np.array(dt['path'])
    design=np.c_[vx[pairs[:,0]],np.ones(len(pairs))]
    target_y=vy[pairs[:,1]];fit,residual,rank,svs=np.linalg.lstsq(design,target_y,rcond=None)
    G['voice_dtw']=dict(source=vx,target=vy,**dt,paired_source_indices=pairs[:,0],
        paired_target_indices=pairs[:,1],design=design,paired_targets=target_y,
        regression_weights_and_bias=fit,predicted_targets=design@fit,
        matrix_rank=int(rank),squared_error=float(np.square(design@fit-target_y).sum()))

    # 36: project static/delta/delta2 predictions onto a consistent trajectory.
    T=4;D1=np.zeros((T,T))
    for t in range(T):
        D1[t,max(0,t-1)]-=.5;D1[t,min(T-1,t+1)]+=.5
    D2=D1@D1;M=np.concatenate([np.eye(T),D1,D2],axis=0)
    variances=np.r_[np.full(T,.04),np.full(T,.16),np.full(T,.25)]
    invvar=1/variances;target_y=np.array([1.,2.,1.5,2.5])
    pred=M@target_y+np.array([.3,-.4,.2,-.1,.2,.3,-.2,.1,.1,-.2,.15,-.05])
    normal=M.T@(invvar[:,None]*M);R=np.linalg.solve(normal,M.T*invvar)
    trajectory=R@pred;seq_error=float(np.square(trajectory-target_y).sum())
    seq_grad=2*R.T@(trajectory-target_y)
    frame_error=float(.5/T*np.square(pred-M@target_y).sum());frame_grad=(pred-M@target_y)/T
    G['voice_trajectory']=dict(target_static=target_y,delta=D1,delta2=D2,M=M,
        variances=variances,predicted_static_delta_delta2=pred,
        target_static_delta_delta2=M@target_y,normal_matrix=normal,R=R,
        generated_trajectory=trajectory,consistent_features=M@trajectory,
        frame_error=frame_error,frame_gradient=frame_grad,
        sequence_error=seq_error,sequence_gradient=seq_grad)
    check('Trajectory reproduces consistent target',R@(M@target_y),target_y)
    fd('Voice trajectory12predictions',
        lambda v:np.square(R@v-target_y).sum(),pred,seq_grad)

    # 37: availability measured from the center timestamp of the current frame.
    G['context_latency']=dict(timestamp_convention='middle of current analysis window',
        cases=[dict(name='MFCC25ms,±4frames',window_ms=25,hop_ms=10,right_frames=4,lookahead_ms=52.5),
               dict(name='9frame base at5centers',window_ms=25,hop_ms=10,right_frames=14,lookahead_ms=152.5),
               dict(name='Xu32ms,11frame splice',window_ms=32,hop_ms=16,right_frames=5,lookahead_ms=96)],
        bidirectional_case=dict(utterance_duration_seconds=2.4,first_frame_center_seconds=.0125,
                                additional_audio_to_receive_seconds=2.3875))

    # 38: historical tables are saved as values plus exact dataset conditions.
    G['historical_feature_tables']=dict(
        tuske=dict(source='speech2015-tuske2014',features=['MFCC','MFCC+PLP+GT','FFT','raw'],
            eval_50h_sigmoid=[25.2,24.2,26.8,35.0],eval_50h_relu=[23.8,21.7,24.7,28.5],
            eval_250h_sigmoid=[20.4,19.8,21.6,25.6],eval_250h_relu=[21.1,18.9,21.5,23.5],
            random_raw_relu=28.5,updated_gammatone=28.7,fixed_gammatone=31.1),
        toth=dict(source='speech2015-toth2014',measure='TIMIT core phone error rate',
            models=['hierarchical ReLU','hierarchical maxout','ReLU dropout','maxout dropout'],
            dev=[14.2,14.0,13.9,13.3],core=[17.6,17.0,16.7,16.5]),
        xu=dict(source='speech2015-xu2014-enhancement',measure='PESQ, higher is better',
            matched_mean={'noisy':2.16,'L-MMSE':2.46,'SNN':2.78,'DNN1':2.75,'DNN2':2.85,'DNN3':2.87,'DNN4':2.87},
            new_snr_7db={'L-MMSE':2.48,'DNN3':2.95},
            mandarin_10db={'L-MMSE':2.20,'DNN3':2.31},
            preference_DNN_percent={'AWGN':86.98,'Babble':80.21,'Car':61.86,'average':76.35}),
        bengio=dict(source='speech2015-bengio2014',measure='1900h experiment lattice-rescoring WER',
            beam11={'baseline':10.16,'word':11.2,'combined':10.07},
            beam15={'baseline':9.70,'word':11.1,'combined':9.59}))

    # 39: four tiny lexicon hypotheses share emissions but have separate paths.
    lq=np.array([[.35,.5,.15],[.15,.7,.15],[.5,.2,.3],[.2,.25,.55],[.15,.2,.65],[.5,.2,.3]])
    lprior=np.array([.3,.35,.35]);vocab=[[1,2],[1,1],[2,1],[2,2]];language=[.5,.15,.2,.15]
    lattice=[]
    for target,lmprob in zip(vocab,language):
        expanded=[0]
        for label in target:expanded.extend([label,0])
        S=len(expanded);trans=np.zeros((S,S))
        for sidx in range(S):
            nxt=[]
            if sidx+1<S:nxt.append(sidx+1)
            if sidx+2<S and expanded[sidx+2]!=0 and expanded[sidx+2]!=expanded[sidx]:nxt.append(sidx+2)
            if nxt:
                trans[sidx,sidx]=.6
                for j in nxt:trans[sidx,j]=.4/len(nxt)
            else:trans[sidx,sidx]=1.
        initial=np.zeros(S);initial[0]=initial[1]=.5
        emis=(lq/lprior)[:,expanded];res=hmm(initial,trans,emis)
        terminal=list(range(S-2,S));score=float(res['alpha'][-1,terminal].sum())
        allp=hmm_paths(initial,trans,emis)
        valid=[p for p in allp if p['path'][-1] in terminal and p['joint_probability']>0]
        check('Word lattice '+str(target),score,sum(z['joint_probability'] for z in valid))
        ctc=ctc_fb(lq,target)
        lattice.append(dict(target=target,language_probability=lmprob,expanded=expanded,
            initial=initial,transitions=trans,emissions=emis,alpha=res['alpha'],
            allowed_complete_path_count=len(valid),hmm_complete_score=score,
            hmm_language_score=score*lmprob,ctc_probability=ctc['probability'],
            ctc_language_score=ctc['probability']*lmprob,
            best_complete_path=max(valid,key=lambda z:z['joint_probability'])))
    hs=np.array([z['hmm_language_score'] for z in lattice]);cs=np.array([z['ctc_language_score'] for z in lattice])
    G['word_lattice']=dict(probabilities=lq,state_prior=lprior,hypotheses=lattice,
        hmm_normalized_scores=hs/hs.sum(),ctc_normalized_scores=cs/cs.sum(),
        hmm_best=vocab[int(hs.argmax())],ctc_best=vocab[int(cs.argmax())])

    # 40: two logical states share one emission mean; their derivatives add.
    mapping=np.array([0,1,0]);state_path=np.array([0,0,1,2]);emit_ids=mapping[state_path]
    ox=np.array([[.1,-.2],[.3,.0],[.8,.4],[.4,-.1]])
    means=np.array([[.2,-.1],[.7,.5]]);diff=means[emit_ids]-ox
    logical=np.stack([diff[state_path==s].sum(0)/len(ox) for s in range(3)])
    tied=np.zeros_like(means)
    for s in range(3):tied[mapping[s]]+=logical[s]
    tloss=float(.5*np.square(diff).sum()/len(ox))
    G['tied_emission_gradient']=dict(logical_to_emission=mapping,logical_path=state_path,
        emission_ids=emit_ids,observations=ox,shared_means=means,loss=tloss,
        logical_state_gradient=logical,shared_mean_gradient=tied,
        transition_nodes_retained=3,emission_parameter_sets=2)
    fd('Tied Gaussian means4parameters',
        lambda v:.5*np.square(v.reshape(2,2)[emit_ids]-ox).sum()/len(ox),means.ravel(),tied.ravel())

    assert len(G)==40
    report=dict(status='PASS',groups=len(G),group_names=list(G),
        checks=checks,failed=[x for x in checks if not x['passed']],
        finite_difference_coordinates=sum(x['values'] for x in checks if x.get('kind')=='five_point_finite_difference'),
        numeric_values_checked=sum(x['values'] for x in checks))
    return jsonable(G),jsonable(report)

if __name__=='__main__':
    groups,report=all_examples()
    (HERE/'results.json').write_text(json.dumps(groups,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    (HERE/'author_numerics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps({k:report[k] for k in ['status','groups','finite_difference_coordinates','numeric_values_checked','failed']},ensure_ascii=False))
    print(json.dumps({name:{k:v for k,v in obj.items() if k in ['loss','nll','likelihood','likelihood_after','best_label','hmm_best','ctc_best','oracle_magnitude_output_snr_db']} for name,obj in groups.items()},ensure_ascii=False))
