"""Self-supervised learning TA, 2020: explicit small mechanisms and saved SGD.

Recovery edition created directly in the Windows project, 2026-11-16.
The previous scratch experiment files are unavailable. Small examples with
recorded specifications are reconstructed; the two 332-parameter networks use
the NEW initialization below. Every scalar reported here is computed by this run.
"""
from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import argparse, json, itertools, math, platform
import numpy as np

DT=np.float64
BASE='20261116-thirtyeighth-self-supervised-ta-2020'
DEFAULT_OUT=Path('experiments/output/self-supervised-ta-2020')
PAIRS=np.array([1,0,3,2,5,4],dtype=np.int64)
PARAM_SHAPES=[(36,8),(8,),(8,4),(4,)]
PARAM_NAMES=['encoder.weight','encoder.bias','projection.weight','projection.bias']
SIZES=[int(np.prod(s)) for s in PARAM_SHAPES]
CUTS=np.cumsum([0]+SIZES)

def softmax(x,axis=-1):
    a=np.asarray(x,dtype=DT)
    ex=np.exp(a-np.max(a,axis=axis,keepdims=True))
    return ex/np.sum(ex,axis=axis,keepdims=True)

def cross_entropy(logits,labels):
    a=np.asarray(logits,dtype=DT)
    p=softmax(a)
    lse=np.max(a,axis=1)+np.log(np.exp(a-np.max(a,axis=1,keepdims=True)).sum(axis=1))
    losses=lse-a[np.arange(len(a)),labels]
    g=p.copy(); g[np.arange(len(a)),labels]-=1
    return losses,p,g/len(a)

def dump_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def save_group(out,name,arrays,summary):
    path=out/(name+'.npz')
    np.savez_compressed(path,**{k:np.asarray(v) for k,v in arrays.items()})
    return {'file':path.as_posix(),'arrays':len(arrays),
            'values':sum(np.asarray(v).size for v in arrays.values()),'summary':summary}

def mechanism_mlm(out,seed):
    rng=np.random.default_rng(seed+100)
    original=rng.integers(0,6,200,dtype=np.int64)
    selected=rng.choice(200,30,replace=False)
    mask=selected[:24]; random_positions=selected[24:27]; unchanged=selected[27:]
    sampled=original[random_positions].copy()
    sampled[1]=(sampled[1]+1)%6;sampled[2]=(sampled[2]+2)%6
    corrupted=original.copy();corrupted[mask]=6;corrupted[random_positions]=sampled
    logits=rng.normal(0,.7,(200,6))
    losses,p,grad_selected=cross_entropy(logits[selected],original[selected])
    grad=np.zeros_like(logits);grad[selected]=grad_selected
    per_token=-np.log(softmax(logits)[np.arange(200),original])
    return save_group(out,'mlm',dict(original=original,corrupted=corrupted,
        selected=selected,mask_positions=mask,random_positions=random_positions,
        unchanged_positions=unchanged,random_samples=sampled,logits=logits,
        all_token_losses=per_token,selected_losses=losses,gradient=grad,
        selected_probabilities=p),
        {'sequence_length':200,'vocabulary_size':6,'mask_token_id':6,
         'prediction_positions':30,'mask_replacements':24,'random_replacements':3,
         'unchanged_branch':3,'random_collision_count':int(np.sum(sampled==original[random_positions])),
         'actually_changed_tokens':int(np.sum(corrupted!=original)),
         'loss_reduction':'mean over the 30 selected positions',
         'loss':float(losses.mean()),'loss_sum':float(losses.sum()),
         'gradient_outside_selected_max':float(np.abs(np.delete(grad,selected,axis=0)).max())})

def mechanism_xlnet(out):
    order=np.array([2,4,3,1],dtype=np.int64)
    ranks=np.argsort(order-1)
    query=(ranks[None,:]<ranks[:,None])
    content=(ranks[None,:]<=ranks[:,None])
    partial=np.array([2,0],dtype=np.int64)
    logits=np.array([[.1,.2,-.3,.8,.3,-.1],[-.4,.6,.2,.1,-.2,.0],
                    [.2,-.6,.9,.1,.3,-.2],[.1,.4,.2,-.2,.6,-.4]],dtype=DT)
    targets=np.array([3,1,2,4])
    losses,p,g=cross_entropy(logits[partial],targets[partial])
    full_g=np.zeros_like(logits);full_g[partial]=g
    return save_group(out,'xlnet',dict(order_one_based=order,ranks_zero_based=ranks,
        query_mask=query,content_mask=content,partial_targets_zero_based=partial,
        logits=logits,target_token_ids=targets,selected_losses=losses,
        selected_probabilities=p,gradient=full_g),
        {'original_positions_preserved':True,'order':order.tolist(),
         'query_allowed':'rank(source) < rank(target)',
         'content_allowed':'rank(source) <= rank(target)',
         'partial_prediction_original_positions_one_based':(partial+1).tolist(),
         'loss_reduction':'mean over the two selected targets','loss':float(losses.mean())})

def mechanism_electra(out):
    vocab=['the','cat','sat','on','mat','car']
    original=np.array([0,1,2,3,4]);selected=np.array([0,4]);samples=np.array([0,5])
    corrupted=original.copy();corrupted[selected]=samples
    real=(corrupted==original).astype(DT)
    glogits=np.array([[2,0,-1,-.4,.7,-.2],[.3,-.2,.1,0,1,1.6]],dtype=DT)
    gloss,gp,gg=cross_entropy(glogits,original[selected])
    dlogits=np.array([1.2,1.5,.8,.9,-.7],dtype=DT)
    dp=1/(1+np.exp(-dlogits))
    dloss=np.logaddexp(0,dlogits)-real*dlogits
    dg=(dp-real)/len(real)
    lam=50.
    return save_group(out,'electra',dict(original=original,selected=selected,
        generator_samples=samples,corrupted=corrupted,real_targets=real,
        generator_logits=glogits,generator_probabilities=gp,
        generator_losses=gloss,generator_mean_gradient=gg,
        discriminator_logits=dlogits,discriminator_probabilities=dp,
        discriminator_losses=dloss,discriminator_mean_gradient=dg),
        {'vocabulary':vocab,'original_text':'the cat sat on mat',
         'corrupted_text':'the cat sat on car','real_targets':real.tolist(),
         'generator_mean_loss':float(gloss.mean()),'generator_sum_loss':float(gloss.sum()),
         'discriminator_mean_loss':float(dloss.mean()),'discriminator_sum_loss':float(dloss.sum()),
         'lambda':lam,'combined_sum_objective':float(gloss.sum()+lam*dloss.sum()),
         'generator_scope':'two selected positions','discriminator_scope':'all five positions',
         'changed_positions_zero_based':[4],
         'selected_but_original_sample_zero_based':[0]})

def mechanism_bart(out):
    words=['the','cat','sat','on','the','mat','.','it','slept','.']
    # IDs 0..9 identify source positions even when the written tokens repeat.
    original=np.arange(10,dtype=np.int64); MASK=-1;BOS=-2;EOS=-3
    masked=original.copy();masked[[2,5]]=MASK
    deleted=np.delete(original,[2,5])
    infilled=np.r_[original[:2],MASK,original[5:]]
    permuted=np.r_[original[7:],original[:7]]
    rotated=np.r_[original[3:],original[:3]]
    decoder_input=np.r_[BOS,original]
    decoder_target=np.r_[original,EOS]
    return save_group(out,'bart',dict(original=original,masked=masked,deleted=deleted,
        infilled=infilled,sentence_permuted=permuted,rotated=rotated,
        decoder_input=decoder_input,decoder_target=decoder_target,
        decoder_causal_mask=np.tril(np.ones((11,11),dtype=bool))),
        {'source_tokens':words,'special_ids':{'MASK':MASK,'BOS':BOS,'EOS':EOS},
         'corrupted_lengths':{'mask':len(masked),'delete':len(deleted),'infill':len(infilled),
                              'sentence_permutation':len(permuted),'rotation':len(rotated)},
         'decoder_predictions':11,
         'infill_span_zero_based':[2,3,4],
         'training_target':'original ten tokens followed by EOS'})

def mechanism_color(out):
    centers=np.array([[-40,20],[0,0],[40,20]],dtype=DT)
    p=np.array([.2,.3,.5]);temps=np.array([1.,.38,.1])
    annealed=np.stack([softmax(np.log(p)/t) for t in temps])
    means=annealed@centers
    prior=np.array([.8,.15,.05]);lam=.5
    mixed=(1-lam)*prior+lam/3
    inverse=1/mixed;weights=inverse/(prior@inverse)
    target=np.array([.1,.2,.7]);qstar=int(target.argmax())
    ce=-float(target@np.log(p));pixel_weight=float(weights[qstar])
    gradient=p-target;weighted_gradient=pixel_weight*gradient
    return save_group(out,'colorization',dict(centers=centers,probabilities=p,
        temperatures=temps,annealed_probabilities=annealed,annealed_ab=means,
        prior=prior,mixed_prior=mixed,inverse_mixture=inverse,class_weights=weights,
        soft_target=target,logit_gradient=gradient,weighted_logit_gradient=weighted_gradient),
        {'lambda':lam,'prior_weighted_mean':float(prior@weights),
         'target_mode_zero_based':qstar,'pixel_weight':pixel_weight,
         'unweighted_cross_entropy':ce,'weighted_cross_entropy':pixel_weight*ce,
         'class_rebalancing':'one pixel weight selected by argmax of its soft target',
         'annealed_ab':means.tolist()})

def mechanism_reconstruction(out):
    target=np.arange(1,17,dtype=DT).reshape(4,4)/16
    mask=np.zeros((4,4),dtype=bool);mask[1:3,1:3]=True
    corrupted=target.copy();corrupted[mask]=0
    prediction=target+.25;errors=np.array([.1,-.2,.3,-.4])
    prediction[mask]=target[mask]+errors
    gradient=np.zeros_like(target);gradient[mask]=2*errors/4
    return save_group(out,'reconstruction',dict(target=target,masked_input=corrupted,
        prediction=prediction,missing_mask=mask,missing_errors=errors,gradient=gradient),
        {'loss_scope':'mean squared error over four missing pixels',
         'loss':float(np.mean(errors**2)),'outside_error':.25,
         'outside_gradient_max':float(np.abs(gradient[~mask]).max())})

def hamming(p):
    return np.sum(p[:,None,:]!=p[None,:,:],axis=2)

def mechanism_jigsaw(out,seed):
    rng=np.random.default_rng(seed+200)
    offsets=rng.integers(0,12,size=(3,3,2))
    hg=11+offsets[:,1:,1]-offsets[:,:-1,1]
    vg=11+offsets[1:,:,0]-offsets[:-1,:,0]
    gaps=np.r_[hg.ravel(),vg.ravel()]
    all_gaps=np.array([11+r-l for l in range(12) for r in range(12)])
    values,counts=np.unique(all_gaps,return_counts=True)
    perms=np.stack([np.arange(9)]+[rng.permutation(9) for _ in range(3)])
    # Three-permutation examples, extended by five identical tail positions.
    a=np.array([[0,1,2,3,4,5,6,7,8],
                [1,0,3,2,4,5,6,7,8],
                [2,0,3,1,4,5,6,7,8]])
    b=np.array([[0,1,2,3,4,5,6,7,8],
                [1,2,0,3,4,5,6,7,8],
                [2,0,1,3,4,5,6,7,8]])
    ha=hamming(a);hb=hamming(b);idx=np.triu_indices(3,1)
    return save_group(out,'jigsaw',dict(offsets_yx=offsets,horizontal_gaps=hg,
        vertical_gaps=vg,gaps=gaps,all_offset_pair_gaps=all_gaps,
        gap_values=values,gap_counts=counts,toy_permutations=perms,
        toy_hamming=hamming(perms),comparison_A=a,comparison_B=b,
        comparison_A_hamming=ha,comparison_B_hamming=hb),
        {'image_side':225,'cell_side':75,'crop_side':64,
         'offset_min':0,'offset_max':11,'gap_formula':'11 + next_offset - previous_offset',
         'exact_expected_gap':float(all_gaps.mean()),'possible_gap_range':[int(values[0]),int(values[-1])],
         'saved_twelve_gap_mean':float(gaps.mean()),'saved_gap_range':[int(gaps.min()),int(gaps.max())],
         'A_pair_distances':ha[idx].tolist(),'A_sum':int(ha[idx].sum()),'A_min':int(ha[idx].min()),
         'B_pair_distances':hb[idx].tolist(),'B_sum':int(hb[idx].sum()),'B_min':int(hb[idx].min())})

def mechanism_cpc(out):
    c=np.array([1,.5,-.2],dtype=DT)
    w=np.array([[.8,-.4,.6],[-.2,.9,.5]],dtype=DT)
    z=np.array([[1,0],[.6,.8],[-1,.2],[.1,-.8]],dtype=DT)
    pos=1;q=w@c;scores=z@q;p=softmax(scores)
    ds=p.copy();ds[pos]-=1;dq=z.T@ds
    dw=np.outer(dq,c);dc=w.T@dq;dz=np.outer(ds,q)
    fd=np.empty_like(w);step=1e-6
    def loss(ww):
        pp=softmax(z@(ww@c))
        return -np.log(pp[pos])
    for ij in np.ndindex(w.shape):
        wp=w.copy();wm=w.copy();wp[ij]+=step;wm[ij]-=step
        fd[ij]=(loss(wp)-loss(wm))/(2*step)
    pc=np.array([.4,.6]);cond=np.array([[.7,.2,.1],[.1,.3,.6]])
    pz=pc@cond;ratio=cond/pz
    mi=float(np.sum(pc[:,None]*cond*np.log(ratio)))
    arrays=dict(context=c,predictor=w,candidates=z,prediction=q,scores=scores,
        probabilities=p,score_gradient=ds,context_gradient=dc,predictor_gradient=dw,
        candidate_gradient=dz,predictor_finite_difference=fd,
        p_context=pc,p_z_given_context=cond,p_z=pz,density_ratios=ratio)
    bounds=[]
    for n in [2,3,4,6]:
        events=[];probs=[];losses=[]
        for cc in range(2):
            for zz in itertools.product(range(3),repeat=n):
                prob=float(pc[cc]*cond[cc,zz[0]]*np.prod(pz[np.array(zz[1:])]))
                ell=-math.log(ratio[cc,zz[0]]/sum(ratio[cc,k] for k in zz))
                events.append((cc,)+zz);probs.append(prob);losses.append(ell)
        probs=np.array(probs);losses=np.array(losses)
        expected=float(probs@losses);bound=math.log(n)-expected
        arrays[f'N{n}_events']=np.array(events,dtype=np.int64)
        arrays[f'N{n}_probabilities']=probs;arrays[f'N{n}_losses']=losses
        bounds.append({'N':n,'probability_sum':float(probs.sum()),
                       'expected_InfoNCE':expected,'log_N_minus_loss':bound,'mutual_information':mi})
    return save_group(out,'cpc',arrays,{'positive_index':pos,'loss':float(-np.log(p[pos])),
        'prediction':q.tolist(),'FD_step':step,'FD_max_error':float(np.max(np.abs(fd-dw))),
        'finite_distribution':'positive sampled from conditional; negatives independently from marginal',
        'exact_MI':mi,'exact_expectations':bounds})

def ntxent(raw,tau=.5,pairs=PAIRS):
    raw=np.asarray(raw,dtype=DT)
    norms=np.linalg.norm(raw,axis=1,keepdims=True)
    unit=raw/norms
    similarities=unit@unit.T
    scores=similarities/tau
    np.fill_diagonal(scores,-np.inf)
    maximum=np.max(scores,axis=1,keepdims=True)
    ex=np.exp(scores-maximum);den=ex.sum(axis=1,keepdims=True)
    probs=ex/den
    lse=maximum[:,0]+np.log(den[:,0])
    per_anchor=lse-scores[np.arange(len(raw)),pairs]
    ds=probs.copy();ds[np.arange(len(raw)),pairs]-=1;ds/=len(raw)
    du=(ds+ds.T)@unit/tau
    dz=(du-unit*np.sum(unit*du,axis=1,keepdims=True))/norms
    return float(np.mean(per_anchor)),dz,dict(norms=norms[:,0],unit=unit,
        similarities=similarities,probabilities=probs,per_anchor_loss=per_anchor,
        positive_probabilities=probs[np.arange(len(raw)),pairs],unit_gradient=du,
        score_gradient=ds)

def mechanism_simclr(out):
    raw=np.array([[1,.1,.2],[.8,.2,.1],[-.4,1,.2],[-.2,.9,.4],[-.6,-.7,.1],[-.8,-.6,.3]],dtype=DT)
    loss,g,cache=ntxent(raw)
    fd=np.empty_like(raw);step=1e-6
    for ij in np.ndindex(raw.shape):
        a=raw.copy();b=raw.copy();a[ij]+=step;b[ij]-=step
        fd[ij]=(ntxent(a)[0]-ntxent(b)[0])/(2*step)
    temps=np.array([.05,.1,.2,.5,1.,2.])
    temp_loss=np.array([ntxent(raw,float(t))[0] for t in temps])
    temp_grad=np.array([np.linalg.norm(ntxent(raw,float(t))[1]) for t in temps])
    scales=np.array([.5,2,3,.8,1.4,.7])
    scaled=raw*scales[:,None]
    sl,sg,sc=ntxent(scaled)
    angles=np.repeat(np.array([0,2*np.pi/3,4*np.pi/3]),2)
    ideal=np.c_[np.cos(angles),np.sin(angles)]
    il,ig,ic=ntxent(ideal)
    arrays=dict(raw=raw,pairs=PAIRS,raw_gradient=g,finite_difference=fd,
        temperatures=temps,temperature_losses=temp_loss,temperature_gradient_norms=temp_grad,
        scales=scales,scaled_raw=scaled,scaled_gradient=sg,scaled_unit=sc['unit'],
        ideal_units=ideal,ideal_probabilities=ic['probabilities'],
        ideal_gradient=ig,**cache)
    return save_group(out,'simclr',arrays,{'temperature':.5,'loss':loss,
        'FD_step':step,'FD_max_error':float(np.max(np.abs(fd-g))),
        'scaled_loss':sl,'loss_scale_difference':float(sl-loss),
        'gradient_scaling_max_error':float(np.max(np.abs(sg*scales[:,None]-g))),
        'ideal_120_degree_loss':il,'ideal_analytic_loss':float(np.log1p(4*np.exp(-3))),
        'ideal_is':'an attainable configuration, no optimality claim'})

def unpack(theta):
    return [theta[CUTS[i]:CUTS[i+1]].reshape(PARAM_SHAPES[i]) for i in range(4)]

def pack(parts):
    return np.concatenate([p.ravel() for p in parts])

def network(theta,x):
    w1,b1,w2,b2=unpack(theta)
    pre=x@w1+b1;hidden=np.tanh(pre);raw=hidden@w2+b2
    loss,dz,cache=ntxent(raw,.5)
    gw2=hidden.T@dz;gb2=dz.sum(axis=0)
    dh=dz@w2.T;dpre=dh*(1-hidden**2)
    gw1=x.T@dpre;gb1=dpre.sum(axis=0)
    gradient=pack([gw1,gb1,gw2,gb2])
    return loss,gradient,{'preactivation':pre,'hidden':hidden,'raw':raw,**cache}

def toy_data(seed):
    rng=np.random.default_rng(seed+300)
    bases=np.zeros((3,6,6),dtype=DT)
    bases[0,:,2:4]=1;bases[1,2:4,:]=1
    np.fill_diagonal(bases[2],1)
    view=[]
    for b in bases:
        view.append(np.clip(.85*b+.04+rng.normal(0,.035,(6,6)),0,1))
        view.append(np.clip(.95*b+.01+rng.normal(0,.035,(6,6)),0,1))
    images=np.array(view)
    rotations=np.stack([np.rot90(bases[2],k) for k in range(4)])
    return bases,images,rotations

def train_toy(out,seed,mode,initial,x,images,steps=300,learning_rate=.08):
    theta=initial.copy();weights=[];gradients=[];losses=[];hidden=[];raws=[];units=[];sims=[];positive=[];norms=[]
    for k in range(steps+1):
        loss,gradient,cache=network(theta,x)
        weights.append(theta.copy());gradients.append(gradient);losses.append(loss)
        hidden.append(cache['hidden']);raws.append(cache['raw']);units.append(cache['unit'])
        sims.append(cache['similarities']);positive.append(cache['positive_probabilities']);norms.append(cache['norms'])
        if k<steps:theta=theta-learning_rate*gradient
    weights=np.array(weights);gradients=np.array(gradients);losses=np.array(losses)
    raw0=np.array(raws[0]);unit0=np.array(units[0])
    deviation=np.array([np.max(np.abs(u-u[0])) for u in units])
    ids=np.flatnonzero(deviation>1e-6)
    loss_departures=np.flatnonzero(np.abs(losses-losses[0])>1e-6)
    first_fd=np.zeros(3);coords=np.array([0,290,331])
    step=1e-6
    for j,idx in enumerate(coords):
        a=weights[0].copy();b=weights[0].copy();a[idx]+=step;b[idx]-=step
        first_fd[j]=(network(a,x)[0]-network(b,x)[0])/(2*step)
    info={'seed':seed,'mode':mode,'parameters':int(len(theta)),'updates':steps,
        'saved_states':steps+1,'learning_rate':learning_rate,'temperature':.5,
        'loss_initial':float(losses[0]),'loss_final':float(losses[-1]),
        'gradient_norm_initial':float(np.linalg.norm(gradients[0])),
        'gradient_norm_final':float(np.linalg.norm(gradients[-1])),
        'initial_raw_max_difference':float(np.max(np.abs(raw0-raw0[0]))),
        'initial_unit_max_difference':float(np.max(np.abs(unit0-unit0[0]))),
        'first_representation_deviation_over_1e6':None if len(ids)==0 else int(ids[0]),
        'first_loss_change_over_1e6':None if len(loss_departures)==0 else int(loss_departures[0]),
        'loss_increases':int(np.sum(np.diff(losses)>0)),
        'first_FD_max_error':float(np.max(np.abs(first_fd-gradients[0,coords]))),
        'first_12_losses':losses[:12].tolist(),
        'initialization':'shared fixed W2,b2; random uses Gaussian W1; collapsed sets W1 exactly zero',
        'recovery_edition':True,'gradient_treatment':'float64 analytic gradient as evaluated; no threshold or clipping',
        'parameter_shapes':{n:list(s) for n,s in zip(PARAM_NAMES,PARAM_SHAPES)}}
    return save_group(out,'toy-'+mode,dict(inputs=x,images=images,pairs=PAIRS,
        initial=initial,weights=weights,gradients=gradients,losses=losses,
        hidden=np.array(hidden),raw=np.array(raws),unit=np.array(units),
        similarities=np.array(sims),positive_probabilities=np.array(positive),
        raw_norms=np.array(norms),representation_deviation=deviation,
        learning_rates=np.full(steps,learning_rate),FD_coordinates=coords,
        first_FD=first_fd,FD_step=np.array(step)),info)

def run(seed,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    groups={}
    groups['mlm']=mechanism_mlm(out,seed)
    groups['xlnet']=mechanism_xlnet(out)
    groups['electra']=mechanism_electra(out)
    groups['bart']=mechanism_bart(out)
    groups['colorization']=mechanism_color(out)
    groups['reconstruction']=mechanism_reconstruction(out)
    groups['jigsaw']=mechanism_jigsaw(out,seed)
    groups['cpc']=mechanism_cpc(out)
    groups['simclr']=mechanism_simclr(out)
    bases,images,rotations=toy_data(seed);x=images.reshape(6,36)
    rng=np.random.default_rng(seed)
    w1=rng.normal(0,.15,(36,8));b1=np.zeros(8)
    w2=rng.normal(0,.2,(8,4));b2=np.array([.01,.02,.03,.04])
    random_initial=pack([w1,b1,w2,b2])
    collapsed_initial=pack([np.zeros_like(w1),b1.copy(),w2.copy(),b2.copy()])
    groups['toy-data']=save_group(out,'toy-data',dict(base_images=bases,views=images,
        inputs=x,original_ids=np.repeat(np.arange(3),2),pairs=PAIRS,
        rotation_examples=rotations,random_initial=random_initial,
        collapsed_initial=collapsed_initial),
        {'seed':seed,'view_seed':seed+300,'image_shape':[6,6],'views':6,
         'base_patterns':['vertical stripe','horizontal stripe','diagonal'],
         'rotations_degrees':[0,90,180,270],
         'new_recovery_initialization':True,
         'initialization_rng':'numpy.default_rng(seed), W1 normal(0,.15), W2 normal(0,.2); biases b1=0,b2=[.01,.02,.03,.04]'})
    for mode,initial in [('random',random_initial),('collapsed',collapsed_initial)]:
        groups['toy-'+mode]=train_toy(out,seed,mode,initial,x,images)
    summary={'base':BASE,'lesson_id':'self-supervised-ta-2020',
        'edition':'windows-recovery-20261116','seed':seed,
        'recovery':'New actual run; previous transient scratch files unavailable. Small example specifications recovered from recorded notes. New network initialization is explicitly recorded.',
        'python':platform.python_version(),'numpy':np.__version__,'dtype':'float64',
        'groups':groups,'npz_files':len(groups),'arrays':sum(g['arrays'] for g in groups.values()),
        'values':sum(g['values'] for g in groups.values()),
        'toy_models':2,'parameters_per_toy':332,'training_updates':600,'saved_toy_states':602,
        'author':'/root/resume_transfer_peer_rl18','independent_peer_status':'pending'}
    dump_json(out/'results.json',summary)
    print(json.dumps({'out':out.as_posix(),'seed':seed,'files':len(groups),
        'arrays':summary['arrays'],'values':summary['values'],
        'toy_random':groups['toy-random']['summary'],
        'toy_collapsed':groups['toy-collapsed']['summary']},ensure_ascii=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,default=38)
    parser.add_argument('--out',type=Path,default=DEFAULT_OUT)
    args=parser.parse_args()
    run(args.seed,args.out)
