"""Small, explicit teaching calculations for Yu Tsao's 2018 GAN speech lecture."""
from pathlib import Path
import argparse,json,math
import numpy as np

def ar(x): return np.asarray(x,dtype=float)
def sig(x): return 1/(1+np.exp(-ar(x)))
def sm(x):
    x=ar(x);z=np.exp(x-x.max(axis=-1,keepdims=True));return z/z.sum(axis=-1,keepdims=True)
def bce_logits(logits,target): return np.logaddexp(0,logits)-ar(target)*logits
def ce(probs,labels): return -np.log(probs[np.arange(len(labels)),np.asarray(labels,dtype=int)])
def onehot(labels,k): return np.eye(k)[np.asarray(labels,dtype=int)]
def clean(x):
    if isinstance(x,np.ndarray): return clean(x.tolist())
    if isinstance(x,(np.floating,np.integer)): return x.item()
    if isinstance(x,complex): return {'real':x.real,'imag':x.imag}
    if isinstance(x,dict): return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    return x

def S01(a):
    """Conditional linear-score LSGAN; D step followed by G step."""
    noisy,real,z=map(ar,[a['noisy'],a['clean'],a['z']]);n=len(z)
    g,d=ar(a['g']),ar(a['d']);lam=a['lambda_l1'];lr=a['lr']
    X=np.column_stack([noisy,np.ones(n),z]);fake=X@g
    xr=np.column_stack([real,noisy,np.ones(n)]);xf=np.column_stack([fake,noisy,np.ones(n)])
    dr,df=xr@d,xf@d
    ld=.5*np.mean((dr-1)**2)+.5*np.mean(df**2)
    gd=xr.T@(dr-1)/n+xf.T@df/n;newd=d-lr*gd
    df2=xf@newd
    adv=.5*np.mean((df2-1)**2);l1=np.mean(abs(fake-real))
    grad_fake=((df2-1)*newd[0]+lam*np.sign(fake-real))/n
    gg=X.T@grad_fake;newg=g-lr*gg;fake2=X@newg
    return clean({'generator_design':X,'real_discriminator_design':xr,'fake_discriminator_design':xf,
      'fake_before':fake,'d_real_before':dr,'d_fake_before':df,'d_loss_before':ld,
      'd_gradient':gd,'d_after':newd,'d_fake_after_d_step':df2,
      'g_adversarial_before':adv,'g_l1_before':l1,'g_total_before':adv+lam*l1,
      'gradient_per_fake_sample':grad_fake,'g_gradient':gg,'g_after':newg,
      'fake_after':fake2,'g_total_after':.5*np.mean((np.column_stack([fake2,noisy,np.ones(n)])@newd-1)**2)+lam*np.mean(abs(fake2-real))})

def S02(a):
    """Exact small STFT and overlap-add, retaining or replacing phase."""
    x,nz=ar(a['clean']),ar(a['noise']);y=x+nz;N=a['n_fft'];hop=a['hop']
    w=np.hamming(N);starts=list(range(0,len(x)-N+1,hop))
    X=np.array([np.fft.fft(x[s:s+N]*w)for s in starts])
    Y=np.array([np.fft.fft(y[s:s+N]*w)for s in starts])
    Z=np.abs(X)*np.exp(1j*np.angle(Y))
    Z0=np.abs(X).astype(complex)
    def ola(spec):
        frames=np.fft.ifft(spec).real;out=np.zeros(len(x));den=np.zeros(len(x));contrib=[]
        for start,frame in zip(starts,frames):
            v=np.zeros(len(x));v[start:start+N]=frame*w;out+=v
            den[start:start+N]+=w*w;contrib.append(v)
        return out/den,den,frames,contrib
    recovered,den,frames,contrib=ola(X)
    enhanced,_,eframes,econtrib=ola(Z);zerophase,_,_,_=ola(Z0)
    return clean({'noisy':y,'window':w,'frame_starts':starts,'clean_stft':X,'noisy_stft':Y,
      'clean_magnitude':abs(X),'noisy_phase':np.angle(Y),'enhanced_stft':Z,
      'inverse_clean_frames':frames,'inverse_enhanced_frames':eframes,
      'clean_overlap_contributions':contrib,'enhanced_overlap_contributions':econtrib,
      'overlap_denominator':den,'recovered_clean':recovered,'enhanced':enhanced,'zero_phase_output':zerophase,
      'mse_noisy':np.mean((y-x)**2),'mse_clean_magnitude_noisy_phase':np.mean((enhanced-x)**2),
      'mse_clean_magnitude_zero_phase':np.mean((zerophase-x)**2),
      'max_clean_reconstruction_error':np.max(abs(recovered-x))})

def S03(a):
    """Two discriminator branches for a soft mask; saturating GAN G objective."""
    y,theta=ar(a['mixture']),ar(a['mask_logits']);n=len(y)
    sreal,nreal=ar(a['speech_reference']),ar(a['noise_reference'])
    ds,dn=ar(a['speech_d']),ar(a['noise_d']);lr=a['lr']
    m=sig(theta);speech=m*y;noise=(1-m)*y
    def dstep(real,fake,p):
        rr=np.column_stack([real,np.ones(len(real))]);ff=np.column_stack([fake,np.ones(len(fake))])
        pr,pf=sig(rr@p),sig(ff@p)
        grad=rr.T@(pr-1)/len(real)+ff.T@pf/len(fake)
        return {'real_scores':pr,'fake_scores':pf,'loss':np.mean(bce_logits(rr@p,1))+np.mean(bce_logits(ff@p,0)),'gradient':grad,'after':p-lr*grad}
    sd=dstep(sreal,speech,ds);nd=dstep(nreal,noise,dn)
    ds2,dn2=sd['after'],nd['after'];ps=sig(ds2[0]*speech+ds2[1]);pn=sig(dn2[0]*noise+dn2[1])
    loss=np.mean(-np.logaddexp(0,ds2[0]*speech+ds2[1])-np.logaddexp(0,dn2[0]*noise+dn2[1]))
    gmask=(-ps*ds2[0]*y+pn*dn2[0]*y)/n;gtheta=gmask*m*(1-m)
    t2=theta-lr*gtheta;m2=sig(t2)
    return clean({'mask':m,'speech_estimate':speech,'noise_estimate':noise,
      'speech_d_step':sd,'noise_d_step':nd,'speech_probability_after_d':ps,'noise_probability_after_d':pn,
      'g_saturating_loss':loss,'gradient_wrt_mask':gmask,'gradient_wrt_logits':gtheta,
      'logits_after':t2,'mask_after':m2,'speech_after':m2*y,'noise_after':(1-m2)*y})

def S04(a):
    """Real-valued one-frequency MVDR with exact covariance terms."""
    Y,m=ar(a['frames']),ar(a['noise_mask']);outer=np.einsum('ti,tj->tij',Y,Y)
    Rn=(outer*m[:,None,None]).sum(axis=0)/m.sum();Rm=outer.mean(axis=0);Rs=Rm-Rn
    ev,U=np.linalg.eigh(Rs);h=U[:,-1]/U[0,-1]
    invnh=np.linalg.solve(Rn,h);invmh=np.linalg.solve(Rm,h)
    wn=invnh/(h@invnh);wm=invmh/(h@invmh);rho=Rs[0,0]
    factor=1/(1+rho*(h@invnh))
    tangent=np.array([-h[1],h[0]])
    feasible=[]
    for c in a['feasible_offsets']:
        w=wn+c*tangent
        feasible.append({'offset':c,'weights':w,'response':w@h,'noise_variance':w@Rn@w})
    return clean({'frame_outer_products':outer,'weighted_noise_outer_products':outer*m[:,None,None],
      'noise_mask_mass':m.sum(),'R_noise':Rn,'R_mixture':Rm,'R_signal':Rs,
      'signal_eigenvalues':ev,'steering_vector':h,'inverse_noise_times_h':invnh,'inverse_mix_times_h':invmh,
      'rho':rho,'sherman_morrison_factor':factor,'sherman_morrison_prediction':factor*invnh,
      'weights_noise':wn,'weights_mixture':wm,'response_noise':wn@h,'response_mixture':wm@h,
      'enhanced_frames':Y@wn,'output_noise_variance':wn@Rn@wn,'feasible_weight_comparison':feasible})

def S05(a):
    """Two affine cycle maps and frozen linear Wasserstein critics."""
    s,t=ar(a['source']),ar(a['target']);p=ar(a['maps']);aa,b,c,d=p
    kt,bt=a['target_critic'];ks,bs=a['source_critic'];lam=a['cycle_weight'];lr=a['lr']
    st=aa*s+b;ts=c*t+d;ss=c*st+d;tt=aa*ts+b
    rs,rt=ss-s,tt-t
    cyc_s=np.mean(abs(rs));cyc_t=np.mean(abs(rt))
    grad_cyc=np.array([np.mean(np.sign(rs)*c*s)+np.mean(np.sign(rt)*ts),
        np.mean(np.sign(rs)*c)+np.mean(np.sign(rt)),
        np.mean(np.sign(rs)*st)+np.mean(np.sign(rt)*aa*t),
        np.mean(np.sign(rs))+np.mean(np.sign(rt)*aa)])
    grad_adv=np.array([-kt*np.mean(s),-kt,-ks*np.mean(t),-ks])
    adv=-np.mean(kt*st+bt)-np.mean(ks*ts+bs)
    grad=grad_adv+lam*grad_cyc;new=p-lr*grad
    na,nb,nc,nd=new
    mst,mut, mts,mus=a['residual_scales']
    permutation=np.asarray(a['semantic_permutation'],int)
    return clean({'source_to_target':st,'target_to_source':ts,'source_roundtrip':ss,'target_roundtrip':tt,
      'source_residual':rs,'target_residual':rt,'source_cycle_loss':cyc_s,'target_cycle_loss':cyc_t,
      'adversarial_generator_loss':adv,'total_generator_loss':adv+lam*(cyc_s+cyc_t),
      'cycle_gradient':grad_cyc,'adversarial_gradient':grad_adv,'total_gradient':grad,'maps_after':new,
      'source_roundtrip_after':nc*(na*s+nb)+nd,'target_roundtrip_after':na*(nc*t+nd)+nb,
      'source_residual_network_output':(st-mut*s)/mst,'target_residual_network_output':(ts-mus*t)/mts,
      'critic_target_real_mean':np.mean(kt*t+bt),'critic_target_fake_mean':np.mean(kt*st+bt),
      'critic_source_real_mean':np.mean(ks*s+bs),'critic_source_fake_mean':np.mean(ks*ts+bs),
      'semantic_forward_indices':permutation,'semantic_inverse_indices':np.argsort(permutation),
      'semantic_roundtrip_indices':np.argsort(permutation)[permutation]})

def S06(a):
    """Conditional averaging, temporal GV/modulation and four overlapping bands."""
    targets=ar(a['target_sequences']);prob=ar(a['target_probabilities']);mean=prob@targets
    candidates=[mean,*targets]
    rows=[]
    for i,v in enumerate(candidates):
        errors=np.mean((targets-v)**2,axis=1);f=np.fft.fft(v)
        rows.append({'candidate':i,'sequence':v,'mse_to_each_target':errors,'expected_mse':prob@errors,
          'temporal_mean':v.mean(),'global_variance':v.var(),'modulation_dft':f,'modulation_amplitude':abs(f),
          'modulation_power':abs(f)**2})
    size=a['n_bins'];num=np.zeros(size);den=np.zeros(size);contributions=[]
    for band in a['bands']:
        start=band['start'];values=ar(band['values']);w=ar(band['weights'])
        n=np.zeros(size);z=np.zeros(size);n[start:start+len(w)]=w*values;z[start:start+len(w)]=w
        num+=n;den+=z;contributions.append({'start':start,'weighted_values':n,'weights':z})
    return clean({'conditional_mean':mean,'candidate_comparisons':rows,'band_contributions':contributions,
      'weighted_numerator':num,'weight_denominator':den,'combined_spectrum':num/den})

def S07(a):
    """Trajectory generation with a declared finite-difference matrix and fixed loss scale."""
    target=ar(a['target']);T=len(target);D=ar(a['delta_matrix']);W=np.vstack([np.eye(T),D,D@D])
    variance=ar(a['feature_variances']);precision=np.diag(1/variance)
    A=W.T@precision@W;B=W.T@precision;R=np.linalg.solve(A,B)
    o=ar(a['predicted_static_dynamic']);generated=R@o
    u,v=a['discriminator'];logits=u*generated+v;prob=sig(logits)
    mge=np.sum((generated-target)**2)/T;adv=np.mean(bce_logits(logits,1))
    # estimated_adv is the previous iteration's mean generator loss -log D(c_hat).
    ratio=a['estimated_mge']/a['estimated_adv'];scale=a['omega']*ratio
    grad_mge=2*(generated-target)/T;grad_adv=u*(prob-1)/T
    grad_gen=grad_mge+scale*grad_adv;grad_o=R.T@grad_gen;new_o=o-a['lr']*grad_o
    gen2=R@new_o
    d_real=sig(u*target+v)
    dgrad=np.array([np.mean((d_real-1)*target)+np.mean(prob*generated),np.mean(d_real-1)+np.mean(prob)])
    return clean({'W':W,'precision':precision,'normal_matrix':A,'right_matrix':B,'R':R,
      'generated_trajectory':generated,'trajectory_residual':generated-target,
      'd_real':d_real,'d_generated':prob,'mge_loss':mge,'adversarial_loss':adv,
      'estimated_ratio':ratio,'effective_adversarial_weight':scale,'total_loss':mge+scale*adv,
      'gradient_mge_trajectory':grad_mge,'gradient_adv_trajectory':grad_adv,
      'gradient_total_trajectory':grad_gen,'gradient_model_output':grad_o,'d_gradient':dgrad,
      'model_output_after':new_o,'trajectory_after':gen2,
      'total_loss_after':np.mean((gen2-target)**2)+scale*np.mean(bce_logits(u*gen2+v,1))})

def S08(a):
    """Phone-class discriminator and generator roles written separately."""
    r,f=ar(a['real']),ar(a['fake']);W=ar(a['phone_W']);b=ar(a['phone_b'])
    q=np.eye(len(b))[a['phone_label']];lr=a['lr'];lam=a['phone_weight']
    pr,pf=sm(W@r+b),sm(W@f+b)
    cer,cef=-np.log(pr[a['phone_label']]),-np.log(pf[a['phone_label']])
    dw=np.outer(pr-q,r)-np.outer(pf-q,f);db=pr-pf
    nw,nb=W-lr*dw,b-lr*db;pf2=sm(nw@f+nb)
    grad_mse=2*(f-r)/len(f);grad_phone=nw.T@(pf2-q)
    grad=grad_mse+lam*grad_phone;f2=f-lr*grad
    return clean({'real_phone_probabilities':pr,'fake_phone_probabilities':pf,
      'real_phone_ce':cer,'fake_phone_ce':cef,'discriminator_objective':cer-cef,
      'discriminator_W_gradient':dw,'discriminator_b_gradient':db,'phone_W_after':nw,'phone_b_after':nb,
      'fake_probabilities_after_d':pf2,'generator_mse':np.mean((f-r)**2),
      'generator_phone_ce':-np.log(pf2[a['phone_label']]),
      'generator_gradient_mse':grad_mse,'generator_gradient_phone':grad_phone,'generator_total_gradient':grad,
      'fake_after':f2,'generator_total_before':np.mean((f-r)**2)-lam*np.log(pf2[a['phone_label']]),
      'generator_total_after':np.mean((f2-r)**2)-lam*np.log(sm(nw@f2+nb)[a['phone_label']])})

def S09(a):
    """Gaussian VAE terms plus a target-voice linear Wasserstein critic."""
    x,mu,lv,eps=map(ar,[a['observations'],a['mu'],a['log_variance'],a['epsilon']])
    W,bias=ar(a['decoder_W']),ar(a['speaker_bias']);sp=np.asarray(a['speaker'],int)
    src=np.asarray(a['source_rows'],int);tgt=np.asarray(a['target_rows'],int);target=a['target_speaker']
    critic=ar(a['critic']);alpha=a['alpha'];lr=a['lr'];n=len(x)
    variance=np.exp(lv);sigma=np.sqrt(variance);z=mu+sigma*eps
    rec=z@W.T+bias[sp];err=rec-x
    obs_rows=.5*np.sum(err*err,axis=1)
    kl_rows=.5*np.sum(mu*mu+variance-1-lv,axis=1)
    converted=z[src]@W.T+bias[target]
    real_scores=x[tgt]@critic;fake_scores=converted@critic
    jw=real_scores.mean()-fake_scores.mean()
    gradW=err.T@z/n-alpha*np.outer(critic,z[src].mean(axis=0))
    gradB=np.zeros_like(bias)
    for i,label in enumerate(sp):gradB[label]+=err[i]/n
    gradB[target]-=alpha*critic
    grad_mu=(err@W+mu)/n
    grad_lv=.5*((err@W)*sigma*eps+variance-1)/n
    critic_grad=x[tgt].mean(axis=0)-converted.mean(axis=0)
    c_raw=critic+lr*critic_grad;c_after=c_raw/max(1.,np.linalg.norm(c_raw))
    return clean({'variance':variance,'sigma':sigma,'latent_samples':z,'reconstructed':rec,'reconstruction_residual':err,
      'observation_losses':obs_rows,'kl_losses':kl_rows,'mean_observation_loss':obs_rows.mean(),'mean_kl':kl_rows.mean(),
      'negative_elbo_without_normal_constant':obs_rows.mean()+kl_rows.mean(),
      'converted_to_target':converted,'target_critic_real':real_scores,'target_critic_fake':fake_scores,
      'critic_gap':jw,'decoder_loss':obs_rows.mean()+alpha*jw,
      'decoder_W_gradient':gradW,'speaker_bias_gradient':gradB,
      'mu_variational_gradient':grad_mu,'log_variance_variational_gradient':grad_lv,
      'critic_ascent_gradient':critic_grad,'critic_unprojected':c_raw,'critic_after_unit_ball_projection':c_after,
      'decoder_W_after':W-lr*gradW,'speaker_bias_after':bias-lr*gradB,
      'mu_after_variational_step':mu-lr*grad_mu,'log_variance_after_variational_step':lv-lr*grad_lv})

def S10(a):
    """Learned feature metric, three GAN inputs, and an explicit GLU."""
    real,fake,noise_fake=map(ar,[a['target'],a['converted'],a['unconditional_generated']])
    A,b,w=map(ar,[a['feature_A'],a['feature_b'],a['score_w']]);v=a['score_b'];gamma=a['gamma']
    xs=[real,noise_fake,fake];hs=[np.maximum(A@x+b,0)for x in xs]
    acts=[(A@x+b>0).astype(float)for x in xs];logits=np.array([w@h+v for h in hs]);prob=sig(logits)
    targets=np.array([1.,0.,0.]);deltas=prob-targets
    dW=sum(np.outer(delta*w*active,x)for delta,active,x in zip(deltas,acts,xs))
    db=sum(delta*w*active for delta,active in zip(deltas,acts));dw=sum(delta*h for delta,h in zip(deltas,hs))
    diff=hs[2]-hs[0];metric=np.mean(diff*diff)
    grad_metric=2*A.T@(diff*acts[2])/len(diff)
    grad_c_adv=-prob[2]*(A.T@(w*acts[2]));grad_g_adv=-prob[1]*(A.T@(w*acts[1]))
    grad_c=gamma*grad_metric+grad_c_adv
    ga,gb=ar(a['glu_linear']),ar(a['glu_gate_logits']);gate=sig(gb)
    return clean({'feature_real':hs[0],'feature_unconditional':hs[1],'feature_converted':hs[2],
      'three_logits':logits,'three_real_probabilities':prob,'raw_mse':np.mean((fake-real)**2),
      'feature_mse':metric,'discriminator_bce':bce_logits(logits,targets).sum(),
      'discriminator_feature_A_gradient':dW,'discriminator_feature_b_gradient':db,
      'discriminator_score_w_gradient':dw,'discriminator_score_b_gradient':deltas.sum(),
      'converter_metric_gradient':grad_metric,'converter_adversarial_gradient':grad_c_adv,
      'converter_total_gradient':grad_c,'converter_after':fake-a['lr']*grad_c,
      'unconditional_generator_gradient':grad_g_adv,
      'glu_gate':gate,'glu_output':ga*gate,'glu_gradient_linear':gate,'glu_gradient_gate_logits':ga*gate*(1-gate)})

def S11(a):
    """Frozen stage-1 encoder/decoder, trainable residual stage-2 generator."""
    x,E,W=map(ar,[a['input'],a['encoder'],a['decoder']])
    offsets,R,rb,cls,bias,critic=map(ar,[a['decoder_speaker_bias'],a['residual_W'],a['residual_speaker_bias'],a['classifier_W'],a['classifier_b'],a['critic']])
    target=a['target'];h=E@x;base=W@h+offsets[target];residual=R@h+rb[target];final=base+residual
    prob=sm(cls@final+bias);q=np.eye(len(bias))[target]
    grad=-critic+cls.T@(prob-q);gR=np.outer(grad,h);gb=np.zeros_like(rb);gb[target]=grad
    nr,nb=R-a['lr']*gR,rb-a['lr']*gb;new=base+nr@h+nb[target]
    all_outputs=[]
    for y in range(len(offsets)):
        v1=W@h+offsets[y];res=R@h+rb[y]
        all_outputs.append({'speaker':y,'stage1':v1,'residual':res,'stage2':v1+res})
    return clean({'encoded_content':h,'stage1_output':base,'residual':residual,'stage2_output':final,
      'speaker_probabilities':prob,'realism_score':critic@final,'speaker_ce':-np.log(prob[target]),
      'generator_loss':-critic@final-np.log(prob[target]),'output_gradient':grad,'residual_W_gradient':gR,
      'residual_bias_gradient':gb,'residual_W_after':nr,'residual_bias_after':nb,'stage2_after':new,
      'speaker_probabilities_after':sm(cls@new+bias),'generator_loss_after':-critic@new-np.log(sm(cls@new+bias)[target]),
      'switching_target_speaker':all_outputs})

def S12(a):
    """Shared features, a labelled-source task head, and a domain head."""
    X=ar(a['X']);n=len(X);labels=np.asarray(a['task_labels'],int);domains=np.asarray(a['domain_labels'],int)
    known=ar(a['labelled_mask']);vad=ar(a['speech_mask']);lam=a['lambda'];lr=a['lr']
    params={k:ar(a[k]).copy()for k in ['E','task_W','task_b','domain_W','domain_b']}
    def evaluate(p,detail=True):
        E,U,ub,V,vb=[p[k]for k in ['E','task_W','task_b','domain_W','domain_b']]
        h=X@E.T;pt=sm(h@U.T+ub);pd=sm(h@V.T+vb)
        gt=(pt-onehot(labels,len(ub)))*known[:,None]/n
        gd=(pd-onehot(domains,len(vb)))*vad[:,None]/n
        et=(gt@U).T@X;ed=(gd@V).T@X
        grads={'E':et-lam*ed,'task_W':gt.T@h,'task_b':gt.sum(axis=0),'domain_W':gd.T@h,'domain_b':gd.sum(axis=0)}
        lt=np.sum(ce(pt,labels)*known)/n;ld=np.sum(ce(pd,domains)*vad)/n
        state={'features':h,'task_probabilities':pt,'domain_probabilities':pd,'task_loss':lt,'domain_loss':ld,
          'encoder_objective':lt-lam*ld,'task_logit_gradient':gt,'domain_logit_gradient':gd,
          'encoder_task_gradient':et,'encoder_domain_gradient':ed,'parameter_gradients':grads,
          'task_predictions':pt.argmax(axis=1),'domain_predictions':pd.argmax(axis=1)}
        return state,grads
    before,grads=evaluate(params)
    initial={k:v.copy()for k,v in params.items()}
    first={k:params[k]-lr*grads[k]for k in params}
    alternatives={'no_domain':initial['E']-lr*before['encoder_task_gradient'],
      'multitask':initial['E']-lr*(before['encoder_task_gradient']+lam*before['encoder_domain_gradient']),
      'reversal':first['E']}
    timeline=[]
    for step in range(a['steps']+1):
        st,gr=evaluate(params)
        timeline.append({'step':step,'task_loss':st['task_loss'],'domain_loss':st['domain_loss'],
          'encoder_objective':st['encoder_objective'],'parameters':{k:v.copy()for k,v in params.items()}})
        if step<a['steps']:params={k:params[k]-lr*gr[k]for k in params}
    final,_=evaluate(params)
    return clean({'initial':before,'first_step_parameters':first,'encoder_three_updates':alternatives,
      'training_timeline':timeline,'final':final})

def S13(a):
    """Normalized L1 on paired shared-encoder states, plus noisy-branch CE."""
    xc,xn,E,V,b=map(ar,[a['clean_input'],a['noisy_input'],a['encoder'],a['task_W'],a['task_b']])
    zc,zn=E@xc,E@xn;diff=zc-zn;num=np.sum(abs(diff));den=np.sum(abs(zc))+np.sum(abs(zn))+a['epsilon']
    gc=(np.sign(diff)*den-num*np.sign(zc))/(den*den)
    gn=(-np.sign(diff)*den-num*np.sign(zn))/(den*den)
    ge_norm=np.outer(gc,xc)+np.outer(gn,xn)
    prob=sm(V@zn+b);q=np.eye(len(b))[a['label']];gce=V.T@(prob-q)
    ge_ce=np.outer(gce,xn);total=ge_ce+a['lambda']*ge_norm;new=E-a['lr']*total
    c2,n2=new@xc,new@xn;d2=np.sum(abs(c2))+np.sum(abs(n2))+a['epsilon']
    scale=a['rescale_factor'];critic=ar(a['critic'])
    return clean({'clean_state':zc,'noisy_state':zn,'difference':diff,'l1_numerator':num,'l1_denominator':den,
      'normalized_l1':num/den,'clean_state_gradient':gc,'noisy_state_gradient':gn,
      'encoder_normalized_gradient':ge_norm,'noisy_task_probabilities':prob,'task_ce':-np.log(prob[a['label']]),
      'encoder_task_gradient':ge_ce,'encoder_total_gradient':total,'encoder_after':new,
      'clean_state_after':c2,'noisy_state_after':n2,'normalized_l1_after':np.sum(abs(c2-n2))/d2,
      'total_loss':-np.log(prob[a['label']])+a['lambda']*num/den,
      'total_loss_after':-np.log(sm(V@n2+b)[a['label']])+a['lambda']*np.sum(abs(c2-n2))/d2,
      'rescaled_normalized_l1':scale*num/(scale*(den-a['epsilon'])+a['epsilon']),
      'critic_clean_score':critic@zc,'critic_noisy_score':critic@zn,'critic_gap':critic@(zc-zn)})

def S14(a):
    """Linear AAE: reconstruction, prior discriminator, then encoder fooling."""
    X,E,V=map(ar,[a['X'],a['encoder'],a['decoder']]);n,dim=X.shape;lr=a['lr']
    labels=np.asarray(a['emotion_labels'],int);means=ar(a['prior_means'])
    noise=ar(a['prior_epsilon']);prior=means[labels]+a['prior_std']*noise
    code=X@E.T;rec=code@V.T;dr=2*(rec-X)/(n*dim)
    gv=dr.T@code;ge=(dr@V).T@X;E1=E-lr*ge;V1=V-lr*gv
    code1=X@E1.T;labelvec=onehot(labels,len(means))
    fp=np.concatenate([prior,labelvec],axis=1);fe=np.concatenate([code1,labelvec],axis=1)
    w,b=ar(a['disc_w']),a['disc_b'];pp,pe=sig(fp@w+b),sig(fe@w+b)
    gw=fp.T@(pp-1)/n+fe.T@pe/n;gb=np.mean(pp-1)+np.mean(pe)
    w1,b1=w-lr*gw,b-lr*gb;p1=sig(fe@w1+b1)
    grad_code=(p1-1)[:,None]*w1[:E.shape[0]][None,:]/n
    ge_adv=grad_code.T@X;E2=E1-lr*ge_adv
    C=ar(a['confusion']);recall=np.diag(C)/C.sum(axis=1)
    return clean({'prior_samples':prior,'initial_codes':code,'initial_reconstruction':rec,
      'reconstruction_mse':np.mean((rec-X)**2),'encoder_reconstruction_gradient':ge,'decoder_reconstruction_gradient':gv,
      'encoder_after_reconstruction':E1,'decoder_after_reconstruction':V1,'codes_after_reconstruction':code1,
      'prior_disc_design':fp,'encoded_disc_design':fe,'prior_probabilities':pp,'encoded_probabilities':pe,
      'discriminator_loss':np.mean(bce_logits(fp@w+b,1))+np.mean(bce_logits(fe@w+b,0)),
      'disc_w_gradient':gw,'disc_b_gradient':gb,'disc_w_after':w1,'disc_b_after':b1,
      'encoded_probabilities_after_d':p1,'encoder_adversarial_loss':-np.log(p1).mean(),
      'code_adversarial_gradient':grad_code,'encoder_adversarial_gradient':ge_adv,'encoder_final':E2,
      'codes_final':X@E2.T,'synthetic_feature_vectors':prior@V1.T,
      'class_counts':C.sum(axis=1),'class_recall':recall,'uar':recall.mean(),'accuracy':np.trace(C)/C.sum()})

def edit_alignment(ref,hyp):
    n,m=len(ref),len(hyp);dp=np.zeros((n+1,m+1),dtype=int);dp[:,0]=np.arange(n+1);dp[0,:]=np.arange(m+1)
    for i in range(1,n+1):
        for j in range(1,m+1):dp[i,j]=min(dp[i-1,j-1]+(ref[i-1]!=hyp[j-1]),dp[i-1,j]+1,dp[i,j-1]+1)
    i,j=n,m;alignment=[];counts={'correct':0,'substitutions':0,'deletions':0,'insertions':0}
    while i or j:
        if i and j and dp[i,j]==dp[i-1,j-1]+(ref[i-1]!=hyp[j-1]):
            op='correct'if ref[i-1]==hyp[j-1]else'substitutions';counts[op]+=1
            alignment.append({'operation':op,'reference':ref[i-1],'hypothesis':hyp[j-1]});i-=1;j-=1
        elif i and dp[i,j]==dp[i-1,j]+1:
            counts['deletions']+=1;alignment.append({'operation':'deletions','reference':ref[i-1],'hypothesis':''});i-=1
        else:
            counts['insertions']+=1;alignment.append({'operation':'insertions','reference':'','hypothesis':hyp[j-1]});j-=1
    return {'dp':dp,'alignment':list(reversed(alignment)),'counts':counts,'reference_length':n,'edit_distance':int(dp[n,m]),'error_rate':float(dp[n,m]/n)}

def S15(a):
    """Edit-distance errors, empirical verification thresholds and declared DCF."""
    word=edit_alignment(a['reference_words'],a['hypothesis_words'])
    char=edit_alignment(list(a['reference_characters']),list(a['hypothesis_characters']))
    pos,neg=ar(a['target_scores']),ar(a['nontarget_scores']);allv=sorted(set(np.concatenate([pos,neg]).tolist()))
    thresholds=[allv[0]-1]+allv+[allv[-1]+1];rows=[]
    prior,cm,cf=a['target_prior'],a['miss_cost'],a['false_alarm_cost'];normalizer=min(prior*cm,(1-prior)*cf)
    for th in thresholds:
        miss=int(np.sum(pos<th));fa=int(np.sum(neg>=th));pm=miss/len(pos);pf=fa/len(neg)
        dcf=cm*prior*pm+cf*(1-prior)*pf
        rows.append({'threshold':th,'misses':miss,'false_alarms':fa,'miss_rate':pm,'false_alarm_rate':pf,'dcf':dcf,'normalized_dcf':dcf/normalizer})
    exact=next((row for row in rows if abs(row['miss_rate']-row['false_alarm_rate'])<1e-12),None)
    if exact: eer={'method':'exact empirical threshold','threshold':exact['threshold'],'rate':exact['miss_rate']}
    else:
        for left,right in zip(rows,rows[1:]):
            dl=left['miss_rate']-left['false_alarm_rate'];dr=right['miss_rate']-right['false_alarm_rate']
            if dl<0<dr:
                f=-dl/(dr-dl);eer={'method':'linear interpolation between operating points','left_threshold':left['threshold'],'right_threshold':right['threshold'],'fraction':f,'rate':left['miss_rate']+f*(right['miss_rate']-left['miss_rate'])};break
    best=min(rows,key=lambda row:row['dcf'])
    return clean({'word_errors':word,'character_errors':char,'threshold_sweep':rows,'eer':eer,'dcf_normalizer':normalizer,'minimum_dcf_operating_point':best})

def S16(a):
    """Arithmetic on the reported tables; retain denominators and printed rounding."""
    errors=[]
    for row in a['error_comparisons']:
        b,c=row['baseline'],row['candidate']
        errors.append({'label':row['label'],'absolute_error_drop_points':b-c,'relative_error_reduction_percent':100*(b-c)/b})
    accuracies=[]
    for row in a['accuracy_comparisons']:
        b,c=row['baseline'],row['candidate']
        accuracies.append({'label':row['label'],'absolute_accuracy_rise_points':c-b,'relative_accuracy_increase_percent':100*(c-b)/b,'relative_error_reduction_percent':100*(c-b)/(100-b)})
    averages=[{'label':r['label'],'sum':sum(r['values']),'count':len(r['values']),'arithmetic_mean':sum(r['values'])/len(r['values'])}for r in a['averages']]
    preferences=[{'label':r['label'],'reported_total':sum(r['values']),'first_minus_second_points':r['values'][0]-r['values'][1],'total_minus_100':sum(r['values'])-100}for r in a['preferences']]
    metrics=[{'label':r['label'],'candidate_minus_baseline':r['candidate']-r['baseline'],'direction':r['direction'],'improved':(r['candidate']-r['baseline'])*(1 if r['direction']=='higher'else-1)>0}for r in a['metrics']]
    return clean({'error_comparisons':errors,'accuracy_comparisons':accuracies,'averages':averages,'preferences':preferences,'metrics':metrics})

FUNCS={f'S{i:02d}':globals()[f'S{i:02d}']for i in range(1,17)}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path);p.add_argument('--output',type=Path);p.add_argument('--group',default='all',choices=['all',*FUNCS])
    args=p.parse_args();base=Path(__file__).resolve().parent
    inp=args.input or base/'data/inputs-default.json';out=args.output or base/'data/results-default.json'
    inputs=json.loads(inp.read_text(encoding='utf-8'));groups=FUNCS if args.group=='all'else{args.group:FUNCS[args.group]}
    results={k:f(inputs[k])for k,f in groups.items()};out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(results,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({'groups':list(results),'output':str(out),'bytes':out.stat().st_size},ensure_ascii=False))
