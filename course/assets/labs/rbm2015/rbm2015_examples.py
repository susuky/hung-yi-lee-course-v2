"""2015 RBM lecture: small exact models and explicit update calculations.
All W matrices use hidden-by-visible rows. Positive score S=-physical energy.
Run: python rbm2015_examples.py --output results.json
"""
from pathlib import Path
import argparse, itertools, json, math
import numpy as np

def arr(x): return np.asarray(x,dtype=np.float64)
def sigmoid(x): return np.exp(-np.logaddexp(0,-arr(x)))
def states(n): return arr(list(itertools.product([0.,1.],repeat=n)))
def logsumexp(x,axis=None):
    x=arr(x);m=np.max(x,axis=axis,keepdims=True)
    y=m+np.log(np.exp(x-m).sum(axis=axis,keepdims=True))
    return y.squeeze() if axis is None else np.squeeze(y,axis=axis)
def plain(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,dict): return {k:plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [plain(v) for v in x]
    return x
def pack(W,b,c): return np.concatenate([arr(W).ravel(),arr(b),arr(c)])
def unpack(theta,H,V):
    t=arr(theta);return t[:H*V].reshape(H,V),t[H*V:H*V+H],t[H*V+H:]
def fd(fun,t,eps=1e-5):
    t=arr(t);out=np.zeros_like(t)
    for j in range(len(t)):
        e=np.zeros_like(t);e[j]=eps
        out[j]=(fun(t+e)-fun(t-e))/(2*eps)
    return out
def rbm(W,b,c):
    W,b,c=arr(W),arr(b),arr(c);X,H=states(len(c)),states(len(b))
    score=(X@c)[:,None]+(H@b)[None,:]+(X@W.T)@H.T
    z=logsumexp(score);joint=np.exp(score-z)
    px=joint.sum(axis=1);ph=joint.sum(axis=0)
    hp=sigmoid(X@W.T+b);vp=sigmoid(H@W+c)
    return dict(W=W,b=b,c=c,X=X,H=H,score=score,logZ=z,Z=np.exp(z),joint=joint,
                px=px,ph=ph,hidden_prob=hp,visible_prob=vp,
                h_given_x=joint/px[:,None],x_given_h=joint/ph[None,:],
                logF=X@c+np.logaddexp(0,X@W.T+b).sum(axis=1))
def statistics(W,b,c,data,weights=None):
    W,b,c,data=map(arr,(W,b,c,data));r=rbm(W,b,c)
    weights=np.ones(len(data))/len(data) if weights is None else arr(weights)
    hp=sigmoid(data@W.T+b)
    posW=(hp*weights[:,None]).T@data
    posb=weights@hp;posc=weights@data
    negW=(r['hidden_prob']*r['px'][:,None]).T@r['X']
    negb=r['px']@r['hidden_prob'];negc=r['px']@r['X']
    plus=pack(posW,posb,posc);minus=pack(negW,negb,negc)
    ll=weights@(data@c+np.logaddexp(0,data@W.T+b).sum(axis=1)-r['logZ'])
    return dict(positive_W=posW,positive_b=posb,positive_c=posc,
                negative_W=negW,negative_b=negb,negative_c=negc,
                positive=plus,negative=minus,gradient=plus-minus,mean_log_likelihood=ll)

def score_features():
    X=states(4);pairs=list(itertools.combinations(range(4),2))
    features=np.column_stack([X]+[X[:,i]*X[:,j] for i,j in pairs])
    theta=arr([.2,-.4,.1,.3,1.,-.5,.2,.4,-.7,.6])
    score=features@theta;p=np.exp(score-logsumexp(score))
    idx={''.join(str(int(v)) for v in row):i for i,row in enumerate(X)}
    examples={k:dict(features=features[idx[k]],score=score[idx[k]],probability=p[idx[k]])
              for k in ['1001','0000','1110']}
    return dict(origin='v5 pp12–14 symbolic model; numerical coefficients explicitly chosen for this example',
                states=X,pairs=pairs,features=features,parameters=theta,score=score,probabilities=p,
                feature_count=10,examples=examples)
def anime_model(weight_scale=1.):
    W=weight_scale*arr([[1,1,-1,-1],[-1,-1,1,1]])
    return W,np.zeros(2),np.zeros(4)
def exact_example(weight_scale=1.):
    W,b,c=anime_model(weight_scale);r=rbm(W,b,c)
    selections={}
    for label,x in [('A',[1,1,0,0]),('B',[0,0,1,1]),('C',[1,1,1,1]),('mixed',[1,0,1,0])]:
        i=int(arr(x)@arr([8,4,2,1]));selections[label]=dict(x=x,score_by_h=r['score'][i],
            hidden_prob=r['hidden_prob'][i],joint_h_given_x=r['h_given_x'][i],F=np.exp(r['logF'][i]),
            logF=r['logF'][i],free_energy=-r['logF'][i],probability=r['px'][i])
    return dict(origin='v5 pp17–27 exact original W, zero biases; weight_scale is the editable extension',
                weight_scale=weight_scale,**r,selections=selections,
                conditional_hidden_covariance=(r['H'].T*r['h_given_x'][12])@r['H']-np.outer(r['hidden_prob'][12],r['hidden_prob'][12]),
                hidden_marginal_covariance=(r['H'].T*r['ph'])@r['H']-np.outer(r['ph']@r['H'],r['ph']@r['H']))
def likelihood_gradient(eta=.1,weight_scale=1.):
    W,b,c=anime_model(weight_scale);data=arr([[1,1,0,0],[0,0,1,1],[1,1,1,1]])
    s=statistics(W,b,c,data);theta=pack(W,b,c);after=theta+eta*s['gradient']
    fw=lambda t: statistics(*unpack(t,2,4),data)['mean_log_likelihood']
    r=rbm(W,b,c)
    # Distribution after a full visible->hidden->visible Gibbs step.
    K=r['h_given_x']@r['x_given_h'].T
    pdata=np.zeros(16);pdata[[12,3,15]]=1/3
    after_x=pdata@K
    negW=(r['hidden_prob']*after_x[:,None]).T@r['X']
    cdneg=pack(negW,after_x@r['hidden_prob'],after_x@r['X'])
    cd=s['positive']-cdneg
    return dict(origin='v5 A/B/C data; exact mean log-likelihood ascent and expectation of CD-1',
        data=data,eta=eta,parameter_order='W row-major, hidden b, visible c',before=theta,**s,
        finite_difference=fd(fw,theta),after=after,after_mean_log_likelihood=fw(after),
        data_visible_distribution=pdata,cd1_visible_distribution=after_x,
        cd1_expected_negative=cdneg,cd1_expected_gradient=cd,
        cd1_bias=cd-s['gradient'],cd1_bias_l2=np.linalg.norm(cd-s['gradient']))
def gibbs_kernel(scales=(0.,1.,2.,4.),steps=(0,1,2,5,10,50)):
    out=[]
    for scale in scales:
        r=rbm(*anime_model(scale));K=r['h_given_x']@r['x_given_h'].T
        start=np.zeros(16);start[12]=1
        traj=[]
        for n in steps:
            p=start@np.linalg.matrix_power(K,int(n))
            traj.append(dict(step=int(n),distribution=p,total_variation=.5*np.abs(p-r['px']).sum()))
        flow=r['px'][:,None]*K
        out.append(dict(scale=scale,states=r['X'],stationary=r['px'],kernel=K,
                        row_sums=K.sum(axis=1),stationary_after_step=r['px']@K,
                        detailed_balance_max_abs=np.abs(flow-flow.T).max(),trajectory=traj))
    return dict(origin='Full enumeration of the original 4-visible/2-hidden model',cases=out)
def sampled_learning(eta=.05,updates=6,seed=23):
    data=arr([[1,1,0,0],[0,0,1,1],[1,1,1,1]])
    rng=np.random.default_rng(seed)
    uniforms=[dict(hidden=rng.random((3,2)),visible=rng.random((3,4))) for _ in range(updates)]
    outputs={}
    for method in ['CD1','PCD']:
        W,b,c=anime_model();chain=data.copy();records=[]
        for t in range(updates):
            theta=pack(W,b,c);pos=sigmoid(data@W.T+b)
            start=data if method=='CD1' else chain
            hp=sigmoid(start@W.T+b);h=(uniforms[t]['hidden']<hp).astype(float)
            vp=sigmoid(h@W+c);v=(uniforms[t]['visible']<vp).astype(float)
            hend=sigmoid(v@W.T+b)
            g=pack(pos.T@data/3-hend.T@v/3,pos.mean(axis=0)-hend.mean(axis=0),
                   data.mean(axis=0)-v.mean(axis=0))
            after=theta+eta*g
            records.append(dict(update=t+1,before=theta,positive_hidden_prob=pos,chain_start=start.copy(),
                hidden_prob=hp,uniform_hidden=uniforms[t]['hidden'],sampled_hidden=h,
                visible_prob=vp,uniform_visible=uniforms[t]['visible'],sampled_visible=v,
                final_hidden_prob=hend,gradient=g,after=after,
                exact_mean_log_likelihood=statistics(*unpack(after,2,4),data)['mean_log_likelihood']))
            W,b,c=unpack(after,2,4);chain=v
        outputs[method]=records
    return dict(origin='Saved uniform samples; end hidden conditional means reduce statistic variance',
                data=data,seed=seed,eta=eta,updates=updates,methods=outputs)

def gaussian_poisson():
    W=arr([[.8,-.6],[-.2,.4]]);b=arr([.1,-.2]);c=arr([.3,-.1]);H=states(2)
    a=H@W;means=c+a/2;logweight=H@b+a@c+(a*a).sum(axis=1)/4
    logZ=len(c)/2*math.log(math.pi)+logsumexp(logweight)
    ph=np.exp(logweight-logsumexp(logweight));x=arr([.7,-.4])
    density=np.exp(-((x-means[2])**2).sum())/(math.pi**(len(c)/2))
    rates=np.exp(c+a);plogweight=H@b+rates.sum(axis=1)
    pph=np.exp(plogweight-logsumexp(plogweight))
    ns=np.arange(6)
    probs=np.exp(-rates[2,:,None]+ns[None,:]*np.log(rates[2,:,None])
                 -np.array([math.lgamma(n+1) for n in ns])[None,:])
    return dict(origin='v5 p40 Gaussian coefficient and its notes40 Poisson extension; numbers are chosen',
        W=W,b=b,c=c,hidden_states=H,gaussian=dict(means=means,variance=.5,logZ=logZ,
            hidden_marginal=ph,visible_mean=ph@means,chosen_hidden=H[2],
            chosen_x=x,joint_visible_density_given_hidden=density,
            hidden_prob_given_x=sigmoid(b+W@x),unit_variance_comparison_mean=c+W.T@H[2]),
        poisson=dict(rates=rates,logZ=logsumexp(plogweight),hidden_marginal=pph,
            visible_mean=pph@rates,counts=ns,chosen_hidden=H[2],count_probabilities=probs,
            chosen_counts=[2,0],hidden_prob_given_counts=sigmoid(b+W@arr([2,0]))))
def dbm_mean_field(iterations=12):
    W=arr([[.9,-.5],[-.3,.8]]);U=arr([[.7,-.6]])
    b=arr([-.2,.1]);c=arr([.1,-.1]);d=arr([.2]);X=states(2);H1=states(2);H2=states(1)
    triples=list(itertools.product(range(4),range(4),range(2)))
    scores=arr([X[i]@c+H1[j]@b+H2[k]@d+H1[j]@W@X[i]+H2[k]@U@H1[j] for i,j,k in triples])
    logZ=logsumexp(scores);P=np.exp(scores-logZ).reshape(4,4,2)
    xi=2;x=X[xi];post=P[xi]/P[xi].sum();hidden=arr([list(h1)+list(h2) for h1 in H1 for h2 in H2])
    exact=post.ravel()@hidden;second=(hidden.T*post.ravel())@hidden
    mu1=arr([.5,.5]);mu2=arr([.5]);records=[]
    for t in range(iterations+1):
        mu=np.r_[mu1,mu2]
        q=np.prod(mu**hidden*(1-mu)**(1-hidden),axis=1)
        expected_score=x@c+mu1@b+mu2@d+mu1@W@x+mu2@U@mu1
        entropy=-np.sum(mu*np.log(mu)+(1-mu)*np.log1p(-mu))
        elbo=expected_score-logZ+entropy;lp=math.log(P[xi].sum())
        records.append(dict(iteration=t,mu1=mu1.copy(),mu2=mu2.copy(),q=q,expected_score=expected_score,
                            entropy=entropy,elbo=elbo,log_p_x=lp,gap=lp-elbo,
                            kl=np.sum(q*(np.log(q)-np.log(post.ravel())))))
        mu1=sigmoid(b+W@x+U.T@mu2)
        mu2=sigmoid(d+U@mu1)
    return dict(origin='2-visible/2-middle/1-top undirected model; block coordinate mean-field',
        W1=W,W2=U,b1=b,b2=d,c=c,visible_states=X,hidden_states=hidden,
        joint=P,logZ=logZ,x=x,posterior=post,posterior_means=exact,
        posterior_covariance=second-np.outer(exact,exact),iterations=iterations,trajectory=records)
def dbn_bound(eta=.2,updates=20):
    W=arr([[1.2,-.8],[-.4,1.1]]);b=arr([-.3,.2]);c=arr([.1,-.2])
    old=rbm(W,b,c);decoder=old['x_given_h'];q=old['h_given_x'];X=old['X']
    data_p=arr([.5,0,0,.5]);qbar=data_p@q
    U=W.T.copy();topb=c.copy();topc=b.copy();records=[]
    entropy=-np.sum(q*np.log(q),axis=1)
    reconstruction=np.sum(q*np.log(decoder),axis=1)
    for t in range(updates+1):
        top=rbm(U,topb,topc);prior=top['px'];joint=decoder*prior[None,:]
        px=joint.sum(axis=1);post=joint/px[:,None]
        bound=reconstruction+q@np.log(prior)+entropy
        lp=np.log(px);gap=lp-bound
        st=statistics(U,topb,topc,X,qbar)
        records.append(dict(update=t,parameters=pack(U,topb,topc),prior=prior,px=px,
            posterior=post,log_p_x=lp,elbo=bound,gap=gap,
            kl=np.sum(q*(np.log(q)-np.log(post)),axis=1),
            mean_log_likelihood=data_p@lp,mean_elbo=data_p@bound,
            gradient=st['gradient'],prior_cross_entropy=-qbar@np.log(prior)))
        U,topb,topc=unpack(pack(U,topb,topc)+eta*st['gradient'],2,2)
    return dict(origin='Exact transposed-top-RBM initialization, decoder and old posterior q held fixed',
        bottom_W=W,bottom_b=b,bottom_c=c,visible_states=X,old_visible_probability=old['px'],
        decoder_x_given_h=decoder,fixed_q=q,empirical_visible_distribution=data_p,
        aggregate_q=qbar,eta=eta,updates=updates,trajectory=records)
def ae_value_grad(W,b,c,x,target=None,loss='bce'):
    W,b,c,x=map(arr,(W,b,c,x));target=x if target is None else arr(target)
    h=sigmoid(W@x+b);z=W.T@h+c;y=sigmoid(z)
    if loss=='bce':
        value=np.sum(np.logaddexp(0,z)-target*z);delta=y-target
    else:
        value=.5*np.sum((y-target)**2);delta=(y-target)*y*(1-y)
    da=(W@delta)*h*(1-h);enc=np.outer(da,x);dec=np.outer(h,delta)
    return dict(input=x,target=target,hidden=h,output_logit=z,reconstruction=y,loss=value,
        output_delta=delta,hidden_delta=da,encoder_W_gradient=enc,decoder_W_gradient=dec,
        W_gradient=enc+dec,b_gradient=da,c_gradient=delta,gradient=pack(enc+dec,da,delta))
def tied_autoencoder(eta=.1):
    W=arr([[.3,-.2,.4],[-.1,.5,.2]]);b=arr([-.2,.1]);c=arr([.05,-.1,.2]);x=arr([.2,.7,.9])
    theta=pack(W,b,c);out={}
    for loss in ['bce','half_sse']:
        z=ae_value_grad(W,b,c,x,loss=loss)
        fun=lambda t:ae_value_grad(*unpack(t,2,3),x,loss=loss)['loss']
        after=theta-eta*z['gradient']
        out[loss]={**z,'finite_difference':fd(fun,theta),'after':after,'after_loss':fun(after)}
    return dict(origin='Shared W appears in encoder and decoder; losses explicitly chosen',W=W,b=b,c=c,
                x=x,parameters=theta,parameter_count=len(theta),eta=eta,losses=out)
def denoising_contractive(keep=.75,lam=.1):
    W=arr([[.7,-.4]]);b=arr([-.1]);c=arr([.1,-.2]);x=arr([.2,.8]);t=pack(W,b,c)
    masks=states(2);maskp=np.prod(keep**masks*(1-keep)**(1-masks),axis=1)
    rows=[]
    for mask,prob in zip(masks,maskp):
        z=ae_value_grad(W,b,c,x*mask,target=x)
        rows.append(dict(mask=mask,probability=prob,**z))
    clean=ae_value_grad(W,b,c,x);h=clean['hidden'][0];s=h*(1-h);norm=float(np.sum(W*W))
    J=s*W;pen=float(np.sum(J*J))
    pw=2*s*s*W+2*s*s*(1-2*h)*norm*x[None,:]
    pb=arr([2*s*s*(1-2*h)*norm])
    pg=pack(pw,pb,np.zeros(2));g=clean['gradient']+lam*pg
    def cost(theta):
        ww,bb,cc=unpack(theta,1,2);aa=ae_value_grad(ww,bb,cc,x);hh=aa['hidden'][0]
        return aa['loss']+lam*(hh*(1-hh))**2*np.sum(ww*ww)
    return dict(origin='Exact four-mask denoising expectation and sigmoid Jacobian penalty',
        W=W,b=b,c=c,x=x,keep_probability=keep,lambda_contractive=lam,
        denoising_cases=rows,expected_denoising_loss=sum(r['probability']*r['loss'] for r in rows),
        expected_denoising_gradient=sum(r['probability']*r['gradient'] for r in rows),
        clean=clean,jacobian=J,jacobian_squared_norm=pen,penalty_gradient=pg,
        total_loss=clean['loss']+lam*pen,total_gradient=g,finite_difference=fd(cost,t))
def margin_bound(gamma=1.):
    margins=arr([-2.,-.5,0.,.5,1.,2.]);nll=np.logaddexp(0,-2*margins)
    hinge=np.maximum(0,gamma-margins);constant=float(np.logaddexp(0,-2*gamma))
    upper=2*hinge+constant
    return dict(origin='Miao/Rao Lemma3.1; ±1 labels and signed margin s=y*f',
                gamma=gamma,margins=margins,nll=nll,hinge=hinge,constant=constant,
                upper=upper,gap=upper-nll)
def layer_dimensions():
    widths=[784,1000,1000,500,10];rbms=[]
    for v,h in zip(widths[:3],widths[1:4]):
        rbms.append(dict(visible=v,hidden=h,weights=v*h,visible_bias=v,hidden_bias=h,total=v*h+v+h))
    layers=[dict(input=v,output=h,weights=v*h,bias=h,total=v*h+h) for v,h in zip(widths[:-1],widths[1:])]
    return dict(origin='Original v5 pp44–46,61–64 network dimensions',widths=widths,rbms=rbms,
                rbm_parameter_total=sum(x['total'] for x in rbms),classifier_layers=layers,
                classifier_parameter_total=sum(x['total'] for x in layers),random_output_parameters=layers[-1]['total'])
def text_similarity():
    vocab=['this','is','a','an','apple','pen'];sentence='this is an apple'.split()
    bow=arr([sentence.count(w) for w in vocab])
    documents=arr([[1,0,0],[0,1,0],[0,0,1]])
    encoder=arr([[1,.9,-.2],[.2,.3,1.]])
    codes=documents@encoder.T
    cos=lambda A:(A@A.T)/(np.linalg.norm(A,axis=1)[:,None]*np.linalg.norm(A,axis=1)[None,:])
    return dict(origin='v5 p56 exact six-word count; separate hand-chosen encoder illustrates similarity geometry',
        vocabulary=vocab,sentence=sentence,bow=bow,synonym_vocabulary=['airplane','aircraft','flower'],
        documents=documents,chosen_encoder=encoder,codes=codes,bow_cosines=cos(documents),code_cosines=cos(codes))

def evaluate():
    return {'convention':'Positive score S, p=exp(S)/Z, hidden-by-visible W, binary states lexicographic',
        'groups':{'score_features':score_features(),'rbm_exact':exact_example(),
          'likelihood_gradient':likelihood_gradient(),'gibbs_kernel':gibbs_kernel(),
          'sampled_learning':sampled_learning(),'gaussian_poisson':gaussian_poisson(),
          'dbm_mean_field':dbm_mean_field(),'dbn_bound':dbn_bound(),
          'tied_autoencoder':tied_autoencoder(),'denoising_contractive':denoising_contractive(),
          'margin_bound':margin_bound(),'layer_dimensions':layer_dimensions(),'text_similarity':text_similarity()}}
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',default=str(Path(__file__).with_name('results.json')))
    args=ap.parse_args();r=plain(evaluate());Path(args.output).write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'output':args.output,'groups':list(r['groups']),
        'mean_logp_before':r['groups']['likelihood_gradient']['mean_log_likelihood'],
        'mean_logp_after':r['groups']['likelihood_gradient']['after_mean_log_likelihood'],
        'parameters_classifier':r['groups']['layer_dimensions']['classifier_parameter_total']},ensure_ascii=False))
