"""Rebuild the 40 fixed examples from explicit inputs; does not train large images."""
from __future__ import annotations
import itertools,json,math,pathlib
import numpy as np
from scipy.special import logsumexp
import mrf_core as c
HERE=pathlib.Path(__file__).resolve().parent

def build(out_dir=None,data=None):
    D=json.loads((HERE/'data.json').read_text(encoding='utf8')) if data is None else data
    added=D['added'];src=D['source_examples'];groups={}
    def put(key,inputs,outputs,lesson='gibbs'):
        groups[key]={'inputs':inputs,'outputs':outputs,'lesson_id':'graphical-model-factor-mrf-2015' if lesson=='graph' else 'gibbs-sampling-practice-2015'}
    # 1. The original 15-coordinate sequence feature.
    q=src['sequence'];X=np.asarray(q['X']);Y=np.asarray(q['y']);u=np.asarray([X[Y==k].sum(axis=0) for k in range(3)]);tr=np.zeros((3,3),dtype=int)
    for a,b in zip(Y[:-1],Y[1:]):tr[a,b]+=1
    put('01_sequence_phi',q,dict(unary_sums=u,transition_counts=tr,phi=np.r_[u.ravel(),tr.ravel()]),'graph')
    # 2. New local score tables on the original factor scopes.
    q=added['local_factor'];ta=np.asarray(q['a']);tb=np.asarray(q['b']);tc=np.asarray(q['c']);rows=[]
    for v in c.states(4):
        x1,x2,y1,y2=((v+1)//2).tolist();parts=np.asarray([ta[x1,y1],tb[x2,y1,y2],tc[y2]])
        rows.append(dict(state=v,factor_scores=parts,total=float(parts.sum())))
    put('02_local_factor_table',q,dict(variable_order=['x1','x2','y1','y2'],rows=rows),'graph')
    q=src['spin'];x=np.asarray(q['x']);edges=list(map(tuple,q['edges']));base=c.spin_distribution(x,q['a'],q['b'],edges);S=base['states'];pi=base['probabilities'];F=base['scores'];lookup={tuple(y):i for i,y in enumerate(S)}
    named={k:lookup[tuple(y)] for k,y in q['named_states'].items()}
    terms=[c.spin_terms(x,y,q['earlier_a'],q['earlier_b'],edges) for y in S]
    put('03_denoising_terms_original',dict(x=x,edges=edges,a=q['earlier_a'],b=q['earlier_b']),dict(states=S,terms=terms),'graph')
    q=added['higher_order'];rows=[]
    for xp,xx,yp,yy in c.states(4):
        vals=np.asarray([q['c_coefficient']*xx*yy*yp,q['d_coefficient']*xx*xp*yy,q['e_coefficient']*xx*xp*yy*yp])
        rows.append(dict(state=[xp,xx,yp,yy],terms=vals,total=float(vals.sum())))
    put('04_higher_order_factor',q,dict(rows=rows),'graph')
    names=list('ABCDEFG');ge=[tuple(e) for e in ['AB','AD','BC','CD','CE','DE','EF','EG','FG']];es={frozenset(e) for e in ge}
    cliques=[list(z) for n in range(1,8) for z in itertools.combinations(names,n) if all(frozenset(e) in es for e in itertools.combinations(z,2))]
    maximal=[z for z in cliques if not any(set(z)<set(v) for v in cliques)];maximum=[z for z in cliques if len(z)==max(map(len,cliques))]
    put('05_maximal_cliques',dict(nodes=names,edges=ge),dict(all_cliques=cliques,maximal=maximal,maximum=maximum),'graph')
    T=c.states(3);parity=np.prod(T,axis=1);design=np.column_stack([np.ones(8),T,T[:,0]*T[:,1],T[:,0]*T[:,2],T[:,1]*T[:,2]])
    coeff=np.linalg.lstsq(design,parity,rcond=None)[0];p,z=c.probabilities(parity)
    put('06_triangle_factorizations',dict(states=T,three_way_score='A*B*C',pairwise_basis=['1','A','B','C','AB','AC','BC']),dict(scores=parity,pairwise_design=design,least_squares_coefficients=coeff,residual=parity-design@coeff,probabilities=p,pairwise_moments=p@design,triple_moment=float(p@parity)),'graph')
    oh=added['onehot'];w=np.asarray(oh['weights']);SY=c.states(2);SX=c.states(2)
    allphi=np.asarray([[c.onehot_features(xx,yy) for yy in SY] for xx in SX]);phi=np.asarray([c.onehot_features(oh['x'],y) for y in SY]);scores=phi@w
    put('07_one_hot_tables',oh,dict(x_states=SX,y_states=SY,all_features=allphi,all_scores=np.einsum('nkd,d->nk',allphi,w),selected_features=phi,selected_scores=scores),'graph')
    gold=next(i for i,y in enumerate(SY) if list(y)==oh['gold']);pred=c.first_maximum(scores);diff=phi[gold]-phi[pred];wn=w+oh['eta']*diff
    put('08_perceptron_update',dict(x=oh['x'],gold=oh['gold'],w=w,eta=oh['eta']),dict(features=phi,scores_before=scores,prediction_index=pred,feature_difference=diff,w_after=wn,scores_after=phi@wn,new_prediction_index=c.first_maximum(phi@wn)),'graph')
    tx=np.asarray(oh['train_x']);ty=np.asarray(oh['train_y']);tph=np.asarray([[c.onehot_features(xx,yy) for yy in SY] for xx in tx]);tg=np.asarray([next(i for i,y in enumerate(SY) if np.array_equal(y,yy)) for yy in ty]);loss=np.asarray([[np.sum(yy!=gy) for yy in SY] for gy in ty])
    qp=c.structural_svm(tph,tg,loss,oh['C'])
    put('09_structural_svm_qp',dict(x=tx,gold=ty,candidates=SY,features=tph,losses=loss,C=oh['C'],objective='0.5||w||^2+(C/n)sum(slack)'),qp,'graph')
    allsc=np.einsum('nkd,d->nk',allphi,w);joint,lz=c.probabilities(allsc.ravel());joint=joint.reshape(4,4);px=joint.sum(axis=1)
    cond=np.asarray([c.probabilities(v)[0] for v in allsc])
    put('10_joint_conditional',dict(x_states=SX,y_states=SY,w=w),dict(scores=allsc,joint=joint,joint_log_partition=lz,p_x=px,conditional_by_ratio=joint/px[:,None],conditional_direct=cond,conditional_log_partitions=logsumexp(allsc,axis=1)),'graph')
    nll=c.mean_nll(tph,tg,w,oh['l2'])
    put('11_onehot_nll_gradient',dict(features=tph,gold_indices=tg,w=w,l2=oh['l2']),nll,'graph')
    put('12_four_pixel_distribution',src['spin'],dict(**base,named_indices=named,terms=[c.spin_terms(x,y,.1,.5,edges) for y in S]))
    cr=c.conditional_rows(S,F);put('13_full_conditionals',dict(x=x,a=.1,b=.5,edges=edges),dict(rows=cr))
    first=c.gibbs_trace(S,F,x,added['first_sweep_uniforms'],x=x,a=.1,b=.5,edges=edges)
    put('14_first_gibbs_sweep',dict(initial=x,uniforms=added['first_sweep_uniforms'],draw_rule=D['draw_rule']),first)
    # Original states with explicitly new admissible uniforms.
    current=first['samples'][-1].copy();us=[list(added['first_sweep_uniforms'][0])]
    for target in np.asarray(D['class_samples'])[1:]:
        uu=[]
        for i in range(4):
            ym=current.copy();yp=current.copy();ym[i]=-1;yp[i]=1
            pplus=c.probabilities([F[lookup[tuple(ym)]],F[lookup[tuple(yp)]]])[0][1]
            ui=pplus/2 if target[i]==1 else (1+pplus)/2
            uu.append(float(ui));current[i]=target[i]
        us.append(uu)
    ct=c.gibbs_trace(S,F,x,us,x=x,a=.1,b=.5,edges=edges)
    ct['sample_probabilities']=np.asarray([pi[lookup[tuple(y)]] for y in ct['samples']])
    ct['transition_probabilities']=np.asarray([np.prod([row['probabilities'][1 if row['chosen']==1 else 0] for row in ct['trace'] if row['sweep']==k]) for k in range(1,11)])
    put('15_classroom_ten_samples',dict(source_samples=D['class_samples'],source_scope=D['class_sample_scope'],added_uniform_rule=added['followup_uniforms_rule']),ct)
    fq=D['class_frequency'];targetp=pi[list(named.values())];ft={}
    for key in ['initial_observation','initial_negative','initial_positive']:
        vals=np.asarray(fq[key]);freq=vals/np.asarray(fq['N'])[:,None]
        ft[key]=dict(counts=vals,frequencies=freq,errors=freq-targetp[None,:])
    put('16_classroom_frequencies',fq,dict(exact_named_probabilities=targetp,tables=ft))
    site=c.site_kernels(S,F);K=c.sweep_kernel(site);R=site.mean(axis=0);Rev=c.sweep_kernel(site,[3,2,1,0])
    def kstats(k):
        flow=pi[:,None]*k
        return dict(row_sums=k.sum(axis=1),stationary_after=pi@k,stationarity_max_error=float(np.max(np.abs(pi@k-pi))),detailed_balance_max_error=float(np.max(np.abs(flow-flow.T))))
    put('17_exact_gibbs_kernels',dict(states=S,site_order=[0,1,2,3]),dict(site_kernels=site,systematic=K,random_scan=R,reverse=Rev,site_stats=[kstats(z) for z in site],systematic_stats=kstats(K),random_stats=kstats(R),reverse_stats=kstats(Rev)))
    er=[]
    for ni,y in qnamed(src).items():
        p0=np.eye(16)[lookup[tuple(y)]]
        for t in added['evolution_sweeps']:
            pt=p0@np.linalg.matrix_power(K,int(t))
            er.append(dict(initial_name=ni,initial=y,sweeps=t,probabilities=pt,total_variation=float(np.abs(pt-pi).sum()/2),expected_score=float(pt@F),expected_spins=pt@S))
    put('18_arbitrary_start_distributions',dict(sweeps=added['evolution_sweeps'],initials=qnamed(src)),dict(rows=er))
    # Exact finite-sample variance at stationarity, allowing thinning.
    f=np.zeros(16);f[named['A']]=1;mu=float(pi@f);v0=mu*(1-mu);vr=[];covs=[]
    v=f.copy()
    for k in range(65):
        covs.append(float((pi*f)@v-mu*mu));v=K@v
    for stride in added['finite_variance']['stride']:
        Q=np.linalg.matrix_power(K,stride)
        for N in added['finite_variance']['N']:
            vv=f.copy();cov=[]
            for k in range(1,N):
                vv=Q@vv;cov.append(float((pi*f)@vv-mu*mu))
            var=(N*v0+2*sum((N-k)*z for k,z in enumerate(cov,1)))/(N*N)
            vr.append(dict(stride=stride,N=N,variance_of_mean=var,iid_variance=v0/N,equivalent_iid_count=v0/var))
    put('19_correlations_and_finite_mean_variance',dict(observable='indicator of A',stationary_initialization=True,**added['finite_variance']),dict(mean=mu,variance=v0,lag_covariances=covs,lag_correlations=np.asarray(covs)/v0,finite_means=vr))
    KP=c.parallel_kernel(S,F);pwrong=c.stationary_from_kernel(KP)
    put('20_stale_parallel_counterexample',dict(rule='all four independent coordinates use the same old state'),dict(kernel=KP,target_after_one=pi@KP,target_stationarity_error=pi@KP-pi,stationary_parallel=pwrong,total_variation_from_target=float(np.abs(pwrong-pi).sum()/2),stationary_residual=pwrong@KP-pwrong))
    checker=c.sweep_kernel(site,[0,3,1,2])
    put('21_checkerboard_sweep',dict(blocks=[[0,3],[1,2]],reason='no edge within each block'),dict(kernel=checker,stats=kstats(checker),difference_from_standard_sweep=checker-K))
    temp=[]
    for beta in added['temperatures_beta']:
        pp,zz=c.probabilities(F,beta);temp.append(dict(beta=beta,temperature=1/beta,probabilities=pp,log_partition=zz,entropy=float(-np.sum(pp*np.log(pp))),expected_score=float(pp@F),named_probabilities=pp[list(named.values())]))
    put('22_tempered_distributions',dict(beta=added['temperatures_beta'],scores=F),dict(rows=temp))
    esc=[]
    for beta in added['escape_beta']:
        kk=c.sweep_kernel(c.site_kernels(S,F,beta))
        for label in ['A','B']:
            j=named[label];stay=float(kk[j,j]);leave=float(np.sum(np.delete(kk[j],j)))
            # sum off-diagonal terms avoids cancellation in1-stay for rare exits.
            esc.append(dict(beta=beta,initial_name=label,row=kk[j],stay_probability=stay,leave_probability=leave,mean_sweeps_until_leaving=1/leave))
    put('23_mode_escape',dict(beta=added['escape_beta'],definition='first end-of-sweep state different from initial state'),dict(rows=esc))
    mh=c.metropolis_kernel(S,F);mh['stats']=kstats(mh['kernel']);mh['gibbs_random_scan']=R
    put('24_metropolis_comparison',dict(proposal='uniformly choose one coordinate and flip it; accept min(1,exp(deltaF))'),mh)
    burn=[]
    for label in added['burn_in']['starts']:
        for b in added['burn_in']['burn']:
            pp=np.eye(16)[named[label]]@np.linalg.matrix_power(K,b);acc=np.zeros(16)
            for t in range(added['burn_in']['retained']):
                pp=pp@K;acc+=pp
            meanp=acc/added['burn_in']['retained']
            burn.append(dict(initial=label,burn=b,retained=added['burn_in']['retained'],expected_histogram=meanp,expected_A_fraction=float(meanp[named['A']]),mean_distribution_TV=float(np.abs(meanp-pi).sum()/2),last_distribution=pp))
    put('25_burn_in_means',added['burn_in'],dict(rows=burn))
    sch=added['annealing'];schedule=np.repeat(sch['beta_values'],sch['sweeps_per_beta']);ar=[]
    kernels={bb:c.sweep_kernel(c.site_kernels(S,F,bb)) for bb in sch['beta_values']}
    for label in ['A','B']:
        pp=np.eye(16)[named[label]];seq=[]
        for t,bb in enumerate(schedule,1):
            pp=pp@kernels[bb];seq.append(dict(sweep=t,beta=float(bb),probabilities=pp.copy(),probability_A=float(pp[named['A']]),expected_score=float(pp@F)))
        ar.append(dict(initial=label,steps=seq,final=pp,fixed_beta1_at_same_steps=np.eye(16)[named[label]]@np.linalg.matrix_power(K,len(schedule)),fixed_beta10_at_same_steps=np.eye(16)[named[label]]@np.linalg.matrix_power(kernels[10],len(schedule))))
    put('26_annealing_exact_evolution',dict(schedule=schedule),dict(rows=ar))
    st=added['spin_training'];xs=np.asarray(st['x']);ys=np.asarray(st['y']);ph=np.asarray([[c.spin_features(xx,yy,edges) for yy in S] for xx in xs]);gi=np.asarray([lookup[tuple(y)] for y in ys])
    sn=c.mean_nll(ph,gi,st['weights'],st['l2'])
    put('27_spin_nll_gradient',dict(**st,features=ph,gold_indices=gi,edges=edges),sn,'graph')
    pl=c.pseudolikelihood_spin(xs,ys,st['weights'],edges)
    put('28_pseudolikelihood_gradient',dict(x=xs,y=ys,w=st['weights'],edges=edges),pl,'graph')
    nr=added['ner'];nd=c.nonlocal_ner(nr['unary'],nr['transition'],nr['links'],nr['penalty'])
    put('29_nonlocal_ner_distribution',nr,nd)
    nt=c.gibbs_trace(nd['states'],nd['scores'],2*np.asarray(nr['initial_labels'])-1,nr['uniforms'])
    nt['local_only_trace']=c.gibbs_trace(nd['states'],nd['local_scores'],2*np.asarray(nr['initial_labels'])-1,nr['uniforms'])
    put('30_nonlocal_ner_sweep',dict(initial_labels=nr['initial_labels'],uniforms=nr['uniforms'],labels=nr['labels']),nt)
    pr=D['primary_finkel'];t5=pr['tables']['table5'];t6=pr['tables']['table6'];tim=pr['experiment_conditions']['timing']
    put('31_finkel_original_tables',pr,dict(conll_percentage_point_gain=np.asarray(t5['nonlocal_gibbs'])-t5['local_viterbi'],cmu_percentage_point_gain=np.asarray(t6['nonlocal_gibbs'])-t6['local_viterbi'],cmu_mean_local=float(np.mean(t6['local_viterbi'][:4])),cmu_mean_nonlocal=float(np.mean(t6['nonlocal_gibbs'][:4])),timing_ratios={k:tim[k][1]/tim[k][0] for k in ['conll_seconds','cmu_seconds']}))
    ga=added['gaussian'];gr=[]
    for rho in ga['rho']:
        current=np.asarray(ga['initial'],dtype=float);sd=math.sqrt(1-rho*rho);trace=[]
        for step,z in enumerate(ga['normal_draws'],1):
            old=current.copy();m1=rho*current[1];current[0]=m1+sd*z[0];m2=rho*current[0];current[1]=m2+sd*z[1]
            trace.append(dict(step=step,before=old,conditional_means=[m1,m2],conditional_sd=sd,normals=z,after=current.copy()))
        A=np.asarray([[0,rho],[0,rho*rho]]);Q=(1-rho*rho)*np.asarray([[1,rho],[rho,1+rho*rho]]);Sigma=np.asarray([[1,rho],[rho,1]])
        gr.append(dict(rho=rho,trace=trace,mean_transition=A,noise_covariance=Q,target_covariance=Sigma,one_step_covariance=A@Sigma@A.T+Q,lag_one_Y_correlation=rho*rho,conditional_variance=1-rho*rho))
    put('32_gaussian_gibbs',ga,dict(rows=gr))
    put('33_hard_constraint_block',dict(legal_states=[[-1,-1],[1,1]],probabilities=[.5,.5],forbidden_states=[[-1,1],[1,-1]]),dict(single_site_kernel=np.eye(2),block_kernel=np.full((2,2),.5),negative_start_after_single_site=[1.,0.],negative_start_after_block=[.5,.5]))
    ss=np.asarray([1000.,999.,998.]);pp,zz=c.probabilities(ss)
    put('34_stable_softmax',dict(scores=ss),dict(shifted_scores=ss-ss.max(),shifted_exp=np.exp(ss-ss.max()),log_partition=zz,probabilities=pp,sum=float(pp.sum())))
    mq=added['marginal_counterexample'];mp=np.asarray(mq['probabilities']);ms=(c.states(3)+1)//2;marg=mp@ms;jmap=c.first_maximum(mp);mm=(marg>.5).astype(int);mi=next(i for i,y in enumerate(ms) if np.array_equal(y,mm))
    put('35_map_versus_marginal',dict(states=ms,probabilities=mp),dict(joint_map=ms[jmap],joint_probability=float(mp[jmap]),marginal_probabilities=marg,marginal_decisions=mm,marginal_joint_probability=float(mp[mi]),expected_hamming_joint_map=float(mp@np.sum(ms!=ms[jmap],axis=1)),expected_hamming_marginal=float(mp@np.sum(ms!=mm,axis=1))))
    nq=added['nine_pixel'];nedges=c.grid_edges(3,3);nine=c.spin_distribution(nq['x'],nq['a'],nq['b'],nedges)
    put('36_nine_pixel_exact',dict(**nq,edges=nedges),nine)
    y=np.asarray([-1,1,-1,1]);i=0;lc=[]
    for foreign in [-1,1]:
        xx=x.copy();xx[1]=foreign;ym=y.copy();yp=y.copy();ym[i]=-1;yp[i]=1
        full=np.asarray([c.spin_terms(xx,v,.1,.5,edges)['total'] for v in [ym,yp]])
        field=.1*xx[i]+.5*sum(y[j if i==k else k] for k,j in edges if i in (k,j))
        loc=np.asarray([-field,field])
        lc.append(dict(x=xx,minus_state=ym,plus_state=yp,whole_scores=full,local_scores=loc,cancelled_constant=full-loc,whole_conditional=c.probabilities(full)[0],local_conditional=c.probabilities(loc)[0]))
    put('37_conditional_local_cancellation',dict(coordinate=i,y=y,changed_observation_coordinate=1),dict(rows=lc))
    shifted=F+1234.;sp,sz=c.probabilities(shifted)
    put('38_constant_score_invariance',dict(scores=F,constant=1234.),dict(original_probabilities=pi,shifted_probabilities=sp,original_log_partition=base['log_partition'],shifted_log_partition=sz,map_before=c.first_maximum(F),map_after=c.first_maximum(shifted),probability_max_difference=float(np.max(np.abs(sp-pi)))))
    raw=np.asarray([[3141,4,5,0],[4,6436,188,3],[5,188,2975,0],[0,3,0,2030]],dtype=int);smooth=raw.copy();smooth[smooth==0]=1;cond=smooth/smooth.sum(axis=1)[:,None];theta=math.sqrt(cond[0,2]*cond[2,0]);sub=np.asarray(pr['tables']['table4']['counts']);subsum=sub[:,2].sum()
    put('39_finkel_penalty_counts',dict(labels=['PER','LOC','ORG','MISC'],symmetric_identical_counts=raw,zero_rule='replace zero entries with1; keep all nonzero counts',subphrase_counts=sub,source_numeric_differences=pr['corrections']),dict(adjusted_counts=smooth,row_totals=smooth.sum(axis=1),conditional_rows=cond,geometric_PER_ORG=theta,two_token_penalty=theta**2,two_token_log_penalty=2*math.log(theta),displayed_subphrase_ORG_column_total=int(subsum),new_conditioned_PER_whole_given_ORG_subphrase=float(sub[0,2]/subsum),paper_stated_fraction_2_over_842=2/842))
    bk=[]
    for block in added['block_order']:
        kernel=np.zeros((16,16));br=[]
        keep=[i for i in range(4) if i not in block]
        for k,y in enumerate(S):
            inds=np.asarray([j for j,z in enumerate(S) if np.array_equal(z[keep],y[keep])]);pp,zz=c.probabilities(F[inds]);kernel[k,inds]=pp
            br.append(dict(state_index=k,candidate_indices=inds,probabilities=pp))
        bk.append(dict(block=block,kernel=kernel,rows=br,stats=kstats(kernel)))
    bfull=bk[0]['kernel']@bk[1]['kernel']
    put('40_block_gibbs_four_pixel',dict(block_order=added['block_order']),dict(blocks=bk,sweep_kernel=bfull,stats=kstats(bfull),A_to_B_probability=float(bfull[named['A'],named['B']]),single_site_sweep_A_to_B=float(K[named['A'],named['B']])))
    result=c.jsonable(dict(schema='mrf-gibbs-2015-fixed-v1',groups=groups))
    if out_dir is not None:
        out=pathlib.Path(out_dir);out.mkdir(parents=True,exist_ok=True)
        (out/'data.json').write_text(json.dumps(D,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
        (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    return result

def qnamed(src):
    return dict(observation=src['spin']['x'],A=src['spin']['named_states']['A'],B=src['spin']['named_states']['B'])

if __name__=='__main__':
    r=build(HERE)
    print('COMPLETE',len(r['groups']),'groups')
    for k in ['09_structural_svm_qp','12_four_pixel_distribution','23_mode_escape','29_nonlocal_ner_distribution']:
        g=r['groups'][k]['outputs']
        print(k,{n:g[n] for n in (['primal','dual','gap','solver_success'] if k.startswith('09') else ['log_partition','map_state','mean_spins'] if k.startswith('12') else ['rows'] if k.startswith('23') else ['local_map_index','map_index','marginal_entity'])})
