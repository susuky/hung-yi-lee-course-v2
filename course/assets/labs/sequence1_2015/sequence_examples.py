"""Forty fixed, fully exposed examples for Spring 2015 Sequence (1).
Run: python sequence_examples.py --output results.json
Every non-historical example is newly calculated for this lesson.
"""
from pathlib import Path
from itertools import product
import argparse
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from sequence_core import *

LAB=Path(__file__).resolve().parent
def build():
    groups=[]
    def add(id,title,pages,inputs,outputs,origin='講義新增、可完整重算的數例',lesson='hmm-crf'):
        groups.append({'id':id,'title':title,'lesson':lesson,'lecture_pdf_pages':pages,
                       'origin':origin,'inputs':inputs,'outputs':outputs})
    def put(id,title,pages,inputs,outputs,origin='講義新增、可完整重算的數例'):
        add(id,title,pages,inputs,outputs,origin,lesson='perceptron-svm')
    # Shared feature representation: emission blocks, transitions, start, end.
    X=onehot([0,1,0],2);gold=np.array([0,0,1]);k=2
    w=pack([[.3,-.2],[-.1,.4]],[[.15,-.25],[.35,.05]],[.2,-.1],[-.05,.1])
    u,a,s,e=scores_from_weights(X,w,k);enum=enumerate_chain(u,a,s,e);fb=forward_backward(u,a,s,e)
    phi=np.array([feature_map(X,y,k)for y in enum['paths']]);fg=feature_map(X,gold,k)
    expected=expected_features(X,fb);base={'X':X,'gold':gold,'k':k,'w':w,
        'weight_order':'emission[label,feature], transition[previous,current], start, end'}
    # 1. Exact original sentence, lowercase word type "the".
    words=['the','dog','ate','the','homework'];vocab=['dog','ate','homework','the'];tags=['D','N','V']
    xx=onehot([vocab.index(t)for t in words],len(vocab));yy=np.array([0,1,2,0,1]);ff=feature_map(xx,yy,3)
    em,tr,st,en=unpack(ff,3,4)
    add('original-feature-counts','The dog ate the homework 的 27 維特徵',[10,21,22,23,24,25,26,27,28],
        {'words':words,'original_first_word':'The','vocabulary_order':vocab,'tag_order':tags,'y':yy,
         'normalization':'沿原課把句首 The 與 the 計入同一詞型'},
        {'emission_counts':em,'transition_counts':tr,'start_counts':st,'end_counts':en,'phi':ff,
         'dimensions':{'emission':12,'transition':9,'start':3,'end':3,'total':27},
         'possible_paths':3**5},'原課句子、原課特徵次數；完整向量依明列順序計算')
    # 2–4: complete 9 / 9 / 1 training multiset.
    v=['n','p','a','c'];tag=['N','P','V','D']
    records=[{'x':['n','c'],'y':['N','V'],'count':9},
             {'x':['p','a'],'y':['P','V'],'count':9},
             {'x':['n','a'],'y':['N','D'],'count':1}]
    ec=np.zeros((4,4));tc=np.zeros((4,5));sc=np.zeros(4)
    for r in records:
        xi=[v.index(z)for z in r['x']];yi=[tag.index(z)for z in r['y']];c=r['count']
        sc[yi[0]]+=c
        for token,label in zip(xi,yi):ec[label,token]+=c
        tc[yi[0],yi[1]]+=c;tc[yi[-1],4]+=c
    ep=ec/ec.sum(axis=1,keepdims=True);tp=tc/tc.sum(axis=1,keepdims=True);sp=sc/sc.sum()
    add('original-hmm-counts','9、9、1 筆資料的每個分母',[13,14,16],
        {'records':records,'vocabulary':v,'tag_order':tag,'transition_columns':tag+['END']},
        {'emission_counts':ec,'transition_counts_including_end':tc,'start_counts':sc,
         'emission_probabilities':ep,'transition_probabilities_including_end':tp,'start_probabilities':sp},
         '原課 9/9/1 局部反例；首字 n/p 與序列邊界為本講義明列的完整化')
    local=np.array([tp[0,2]*ep[2,2],tp[0,3]*ep[3,2]])
    joint=sp[0]*ep[0,0]*local*np.array([tp[2,4],tp[3,4]])
    add('original-hmm-counterexample','沒看過的 N→V,a 為何得分更高',[14,15,16,17],
        {'test_x':['n','a'],'previous_tag':'N','candidate_paths':[['N','V'],['N','D']]},
        {'local_products':local,'joint_probabilities':joint,'conditional_probabilities':joint/joint.sum(),
         'empirical_conditional_counts':[0,1],'decoded':['N','V'],'training_gold':['N','D']},
        '原課 0.45 對 0.1，另計完整化後的 joint 與 conditional')
    factors=np.array([.9*.1,.1*1.])
    add('manual-discriminative-factor','原課把 a,V 因子手動改為 0.1',[38],
        {'transition_factors':[.9,.1],'emission_factors':[.1,1.],
         'note':'0.1 是老師手動設定的示意因子，非某次梯度訓練的結果'},
        {'unnormalized_branch_scores':factors,'normalized_two_branch_probabilities':factors/factors.sum(),
         'winner':'D'},'原課手動改因子；二候選正規化為本講義新增')
    # 5–6: physical PDF 101–102, Mooney transition graph.
    tags4=['PN','V','D','N'];voc4=['Tom','John','Mary','Alice','Jerry','bit','saw','ate','played','hit','gave','the','a','that','cat','dog','bed','pen','apple']
    trans0=np.array([[0,.8,.1,0],[.25,0,.25,0],[0,.05,0,.95],[0,.9,.05,0.]])
    end0=np.array([.1,.5,0,.1]);start4=np.array([.4,.1,.5,0.])
    trans=trans0.copy();end=end0.copy();trans[3]/=1.05;end[3]/=1.05
    emm=np.zeros((4,len(voc4)))
    urns=[['Tom','John','Mary','Alice','Jerry'],['bit','saw','ate','played','hit','gave'],
          ['the','the','the','the','a','a','a','that'],['cat','dog','saw','bed','pen','apple']]
    for j,urn in enumerate(urns):
        for word in urn:emm[j,voc4.index(word)]+=1/len(urn)
    original_path=[0,1,2,3]
    py0=start4[0]*trans0[0,1]*trans0[1,2]*trans0[2,3]*end0[3]
    py=start4[0]*trans[0,1]*trans[1,2]*trans[2,3]*end[3]
    add('mooney-normalization','原圖與正規化版本各算一次',[101,102],
        {'tag_order':tags4,'vocabulary':voc4,'urns':urns,'original_transition':trans0,'original_end':end0,
         'start':start4,'path':original_path},
        {'original_outgoing_sums':trans0.sum(axis=1)+end0,'normalized_transition':trans,
         'normalized_end':end,'normalized_outgoing_sums':trans.sum(axis=1)+end,
         'emission':emm,'original_path_prior':py0,'normalized_path_prior':py},
        '原圖 Noun 三個出邊和為 1.05；本講義選用三項各除 1.05 的正規化版本')
    sentence=['John','saw','the','saw'];ids=[voc4.index(t)for t in sentence]
    with np.errstate(divide='ignore'):
        mu=np.log(emm[:,ids].T);ma=np.log(trans);ms=np.log(start4);me=np.log(end)
    me_enum=enumerate_chain(mu,ma,ms,me);me_fb=forward_backward(mu,ma,ms,me)
    add('mooney-viterbi','John saw the saw 的整張 trellis',[100,101,102,103,104,105,106,107,108],
        {'words':sentence,'unary_log_scores':mu,'transition_log_scores':ma,'start_log_scores':ms,'end_log_scores':me},
        {'viterbi':viterbi(mu,ma,ms,me),'enumeration':me_enum,'forward_backward':me_fb,
         'joint_probability':np.exp(path_score(mu,ma,ms,me,original_path)),
         'observation_probability':np.exp(me_fb['logZ'])})
    gu=np.array([[2.,1.],[0.,0.]]);ga=np.array([[-4.,-4.],[0.,3.]]);gz=np.zeros(2)
    add('greedy-failure','先拿眼前最高分會錯過後面的 3 分',[11],
        {'unary':gu,'transition':ga,'start':gz,'end':gz},
        {'greedy':greedy(gu,ga,gz,gz),'viterbi':viterbi(gu,ga,gz,gz),'enumeration':enumerate_chain(gu,ga,gz,gz)})
    add('shared-chain-paths','三步、兩標籤的八條完整路徑',[28,29,30],
        base,dict(enum,phi=phi,unary=u,transition=a,start=s,end=e,gold_phi=fg))
    add('forward-partition','把所有路徑相加',[31,35,103,104],base,
        {'log_alpha':fb['alpha'],'alpha':np.exp(fb['alpha']),'logZ':fb['logZ'],'Z':np.exp(fb['logZ']),
         'enumerated_Z':np.exp(enum['scores']).sum()})
    add('backward-marginals','每一格和每一條邊的機率',[35,36],base,
        {'log_beta':fb['beta'],'beta':np.exp(fb['beta']),'node_marginals':fb['node_marginals'],
         'edge_marginals':fb['edge_marginals'],'expected_phi':expected,
         'enumerated_expected_phi':enum['probabilities']@phi})
    value,grad,_=crf_nll_gradient(X,gold,w,2)
    fd=five_point_gradient(lambda v:crf_nll_gradient(X,gold,v,2)[0],w)
    add('crf-gradient','12 個權重的 observed−expected',[33,34,35,36],base,
        {'negative_log_likelihood':value,'log_likelihood':-value,'gold_phi':fg,'expected_phi':expected,
         'nll_gradient':grad,'log_likelihood_gradient':-grad,'finite_difference_nll':fd,
         'max_fd_error':np.max(np.abs(fd-grad))})
    centred=phi-expected
    hess=centred.T@(enum['probabilities'][:,None]*centred)
    h=1e-5;hfd=np.column_stack([(crf_nll_gradient(X,gold,w+np.eye(len(w))[j]*h,2)[1]
            -crf_nll_gradient(X,gold,w-np.eye(len(w))[j]*h,2)[1])/(2*h)for j in range(len(w))])
    add('crf-hessian','logZ 的 Hessian 是特徵共變異數',[33,35],
        base,{'hessian':hess,'eigenvalues':np.linalg.eigvalsh(hess),'gradient_difference_hessian':hfd,
              'max_difference':np.max(np.abs(hess-hfd))})
    X2=onehot([1,0,1],2);y2=np.array([1,0,1]);examples=[(X,gold),(X2,y2)]
    v2,g2,_=crf_nll_gradient(X2,y2,w,2);l2=.3
    add('batch-and-regularization','sum、mean 和正則化放在哪裡',[37,55],
        {'examples':[{'X':xx,'y':yy}for xx,yy in examples],'w':w,'l2':l2},
        {'sample_nll':[value,v2],'sample_gradients':np.array([grad,g2]),
         'sum_nll':value+v2,'mean_nll':(value+v2)/2,'sum_gradient':grad+g2,
         'mean_gradient':(grad+g2)/2,'mean_regularized_objective':(value+v2)/2+.5*l2*(w@w),
         'mean_regularized_gradient':(grad+g2)/2+l2*w})
    eta=.2;new=w-eta*grad;nu,na,ns,ne=scores_from_weights(X,new,2);nval,ngrad,_=crf_nll_gradient(X,gold,new,2)
    add('crf-one-update','一次 CRF 更新後每條路徑怎麼變',[37],dict(base,learning_rate=eta),
        {'gradient':grad,'w_after':new,'nll_before':value,'nll_after':nval,
         'paths_before':enum,'paths_after':enumerate_chain(nu,na,ns,ne)})
    # The classroom normalizer question: all exp factors need not be <=1.
    domain=[onehot([0,1,0],2),onehot([1,0,1],2)];joint_phi=np.array([feature_map(xx,yy,2)for xx in domain for yy in product(range(2),repeat=3)])
    joint_scores=joint_phi@w;joint_logZ=logsumexp(joint_scores);jp=np.exp(joint_scores-joint_logZ).reshape(2,8)
    add('global-normalization-question','exp(w)>1 時怎麼形成機率',[29],
        {'finite_x_domain':domain,'all_y':enum['paths'],'w':w},
        {'exp_weights':np.exp(w),'joint_log_normalizer':joint_logZ,'joint_probabilities':jp,
         'p_x':jp.sum(axis=1),'conditional_from_joint':jp/jp.sum(axis=1,keepdims=True),
         'direct_conditional_first_x':enum['probabilities']},
        '原片 48–51 分的全域正規化問答；有限輸入集合數例為本講義新增')
    names=['bias','capitalized','ends_ing','previous_capitalized','next_ends_ing']
    RX=np.array([[1,1,0,0,0],[1,0,0,1,0],[1,1,0,0,1],[1,0,1,1,0]],float)
    ry=np.array([1,0,1,0]);rw=pack([[.1,-.3,.4,.2,-.1],[-.2,.5,-.1,-.1,.3]],[[.1,-.2],[.3,-.1]],[0,.2],[.1,-.1])
    ru,ra,rs,re=scores_from_weights(RX,rw,2)
    add('overlapping-input-features','相鄰詞特徵放進同一個 unary',[39],
        {'words':['Harry','visits','Boston','running'],'feature_names':names,'X':RX,'y':ry,'w':rw,
         'label_order':['OTHER','ENTITY']},
        {'phi':feature_map(RX,ry,2),'unary':ru,'decoded':viterbi(ru,ra,rs,re),'partition':forward_backward(ru,ra,rs,re)})
    # A two-branch graph: each state has one possible successor. Local normalization erases evidence.
    branch=np.array([[0.,-2.,-2.],[0.,2.,2.]])
    local_prob=np.array([.5,.5]);global_prob=softmax(branch.sum(axis=1))
    add('local-normalization-label-bias','只有一個出口時，local softmax 會把證據消掉',[88,89,90],
        {'branch_step_scores':branch,'start_branch_probabilities':[.5,.5],
         'legal_complete_paths':[['r0','i1','b2'],['r3','o4','b5']],
         'outdegree_after_start':[1,1],'branch_evidence':['mismatch','match']},
        {'local_path_probabilities':local_prob,'global_path_scores':branch.sum(axis=1),
         'global_path_probabilities':global_prob,'local_d_probability_d_score':0.},
        '依 Lafferty 2001 label bias 圖的單出口結構另設分數，非論文原訓練數值')
    temp=[]
    for scale in [0.,.5,1.,2.]:
        pp=softmax(enum['scores']*scale)
        temp.append({'weight_scale':scale,'probabilities':pp,'entropy_nats':-float(np.sum(pp*np.log(pp))),
                     'best_path':enum['paths'][int(np.argmax(pp))]})
    add('score-scale-and-probability','相同最高分路徑，機率可以不同',[29,30,43],
        {'paths':enum['paths'],'scores':enum['scores']},temp)
    # Structured perceptron versus CRF versus SVM.
    best=viterbi(u,a,s,e);pg=feature_map(X,best['path'],2)-fg;pw=w-eta*pg
    put('perceptron-one-update','同一筆資料的 hard update',[42,43,44],dict(base,learning_rate=eta),
        {'prediction':best,'gold_phi':fg,'predicted_phi':feature_map(X,best['path'],2),
         'update_direction':-pg,'w_after':pw,'crf_update_direction':-grad,
         'after_prediction':viterbi(*scores_from_weights(X,pw,2))})
    aw=np.zeros_like(w);running=np.zeros_like(w);seen=0;atrace=[]
    for epoch in range(3):
        for i,(xx,yy) in enumerate(examples):
            pred=viterbi(*scores_from_weights(xx,aw,2))['path'];before=aw.copy()
            delta=feature_map(xx,yy,2)-feature_map(xx,pred,2);aw=aw+delta;running+=aw;seen+=1
            atrace.append({'epoch':epoch,'example':i,'prediction':pred,'gold':yy,'w_before':before,
                           'delta':delta,'w_after':aw.copy(),'average_after':running/seen})
    avg=running/seen
    put('averaged-perceptron','六個訓練時點的平均',[42,76],
        {'examples':[{'X':xx,'y':yy}for xx,yy in examples],'initial_w':np.zeros_like(w),'epochs':3,
         'averaging':'每處理一筆資料後的權重皆計入，包含沒有更新的時點'},
        {'trace':atrace,'last_w':aw,'averaged_w':avg,
         'last_predictions':[viterbi(*scores_from_weights(xx,aw,2))['path']for xx,_ in examples],
         'average_predictions':[viterbi(*scores_from_weights(xx,avg,2))['path']for xx,_ in examples]})
    dna='ATTCGGGGAT';dna2='ATTAGGAGAA';mism=[i for i,(a0,b0)in enumerate(zip(dna,dna2))if a0!=b0]
    put('original-dna-loss','DNA 三個錯位',[47,48],
        {'gold':dna,'prediction':dna2},
        {'zero_based_mismatches':mism,'one_based_mismatches':[i+1 for i in mism],
         'hamming_count':len(mism),'hamming_fraction':len(mism)/len(dna),'sequence_zero_one':int(dna!=dna2)},
        '原課兩條 DNA 字串')
    losses=np.array([hamming(gold,y)for y in enum['paths']]);sg=float(w@fg)
    aug=enum['scores']+losses;idx=int(np.argmax(aug));predi=enum['best_index']
    put('structured-hinge-upper-bound','原始錯誤到上界的兩個不等式',[49,50,51,52],
        dict(base,paths=enum['paths'],scores=enum['scores'],losses=losses),
        {'ordinary_prediction':enum['paths'][predi],'loss_augmented_prediction':enum['paths'][idx],
         'gold_score':sg,'actual_loss':losses[predi],
         'first_bound':losses[predi]+enum['scores'][predi]-sg,'hinge':aug[idx]-sg,
         'all_augmented_values':aug,'all_constraint_residual_without_slack':sg-enum['scores']-losses})
    mini_phi=np.array([[1.,0.],[0.,1.],[-1.,-1.]])
    mw=np.array([.4,0]);ml=np.array([0.,1.,2.]);scale_rows=[]
    for scale in [1.,2.,3.,4.]:
        ss=mini_phi@(scale*mw);viol=ml+ss-ss[0]
        scale_rows.append({'scale':scale,'w':scale*mw,'scores':ss,'margin_residuals':-viol,
                           'hinge':float(viol.max()),'norm_squared':float((scale*mw)@(scale*mw)),
                           'argmax':int(np.argmax(ss))})
    put('margin-and-scaling','分類已對，margin 還可能不夠',[52,53],
        {'features':mini_phi,'gold_index':0,'losses':ml,'base_w':mw},scale_rows)
    nw=np.array([.3,-.4]);dx=np.array([.1,.2]);orth=np.array([.04,.03])
    put('regularizer-and-perturbation','同樣的特徵擾動，權重放大兩倍',[54],
        {'w':nw,'delta_phi':dx,'orthogonal_delta_phi':orth},
        {'dot_change':float(nw@dx),'cauchy_bound':float(np.linalg.norm(nw)*np.linalg.norm(dx)),
         'orthogonal_score_change':float(nw@orth),'twice_w_change':float(2*nw@dx),
         'twice_w_bound':float(np.linalg.norm(2*nw)*np.linalg.norm(dx))})
    hv,hg,ho=structured_hinge(X,gold,w,2,l2=.3);hfd=five_point_gradient(lambda z:structured_hinge(X,gold,z,2,l2=.3)[0],w)
    put('svm-subgradient','loss-augmented 路徑決定次梯度',[81,82,83,84,85,86],
        dict(base,l2=.3,learning_rate=.2),
        {'objective':hv,'hinge_without_regularizer':hv-.15*(w@w),'oracle':ho,
         'subgradient':hg,'finite_difference':hfd,'max_fd_error':np.max(np.abs(hfd-hg)),
         'w_after':w-.2*hg})
    probes=np.array([-2.,-.5,0.,.5,2.]);branches=np.c_[np.zeros_like(probes),1-probes,1+probes]
    put('subgradient-at-a-corner','折點上有一整段合法次梯度',[81,82,83,84,85],
        {'function':'max(0,1-w,1+w)','probe_w':probes,'at_w':0.,'subgradient_choices':[-1.,0.,1.]},
        {'branch_values':branches,'function_values':branches.max(axis=1),'subdifferential':[-1.,1.],
         'step_eta':.2,'using_g1_next_w':-.2,'f_before':1.,'f_after_g1_step':1.2,
         'supporting_lines':{str(g):1+g*probes for g in [-1.,0.,1.]}})
    A,b,cons=make_constraints(examples,2);d=len(w);full=solve_qp(A,b,d,2,C=2.)
    put('full-structured-qp','16 個限制全部列出來',[55,56,57,58],
        {'examples':[{'X':xx,'y':yy}for xx,yy in examples],'C':2.,'objective':'.5||w||²+(C/N)sum xi','A':A,'b':b,'constraints':cons},
        full)
    cp=cutting_plane(examples,2,C=2.)
    put('cutting-plane-trace','從空 working set 一刀一刀加',[59,60,61,62,63,64,65,66],
        {'examples':[{'X':xx,'y':yy}for xx,yy in examples],'C':2.,'nonnegativity':'xi>=0 從第一個空 working set 就保留'},
        dict(cp,full_qp_w=full['w'],maximum_w_difference=np.max(np.abs(cp['solution']['w']-full['w']))))
    # One-slack Cartesian product of all per-example alternatives.
    A1=[];b1=[];tuples=[];blocks=[np.arange(i*8,(i+1)*8)for i in range(2)]
    for j0,j1 in product(*blocks):
        A1.append(np.r_[(A[j0,:d]+A[j1,:d])/2,1.]);b1.append((b[j0]+b[j1])/2);tuples.append([int(j0),int(j1)])
    one=solve_qp(np.asarray(A1),np.asarray(b1),d,1,C=2.)
    put('one-slack-equivalence','一個 slack 接住全部樣本的平均違反量',[95],
        {'A':A1,'b':b1,'constraint_pair_indices':tuples,'C':2.,'objective':'.5||w||²+C xi'},
        {'solution':one,'n_slack_solution':full,'maximum_w_difference':np.max(np.abs(one['w']-full['w'])),
         'one_slack':one['xi'][0],'average_n_slack':full['xi'].mean()})
    rs_phi=np.array([[1.,0.],[0.,1.],[0.,2/3]]);rs_w=np.array([2.,1.8]);rs_l=np.array([0.,1.,2.]);rs_s=rs_phi@rs_w
    margin=rs_l+rs_s-rs_s[0];slack=rs_l*(1+rs_s-rs_s[0])
    put('margin-versus-slack-rescaling','兩種 rescaling 會挑不同的對手',[67],
        {'features':rs_phi,'w':rs_w,'gold_index':0,'losses':rs_l},
        {'scores':rs_s,'margin_values':margin,'slack_values':slack,
         'margin_argmax':int(np.argmax(margin)),'slack_argmax':int(np.argmax(slack)),
         'margin_hinge':margin.max(),'slack_hinge':slack.max()})
    put('loss-augmented-viterbi','把 Hamming cost 加在 unary 後再跑一次',[65,66,81,86],
        base,{'ordinary':viterbi(u,a,s,e),'loss_augmented':augmented_decode(X,gold,w,2),
              'enumerated_augmented_scores':aug,'enumerated_best_path':enum['paths'][idx]})
    z01=np.array([int(np.any(y!=gold))for y in enum['paths']]);zscore=enum['scores']+z01;zi=int(np.argmax(zscore))
    put('sequence-loss-oracle','整句 0/1 loss 與逐格 Hamming 的不同對手',[47,58,65,67],
        dict(base,paths=enum['paths'],scores=enum['scores']),
        {'sequence_losses':z01,'hamming_losses':losses,'sequence_augmented_scores':zscore,
         'sequence_oracle':enum['paths'][zi],'hamming_oracle':enum['paths'][idx],
         'sequence_hinge':zscore[zi]-sg,'hamming_hinge':aug[idx]-sg})
    put('unaugmented-zero-weight','少了 loss augmentation，w=0 就會假裝結束',[99],
        {'X':X,'gold':gold,'w':np.zeros_like(w),'k':2},
        {'unaugmented_score_gap':0.,'ordinary_tied_prediction':[0,0,0],
         'prediction_hamming':hamming(gold,[0,0,0]),
         'loss_augmented_hinge':structured_hinge(X,gold,np.zeros_like(w),2)[0]})
    tri=np.array(list(product(range(2),repeat=3)));edges=[(0,1),(1,2),(2,0)]
    costs=np.array([sum(y[i]!=y[j]for i,j in edges)for y in tri],float)
    put('lp-overgenerating-bound','三角形的 3 分 fractional 解',[94],
        {'assignments':tri,'edges':edges,'edge_score':'endpoints differ -> 1, same -> 0'},
        {'integer_scores':costs,'integer_max':costs.max(),'integer_best':tri[costs==costs.max()],
         'relaxed_node_marginals':np.full((3,2),.5),'relaxed_edge_marginals':np.tile([[0,.5],[.5,0]],(3,1,1)),
         'relaxed_score':3.,'integrality_gap':3.-costs.max(),
         'equality_case_two_edges':{'integer_max':2.,'relaxed_max':2.}})
    # Full binary linear program for a global constraint on a chain.
    iu=np.array([[1.2,0.],[.3,.1],[0.,.8],[.2,.7]]);ia=np.array([[.2,-.1],[.1,.15]])
    n=4;K=2;nv=n*K+(n-1)*K*K;obj=np.r_[iu.ravel(),np.tile(ia.ravel(),n-1)];rows=[];lo=[];hi=[]
    def eq(index_values,value):
        r=np.zeros(nv)
        for j,val in index_values:r[j]+=val
        rows.append(r);lo.append(value);hi.append(value)
    for t in range(n):eq([(t*K+j,1)for j in range(K)],1)
    for t in range(n-1):
        for j in range(K):
            eq([(n*K+t*K*K+j*K+h,1)for h in range(K)]+[(t*K+j,-1)],0)
        for h in range(K):
            eq([(n*K+t*K*K+j*K+h,1)for j in range(K)]+[((t+1)*K+h,-1)],0)
    eq([(t*K+1,1)for t in range(n)],1)
    eq([(1,1),((n-1)*K+1,-1)],0)
    opt=milp(-obj,integrality=np.ones(nv),bounds=Bounds(np.zeros(nv),np.ones(nv)),
        constraints=LinearConstraint(np.array(rows),lo,hi),options={'time_limit':10})
    if not opt.success:raise RuntimeError(opt.message)
    ienum=enumerate_chain(iu,ia,np.zeros(K),np.zeros(K));valid=np.array([y.sum()==1 and y[0]==y[-1]for y in ienum['paths']])
    put('integer-global-constraints','四步輸出加兩個全域條件',[92],
        {'unary':iu,'transition':ia,'start':np.zeros(K),'end':np.zeros(K),
         'global_constraints':['number of label 1 = 1','first label = last label'],
         'objective_coefficients':obj,'constraint_matrix':rows,'constraint_rhs':lo},
        {'unconstrained':viterbi(iu,ia,np.zeros(K),np.zeros(K)),
         'valid_paths':ienum['paths'][valid],'valid_scores':ienum['scores'][valid],
         'milp_variables':opt.x,'milp_path':np.argmax(opt.x[:n*K].reshape(n,K),axis=1),
         'milp_score':float(obj@opt.x),'milp_gap':float(opt.mip_gap)})
    beamtrace=[];beam=[([],0.)]
    for t in range(2):
        candidates=[]
        for path,score in beam:
            for label in range(2):
                val=score+gu[t,label]+(gz[label] if t==0 else ga[path[-1],label])
                if t==1:val+=gz[label]
                candidates.append((path+[label],float(val)))
        candidates.sort(key=lambda v:(-v[1],v[0]));beam=candidates[:1]
        beamtrace.append({'step':t,'candidates':candidates,'retained':beam})
    put('beam-undergenerating','beam=1 留在合法集合，卻漏掉最優解',[11,91,94],
        {'unary':gu,'transition':ga,'start':gz,'end':gz,'beam_width':1},
        {'trace':beamtrace,'beam_score':beam[0][1],'exact_score':viterbi(gu,ga,gz,gz)['score'],
         'score_gap':viterbi(gu,ga,gz,gz)['score']-beam[0][1]})
    frames=np.array([[.8,.1],[.7,.3],[.2,.9],[.1,.8]]);seg=np.full((4,5,2),-np.inf);length_weights=np.array([-.15,-.25])
    for begin in range(4):
        for endpos in range(begin+1,min(begin+3,4)+1):
            length=endpos-begin
            seg[begin,endpos]=frames[begin:endpos].sum(axis=0)+length_weights*(length-2)**2
    sa=np.array([[0.,-.2],[-.1,0.]]);sz=np.zeros(2);segmentations=enumerate_segments(4,2,3);ss=[]
    for ss0 in segmentations:
        val=sum(seg[b0,e0,l0]for b0,e0,l0 in ss0)
        val+=sum(sa[ss0[j-1][2],ss0[j][2]]for j in range(1,len(ss0)));ss.append(float(val))
    si=int(np.argmax(ss))
    put('semi-markov-segments','同時決定每段的長度和標籤',[69,70,71,72],
        {'frame_scores':frames,'length_penalty_weights':length_weights,'preferred_length':2,
         'segment_scores':seg,'transition':sa,'start':sz,'end':sz,'maximum_segment_length':3},
        {'dynamic_program':semi_markov(seg,sa,sz,sz,3),'all_segmentations':segmentations,'all_scores':ss,
         'enumerated_best':segmentations[si],'enumerated_best_score':ss[si]})
    p1=np.array([[.8,.2],[.3,.7]]);p2=np.array([[[.95,.05],[.1,.9]],[[.2,.8],[.85,.15]]])
    e1=np.array([[.6,.3,.1],[.1,.3,.6]]);e2=np.array([[[.8,.1,.1],[.2,.7,.1],[.1,.2,.7]],[[.1,.1,.8],[.1,.8,.1],[.7,.2,.1]]])
    ac=.25;mixp=ac*p1[None,:,:]+(1-ac)*p2;mixe=ac*e1[:,None,:]+(1-ac)*e2
    sample_y=np.array([0,1,0,0]);sample_x=np.array([0,2,1,0]);terms=[.5,e1[sample_y[0],sample_x[0]],p1[sample_y[0],sample_y[1]],
        mixe[sample_y[1],sample_x[0],sample_x[1]],mixp[sample_y[0],sample_y[1],sample_y[2]],
        mixe[sample_y[2],sample_x[1],sample_x[2]],mixp[sample_y[1],sample_y[2],sample_y[3]],
        mixe[sample_y[3],sample_x[2],sample_x[3]]]
    put('mixed-order-alpha','原課 α 與原論文 α 的一一對應',[74,75],
        {'P1':p1,'P2':p2,'E1':e1,'E2':e2,'alpha_lecture':ac,'sample_y':sample_y,'sample_x':sample_x,
         'axes_P2':['y[t-2]','y[t-1]','y[t]'],'axes_E2':['y[t]','x[t-1]','x[t]'],
         'initialization':'y0 uniform; x0 uses E1; y1 uses P1; later steps use mixtures'},
        {'alpha_lafferty2001':1-ac,'mixed_transition':mixp,'mixed_emission':mixe,'sample_factors':terms,
         'sample_joint_probability':float(np.prod(terms))},
        '原課一階/二階混合設定；2 標籤 3 觀測的公開小表為本講義新增')
    historical={
      'lafferty2001_ptb':{'source_id':'seqlabel2016-lafferty2001','physical_page':7,
        'models':['HMM','MEMM','CRF','MEMM+','CRF+'],'error_percent':[5.69,6.37,5.55,4.81,4.27],
        'oov_error_percent':[45.99,54.61,48.05,26.99,23.76],
        'condition':'45 tags; 50/50 train/test of 1.1M PTB words; OOV 5.45%; + uses overlapping word tests'},
      'nguyen2007_pos':{'source_id':'seqlabel2016-nguyen2007','physical_page':6,
        'train_sentences':[500,1000,2000,4000,8000],
        'models':['SVMmulti','SVMstruct','M3N','Perceptron','SEARN','CRF','HMM','SLE'],
        'error_percent':[[8.76,6.93,5.77,4.92,4.35],[8.37,6.58,5.75,4.71,4.08],[10.19,7.26,6.34,5.26,4.19],
         [10.16,7.79,6.38,5.39,4.49],[10.49,8.92,7.58,6.44,5.48],[16.53,12.51,9.84,7.76,6.38],
         [23.46,19.95,17.96,17.58,15.87],[7.71,5.93,5.14,4.19,3.67]],
        'metric':'mean across sentences of token-error fraction; each sentence equal weight',
        'condition':'10% held out validation; test about 1600 sentences; linear models; M3N fixed 10 epochs'},
      'tsochantaridis2005_ner':{'source_id':'seqlabel2016-tsochantaridis2005','physical_page':27,
        'models':['HMM','CRF','Perceptron','SVM'],'reported_error_percent':[9.36,5.17,5.94,5.08],
        'condition':'Spanish CoNLL2002; 300-sentence sub-corpus; train/test split not specified in this subsection; 9 BIO tags; degree-2 kernel for Perceptron/SVM',
        'metric':'original Table 2 labels Error and the paragraph says results for zero-one loss; no extra denominator is inferred'}}
    put('historical-tables','三個原典實驗各自的比較條件',[75,76,90],
        {'source_tables':historical},
        {'ptb_error_reduction_hmm_to_crfplus_pp':5.69-4.27,'ptb_relative_reduction':(5.69-4.27)/5.69,
         'ner_order_by_reported_error':['SVM','CRF','Perceptron','HMM'],
         'ner_crf_vs_perceptron_difference_pp':5.94-5.17},'原典表格轉錄與差值重算')
    errors=np.array([1,2]);lengths=np.array([2,8]);C=2.;N=2
    put('metrics-and-objective-conventions','先寫清楚分母，再比較數字',[37,55,76,95],
        {'sentence_errors':errors,'sentence_lengths':lengths,'C':C,'N':N,'w':full['w'],'xi':full['xi']},
        {'mean_sentence_token_error':float(np.mean(errors/lengths)),
         'pooled_token_error':float(errors.sum()/lengths.sum()),'whole_sentence_error':float(np.mean(errors>0)),
         'half_norm_plus_C_over_N_sum':.5*(full['w']@full['w'])+C/N*full['xi'].sum(),
         'lambda_in_lambda_half_norm_plus_mean_loss':1/C,
         'equivalent_objective_divided_by_C':(.5*(full['w']@full['w'])+C/N*full['xi'].sum())/C})
    assert len(groups)==40,len(groups)
    return {'title':'Sequence (1), Spring 2015 — forty fixed examples','format_version':1,
        'indexing':'0 based in arrays; original PDF pages 1 based',
        'dtype':'float64','groups':groups}
def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=LAB/'results.json');a=p.parse_args()
    r=build();write_json(a.output,r)
    print('wrote',a.output,'groups',len(r['groups']))
    for g in r['groups']:
        print(g['id'])
if __name__=='__main__':main()
