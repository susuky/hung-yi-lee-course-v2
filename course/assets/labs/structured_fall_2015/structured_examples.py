"""Rebuild all 48 explicitly supplied teaching examples."""
from pathlib import Path
import json,itertools,math
import numpy as np
import structured_core as C

HERE=Path(__file__).resolve().parent
SOURCE_PAGE_MAP={1: ['mlds2015-structured-introduction-v2', [5, 8, 10, 17]], 2: ['mlds2015-structured-svm-v7', [31, 32]], 3: ['mlds2015-structured-introduction-v2', [8, 9]], 4: ['mlds2015-structured-introduction-v2', [10, 11]], 5: ['mlds2015-structured-introduction-v2', [12, 13]], 6: ['mlds2015-structured-introduction-v2', [14]], 7: ['mlds2015-structured-introduction-v2', [14, 16]], 8: ['mlds2015-structured-introduction-v2', [20, 21]], 9: ['mlds2015-structured-introduction-v2', [20, 21]], 10: ['mlds2015-structured-svm-v7', [9]], 11: ['mlds2015-structured-svm-v7', [9]], 12: ['mlds2015-structured-introduction-v2', [4]], 13: ['mlds2015-structured-linear', [3, 8]], 14: ['mlds2015-structured-linear', [8]], 15: ['mlds2015-structured-introduction-v2', [20, 21]], 16: ['mlds2015-structured-linear', [14, 15, 16, 17, 18]], 17: ['mlds2015-structured-linear', [14, 15, 16, 17, 18, 19, 20]], 18: ['mlds2015-structured-svm-v7', [24]], 19: ['mlds2015-structured-linear', [14, 19]], 20: ['mlds2015-structured-linear', [21, 22, 24]], 21: ['mlds2015-structured-linear', [19, 20, 21, 22, 23, 24, 25]], 22: ['mlds2015-structured-svm-v7', [9]], 23: ['mlds2015-structured-svm-v7', [9]], 24: ['mlds2015-structured-svm-v7', [66, 67]], 25: ['mlds2015-structured-svm-v7', [24, 25, 26, 27, 28]], 26: ['mlds2015-structured-svm-v7', [61, 62, 63, 64]], 27: ['mlds2015-structured-svm-v7', [30, 31, 32, 33, 34, 35, 36]], 28: ['mlds2015-structured-svm-v7', [37]], 29: ['mlds2015-structured-svm-v7', [35, 36]], 30: ['mlds2015-structured-svm-v7', [39, 40]], 31: ['mlds2015-structured-svm-v7', [39, 40]], 32: ['mlds2015-structured-svm-v7', [42, 43, 44, 45, 46, 47, 48]], 33: ['mlds2015-structured-svm-v7', [50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64]], 34: ['mlds2015-structured-svm-v7', [50]], 35: ['mlds2015-structured-svm-v7', [57, 58, 59, 64]], 36: ['mlds2015-structured-svm-v7', [50]], 37: ['mlds2015-structured-svm-v7', [66, 67, 68]], 38: ['mlds2015-structured-svm-v7', [69]], 39: ['mlds2015-structured-svm-v7', [27, 28, 34]], 40: ['mlds2015-structured-svm-v7', [73]], 41: ['mlds2015-structured-svm-v7', [71, 72]], 42: ['mlds2015-structured-svm-v7', [71, 72, 73]], 43: ['mlds2015-structured-svm-v7', [73]], 44: ['mlds2015-structured-svm-v7', [71]], 45: ['mlds2015-structured-svm-v7', [71]], 46: ['mlds2015-structured-svm-v7', [50]], 47: ['mlds2015-structured-svm-v7', [9, 50]], 48: ['mlds2015-structured-svm-v7', [71, 72, 73]]}
def build(out_dir=None,data=None):
    d=json.loads((HERE/'data.json').read_text(encoding='utf-8')) if data is None else data
    groups={}
    def add(n,slug,title,lesson,pages,inputs,outputs,origin='new teaching inputs'):
        lecture_source,pages=SOURCE_PAGE_MAP[n]
        groups[f'{n:02}-{slug}']={'id':n,'title':title,'lesson':lesson,'lecture_pdf_source':lecture_source,'lecture_pdf_pages':pages,'origin':origin,'inputs':C.jsonable(inputs),'outputs':C.jsonable(outputs)}
    a=d['counts'];small=C.boxes(a['width'],a['height'])
    add(1,'output-space-counts','將輸出空間逐項數清楚','introduction',[5,6,9,10,11,12],a,{'small_boxes':small,'small_box_count':len(small),'lecture_box_count':math.comb(a['lecture_width']+1,2)*math.comb(a['lecture_height']+1,2),'nonempty_summaries':2**a['sentences']-1,'label_sequences':a['labels']**a['tokens'],'rankings':math.factorial(a['documents'])})
    a=d['box_example'];bs=a['boxes'];mat=np.array([[C.iou(x,y)for y in bs]for x in bs]);ov=np.array([C.iou(x,a['gold'])for x in bs])
    add(2,'iou-nms-six-boxes','六個框的交聯比、定位損失與抑制','introduction',[6,7,8],a,{'areas':[C.area(x)for x in bs],'IoU_matrix':mat,'gold_IoU':ov,'localization_loss':1-ov,'nms':C.nms(bs,a['scores'],a['nms_threshold'])})
    a=d['summary'];add(3,'extractive-summary-all-subsets','六句摘要的全部六十四個子集合','introduction',[9,10],a,C.summaries(**a))
    a=d['retrieval'];rows=[]
    for p in itertools.permutations(range(len(a['document_ids']))):
        products=[a['position_weights'][j]*a['relevance'][k]for j,k in enumerate(p)]
        rows.append({'order':p,'document_ids':[a['document_ids'][k]for k in p],'weighted_terms':products,'score':sum(products)})
    add(4,'retrieval-all-rankings','文件編號與排序分數','introduction',[11,12],a,{'candidates':rows,'best_index':C.first_max([r['score']for r in rows])})
    a=d['joint'];j=C.array(a['table']);row=j[a['query_x']];px=row.sum();temp=[]
    for t in a['temperatures']:temp.append({'temperature':t,'scaled_scores':C.array(a['scores'])/t,'logZ':C.logsumexp(C.array(a['scores'])/t),'probabilities':C.softmax(C.array(a['scores'])/t),'best':C.first_max(a['scores'])})
    add(5,'joint-conditional-softmax','固定輸入的聯合分布、條件分布與溫度','introduction',[13],a,{'P_x':j.sum(axis=1),'selected_joint_row':row,'selected_P_x':px,'conditional':row/px,'joint_best':C.first_max(row),'conditional_best':C.first_max(row/px),'temperatures':temp})
    a=d['classification'];v=C.array(a['network_output']);eye=np.eye(len(v));s=-((eye-v)**2).sum(axis=1)
    add(6,'onehot-negative-distance','負平方距離與 one-hot 分類','introduction',[14,15],a,{'targets':eye,'coordinate_squared_errors':(eye-v)**2,'scores':s,'equivalent_scores':-1+2*v-v@v,'best':C.first_max(s),'network_argmax':C.first_max(v)})
    a=d['candidate_network'];out=C.nonlinear_candidate(a['theta'],a['x'],a['yfeatures'])
    add(7,'pairwise-neural-score','對每個輸入輸出配對算完整神經分數','introduction',[14,15],a,out)
    a=d['hmm'];ho=C.hmm(**a)
    add(8,'hmm-eight-paths','HMM 八條路徑、求和與最大化','introduction',[16,17],a,{k:v for k,v in ho.items()if k!='EM'})
    em=ho['EM'];after=C.hmm(em['pi'],em['A'],em['B'],a['observations'])
    add(9,'hmm-one-em-step','用全部路徑責任值做一次 HMM EM','introduction',[16,17],a,{'before_likelihood':ho['likelihood'],'gamma':ho['gamma'],'xi':ho['xi'],'EM':em,'after_model':{'pi':em['pi'],'A':em['A'],'B':em['B']},'after_likelihood':after['likelihood'],'after_paths':after['paths'],'log_likelihood_gain':math.log(after['likelihood'])-math.log(ho['likelihood'])})
    a=d['selective'];variants=[]
    for weights in [[1,0,0,0],[0,1,1,1]]:
        b={**a,'weights':weights};variants.append({'weights':weights,'result':C.selective_search(**b)})
    add(10,'four-region-selective-search','四個區域的每次相似度與合併','introduction',[6,7,8],{'primary':a,'additional_weights':[[1,0,0,0],[0,1,1,1]]},{'primary':C.selective_search(**a),'variants':variants},'new small regions following linked Uijlings equations; histogram dimensions reduced to 3/2 bins')
    a=d['coverage'];mat=np.array([[C.iou(g,b)for b in a['proposals']]for g in a['gold_boxes']]);rows=[]
    for n in a['prefix_sizes']:
        best=mat[:,:n].max(axis=1);abos={str(k):float(best[np.array(a['gold_classes'])==k].mean())for k in sorted(set(a['gold_classes']))}
        rows.append({'proposals':n,'best_per_object':best,'ABO_by_class':abos,'MABO':float(np.mean(list(abos.values()))),'pooled_object_ABO':float(best.mean()),'recall_strictly_above_threshold':float(np.mean(best>a['recall_threshold']))})
    add(11,'proposal-coverage-abo','逐物件最大重疊與逐類平均','introduction',[6,7,8],a,{'IoU_matrix':mat,'prefix_evaluations':rows})
    a=d['energy'];E=C.array(a['E']);g=a['gold'];beta=a['beta'];p=C.softmax(-beta*E);one=np.eye(len(E))[g];wrong=[i for i in range(len(E))if i!=g]
    hvals=np.array([0 if i==g else a['margin']+E[g]-E[i]for i in range(len(E))]);i=C.first_max(hvals)
    add(12,'energy-and-negative-phase','只壓低正例與完整負相期望','introduction',[20],a,{'probabilities':p,'nll':float(beta*E[g]+C.logsumexp(-beta*E)),'nll_gradient_by_energy':beta*(one-p),'positive_squared_energy':float(E[g]**2),'positive_squared_gradient':2*E[g]*one,'margin_candidates':hvals,'margin_oracle':i,'margin_hinge':float(max(0,hvals[i])),'collapsed_energies':np.zeros_like(E),'collapsed_positive_square':0.,'collapsed_probabilities':np.full(len(E),1/len(E)),'collapsed_nll':math.log(len(E))})
    a=d['chain'];ch=C.chain(**a)
    add(13,'chain-joint-features','八條標籤路徑的十二維聯合特徵','linear',[6,7,8],a,{'candidate_order':[r['labels']for r in ch['candidates']],'features':ch['features'],'candidates':ch['candidates'],'dimension':len(a['theta'])})
    add(14,'viterbi-complete-table','每一格都保留前驅的 Viterbi','linear',[6,7,8,9],a,{k:ch[k]for k in ['unary','dp','dp_trace','terminal_scores','best_path','best_score','enumerated_best_index','scores']})
    add(15,'forward-backward-marginals','同一組分數的求和路徑與邊際','linear',[6,7,8,9],a,{k:ch[k]for k in ['log_forward','forward_terms','log_backward','backward_terms','logZ','probabilities','node_marginal','edge_marginal','expected_features']})
    pred=ch['enumerated_best_index'];delta=ch['gold_phi']-ch['features'][pred];new=C.array(a['theta'])+delta;afterch=C.chain(a['X'],new,a['K'],a['gold'])
    add(16,'perceptron-first-chain-update','從錯誤整條路徑扣回特徵','linear',[10,11,12,13,14,15,16,17,18],a,{'prediction_index':pred,'prediction':ch['candidates'][pred]['labels'],'gold_index':ch['gold_index'],'gold_features':ch['gold_phi'],'predicted_features':ch['features'][pred],'delta':delta,'theta_before':a['theta'],'theta_after':new,'scores_before':ch['scores'],'scores_after':afterch['scores'],'prediction_after':afterch['best_path']})
    a=d['perceptron'];pt=C.perceptron(a['features'],a['golds'],a['epochs'],a['w0'])
    diffs=np.array([C.array(p)[g]-C.array(p)[y]for p,g in zip(a['features'],a['golds'])for y in range(len(p))if y!=g]);u=C.array(a['separator']);u=u/np.linalg.norm(u);margin=float((diffs@u).min());R2=float((diffs**2).sum(axis=1).max())
    add(17,'separable-perceptron-trace','可分資料的每次預測與平均參數','linear',[13,14,15,16,17,18,19],a,{**pt,'all_gold_wrong_differences':diffs,'unit_separator':u,'margin_delta':margin,'R_squared':R2,'mistake_bound':R2/margin**2})
    a=d['cycle'];add(18,'nonseparable-cycle','兩筆互相衝突的標籤形成循環','linear',[19],a,C.perceptron(**a))
    a=d['collision'];add(19,'feature-collision-zero-update','預測錯誤而特徵差為零','linear',[13,14,15,16,17,18,19],a,C.perceptron(**a))
    a=d['angle'];u=C.array(a['separator']);u/=np.linalg.norm(u);w=np.zeros(len(u));rows=[];Ds=C.array(a['differences']);R2=float((Ds**2).sum(axis=1).max());delta=float((Ds@u).min())
    for k,diff in enumerate(Ds,1):
        old=w.copy();w+=diff;norm=float(np.linalg.norm(w));rows.append({'update':k,'before':old,'difference':diff,'cross_term':float(old@diff),'after':w.copy(),'u_dot_w':float(u@w),'norm_squared':float(w@w),'cosine':float(u@w/norm),'lower_bound':math.sqrt(k)*delta/math.sqrt(R2),'predicted_wrong_before':bool(old@diff<=C.TIE_ATOL)})
    add(20,'angle-can-decrease','正確的收斂下界允許夾角暫時變差','linear',[20,21,22,23,24,25,26],a,{'updates':rows,'margin_delta':delta,'R_squared':R2,'bound':R2/delta**2})
    a=d['perceptron'];proof=[];u=C.array(a['separator']);u/=np.linalg.norm(u)
    for t in pt['trace']:
        if t['nonzero_change']:
            before=C.array(t['before']);di=C.array(t['delta']);after=C.array(t['after'])
            proof.append({'sample':t['sample'],'before_norm_squared':float(before@before),'twice_cross':float(2*before@di),'difference_norm_squared':float(di@di),'after_norm_squared':float(after@after),'separator_progress':float(u@di)})
    scale=d['angle']['scale'];scaled=C.perceptron([(scale*C.array(p)).tolist()for p in a['features']],a['golds'],a['epochs'],a['w0'])
    diffs=np.array([C.array(p)[g]-C.array(p)[y]for p,g in zip(a['features'],a['golds'])for y in range(len(p))if y!=g]);sep=C.array(a['separator']);sep/=np.linalg.norm(sep);delta=float((diffs@sep).min());R2=float((diffs**2).sum(axis=1).max())
    add(21,'separation-bound-and-scale','範數平方展開與縮放不變的錯誤界','linear',[20,21,22,23,24,25,26],{'perceptron':a,'scale':scale},{'proof_updates':proof,'delta':delta,'R_squared':R2,'bound':R2/delta**2,'scaled_delta':scale*delta,'scaled_R_squared':scale**2*R2,'scaled_bound':scale**2*R2/(scale*delta)**2,'original_trace':pt,'scaled_trace':scaled})
    a=d['beam'];full=C.chain(a['X'],a['theta'],a['K'])
    add(22,'beam-search-misses-best','局部保留最高分會錯過完整路徑','linear',[6,7,8,9],a,{'exact':full,'beams':[C.beam_chain(a['X'],a['theta'],a['K'],b)for b in a['widths']]})
    a=d['rectangle'];add(23,'rectangle-branch-and-bound','六十個矩形的可容許上界搜索','linear',[6,7,8,9],a,C.rectangle_search(**a),'new finite rectangular search; lecture SVM p9 names branch-and-bound')
    a=d['multiclass'];x=C.array(a['x']);W=C.array(a['weights']);phi=np.array([np.kron(np.eye(len(W))[k],x)for k in range(len(W))]);scores=phi@W.ravel()
    add(24,'multiclass-block-features','每個類別占一塊聯合特徵','linear',[2,3,4,5],a,{'block_features':phi,'theta':W.ravel(),'scores':scores,'classwise_dot_products':W@x,'prediction':C.first_max(scores)})
    a=d['qp'];rows=[]
    for w in [np.zeros(2),np.array([1.,0.]),C.array(a['w'])]:
        rr=[]
        for phi,g in zip(a['features'],a['golds']):
            scores=C.array(phi)@w;pred=C.first_max(scores);rr.append({'scores':scores,'prediction':pred,'gold':g,'Cn_without_task_loss':float(scores.max()-scores[g]),'correct':pred==g})
        rows.append({'w':w,'examples':rr,'sum_Cn':sum(t['Cn_without_task_loss']for t in rr)})
    add(25,'zero-weight-zero-surrogate','零參數讓未加任務損失的目標等於零','svm',[23,24,25,26,27,28],{'qp_examples':a,'weights':[[0,0],[1,0],a['w']]},{'cases':rows})
    a=d['lecture_loss_augmented'];aug=C.array(a['candidate_augmented_scores']);loss=C.array(a['candidate_losses']);raw=aug-loss
    add(26,'lecture-loss-augmented-six-boxes','原課六個框的原分數與加損失分數','svm',[61,62,63,64],a,{'derived_raw_scores':raw,'raw_best':C.first_max(raw),'loss_augmented_best':C.first_max(aug),'original_gold_score_available':False},'lecture numbers; raw scores recovered by augmented minus displayed loss; no invented gold score')
    a=d['hinge']
    for n,mode,slug,title in [(27,'margin','margin-rescaling-gradient','Margin rescaling 的最違反候選與梯度'),(28,'slack','slack-rescaling-gradient','Slack rescaling 會改變候選排序')]:
        ho=C.hinge(a['features'],a['gold'],a['w'],a['losses'],mode);fd=C.five_point(lambda w:C.hinge(a['features'],a['gold'],w,a['losses'],mode)['hinge'],a['w'])
        add(n,slug,title,'svm',[29,30,31,32,33,34,35,36],a,{**ho,'five_point_gradient':fd,'gradient_abs_error':np.abs(fd-ho['gradient'])})
    a=d['hinge_task_counterexample'];cases=[]
    for w in a['weights']:
        h=C.hinge(a['features'],a['gold'],w,a['losses']);pred=C.first_max(h['scores']);cases.append({'w':w,'hinge':h,'prediction':pred,'task_loss':a['losses'][pred]})
    add(29,'hinge-versus-task-loss','上界下降但任務錯誤增加的完整反例','svm',[32,33,34,35],a,{'cases':cases})
    a=d['qp'];ro=C.regularized(a['features'],a['golds'],a['w'],a['losses'],a['C']);fd=C.five_point(lambda w:C.regularized(a['features'],a['golds'],w,a['losses'],a['C'])['objective'],a['w'])
    add(30,'regularized-full-objective','三筆資料的正則化目標與完整次梯度','svm',[37,38,39],a,{**ro,'five_point_gradient':fd,'gradient_abs_error':np.abs(fd-ro['gradient'])})
    N=len(a['features']);w=C.array(a['w']);gi=ro['individual_hinge_gradients'];sg=w+N*a['C']*gi;mg=w+a['C']*gi
    add(31,'sum-and-mean-stochastic-gradients','抽一筆時把總和與平均的係數寫完整','svm',[38,39,40],a,{'individual_hinge_gradients':gi,'full_sum_gradient':ro['gradient'],'sum_objective_single_sample_estimators':sg,'sum_estimator_expectation':sg.mean(axis=0),'full_mean_gradient':w+a['C']*gi.mean(axis=0),'mean_objective_single_sample_estimators':mg,'mean_estimator_expectation':mg.mean(axis=0),'sampling_probabilities':np.full(N,1/N)})
    D,l,g,labs=C.make_constraints(a['features'],a['golds'],a['losses']);sol=C.solve_dual_qp(D,l,g,np.full(N,a['C']))
    add(32,'all-constraint-n-slack-qp','全部九條限制與對偶 KKT','svm',[41,42,43,44,45,46,47,48],a,{'D':D,'loss':l,'groups':g,'constraint_labels':labs,'solution':sol})
    cp=C.cutting_plane(a['features'],a['golds'],a['losses'],a['C'])
    add(33,'cutting-plane-all-rounds','從空 working set 到完整停止判定','svm',[46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,65],a,cp)
    one=C.one_slack(a['features'],a['golds'],a['losses'],a['C'])
    add(34,'one-slack-full-tuples-qp','二十七個整批輸出 tuple 的單一 slack','svm',[46,47,48,49],a,{**one,'n_slack_solution':sol,'weight_difference':one['solution']['w']-sol['w'],'objective_difference':one['solution']['primal']-sol['primal']},'new example of linked DivMCuts/one-slack convention; C_one=N*C_n')
    epsruns=[]
    for eps in a['epsilon_values']:
        run=C.cutting_plane(a['features'],a['golds'],a['losses'],a['C'],eps);last=run['trace'][-1];full=last['full_objective'];epsruns.append({'epsilon':eps,'run':run,'full_objective':full,'restricted_objective':run['final']['primal'],'optimal_objective':sol['primal'],'full_minus_optimal':full-sol['primal'],'bound_C_N_epsilon':a['C']*N*eps})
    add(35,'epsilon-stopping-bound','容差停止後完整目標與受限目標','svm',[47,48,50,51,55,57,58,59,60],a,{'runs':epsruns})
    a=d['diverse'];ch=C.chain(**d['chain']);seqs=[r['labels']for r in ch['candidates']];gold=d['chain']['gold'];loss=np.array([sum(k!=z for k,z in zip(seq,gold))for seq in seqs]);aug=loss+ch['scores'];selected=[];steps=[]
    for t in range(a['maximum_candidates']):
        mask=[i not in selected and all(sum(x!=y for x,y in zip(seqs[i],seqs[j]))>=a['minimum_hamming']for j in selected)for i in range(len(seqs))]
        ids=[i for i,m in enumerate(mask)if m]
        if not ids:break
        j=ids[C.first_max(aug[ids])];steps.append({'step':t,'feasible':mask,'selected':j,'scores':aug,'distances_to_previous':[[sum(x!=y for x,y in zip(seq,seqs[k]))for k in selected]for seq in seqs]});selected.append(j)
    k=a['feedback_K'];mean=a['feedback_K_mean'];factor=1+a['feedback_scale']*(k-mean)/max(k,mean)
    add(36,'diverse-cut-oracles','保留最違反解再加入不同路徑','svm',[49],{'chain':d['chain'],'diversity':a,'loss':'count of mismatched labels'},{'sequences':seqs,'losses':loss,'loss_augmented_scores':aug,'steps':steps,'selected':selected,'first_is_exact_MAP':selected[0]==C.first_max(aug),'lambda_feedback_factor':factor},'new exact distance-constrained selection; linked DivMCuts MAP-retention principle and its feedback factor are stated separately')
    a=d['multiclass'];x=C.array(a['x']);W=C.array(a['weights']);phi=np.array([np.kron(np.eye(len(W))[k],x)for k in range(len(W))]);h=C.hinge(phi,a['gold'],W.ravel(),a['loss_matrix'][a['gold']])
    add(37,'asymmetric-multiclass-loss','狗錯成貓與錯成巴士的不同 margin','svm',[66,67,68,69,70],a,{'block_features':phi,**h,'gradient_matrix':h['gradient'].reshape(W.shape)})
    a=d['binary'];w1,w2,x,shift=[C.array(a[k])for k in ['w1','w2','x','common_shift']];v=w1-w2;mu=(w1+w2)/2
    add(38,'binary-reduction-and-regularizer','二類參數相減與四分之一正則項','svm',[70],a,{'v':v,'mean_offset':mu,'original_scores':[w1@x,w2@x],'shifted_scores':[(w1+shift)@x,(w2+shift)@x],'score_difference':float(v@x),'centered_w1':v/2,'centered_w2':-v/2,'original_regularizer':.5*float(w1@w1+w2@w2),'minimal_regularizer':.25*float(v@v),'offset_penalty':float(mu@mu),'positive_class_unit_margin_hinge':max(0.,1-float(v@x))})
    a=d['kink'];rows=[{'w':w,**C.hinge(a['features'],a['gold'],[w],a['losses'])}for w in a['grid']]
    add(39,'hinge-kinks-and-subgradients','折角上的兩個活躍候選與次梯度集合','svm',[27,28,37,38,39],a,{'evaluations':rows,'tie_weight':-.25,'active_gradient_endpoints':[-1,1],'convex_combinations':[{'weight_on_plus':t,'subgradient':2*t-1}for t in [0,.25,.5,.75,1]]})
    a=d['candidate_network'];nh=C.nonlinear_hinge(a['theta'],a['x'],a['yfeatures'],a['gold'],a['losses'],'max');fd=C.five_point(lambda z:C.nonlinear_hinge(z,a['x'],a['yfeatures'],a['gold'],a['losses'],'max')['loss'],a['theta']);new=C.array(a['theta'])-a['eta']*nh['gradient']
    add(40,'nonlinear-max-hinge','十一參數配對網路的最大 hinge 反傳','svm',[73,74,75],a,{**nh,'five_point_gradient':fd,'gradient_abs_error':np.abs(fd-nh['gradient']),'theta_after':new,'after':C.nonlinear_hinge(new,a['x'],a['yfeatures'],a['gold'],a['losses'],'max')})
    a=d['chain_network'];cn=C.chain_network(a['theta'],a['X'],a['K'],a['gold'],a['loss_weight'],a['reg']);fd=C.five_point(lambda z:C.chain_network(z,a['X'],a['K'],a['gold'],a['loss_weight'],a['reg'])['objective'],a['theta']);new=C.array(a['theta'])-a['eta']*cn['gradient']
    add(41,'joint-chain-network-hinge','十八參數鏈模型回到特徵網路的全部梯度','svm',[71,72,73],a,{**cn,'five_point_gradient':fd,'gradient_abs_error':np.abs(fd-cn['gradient']),'theta_after':new,'after':C.chain_network(new,a['X'],a['K'],a['gold'],a['loss_weight'],a['reg'])},'new fully implemented teaching example; DNSVM2015 sequence experiment held previous layers fixed')
    a=d['chain'];cr=C.chain(**a);fd=C.five_point(lambda z:C.chain(a['X'],z,a['K'],a['gold'])['nll'],a['theta']);hfd=np.array([C.five_point(lambda z,j=j:C.chain(a['X'],z,a['K'],a['gold'])['nll_gradient'][j],a['theta'])for j in range(len(a['theta']))])
    add(42,'crf-logpartition-gradient-hessian','完整配分函數、期望梯度與共變異 Hessian','svm',[71,72,73],a,{**cr,'five_point_gradient':fd,'five_point_hessian':hfd,'gradient_abs_error':np.abs(fd-cr['nll_gradient']),'hessian_abs_error':np.abs(hfd-cr['nll_hessian']),'hessian_eigenvalues':np.linalg.eigvalsh(cr['nll_hessian'])})
    a=d['candidate_network'];nh=C.nonlinear_hinge(a['theta'],a['x'],a['yfeatures'],a['gold'],a['losses'],'sum');fd=C.five_point(lambda z:C.nonlinear_hinge(z,a['x'],a['yfeatures'],a['gold'],a['losses'],'sum')['loss'],a['theta']);mh=C.nonlinear_hinge(a['theta'],a['x'],a['yfeatures'],a['gold'],a['losses'],'max')
    add(43,'nonlinear-sum-hinges','Liao 原文的逐候選 hinge 總和','svm',[73,74,75],a,{**nh,'five_point_gradient':fd,'gradient_abs_error':np.abs(fd-nh['gradient']),'max_hinge_value':mh['loss'],'max_hinge_gradient':mh['gradient'],'sum_minus_max_gradient':nh['gradient']-mh['gradient']})
    a=d['latent'];args={k:a[k]for k in ['observations','emission','word_transition','word_prior','weights']};ls=C.latent_segments(**args);alt=C.latent_segments(**{**args,'weights':a['alternative_weights']})
    gi=[i for i,r in enumerate(ls['candidates'])if tuple(r['words'])==tuple(a['gold_words'])]
    add(44,'latent-generative-alignment-features','固定生成模型與可變的潛在切點','svm',[71],a,{'before':ls,'alternative':alt,'gold_candidate_indices':gi,'gold_completion_before':gi[C.first_max([ls['candidates'][i]['score']for i in gi])],'gold_completion_alternative':gi[C.first_max([alt['candidates'][i]['score']for i in gi])]},'new two-word finite toy; source Zhang2013 uses generative HMM log-likelihood features and latent alignment')
    a=d['qp'];D,l,g,labs=C.make_constraints(a['features'],a['golds'],a['losses']);solp=C.solve_dual_qp(D,l,g,np.full(len(a['features']),a['C']),a['prior'])
    add(45,'prior-centered-structured-qp','把參數先驗移到 QP 的右側','svm',[71],a,{'D':D,'loss':l,'groups':g,'labels':labs,'shifted_rhs':l-D@C.array(a['prior']),'solution':solp,'zero_prior_solution':sol})
    w=C.array(a['oracle_w']);ind=[];chosen=[]
    for n,(phi,gold,loss)in enumerate(zip(a['features'],a['golds'],a['losses'])):
        phi=C.array(phi);val=C.array(loss)-(phi[gold]-phi)@w;j=C.first_max(val);chosen.append(j);ind.append({'sample':n,'values':val,'oracle':j,'max_value':float(val[j])})
    tuples=[]
    for ys in itertools.product(*[range(len(p))for p in a['features']]):
        Ds=np.mean([C.array(p)[g]-C.array(p)[y]for p,g,y in zip(a['features'],a['golds'],ys)],axis=0);loss=float(np.mean([ll[y]for ll,y in zip(a['losses'],ys)]))
        tuples.append({'labels':ys,'D_average':Ds,'loss_average':loss,'violation_without_slack':float(loss-Ds@w)})
    j=C.first_max([t['violation_without_slack']for t in tuples])
    add(46,'one-slack-separation-factorization','整批最違反 tuple 的可分解 oracle','svm',[49],a,{'w':w,'individual':ind,'chosen_tuple':chosen,'factorized_maximum':float(np.mean([z['max_value']for z in ind])),'all_tuples':tuples,'enumerated_best':j,'enumerated_maximum':tuples[j]['violation_without_slack']})
    a=d['vision_source'];changes=[]
    for name,pair in a['divmcuts'].items():
        before,after=pair;changes.append({'name':name,'before':before,'after':after,'absolute_decrease':before-after,'relative_decrease_percent':100*(before-after)/before})
    best=a['rcnn_v1_table2']['FT_fc7'];base=a['rcnn_v1_table2']['DPM_HOG']
    add(47,'vision-source-table-arithmetic','視覺原表的版本、百分點與相對改善','svm',[6,8,49],a,{'tables':a,'divmcuts_changes':changes,'rcnn_voc2007':{'baseline':base,'result':best,'percentage_points':best-base,'relative_percent':100*(best-base)/base},'colour':{'grayscale':a['rcnn_v1_colour'][0],'RGB':a['rcnn_v1_colour'][1],'percentage_points':a['rcnn_v1_colour'][1]-a['rcnn_v1_colour'][0]}},'historical source values with table-specific conditions')
    a=d['asr_source'];t=a['tang2010']['tables'];hmm=np.array(t['table1']['values']);svm=np.array(t['table2']['values']);comparisons=[];zt=a['zhang2013']['tables'];nt=a['dnsvm2015']['tables'];lt=a['liao2015']['tables']['table1']
    for name,before,after,kind in [('Tang best HMM vs best SSVM',float(hmm.max()),float(svm.max()),'accuracy'),('Zhang AURORA2',zt['II']['rows'][0]['values'][-1],zt['II']['rows'][-1]['values'][-1],'error'),('Zhang AURORA4 VTS',zt['V']['rows'][0]['values'][-1],zt['V']['rows'][-1]['values'][-1],'error'),('Zhang AURORA4 VAT',zt['VI']['rows'][0]['values'][-1],zt['VI']['rows'][-1]['values'][-1],'error'),('Zhang AURORA4 MPE-VAT',zt['VII']['rows'][0]['values'][-1],zt['VII']['rows'][-1]['values'][-1],'error'),('Zhang WSJ0',zt['VIII']['rows'][0]['wer'],zt['VIII']['rows'][-1]['wer'],'error'),('DNSVM frame',nt['table1']['values'][2],nt['table1']['values'][3],'error'),('DNSVM sequence',nt['table1']['values'][2],nt['table1']['values'][4],'error'),('DNSVM sequence acoustic+LM',nt['table3']['values'][0],nt['table3']['values'][1],'error'),('Liao FSDNN vs baseline',lt['rows'][0]['values'][4],lt['rows'][0]['values'][3],'error')]:
        gain=after-before if kind=='accuracy' else before-after
        comparisons.append({'name':name,'metric_kind':kind,'baseline':before,'result':after,'improvement_percentage_points':gain,'relative_improvement_percent':100*gain/before})
    add(48,'asr-source-table-arithmetic','四篇 ASR 原表與模型條件逐列對照','svm',[71,72,73,74],a,{'tables':a,'comparisons':comparisons,'Tang_same_frontend_best_accuracy_difference':svm.max(axis=1)-hmm.max(axis=1),'Zhang_dimensions':{'AURORA2':12**2,'AURORA4':47**2+1}},'historical source tables; numeric improvements computed from reported rounded scores')
    result={'schema_version':1,'conventions':d['conventions'],'groups':groups}
    if out_dir is not None:
        out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
        (out/'data.json').write_text(json.dumps(C.jsonable(d),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        (out/'results.json').write_text(json.dumps(C.jsonable(result),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return C.jsonable(result)
if __name__=='__main__':
    import argparse,time
    p=argparse.ArgumentParser();p.add_argument('--output',default=str(HERE));p.add_argument('--data');a=p.parse_args();d=json.loads(Path(a.data).read_text(encoding='utf-8'))if a.data else None
    t=time.perf_counter();r=build(a.output,d);print('Built',len(r['groups']),'groups in',round(time.perf_counter()-t,3),'seconds')
