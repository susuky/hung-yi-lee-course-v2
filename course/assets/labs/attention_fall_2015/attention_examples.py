"""Build every fixed example directly from data.json; no network access."""
from pathlib import Path
import json,math,itertools
import numpy as np
import attention_core as c
HERE=Path(__file__).resolve().parent

def build(data=None):
    if data is None:data=json.loads((HERE/'data.json').read_text(encoding='utf8'))
    a=data['added'];s=data['source_tables'];groups={}
    def put(n,slug,title,lesson,inputs,outputs,source=None):
        key=f'{n:02d}-{slug}'
        groups[key]={'number':n,'id':slug,'title':title,'lesson':lesson,
                     'inputs':c.jsonable(inputs),'outputs':c.jsonable(outputs),
                     'source_refs':source or [],'example_origin':'original source table' if 'tables' in slug or slug in ['greg-table','lotr-trace'] else 'new explicitly specified teaching example'}
    p=a['scores'];q,K=c.arr(p['q']),c.arr(p['K'])
    d=K@q;cos=c.cosine_scores(q,K);b=q@c.arr(p['bilinear_W'])@K.T
    add=c.additive(p['q'],p['K'],p['Wq'],p['Wk'],p['b'],p['v'])
    put(1,'match-scores','同一組 query 與 keys 的四種打分','sequence',p,
        {'dot':d,'cosine':cos,'bilinear':b,'additive':add,
         'weight_vectors':{k:c.softmax(x) for k,x in [('dot',d),('cosine',cos),('bilinear',b),('additive',add['scores'])]}},['mlds2015-attain-v3'])
    p=a['softmax'];z=c.arr(p['scores']);rows=[]
    for T in p['temperatures']:
        pr=c.softmax(z/T);J=(np.diag(pr)-np.outer(pr,pr))/T
        rows.append({'temperature':T,'weights':pr,'entropy':-np.sum(pr*np.log(pr)),
                     'jacobian_wrt_unscaled_scores':J,'gradient':J@c.arr(p['upstream']),
                     'shifted_weights':c.softmax((z+p['shift'])/T)})
    put(2,'softmax-temperature','softmax 的平移、溫度與導數','sequence',p,{'rows':rows})
    p=a['attention'];r=c.attention_loss(**p)
    put(3,'read-backprop','讀出的向量如何把梯度送回 query、key 與 value','sequence',p,r)
    p=a['decoder'];r=c.tanh_decoder(**{k:v for k,v in p.items() if k not in ['tokens','input_meaning']})
    put(4,'decoder-bptt','三個輸出位置與 EOS 的完整反傳','sequence',p,r)
    p=a['finite_beam'];common={k:p[k] for k in ['table','start','eos','max_steps']}
    beam={str(k):c.decode_finite(**common,beam_size=k) for k in p['beam_sizes']}
    complete=[]
    def visit(tokens,score,last):
        if tokens and tokens[-1]==p['eos']:
            complete.append({'tokens':tokens,'score':score,'probability':math.exp(score)});return
        if len(tokens)==p['max_steps']:return
        for y,prob in enumerate(p['table'][last]):
            if prob>0:visit(tokens+[y],score+math.log(prob),y)
    visit([],0.,p['start']);complete.sort(key=lambda z:(-z['score'],z['tokens']))
    put(5,'beam-eos','逐詞機率最高，整句機率會最高嗎','sequence',p,{'beams':beam,'all_completed_sequences':complete})
    p=a['birnn'];r=c.birnn(p['X'],p['forward'],p['backward']);r['attention']=c.attention(p['query'],r['annotations'],r['annotations'])
    put(6,'bidirectional-annotations','一個詞向量同時帶入左右文','sequence',p,r,['attention-fall2015-alignment2014v6'])
    p=a['pyramid'];r=c.pyramidal_listener(**p)
    put(7,'las-pyramid','16 個聲學位置怎麼經過三次減半','sequence',p,r,['basic2017-las'])
    p=a['las_projection'];ps,py,pc=c.arr(p['previous_state']),c.arr(p['previous_label']),c.arr(p['previous_context'])
    Ws,Wy,Wc=c.arr(p['Ws']),c.arr(p['Wy']),c.arr(p['Wc'])
    z=ps@Ws+py@Wy+pc@Wc+c.arr(p['bs']);state=np.tanh(z)
    K=c.arr(p['annotations']);Wphi,Wpsi=c.arr(p['Wphi']),c.arr(p['Wpsi'])
    phi=np.tanh(state@Wphi+c.arr(p['bphi']));psi=np.tanh(K@Wpsi+c.arr(p['bpsi']))
    at=c.attention(phi,psi,K);dc=np.array([.2,-.3,.4,.1]);ba=c.attention_backward(phi,psi,K,at['alpha'],dc)
    dphi=ba['dq']*(1-phi**2);dpsi=ba['dK']*(1-psi**2);dz=(dphi@Wphi.T)*(1-state**2)
    put(8,'las-projected-dot','LAS 先更新 state，再投影並做內積','sequence',p,
        {'state_pre':z,'state':state,'projected_state':phi,'projected_annotations':psi,'attention':at,
         'linear_probe_weights':dc,'linear_probe_value':at['context']@dc,
         'cell_scope':'本數例用兩維 tanh cell 算 state；原 LAS Speller 用兩層 LSTM。',
         'gradients':{'Ws':np.outer(ps,dz),'Wy':np.outer(py,dz),'Wc':np.outer(pc,dz),'bs':dz,
           'previous_state':dz@Ws.T,'previous_label':dz@Wy.T,'previous_context':dz@Wc.T,
           'Wphi':np.outer(state,dphi),'bphi':dphi,'Wpsi':K.T@dpsi,'bpsi':dpsi.sum(0),
           'annotations':ba['dV']+dpsi@Wpsi.T}},['basic2017-las'])
    p=a['location'];core={k:v for k,v in p.items() if k not in ['sharp_beta','top_k','half_window']}
    r=c.location_scores(**core);median=int(np.searchsorted(np.cumsum(p['previous_alpha']),.5))
    chosen=np.argsort(-r['scores'],kind='stable')[:p['top_k']]
    top=np.zeros(len(chosen)) if len(chosen)==0 else c.softmax(r['scores'][chosen])
    topfull=np.zeros(len(r['scores']));topfull[chosen]=top
    w=p['half_window'];window=list(range(max(0,median-w),min(len(r['scores']),median+w)))
    wp=np.zeros(len(r['scores']));wp[window]=c.softmax(r['scores'][window])
    r.update(sharpened=c.softmax(p['sharp_beta']*r['scores']),top_k_indices=chosen,top_k_weights=topfull,
             previous_median_index=median,window_indices=window,window_weights=wp)
    put(9,'location-attention','上一輪注意力的卷積、smoothing 與 window','sequence',p,r,['asr2-las2020-chorowski2015'])
    p=a['vgg_geometry'];side=p['input_side'];rf=1;jump=1;offset=.5;rows=[]
    for block,count in enumerate(p['conv_layers_per_block']):
        for layer in range(count):
            rf+=(p['kernel']-1)*jump
            rows.append({'layer':f'conv{block+1}_{layer+1}','side':side,'receptive_field':rf,'jump':jump,'first_center':offset})
        if block in p['pool_after_blocks']:
            rf+=(p['pool_kernel']-1)*jump;offset+=(p['pool_kernel']-1)*jump/2
            side=side//p['pool_stride'];jump*=p['pool_stride']
            rows.append({'layer':f'pool{block+1}','side':side,'receptive_field':rf,'jump':jump,'first_center':offset})
    put(10,'overlapping-image-features','14×14 個位置的感受野與重疊','sequence',p,
        {'layers':rows,'annotation_shape':[side*side,p['channels_at_conv5_4']],
         'final_receptive_field':rf,'final_stride':jump,'neighbor_overlap_pixels':rf-jump},['autoregressive2017-showattend2015'])
    p=a['caption'];put(11,'caption-lstm','context 進入 LSTM 各個 gate 的一步','sequence',p,c.caption_lstm(**p),['autoregressive2017-showattend2015'])
    p=a['hard_soft'];alpha,values=c.arr(p['weights']),c.arr(p['values'])
    logits=p['output_weight']*values+p['output_bias'];positive=c.sigmoid(logits)
    logpy=-np.logaddexp(0.,-logits);expected_value=alpha@values;soft_logit=p['output_weight']*expected_value+p['output_bias']
    soft_positive=float(c.sigmoid(soft_logit));mixture=float(alpha@positive)
    hard={'location_logits':logits,'location_positive_probabilities':positive,
          'location_log_likelihoods':logpy,'mean_context':expected_value,
          'prediction_at_mean':soft_positive,'mean_prediction':mixture,
          'expected_log_likelihood':float(alpha@logpy),'log_mean_likelihood':math.log(mixture),
          'jensen_gap':math.log(mixture)-float(alpha@logpy)}
    put(12,'hard-soft-jensen','先平均向量與先做預測再平均','sequence',p,hard,['autoregressive2017-showattend2015'])
    f=c.arr(p['score_features']);score=f-alpha@f;ell=logpy
    b_opt=float(np.sum(alpha*ell*score**2)/np.sum(alpha*score**2));baseline_rows=[]
    for name,base in [('zero',0.),('mean_log_likelihood',float(alpha@ell)),('minimum_scalar_variance',b_opt)]:
        values_grad=(ell-base)*score;mean=float(alpha@values_grad);var=float(alpha@((values_grad-mean)**2))
        pair=[{'locations':[i,j],'probability':float(alpha[i]*alpha[j]),
               'estimate':float((values_grad[i]+values_grad[j])/2)} for i in range(3) for j in range(3)]
        baseline_rows.append({'baseline_name':name,'baseline':base,'per_location_estimate':values_grad,
                              'expected_estimate':mean,'single_sample_variance':var,
                              'two_sample_variance':var/2,'all_two_sample_outcomes':pair})
    dH=-float(np.sum(alpha*score*np.log(alpha)))
    put(13,'reinforce-baselines','把三種抽樣結果全部加起來核對梯度','sequence',p,
        {'score_parameterization':'p(theta)=softmax(log(weights)+theta*score_features), evaluated at theta=0',
         'score_function':score,'baselines':baseline_rows,'expected_reward_gradient':float(np.sum(alpha*ell*score)),
         'entropy':float(-np.sum(alpha*np.log(alpha))),'entropy_gradient':dH,
         'regularized_objective_gradient':float(np.sum(alpha*ell*score)+p['entropy_weight']*dH),
         'direct_output_weight_gradient':float(np.sum(alpha*(1-positive)*values)),
         'direct_output_bias_gradient':float(np.sum(alpha*(1-positive)))},['autoregressive2017-showattend2015'])
    p=a['coverage'];alpha=c.arr(p['alpha']);values=c.arr(p['values']);beta=c.arr(p['beta'])
    cumulative=alpha.sum(0);raw=float(np.sum((1-cumulative)**2));T,L=alpha.shape
    put(14,'coverage-gate','coverage penalty 的最低值與 beta gate','sequence',p,
        {'cumulative_attention':cumulative,'unweighted_penalty':raw,'penalty':p['penalty_weight']*raw,
         'gradient_wrt_alpha':np.tile(2*p['penalty_weight']*(cumulative-1),(T,1)),
         'contexts':alpha@values,'gated_contexts':beta[:,None]*(alpha@values),
         'minimum_unweighted_penalty':(L-T)**2/L,
         'minimum_weighted_penalty':p['penalty_weight']*(L-T)**2/L,
         'minimizing_uniform_rows':np.full((T,L),1/L)},['autoregressive2017-showattend2015'])
    p=a['video'];features=np.concatenate([c.arr(p['appearance']),c.arr(p['motion'])],axis=1)
    perm=p['permutation'];position=c.arr(p['position']);before=c.attention(p['query'],features,features)
    after=c.attention(p['query'],features[perm],features[perm])
    positioned=c.attention(p['query'],features+position,features)
    moved=c.attention(p['query'],features[perm]+position,features[perm])
    put(15,'video-permutation','外觀與動作向量、位置資訊與排列','sequence',p,
        {'features':features,'original':before,'permuted':after,'context_difference':after['context']-before['context'],
         'with_position':positioned,'permuted_with_fixed_positions':moved,
         'positioned_context_difference':moved['context']-positioned['context']},['attention-fall2015-yao2015'])
    tables={k:s[k] for k in ['nmt','caption','video-caption','asr']}
    put(16,'sequence-vision-tables','翻譯、語音與影像原研究表格','sequence',tables,
        {'source_tables':tables,'asr_arithmetic':{
           'LAS_plus_sampling_LM_clean_gap_pp':10.3-8.,
           'LAS_plus_sampling_LM_noisy_gap_pp':12.-8.9,
           'Chorowski_18_to_17_6_relative_percent':(18.-17.6)/18.*100,
           'Chorowski_18_7_to_17_6_relative_percent':(18.7-17.6)/18.7*100}})

    p=a['two_hop'];r=c.multi_hop(**p)
    put(17,'key-value-two-hops','兩次查詢依序讀出不同資訊','reading',p,
        {k:v for k,v in r.items() if k not in ['gradients','backward_steps']},['attention2018-memory2015v5'])
    put(18,'two-hop-gradients','第二跳如何回傳到第一跳','reading',p,
        {'total_loss':r['loss'],'gradients':r['gradients'],'backward_steps':r['backward_steps']},['attention2018-memory2015v5'])
    p=a['position'];E=c.arr(p['embeddings']);L=c.position_encoding(*E.shape);perm=p['permutation']
    put(19,'position-encoding','相同單詞換順序後，句子向量怎麼變','reading',p,
        {'one_based_position_weights':L,'bow':E.sum(0),'permuted_bow':E[perm].sum(0),
         'positioned_products':L*E,'positioned_vector':(L*E).sum(0),
         'permuted_products':L*E[perm],'permuted_positioned_vector':(L*E[perm]).sum(0)},['attention2018-memory2015v5'])
    p=a['temporal'];K=c.arr(p['content_keys']);T=c.arr(p['temporal_keys'])
    put(20,'temporal-encoding','三句相似事實，哪一句是最新的','reading',p,
        {'without_time':c.attention(p['query'],K,p['values']),
         'with_time':c.attention(p['query'],K+T,p['values']),'keys_with_time':K+T},['attention2018-memory2015v5'])
    p=a['adjacent'];r=c.adjacent_memory(**p)
    D,V=c.arr(p['A']).shape[1],c.arr(p['A']).shape[0]
    r['parameter_counts']={'shared_embedding_matrices':3*V*D,
      'shared_with_output_bias':3*V*D+V,'untied_two_hops_plus_query_plus_output':6*V*D+V}
    put(21,'adjacent-tying','同一張矩陣從兩條路收到梯度','reading',p,r,['attention2018-memory2015v5'])
    p=a['layerwise'];r=c.multi_hop(p['q'],[p['K']]*p['hops'],[p['V']]*p['hops'],p['W'],p['b'],
                                  p['target'],[p['H']]*p['hops'])
    r['shared_gradients']={'K':sum(r['gradients']['keys']),'V':sum(r['gradients']['values']),
                          'H':sum(r['gradients']['transforms'])}
    put(22,'layerwise-hops','共用 key／value，讓 H 更新 query','reading',p,r,['attention2018-memory2015v5'])
    p=s['memnet']['greg'];weights=np.array([row[2:] for row in p['rows']],dtype=float)
    keep=[1,2,3,6,7]
    put(23,'greg-table','Greg 的三跳原表與課堂摘錄','reading',p,
        {'full_weights':weights,'full_column_sums':weights.sum(0),
         'lecture_row_indices':keep,'lecture_weights':weights[keep],
         'lecture_column_sums':weights[keep].sum(0),'omitted_mass':weights.sum(0)-weights[keep].sum(0),
         'largest_row_each_hop':np.argmax(weights,axis=0)},['attention2018-memory2015v5','mlds2015-attain-v3'])
    p=s['lotr'];resolved=[
      {'step':0,'event':'Bilbo moves','place':'cave'},
      {'step':1,'event':'Gollum drops ring','place':'cave'},
      {'step':2,'event':'Bilbo takes ring','place':'cave'},
      {'step':3,'event':'Bilbo carries ring','place':'Shire'},
      {'step':4,'event':'Bilbo drops ring','place':'Shire'},
      {'step':5,'event':'Frodo takes ring','place':'Shire'},
      {'step':6,'event':'Frodo carries ring','place':'Mount-Doom'},
      {'step':7,'event':'Frodo drops ring','place':'Mount-Doom'},
      {'step':8,'event':'Sauron dies','place':None},
      {'step':9,'event':'Frodo moves','place':'Shire'},
      {'step':10,'event':'Bilbo moves','place':'Grey-Havens'}]
    state={'Bilbo':None,'Frodo':None,'ring_place':None,'ring_carrier':None};trace=[];ring_visits=[]
    for ev in resolved:
        step=ev['step'];place=ev['place']
        if step in [0,3,10]:state['Bilbo']=place
        if step in [5,6,9]:state['Frodo']=place
        if step in [1,4,7]:state.update(ring_place=place,ring_carrier=None)
        if step in [2,5]:state.update(ring_place=place,ring_carrier='Bilbo' if step==2 else 'Frodo')
        if step in [3,6]:state['ring_place']=place
        if state['ring_place'] is not None and (not ring_visits or ring_visits[-1]!=state['ring_place']):
            ring_visits.append(state['ring_place'])
        trace.append({'resolved_event':ev,'state':dict(state)})
    put(24,'lotr-trace','把示範的三個答案接回支持句','reading',
        {'source_story':p['story'],'resolved_events_for_new_state_trace':resolved},
        {'state_trace':trace,'ring_place_history':ring_visits,'recorded_questions':p['questions'],
         'new_state_trace_answers':[state['ring_place'],ring_visits[-2],state['Frodo']],
         'scope':'事件與 there 的指涉已明列；這段小程式以已解析事件作輸入，重現狀態與答案的位置關係。'},
        ['attention-fall2015-lotr-demo'])
    p=a['dmn'];put(25,'dmn-episode','逐句 gate 與兩輪 episodic memory','reading',p,c.dmn(**p),['attention-fall2015-dmn2015v3'])
    p=a['reader'];put(26,'attentive-reader','讀者把文章各位置加權後回答','reading',p,c.attentive_reader(**p),['attention-fall2015-hermann2015v3'])
    p=a['impatient'];put(27,'impatient-reader','每個 query annotation 再讀一次文章','reading',p,c.impatient_reader(**p),['attention-fall2015-hermann2015v3'])
    p=a['anonymized'];z=c.arr(p['logits']);prob=c.softmax(z);perm=p['entity_old_to_new']
    moved=z.copy()
    for old,new in enumerate(perm):moved[new]=z[old]
    movedp=c.softmax(moved);entity_mass=prob[:len(perm)].sum()
    put(28,'entity-permutation','實體改名後，輸出欄位一起換位','reading',p,
        {'original_probabilities':prob,'permuted_logits':moved,'permuted_probabilities':movedp,
         'new_gold_index':perm[p['gold_index']],'old_gold_probability':prob[p['gold_index']],
         'new_gold_probability':movedp[perm[p['gold_index']]],'entity_mass':entity_mass,
         'entity_only_renormalized_variant':prob[:len(perm)]/entity_mass,
         'source_output_vocabulary':'原 Hermann 模型的 softmax 同時包含一般詞與 entity IDs。'},
        ['attention-fall2015-hermann2015v3'])
    p=a['rush'];put(29,'rush-encoder','固定三詞視窗、平滑 value 與摘要機率','reading',p,c.rush_forward(**p),['attention-fall2015-rush2015'])
    p=a['rush_decode'];opts={k:v for k,v in p.items() if k not in ['beam_sizes','labels']}
    beams={str(k):c.rush_beam(**opts,beam_size=k) for k in p['beam_sizes']}
    put(30,'rush-decoding','固定長度摘要的 greedy 與 beam 2','reading',p,{'beams':beams},['attention-fall2015-rush2015'])
    p=a['style_shift'];q=c.arr(p['image_embedding']);K=c.arr(p['caption_joint_embeddings'])
    scores=c.cosine_scores(q,K);order=np.argsort(-scores,kind='stable')[:p['retrieval_count']]
    caption_mean=c.arr(p['caption_skip_vectors'])[order].mean(0)
    shifted=caption_mean-c.arr(p['caption_style'])+c.arr(p['book_style'])
    put(31,'style-shift','取回圖片描述後，平移成故事風格的向量','reading',p,
        {'retrieval_cosines':scores,'selected_indices':order,'selected_vector_mean':caption_mean,
         'style_displacement':c.arr(p['book_style'])-c.arr(p['caption_style']),'decoder_condition':shifted},
        ['attention-fall2015-neural-storyteller'])
    tables={k:s[k] for k in ['memnet','dmn','hermann','rush']}
    put(32,'reading-source-tables','Memory Network、DMN、閱讀與摘要原研究','reading',tables,
        {'source_tables':tables,'Hermann_impatient_minus_attentive_test_pp':{'CNN':63.8-63.,'DailyMail':68.-69.}})

    p=a['spatial'];grid=c.affine_grid(p['theta'],p['out_h'],p['out_w'])
    sampled=c.bilinear(p['U'],grid['source_normalized'])
    put(33,'affine-grid','輸出格點要回原圖的哪裡取值','spatial',p,
        {'grid':grid,'sampling':sampled},['attention-fall2015-stn2015v2'])
    up=c.arr(p['upstream_values']);dcoords=np.array([[u*r['dvalue_dx'],u*r['dvalue_dy']] for u,r in zip(up,sampled['samples'])])
    dU=sum(u*r['coefficients'] for u,r in zip(up,sampled['samples']))
    put(34,'bilinear-gradient','四個輸出值的梯度回到像素與六個 theta','spatial',p,
        {'linear_probe':float(up@sampled['values']),'upstream_values':up,'source_coordinate_gradients':dcoords,
         'input_gradient':dU,'theta_gradient':dcoords.T@grid['target_homogeneous'],
         'per_sample_coefficients':[r['coefficients'] for r in sampled['samples']]},['attention-fall2015-stn2015v2'])
    model={k:p[k] for k in ['U','theta','out_h','out_w','Wout','bout','target']};r=c.spatial_loss(**model)
    new={k:c.arr(model[k])-p['eta']*r['gradients'][k] for k in ['theta','Wout','bout']}
    rr=c.spatial_loss(**{**model,**new})
    put(35,'spatial-classifier-update','分類錯誤如何移動裁切座標','spatial',p,
        {'before':r,'updated_parameters':new,'after':rr,
         'trained_parameters':['theta','Wout','bout'],'fixed_input':'U'},['attention-fall2015-stn2015v2'])
    p=a['boundary'];r=c.bilinear(p['U'],p['coords'],normalized=False);eps=p['finite_difference_step'];sides=[]
    for xy,row in zip(c.arr(p['coords']),r['samples']):
        derivatives=[]
        for dim in range(2):
            plus=xy.copy();minus=xy.copy();plus[dim]+=eps;minus[dim]-=eps
            vp=c.bilinear(p['U'],[plus],False)['values'][0];vm=c.bilinear(p['U'],[minus],False)['values'][0]
            derivatives.append({'left_slope':(row['value']-vm)/eps,'right_slope':(vp-row['value'])/eps,
                                'central_slope':(vp-vm)/(2*eps)})
        sides.append({'pixel_xy':xy,'chosen_derivative':[row['dvalue_dx'],row['dvalue_dy']],'one_sided':derivatives})
    put(36,'spatial-boundaries','零補邊界與整數座標的單側斜率','spatial',p,
        {'sampling':r,'derivatives':sides,'knot_rule':'triangular-kernel derivative set to0 at0 and ±1'},
        ['attention-fall2015-stn2015v2'])
    p=a['ntm_address'];r=c.ntm_address(**p)
    put(37,'ntm-content-gate','內容查找與上一個位置的 gate','spatial',p,
        {k:r[k] for k in ['cosine','content_logits','content','gated']},['attention2018-ntm2014v2'])
    up=a['ntm_address_gradient']['upstream'];back=c.ntm_address_backward(**p,forward=r,dweights=up)
    put(38,'ntm-shift-sharpen','環狀位移、銳化與完整反傳','spatial',{**p,'upstream':up},
        {'forward':r,'linear_probe':c.arr(up)@r['weights'],'backward':back},['attention2018-ntm2014v2'])
    p=a['ntm_write'];r=c.ntm_write(**{k:p[k] for k in ['M','weights','erase','add']})
    read=c.arr(p['read_weights'])@r['memory'];dr=c.arr(p['upstream_read'])
    back=c.ntm_write_backward(**{k:p[k] for k in ['M','weights','erase','add']},
                             dMnew=np.outer(c.arr(p['read_weights']),dr))
    back['read_weights']=r['memory']@dr
    put(39,'ntm-erase-add','先擦除，再加入新內容與讀取','spatial',p,
        {'write':r,'read':read,'linear_probe':read@dr,'gradients':back},['attention2018-ntm2014v2'])
    p=a['tiny_ntm'];put(40,'ntm-controller-bptt','三步控制器、地址、寫入與讀取的梯度','spatial',p,c.tiny_ntm(**p),['attention2018-ntm2014v2'])
    p=a['multihead'];r=c.ntm_multihead(**p)
    reversed_heads=c.ntm_multihead(p['M'],p['weights'][::-1],p['erases'][::-1],p['adds'][::-1])
    r.update(reversed_head_order=reversed_heads,
             simultaneous_head_order_difference=r['memory']-reversed_heads['memory'])
    put(41,'multiple-write-heads','所有 erase 先相乘，再把 add 加總','spatial',p,r,['attention2018-ntm2014v2'])
    p=a['structured_memory'];m1=c.ntm_write(p['Mc_previous'],**p['head1'])['memory']
    m2tilde=c.ntm_write(p['Mh_previous'],**p['head2'])['memory']
    hidden1=p['a']*c.arr(p['Mh_previous'])+p['b']*m1
    hidden2=p['a']*m2tilde+p['b']*m1
    read=c.arr(p['read_weights'])
    put(42,'structured-memory','先更新各塊，再混合成最後讀取的記憶','spatial',p,
        {'written_upper':m1,'written_lower':m2tilde,'NTM1_hidden':hidden1,'NTM1_read':read@hidden1,
         'NTM2_lower':hidden2,'NTM2_read':read@hidden2,
         'NTM1_dread_da':read@c.arr(p['Mh_previous']),'NTM1_dread_db':read@m1,
         'NTM2_dread_da':read@m2tilde,'NTM2_dread_db':read@m1,
         'NTM3_scope':'每一層 LSTM 各產生自己的 write-head 控制值；給定這些寫入後，下層混合的式子沿用 NTM2。'},
        ['attention-fall2015-structured-memory2015'])
    p=a['stack'];opts={k:p[k] for k in ['previous','probabilities','value','empty']}
    r=c.stack_step(**opts);r['gradients']=c.stack_backward(**opts,dstack=p['upstream'])
    r['linear_probe']=c.arr(p['upstream'])@r['stack']
    put(43,'stack-one-step','0.7 push、0.2 pop、0.1 不動一起作用','spatial',p,r,['attention2018-stack2015v4','mlds2015-attain-v3'])
    p=a['stack_rnn'];put(44,'stack-rnn-bptt','先讀舊堆疊，再決定新操作的四步反傳','spatial',p,c.stack_rnn(**p),['attention2018-stack2015v4'])
    p=a['ntm_address'];r=c.ntm_address(**p)
    lecture_pre=(1-p['gate'])*c.arr(p['previous'])+p['gate']*r['cosine']
    lecture_weights=c.softmax(lecture_pre)
    put(45,'address-order-comparison','課堂簡圖與完整 NTM 地址流程各算一次','spatial',p,
        {'corrected_lecture_pre_softmax':lecture_pre,'lecture_simplified_weights':lecture_weights,
         'paper_content':r['content'],'paper_after_probability_gate':r['gated'],
         'paper_after_shift':r['shifted'],'paper_after_sharpen':r['weights'],
         'lecture_read':lecture_weights@c.arr(p['M']),'paper_read':r['weights']@c.arr(p['M']),
         'scope':'新例選用 λ=gate；課堂簡圖混合 raw cosine 後才做 softmax，完整原論文先做 content softmax。'},
        ['mlds2015-attain-v3','attention2018-ntm2014v2'])
    p=a['costs'];recurrent=[];mem=[]
    for h in p['hidden_sizes']:
        recurrent.append({'H':h,'simple_recurrent_matrix_weights':h*h,
                          'LSTM_cell_weights_and_bias':4*h*(p['input_dim']+h+1)})
    for n in p['memory_slots']:
        cells=n*p['memory_width']
        mem.append({'slots':n,'width':p['memory_width'],'stored_scalars':cells,
                    'dot_match_MACs':cells,'weighted_read_MACs':cells,
                    'erase_add_multiplications':3*cells,'erase_add_additions_or_subtractions':2*cells})
    put(46,'memory-size-and-work','增加 hidden size 與增加外部記憶位置各花在哪裡','spatial',p,
        {'recurrent':recurrent,'memory':mem,
         'counting_scope':'LSTM 每個 gate 使用一個合併 bias。記憶體欄計算明列 dot/read/erase/add 的運算；controller、cosine norm 與 softmax 另列成本。'},
        ['mlds2015-attain-v3','attention2018-ntm2014v2'])
    tables={k:s[k] for k in ['stn','stack']}
    put(47,'spatial-memory-tables','STN 與 Stack 的原研究結果','spatial',tables,{'source_tables':tables})
    p=a['stack_count'];soft=np.full(p['capacity'],p['empty']);hard=soft.copy();steps=[]
    for t,token in enumerate(p['tokens']):
        prob=c.arr(p['soft_push'] if token=='a' else p['soft_pop']);rounded=np.eye(3)[c.first_max(prob)]
        su=c.stack_step(soft,prob,p['value'],p['empty']);hu=c.stack_step(hard,rounded,p['value'],p['empty'])
        soft=su['stack'];hard=hu['stack']
        steps.append({'time':t,'token':token,'probabilities':prob,'rounded_actions':rounded,
                      'soft_update':su,'rounded_update':hu})
    put(48,'stack-rounding','同一串 push／pop 的 soft 與離散操作','spatial',p,
        {'steps':steps,'final_soft':soft,'final_rounded':hard,
         'scope':'本例給定操作機率，逐步比較插值造成的殘留；原研究的 counting 實驗條件另列。'},
        ['attention2018-stack2015v4'])
    return {'schema_version':1,'dtype':'float64','group_count':len(groups),
            'lesson_groups':{'sequence':list(range(1,17)),'reading':list(range(17,33)),'spatial':list(range(33,49))},
            'conventions':data['conventions'],'groups':groups}

if __name__=='__main__':
    result=build()
    out=HERE/'results.json';out.write_text(json.dumps(c.jsonable(result),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    print(json.dumps({'groups':len(result['groups']),'path':out.as_posix(),'bytes':out.stat().st_size},ensure_ascii=False))
