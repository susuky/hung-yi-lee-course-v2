"""Tables and figures for MLN discovery; all plots use the current run."""
from pathlib import Path
import json,math,itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import notebook_tools as nt
from mln_core import coref_objective,entropy_term

def serial(v):return json.loads(json.dumps(v,default=lambda x:x.tolist()))
def partlabel(parts):return ' / '.join(''.join(map(str,x)) for x in parts)
def expand(v,prefix):
    return {f'{prefix}{i}':x for i,x in enumerate(v)}
def matrix_rows(a,row_name='row',col_name='column'):
    return [{row_name:i,col_name:j,'value':v} for i,row in enumerate(a) for j,v in enumerate(row)]
def run(data,out):
    R=nt.run_part(data,'discovery',out)
    G=R['groups']
    R['derived']={'coreference_after_update':serial(coref_objective(G['22_coreference_allowed_mass']['weights_after']))}
    (Path(out)/'run-results.json').write_text(json.dumps(R,ensure_ascii=False,indent=2),encoding='utf-8')
    return R

def tables(R,out):
    G=R['groups'];T={};a=G['17_structure_candidate_refits']
    def put(n,rows):T[n]=pd.DataFrame(rows)
    put('17_input_worlds',[{'state':i,'world':nt.bitstring(s),**dict(zip(['A','B','C'],s)),'count':a['inputs']['counts'][i],'empirical_probability':a['inputs']['counts'][i]/sum(a['inputs']['counts'])} for i,s in enumerate(a['states'])])
    put('17_candidate_truth',[{'world':nt.bitstring(s),**{r['candidate']:r['feature'][i] for r in a['candidates']}} for i,s in enumerate(a['states'])])
    models=[('unit_only',a['baseline'])]+[(r['candidate'],r['fit']) for r in a['candidates']]
    put('17_refitted_models',[{'model':name,'objective':fit['objective'],**expand(fit['weights'],'w_'),'gradient_norm':np.linalg.norm(fit['gradient'])} for name,fit in models])
    put('17_candidate_gains',[{'candidate':r['candidate'],'fit_objective':r['fit']['objective'],'baseline_objective':a['baseline']['objective'],'complexity_penalty':r['complexity_penalty'],'gain':r['gain'],'selected':r['candidate']==a['selected']} for r in a['candidates']])
    put('17_newton_updates',[{'model':name,'step':q['step'],'objective':q['objective'],**expand(q['weights'],'w_'),**expand(q['gradient'],'gradient_'),'gradient_norm':q['gradient_norm'],'step_size':q.get('step_size'),**expand(q.get('direction',[]),'direction_')} for name,fit in models for q in fit['trace']])
    put('17_local_conditionals',[{'model':name,'state':q['state'],'atom':q['atom'],'pair_index0':q['pair_indices'][0],'pair_index1':q['pair_indices'][1],'score0':q['scores'][0],'score1':q['scores'][1],'p0':q['p0_p1'][0],'p1':q['p0_p1'][1],'log_conditional':q['log_conditional'],'coefficient':q['coefficient'],'empirical_probability':q['empirical_probability'],**expand(q['gradient'],'gradient_')} for name,fit in models for q in fit['local_terms']])
    put('17_final_hessians',[{'model':name,**q} for name,fit in models for q in matrix_rows(fit['hessian'])])
    source=a['BUSL_source_example']
    put('17_BUSL_original_rows',[{'head':h,**dict(zip(source['column_names'],v))} for h,v in zip(source['head'],source['template_rows'])])
    b=G['18_block_entropy']
    put('18_block_summary',[{'true_count':b['inputs']['true_count'],'false_count':b['inputs']['false_count'],**{k:b[k] for k in ['alpha','beta','smoothed_p','smoothed_fit','unsmoothed_p','unsmoothed_fit','entropy','negative_count_entropy','weight_log_odds']}}])
    curve=[]
    for t in range(b['size']+1):
        p,ll=entropy_term(t,b['size']-t,b['alpha'],b['beta'])
        plain,pl=entropy_term(t,b['size']-t)
        curve.append({'true_count':t,'false_count':b['size']-t,'smoothed_p':p,'smoothed_fit':ll,'unsmoothed_p':plain,'unsmoothed_fit':pl})
    put('18_all_count_splits',curve)
    c=G['19_joint_relational_clustering'];x=np.asarray(c['inputs']['tensor'])
    put('19_ground_triples',[{'relation':i,'argument1':j,'argument2':k,'truth':int(x[i,j,k])} for i,j,k in np.ndindex(x.shape)])
    def prow(q):
        return {'partitions':partlabel(q['partitions']),**{k:q[k] for k in ['combination_count','distinct_pairs','fit','course_objective','full_mrc_objective','positive_combination_count','all_false_ground_atoms','sparse_sne_objective']}}
    def brow(b):
        return {'block':','.join(map(str,b['cluster_indices'])),'members':partlabel(b['symbol_indices']),**{k:b[k] for k in ['true_count','false_count','p_true','fit']}}
    put('19_all_fifty_partitions',[{'partition_index':i,**prow(q)} for i,q in enumerate(c['all_partitions'])])
    put('19_all_partition_blocks',[{'partition_index':i,**brow(b)} for i,q in enumerate(c['all_partitions']) for b in q['blocks']])
    put('19_greedy_states',[{'step':q['step'],**prow(q['current']),'selected_axis':None if q['selected'] is None else q['selected']['axis'],'selected_merge':None if q['selected'] is None else str(q['selected']['merge'])} for q in c['greedy_trace']])
    put('19_greedy_candidates',[{'step':q['step'],'candidate_index':i,'axis':v['axis'],'merge':str(v['merge']),'partitions':partlabel(v['partitions']),'objective':v['objective'],'gain':v['gain'],'selected':q['selected']==v} for q in c['greedy_trace'] for i,v in enumerate(q['candidates'])])
    put('19_greedy_current_blocks',[{'step':q['step'],**brow(b)} for q in c['greedy_trace'] for b in q['current']['blocks']])
    put('19_three_global_best',[{'criterion':n,**prow(c[k])} for n,k in [('course','best_course'),('full_MRC','best_full_mrc'),('sparse_SNE','best_sparse_sne')]])
    d=G['20_second_order_KL']
    put('20_counts_and_probabilities',[{'model':r['name'],'world':nt.bitstring(s),'count':r['counts'][i],'smoothed_p':r['p'][i]} for r in d['candidates'] for i,s in enumerate(d['states'])])
    put('20_nine_decompositions',[{'model':r['name'],'isolated_variable':q['isolated_variable'],'KL':q['KL'],'minimum_score':r['score_min_KL']} for r in d['candidates'] for q in r['decompositions']])
    put('20_each_KL_term',[{'model':r['name'],'isolated_variable':q['isolated_variable'],'world':nt.bitstring(s),'p':r['p'][i],'product_q':q['product_q'][i],'KL_term':q['KL_terms'][i]} for r in d['candidates'] for q in r['decompositions'] for i,s in enumerate(d['states'])])
    put('20_single_marginals',[{'model':r['name'],'isolated_variable':q['isolated_variable'],'value':i,'probability':v} for r in d['candidates'] for q in r['decompositions'] for i,v in enumerate(q['marginal_one'])])
    put('20_pair_marginals',[{'model':r['name'],'isolated_variable':q['isolated_variable'],'other_variables':str([k for k in range(3) if k!=q['isolated_variable']]),'value0':i,'value1':j,'probability':v} for r in d['candidates'] for q in r['decompositions'] for i,row in enumerate(q['marginal_two']) for j,v in enumerate(row)])
    e=G['21_typed_transfer']
    put('21_predicate_types',[{'domain':n,'predicate':k,'argument_types':','.join(v)} for n,key in [('source','source_types'),('target','target_types')] for k,v in e['inputs'][key].items()])
    put('21_target_facts',[{'predicate':k,'arguments':json.dumps(v,ensure_ascii=False)} for k,vs in e['inputs']['facts'].items() for v in vs])
    put('21_legal_maps',[{'map':i,**q['mapping'],'satisfied_count':q['satisfied_count']} for i,q in enumerate(e['legal_maps'])])
    put('21_all_groundings',[{'map':i,**q} for i,r in enumerate(e['legal_maps']) for q in r['groundings']])
    f=G['22_coreference_allowed_mass'];after=R['derived']['coreference_after_update']
    mentions=['Anna','the researcher','she','Bob','he'];gender=['F',None,'F','M','M']
    put('22_mentions',[{'mention_index':i,'text':v,'known_gender':gender[i],'pronoun':i in [2,4],'apposition_to_0':i==1} for i,v in enumerate(mentions)])
    probs=[]
    for i,q in enumerate(f['data']['rows']):
        probs.append({'index':i,'partition':nt.bitstring(q['partition']),'clusters':' | '.join(','.join(map(str,g)) for g in q['clusters']),'gender_conflicts':q['gender_conflicts'],'apposition_satisfied':q['apposition_satisfied'],'allowed':q['allowed'],'pronoun_distances':str(q['pronoun_distances']),**dict(zip(['K','D','G'],q['features'])),'score':f['scores'][i],'P_U':f['probabilities'][i],'score_after':after['scores'][i],'P_U_after':after['probabilities'][i]})
    put('22_all_fifty_two_partitions',probs)
    ai=np.flatnonzero(f['allowed_mask'])
    put('22_four_allowed_partitions',[{'index':int(i),'partition':nt.bitstring(f['data']['rows'][i]['partition']),'P_U':f['probabilities'][i],'P_U_given_allowed':f['allowed_probabilities'][j],'P_U_after':after['probabilities'][i],'P_U_given_allowed_after':after['allowed_probabilities'][j]} for j,i in enumerate(ai)])
    put('22_normalizers',[{'stage':name,'logZ':q['logZ'],'allowed_logZ':q['allowed_logZ'],'allowed_mass':q['allowed_mass'],'log_allowed_mass':q['log_allowed_mass']} for name,q in [('before',f),('after',after)]])
    put('22_expectations_and_gradient',[{'feature':n,'unconditional_mean':f['mean'][i],'allowed_mean':f['allowed_mean'][i],'gradient':f['gradient'][i],'five_point_gradient':f['gradient_five_point'][i],'weight_before':f['inputs']['weights'][i],'weight_after':f['weights_after'][i],'eta':f['eta']} for i,n in enumerate(['K','D','G'])])
    put('22_hessian',matrix_rows(f['hessian']))
    h=G['23_coreference_training'];first=h['history'][0];last=h['history'][-1]
    put('23_all_training_states',[{'step':q['step'],'objective':q['objective'],'log_allowed_mass':q['log_allowed_mass'],'allowed_mass':q['allowed_mass'],**expand(q['weights'],'w_'),**expand(q['gradient'],'gradient_')} for q in h['history']])
    put('23_initial_and_final_distribution',[{'index':i,'partition':nt.bitstring(q['partition']),'allowed':q['allowed'],'initial_score':first['scores'][i],'initial_p':first['probabilities'][i],'final_score':last['scores'][i],'final_p':last['probabilities'][i]} for i,q in enumerate(f['data']['rows'])])
    put('23_allowed_initial_and_final',[{'index':int(i),'partition':nt.bitstring(f['data']['rows'][i]['partition']),'initial_P_U':first['probabilities'][i],'initial_P_U_given_allowed':first['allowed_probabilities'][j],'final_P_U':last['probabilities'][i],'final_P_U_given_allowed':last['allowed_probabilities'][j]} for j,i in enumerate(ai)])
    # Every training step's complete distribution remains available as a long CSV.
    full=[{'step':q['step'],'index':i,'partition':nt.bitstring(f['data']['rows'][i]['partition']),'allowed':bool(f['allowed_mask'][i]),'score':q['scores'][i],'P_U':v} for q in h['history'] for i,v in enumerate(q['probabilities'])]
    pd.DataFrame(full).to_csv(Path(out)/'csv'/'23_all_steps_all_partitions.csv',index=False,float_format='%.17g')
    z=G['24_original_result_tables']
    T['24_original_MUC6']=pd.DataFrame(z['inputs']['muc6'],columns=['method','precision','recall','F1'])
    T['24_original_ACE2_MUC']=pd.DataFrame(z['inputs']['ace2_muc'],columns=['dataset','method','precision','recall','F1'])
    put('24_incremental_MUC6',[{'change':n,'F1_before':z['muc6_incremental_F1'][i],'F1_after':z['muc6_incremental_F1'][i+1],'gain_points':v} for i,(n,v) in enumerate(zip(['1 doc to 30 docs','parser head','apposition','predicate nominal'],z['muc6_incremental_gain_points']))])
    put('24_ACE2_MLN_minus_DB',[{'dataset':n,'F1_difference_points':v} for n,v in zip(['BNEWS','NWIRE','NPAPER'],z['ace2_full_minus_DB_points'])])
    put('24_UW_source_versions',z['inputs']['uw_versions'])
    return T

def figures(R,T,out):
    G=R['groups'];M=[];C=nt.COLORS
    def save(fig,name,title,group,section,caption):
        item=nt.finish(fig,out,name,title,group);item.update(section_id=section,caption=caption)
        M.append(item)
    def markbars(ax,values):
        for i,v in enumerate(values):ax.annotate(f'{v:.6g}',(i,v),xytext=(0,5 if v>=0 else -12),textcoords='offset points',ha='center',fontsize=9)
    a=G['17_structure_candidate_refits']
    labels=['A => B','B => C','A => C','A <=> B']
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    gains=[q['gain'] for q in a['candidates']]
    ax[0].bar(labels,gains,color=[C[2] if q['candidate']==a['selected'] else C[0] for q in a['candidates']]);ax[0].axhline(0,color='#333333',lw=.8)
    ax[0].set(ylabel='Improvement after complexity penalty',title='Four refitted candidates');markbars(ax[0],gains)
    pad=max(.03,np.ptp(gains)*.2);ax[0].set_ylim(min(0,min(gains))-pad,max(0,max(gains))+pad)
    for lab,q in [('Unit only',a['baseline'])]+[(labels[i],q['fit']) for i,q in enumerate(a['candidates'])]:
        ax[1].plot([z['step'] for z in q['trace']],[z['objective'] for z in q['trace']],marker='o',ms=3,label=lab)
    ax[1].set(xlabel='Newton iteration',ylabel='PL minus L2 penalty',title='All weights refitted');ax[1].legend(fontsize=8)
    save(fig,'01-structure-refits.png','候選規則改善量與 Newton 更新',17,'four-candidate-improvements','左側扣除規則複雜度成本，右側重估每個模型的全部權重；綠柱是當次改善量最大的候選。')
    b=G['18_block_entropy'];df=T['18_all_count_splits']
    fig,ax=plt.subplots(1,2,figsize=(9,3.8),layout='constrained')
    for key,label,col in [('smoothed_p','Smoothed',C[0]),('unsmoothed_p','Unsmoothed',C[1])]:
        ax[0].plot(df.true_count,df[key],marker='o',ms=3,label=label,color=col)
    for key,label,col in [('smoothed_fit','Smoothed',C[0]),('unsmoothed_fit','Unsmoothed',C[1])]:
        ax[1].plot(df.true_count,df[key],marker='o',ms=3,label=label,color=col)
    for aa in ax:aa.axvline(b['inputs']['true_count'],color=C[2],ls='--',label='Current counts');aa.set_xlabel(f'True cells (total {b["size"]})');aa.legend(fontsize=8)
    ax[0].set(ylabel='P(true)',ylim=(0,1),title=f'alpha={b["alpha"]:g}, beta={b["beta"]:g}')
    ax[1].set(ylabel='Sum of observed log probabilities',title='Block fit')
    save(fig,'02-block-entropy.png','區塊真值比例與 log-likelihood',18,'entropy-and-block-fit','固定區塊大小，逐一改變真值個數；虛線標出本輪輸入。右側每一項都使用該格實際觀察值的機率。')
    c=G['19_joint_relational_clustering'];tensor=np.asarray(c['inputs']['tensor']);nr=tensor.shape[0]
    fig,axs=plt.subplots(1,nr,figsize=(8.4,3.8),layout='constrained',squeeze=False)
    for i,aa in enumerate(axs.ravel()):
        im=aa.imshow(tensor[i],vmin=0,vmax=1,cmap='Blues')
        for (j,k),v in np.ndenumerate(tensor[i]):aa.text(k,j,str(v),ha='center',va='center',color='white' if v else '#132d40',fontsize=15)
        aa.set(xticks=range(tensor.shape[2]),yticks=range(tensor.shape[1]),xlabel='argument2',ylabel='argument1',title=f'relation {i}')
    fig.colorbar(im,ax=list(axs.ravel()),ticks=[0,1],label='Truth');fig.suptitle('All ground triples in the current input')
    save(fig,'03-relational-input.png','十八個 ground triples 的完整輸入',19,'eighteen-triple-input','每個關係各一個平面，兩圖共用 0 到 1 的色階；數字直接列出每個 triple 的真值。')
    fig,ax=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
    allq=c['all_partitions']
    for key,label,col in [('course_objective','Course objective',C[0]),('full_mrc_objective','Full MRC',C[1]),('sparse_sne_objective','Sparse SNE',C[2])]:
        vals=[q[key] for q in allq];ax[0].plot(range(len(allq)),vals,'.',label=label,color=col);idx=int(np.argmax(vals));ax[0].plot(idx,vals[idx],'*',ms=12,color=col)
    ax[0].set(xlabel='Partition index in complete enumeration',ylabel='Objective',title=f'{len(allq)} partitions, three criteria');ax[0].legend(fontsize=7.5,loc='upper center',bbox_to_anchor=(.5,-.22),ncol=3)
    trace=c['greedy_trace'];yy=[q['current']['course_objective'] for q in trace]
    ax[1].plot([q['step'] for q in trace],yy,'o-',color=C[0])
    for i,q in enumerate(trace):
        dx,ha=(7,'left') if i==0 else ((-7,'right') if i==len(trace)-1 else (0,'center'))
        ax[1].annotate(f'{yy[i]:.7g}\n{q["current"]["combination_count"]} blocks',(q['step'],yy[i]),xytext=(dx,8 if i else -28),textcoords='offset points',ha=ha,fontsize=8)
    margin=max(1,np.ptp(yy)*.3);ax[1].set_ylim(min(yy)-margin,max(yy)+margin)
    ax[1].set(xticks=[q['step'] for q in trace],xlabel='Accepted merge count',ylabel='Course objective',title='Greedy merges from singleton groups')
    save(fig,'04-relational-partitions.png','完整分割枚舉與逐次合併',19,'exhaustive-fifty-partitions','左側列全部分割與三種目標，星號標各目標的最高點；右側逐步顯示貪婪合併的課堂目標與區塊數。')
    d=G['20_second_order_KL'];rows=d['candidates']
    fig,ax=plt.subplots(2,3,figsize=(12,6.5),layout='constrained')
    maxp=max(max(r['p']) for r in rows)
    maxkl=max(q['KL'] for r in rows for q in r['decompositions'])
    for j,r in enumerate(rows):
        k=int(np.argmin([q['KL'] for q in r['decompositions']]));q=r['decompositions'][k]
        x=np.arange(8);ax[0,j].bar(x-.17,r['p'],.34,label='p',color=C[0]);ax[0,j].bar(x+.17,q['product_q'],.34,label=f'q, isolate {k}',color=C[1])
        ax[0,j].set(xticks=x,xticklabels=[nt.bitstring(s) for s in d['states']],ylim=(0,maxp*1.2),title=r['name'],ylabel='Probability');ax[0,j].tick_params(axis='x',rotation=60,labelsize=8);ax[0,j].legend(fontsize=8)
        vals=[v['KL'] for v in r['decompositions']];ax[1,j].bar(range(3),vals,color=[C[2] if i==k else C[0] for i in range(3)])
        for i,v in enumerate(vals):ax[1,j].annotate(f'{v:.6g}',(i,v),xytext=(0,5),textcoords='offset points',ha='center',fontsize=8)
        ax[1,j].set(xticks=range(3),xlabel='Isolated variable',ylabel='KL(p || q)',ylim=(0,max(.03,maxkl*1.3)))
    save(fig,'05-clique-kl.png','三個 clique 的完整分布與三種 KL 分解',20,'three-minimum-kl-scores','上排比較完整機率與最小 KL 分解的乘積分布，下排列三種分解。三組機率與三組 KL 各自使用共同尺度。')
    e=G['21_typed_transfer']
    fig,ax=plt.subplots(1,2,figsize=(10,3.5),layout='constrained')
    for i,(aa,q) in enumerate(zip(ax,e['legal_maps'])):
        mat=np.array([[int(z[k]) for z in q['groundings']] for k in ['antecedent','WorkedFor_B_A','formula']])
        im=aa.imshow(mat,vmin=0,vmax=1,cmap='Blues',aspect='auto')
        for (j,k),v in np.ndenumerate(mat):aa.text(k,j,str(v),ha='center',va='center',color='white' if v else '#132d40',fontsize=13)
        aa.set(xticks=range(4),xticklabels=[z['A'][:3]+','+z['B'][:3] for z in q['groundings']],yticks=range(3),yticklabels=['Antecedent','WorkedFor(B,A)','Implication'],xlabel='Grounding (A,B)',title=f"Professor -> {q['mapping']['Professor']}\nStudent -> {q['mapping']['Student']}")
    fig.colorbar(im,ax=list(ax),ticks=[0,1],label='Truth')
    save(fig,'06-typed-transfer.png','兩個合法 predicate mapping 的逐列真值',21,'two-legal-transfer-maps','每個 mapping 保留四個 grounding，依序列前件、後件與完整 implication；兩圖共用真值色階。')
    f=G['22_coreference_allowed_mass'];after=R['derived']['coreference_after_update'];ai=np.flatnonzero(f['allowed_mask']);x=np.arange(52)
    fig,ax=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    ax[0].bar(x,f['probabilities'],color=[C[2] if v else '#a6b4c1' for v in f['allowed_mask']])
    ax[0].set(xlabel='Partition index',ylabel='P(U)',title=f"All 52 partitions; allowed mass={f['allowed_mass']:.6g}",ylim=(0,max(f['probabilities'])*1.22))
    xx=np.arange(len(ai));ax[1].bar(xx-.17,f['allowed_probabilities'],.34,label='Before',color=C[0]);ax[1].bar(xx+.17,after['allowed_probabilities'],.34,label='After one update',color=C[1])
    ax[1].set(xticks=xx,xticklabels=[nt.bitstring(f['data']['rows'][i]['partition']) for i in ai],xlabel='Allowed partition',ylabel='P(U | allowed)',ylim=(0,1),title='Conditional distribution within the four allowed states');ax[1].legend(fontsize=8)
    save(fig,'07-coreference-mass.png','五個 mention 的五十二分群與四個合法配置',22,'fifty-two-coreference-partitions','左側以綠色標出合法配置在完整分布中的機率；右側另外在四個合法配置內正規化，並比較單次更新前後。')
    fig,ax=plt.subplots(1,2,figsize=(9,4),layout='constrained');x=np.arange(3)
    for j,(key,label,col) in enumerate([('mean','All partitions',C[0]),('allowed_mean','Given allowed',C[1]),('gradient','Difference',C[2])]):
        ax[0].bar(x+(j-1)*.24,f[key],.24,label=label,color=col)
    ax[0].set(xticks=x,xticklabels=['K: clusters','D: distance','G: gender'],ylabel='Mean or gradient',title='Two feature expectations');ax[0].axhline(0,color='#333333',lw=.7);ax[0].legend(fontsize=8)
    H=np.array(f['hessian']);lim=max(np.max(abs(H)),1e-10);im=ax[1].imshow(H,cmap='coolwarm',vmin=-lim,vmax=lim)
    for (i,j),v in np.ndenumerate(H):ax[1].text(j,i,f'{v:.6g}',ha='center',va='center',fontsize=9,color='white' if abs(v)>.65*lim else '#222222')
    ax[1].set(xticks=range(3),yticks=range(3),xticklabels=['K','D','G'],yticklabels=['K','D','G'],title='Hessian = Cov(allowed) - Cov(all)');fig.colorbar(im,ax=ax[1],label='Curvature')
    save(fig,'08-coreference-gradient.png','合法配置機率的梯度與 Hessian',22,'allowed-mass-gradient','梯度由兩組特徵期望相減；Hessian 由兩組協方差相減，色階以 0 為中心。')
    h=G['23_coreference_training'];history=h['history'];steps=[q['step'] for q in history];first=history[0];last=history[-1]
    fig,ax=plt.subplots(2,2,figsize=(11,7.5),layout='constrained')
    ax[0,0].plot(steps,[q['objective'] for q in history],color=C[0]);ax[0,0].set(xlabel='Update',ylabel='Regularized objective',title=f"L2={h['l2']:g}; learning rate={h['eta']:g}")
    ax[0,1].plot(steps,[q['allowed_mass'] for q in history],color=C[2]);ax[0,1].set(xlabel='Update',ylabel='P(allowed)',ylim=(0,1),title=f"{first['allowed_mass']:.6g} -> {last['allowed_mass']:.6g}")
    for j,n in enumerate(['K: clusters','D: distance','G: gender']):ax[1,0].plot(steps,[q['weights'][j] for q in history],label=n,color=C[j])
    ax[1,0].set(xlabel='Update',ylabel='Weight');ax[1,0].legend(fontsize=8)
    x=np.arange(52);ax[1,1].bar(x-.18,first['probabilities'],.36,color=C[0],label='Initial');ax[1,1].bar(x+.18,last['probabilities'],.36,color=C[1],label='Final')
    ax[1,1].set(xlabel='Partition index',ylabel='P(U)',title='Same 52-state normalizer');ax[1,1].legend(fontsize=8)
    save(fig,'09-coreference-training.png','完整共指更新軌跡',23,'eighty-coreference-updates','每步重算五十二配置的分布、合法總機率與正則化梯度。下方列三個權重的變化及初始、最後的完整分布。')
    z=G['24_original_result_tables'];fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    names=['MLN-1','MLN-30','MLN-H','MLN-HA','MLN-HAN'];ys=z['muc6_incremental_F1'];ax[0].bar(names,ys,color=C[0]);markbars(ax[0],ys);ax[0].set(ylabel='MUC F1',ylim=(0,100),title='Original MUC-6 results');ax[0].tick_params(axis='x',rotation=30)
    source=z['inputs']['ace2_muc'];x=np.arange(3)
    for j,n in enumerate(['Ng','D&B','MLN-HAN']):
        vals=[r[4] for r in source if r[1]==n];ax[1].bar(x+(j-1)*.24,vals,.24,label=n,color=C[j])
    ax[1].set(xticks=x,xticklabels=['BNEWS','NWIRE','NPAPER'],ylabel='MUC F1',ylim=(0,100),title='Original ACE-2 results');ax[1].legend(fontsize=8)
    save(fig,'10-original-coreference-results.png','原論文 MUC-6 與 ACE-2 結果',24,'original-muc6-results','圖表直接使用原 Table 1、3 的保存數字；兩側同為 MUC F1，採相同 0 到 100 刻度。')
    (Path(out)/'figures'/'manifest.json').write_text(json.dumps(M,ensure_ascii=False,indent=2),encoding='utf-8')
    return M
