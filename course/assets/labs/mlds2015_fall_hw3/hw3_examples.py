"""Rebuild the 24 finite, fully listed examples. No hidden input files."""
from pathlib import Path
import json
import numpy as np
from hw3_core import *

LAB=Path(__file__).resolve().parent

def build(out_dir=None,data=None):
    d=json.loads((LAB/'data.json').read_text(encoding='utf-8')) if data is None else data
    groups=[]
    def add(i,title,inputs,outputs,pages,origin='teaching example'):
        groups.append(dict(id=f'{i:02}',title=title,lecture_pdf_pages=pages,origin=origin,inputs=inputs,outputs=jsonable(outputs)))
    w=d['weather'];u=log_values(w['emission'])[:,w['observations']].T;tr=log_values(w['transition']);st=log_values(w['pi'])
    en=enumerate_chain(u,tr,st);vit=viterbi(u,tr,st);fb=forward_backward(u,tr,st)
    add(1,'八條天氣路徑的聯合機率',w,dict(**en,joint_probability=np.exp(en['scores']),observation_likelihood=np.exp(en['logZ'])),[10,11,12,13,14,15,16],'original numerical example')
    add(2,'Viterbi 的候選、保留值與回溯',w,dict(**vit,probability_delta=np.exp(vit['delta']),probability_candidates=np.exp(vit['candidates']),joint_probability=np.exp(vit['score'])),[12,13,14,15,16,17],'original numerical example')
    add(3,'同一張 trellis 的總和與邊際',w,dict(**fb,alpha=np.exp(fb['log_alpha']),beta=np.exp(fb['log_beta']),likelihood=np.exp(fb['logZ'])),[8,27])
    h=d['hmm_training'];hc=hmm_counts(h['observations'],h['labels'],h['K'],h['V'],h['smoothing'])
    add(4,'逐句統計 HMM 參數',h,hc,[8,9])
    p=d['posterior'];q=np.asarray(p['q']);prior=np.asarray(p['prior']);corrected=q/prior
    add(5,'把後驗機率轉成 HMM 聲學分數',p,dict(raw_posterior=q,prior=prior,likelihood_proportional=corrected,log_likelihood_proportional=np.log(corrected),
        raw_decode=viterbi(np.log(q),log_values(p['transition']),log_values(p['initial'])),
        corrected_decode=viterbi(np.log(corrected),log_values(p['transition']),log_values(p['initial']))),[9])
    dur=d['duration'];all_d=enumerate_chain(dur['unary'],dur['transition']);mask=np.array([duration_valid(y,dur['minimum']) for y in all_d['paths']])
    valid_ids=np.flatnonzero(mask);b=int(valid_ids[first_max(all_d['scores'][valid_ids],all_d['paths'][valid_ids])])
    expanded=expand_minimum_duration(dur['unary'],dur['transition'],dur['minimum'])
    add(6,'用狀態展開保證最短三個 frame',dur,dict(all_paths=all_d['paths'],scores=all_d['scores'],valid_minimum_duration=mask,
        unconstrained_path=all_d['best_path'],unconstrained_score=all_d['best_score'],
        constrained_path=all_d['paths'][b],constrained_score=all_d['scores'][b],expanded=expanded),[18])
    m39,chars,indices=load_maps(LAB/'maps')
    maprows=[dict(phone48=p,index48=indices[p],character48=chars[p],phone39=m39[p],character39=chars[m39[p]]) for p in sorted(indices,key=indices.get)]
    add(7,'完整 48→39→字元對照',dict(map48='maps/48_idx_chr.map',map39='maps/48_39.map'),dict(rows=maprows,
        phone39_count=len(set(m39.values())),characters39=sorted({chars[v] for v in m39.values()}),silence_character=chars['sil']),[5,29,30],'original phone maps')
    cases=[]
    for phones in d['phone_cases']:
        normal=phone_pipeline(phones,m39,chars)
        wrong_collapsed=[m39[p] for p in collapse(phones)]
        normal['collapse_before_mapping_no_second_collapse']=''.join(chars[p] for p in trim_silence(wrong_collapsed))
        normal['remove_all_silence']=''.join(chars[p] for p in collapse([m39[p] for p in phones]) if p!='sil')
        cases.append(normal)
    add(8,'轉換順序、內部 silence 與大小寫',dict(cases=d['phone_cases']),dict(cases=cases),[5,29,30])
    ordered=order_frames(d['frame_rows'])
    add(9,'frame 2 必須排在 frame 10 前',dict(rows=d['frame_rows']),dict(utterances=ordered,lexicographic_wrong_order=sorted([r['id'] for r in d['frame_rows']])),[29,30,32])
    add(10,'Levenshtein 全表與編輯回溯',dict(pairs=d['edit_pairs']),dict(pairs=[edit_distance(a,b) for a,b in d['edit_pairs']]),[5,29])
    mm=d['metrics'];ma=evaluation_metrics(mm['references'],mm['system_a']);mb=evaluation_metrics(mm['references'],mm['system_b'])
    add(11,'平均距離、corpus PER 與逐句平均 PER',mm,dict(system_a=ma,system_b=mb,constant_ratio=len(mm['references'])/sum(map(len,mm['references']))),[5,29])
    s=d['structured'];X=np.asarray(s['X']);theta=np.asarray(s['w']);K=s['K'];phi=joint_feature(X,s['gold'],K)
    add(12,'原題 15 維 joint feature',dict(X=s['X'],gold=s['gold'],K=K),dict(unary_blocks=phi[:K*X.shape[1]].reshape(K,-1),transition_counts=phi[K*X.shape[1]:].reshape(K,K),
        feature=phi,sparse_one_based=[dict(index=i+1,value=float(v)) for i,v in enumerate(phi) if v!=0],terminator=dict(index=0,value=0)),[20,21,22,24,41],'original numerical example')
    su,tt=chain_terms(X,theta,K);paths,features=candidate_features(X,K);scores=features@theta;sv=viterbi(su,tt)
    add(13,'81 條線性分數與普通解碼',s,dict(unary=su,transition=tt,paths=paths,features=features,scores=scores,viterbi=sv,
        best_feature=joint_feature(X,sv['path'],K),best_unary_terms=[su[t,k] for t,k in enumerate(sv['path'])],
        best_transition_terms=[tt[a,b] for a,b in zip(sv['path'][:-1],sv['path'][1:])]),[20,22,24,37])
    oracle=structured_oracles(X,s['gold'],theta,K,s['loss_scale']);gd=oracle['subgradient']+s['l2']*theta
    add(14,'margin oracle、hinge 與一步更新',s,dict(**oracle,l2_gradient=s['l2']*theta,regularized_gradient=gd,new_w=theta-s['eta']*gd),[25,26,37])
    scale=s['slack_rescaling_weight_scale'];sw=theta*scale;so=structured_oracles(X,s['gold'],sw,K,s['loss_scale'])
    add(15,'slack rescaling 的全候選搜尋',dict(X=s['X'],gold=s['gold'],K=K,w=sw,base_w=theta,weight_scale=scale,loss_scale=s['loss_scale']),
        dict(paths=so['paths'],loss=so['loss'],scores=so['scores'],gold_score=so['gold_score'],margin_objective=so['margin_objective'],
        slack_rescaled_objective=so['slack_objective'],ordinary_path=so['ordinary_path'],margin_path=so['margin_path'],slack_path=so['slack_path']),[40])
    qp=d['qp'];rows,D=ssvm_constraints(qp['examples'],qp['K'],qp['loss_scale'])
    full=solve_ssvm_qp(rows,D,len(qp['examples']),qp['c'])
    add(16,'所有限制的 n-slack QP',qp,dict(constraints=rows,parameter_count=D,solution=full),[25,26])
    cp=cutting_plane(qp['examples'],qp['K'],qp['c'],qp['loss_scale'],qp['epsilon'])
    add(17,'保留 working set 的 cutting-plane',qp,cp,[25,26])
    n=len(qp['examples']);C=n*qp['c'];slack=full['slack']
    add(18,'原 CLI 的 C 與講義係數',dict(examples=n,c_sum_slack=qp['c'],slacks=slack),dict(C_api=C,mean_slack=float(np.mean(slack)),
        sum_slack=float(np.sum(slack)),penalty_sum_form=float(qp['c']*sum(slack)),penalty_api_form=float(C*np.mean(slack)),
        objective=full['primal'],command=f'svm_empty_learn -c {C:.12g} -o 2 -w 0 train.txt model.dat'),[38,40])
    cr=crf_example(X,s['gold'],theta,K)
    add(19,'CRF 的 81 路徑、Z 與邊際',s,{k:cr[k] for k in ['paths','features','scores','logZ','probabilities','forward_backward','viterbi','unary','transition']},[27])
    add(20,'CRF 的 15 梯度與 15×15 Hessian',s,dict(gold_feature=cr['gold_feature'],expected_feature=cr['expected_feature'],
        nll=cr['nll'],gradient=cr['gradient'],hessian=cr['hessian'],eigenvalues=np.linalg.eigvalsh(cr['hessian']),
        eta=s['eta'],new_w=theta-s['eta']*cr['gradient']),[27])
    batch=[dict(X=s['X'],y=s['gold']),d['crf_batch_extra']];bc=crf_batch(batch,theta,K,s['l2'])
    add(21,'兩句 CRF 的平均梯度與正則化',dict(examples=batch,w=theta,K=K,eta=s['eta'],l2=s['l2']),dict(**bc,new_w=theta-s['eta']*bc['gradient']),[27])
    f=d['frame_metric_case'];gold=f['gold'];systems={}
    for key in ['higher_frame_accuracy','lower_frame_accuracy']:
        pred=f[key];systems[key]=dict(frame_errors=sum(a!=b for a,b in zip(gold,pred)),frame_accuracy=np.mean(np.array(gold)==np.array(pred)),
             collapsed_gold=collapse(gold),collapsed_prediction=collapse(pred),phone_distance=edit_distance(collapse(gold),collapse(pred)))
    add(22,'frame 準確率與電話序列距離',f,systems,[5,26,27])
    submission=[]
    for g in ordered:
        pipeline=phone_pipeline([r['phone'] for r in g['frames']],m39,chars)
        submission.append(dict(id=g['utterance'],phone_sequence=pipeline['submission'],pipeline=pipeline))
    add(23,'從 frame ID 輸出原提交格式',dict(rows=d['frame_rows'],header=d['original_rules']['csv_header']),dict(rows=submission,
        csv_text='id,phone_sequence\n'+''.join(f"{r['id']},{r['phone_sequence']}\n" for r in submission)),[30,32,34])
    rules=d['original_rules']
    add(24,'原規則、版本日期與半衰扣分',rules,dict(printed_report_weight_sum=sum(rules['report_rubric_printed']),
        late_score_example=[dict(hours=h,retained_fraction=2**(-h/rules['half_life_hours']),score=rules['example_base_score']*2**(-h/rules['half_life_hours'])) for h in rules['example_late_hours']],
        submission_file=rules['output'],entry_commands=[rules['build'],rules['run']]),[31,32,33,34],'original rules plus explicitly labelled 80-point lateness example')
    result=dict(metadata=d['metadata'],groups=groups)
    if out_dir is not None:
        out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
        (out/'data.json').write_text(json.dumps(jsonable(d),ensure_ascii=False,indent=2),encoding='utf-8')
        (out/'results.json').write_text(json.dumps(jsonable(result),ensure_ascii=False,indent=2),encoding='utf-8')
    return jsonable(result)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',default=str(LAB));p.add_argument('--data')
    a=p.parse_args();data=json.loads(Path(a.data).read_text(encoding='utf-8')) if a.data else None
    result=build(a.output,data);print('Built',len(result['groups']),'groups in',a.output)
