"""HTML tables for every calculation in the LAMOL teaching notebooks."""
from html import escape
import json
import numpy as np


def fmt(x):
    if x is None: return '—'
    if isinstance(x,(bool,np.bool_)): return '是' if x else '否'
    if isinstance(x,(float,np.floating)): return f'{x:.12g}'
    if isinstance(x,(list,dict)): return json.dumps(x,ensure_ascii=False)
    return str(x)


def tab(headers,rows):
    return '<div class="table-scroll"><table><thead><tr>'+''.join('<th>'+escape(str(h))+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(fmt(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def p(text): return '<p>'+text+'</p>'
def h(title,level=3): return f'<h{level}>'+escape(title)+f'</h{level}>'
def fold(title,html): return '<details><summary>'+escape(title)+'</summary>'+html+'</details>'
def mat(title,values,rows,cols): return h(title,4)+tab(['特徵']+list(cols),[[r]+list(v) for r,v in zip(rows,values)])


def examples_table(examples):
    return tab(['筆數位置','生成起點','題目前綴','答案'],[[i,e['gen_token'],' '.join(e['prompt']),' '.join(e['answer'])] for i,e in enumerate(examples)])


def render_q01(config,result,tables):
    q=result['Q01'];out=examples_table([config['q1']])
    for kind,label in [('qa','QA：只計答案與EOS'),('lm','LM：整筆序列')]:
        out+=h(label)+tab(['位置','提供的前綴','target','計入loss'],[[r['position'],' '.join(r['prefix']),r['target'],r['included']] for r in q[kind+'_positions']])
        out+=p('Input：'+escape(' '.join(q[kind+'_input'])))
        out+=p('Targets：'+escape(' '.join('忽略' if v is None else v for v in q[kind+'_targets'])))
        out+=p('Mask：'+escape(str(q[kind+'_mask'])))
    return out


def render_q02(config,result,tables):
    q=result['Q02'];m=config['model'];names=m['feature_names'];vocab=m['vocab']
    out=examples_table(config['q2_examples'])+mat('全部初始參數 Θ',q['theta_initial'],names,vocab)
    out+=tab(['λ','學習率η','QA loss','LM loss','總loss'],[[q['lm_lambda'],config['learning_rate'],q['qa']['loss'],q['lm']['loss'],q['loss']]])
    for key,label in [('qa','QA'),('lm','LM')]:
        r=q[key];out+=h(label+'逐位置計算')
        out+=tab(['target數','權重分母Z','平均loss'],[[r['target_count'],r['weight_sum'],r['loss']]])
        for i,row in enumerate(r['rows']):
            body=p('前綴：'+escape(' '.join(row['prefix']))+'；目標：'+escape(row['target']))
            body+=tab(['例子索引','序列位置','權重','NLL','加權NLL'],[[row['example'],row['position'],row['weight'],row['nll'],row['weighted_nll']]])
            body+=tab(['特徵','φ'],zip(names,row['features']))
            body+=tab(['token','logit','機率'],zip(vocab,row['logits'],row['probabilities']))
            body+=mat('這個位置對平均梯度的貢獻',row['contribution'],names,vocab)
            out+=fold(label+' 第'+str(i+1)+'個計分位置',body)
        out+=mat(label+' 合計梯度',r['gradient'],names,vocab)
    out+=mat('總梯度 G_QA＋λG_LM',q['gradient'],names,vocab)
    out+=mat('全部更新後參數 Θ−ηG',q['theta_updated'],names,vocab)
    return out


def render_q03(config,result,tables):
    q=result['Q03'];a=config['q3']
    out=tab(['k','溫度','u','選中索引','選中token'],[[a['k'],a['temperature'],q['draw'],q['choice'],q['selected_token']]])
    out+=tab(['token','原機率','logit／溫度','調溫後機率','保留','top-k重算機率','CDF'],zip(q['tokens'],a['probabilities'],q['scaled_logits'],q['full_probabilities'],q['keep'],q['filtered_probabilities'],q['cumulative']))
    out+=h('整數配額')+tab(['量','結果'],q['quota'].items())
    out+=h('ANS篩選')+tab(['產生的內容','ANS個數','收錄'],[[' '.join(e['tokens']),e['ans_count'],e['accepted']] for e in q['filter_examples']])
    return out


def evaluation_table(rows,vocab):
    return tab(['任務','目標','選中token','第一答案token正確','目標機率']+vocab,
               [[e['task'],e['target'],e['prediction'],e['correct'],e['target_probability']]+e['probabilities'] for e in rows])


def render_q04(config,result,tables):
    q=result['Q04'];m=config['model'];names=m['feature_names'];vocab=m['vocab']
    out=tab(['參數個數','λ','η','γ','top-k','溫度','seed','最大生成token數'],[[q['parameter_count'],config['lm_lambda'],config['learning_rate'],config['gamma'],config['top_k'],config['temperature'],config['seed'],config['max_tokens']]])
    out+=tab(['任務','新題數','前綴','答案','生成標記','更新次數'],[[t['name'],t['count'],' '.join(t['example']['prompt']),' '.join(t['example']['answer']),t['example']['gen_token'],steps] for t,steps in zip(config['tasks'],config['steps_per_task'])])
    out+=mat('三條分支共同的初始參數',m['theta_initial'],names,vocab)
    for branch in q['branches']:
        out+=h(branch['mode'])
        for stage in branch['stages']:
            inner=tab(['階段','新題數','保留舊題數'],[[stage['index'],stage['new_count'],stage['replay_count']]])
            if stage['quota'] is not None:inner+=tab(['配額量','值'],stage['quota'].items())
            inner+=h('開始更新前的三任務輸出',4)+evaluation_table(stage['before'],vocab)
            inner+=h('本階段完整訓練資料',4)+examples_table(stage['training_examples'])
            for si,sample in enumerate(stage['attempts']):
                details=tab(['生成起點','內容','停止原因','ANS個數','收錄'],[[sample['gen_token'],' '.join(sample['tokens']),sample['stop'],sample['ans_count'],sample['accepted']]])
                if sample['parsed'] is not None:details+=examples_table([sample['parsed']])
                for step in sample['steps']:
                    d=tab(['生成位置','前綴','u','選中索引','選中token'],[[step['position'],' '.join(step['prefix']),step['draw'],step['choice'],step['token']]])
                    d+=tab(['特徵','φ'],zip(names,step['features']))
                    d+=tab(['token','logit','logit／溫度','調溫後機率','保留','top-k機率','CDF'],zip(vocab,step['logits'],step['scaled_logits'],step['full_probabilities'],step['keep'],step['filtered_probabilities'],step['cumulative']))
                    details+=fold('生成步 '+str(step['position']+1),d)
                inner+=fold('回放嘗試 '+str(si+1),details)
            inner+=h('這個任務學完後',4)+evaluation_table(stage['after'],vocab)
            out+=fold('任務 '+stage['task']+'：生成內容與訓練資料',inner)
        out+=h('逐次loss',4)+tab(['全程步數','任務','任務內步數','QA loss','LM loss','總loss','QA權重分母','LM權重分母'],[[u['global_step'],u['task'],u['step'],u['qa_loss'],u['lm_loss'],u['loss'],u['qa_weight_sum'],u['lm_weight_sum']] for u in branch['updates']])
        all_steps=''
        for u in branch['updates']:
            body=mat('更新前 Θ',u['theta_before'],names,vocab)
            body+=mat('總梯度 G',u['gradient'],names,vocab)
            body+=mat('更新後 Θ−ηG',u['theta_after'],names,vocab)
            body+=h('更新後輸出',4)+evaluation_table(u['evaluation_after'],vocab)
            all_steps+=fold('步 '+str(u['global_step'])+' · 任務'+u['task'],body)
        out+=fold('展開每次更新的全部120個參數',all_steps)
        out+=mat('最終參數',branch['theta_final'],names,vocab)
        out+=h('最終第一答案token與機率',4)+evaluation_table(branch['final'],vocab)
    return out


def render_q05(config,result,tables):
    q=result['Q05'];n=config['q5']['tasks']
    out=tab(['γ','舊題占合併資料比例r'],[[q['gamma'],q['r']]])
    for key,label in [('shared','共用GEN'),('task_specific','任務專屬GEN')]:
        out+=h(label)+tab(['學到第幾個任務']+['任務'+str(i+1) for i in range(n)],[[r['task']]+r[key]+[None]*(n-len(r[key])) for r in q['rows']])
    out+=h('最早任務的比例')+tab(['目前任務','共用GEN','任務專屬GEN','任務專屬GEN ÷ 共用GEN'],[[r['task'],r['first_shared'],r['first_task_specific'],r['first_share_ratio']] for r in q['rows'][1:]])
    return out


def render_q06(config,result,tables):
    q=result['Q06'];out=h('原表逐格輸入')
    out+=tab(['資料集','訓練','評估','指標','註記'],tables['table1']['rows'])
    t=tables['table2'];out+=tab(['資料集','GPT-2','其他模型'],zip(t['datasets'],t['gpt2'],t['other_models']))
    out+=h('三任務的六種順序')+tab(['方法']+['→'.join(o) for o in tables['table3']['orders']]+['原表平均','重算平均','總和','原表Std','分母6的Std','分母5的Std','極差'],[[r['method']]+r['scores']+[r['reported_mean'],r['recomputed_mean'],r['sum'],r['reported_std'],r['recomputed_std_population'],r['recomputed_std_sample'],r['range']] for r in q['three_tasks']])
    out+=h('五任務的兩種順序')+tab(['方法','正序','反序','反序－正序'],[[r['method'],r['forward'],r['reverse'],r['reverse_minus_forward']] for r in q['five_tasks']])
    out+=h('文字分類四種順序')+tab(['方法','i','ii','iii','iv','原表平均','四格重算平均'],[[r['method']]+r['scores']+[r['reported_mean'],r['recomputed_mean']] for r in q['classification']])
    out+=h('結果差距')+tab(['比較','分數差'],[[k,v] for k,v in q.items() if isinstance(v,(int,float))])
    out+=h('影片260秒的五任務表')+tab(['方法','分數'],zip(tables['video260']['methods'],tables['video260']['scores']))
    out+=h('答案評分')+tab(['量','值'],q['metric_example'].items())
    return out


RENDERERS={f'Q{i:02d}':globals()[f'render_q{i:02d}'] for i in range(1,7)}


def render_group(group,config,result,tables):
    return RENDERERS[group](config,result,tables)
