"""Readable full tables for the executed notebooks; no head()/row truncation."""
from pathlib import Path
import html,json,math
from IPython.display import HTML,display,Image
from sequence_core import plain
def text(value):
 if isinstance(value,float):
  if not math.isfinite(value):return '-inf' if value<0 else 'inf'
  return format(value,'.10g')
 if isinstance(value,(list,tuple)):
  if all(isinstance(x,str) for x in value):return ' '.join(value) or '空字串'
  return '['+', '.join(text(x) for x in value)+']'
 if isinstance(value,dict):return json.dumps(plain(value),ensure_ascii=False)
 if value is None:return '—'
 return str(value)
def table(headers,rows,caption=''):
 return '<div class="seq-scroll" tabindex="0"><table>'+('<caption>'+html.escape(caption)+'</caption>' if caption else '')+'<thead><tr>'+''.join('<th scope="col">'+html.escape(str(h))+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(('<th scope="row">' if i==0 else '<td>')+html.escape(text(v))+('</th>' if i==0 else '</td>') for i,v in enumerate(row))+'</tr>' for row in rows)+'</tbody></table></div>'
def records(rows,columns=None,caption=''):
 columns=columns or list(dict.fromkeys(k for row in rows for k in row))
 return table(columns,[[row.get(k) for k in columns] for row in rows],caption)
def matrix(rows,columns,caption='',row_labels=None):
 return table(['位置',*columns],[[row_labels[i] if row_labels else i+1,*row] for i,row in enumerate(rows)],caption)
def details(title,body):return '<details><summary>'+html.escape(title)+'</summary>'+body+'</details>'
def para(s):return '<p>'+html.escape(s)+'</p>'
def heading(s):return '<h3>'+html.escape(s)+'</h3>'
def show(body):
 display(HTML('<style>.seq-report{max-width:100%;line-height:1.65}.seq-report .seq-scroll{overflow:auto;max-width:100%;margin:12px 0}.seq-report table{border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:13px}.seq-report td,.seq-report th{padding:6px 10px;border-bottom:1px solid #d9e2ec;white-space:nowrap;text-align:right}.seq-report th{font-weight:600}.seq-report caption{text-align:left;font-weight:600;padding:8px 0}.seq-report details{margin:12px 0}.seq-report summary{cursor:pointer;font-weight:600}.seq-report pre{white-space:pre-wrap}</style><div class="seq-report">'+body+'</div>'))
def dp_html(dp):
 tags=dp['tags'];out=matrix(dp['unary'],tags,'unary')
 out+=matrix(dp['transition'],tags,'transition：列為前標籤',tags)+table(['標籤','start','end'],[[tag,dp['start'][i],dp['end'][i]] for i,tag in enumerate(tags)])
 out+=matrix(dp['delta'],tags,'Viterbi δ')+records(dp['comparisons'],caption='每一格的前驅比較')+matrix(dp['backpointers'],tags,'回溯指標')
 out+=matrix(dp['log_alpha'],tags,'log α')+matrix(dp['alpha'],tags,'α')+records(dp['forward_terms'],caption='全部 forward 輸入')
 out+=matrix(dp['log_beta_excludes_current'],tags,'log β：排除當前 unary')+matrix(dp['beta_excludes_current'],tags,'β')+records(dp['backward_terms'],caption='全部 backward 輸入')
 out+=matrix(dp['node_marginals'],tags,'node marginals')
 for t,edge in enumerate(dp['edge_marginals']):out+=matrix(edge,tags,'edge %d→%d'%(t+1,t+2),tags)
 out+=table(['量','值'],[['MAP',dp['MAP']],['MAP 分數',dp['max_score']],['log Z',dp['logZ']],['Z',dp['Z']]])
 return out
def paths_html(r):
 return records(r['paths'],['path','score','potential','posterior','hamming','augmented_score'],'全部候選路徑')
def show_inputs(data):
 show(para('以下是這次執行的完整輸入。修改上方 OVERRIDES 後重新執行，就會使用新設定計算。')+details('完整參數與語料','<pre>'+html.escape(json.dumps(data,ensure_ascii=False,indent=2))+'</pre>'))
def show_originals(r):
 c=r['original_hmm']['parameters'];z=r['original_hmm']['result']
 out=heading('原課四詞 HMM')+table(['位置','詞','gold'],[[i+1,x,c['gold'][i]] for i,x in enumerate(c['observations'])])
 out+=matrix(c['emission'],c['vocabulary'],'本句使用的 emission',c['tags'])+para(c['emission_scope'])
 out+=details('256 條路徑，含所有零機率候選',paths_html(z))+details('原例完整 Viterbi 與 forward–backward',dp_html(z['dynamic_programming']))
 out+=table(['量','值'],[['P(x)',z['dynamic_programming']['Z']],['P(g,x)',math.exp(z['gold_score'])],['P(g|x)',z['gold_probability']],['MAP',z['dynamic_programming']['MAP']]])
 for method,c in r['supervised_counts'].items():
  body=matrix(c['transition_including_end_counts'],c['tags']+['end'],'transition 計數',c['tags'])+matrix(c['transition_including_end_probabilities'],c['tags']+['end'],'transition 機率',c['tags'])
  body+=matrix(c['emission_counts'],c['vocabulary'],'emission 計數',c['tags'])+matrix(c['emission_probabilities'],c['vocabulary'],'emission 機率',c['tags'])
  body+=table(['標籤','start 計數','start 機率'],[[tag,c['start_counts'][i],c['start_probabilities'][i]] for i,tag in enumerate(c['tags'])])
  out+=details('四句語料：'+method,body)
 out+=heading('原十九例')+records([r['nineteen']])
 f=r['original_feature'];out+=heading('原句的二十七維特徵')+table(['座標','次數'],list(zip(f['names'],f['features'])))
 show(out)
def show_mini(r):
 z=r['mini']['initial'];dp=z['dynamic_programming']
 out=table(['詞','gold'],[[z['observations'],z['gold']]])+table(['座標','權重','gold 特徵','期望特徵','NLL 梯度'],[[name,z['weights'][i],z['gold_features'][i],z['expected_features'][i],z['gradient_NLL'][i]] for i,name in enumerate(z['feature_names'])])
 out+=paths_html(z)+table(['座標',*[''.join(p['path']) for p in z['paths']]],[[name,*[p['features'][i] for p in z['paths']]] for i,name in enumerate(z['feature_names'])],'所有候選的完整特徵')
 out+=dp_html(dp)+details('完整 Hessian',matrix(z['covariance_Hessian'],z['feature_names'],'Cov(φ)',z['feature_names']))
 show(out)
def show_updates(r):
 z=r['mini']['initial'];out=''
 for method,update in r['mini']['updates'].items():
  body=para('η='+text(update['eta'])+'，λ='+text(update['lambda']))
  body+=table(['座標','舊權重','完整梯度','新權重'],[[name,update['weights_before'][i],update['gradient'][i],update['weights_after'][i]] for i,name in enumerate(z['feature_names'])])
  body+=paths_html(update['after'])+table(['量','更新前','更新後'],[['MAP',z['dynamic_programming']['MAP'],update['after']['dynamic_programming']['MAP']],['P(g|x)',z['gold_probability'],update['after']['gold_probability']],['NLL',z['NLL'],update['after']['NLL']],['hinge',z['hinge'],update['after']['hinge']]])
  out+=heading(method)+body
 out+=details('SSVM 的 loss-augmented Viterbi',dp_html(z['augmented_dynamic_programming']))
 show(out)
def show_neural_and_constraints(r):
 z=r['constrained_mini'];ne=r['neural'];tags=z['dynamic_programming']['tags'];vocab=r['inputs']['mini']['vocabulary']
 g=r['greedy'];out=heading('貪婪、整條 MAP、逐點邊際')+records(g['paths'])+matrix(g['node_marginals'],g['input']['tags'],'兩個位置的邊際')+table(['決策','結果'],[['貪婪',g['greedy']],['整條 MAP',g['MAP']],['逐點邊際',g['marginal_decoding']]])+heading('合法邊限制')+para('禁止邊：'+text(r['inputs']['mini']['forbidden_edges']))+paths_html(z)+details('受限的全部 DP 表',dp_html(z['dynamic_programming']))
 out+=heading('posterior / prior')+records([r['hybrid']])
 out+=heading('Neural CRF 的鏈式法則')+matrix(ne['W'],vocab,'W',tags)+matrix(ne['H'],vocab,'hidden vectors')+matrix(ne['unary'],tags,'W h')
 out+=matrix(ne['NLL_gradient_unary'],tags,'∂NLL/∂unary')
 for t,grad in enumerate(ne['per_position_W_gradient']):out+=matrix(grad,vocab,'第 %d 點對 W 的貢獻'%(t+1),tags)
 out+=matrix(ne['NLL_gradient_W'],vocab,'加總後 ∂NLL/∂W',tags)+matrix(ne['NLL_gradient_hidden'],vocab,'∂NLL/∂hidden')
 show(out)
def show_ctc_and_objectives(r):
 obj=r['objectives'];ctc=r['ctc'];out=heading('不同目標與不同平均')+records(obj['probability_models'])+records(obj['binary_metrics'])+records([{k:v for k,v in obj.items() if k not in ['probability_models','binary_metrics']}])
 out+=heading('CTC：全部對齊路徑')+matrix(ctc['probabilities'],ctc['alphabet'],'逐 frame 機率')+records(ctc['paths'])+records(ctc['labels'])+table(['決策','結果'],[['最佳單一路徑',ctc['best_path']['path']],['最佳單一路徑 collapse 後',ctc['best_path']['label']],['最佳 label sequence',ctc['best_label']]])
 for target in ctc['targets']:
  title='目標 '+text(target['target']);columns=[str(i)+':'+s for i,s in enumerate(target['extended_target'])]
  body=matrix(target['alpha'],columns,'forward α')+matrix(target['log_alpha'],columns,'log α')+records(target['transitions'])
  body+=table(['計算法','目標機率'],[['forward',target['probability']],['全路徑枚舉',target['enumerated_probability']]])
  if target['conditioned_frame_marginals'] is not None:
   body+=para('固定輸出目標後，對所有有效對齊的 frame 標籤做加權平均；NLL 對 logits 的梯度為原 frame 機率減去此條件邊際。')
   body+=matrix(target['conditioned_frame_marginals'],ctc['alphabet'],'條件在目標下的 frame 邊際')+matrix(target['NLL_gradient_logits'],ctc['alphabet'],'CTC NLL 對 logits 的梯度')
  out+=heading(title)+body
 show(out)

def show_training(r):
 config=r['inputs']['training'];models=r['training']['models'];out=heading('共用資料與起點')
 out+=para('語料是這份講義新增的小型教學資料。三個判別式方法從同一份 HMM log 參數起跑；每輪累積全訓練集的平均梯度。')
 out+=records(config['train'],caption=str(len(config['train']))+' 句訓練語料')+records(config['validation'],caption=str(len(config['validation']))+' 句 validation 語料')+records([config['focus']],caption='另外完整展開的 focus 句')
 rows=[]
 for method,model in models.items():
  last=model['history'][-1];focus=model['focus']
  rows.append([method,last['epoch'],last['train']['mean_NLL'],last['validation']['mean_NLL'],last['validation']['sentence_average_error'],last['validation']['pooled_token_error'],last['validation']['sequence_accuracy'],focus['dynamic_programming']['MAP'],focus['gold_probability']])
 out+=table(['方法','資料梯度非零的輪數','總輪數'],[[method,sum(any(abs(v)>1e-12 for v in step['mean_data_gradient']) for step in model['trace']),len(model['trace'])] for method,model in models.items() if model['trace']],'檢查每種目標何時還會推動參數')
 out+=heading('同一句話的最後結果')+para('CRF、perceptron、SSVM 的分數都可以用 exp(score)/Z 形成一個條件分布，所以下表同時列正規化後的機率作對照。各自的訓練目標分別是 NLL、perceptron loss 與 structured hinge。')
 out+=table(['模型','更新次數','train NLL','validation NLL','逐句平均錯誤','合併 token 錯誤','整句正確率','focus MAP','focus P(g|x)'],rows)
 out+=details('全部最終參數',table(['座標',*models.keys()],[[name,*[m['weights'][i] for m in models.values()]] for i,name in enumerate(r['training']['feature_names'])]))
 for method,model in models.items():
  focus=model['focus'];body=table(['量','值'],[['gold',focus['gold']],['MAP',focus['dynamic_programming']['MAP']],['gold 分數',focus['gold_score']],['log Z',focus['dynamic_programming']['logZ']],['P(g|x)',focus['gold_probability']]])
  body+=paths_html(focus)+details('完整動態規劃與邊際',dp_html(focus['dynamic_programming']))
  body+=records(model['history'][-1]['validation']['rows'],caption='每句 validation 的預測')
  out+=details(method+'：focus 全部路徑與每句預測',body)
 show(out)
def show_training_trace(r):
 out=para('每個模型、每一輪、每個座標都保留更新前權重、資料梯度、L2 梯度與更新後權重。每筆資料的梯度也完整列出；它們的平均加上正則項，就是該輪的完整梯度。')
 names=r['training']['feature_names']
 for method,model in r['training']['models'].items():
  if not model['trace']:continue
  body=table(['輪次','train NLL','validation NLL','validation 逐句錯誤'],[[s['epoch'],s['train']['mean_NLL'],s['validation']['mean_NLL'],s['validation']['sentence_average_error']] for s in model['history']])
  for step in model['trace']:
   detail=table(['量','值'],[['η',step['eta']],['λ',step['lambda']],['更新前目標',step['objective_before']],['focus 更新前',step['focus_before']],['focus 更新後',step['focus_after']]])
   detail+=table(['座標','舊權重','平均資料梯度','L2 梯度','完整梯度','新權重'],[[name,step['weights_before'][i],step['mean_data_gradient'][i],step['regularization_gradient'][i],step['gradient'][i],step['weights_after'][i]] for i,name in enumerate(names)])
   examples=step['per_example']
   detail+=records([{'資料':i+1,**{k:row[k] for k in ['x','gold','MAP','loss_augmented_MAP','gold_probability','NLL','hinge','training_loss']}} for i,row in enumerate(examples)])
   detail+=details('這一輪每筆資料的完整梯度',table(['座標',*['資料 '+str(i+1) for i in range(len(examples))]],[[name,*[row['gradient_loss'][j] for row in examples]] for j,name in enumerate(names)]))
   detail+=details('這一輪每筆資料的期望特徵',table(['座標',*['資料 '+str(i+1) for i in range(len(examples))]],[[name,*[row['expected_features'][j] for row in examples]] for j,name in enumerate(names)]))
   body+=details('第 '+str(step['epoch'])+' 輪',detail)
  out+=details(method+'：'+str(len(model['trace']))+' 輪完整記錄',body)
 show(out)
def show_outputs(r,run_dir,root):
 relative=Path(run_dir).relative_to(root).as_posix()
 def link(path,title):return '<a href="../'+html.escape(relative+'/'+path,quote=True)+'">'+html.escape(title)+'</a>'
 out=para('下列檔案都由這次實際執行產生，CSV 保留全部列。')+'<ul><li>'+link('data.json','本次完整輸入')+'</li><li>'+link('results.json','本次完整結果與每輪記錄')+'</li></ul>'
 out+=table(['表格','列數'],[[item['name'],item['rows']] for item in r['outputs']['tables']])
 out+='<ul>'+''.join('<li>'+link(item['path'],item['name'])+'</li>' for item in r['outputs']['tables'])+'</ul>'
 show(out)
def show_figures(r,run_dir):
 for path in r['outputs']['figures']:
  display(Image(filename=str(Path(run_dir)/path)))
