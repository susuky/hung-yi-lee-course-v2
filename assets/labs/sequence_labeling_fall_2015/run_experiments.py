"""Run editable sequence-labeling examples and the shared-sentence training comparison."""
from pathlib import Path
import argparse,copy,csv,json,math,itertools
import numpy as np
from sequence_core import analyze,chain,ctc_analysis,features,fit_hmm,names,neural_gradient,objective_examples,original_hmm,plain,single_updates,train_structured,corpus_metrics
ROOT=Path(__file__).resolve().parents[3]
LAB=Path(__file__).resolve().parent

def merge(base,overrides):
 value=copy.deepcopy(base)
 for key,item in overrides.items():
  value[key]=merge(value[key],item) if isinstance(item,dict) and isinstance(value.get(key),dict) else copy.deepcopy(item)
 return value

def load_config(overrides=None):
 data=json.loads((LAB/'data.json').read_text(encoding='utf-8'))
 return merge(data,overrides or {})

def nineteen(config):
 a,b,c=config['counts'];nv=a/(a+c);nd=c/(a+c);va=b/(a+b)
 old=[nv*va,nd];new=[nv*config['illustrative_V_a_potential'],nd]
 return {'counts':config['counts'],'candidate_order':['V','D'],'HMM_potentials':old,'HMM_posterior':[v/sum(old) for v in old],'illustrative_potentials':new,'illustrative_posterior':[v/sum(new) for v in new],'loglik_gradient_scores':[-old[0]/sum(old),1-old[1]/sum(old)]}


def greedy_example(config):
 tags=config['tags'];T=config['steps'];initial=config['initial'];transition=config['transition']
 dp=chain(np.zeros((T,len(tags))),np.log(transition),np.log(initial),np.zeros(len(tags)),tags)
 greedy=[int(np.argmax(initial))]
 for _ in range(1,T):greedy.append(int(np.argmax(transition[greedy[-1]])))
 paths=[]
 for path in itertools.product(range(len(tags)),repeat=T):
  probability=initial[path[0]]*math.prod(transition[a][b] for a,b in zip(path,path[1:]))
  paths.append({'path':[tags[i] for i in path],'probability':probability})
 return {'input':config,'paths':paths,'greedy':[tags[i] for i in greedy],'MAP':dp['MAP'],'node_marginals':dp['node_marginals'],'marginal_decoding':[tags[int(np.argmax(row))] for row in dp['node_marginals']]}

def compute(data):
 mini=data['mini'];sup=data['supervised_example'];f=data['original_feature'];training=data['training']
 print('Computing lecture examples and editable chain...',flush=True)
 results={'inputs':copy.deepcopy(data),'original_hmm':original_hmm(data['original_hmm']),
 'supervised_counts':{'MLE':fit_hmm(sup['corpus'],sup['tags'],sup['vocabulary'],0.),'add_one':fit_hmm(sup['corpus'],sup['tags'],sup['vocabulary'],1.)},
 'nineteen':nineteen(data['nineteen_example']),
 'original_feature':{'input':f,'names':names(f['tags'],f['vocabulary']),'features':features(f['observations'],f['gold'],f['tags'],f['vocabulary']).tolist()},
 'mini':single_updates(mini['weights'],mini['observations'],mini['gold'],mini['tags'],mini['vocabulary'],mini['eta'],mini['lambda']),
 'constrained_mini':analyze(mini['weights'],mini['observations'],mini['gold'],mini['tags'],mini['vocabulary'],mini['forbidden_edges']),
 'greedy':greedy_example(data['greedy_example']),'neural':neural_gradient(mini),'objectives':objective_examples(data['objectives']),'ctc':ctc_analysis(data['ctc'])}
 hybrid=data['hybrid'];ratio=[p/q for p,q in zip(hybrid['posterior'],hybrid['prior'])]
 results['hybrid']={'posterior':hybrid['posterior'],'prior':hybrid['prior'],'ratio':ratio,'normalized_ratio':[x/sum(ratio) for x in ratio]}
 hmm=fit_hmm(training['train'],training['tags'],training['vocabulary'],training['smoothing'])
 results['training']={'HMM_parameters':hmm,'feature_names':names(training['tags'],training['vocabulary']),'models':{
 'HMM':{'method':'HMM','weights':hmm['weights'],'history':[{'epoch':0,'train':corpus_metrics(hmm['weights'],training['train'],training['tags'],training['vocabulary']),'validation':corpus_metrics(hmm['weights'],training['validation'],training['tags'],training['vocabulary'])}],'trace':[],'focus':analyze(hmm['weights'],training['focus']['x'],training['focus']['y'],training['tags'],training['vocabulary'])}}}
 for method in ['CRF','Perceptron','SSVM']:
  print('Training '+method+' for '+str(training['epochs'])+' full-batch updates...',flush=True)
  results['training']['models'][method]=train_structured(hmm['weights'],training['train'],training['validation'],training['focus'],training['tags'],training['vocabulary'],method,training['epochs'],training['learning_rates'][method],training['lambda'])
 return results

def write_csv(path,rows):
 path.parent.mkdir(parents=True,exist_ok=True)
 if not rows:return
 fields=list(dict.fromkeys(key for row in rows for key in row))
 with path.open('w',newline='',encoding='utf-8-sig') as f:
  writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
  for row in rows:writer.writerow({k:json.dumps(plain(v),ensure_ascii=False) if isinstance(v,(dict,list,tuple,np.ndarray)) else plain(v) for k,v in row.items()})

def export_tables(results,directory):
 target=Path(directory)/'tables';target.mkdir(parents=True,exist_ok=True);manifest=[]
 def save(name,rows):
  write_csv(target/(name+'.csv'),rows);manifest.append({'name':name,'path':'tables/'+name+'.csv','rows':len(rows)})
 mini=results['mini']['initial'];dp=mini['dynamic_programming'];tags=dp['tags']
 save('original-hmm-paths',results['original_hmm']['result']['paths'])
 save('original-hmm-viterbi',results['original_hmm']['result']['dynamic_programming']['comparisons'])
 save('original-feature',[{'coordinate':n,'count':v} for n,v in zip(results['original_feature']['names'],results['original_feature']['features'])])
 save('greedy-paths',results['greedy']['paths']);save('mini-paths',mini['paths']);save('mini-viterbi',dp['comparisons']);save('mini-forward',dp['forward_terms']);save('mini-backward',dp['backward_terms'])
 save('mini-nodes',[{'time':t+1,**dict(zip(tags,row))} for t,row in enumerate(dp['node_marginals'])])
 save('mini-edges',[{'from_time':t+1,'from':tags[i],'to':tags[j],'probability':p} for t,mat in enumerate(dp['edge_marginals']) for i,row in enumerate(mat) for j,p in enumerate(row)])
 save('mini-features',[{'coordinate':name,**{' '.join(row['path']):row['features'][i] for row in mini['paths']}} for i,name in enumerate(mini['feature_names'])])
 save('mini-hessian',[{'coordinate':name,**dict(zip(mini['feature_names'],mini['covariance_Hessian'][i]))} for i,name in enumerate(mini['feature_names'])])
 updates=[]
 for method,r in results['mini']['updates'].items():
  for i,name in enumerate(mini['feature_names']):updates.append({'method':method,'coordinate':name,'before':r['weights_before'][i],'gradient':r['gradient'][i],'after':r['weights_after'][i]})
 save('mini-updates',updates);save('constrained-mini-paths',results['constrained_mini']['paths'])
 save('ctc-paths',results['ctc']['paths']);save('ctc-labels',results['ctc']['labels'])
 for i,target_result in enumerate(results['ctc']['targets'],1):
  save('ctc-target'+str(i)+'-forward',[{'time':t+1,**{'state'+str(s)+':'+target_result['extended_target'][s]:v for s,v in enumerate(row)}} for t,row in enumerate(target_result['alpha'])])
  save('ctc-target'+str(i)+'-gradient',[{'time':t+1,**dict(zip(results['ctc']['alphabet'],row))} for t,row in enumerate(target_result['NLL_gradient_logits'] or [])])
 history=[];weight_rows=[];example_rows=[];focus_paths=[]
 for method,r in results['training']['models'].items():
  for step in r['history']:
   history.append({'model':method,'epoch':step['epoch'],**{split+'_'+metric:step[split][metric] for split in ['train','validation'] for metric in ['mean_NLL','sentence_average_error','pooled_token_error','sequence_accuracy']}})
  for step in r['trace']:
   for i,name in enumerate(results['training']['feature_names']):
    weight_rows.append({'model':method,'epoch':step['epoch'],'coordinate':name,'before':step['weights_before'][i],'data_gradient':step['mean_data_gradient'][i],'L2_gradient':step['regularization_gradient'][i],'gradient':step['gradient'][i],'after':step['weights_after'][i]})
   for i,row in enumerate(step['per_example'],1):example_rows.append({'model':method,'epoch':step['epoch'],'example':i,**row})
  for row in r['focus']['paths']:focus_paths.append({'model':method,**row})
 save('training-history',history);save('training-every-weight-update',weight_rows);save('training-every-example-gradient',example_rows);save('training-focus-all-paths',focus_paths)
 for model_key in ['MLE','add_one']:
  h=results['supervised_counts'][model_key]
  save('supervised-'+model_key+'-transition',[{'from':tag,**dict(zip(h['tags']+['end'],h['transition_including_end_probabilities'][i]))} for i,tag in enumerate(h['tags'])])
  save('supervised-'+model_key+'-emission',[{'tag':tag,**dict(zip(h['vocabulary'],h['emission_probabilities'][i]))} for i,tag in enumerate(h['tags'])])
 (Path(directory)/'tables.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
 return manifest

def run(data,output):
 output=Path(output);output.mkdir(parents=True,exist_ok=True)
 (output/'data.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
 result=compute(data);manifest=export_tables(result,output)
 from sequence_figures import make_figures
 figures=make_figures(result,output/'figures')
 result['outputs']={'tables':manifest,'figures':figures}
 (output/'results.json').write_text(json.dumps(plain(result),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
 print(json.dumps({'output':str(output),'tables':len(manifest),'figures':len(figures),'training_updates':sum(len(x['trace']) for x in result['training']['models'].values())}),flush=True)
 return result

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--data');ap.add_argument('--overrides');ap.add_argument('--output',default=str(LAB/'runs/default'));args=ap.parse_args()
 data=json.loads(Path(args.data).read_text(encoding='utf-8')) if args.data else load_config()
 if args.overrides:data=merge(data,json.loads(Path(args.overrides).read_text(encoding='utf-8')))
 run(data,args.output)
if __name__=='__main__':main()
