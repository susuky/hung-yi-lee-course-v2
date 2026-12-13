"""Question answering: real SQuAD 2.0 spans, null decisions, and retrieval."""
from pathlib import Path
import csv, importlib.util, json, math, platform, re, time
from collections import Counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import BertConfig, BertModel, BertTokenizerFast

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/output/question-answering-foundations-2020'
FIG=ROOT/'assets/diagrams/question-answering-foundations-2020'
DATA=ROOT/'sources/data/qa1-squad2'
MODEL=ROOT/'sources/models/bert1-google-tiny'
SEED=20261114
TRAIN_PER_CLASS=1500
EVAL_PER_CLASS=192
EXTRA_PASSAGES=128
MAX_CONTEXT=180
MAX_QUESTION=40
MAX_LENGTH=224
MAX_ANSWER=30
STEPS=600
BATCH_SIZE=16
LR=3e-4
torch.set_num_threads(4)

def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def tokenizer():
 return BertTokenizerFast(vocab_file=str(MODEL/'vocab.txt'),do_lower_case=True)

def load_metric():
 spec=importlib.util.spec_from_file_location('squad_official',DATA/'evaluate-v2.0.py')
 mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 return mod

def source_records(tok):
 groups={'train':[],'calibration':[],'heldout':[]}
 passages={k:[] for k in groups}
 stats={}
 for source in ('train','dev'):
  articles=json.loads((DATA/(source+'-v2.0.json')).read_text(encoding='utf-8'))['data']
  all_contexts=[p['context'] for a in articles for p in a['paragraphs']]
  counts=iter([len(x) for x in tok(all_contexts,add_special_tokens=False)['input_ids']])
  all_questions=[q['question'] for a in articles for p in a['paragraphs'] for q in p['qas']]
  qcounts=iter([len(x) for x in tok(all_questions,add_special_tokens=False)['input_ids']])
  st=Counter()
  for ai,a in enumerate(articles):
   split='heldout' if source=='dev' else ('calibration' if ai%10==9 else 'train')
   for pi,p in enumerate(a['paragraphs']):
    clen=next(counts);pid=f'{source}:{ai}:{pi}'
    st['paragraphs']+=1
    if clen<=MAX_CONTEXT:
     passages[split].append({'pid':pid,'title':a['title'],'article_index':ai,'paragraph_index':pi,
       'context':p['context'],'context_tokens':clen})
    for q in p['qas']:
     qlen=next(qcounts);st['questions']+=1
     if clen>MAX_CONTEXT:st['long_context']+=1;continue
     if qlen>MAX_QUESTION:st['long_question']+=1;continue
     groups[split].append({'id':q['id'],'pid':pid,'title':a['title'],'source_split':source,
       'article_index':ai,'paragraph_index':pi,'question':q['question'],'context':p['context'],
       'is_impossible':bool(q['is_impossible']),'answers':q['answers'],
       'plausible_answers':q.get('plausible_answers',[]),'context_tokens':clen,'question_tokens':qlen})
     st['eligible']+=1
  stats[source]=dict(st)
 return groups,passages,stats

def choose_unique(rows,n,rng,forbidden=()):
 banned=set(forbidden);seen=set();chosen=[];counts={}
 for flag in (False,True):
  eligible=[r for r in rows if r['is_impossible']==flag and r['context'] not in banned]
  selected=[]
  for idx in rng.permutation(len(eligible)):
   r=eligible[int(idx)]
   if r['context'] in seen:continue
   seen.add(r['context']);selected.append(r)
   if len(selected)==n:break
  if len(selected)!=n:raise ValueError((flag,len(selected),n))
  chosen+=selected;counts[str(flag)]=len(eligible)
 return [chosen[int(i)] for i in rng.permutation(len(chosen))],counts

def encode_pairs(tok,rows,with_labels=True):
 batch=tok([r['question'] for r in rows],[r['context'] for r in rows],
   padding='max_length',max_length=MAX_LENGTH,truncation=False,
   return_offsets_mapping=True,return_tensors='pt')
 offsets=batch.pop('offset_mapping')
 mask=torch.tensor([[v==1 for v in batch.sequence_ids(i)] for i in range(len(rows))])
 out=dict(batch);out['context_mask']=mask;out['offsets']=offsets
 if with_labels:
  starts=[];ends=[]
  for i,r in enumerate(rows):
   if r['is_impossible']:starts.append(0);ends.append(0);continue
   ans=r['answers'][0];begin=ans['answer_start'];end=begin+len(ans['text'])
   ids=torch.nonzero(mask[i],as_tuple=False).flatten().tolist()
   left=next(k for k in ids if int(offsets[i,k,0])<=begin<int(offsets[i,k,1]))
   right=next(k for k in ids if int(offsets[i,k,0])<end<=int(offsets[i,k,1]))
   starts.append(left);ends.append(right)
  out['start_positions']=torch.tensor(starts);out['end_positions']=torch.tensor(ends)
 return out

def prepare_data():
 OUT.mkdir(parents=True,exist_ok=True);tok=tokenizer()
 groups,passages,stats=source_records(tok);rng=np.random.default_rng(SEED)
 records={};counts={}
 records['heldout'],counts['heldout']=choose_unique(groups['heldout'],EVAL_PER_CLASS,rng)
 records['calibration'],counts['calibration']=choose_unique(groups['calibration'],EVAL_PER_CLASS,rng,
    [r['context'] for r in records['heldout']])
 records['train'],counts['train']=choose_unique(groups['train'],TRAIN_PER_CLASS,rng,
    [r['context'] for sp in ('heldout','calibration') for r in records[sp]])
 banks={}
 for split in ('calibration','heldout'):
  selected=[{k:r[k] for k in ('pid','title','article_index','paragraph_index','context','context_tokens')}
            for r in records[split]]
  seen={r['context'] for r in selected};extra=[]
  for idx in rng.permutation(len(passages[split])):
   p=passages[split][int(idx)]
   if p['context'] in seen:continue
   seen.add(p['context']);extra.append(p)
   if len(extra)==EXTRA_PASSAGES:break
  banks[split]=selected+extra
 batches=[];planrng=np.random.default_rng(SEED+1)
 while len(batches)<STEPS:
  order=planrng.permutation(len(records['train']))
  for first in range(0,len(order)-BATCH_SIZE+1,BATCH_SIZE):
   if len(batches)==STEPS:break
   batches.append(order[first:first+BATCH_SIZE].tolist())
 tensors={k:encode_pairs(tok,v) for k,v in records.items()}
 np.save(OUT/'batch-indices.npy',np.array(batches,dtype=np.int64))
 torch.save(tensors,OUT/'tokenized-data.pt')
 overlaps={}
 for a,b in (('train','calibration'),('train','heldout'),('calibration','heldout')):
  overlaps[a+'__'+b]={'paragraph_texts':len({r['context'] for r in records[a]} & {r['context'] for r in records[b]}),
   'question_ids':len({r['id'] for r in records[a]} & {r['id'] for r in records[b]}),
   'titles':len({r['title'] for r in records[a]} & {r['title'] for r in records[b]})}
 info={'seed':SEED,'source_statistics':stats,'input_limits':{'context_wordpieces':MAX_CONTEXT,'question_wordpieces':MAX_QUESTION,'sequence_length':MAX_LENGTH},
  'split_rule':'Original train articles whose index%10==9 supply calibration; other original train articles supply training. Original dev supplies heldout. Then sample one question per distinct paragraph and balance answerability.',
  'counts':{k:{'n':len(v),'answerable':sum(not r['is_impossible'] for r in v),'unanswerable':sum(r['is_impossible'] for r in v)} for k,v in records.items()},
  'eligible_per_label':counts,'overlap':overlaps,'records':records,'retrieval_banks':banks,
  'retrieval_evaluation':'Only answerable questions; original unanswerability labels are relative to their provided paragraph, not the larger retrieval corpus.'}
 dump(OUT/'dataset.json',info)
 print('PREPARED',json.dumps({'counts':info['counts'],'overlap':overlaps,'bank_sizes':{k:len(v) for k,v in banks.items()}}),flush=True)
 return info,tensors,np.array(batches,dtype=np.int64)

def config():
 c=BertConfig.from_pretrained(MODEL,local_files_only=True)
 c.hidden_dropout_prob=0.;c.attention_probs_dropout_prob=0.;c._attn_implementation='eager'
 return c

class Reader(nn.Module):
 def __init__(self,pretrained=True):
  super().__init__();c=config()
  if pretrained:self.bert=BertModel.from_pretrained(MODEL,config=c,local_files_only=True,add_pooling_layer=False,attn_implementation='eager')
  else:self.bert=BertModel(c,add_pooling_layer=False)
  with torch.random.fork_rng():
   torch.manual_seed(SEED+2);self.head=nn.Linear(c.hidden_size,2)
   nn.init.normal_(self.head.weight,std=.02);nn.init.zeros_(self.head.bias)
 def forward(self,batch):
  h=self.bert(input_ids=batch['input_ids'],attention_mask=batch['attention_mask'],
    token_type_ids=batch['token_type_ids'],return_dict=True).last_hidden_state
  scores=self.head(h);valid=batch['context_mask'].clone();valid[:,0]=True
  return scores.masked_fill(~valid[:,:,None],-10000.)

def select(batch,ids):
 return {k:v[ids] for k,v in batch.items()}

def objective(scores,batch):
 return (F.cross_entropy(scores[:,:,0],batch['start_positions'])+
         F.cross_entropy(scores[:,:,1],batch['end_positions']))/2

@torch.no_grad()
def logits(model,batch,batch_size=32):
 model.eval();out=[]
 for first in range(0,len(batch['input_ids']),batch_size):
  out.append(model(select(batch,slice(first,first+batch_size))).cpu())
 return torch.cat(out).numpy()

def train(tensors,plan):
 torch.manual_seed(SEED);model=Reader();model.train()
 initial={k:v.detach().clone() for k,v in model.state_dict().items()}
 torch.save(initial,OUT/'initial-weights.pt')
 opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01)
 trace=[];started=time.monotonic()
 for step,ids in enumerate(plan,1):
  b=select(tensors['train'],torch.from_numpy(ids));opt.zero_grad(set_to_none=True)
  score=model(b);loss=objective(score,b);loss.backward()
  grad=float(nn.utils.clip_grad_norm_(model.parameters(),1.))
  opt.step()
  trace.append({'step':step,'batch_loss':float(loss.detach()),'gradient_norm_before_clip':grad})
  if step%100==0:print('TRAIN',step,round(trace[-1]['batch_loss'],6),round(time.monotonic()-started,1),flush=True)
 torch.save(model.state_dict(),OUT/'final-weights.pt')
 dump(OUT/'training.json',{'steps':len(plan),'batch_size':BATCH_SIZE,'lr':LR,'weight_decay':.01,'clip_norm':1.,
  'optimizer':'AdamW','dropout':0,'parameters':sum(p.numel() for p in model.parameters()),
  'initialization':'google/bert_uncased_L-2_H-128_A-2 encoder plus seeded two-output head',
  'selection':'Fixed final update; heldout is evaluated after training only.',
  'elapsed_seconds':time.monotonic()-started,'trace':trace,
  'versions':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__}})
 return model

def load_reader(which='final'):
 m=Reader(pretrained=False)
 m.load_state_dict(torch.load(OUT/(which+'-weights.pt'),map_location='cpu',weights_only=True))
 return m.eval()

def span_row(row,batch,index,score):
 positions=torch.nonzero(batch['context_mask'][index],as_tuple=False).flatten().tolist()
 best=(-math.inf,0,0)
 for offset,start in enumerate(positions):
  for end in positions[offset:offset+MAX_ANSWER]:
   if start<=end<start+MAX_ANSWER:
    val=float(score[start,0]+score[end,1])
    if val>best[0]:best=(val,start,end)
 value,start,end=best;begin=int(batch['offsets'][index,start,0]);stop=int(batch['offsets'][index,end,1])
 null=float(score[0,0]+score[0,1])
 return {'id':row['id'],'pid':row['pid'],'question':row['question'],'span':row['context'][begin:stop],
  'start_token':start,'end_token':end,'start_char':begin,'end_char':stop,
  'span_score':value,'null_score':null,'null_minus_span':null-value,
  'is_impossible':row.get('is_impossible'),'answers':row.get('answers',[]),'title':row.get('title')}

def score_rows(rows,tau):
 metric=load_metric();out=[];cm=np.zeros((2,2),dtype=int)
 for r in rows:
  pred='' if r['null_minus_span']>tau else r['span']
  gold=[a['text'] for a in r['answers'] if metric.normalize_answer(a['text'])]
  if not gold:gold=['']
  exact=max(metric.compute_exact(a,pred) for a in gold)
  f1=max(metric.compute_f1(a,pred) for a in gold)
  true=int(not r['is_impossible']);emit=int(bool(pred));cm[true,emit]+=1
  out.append({**r,'prediction':pred,'exact':int(exact),'f1':float(f1)})
 n=len(out)
 result={'n':n,'exact_count':sum(x['exact'] for x in out),'em':sum(x['exact'] for x in out)/n,
  'f1':sum(x['f1'] for x in out)/n,'coverage':sum(bool(x['prediction']) for x in out)/n,
  'answerability_accuracy':int(np.trace(cm))/n,'confusion_actual_pred_no_yes':cm.tolist(),
  'answerable_em':np.mean([x['exact'] for x in out if not x['is_impossible']]).item() if cm[1].sum() else None,
  'unanswerable_em':np.mean([x['exact'] for x in out if x['is_impossible']]).item() if cm[0].sum() else None,
  'threshold':float(tau)}
 return result,out

def calibrate(rows):
 values=sorted(set(r['null_minus_span'] for r in rows))
 curve=[]
 for tau in [values[0]-1.]+values:
  result,_=score_rows(rows,tau);curve.append(result)
 best=max(curve,key=lambda r:(r['f1'],r['em'],-r['coverage'],-r['threshold']))
 return best,curve

def csv_rows(path,rows):
 fields=['id','pid','question','span','prediction','start_token','end_token','start_char','end_char',
         'span_score','null_score','null_minus_span','is_impossible','exact','f1']
 with Path(path).open('w',newline='',encoding='utf-8') as f:
  writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)

def oracle_analysis(info,tensors,model):
 summaries={};outputs={}
 for name,net in [('initial',load_reader('initial')),('final',model)]:
  saved={}
  for split in ('train','calibration','heldout'):
   scores=logits(net,tensors[split]);np.save(OUT/(name+'-'+split+'-logits.npy'),scores)
   saved[split]=[span_row(row,tensors[split],i,scores[i]) for i,row in enumerate(info['records'][split])]
  best,curve=calibrate(saved['calibration']);tau=best['threshold']
  summaries[name]={'calibration_choice':best,'splits':{}}
  for split,rows in saved.items():
   zero,_=score_rows(rows,0.)
   chosen,scored=score_rows(rows,tau)
   always,_=score_rows(rows,min(r['null_minus_span'] for r in rows)-1.)
   forced,_=score_rows(rows,max(r['null_minus_span'] for r in rows))
   summaries[name]['splits'][split]={'threshold_zero':zero,'calibrated':chosen,
    'always_abstain':always,'always_answer':forced}
   dump(OUT/(name+'-'+split+'-predictions.json'),scored)
   csv_rows(OUT/(name+'-'+split+'-predictions.csv'),scored)
  dump(OUT/(name+'-calibration-curve.json'),curve)
  outputs[name]=saved
 dump(OUT/'oracle-results.json',summaries)
 print('ORACLE',json.dumps(summaries['final']['splits']['heldout']),flush=True)
 return summaries,outputs

def tfidf_index(contexts,questions):
 from scipy.sparse import csr_matrix,save_npz
 def terms(s):
  words=re.findall(r'[a-z0-9]+',s.lower())
  return words+[words[i]+' '+words[i+1] for i in range(len(words)-1)]
 docs=[Counter(terms(x)) for x in contexts]
 vocab=sorted(set(t for d in docs for t in d));lookup={t:i for i,t in enumerate(vocab)}
 df=np.zeros(len(vocab),dtype=int)
 for d in docs:
  for t in d:df[lookup[t]]+=1
 idf=np.log((1+len(docs))/(1+df))+1.
 def matrix(counters):
  rr=[];cc=[];vv=[]
  for i,c in enumerate(counters):
   for t,count in c.items():
    if t in lookup:rr.append(i);cc.append(lookup[t]);vv.append((1+math.log(count))*idf[lookup[t]])
  a=csr_matrix((vv,(rr,cc)),shape=(len(counters),len(vocab)),dtype=np.float64)
  norms=np.sqrt(np.asarray(a.multiply(a).sum(axis=1)).ravel())
  inv=np.zeros_like(norms);np.divide(1.,norms,out=inv,where=norms>0)
  return a.multiply(inv[:,None]).tocsr(),norms
 dm,dnorm=matrix(docs);qm,qnorm=matrix([Counter(terms(q)) for q in questions])
 scores=(qm@dm.T).toarray()
 save_npz(OUT/'retrieval-document-tfidf.npz',dm);save_npz(OUT/'retrieval-question-tfidf.npz',qm)
 np.savez_compressed(OUT/'retrieval-index-arrays.npz',document_frequency=df,idf=idf,document_norms=dnorm,question_norms=qnorm,scores=scores)
 dump(OUT/'retrieval-vocabulary.json',vocab)
 return scores

def retrieval_analysis(info,model,threshold):
 tok=tokenizer();source=[r for r in info['records']['heldout'] if not r['is_impossible']]
 bank=info['retrieval_banks']['heldout']
 scores=tfidf_index([p['context'] for p in bank],[r['question'] for r in source])
 rank=np.argsort(-scores,axis=1,kind='stable')[:,:5]
 pairs=[]
 for i,row in enumerate(source):
  for j in rank[i]:
   p=bank[int(j)]
   pairs.append({**row,'context':p['context'],'pid':p['pid'],'title':p['title']})
 batch=encode_pairs(tok,pairs,with_labels=False);torch.save(batch,OUT/'retrieval-tokenized-data.pt')
 z=logits(model,batch);np.save(OUT/'retrieval-logits.npy',z)
 candidates=[span_row(row,batch,i,z[i]) for i,row in enumerate(pairs)]
 all_rows=[];summaries={}
 metric=load_metric()
 for k in (1,3,5):
  rows=[];hits=0;substring_hits=0
  for i,source_row in enumerate(source):
   cs=candidates[i*5:i*5+k]
   winner=min(range(k),key=lambda j:cs[j]['null_minus_span'])
   chosen=cs[winner]
   gold_hit=source_row['pid'] in [bank[int(j)]['pid'] for j in rank[i,:k]]
   hits+=gold_hit
   gold_strings=[metric.normalize_answer(a['text']) for a in source_row['answers']]
   hit=any(g and g in metric.normalize_answer(bank[int(j)]['context']) for g in gold_strings for j in rank[i,:k])
   substring_hits+=hit
   rows.append({**chosen,'original_pid':source_row['pid'],'retrieval_k':k,'gold_passage_found':gold_hit,
    'gold_answer_substring_found':hit,'winner_rank':winner+1,'bank_index':int(rank[i,winner]),
    'retrieval_score':float(scores[i,rank[i,winner]]),'source_question_index':i})
  forced,forced_rows=score_rows(rows,max(r['null_minus_span'] for r in rows))
  calibrated,cal_rows=score_rows(rows,threshold)
  summaries[str(k)]={'gold_passage_recall':hits/len(source),'gold_passage_hits':hits,
    'gold_answer_substring_recall':substring_hits/len(source),'forced_answer':forced,
    'transferred_oracle_threshold':calibrated,
    'correct_with_gold_passage_missing':sum(r['exact'] for r in forced_rows if not r['gold_passage_found']),
    'em_given_gold_passage_found':sum(r['exact'] for r in forced_rows if r['gold_passage_found'])/hits if hits else None}
  for a,b in zip(forced_rows,cal_rows):a['prediction_at_oracle_threshold']=b['prediction'];a['exact_at_oracle_threshold']=b['exact']
  all_rows+=forced_rows
 dump(OUT/'retrieval-results.json',{'n_questions':len(source),'bank_size':len(bank),'top_k':summaries,
   'ranking':'cosine TF-IDF over explicit unigram/bigram vocabulary; tf=1+log(count), idf=log((1+N)/(1+df))+1',
   'reader_ranking':'Largest span-minus-null score within its own passage; then choose largest across retrieved passages.',
   'gold_recall_definition':'Retrieval of the annotated paragraph. Another paragraph may contain a valid answer, so this is not treated as a hard accuracy ceiling.'})
 dump(OUT/'retrieval-predictions.json',all_rows)
 dump(OUT/'retrieval-candidates.json',{'questions':source,'bank':bank,'top5_bank_indices':rank.tolist(),'candidates':candidates})
 with (OUT/'retrieval-predictions.csv').open('w',newline='',encoding='utf-8') as f:
  fields=['id','retrieval_k','original_pid','pid','winner_rank','gold_passage_found','gold_answer_substring_found','span','prediction','prediction_at_oracle_threshold','exact','exact_at_oracle_threshold','f1','null_minus_span','retrieval_score']
  w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(all_rows)
 print('RETRIEVAL',json.dumps(summaries),flush=True)
 return json.loads((OUT/'retrieval-results.json').read_text(encoding='utf-8'))

def policy_followup(calibration,heldout):
 values=sorted(set(r['null_minus_span'] for r in calibration))
 rows=[]
 for fp_cost in (1.,3.):
  options=[]
  for tau in [values[0]-1.]+values:
   score,_=score_rows(calibration,tau);cm=score['confusion_actual_pred_no_yes']
   risk=(fp_cost*cm[0][1]+cm[1][0])/len(calibration)
   options.append((risk,score['coverage'],tau,score))
  risk,coverage,tau,cal=min(options,key=lambda x:(x[0],x[1],x[2]))
  test,_=score_rows(heldout,tau)
  rows.append({'false_answer_cost':fp_cost,'false_abstain_cost':1.,'calibration_risk':risk,'calibration':cal,'heldout':test})
 dump(OUT/'cost-sensitive-followup.json',{'definition':'Cost uses answerability mistakes: an answer on an unanswerable item, or abstention on an answerable item. Content correctness is reported separately as EM/F1.','rows':rows})
 return rows

def selected_examples(info,outputs,summaries):
 metric=load_metric();tau=summaries['final']['calibration_choice']['threshold']
 labels={}
 for policy,threshold,prefix in [('calibrated',tau,''),('threshold_zero',0.,'threshold_zero_')]:
  _,rows=score_rows(outputs['final']['heldout'],threshold)
  for name,predicate,reverse in [
   ('correct_answer',lambda r:not r['is_impossible'] and r['exact'] and bool(r['prediction']),False),
   ('correct_abstention',lambda r:r['is_impossible'] and r['exact'],True),
   ('false_answer',lambda r:r['is_impossible'] and bool(r['prediction']),False),
   ('false_abstention',lambda r:not r['is_impossible'] and not r['prediction'],True),
   ('wrong_span',lambda r:not r['is_impossible'] and bool(r['prediction']) and not r['exact'],False)]:
   eligible=[(i,r) for i,r in enumerate(rows) if predicate(r)]
   if eligible:
    i,r=sorted(eligible,key=lambda x:x[1]['null_minus_span'],reverse=reverse)[0]
    original=info['records']['heldout'][i]
    labels[prefix+name]={'index':i,**original,**r,'decision_policy':policy,'decision_threshold':threshold,
     'plausible_answer_exact':any(metric.compute_exact(a['text'],r['prediction']) for a in original['plausible_answers'])}
 dump(OUT/'selected-examples.json',labels)
 return labels

def run():
 info,tensors,plan=prepare_data();model=train(tensors,plan)
 summary,outputs=oracle_analysis(info,tensors,model)
 retrieval=retrieval_analysis(info,model,summary['final']['calibration_choice']['threshold'])
 follow=policy_followup(outputs['final']['calibration'],outputs['final']['heldout'])
 examples=selected_examples(info,outputs,summary)
 results={'oracle':summary,'retrieval':retrieval,'followup':follow,'selected_examples':{k:{'index':v['index'],'id':v['id']} for k,v in examples.items()}}
 dump(OUT/'results.json',results)
 return results

if __name__=='__main__':run()
