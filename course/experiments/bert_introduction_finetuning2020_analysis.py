"""Saved-model mechanisms and evaluation for the BERT introduction lesson."""
from pathlib import Path
import csv,json,math
import numpy as np
import torch
from torch.nn import functional as F
import bert_introduction_finetuning2020 as lab

def load(mode,stage='final'):
 m=lab.FineTuneModel(mode)
 m.load_state_dict(torch.load(lab.OUT/(mode+'-'+stage+'.pt'),map_location='cpu',weights_only=True))
 return m.eval()

def mechanisms():
 data=torch.load(lab.OUT/'tokenized-data.pt',weights_only=True)
 gradient_rows=[]
 b=lab.batch_select(data['train'],slice(0,8))
 for mode in lab.MODES:
  m=load(mode,'initial');m.zero_grad(set_to_none=True)
  logits=m(b);loss=F.cross_entropy(logits,b['labels']);loss.backward()
  rows=[]
  for name,p in m.named_parameters():
   rows.append({'name':name,'n':p.numel(),'trainable':p.requires_grad,'has_gradient':p.grad is not None,
    'gradient_norm':None if p.grad is None else float(p.grad.double().norm()),
    'gradient_max':None if p.grad is None else float(p.grad.abs().max())})
  gradient_rows.append({'mode':mode,'loss':float(loss.detach()),'parameters':rows})
 # A frozen multiplication can still carry the derivative of a trainable value.
 v=torch.tensor(.5,dtype=torch.float64,requires_grad=True)
 out=4*(v*(3*2));loss=.5*(out-5)**2
 g=torch.autograd.grad(loss,v)[0]
 v2=torch.tensor(.5,dtype=torch.float64,requires_grad=True)
 with torch.no_grad():blocked=4*(v2*(3*2))
 scalar={'x':2,'frozen_first_weight':3,'adapter_scale':.5,'frozen_last_weight':4,
   'target':5,'output':float(out.detach()),'loss':float(loss.detach()),'adapter_gradient':float(g),
   'output_requires_grad_after_no_grad':blocked.requires_grad}
 start=np.array([.15,.25,.60]);end=np.array([.55,.35,.10])
 joint=start[:,None]*end[None,:];valid=np.triu(np.ones((3,3),bool))
 scores=np.where(valid,joint,-np.inf);best=np.unravel_index(np.argmax(scores),scores.shape)
 qa={'start':start.tolist(),'end':end.tolist(),'joint':joint.tolist(),
  'independent_1based':[int(start.argmax()+1),int(end.argmax()+1)],
  'valid_best_1based':[int(best[0]+1),int(best[1]+1)],'valid_best_probability_product':float(joint[best]),
  'gold_1based':[2,2],'gold_nll':float(-np.log(start[1])-np.log(end[1]))}
 names=['[CLS]','x1','x2','[SEP]','y1','y2'];n=len(names);prefix=4
 allowed=np.zeros((n,n),bool)
 for i in range(n):
  allowed[i,:prefix]=True
  if i>=prefix:allowed[i,:i+1]=True
 energies=np.arange(n*n,dtype=float).reshape(n,n)/20
 probs=np.exp(energies-energies.max(1,keepdims=True))
 probs/=probs.sum(1,keepdims=True)
 masked=np.where(allowed,np.exp(energies-energies.max(1,keepdims=True)),0)
 masked/=masked.sum(1,keepdims=True)
 mask={'tokens':names,'prefix_length':prefix,'allowed':allowed.astype(int).tolist(),
  'energies':energies.tolist(),'full_attention':probs.tolist(),'prefix_attention':masked.tolist(),
  'separator_future_mass_full':float(probs[3,4:].sum()),
  'separator_future_mass_prefix':float(masked[3,4:].sum())}
 widths={'classification':2,'token_tagging':5,'qa_start_end':2,'generation':30522}
 heads={}
 for name,k in widths.items():
  bias=name!='qa_start_end'
  heads[name]={'hidden':128,'output_size':k,'bias':bias,'parameters':128*k+(k if bias else 0),
    'example_output_shape':[2,k] if name=='classification' else [2,8,k]}
 train=json.loads((lab.OUT/'training.json').read_text(encoding='utf-8'))
 base_params=sum(p.numel() for p in load('frozen').bert.parameters())
 memory={}
 for r in train['routes']:
  mode=r['mode'];p=r['trainable_parameters']
  count=10*r['total_parameters'] if mode in ('full','random') else base_params+10*p
  memory[mode]={'trainable':p,'ten_tasks_stored_parameters':count,'float32_mib':count*4/(1024**2)}
 result={'gradient_routes':gradient_rows,'scalar_frozen_chain':scalar,'span_decoding':qa,
   'prefix_mask':mask,'head_shapes':heads,'memory':memory,'base_parameters':base_params,
   'attention_pairs_per_head_layer':{str(t):t*t for t in [64,128,512,1024]}}
 lab.dump(lab.OUT/'mechanisms.json',result)
 return result

@torch.no_grad()
def contextual_features():
 texts=['The bank was beside the river.','The bank was covered with grass.',
        'The bank approved my loan.','The bank raised the interest rate.']
 tok=lab.tokenizer();b=tok(texts,padding=True,return_tensors='pt')
 m=load('frozen');out=m.bert(**b,output_hidden_states=True,return_dict=True)
 bank_id=tok.convert_tokens_to_ids('bank')
 positions=[int((row==bank_id).nonzero()[0]) for row in b['input_ids']]
 vectors=[]
 word=m.bert.embeddings.word_embeddings(b['input_ids'])
 for h in [word,*out.hidden_states]:
  vectors.append(torch.stack([h[i,p] for i,p in enumerate(positions)]).numpy())
 vectors=np.stack(vectors)
 normalized=vectors/np.linalg.norm(vectors,axis=-1,keepdims=True)
 cosines=normalized@normalized.transpose(0,2,1)
 np.savez_compressed(lab.OUT/'contextual-bank.npz',vectors=vectors,cosines=cosines,**{k:v.numpy() for k,v in b.items()})
 pair=tok('The movie is good.','It is not boring.',return_tensors='pt')
 record={'texts':texts,'token_lists':[tok.convert_ids_to_tokens(row.tolist()) for row in b['input_ids']],
   'bank_token_id':bank_id,'bank_positions_0based':positions,
   'stages':['word lookup','embedding + position + segment + LayerNorm','encoder layer 1','encoder layer 2'],
   'cosine_matrices':cosines.tolist(),
   'pair_example':{'texts':['The movie is good.','It is not boring.'],
     'tokens':tok.convert_ids_to_tokens(pair['input_ids'][0].tolist()),
     **{k:v[0].tolist() for k,v in pair.items()}}}
 lab.dump(lab.OUT/'contextual-bank.json',record)
 return record

@torch.no_grad()
def evaluation():
 data=torch.load(lab.OUT/'tokenized-data.pt',weights_only=True)
 ds=json.loads((lab.OUT/'dataset.json').read_text(encoding='utf-8'))
 train=json.loads((lab.OUT/'training.json').read_text(encoding='utf-8'))
 all_rows=[];predictions={};scores={}
 for mode in lab.MODES:
  m=load(mode);ev=lab.evaluate(m,data['heldout'])
  scores[mode]=lab.public_metric(ev);predictions[mode]=ev['predictions']
  for i,row in enumerate(ds['records']['heldout']):
   all_rows.append({'mode':mode,'heldout_index':i,'source_dev_index':row['source_index'],
     'text':row['text'],'label':row['label'],'prediction':int(ev['predictions'][i]),
     'p_negative':float(ev['probabilities'][i,0]),'p_positive':float(ev['probabilities'][i,1]),
     'nll':float(-np.log(ev['probabilities'][i,row['label']]))})
 with (lab.OUT/'heldout-predictions.csv').open('w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(all_rows[0]));w.writeheader();w.writerows(all_rows)
 labels=data['heldout']['labels'].numpy()
 both_full_random={'both_correct':int(((predictions['full']==labels)&(predictions['random']==labels)).sum()),
  'only_full_correct':int(((predictions['full']==labels)&(predictions['random']!=labels)).sum()),
  'only_random_correct':int(((predictions['full']!=labels)&(predictions['random']==labels)).sum()),
  'both_wrong':int(((predictions['full']!=labels)&(predictions['random']!=labels)).sum())}
 # Fixed record choice: largest wrong-class confidence in the final full model.
 full_rows=[r for r in all_rows if r['mode']=='full']
 wrong=[r for r in full_rows if r['label']!=r['prediction']]
 wrong.sort(key=lambda r:-(r['p_positive'] if r['prediction']==1 else r['p_negative']))
 examples=[]
 for r in wrong[:5]:
  examples.append({'heldout_index':r['heldout_index'],'text':r['text'],'label':r['label'],
    'routes':[v for v in all_rows if v['heldout_index']==r['heldout_index']]})
 # Restore each encoder group to its initial value, keeping the trained head.
 initial=torch.load(lab.OUT/'full-initial.pt',weights_only=True)
 final=torch.load(lab.OUT/'full-final.pt',weights_only=True)
 rollback=[]
 for group,prefix in [('embeddings','bert.embeddings.'),('layer_1','bert.encoder.layer.0.'),('layer_2','bert.encoder.layer.1.')]:
  state={k:(initial[k] if k.startswith(prefix) else v) for k,v in final.items()}
  m=load('full');m.load_state_dict(state)
  rollback.append({'group':group,'scores':lab.public_metric(lab.evaluate(m,data['heldout']))})
 result={'heldout_scores':scores,'full_random_paired_outcomes':both_full_random,
   'highest_confidence_full_errors':examples,'rollback':rollback,
   'fixed_endpoint_best_observed':{r['mode']:{'fixed_step':len(r['batch_trace']),
      'fixed_correct':r['scores']['heldout']['correct'],
      'best_monitored_correct':max(h['heldout']['correct'] for h in r['history']),
      'first_best_step':max(r['history'],key=lambda h:h['heldout']['correct'])['step']} for r in train['routes']}}
 lab.dump(lab.OUT/'evaluation.json',result)
 return result

@torch.no_grad()
def interpolation():
 data=torch.load(lab.OUT/'tokenized-data.pt',weights_only=True)
 subsets={'train_64':lab.batch_select(data['train'],slice(0,64)),
          'heldout_128':lab.batch_select(data['heldout'],slice(0,128))}
 rows=[];arrays={}
 for mode in ('full','random'):
  m=load(mode);a=torch.load(lab.OUT/(mode+'-initial.pt'),weights_only=True)
  b=torch.load(lab.OUT/(mode+'-final.pt'),weights_only=True)
  for alpha in [-.5,0,.25,.5,.75,1,1.25,1.5]:
   state={k:(a[k]+alpha*(v-a[k]) if k.startswith('bert.') else v) for k,v in b.items()}
   m.load_state_dict(state)
   row={'mode':mode,'alpha':alpha,'head':'final head held fixed','scores':{}}
   for split,batch in subsets.items():
    ev=lab.evaluate(m,batch);row['scores'][split]=lab.public_metric(ev)
    arrays[mode+'_'+str(alpha)+'_'+split]=ev['logits']
   rows.append(row)
 result={'formula':'encoder(theta)=initial+alpha*(final-initial), classification head fixed at final',
    'subsets':'first 64 selected train records; first 128 original dev records',
    'coordinate':'dimensionless alpha along each model own initial-to-final direction; direction norms differ',
    'rows':rows}
 np.savez_compressed(lab.OUT/'interpolation-logits.npz',**arrays)
 lab.dump(lab.OUT/'interpolation.json',result)
 return result

def main():
 m=mechanisms();c=contextual_features();e=evaluation();i=interpolation()
 lab.dump(lab.OUT/'results.json',{'training':json.loads((lab.OUT/'training.json').read_text(encoding='utf-8')),
    'mechanisms':m,'contextual_features':c,'evaluation':e,'interpolation':i})
 print(json.dumps({'modes':{k:v['correct'] for k,v in e['heldout_scores'].items()},
  'paired':e['full_random_paired_outcomes'],'scalar_gradient':m['scalar_frozen_chain']['adapter_gradient'],
  'span':m['span_decoding']['valid_best_1based'],'results':str(lab.OUT/'results.json')},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
