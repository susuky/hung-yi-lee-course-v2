"""Small calculations accompanying the QA foundations lesson."""
import json,math,re
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import question_answering_foundations2020 as q

def run():
 metric=q.load_metric();out={}
 score=torch.tensor([1.1,2.,.2,-.5,.1],dtype=torch.float64)
 out['word_classifier']={'labels':['John','Mary','Kitchen','No','Maybe'],'scores':score.tolist(),'probabilities':score.softmax(0).tolist()}
 choice=torch.tensor([2.,-1.,.5],dtype=torch.float64)
 out['choice_scoring']={'scores':choice.tolist(),'independent_yes_probabilities':choice.sigmoid().tolist(),
  'softmax_probabilities':choice.softmax(0).tolist(),
  'binary_loss_sum':float(F.binary_cross_entropy_with_logits(choice,torch.tensor([1.,0.,0.],dtype=torch.float64),reduction='sum')),
  'choice_cross_entropy':float(F.cross_entropy(choice[None,:],torch.tensor([0])))}
 starts=np.array([.1,.1,.7,.1,0,0,0]);ends=np.array([0,0,0,.2,.6,.2,0])
 pairs=[{'start':i+1,'end':j+1,'product':float(starts[i]*ends[j])} for i in range(7) for j in range(i,7)]
 out['lecture_span']={'start_probabilities':starts.tolist(),'end_probabilities':ends.tolist(),'legal_pairs':pairs,
  'best':max(pairs,key=lambda x:x['product']),'negative_log_likelihood_sum':float(-np.log(.7)-np.log(.6)),
  'negative_log_likelihood_mean':float(( -np.log(.7)-np.log(.6))/2)}
 z=torch.tensor([[3.,3.],[0.,4.],[4.,0.]],dtype=torch.float64,requires_grad=True)
 loss=(F.cross_entropy(z[:,0][None],torch.tensor([0]))+F.cross_entropy(z[:,1][None],torch.tensor([0])))/2
 loss.backward()
 legal=[{'start':i,'end':j,'score':float(z.detach()[i,0]+z.detach()[j,1])} for i in (1,2) for j in range(i,3)]
 best=max(legal,key=lambda r:r['score']);null=float(z.detach()[0].sum())
 out['null_without_individual_maxima']={'positions':['CLS','w1','w2'],'start_logits':z.detach()[:,0].tolist(),'end_logits':z.detach()[:,1].tolist(),
  'start_argmax':int(z.detach()[:,0].argmax()),'end_argmax':int(z.detach()[:,1].argmax()),
  'legal_pairs':legal,'null_score':null,'best_span':best,'null_minus_span':null-best['score'],
  'loss_on_null':float(loss.detach()),'gradient':z.grad.tolist(),
  'start_probabilities':z.detach()[:,0].softmax(0).tolist(),'end_probabilities':z.detach()[:,1].softmax(0).tolist()}
 out['score_shift']={'before':{'A':{'span':4,'null':2,'margin':2},'B':{'span':5,'null':6,'margin':-1}},
  'after_add_100_to_all_B_start_and_end_logits':{'A':{'span':4,'null':2,'margin':2},'B':{'span':205,'null':206,'margin':-1}}}
 context='The exhibition opens on Monday and closes on Friday.'
 answer='Monday and Friday'
 tokens=list(re.finditer(r'\S+',context));spans=[]
 for i,a in enumerate(tokens):
  for j in range(i,len(tokens)):
   pred=context[a.start():tokens[j].end()]
   spans.append({'start_word':i,'end_word':j,'text':pred,'f1':float(metric.compute_f1(answer,pred)),'em':metric.compute_exact(answer,pred)})
 best=max(spans,key=lambda s:(s['f1'],-(s['end_word']-s['start_word']+1),-s['start_word']))
 out['pseudo_extract']={'context':context,'generated_answer':answer,'best_contiguous_span':best,
  'candidate_count':len(spans),'exact_answer_occurs':answer in context}
 v=np.array([[1.,0.],[.95,.05],[.9,.1],[0.,1.]])
 v=v/np.linalg.norm(v,axis=1,keepdims=True)
 similarity=v@v.T;agreement=(similarity.sum(1)-1)/3
 repeated=np.concatenate([v[:3],np.repeat(v[3:4],6,axis=0)])
 repeated_sim=repeated@repeated.T;repeat_agreement=(repeated_sim.sum(1)-1)/(len(repeated)-1)
 out['agreement_illustration']={'representations':v.tolist(),'pairwise_cosine':similarity.tolist(),
  'mean_other_cosine':agreement.tolist(),'reader_confidence':[.7,.6,.5,.95],
  'duplicated_outlier_count':6,'agreement_after_duplicates':repeat_agreement.tolist(),
  'scope':'An explicit mean-cosine teaching calculation; V-Net learns cross-passage attention and verification rather than applying this fixed average.'}
 components=np.array([[.01,.1,.11],[.0001,.04,.032],[.0055,.077,.12],[.0027,.081,.13],[.00058,.079,.051],[.0058,.091,.27]],dtype=np.float64)
 product=components.prod(1)
 out['vnet_paper_table6']={'columns':['boundary','content','verification'],'components':components.tolist(),'products':product.tolist(),
  'boundary_winner_one_based':int(components[:,0].argmax())+1,'product_winner_one_based':int(product.argmax())+1,
  'source':'V-Net, ACL 2018, PDF page 7, Table 6; scores are the rounded values printed in the table.'}
 cases=[('The red car','red car'),('red red car','red car'),('',''),('Paris','')]
 out['official_scoring']=[{'gold':a,'prediction':b,'em':metric.compute_exact(a,b),'f1':float(metric.compute_f1(a,b))} for a,b in cases]
 q.dump(q.OUT/'mechanisms.json',out);return out

if __name__=='__main__':run()
