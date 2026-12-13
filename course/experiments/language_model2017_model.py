"""Common word-LM implementation and exact five-choice scoring used by the lesson."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import json,csv,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(1);torch.set_num_interop_threads(1)
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/output/language-modeling-2017'
D=json.loads((OUT/'data.json').read_text('utf-8'))
V=D['vocabulary_size'];PAD=V;BOS=V+1;EMBED=32;HIDDEN=64
class LanguageModel(nn.Module):
 def __init__(self,kind,seed=11,vocabulary=V,embedding=EMBED,hidden=HIDDEN):
  super().__init__();self.kind=kind;self.vocabulary=vocabulary;self.pad=vocabulary;self.bos=vocabulary+1
  torch.manual_seed(seed);self.emb=nn.Embedding(vocabulary+2,embedding,padding_idx=self.pad)
  if kind=='ff4':self.core=nn.Linear(4*embedding,hidden)
  elif kind=='rnn':self.core=nn.RNN(embedding,hidden,batch_first=True)
  elif kind=='lstm':self.core=nn.LSTM(embedding,hidden,batch_first=True)
  else:raise ValueError(kind)
  self.output=nn.Linear(hidden,vocabulary);g=torch.Generator().manual_seed(seed+9000)
  with torch.no_grad():
   self.emb.weight.copy_(torch.randn(self.emb.weight.shape,generator=g)*.05);self.emb.weight[self.pad].zero_()
   self.output.weight.copy_((torch.rand(self.output.weight.shape,generator=g)*2-1)/math.sqrt(hidden));self.output.bias.zero_()
 def hidden(self,x):
  e=self.emb(x)
  if self.kind=='ff4':
   t=e.shape[1];p=F.pad(e,(0,0,3,0))
   return torch.tanh(self.core(torch.cat([p[:,k:k+t] for k in range(4)],dim=-1)))
  return self.core(e)[0]
 def forward(self,x):return self.output(self.hidden(x))
def state(model):return {k:v.detach().numpy().copy() for k,v in model.state_dict().items()}
def loadstate(model,arrays,prefix=''):
 model.load_state_dict({k:torch.from_numpy(arrays[prefix+k].copy()) for k in model.state_dict()})
def xy(target,pad=PAD,bos=BOS):
 y=torch.tensor(target,dtype=torch.long);x=torch.cat([torch.full((len(y),1),bos,dtype=torch.long),y[:,:-1]],dim=1)
 y=y.clone();y[y==pad]=-100;return x,y
@torch.no_grad()
def evaluate(model,target,batch=32):
 model.eval();logs=np.zeros(target.shape,np.float32);pred=np.full(target.shape,-1,np.int32)
 for s in range(0,len(target),batch):
  a=target[s:s+batch];x,y=xy(a,model.pad,model.bos);z=model(x);lp=F.log_softmax(z,dim=-1);mask=y!=-100
  picked=lp.gather(-1,y.clamp_min(0).unsqueeze(-1)).squeeze(-1)
  logs[s:s+len(a)]=torch.where(mask,picked,0).numpy();pred[s:s+len(a)]=torch.where(mask,z.argmax(-1),-1).numpy()
 mask=target!=model.pad;n=int(mask.sum());ce=-float(logs.astype(np.float64).sum())/n
 return {'ce':ce,'ppl':math.exp(ce),'accuracy':float((pred[mask]==target[mask]).mean()),'tokens':n},logs,pred
def pack_sequences(rows):
 a=np.full((len(rows),max(map(len,rows))),PAD,np.int32)
 for i,ids in enumerate(rows):a[i,:len(ids)]=ids
 return a
def questions_data():
 q=D['questions'];a=pack_sequences([r for z in q for r in z['ids']])
 ans={int(r['id']):ord(r['answer'].lower())-97 for r in csv.DictReader((ROOT/'datasets/language-modeling-2017/original/benchris19-test_answer.csv').open(encoding='utf-8-sig'))}
 return a,np.repeat([z['blank_index'] for z in q],5),np.array([ans[z['id']] for z in q])
def question_summary(logs,y):
 blank=np.repeat([q['blank_index'] for q in D['questions']],5)
 at=logs[np.arange(len(logs)),blank].reshape(-1,5);full=logs.sum(axis=1,dtype=np.float64).reshape(-1,5)
 left=np.array([logs[i,:b].sum(dtype=np.float64) for i,b in enumerate(blank)]).reshape(-1,5);right=full-left-at
 pf=full.argmax(1);pb=at.argmax(1);known=np.array([all(t!=0 for t in q['choice_ids']) for q in D['questions']])
 summary={'blank_accuracy':float((pb==y).mean()),'full_accuracy':float((pf==y).mean()),'blank_correct':int((pb==y).sum()),'full_correct':int((pf==y).sum()),'questions':len(y),'changed':int((pf!=pb).sum()),'wrong_to_right':int(((pb!=y)&(pf==y)).sum()),'right_to_wrong':int(((pb==y)&(pf!=y)).sum()),'known_options_questions':int(known.sum()),'known_blank_accuracy':float((pb[known]==y[known]).mean()),'known_full_accuracy':float((pf[known]==y[known]).mean()),'blank_ties':int(np.sum(np.sum(np.isclose(at,at.max(1,keepdims=True),rtol=0,atol=1e-7),axis=1)>1)),'full_ties':int(np.sum(np.sum(np.isclose(full,full.max(1,keepdims=True),rtol=0,atol=1e-7),axis=1)>1))}
 return summary,{'blank_scores':at,'full_scores':full,'prefix_scores':left,'suffix_scores':right,'blank_predictions':pb,'full_predictions':pf,'answers':y,'all_options_known':known}
@torch.no_grad()
def generate(model,seed,temp,prompt='the'):
 index={w:i for i,w in enumerate(D['vocabulary'])};ids=[BOS]+[index.get(w,0) for w in prompt.split()]
 g=torch.Generator().manual_seed(seed);generated=[]
 for t in range(40):
  p=torch.softmax(model(torch.tensor([ids]))[0,-1]/temp,0);w=int(torch.multinomial(p,1,generator=g));generated.append(w)
  if w==1:break
  ids.append(w)
 return {'temperature':temp,'seed':seed,'prompt':prompt,'ids':generated,'text':' '.join(D['vocabulary'][w] for w in generated)}
