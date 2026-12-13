"""Spring 2017 generation lab: real 20x20 Pokemon palette sequences.
Run from repository root: python experiments/deepgenerative2017_train.py
"""
from pathlib import Path
import json,math,time,copy,argparse
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/output/deepgenerative2017'
DATA=ROOT/'sources/data/ml2023-hw08-pokemon2016'
SEED=20170427
class PixelLSTM(nn.Module):
 def __init__(self):
  super().__init__();self.embedding=nn.Embedding(168,32);self.rnn=nn.LSTM(32,96,batch_first=True);self.head=nn.Linear(96,167)
 def forward(self,x,state=None):
  h,state=self.rnn(self.embedding(x),state);return self.head(h),state
def batch(x):
 return torch.cat([torch.full((len(x),1),167,dtype=torch.long),x[:,:-1]],1),x
@torch.no_grad()
def evaluate(model,x):
 model.eval();nll=[]
 for b in x.split(32):
  inp,y=batch(b);logits,_=model(inp);nll.append(F.cross_entropy(logits.transpose(1,2),y,reduction='none').cpu().numpy())
 nll=np.concatenate(nll);target=x.numpy()
 return {'mean_nll':float(nll.mean()),'bits_per_pixel':float(nll.mean()/math.log(2)),'per_image_nll':nll.mean(1).tolist(),'foreground_mean_nll':float(nll[target!=0].mean()),'foreground_pixels':int((target!=0).sum()),'all_pixels':int(target.size)}
def baselines(x,train):
 a=train.numpy()
 pos=np.ones((400,167),dtype=np.float64)
 for row in a:pos[np.arange(400),row]+=1
 pos/=pos.sum(1,keepdims=True)
 trans=np.ones((168,167),dtype=np.float64)
 for row in a:
  prev=np.r_[167,row[:-1]]
  np.add.at(trans,(prev,row),1)
 trans/=trans.sum(1,keepdims=True)
 y=x.numpy();prev=np.concatenate([np.full((len(y),1),167),y[:,:-1]],1)
 ans={}
 for name,prob in [('position_only',pos[np.arange(400)[None,:],y]),('previous_color',trans[prev,y])]:
  nll=-np.log(prob);ans[name]={'mean_nll':float(nll.mean()),'bits_per_pixel':float(nll.mean()/math.log(2)),'foreground_mean_nll':float(nll[y!=0].mean()),'per_image_nll':nll.mean(1).tolist()}
 return ans,pos,trans
@torch.no_grad()
def generate(model,prefixes,rule,seed,temperature=1.0):
 model.eval();g=torch.Generator().manual_seed(seed)
 n,p=prefixes.shape;seq=torch.empty((n,400),dtype=torch.long);seq[:,:p]=prefixes
 state=None;prev=torch.full((n,1),167,dtype=torch.long)
 logp=[];choices=[]
 for t in range(400):
  logits,state=model(prev,state);logits=logits[:,0];probs=(logits/temperature).softmax(-1)
  if t<p:choice=prefixes[:,t]
  elif rule=='greedy':choice=probs.argmax(-1)
  elif rule=='sample':choice=torch.multinomial(probs,1,generator=g)[:,0]
  elif rule=='replace10':
   choice=probs.argmax(-1);mask=torch.rand(n,generator=g)<.1
   # Lecture specifies another color. Draw uniformly from the remaining 166 colors.
   other=torch.randint(166,(n,),generator=g);other=other+(other>=choice).long()
   choice=torch.where(mask,other,choice)
  else:raise ValueError(rule)
  seq[:,t]=choice;logp.append(probs.gather(1,choice[:,None])[:,0].log().tolist())
  prev=choice[:,None]
 return seq.numpy(),np.asarray(logp).T
def savej(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=1200);args=ap.parse_args()
 OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);torch.manual_seed(SEED);np.random.seed(SEED)
 raw=np.loadtxt(DATA/'pixel_color.txt',dtype=np.int64);palette=np.loadtxt(DATA/'colormap.txt',dtype=np.uint8)
 # Exact tuple grouping keeps identical images in one group; no digest mechanism.
 groups={}
 for row_id,row in enumerate(raw):groups.setdefault(tuple(row.tolist()),[]).append(row_id)
 unique=np.array(list(groups),dtype=np.int64);members=list(groups.values())
 order=np.random.default_rng(SEED).permutation(len(unique))
 nv=max(1,len(unique)//10);nt=nv
 split={'train':order[:-nv-nt].tolist(),'validation':order[-nv-nt:-nt].tolist(),'test':order[-nt:].tolist()}
 xs={k:torch.from_numpy(unique[v]) for k,v in split.items()}
 schedule=np.random.default_rng(SEED+1).integers(0,len(xs['train']),size=(args.steps,32))
 np.savez_compressed(OUT/'data.npz',raw=raw,unique=unique,palette=palette,batch_indices=schedule,**{k:np.array(v) for k,v in split.items()})
 config={'seed':SEED,'steps':args.steps,'batch_size':32,'embedding':32,'hidden':96,'layers':1,'colors':167,'bos':167,'sequence_length':400,'optimizer':'Adam','lr':.002,'gradient_clip_norm':5.,'split_seed':SEED,'split_unit':'unique full 400-color sequence','split_indices':split,'groups_original_row_ids':members,'checkpoint_selection':'lowest validation mean NLL, evaluated at step 0 and every 50 steps; test evaluated after training','loss':'mean over 32*400 next-color negative log probabilities','source_rows':len(raw),'unique_rows':len(unique),'threads':2,'dtype':'float32','torch_version':torch.__version__}
 model=PixelLSTM();config['parameters']=sum(p.numel() for p in model.parameters());optimizer=torch.optim.Adam(model.parameters(),lr=.002)
 savej(OUT/'config.json',config)
 initial={'state_dict':copy.deepcopy(model.state_dict()),'optimizer':copy.deepcopy(optimizer.state_dict()),'step':0}
 torch.save(initial,OUT/'initial.pt')
 history=[];best=float('inf');start=time.time()
 def check(step):
  nonlocal best
  ev=evaluate(model,xs['validation'])
  row={'step':step,'validation_nll':ev['mean_nll'],'validation_foreground_nll':ev['foreground_mean_nll'],'elapsed_seconds':time.time()-start}
  history.append(row)
  if ev['mean_nll']<best:
   best=ev['mean_nll'];torch.save({'state_dict':copy.deepcopy(model.state_dict()),'optimizer':copy.deepcopy(optimizer.state_dict()),'step':step,'validation_nll':best},OUT/'best.pt')
  savej(OUT/'history.json',history);print(json.dumps(row),flush=True)
 check(0)
 first={}
 for step,ids in enumerate(schedule,1):
  model.train();inp,y=batch(xs['train'][torch.from_numpy(ids)]);optimizer.zero_grad(set_to_none=True)
  logits,_=model(inp);loss=F.cross_entropy(logits.transpose(1,2),y);loss.backward()
  grad_norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),5.))
  if step==1:
   first={'batch_train_indices':ids.tolist(),'batch_unique_indices':[split['train'][int(i)] for i in ids],'loss':float(loss.detach()),'unclipped_gradient_norm':grad_norm,'clip_factor':min(1.,5./(grad_norm+1e-6)),'first_logits':logits.detach()[0,:3,:].tolist(),'gradient_parameter_norms':{n:float(p.grad.norm()) for n,p in model.named_parameters()}}
  optimizer.step()
  if step==1:torch.save({'state_dict':copy.deepcopy(model.state_dict()),'optimizer':copy.deepcopy(optimizer.state_dict()),'step':1},OUT/'step1.pt');savej(OUT/'first_update.json',first)
  if step%50==0 or step==args.steps:check(step)
 torch.save({'state_dict':copy.deepcopy(model.state_dict()),'optimizer':copy.deepcopy(optimizer.state_dict()),'step':args.steps,'validation_nll':history[-1]['validation_nll']},OUT/'last.pt')
 results={'config':config,'checkpoints':{},'baselines':{},'generation':{},'elapsed_seconds':time.time()-start}
 for tag in ['initial','best','last']:
  ck=torch.load(OUT/(tag+'.pt'),map_location='cpu',weights_only=False);model.load_state_dict(ck['state_dict'])
  results['checkpoints'][tag]={'step':ck['step'],'splits':{k:evaluate(model,v) for k,v in xs.items()}}
 for k,x in xs.items():
  b,pos,trans=baselines(x,xs['train']);results['baselines'][k]=b
 np.savez_compressed(OUT/'baseline_probabilities.npz',position=pos,previous_color=trans)
 model.load_state_dict(torch.load(OUT/'best.pt',map_location='cpu',weights_only=False)['state_dict'])
 # First six held-out rows in the fixed permutation, before seeing results.
 chosen=xs['test'][:6];cases=[];arrays={}
 for p in [200,100,0]:
  for rule in ['greedy','sample','replace10']:
   seed=SEED+100+p+['greedy','sample','replace10'].index(rule)
   seq,lp=generate(model,chosen[:,:p],rule,seed)
   key=f'prefix{p}_{rule}';arrays[key]=seq;arrays[key+'_logp']=lp
   cases.append({'key':key,'prefix_length':p,'rule':rule,'seed':seed,'temperature':1.,'test_indices':list(range(6)),'unique_indices':split['test'][:6],'original_row_ids':[members[i] for i in split['test'][:6]],'total_logp':lp.sum(1).tolist(),'generated_foreground_pixels':(seq[:,p:]!=0).sum(1).tolist()})
 seq,lp=generate(model,torch.empty((16,0),dtype=torch.long),'sample',SEED+999)
 arrays['scratch16']=seq;arrays['scratch16_logp']=lp;arrays['targets']=chosen.numpy()
 np.savez_compressed(OUT/'generation.npz',**arrays)
 results['generation']={'cases':cases,'scratch16_seed':SEED+999,'same_prefix_all_rules':True,'samples_selected':'first six fixed test indices; scratch first sixteen generated with fixed seed','replace10':'argmax, then independently with probability 0.1 choose uniformly from the other 166 colors; pedagogical explicit interpretation of lecture perturbation'}
 savej(OUT/'results.json',results)
 print(json.dumps({'complete':True,'best_step':results['checkpoints']['best']['step'],'best_test':results['checkpoints']['best']['splits']['test']['mean_nll'],'elapsed':time.time()-start}),flush=True)
if __name__=='__main__':main()
