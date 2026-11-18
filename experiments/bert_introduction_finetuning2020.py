"""BERT introduction and fine-tuning: five fixed routes on real SST-2."""
from pathlib import Path
from copy import deepcopy
import csv,json,math,time,platform
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import transformers
from transformers import BertConfig,BertModel,BertTokenizer

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/output/bert-introduction-finetuning-2020'
FIG=ROOT/'assets/diagrams/bert-introduction-finetuning-2020'
MODEL=ROOT/'sources/models/bert1-google-tiny'
DATA=ROOT/'sources/data/bert1-sst2/SST-2'
SEED=20261114
TRAIN_PER_CLASS=256
STEPS=320
BATCH_SIZE=16
MAX_LENGTH=64
LEARNING_RATE=3e-4
ADAPTER_WIDTH=16
MODES=('frozen','weighted','adapter','full','random')
torch.set_num_threads(4)

def dump(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def tokenizer():
 return BertTokenizer(vocab_file=str(MODEL/'vocab.txt'),do_lower_case=True)

def config():
 c=BertConfig.from_pretrained(MODEL,local_files_only=True)
 c.hidden_dropout_prob=0.0
 c.attention_probs_dropout_prob=0.0
 c._attn_implementation='eager'
 return c

def prepare_data():
 OUT.mkdir(parents=True,exist_ok=True)
 tok=tokenizer()
 def read(split):
  with (DATA/(split+'.tsv')).open(encoding='utf-8') as f:
   return [{'source_split':split,'source_index':i,'text':r['sentence'].strip(),'label':int(r['label'])}
           for i,r in enumerate(csv.DictReader(f,delimiter='\t'))]
 tr=read('train');dev=read('dev')
 dev_text={r['text'].lower() for r in dev}
 seen=set();eligible=[];overlap=duplicates=0
 for r in tr:
  s=r['text'].lower()
  if s in dev_text:overlap+=1;continue
  if s in seen:duplicates+=1;continue
  seen.add(s);eligible.append(r)
 rng=np.random.default_rng(SEED)
 selected=[]
 for label in (0,1):
  rows=[r for r in eligible if r['label']==label]
  selected.extend(rows[int(i)] for i in rng.choice(len(rows),TRAIN_PER_CLASS,replace=False))
 selected=[selected[int(i)] for i in rng.permutation(len(selected))]
 records={'train':selected,'heldout':dev}
 tensors={};lengths={}
 for split,rows in records.items():
  texts=[r['text'] for r in rows]
  lens=np.array([len(tok.encode(t,add_special_tokens=True)) for t in texts])
  batch=tok(texts,padding='max_length',truncation=True,max_length=MAX_LENGTH,return_tensors='pt')
  batch['labels']=torch.tensor([r['label'] for r in rows],dtype=torch.long)
  tensors[split]=dict(batch)
  lengths[split]={'n':len(rows),'labels':np.bincount(batch['labels'].numpy(),minlength=2).tolist(),
                 'original_token_lengths':lens.tolist(),'truncated':int((lens>MAX_LENGTH).sum()),
                 'min_tokens':int(lens.min()),'max_tokens':int(lens.max()),'mean_tokens':float(lens.mean())}
 plan_rng=np.random.default_rng(SEED+1);plan=[]
 while len(plan)<STEPS:
  order=plan_rng.permutation(len(selected))
  for start in range(0,len(order),BATCH_SIZE):
   if len(plan)==STEPS:break
   plan.append(order[start:start+BATCH_SIZE].tolist())
 plan=np.array(plan,dtype=np.int64)
 np.save(OUT/'batch-indices.npy',plan)
 torch.save(tensors,OUT/'tokenized-data.pt')
 dump(OUT/'dataset.json',{'source':'GLUE SST-2.zip, original train.tsv and dev.tsv',
   'train_source_count':len(tr),'heldout_source_count':len(dev),'eligible_unique_train':len(eligible),
   'exact_dev_texts_excluded':overlap,'later_duplicate_train_texts_excluded':duplicates,
   'selection_seed':SEED,'selection':'256 unique texts per label, then fixed shuffle',
   'heldout':'all 872 original dev rows, never used by the optimizer',
   'normalization_for_overlap':'strip then lower','records':records,'lengths':lengths})
 return tensors,plan

class AdapterOutput(nn.Module):
 """Houlsby placement: projection -> adapter -> outer residual -> original LayerNorm."""
 def __init__(self,original,width):
  super().__init__()
  self.dense=original.dense
  self.dropout=original.dropout
  self.LayerNorm=original.LayerNorm
  h=self.dense.out_features
  self.adapter_down=nn.Linear(h,width)
  self.adapter_up=nn.Linear(width,h)
  nn.init.normal_(self.adapter_down.weight,std=1e-3)
  nn.init.normal_(self.adapter_up.weight,std=1e-3)
  nn.init.zeros_(self.adapter_down.bias);nn.init.zeros_(self.adapter_up.bias)
 def forward(self,hidden_states,input_tensor):
  z=self.dropout(self.dense(hidden_states))
  z=z+self.adapter_up(F.gelu(self.adapter_down(z)))
  return self.LayerNorm(z+input_tensor)

class FineTuneModel(nn.Module):
 def __init__(self,mode):
  super().__init__();self.mode=mode;c=config()
  with torch.random.fork_rng():
   torch.manual_seed(2002)
   if mode=='random':self.bert=BertModel(c,add_pooling_layer=False)
   else:self.bert=BertModel.from_pretrained(MODEL,config=c,local_files_only=True,add_pooling_layer=False,attn_implementation='eager')
  if mode in ('frozen','weighted','adapter'):
   for p in self.bert.parameters():p.requires_grad_(False)
  if mode=='adapter':
   with torch.random.fork_rng():
    torch.manual_seed(3003)
    for layer in self.bert.encoder.layer:
     layer.attention.output=AdapterOutput(layer.attention.output,ADAPTER_WIDTH)
     layer.output=AdapterOutput(layer.output,ADAPTER_WIDTH)
     for norm in (layer.attention.output.LayerNorm,layer.output.LayerNorm):
      for p in norm.parameters():p.requires_grad_(True)
  with torch.random.fork_rng():
   torch.manual_seed(4004)
   self.head=nn.Linear(c.hidden_size,2)
   nn.init.normal_(self.head.weight,std=.02);nn.init.zeros_(self.head.bias)
  if mode=='weighted':self.layer_logits=nn.Parameter(torch.zeros(c.num_hidden_layers))
 def encode(self,batch):
  z=self.bert(input_ids=batch['input_ids'],attention_mask=batch['attention_mask'],
    token_type_ids=batch['token_type_ids'],output_hidden_states=True,return_dict=True)
  return torch.stack([h[:,0] for h in z.hidden_states[1:]],dim=1)
 def classify(self,cls_layers):
  if self.mode=='weighted':
   x=(cls_layers*self.layer_logits.softmax(0)[None,:,None]).sum(1)
  else:x=cls_layers[:,-1]
  return self.head(x)
 def forward(self,batch):
  return self.classify(self.encode(batch))

def batch_select(batch,ids):
 return {k:v[ids] for k,v in batch.items()}

@torch.no_grad()
def evaluate(model,batch,cached=None):
 model.eval();logits=[]
 for start in range(0,len(batch['labels']),64):
  stop=start+64
  z=model.classify(cached[start:stop]) if cached is not None else model(batch_select(batch,slice(start,stop)))
  logits.append(z)
 z=torch.cat(logits);y=batch['labels'];pred=z.argmax(1);p=z.softmax(-1)
 cm=torch.zeros(2,2,dtype=torch.long)
 for a,b in zip(y,pred):cm[a,b]+=1
 return {'n':len(y),'correct':int((pred==y).sum()),'accuracy':float((pred==y).float().mean()),
   'nll':float(F.cross_entropy(z,y)),'confusion':cm.tolist(),
   'logits':z.numpy(),'probabilities':p.numpy(),'predictions':pred.numpy()}

def public_metric(row):
 return {k:v for k,v in row.items() if k not in ('logits','probabilities','predictions')}

@torch.no_grad()
def cache_features(model,tensors):
 caches={}
 for split,b in tensors.items():
  all_rows=[]
  for start in range(0,len(b['labels']),64):all_rows.append(model.encode(batch_select(b,slice(start,start+64))))
  caches[split]=torch.cat(all_rows)
 torch.save(caches,OUT/'pretrained-cls-layers.pt')
 return caches

def train_mode(mode,tensors,plan,caches):
 model=FineTuneModel(mode);model.eval()
 torch.save(model.state_dict(),OUT/(mode+'-initial.pt'))
 initial={k:v.detach().clone() for k,v in model.state_dict().items()}
 opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=LEARNING_RATE,weight_decay=.01)
 history=[];trace=[];started=time.monotonic()
 feature_mode=mode in ('frozen','weighted')
 def record(step):
  row={'step':step}
  for split in tensors:
   ev=evaluate(model,tensors[split],caches[split] if feature_mode else None)
   row[split]=public_metric(ev)
  history.append(row)
  print(mode,step,'train',round(row['train']['accuracy'],6),'heldout',round(row['heldout']['accuracy'],6),flush=True)
 record(0)
 for step,ids in enumerate(plan,1):
  opt.zero_grad(set_to_none=True)
  ids=torch.as_tensor(ids,dtype=torch.long)
  b=batch_select(tensors['train'],ids)
  logits=model.classify(caches['train'][ids]) if feature_mode else model(b)
  loss=F.cross_entropy(logits,b['labels']);loss.backward()
  grad=float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.0))
  opt.step();trace.append({'step':step,'batch_nll':float(loss.detach()),'preclip_gradient_norm':grad})
  if step%80==0 or step==len(plan):record(step)
 torch.save(model.state_dict(),OUT/(mode+'-final.pt'))
 predictions={};scores={}
 for split,b in tensors.items():
  ev=evaluate(model,b,caches[split] if feature_mode else None)
  scores[split]=public_metric(ev)
  for k in ('logits','probabilities','predictions'):predictions[split+'_'+k]=ev[k]
 np.savez_compressed(OUT/(mode+'-predictions.npz'),**predictions)
 groups={}
 for name,p in model.named_parameters():
  if 'adapter_' in name:g='adapters'
  elif name.startswith('head.'):g='head'
  elif name=='layer_logits':g='layer_weights'
  elif name.startswith('bert.embeddings.'):g='embeddings'
  elif name.startswith('bert.encoder.layer.'):g='encoder_'+name.split('.')[3]
  else:g='other'
  q=groups.setdefault(g,{'parameters':0,'trainable':0,'squared_change':0.0,'max_change':0.0})
  delta=(p.detach()-initial[name]).double()
  q['parameters']+=p.numel();q['trainable']+=p.numel() if p.requires_grad else 0
  q['squared_change']+=float(delta.square().sum());q['max_change']=max(q['max_change'],float(delta.abs().max()))
 for g in groups.values():g['l2_change']=math.sqrt(g.pop('squared_change'))
 row={'mode':mode,'total_parameters':sum(p.numel() for p in model.parameters()),
   'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
   'optimizer_updates':len(plan),'examples_seen':int(plan.size),'seconds':time.monotonic()-started,
   'scores':scores,'groups':groups,'history':history,'batch_trace':trace}
 if mode=='weighted':row['layer_weights']=model.layer_logits.softmax(0).detach().tolist()
 dump(OUT/(mode+'-training.json'),row)
 return row

def training_settings():
 return {'seed':SEED,'torch':torch.__version__,'transformers':transformers.__version__,'numpy':np.__version__,
  'python':platform.python_version(),'threads':torch.get_num_threads(),'steps':STEPS,'batch_size':BATCH_SIZE,
  'max_length':MAX_LENGTH,'learning_rate':LEARNING_RATE,'optimizer':'AdamW, weight_decay=0.01, grad clip=1',
  'dropout':0.0,'adapter_width':ADAPTER_WIDTH,'model':'google/bert_uncased_L-2_H-128_A-2',
  'pooling':'raw CLS; original pooler omitted','modes':list(MODES),
  'checkpoint_rule':f'fixed final update {STEPS}; metrics observed at 0, every 80 updates and final; no selection by heldout'}


def training():
 OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
 tensors,plan=prepare_data()
 base=FineTuneModel('frozen');base.eval();caches=cache_features(base,tensors)
 settings=training_settings()
 dump(OUT/'settings.json',settings)
 rows=[]
 for mode in MODES:rows.append(train_mode(mode,tensors,plan,caches))
 dump(OUT/'training.json',{'settings':settings,'routes':rows})
 return rows

if __name__=='__main__':
 training()
