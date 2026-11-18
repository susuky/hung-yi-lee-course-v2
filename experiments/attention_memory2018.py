"""Attention 2018: train tied multi-hop memory networks on released bAbI stories."""
from pathlib import Path
import argparse, json, re, time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/output/attention-memory-2018'
DATA=ROOT/'sources/data/qa2-babi'
TASKS={1:'single-supporting-fact',2:'two-supporting-facts',3:'three-supporting-facts',16:'basic-induction'}
D=40; M=50; W=16; EPOCHS=80; BATCH=32
torch.set_num_threads(1)

def tokenize(s): return re.findall(r"[a-z0-9]+",s.lower())
def parse(path):
    rows=[]; facts=[]; group=-1
    for line in path.read_text(encoding='utf-8').splitlines():
        n,body=line.split(' ',1); n=int(n)
        if n==1: facts=[]; group+=1
        if '\t' in body:
            q,answer,support=body.split('\t')
            rows.append(dict(group=group,question=q.strip(),answer=answer.strip().lower(),facts=[dict(x) for x in facts],support=[int(x) for x in support.split()]))
        else: facts.append(dict(line=n,text=body.strip()))
    return rows

def make_data(task):
    raw=parse(DATA/f'qa{task}_{TASKS[task]}_train.txt'); test=parse(DATA/f'qa{task}_{TASKS[task]}_test.txt')
    groups=np.unique([x['group'] for x in raw]); rng=np.random.default_rng(23017+task); order=rng.permutation(groups)
    devgroups=set(order[:max(1,len(groups)//10)].tolist())
    train=[x for x in raw if x['group'] not in devgroups]; dev=[x for x in raw if x['group'] in devgroups]
    words=sorted(set(w for x in train for text in [x['question']]+[f['text'] for f in x['facts']] for w in tokenize(text)))
    vocab={'<pad>':0,'<unk>':1}|{w:i+2 for i,w in enumerate(words)}
    answers=sorted(set(x['answer'] for x in train)); ai={s:i for i,s in enumerate(answers)}
    def encode(rows):
        st=np.zeros((len(rows),M,W),np.int64); q=np.zeros((len(rows),W),np.int64)
        sup=np.zeros((len(rows),M),np.bool_); y=np.empty(len(rows),np.int64)
        dropped=0; overlong=0; unknown=0
        for k,x in enumerate(rows):
            y[k]=ai[x['answer']]
            toks=tokenize(x['question']);overlong+=len(toks)>W
            q[k,:min(W,len(toks))]=[vocab.get(w,1) for w in toks[:W]]
            fs=x['facts'][-M:][::-1]; kept={f['line'] for f in fs}
            dropped+=sum(i not in kept for i in x['support'])
            for i,f in enumerate(fs):
                toks=tokenize(f['text']);overlong+=len(toks)>W
                ids=[vocab.get(w,1) for w in toks[:W]]; unknown+=sum(z==1 for z in ids)
                st[k,i,:len(ids)]=ids;sup[k,i]=f['line'] in x['support']
        return dict(story=st,question=q,y=y,support=sup),dict(n=len(rows),dropped_supports=dropped,overlong_sentences=overlong,unknown_story_tokens=unknown)
    arrays={};stats={}
    for split,rows in [('train',train),('dev',dev),('test',test)]:
        arrays[split],stats[split]=encode(rows)
    out=OUT/f'task{task}';out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'inputs.npz',**{split+'_'+k:v for split,a in arrays.items() for k,v in a.items()})
    meta=dict(task=task,task_name=TASKS[task],archive='sources/data/qa2-babi/babi_tasks_1-20_v1-2.tar.gz',archive_directory='tasks_1-20_v1-2/en/',version='1.2 English 1k',split_rule='10 percent of training story groups, not individual questions, reserved for development',split_seed=23017+task,vocab=vocab,answers=answers,stats=stats,memory_slots=M,max_words=W,dimension=D,dev_story_groups=sorted(devgroups))
    (out/'data.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (out/'raw-examples.json').write_text(json.dumps(dict(train=train,dev=dev,test=test),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return arrays,meta

class MemoryNetwork(nn.Module):
    def __init__(self,vocab,classes,hops,use_time):
        super().__init__();self.hops=hops;self.use_time=use_time
        self.A=nn.Embedding(vocab,D,padding_idx=0);self.C=nn.Embedding(vocab,D,padding_idx=0)
        self.B=nn.Embedding(vocab,D,padding_idx=0)
        self.H=nn.Linear(D,D,bias=False);self.Wout=nn.Linear(D,classes,bias=False)
        if use_time:self.TA=nn.Parameter(torch.empty(M,D));self.TC=nn.Parameter(torch.empty(M,D))
        with torch.no_grad():
            for p in self.parameters():p.normal_(0,.1)
            self.H.weight.copy_(torch.eye(D))
            for e in [self.A,self.B,self.C]:e.weight[0].zero_()
    @staticmethod
    def sentence(ids,embed):
        z=embed(ids);mask=(ids!=0);length=mask.sum(-1).clamp_min(1).to(z.dtype)
        j=torch.arange(1,ids.shape[-1]+1,dtype=z.dtype,device=z.device)
        k=torch.arange(1,D+1,dtype=z.dtype,device=z.device)/D
        ratio=j/length.unsqueeze(-1)
        pe=(1-ratio).unsqueeze(-1)-k*(1-2*ratio).unsqueeze(-1)
        return (z*pe*mask.unsqueeze(-1)).sum(-2)
    def forward(self,story,question,details=False):
        valid=story.ne(0).any(-1)
        key=self.sentence(story,self.A);value=self.sentence(story,self.C)
        if self.use_time:key=key+self.TA;value=value+self.TC
        u=self.sentence(question,self.B);us=[u];atts=[];reads=[];scores=[]
        for _ in range(self.hops):
            score=torch.einsum('bmd,bd->bm',key,u).masked_fill(~valid,-1e9)
            att=score.softmax(-1);read=torch.einsum('bm,bmd->bd',att,value)
            u=self.H(u)+read;atts.append(att);reads.append(read);scores.append(score);us.append(u)
        logits=self.Wout(u)
        if details:return logits,dict(attention=torch.stack(atts,1),states=torch.stack(us,1),read=torch.stack(reads,1),scores=torch.stack(scores,1),keys=key,values=value)
        return logits

def tensors(a):return {k:torch.from_numpy(v) for k,v in a.items()}
def pack(model):return torch.cat([p.detach().flatten() for p in model.parameters()]).numpy().copy()
def evaluate(model,data,details=False):
    outputs=[];atts=[]
    with torch.no_grad():
        for start in range(0,len(data['y']),128):
            sl=slice(start,start+128)
            if details:
                z,d=model(data['story'][sl],data['question'][sl],True);atts.append(d['attention'].numpy())
            else:z=model(data['story'][sl],data['question'][sl])
            outputs.append(z.numpy())
    logits=np.concatenate(outputs);y=data['y'].numpy();shift=logits-logits.max(-1,keepdims=True)
    logp=shift-np.log(np.exp(shift.astype(np.float64)).sum(-1,keepdims=True))
    metrics=dict(ce=float(-logp[np.arange(len(y)),y].mean()),correct=int((logits.argmax(-1)==y).sum()),n=len(y),accuracy=float((logits.argmax(-1)==y).mean()))
    return metrics,logits,(np.concatenate(atts) if details else None)

def train_one(task,config,seed,arrays,meta,epochs=EPOCHS):
    hops=1 if config=='one-hop' else 3;use_time=config!='three-hop-no-time'
    torch.manual_seed(seed);model=MemoryNetwork(len(meta['vocab']),len(meta['answers']),hops,use_time)
    data={s:tensors(v) for s,v in arrays.items()};opt=torch.optim.Adam(model.parameters(),lr=.003)
    param_shapes=[dict(name=n,shape=list(p.shape),size=p.numel()) for n,p in model.named_parameters()]
    checkpoints=[pack(model)];history=[];orders=[];losses=[];norms=[];first={}
    best=None;bestce=float('inf');bestepoch=0
    started=time.perf_counter();rng=np.random.default_rng(seed+1900)
    for epoch in range(epochs+1):
        tr,_,_=evaluate(model,data['train']);dv,_,_=evaluate(model,data['dev'])
        history.append(dict(epoch=epoch,train=tr,dev=dv))
        if dv['ce']<bestce:
            bestce=dv['ce'];bestepoch=epoch;best={k:v.detach().clone() for k,v in model.state_dict().items()}
        if epoch==epochs:break
        order=rng.permutation(len(data['train']['y']));orders.append(order)
        for start in range(0,len(order),BATCH):
            ix=order[start:start+BATCH];batch={k:v[ix] for k,v in data['train'].items()}
            opt.zero_grad()
            z,extra=model(batch['story'],batch['question'],True)
            loss=F.cross_entropy(z,batch['y']);loss.backward()
            if epoch==0 and start==0:
                first=dict(index=ix.copy(),parameters_before=pack(model),logits=z.detach().numpy().copy(),
                    **{'forward_'+k:v.detach().numpy().copy() for k,v in extra.items()},
                    raw_gradient=np.concatenate([p.grad.detach().flatten().numpy().copy() for p in model.parameters()]))
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),40)
            losses.append(float(loss.detach()));norms.append(float(norm));opt.step()
            if epoch==0 and start==0:
                first['parameters_after']=pack(model)
                first['adam_exp_avg']=np.concatenate([opt.state[p]['exp_avg'].flatten().numpy().copy() for p in model.parameters()])
                first['adam_exp_avg_sq']=np.concatenate([opt.state[p]['exp_avg_sq'].flatten().numpy().copy() for p in model.parameters()])
        checkpoints.append(pack(model))
    final=pack(model);final_test,final_logits,_=evaluate(model,data['test'])
    model.load_state_dict(best)
    selected=pack(model);test,logits,att=evaluate(model,data['test'],True)
    train,train_logits,_=evaluate(model,data['train']);dev,dev_logits,_=evaluate(model,data['dev'])
    support=arrays['test']['support'];valid=arrays['test']['story'].any(-1)
    top=att.argmax(-1);support_mass=(att*support[:,None,:]).sum(-1)
    top_support=np.take_along_axis(np.repeat(support[:,None,:],hops,axis=1),top[:,:,None],axis=2)[:,:,0]
    entropy=-(att*np.log(np.clip(att,1e-30,1))).sum(-1)
    # Shuffle the complete memory rows, including padding slots. Time embeddings stay
    # at their slot indices; the no-time model should be permutation invariant.
    perm_rng=np.random.default_rng(8100+task);perm=np.stack([perm_rng.permutation(M) for _ in range(len(valid))])
    shuffled=arrays['test']['story'][np.arange(len(valid))[:,None],perm]
    shuffled_data={**data['test'],'story':torch.from_numpy(shuffled)}
    shuffled_metrics,shuffled_logits,_=evaluate(model,shuffled_data)
    file=OUT/f'task{task}'/f'{config}-seed{seed}.npz'
    np.savez_compressed(file,epoch_parameters=np.stack(checkpoints),batch_orders=np.stack(orders),batch_losses=np.asarray(losses),raw_gradient_norms=np.asarray(norms),selected_parameters=selected,final_parameters=final,test_logits=logits,test_attention=att,train_logits=train_logits,dev_logits=dev_logits,final_test_logits=final_logits,shuffled_test_logits=shuffled_logits,shuffled_rows=perm,**{'first_'+k:v for k,v in first.items()})
    result=dict(task=task,config=config,hops=hops,temporal_encoding=use_time,seed=seed,epochs=epochs,updates=len(losses),batch_size=BATCH,optimizer='Adam',learning_rate=.003,clip_global_gradient_norm=40,parameter_count=len(selected),parameter_shapes=param_shapes,selection=f'minimum development cross-entropy among epoch 0..{epochs}',selected_epoch=bestepoch,train=train,dev=dev,test=test,final_test=final_test,shuffled_story_test=shuffled_metrics,shuffled_logit_max_diff=float(np.abs(logits-shuffled_logits).max()),attention=dict(mean_support_mass_by_hop=support_mass.mean(0).tolist(),top_support_fraction_by_hop=top_support.mean(0).tolist(),mean_entropy_by_hop=entropy.mean(0).tolist()),history=history,elapsed_seconds=time.perf_counter()-started,arrays=file.relative_to(ROOT).as_posix())
    file.with_suffix('.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['task','config','seed','selected_epoch','test','elapsed_seconds','updates']}),flush=True)
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--tasks',default='1,2,3,16');parser.add_argument('--seeds',default='11,29,47');parser.add_argument('--configs',default='one-hop,three-hop,three-hop-no-time');parser.add_argument('--epochs',type=int,default=80);args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);results=[]
    for task in map(int,args.tasks.split(',')):
        arrays,meta=make_data(task)
        for seed in map(int,args.seeds.split(',')):
            for config in args.configs.split(','):
                p=OUT/f'task{task}'/f'{config}-seed{seed}.json'
                if p.exists():r=json.loads(p.read_text(encoding='utf-8'))
                else:r=train_one(task,config,seed,arrays,meta,args.epochs)
                results.append(r)
                (OUT/'results.json').write_text(json.dumps(dict(runs=results,total_updates=sum(r['updates'] for r in results)),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(complete=True,runs=len(results),updates=sum(r['updates'] for r in results))),flush=True)
if __name__=='__main__':main()
