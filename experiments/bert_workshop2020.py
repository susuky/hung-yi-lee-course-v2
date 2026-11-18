"""DLHLP 2020 HW4: shared data and real BERT fine-tuning.
Original sources are listed in the accompanying lesson and acquisition records.
"""
from pathlib import Path
import os, json, csv, math, random, time, gc, re, collections
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import BertTokenizer, BertConfig, BertForSequenceClassification, BertForTokenClassification, BertForQuestionAnswering, BertModel
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[1]
MODEL=ROOT/'sources/models/bertworkshop2020-bert-base-chinese'
DATA=ROOT/'sources/datasets/bertworkshop2020'
OUT=ROOT/'experiments/output/bert-workshop-2020'
SEED=2020
# These are the single settings to change in the follow-along notebook.
NLI_UPDATES=96
CWS_UPDATES=96
QA_UPDATES=80
PROBE_EPOCHS=20
BATCH=4
MAXLEN=96
QA_MAXLEN=192
QA_STRIDE=96
QA_LR=2e-5
LABELS=['contradiction','entailment','neutral']
TAGS=['B','M','E','S']
def dump(name,data):
    p=OUT/name; p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return data
def load(name):return json.loads((OUT/name).read_text(encoding='utf-8'))
def setup():
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    return dump('config.json',dict(seed=SEED,threads=2,device='cpu',model=str(MODEL.relative_to(ROOT)),nli_updates=NLI_UPDATES,cws_updates=CWS_UPDATES,qa_updates=QA_UPDATES,probe_epochs=PROBE_EPOCHS,batch=BATCH,max_length=MAXLEN,qa_max_length=QA_MAXLEN,qa_stride_advance=QA_STRIDE,qa_lr=QA_LR,labels=LABELS,tags=TAGS,torch=torch.__version__))
def tokenizer():return BertTokenizer.from_pretrained(MODEL,local_files_only=True)
def choose(rows,n,rng):return [rows[int(i)] for i in rng.permutation(len(rows))[:n]]
def read_tagged(path):
    sentences=[]
    for i,b in enumerate(path.read_text(encoding='utf-8').strip().split('\n\n')):
        rows=[x.split('\t') for x in b.splitlines() if x.strip()]
        if rows:sentences.append(dict(index=i,units=[x[0] for x in rows],tags=[x[1] for x in rows]))
    return sentences
def read_ctb(path):
    sentences=[]
    for i,b in enumerate(path.read_text(encoding='utf-8').strip().split('\n\n')):
        rows=[x.split('\t') for x in b.splitlines() if x and not x.startswith('#')]
        if rows:sentences.append(dict(index=i,words=[x[1] for x in rows],pos=[x[4] for x in rows],heads=[int(x[6])-1 for x in rows]))
    return sentences
def prepare():
    tok=tokenizer();rng=np.random.default_rng(SEED)
    stats={};nli={}
    for split,n in [('train',192),('validation',96),('test',96)]:
        tab=pq.read_table(DATA/'xnli-zh'/f'{split}-00000-of-00001.parquet')
        meta=json.loads(tab.schema.metadata[b'huggingface'])
        original_labels=meta['info']['features']['label']['names']
        rows=tab.to_pylist(); selected=[]
        for lab in range(3):
            ids=np.flatnonzero(np.asarray(tab['label'])==lab)
            for idx in rng.choice(ids,n//3,replace=False):
                r=rows[int(idx)];selected.append(dict(index=int(idx),premise=r['premise'],hypothesis=r['hypothesis'],label=LABELS.index(original_labels[r['label']])))
        rng.shuffle(selected);nli[split]=selected
        stats['xnli_'+split]=dict(total=len(rows),selected=len(selected),original_labels=original_labels,selected_indices=[r['index'] for r in selected])
    # Raw character/tag units are retained, including a literal [UNK] unit.
    cws={};cbase=ROOT/'sources/code/bertworkshop2020-cws-dlhlp'
    for split,fn,n in [('train','train_proc.txt',128),('dev','dev_proc.txt',96)]:
        rows=read_tagged(cbase/fn)
        eligible=[r for r in rows if 4<=len(r['units'])<=MAXLEN-2 and all(len(tok.tokenize(u))==1 for u in r['units'])]
        cws[split]=choose(eligible,n,rng)
        stats['cws_'+split]=dict(total=len(rows),units=sum(len(r['units']) for r in rows),eligible=len(eligible),selected=n,selection='4..94 units, each unit maps to exactly one WordPiece')
    # CTB fixed subsets use the original pure WordPiece tokenizer, without BasicTokenizer.
    ctb={}
    for split,n in [('train',96),('dev',40),('test',40)]:
        rows=read_ctb(DATA/'ctb'/f'{split}.conllx')
        eligible=[r for r in rows if 5<=len(r['words'])<=30 and sum(len(tok.wordpiece_tokenizer.tokenize(w)) for w in r['words'])<=94]
        ctb[split]=choose(eligible,n,rng)
        stats['ctb_'+split]=dict(total=len(rows),words=sum(len(r['words']) for r in rows),eligible=len(eligible),selected=n)
    # All chosen examples are saved before any optimization.
    dump('dataset.json',dict(statistics=stats,nli=nli,cws=cws,ctb=ctb))
    with (DATA/'xnli.examples.zip-extracted/xnli.examples.tsv').open(encoding='utf-8') as f:
        rows=list(csv.DictReader(f,delimiter='\t'))
    gidx=rng.choice(len(rows),64,replace=False)
    geometry=[dict(index=int(i),premise=rows[i]['premise'],hypothesis=rows[i]['hypo']) for i in gidx]
    dump('geometry-data.json',geometry)
    encoded={}
    for split,rows in nli.items():
        enc=tok([r['premise'] for r in rows],[r['hypothesis'] for r in rows],padding='max_length',truncation=True,max_length=MAXLEN,return_tensors='pt')
        enc=dict(enc);enc['labels']=torch.tensor([r['label'] for r in rows]);encoded[split]=enc
    torch.save(encoded,OUT/'nli-data.pt')
    cencoded={}
    for split,rows in cws.items():
        ids=[];labs=[];mask=[]
        for r in rows:
            pieces=[tok.tokenize(u)[0] for u in r['units']]
            seq=tok.convert_tokens_to_ids(['[CLS]']+pieces+['[SEP]']);n=len(seq)
            ids.append(seq+[0]*(MAXLEN-n));mask.append([1]*n+[0]*(MAXLEN-n))
            labs.append([-100]+[TAGS.index(t) for t in r['tags']]+[-100]*(MAXLEN-len(r['tags'])-1))
        cencoded[split]=dict(input_ids=torch.tensor(ids),attention_mask=torch.tensor(mask),token_type_ids=torch.zeros(len(ids),MAXLEN,dtype=torch.long),labels=torch.tensor(labs))
    torch.save(cencoded,OUT/'cws-data.pt')
    return stats
def optimizer(model,lr):
    groups=[dict(params=[p for n,p in model.named_parameters() if not('bias' in n or 'LayerNorm.weight' in n)],weight_decay=.01),dict(params=[p for n,p in model.named_parameters() if 'bias' in n or 'LayerNorm.weight' in n],weight_decay=0.)]
    return torch.optim.AdamW(groups,lr=lr,eps=1e-8)
def batch_plan(n,steps,seed=SEED):
    rng=np.random.default_rng(seed);plan=[];order=[]
    while len(plan)<steps:
        order=rng.permutation(n).tolist()
        for s in range(0,n,BATCH):
            plan.append(order[s:s+BATCH])
            if len(plan)==steps:break
    return plan
def get_batch(data,ids):return {k:v[ids] for k,v in data.items()}
def checkpoint(model,name):torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},OUT/name)
def predictions(model,data):
    model.eval();outs=[];loss_sum=0.;count=0
    with torch.no_grad():
        for s in range(0,len(data['input_ids']),BATCH):
            b=get_batch(data,list(range(s,min(s+BATCH,len(data['input_ids'])))))
            o=model(**b);outs.append(o.logits.cpu());loss_sum+=float(o.loss)*len(b['input_ids']);count+=len(b['input_ids'])
    logits=torch.cat(outs);return logits,loss_sum/count
def nli_eval(model,data,stem):
    logits,loss=predictions(model,data);y=data['labels'];pred=logits.argmax(-1)
    cm=torch.zeros(3,3,dtype=torch.long)
    for a,b in zip(y,pred):cm[a,b]+=1
    np.savez(OUT/(stem+'.npz'),logits=logits.numpy(),labels=y.numpy(),prediction=pred.numpy())
    return dict(loss=loss,correct=int((pred==y).sum()),total=len(y),accuracy=float((pred==y).float().mean()),confusion=cm.tolist())
def train_nli():
    torch.manual_seed(SEED)
    data=torch.load(OUT/'nli-data.pt',weights_only=True)
    model=BertForSequenceClassification.from_pretrained(MODEL,num_labels=3,local_files_only=True,attn_implementation='eager')
    checkpoint(model,'nli-initial.pt')
    initial=nli_eval(model,data['validation'],'nli-initial-dev')
    opt=optimizer(model,3e-5);plan=batch_plan(len(data['train']['labels']),NLI_UPDATES)
    dump('nli-batches.json',plan);history=[];best=-1;beststep=0;started=time.time()
    # Fixed schedule; validation decides only which saved checkpoint is reported.
    for step,ids in enumerate(plan,1):
        model.train();opt.zero_grad(set_to_none=True);o=model(**get_batch(data['train'],ids));o.loss.backward()
        grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.))
        opt.step()
        if step==1 or step%24==0 or step==len(plan):
            result=nli_eval(model,data['validation'],f'nli-dev-step{step}')
            history.append(dict(step=step,train_batch_loss=float(o.loss),gradient_norm_before_clip=grad,dev=result,elapsed=time.time()-started))
            if result['accuracy']>best:
                best=result['accuracy'];beststep=step;checkpoint(model,'nli-best.pt')
            dump('nli-history.json',history);print('NLI',step,result,flush=True)
    checkpoint(model,'nli-final.pt')
    model.load_state_dict(torch.load(OUT/'nli-best.pt',weights_only=True))
    results=dict(initial_dev=initial,selected_step=beststep,updates=NLI_UPDATES,parameters=sum(p.numel() for p in model.parameters()),elapsed=time.time()-started)
    for split in data:results[split]=nli_eval(model,data[split],'nli-best-'+split)
    dump('nli-results.json',results);del model,opt;gc.collect();return results
def legal_tags(path):
    return bool(path) and path[0] in [0,3] and path[-1] in [2,3] and all(b in ([1,2] if a in [0,1] else [0,3]) for a,b in zip(path,path[1:]))
def viterbi(emissions):
    # No learned transition scores: use the task's BMES legality constraints.
    e=np.asarray(emissions,dtype=np.float64);v=e[0].copy();v[[1,2]]=-np.inf;back=[]
    for row in e[1:]:
        nv=np.full(4,-np.inf);bp=np.zeros(4,dtype=int)
        for b in range(4):
            allowed=[a for a in range(4) if b in ([1,2] if a in [0,1] else [0,3])]
            a=max(allowed,key=lambda a:v[a]);nv[b]=v[a]+row[b];bp[b]=a
        back.append(bp);v=nv
    end=max([2,3],key=lambda a:v[a]);path=[end]
    for bp in reversed(back):path.append(int(bp[path[-1]]))
    return path[::-1]
def spans_from_tags(path):
    # Closing on E/S gives a complete segmentation even for unconstrained argmax.
    spans=[];start=0
    for i,t in enumerate(path):
        if t in [2,3]:spans.append((start,i+1));start=i+1
    if start<len(path):spans.append((start,len(path)))
    return spans
def cws_eval(model,data,rows,stem):
    logits,loss=predictions(model,data);details=[];sums={k:dict(tp=0,pred=0,gold=0,char_correct=0,chars=0,illegal=0) for k in ['argmax','viterbi']}
    for i,r in enumerate(rows):
        n=len(r['units']);e=logits[i,1:n+1].numpy();gold=[TAGS.index(t) for t in r['tags']];gs=set(spans_from_tags(gold))
        dd=dict(index=r['index'],units=r['units'],gold=gold,emissions=e.tolist())
        for method,path in [('argmax',e.argmax(-1).tolist()),('viterbi',viterbi(e))]:
            ps=set(spans_from_tags(path));z=sums[method];z['tp']+=len(ps&gs);z['pred']+=len(ps);z['gold']+=len(gs);z['char_correct']+=sum(a==b for a,b in zip(path,gold));z['chars']+=n;z['illegal']+=not legal_tags(path);dd[method]=path
        details.append(dd)
    for z in sums.values():
        z['precision']=z['tp']/z['pred'];z['recall']=z['tp']/z['gold'];z['f1']=2*z['tp']/(z['pred']+z['gold']);z['char_accuracy']=z['char_correct']/z['chars']
    dump(stem+'.json',details);return dict(loss=loss,**sums)
def train_cws():
    torch.manual_seed(SEED);data=torch.load(OUT/'cws-data.pt',weights_only=True);rows=load('dataset.json')['cws']
    model=BertForTokenClassification.from_pretrained(MODEL,num_labels=4,local_files_only=True,attn_implementation='eager')
    checkpoint(model,'cws-initial.pt');initial=cws_eval(model,data['dev'],rows['dev'],'cws-initial-dev')
    opt=optimizer(model,3e-5);plan=batch_plan(len(rows['train']),CWS_UPDATES,SEED+1);dump('cws-batches.json',plan)
    history=[];best=-1;beststep=0;started=time.time()
    for step,ids in enumerate(plan,1):
        model.train();opt.zero_grad(set_to_none=True);o=model(**get_batch(data['train'],ids));o.loss.backward();grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.));opt.step()
        if step==1 or step%24==0 or step==len(plan):
            result=cws_eval(model,data['dev'],rows['dev'],f'cws-dev-step{step}')
            history.append(dict(step=step,train_batch_loss=float(o.loss),gradient_norm_before_clip=grad,dev=result,elapsed=time.time()-started))
            if result['viterbi']['f1']>best:best=result['viterbi']['f1'];beststep=step;checkpoint(model,'cws-best.pt')
            dump('cws-history.json',history);print('CWS',step,result,flush=True)
    checkpoint(model,'cws-final.pt');model.load_state_dict(torch.load(OUT/'cws-best.pt',weights_only=True))
    results=dict(initial_dev=initial,selected_step=beststep,updates=CWS_UPDATES,parameters=sum(p.numel() for p in model.parameters()),elapsed=time.time()-started)
    for split in data:results[split]=cws_eval(model,data[split],rows[split],'cws-best-'+split)
    dump('cws-results.json',results);del model,opt;gc.collect();return results
