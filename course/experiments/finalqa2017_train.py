"""Two small character QA models on the preserved 2017 training file.
The original unlabelled test file is never used for training or model selection.
"""
from pathlib import Path
from collections import Counter
import argparse,copy,csv,json,math,random,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence
from finalqa2017_examples import bag_f1,all_occurrences

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'experiments/output/finalqa2017'
CFG={'seed':20171130,'split_seed':20171117,'embedding_dim':16,'hidden_per_direction':16,
     'train_count':512,'valid_count':96,'holdout_count':96,'context_max':320,'question_max':60,
     'answer_max':30,'batch_size':16,'steps':600,'learning_rate':.003,'gradient_clip':5.,
     'evaluate_every':100,'threads':2,'selection':'minimum validation mean NLL'}
def dump(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def prepare():
    data=json.loads((ROOT/'sources/data/ml2017-fall-final-qa/train-v1.1.json').read_text(encoding='utf-8'))
    rng=np.random.default_rng(CFG['split_seed']);order=rng.permutation(len(data['data'])).tolist()
    n=len(order);cut1=int(.8*n);cut2=int(.9*n)
    groups={'train':order[:cut1],'valid':order[cut1:cut2],'holdout':order[cut2:]}
    pools={k:[] for k in groups}
    for split,ais in groups.items():
        for ai in ais:
            article=data['data'][ai]
            for pi,p in enumerate(article['paragraphs']):
                for q in p['qas']:
                    a=q['answers'][0];c=p['context']
                    if not (len(c)<=CFG['context_max'] and len(q['question'])<=CFG['question_max'] and 0<len(a['text'])<=CFG['answer_max']):continue
                    s=a['answer_start'];e=s+len(a['text'])-1
                    assert c[s:e+1]==a['text']
                    pools[split].append({'id':q['id'],'article_index':ai,'paragraph_index':pi,'title':article['title'],
                        'context':c,'question':q['question'],'answer':a['text'],'start':s,'end':e})
    selected={}
    for k in pools:
        take=CFG[k+'_count'];assert len(pools[k])>=take,(k,len(pools[k]))
        chosen=rng.permutation(len(pools[k]))[:take]
        selected[k]=[pools[k][i] for i in chosen]
    chars=sorted(set(''.join(x['context']+x['question'] for x in selected['train'])))
    vocab=['<PAD>','<UNK>','<BOS>','<EOS>']+chars
    meta={'rule':'Split full original training file by article first, then apply predeclared length filters and sample each split.',
          'article_assignment':groups,'eligible_counts':{k:len(v) for k,v in pools.items()},
          'selected_counts':{k:len(v) for k,v in selected.items()},'vocabulary_train_only':True,
          'original_test_file_used':False,'filters':{k:CFG[k] for k in ['context_max','question_max','answer_max']}}
    dump(OUT/'data.json',{'splits':selected,'vocab':vocab,'metadata':meta});dump(OUT/'config.json',CFG)
    return selected,vocab,meta
def batch(rows,stoi):
    clen=torch.tensor([len(x['context']) for x in rows]);qlen=torch.tensor([len(x['question']) for x in rows])
    c=torch.zeros(len(rows),int(clen.max()),dtype=torch.long);q=torch.zeros(len(rows),int(qlen.max()),dtype=torch.long)
    y=torch.zeros(len(rows),max(len(x['answer'])+1 for x in rows),dtype=torch.long)
    for i,r in enumerate(rows):
        c[i,:clen[i]]=torch.tensor([stoi.get(x,1) for x in r['context']])
        q[i,:qlen[i]]=torch.tensor([stoi.get(x,1) for x in r['question']])
        chars=[stoi.get(x,1) for x in r['answer']]+[3];y[i,:len(chars)]=torch.tensor(chars)
    return {'c':c,'q':q,'clen':clen,'qlen':qlen,'target':y,
      'start':torch.tensor([x['start'] for x in rows]),'end':torch.tensor([x['end'] for x in rows])}
class Encoder(nn.Module):
    def __init__(self,v):
        super().__init__();e=CFG['embedding_dim'];h=CFG['hidden_per_direction'];self.dim=2*h
        self.embedding=nn.Embedding(v,e,padding_idx=0);self.rnn=nn.GRU(e,h,batch_first=True,bidirectional=True)
        self.fuse=nn.Linear(4*self.dim,self.dim)
    def encode(self,ids,lengths):
        packed=pack_padded_sequence(self.embedding(ids),lengths.cpu(),batch_first=True,enforce_sorted=False)
        values,_=self.rnn(packed)
        return pad_packed_sequence(values,batch_first=True,total_length=ids.shape[1])[0]
    def forward(self,b):
        hc=self.encode(b['c'],b['clen']);hq=self.encode(b['q'],b['qlen'])
        cm=torch.arange(hc.shape[1])[None,:]<b['clen'][:,None]
        qm=torch.arange(hq.shape[1])[None,:]<b['qlen'][:,None]
        scores=torch.bmm(hc,hq.transpose(1,2))/math.sqrt(self.dim)
        attn=scores.masked_fill(~qm[:,None,:],-torch.inf).softmax(-1)
        aq=torch.bmm(attn,hq)
        fused=torch.tanh(self.fuse(torch.cat([hc,aq,hc*aq,hc-aq],-1)))*cm[:,:,None]
        qs=(hq*qm[:,:,None]).sum(1)/b['qlen'][:,None]
        return fused,qs,cm,attn
class Pointer(nn.Module):
    def __init__(self,encoder):
        super().__init__();self.encoder=encoder;d=encoder.dim
        self.start=nn.Linear(d,1);self.end=nn.Linear(d,1)
    def forward(self,b):
        h,q,mask,attn=self.encoder(b)
        s=self.start(h).squeeze(-1).masked_fill(~mask,-torch.inf)
        e=self.end(h).squeeze(-1).masked_fill(~mask,-torch.inf)
        return s,e,attn
    def loss(self,b):
        s,e,_=self(b);per=F.cross_entropy(s,b['start'],reduction='none')+F.cross_entropy(e,b['end'],reduction='none')
        return per.mean(),per
class Sequence(nn.Module):
    def __init__(self,encoder,v):
        super().__init__();self.encoder=encoder;d=encoder.dim;e=CFG['embedding_dim']
        self.initial=nn.Linear(d,d);self.cell=nn.GRUCell(e+d,d);self.output=nn.Linear(2*d,v)
    def step(self,prev,h,keys,mask):
        attention=torch.bmm(keys,h[:,:,None]).squeeze(-1)/math.sqrt(keys.shape[-1])
        attention=attention.masked_fill(~mask,-torch.inf).softmax(-1)
        context=torch.bmm(attention[:,None,:],keys).squeeze(1)
        h=self.cell(torch.cat([self.encoder.embedding(prev),context],-1),h)
        return self.output(torch.cat([h,context],-1)),h,attention
    def teacher(self,b):
        keys,qs,mask,_=self.encoder(b);h=torch.tanh(self.initial(qs))
        prev=torch.full((keys.shape[0],),2,dtype=torch.long);logs=[]
        for t in range(b['target'].shape[1]):
            logits,h,_=self.step(prev,h,keys,mask);logs.append(logits);prev=b['target'][:,t]
        return torch.stack(logs,1)
    def loss(self,b):
        logits=self.teacher(b);raw=F.cross_entropy(logits.transpose(1,2),b['target'],ignore_index=0,reduction='none')
        valid=b['target']!=0
        return raw.sum()/valid.sum(),raw.sum(1)/valid.sum(1)
    def greedy(self,b):
        keys,qs,mask,_=self.encoder(b);h=torch.tanh(self.initial(qs));prev=torch.full((len(qs),),2,dtype=torch.long)
        result=[[] for _ in range(len(qs))];logps=[[] for _ in result];attention_rows=[[] for _ in result];done=[False]*len(qs)
        for t in range(CFG['answer_max']+1):
            logits,h,attention=self.step(prev,h,keys,mask)
            logits[:,0]=-torch.inf;logits[:,2]=-torch.inf
            lp=logits.log_softmax(-1);prev=lp.argmax(-1)
            for i,token in enumerate(prev.tolist()):
                if done[i]:continue
                logps[i].append(float(lp[i,token]));attention_rows[i].append(attention[i,:b['clen'][i]].tolist())
                if token==3:done[i]=True
                else:result[i].append(token)
            if all(done):break
        return result,logps,done,attention_rows

def choose_span(start_logp,end_logp,maxlen):
    n=len(start_logp);scores=start_logp[:,None]+end_logp[None,:]
    s=np.arange(n)[:,None];e=np.arange(n)[None,:]
    scores=np.where((e>=s)&(e-s<maxlen),scores,-np.inf)
    a,b=np.unravel_index(scores.argmax(),scores.shape)
    return int(a),int(b),float(scores[a,b])
def text_from_ids(ids,vocab):
    return ''.join(vocab[i] if i>=4 else '\ufffd' for i in ids)
@torch.no_grad()
def evaluate(model,kind,rows,stoi,vocab,details=False):
    model.eval();predictions=[];loss_total=0.;weight_total=0
    for lo in range(0,len(rows),32):
        current=rows[lo:lo+32];b=batch(current,stoi);loss,per=model.loss(b)
        weight=len(current) if kind=='pointer' else int((b['target']!=0).sum())
        loss_total+=float(loss)*weight;weight_total+=weight
        if kind=='pointer':
            sl,el,qa=model(b);sp=sl.log_softmax(-1);ep=el.log_softmax(-1)
            for i,row in enumerate(current):
                n=len(row['context']);a,e,logp=choose_span(sp[i,:n].numpy(),ep[i,:n].numpy(),CFG['answer_max'])
                text=row['context'][a:e+1]
                rec={'id':row['id'],'prediction':text,'gold':row['answer'],'start':a,'end':e,
                     'gold_start':row['start'],'gold_end':row['end'],'span_log_probability':logp,
                     'character_F1':bag_f1(list(text),list(row['answer'])),'text_EM':text==row['answer'],
                     'position_F1':bag_f1(list(range(a,e+1)),list(range(row['start'],row['end']+1))),
                     'position_EM':(a,e)==(row['start'],row['end']),'mean_NLL':float(per[i]),
                     'independent_argmax':[int(sl[i].argmax()),int(el[i].argmax())]}
                if details:
                    rec['start_probabilities']=sp[i,:n].exp().tolist();rec['end_probabilities']=ep[i,:n].exp().tolist()
                    if lo+i<8:rec['question_attention']=qa[i,:n,:len(row['question'])].tolist()
                predictions.append(rec)
        else:
            ids,logps,ended,attentions=model.greedy(b)
            for i,row in enumerate(current):
                text=text_from_ids(ids[i],vocab);matches=all_occurrences(row['context'],text) if text else []
                rec={'id':row['id'],'prediction':text,'gold':row['answer'],'generated_ids':ids[i],'selected_log_probabilities':logps[i],
                    'EOS_emitted':ended[i],'character_F1':bag_f1(list(text),list(row['answer'])),
                    'text_EM':text==row['answer'],'mean_NLL':float(per[i]),
                    'exact_text_occurrences':matches,'copy_status':'unique' if len(matches)==1 else 'ambiguous' if len(matches)>1 else 'no_match'}
                if details and lo+i<8:rec['decoder_attention']=attentions[i]
                predictions.append(rec)
    summary={'examples':len(rows),'mean_NLL':loss_total/weight_total,'NLL_weight':weight_total,
             'character_F1':sum(x['character_F1'] for x in predictions)/len(rows),
             'text_EM':sum(x['text_EM'] for x in predictions)/len(rows)}
    if kind=='pointer':
        summary.update(position_F1=sum(x['position_F1'] for x in predictions)/len(rows),
          position_EM=sum(x['position_EM'] for x in predictions)/len(rows),
          independent_argmax_invalid=sum(x['independent_argmax'][0]>x['independent_argmax'][1] for x in predictions))
    else:
        summary['copy_status_counts']=dict(Counter(x['copy_status'] for x in predictions))
        summary['EOS_rate']=sum(x['EOS_emitted'] for x in predictions)/len(rows)
    return summary,predictions
def checkpoint(path,model,kind,step):
    torch.save({'model_state':model.state_dict(),'kind':kind,'step':step,'config':CFG},path)
def make_models(vocab_size):
    torch.manual_seed(CFG['seed'])
    enc=Encoder(vocab_size)
    return {'pointer':Pointer(copy.deepcopy(enc)),'sequence':Sequence(copy.deepcopy(enc),vocab_size)}
def fit():
    torch.set_num_threads(CFG['threads']);random.seed(CFG['seed']);np.random.seed(CFG['seed']);torch.manual_seed(CFG['seed'])
    OUT.mkdir(parents=True,exist_ok=True);splits,vocab,meta=prepare();stoi={x:i for i,x in enumerate(vocab)}
    models=make_models(len(vocab));opts={k:torch.optim.Adam(m.parameters(),lr=CFG['learning_rate']) for k,m in models.items()}
    rng=np.random.default_rng(CFG['seed']);orders=[rng.integers(len(splits['train']),size=CFG['batch_size']).tolist() for _ in range(CFG['steps'])]
    dump(OUT/'training_batches.json',orders)
    histories={k:[] for k in models};best={k:float('inf') for k in models};beststep={k:0 for k in models}
    for k,m in models.items():
        checkpoint(OUT/f'{k}-initial.pt',m,k,0);s,_=evaluate(m,k,splits['valid'],stoi,vocab)
        histories[k].append({'step':0,'valid':s});best[k]=s['mean_NLL'];checkpoint(OUT/f'{k}-best.pt',m,k,0)
    started=time.monotonic();loss_records=[]
    for step,indices in enumerate(orders,1):
        b=batch([splits['train'][i] for i in indices],stoi);entry={'step':step}
        for kind,m in models.items():
            m.train();opts[kind].zero_grad(set_to_none=True)
            before=copy.deepcopy(m.state_dict()) if step==1 else None
            loss,_=m.loss(b);loss.backward()
            unclipped={k:v.grad.detach().clone() for k,v in m.named_parameters()} if step==1 else None
            norm=torch.nn.utils.clip_grad_norm_(m.parameters(),CFG['gradient_clip'])
            clipped={k:v.grad.detach().clone() for k,v in m.named_parameters()} if step==1 else None
            opts[kind].step();entry[kind]={'loss':float(loss.detach()),'gradient_norm_before_clip':float(norm)}
            if step==1:
                torch.save({'before':before,'unclipped_gradient':unclipped,'clipped_gradient':clipped,
                   'after':m.state_dict(),'batch_indices':indices,'batch_ids':[splits['train'][i]['id'] for i in indices],
                   'loss':float(loss.detach()),'gradient_norm_before_clip':float(norm),
                   'optimizer':{'name':'Adam','learning_rate':CFG['learning_rate'],'betas':[.9,.999],'eps':1e-8,'weight_decay':0}},
                   OUT/f'{kind}-first-update.pt')
        loss_records.append(entry)
        if step%CFG['evaluate_every']==0 or step==CFG['steps']:
            for kind,m in models.items():
                v,_=evaluate(m,kind,splits['valid'],stoi,vocab);tr,_=evaluate(m,kind,splits['train'][:64],stoi,vocab)
                histories[kind].append({'step':step,'valid':v,'train_first64':tr})
                if v['mean_NLL']<best[kind]:
                    best[kind]=v['mean_NLL'];beststep[kind]=step;checkpoint(OUT/f'{kind}-best.pt',m,kind,step)
            dump(OUT/'history.json',{'evaluations':histories,'training_batches':loss_records})
            print(json.dumps({'step':step,'elapsed_seconds':round(time.monotonic()-started,2),
                 **{k:histories[k][-1]['valid'] for k in models}},ensure_ascii=False),flush=True)
    for kind,m in models.items():checkpoint(OUT/f'{kind}-last.pt',m,kind,CFG['steps'])
    summary={'config':CFG,'metadata':meta,'vocab_size':len(vocab),'models':{},
        'runtime':{'torch':torch.__version__,'numpy':np.__version__,'elapsed_seconds':time.monotonic()-started},
        'metrics':{'character_F1':'Multiset overlap of exact Unicode code points, including spaces/punctuation; per-question macro mean.',
                   'text_EM':'Exact raw string equality; no English article/punctuation normalization.',
                   'position_F1':'Overlap of original zero-based character positions.',
                   'pointer_NLL':'Mean over examples of start CE plus end CE.',
                   'sequence_NLL':'Sum of answer-character and EOS NLL divided by number of non-PAD target tokens.'}}
    for kind,m in models.items():
        summary['models'][kind]={'parameter_count':sum(x.numel() for x in m.parameters()),'best_step':beststep[kind],'evaluations':{}}
        for which in ['initial','best','last']:
            state=torch.load(OUT/f'{kind}-{which}.pt',map_location='cpu',weights_only=True);m.load_state_dict(state['model_state'])
            results={}
            for split,rows in splits.items():
                s,p=evaluate(m,kind,rows,stoi,vocab,details=(which=='best' and split=='holdout'));results[split]=s
                dump(OUT/f'{kind}-{which}-{split}-predictions.json',p)
            summary['models'][kind]['evaluations'][which]=results
    # Fixed held-out text with cyclically reassigned questions measures question use.
    m=models['pointer'];m.load_state_dict(torch.load(OUT/'pointer-best.pt',weights_only=True)['model_state'])
    ablated=[dict(r,question=splits['holdout'][(i+1)%len(splits['holdout'])]['question']) for i,r in enumerate(splits['holdout'])]
    shuffled,p=evaluate(m,'pointer',ablated,stoi,vocab)
    summary['pointer_question_shuffle']=shuffled;dump(OUT/'pointer-question-shuffle-predictions.json',p)
    median=int(np.median([len(r['answer']) for r in splits['train']]));rr=np.random.default_rng(CFG['seed']+1);baseline=[]
    for r in splits['holdout']:
        s=int(rr.integers(max(1,len(r['context'])-median+1)));text=r['context'][s:s+median]
        baseline.append({'id':r['id'],'start':s,'end':s+len(text)-1,'prediction':text,'character_F1':bag_f1(list(text),list(r['answer'])),'text_EM':text==r['answer']})
    summary['random_span_baseline']={'length_from_training_median':median,'seed':CFG['seed']+1,
       'holdout_character_F1':sum(x['character_F1'] for x in baseline)/len(baseline),
       'holdout_text_EM':sum(x['text_EM'] for x in baseline)/len(baseline)}
    dump(OUT/'random-span-baseline.json',baseline)
    preds=json.loads((OUT/'pointer-best-holdout-predictions.json').read_text(encoding='utf-8'))
    with (OUT/'holdout-submission-demo.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(['id','answer_text'])
        for r in preds:w.writerow([r['id'],' '.join(map(str,range(r['start'],r['end']+1)))])
    dump(OUT/'training-summary.json',summary)
    print(json.dumps({'finished':True,'best_steps':beststep,'summary':str(OUT/'training-summary.json')},ensure_ascii=False),flush=True)
if __name__=='__main__':fit()
