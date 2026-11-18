"""Coreference lesson: learned spans, antecedent ranking, and pruning.
Run from project root with the project torch environment.
The corpus is authored for this lesson; split by person/person/object combination.
"""
from pathlib import Path
import json, math, time, random, itertools, argparse, copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.optimize import linear_sum_assignment

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/output/coreference-2020'
SEED=20261114
CONFIG={'seed':SEED,'embedding':24,'gru_hidden_per_direction':24,'span_width_embedding':4,
        'mention_hidden':32,'pair_hidden':48,'distance_embedding':8,'max_span_width':3,
        'train_keep':18,'batch_documents':4,'mention_updates':400,'joint_updates':1000,
        'mention_lr':0.003,'joint_lr':0.0015,'joint_mention_weight':0.1,'clip':3.0}

def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')

def document(female,male,noun,adj,template):
    names={'F':female,'M':male}
    pron={'F':{'sub':'she','obj':'her','poss':'her'},'M':{'sub':'he','obj':'him','poss':'his'}}
    owner='F' if template in (0,3) else 'M'
    visitor='M' if owner=='F' else 'F'
    tok=[]; gold=[]
    def word(x): tok.extend(x.split())
    def mention(x,c):
        a=len(tok);word(x);gold.append([a,len(tok)-1,c]);return a
    def possessive(with_adjective,capital=False):
        p=pron[owner]['poss'];p=p.capitalize() if capital else p
        a=mention(p,owner)
        if with_adjective:word(adj)
        word(noun);gold.append([a,len(tok)-1,'O'])
    if template in (0,1):
        mention(names[owner],owner);word('showed');mention(names[visitor],visitor);possessive(True);word('.')
    else:
        mention(names[visitor],visitor);word('saw');mention(names[owner],owner);word('holding');possessive(True);word('.')
    mention(pron[visitor]['sub'].capitalize(),visitor);word('thanked');mention(pron[owner]['obj'],owner);word('.')
    mention('The '+noun,'O');word('pleased');mention(pron[visitor]['obj'],visitor);word('.')
    possessive(False,True);word('was heavy .')
    mention(pron[owner]['sub'].capitalize(),owner);word('smiled .')
    gold.sort(key=lambda x:(x[0],x[1]))
    return {'tokens':tok,'mentions':gold,'combination':[female,male,noun],'adjective':adj,
            'template':template,'owner':owner,'text':' '.join(tok)}

def make_corpus():
    combos=list(itertools.product(['Ada','Bea','Cora','Dina'],['Alan','Ben','Carl','Drew'],
                                  ['book','map','key','hat','cup','box']))
    random.Random(SEED).shuffle(combos)
    groups={'train':combos[:64],'dev':combos[64:80],'test':combos[80:]}
    docs={}
    for split,group in groups.items():
        docs[split]=[]
        for triplet in group:
            for adjective in ['red','blue','small']:
                for template in range(4):
                    d=document(*triplet,adjective,template)
                    d['id']=split+'-'+str(len(docs[split])).zfill(4);docs[split].append(d)
    vocab=['<pad>']+sorted({t.lower() for ds in docs.values() for d in ds for t in d['tokens']})
    return docs,vocab,groups

def span_indices(tokens,max_width=3):
    result=[]
    for start in range(len(tokens)):
        for end in range(start,min(len(tokens),start+max_width)):
            if end>start and '.' in tokens[start:end+1]:continue
            result.append((start,end))
    return result

def tensorize(d,vocab):
    table={s:i for i,s in enumerate(vocab)}
    spans=span_indices(d['tokens'])
    entity={(a,b):{'F':1,'M':2,'O':3}[c] for a,b,c in d['mentions']}
    return {'ids':torch.tensor([table[t.lower()] for t in d['tokens']]),
            'spans':torch.tensor(spans),'cluster':torch.tensor([entity.get(s,0) for s in spans])}

class SpanCoreference(nn.Module):
    def __init__(self,vocab_size):
        super().__init__()
        self.embedding=nn.Embedding(vocab_size,24,padding_idx=0)
        self.context=nn.GRU(24,24,bidirectional=True,batch_first=True)
        self.head=nn.Linear(48,1)
        self.width=nn.Embedding(4,4)
        self.mention=nn.Sequential(nn.Linear(124,32),nn.ReLU(),nn.Linear(32,1))
        self.distance=nn.Embedding(8,8)
        self.pair=nn.Sequential(nn.Linear(380,48),nn.ReLU(),nn.Linear(48,1))
    def encode(self,item):
        lexical=self.embedding(item['ids'])
        contextual,_=self.context(lexical[None,:,:]);contextual=contextual[0]
        spans=item['spans'];positions=torch.arange(len(item['ids']))
        inside=(positions[None,:]>=spans[:,0,None])&(positions[None,:]<=spans[:,1,None])
        alpha=self.head(contextual).squeeze(-1)[None,:].expand(len(spans),-1).masked_fill(~inside,-1e4)
        attention=alpha.softmax(-1)
        attended=attention@lexical
        g=torch.cat([contextual[spans[:,0]],contextual[spans[:,1]],attended,self.width(spans[:,1]-spans[:,0]+1)],-1)
        return g,self.mention(g).squeeze(-1),attention,contextual,lexical
    def pair_scores(self,g,spans):
        n=len(g)
        gi=g[:,None,:].expand(n,n,-1);gj=g[None,:,:].expand(n,n,-1)
        # Positive token distance from the current span's start to the antecedent's start.
        dist=(spans[:,0,None]-spans[None,:,0]).clamp(min=0)
        bucket=torch.floor(torch.log2(dist.float()+1)).long().clamp(max=7)
        inp=torch.cat([gi,gj,gi*gj,self.distance(bucket)],-1)
        return self.pair(inp).squeeze(-1)

def antecedent_scores(mention,pair):
    k=len(mention)
    raw=mention[:,None]+mention[None,:]+pair
    allowed=torch.arange(k)[None,:]<torch.arange(k)[:,None]
    return torch.cat([mention.new_zeros((k,1)),raw.masked_fill(~allowed,-1e4)],dim=1)

def gold_antecedent_mask(cluster):
    k=len(cluster)
    same=(cluster[:,None]==cluster[None,:])&(cluster[:,None]>0)
    earlier=torch.arange(k)[None,:]<torch.arange(k)[:,None]
    good=same&earlier
    return torch.cat([(~good.any(1))[:,None],good],1)

def mention_loss(logits,cluster):
    target=(cluster>0).float()
    pos_weight=(1-target).sum()/target.sum()
    return F.binary_cross_entropy_with_logits(logits,target,pos_weight=pos_weight)

def loss_for(model,item,joint):
    g,m,*_=model.encode(item)
    ml=mention_loss(m,item['cluster'])
    if not joint:return ml,ml.detach(),ml.detach()*0
    kept=torch.topk(m,min(CONFIG['train_keep'],len(m))).indices.sort().values
    scores=antecedent_scores(m[kept],model.pair_scores(g[kept],item['spans'][kept]))
    gold=gold_antecedent_mask(item['cluster'][kept])
    rl=(scores.logsumexp(-1)-scores.masked_fill(~gold,-1e4).logsumexp(-1)).mean()
    return rl+CONFIG['joint_mention_weight']*ml,ml.detach(),rl.detach()

def clusters_from_links(spans,antecedents):
    parent=list(range(len(spans)))
    def find(a):
        while parent[a]!=a:
            parent[a]=parent[parent[a]];a=parent[a]
        return a
    for i,j in enumerate(antecedents):
        if j>=0:
            a,b=find(i),find(int(j));parent[a]=b
    groups={}
    for i,s in enumerate(spans):groups.setdefault(find(i),[]).append(tuple(map(int,s)))
    return [g for g in groups.values() if len(g)>1]

def gold_clusters(d):
    return [[(a,b) for a,b,label in d['mentions'] if label==c] for c in ['F','M','O']]

def scores_numpy(m,pair,keep):
    if keep=='all':kept=np.arange(len(m))
    else:kept=np.sort(np.argsort(-m,kind='stable')[:min(int(keep),len(m))])
    z=m[kept,None]+m[None,kept]+pair[np.ix_(kept,kept)]
    z[np.arange(len(kept))[None,:]>=np.arange(len(kept))[:,None]]=-1e4
    z=np.concatenate([np.zeros((len(kept),1)),z],axis=1)
    ant=z.argmax(axis=1)-1
    return kept,z,ant

def prf(num_p,den_p,num_r,den_r):
    p=num_p/den_p if den_p else 0.;r=num_r/den_r if den_r else 0.
    return {'p':p,'r':r,'f1':2*p*r/(p+r) if p+r else 0.}

def metric_counts(gold,pred):
    gold=[set(c) for c in gold];pred=[set(c) for c in pred]
    def muc(a,b):
        other={v:j for j,c in enumerate(b) for v in c}
        numerator=denominator=0
        for c in a:
            if len(c)<2:continue
            partitions=len({other[v] for v in c if v in other})+sum(v not in other for v in c)
            numerator+=len(c)-partitions;denominator+=len(c)-1
        return numerator,denominator
    mr,mdr=muc(gold,pred);mp,mdp=muc(pred,gold)
    bp=sum(len(g&r)**2/len(r) for g in gold for r in pred)
    br=sum(len(g&r)**2/len(g) for g in gold for r in pred)
    bdp=sum(map(len,pred));bdr=sum(map(len,gold))
    phi=np.array([[2*len(g&r)/(len(g)+len(r)) for r in pred] for g in gold])
    if len(gold) and len(pred):
        row,col=linear_sum_assignment(-phi);sim=float(phi[row,col].sum())
    else:sim=0.
    return {'muc':[mp,mdp,mr,mdr],'b3':[bp,bdp,br,bdr],
            'ceafe':[sim,len(pred),sim,len(gold)]}

def aggregate(counts):
    totals={k:np.sum([c[k] for c in counts],axis=0).tolist() for k in ['muc','b3','ceafe']}
    metrics={k:prf(*v) for k,v in totals.items()}
    metrics['conll_f1']=sum(metrics[k]['f1'] for k in totals)/3
    metrics['counts']=totals
    return metrics

def predict_record(d,spans,m,pair,keep,state):
    kept,scores,antecedents=scores_numpy(m,pair,keep)
    pred=clusters_from_links(spans[kept],antecedents)
    gold=gold_clusters(d)
    true_spans={tuple(x) for c in gold for x in c}
    retained={tuple(map(int,x)) for x in spans[kept]}
    mentioned={tuple(x) for c in pred for x in c}
    return {'id':d['id'],'state':state,'keep':keep,'kept_indices':kept.tolist(),
            'antecedents':antecedents.tolist(),'clusters':pred,
            'counts':metric_counts(gold,pred),
            'candidate_mentions':len(kept),'candidate_gold_recalled':len(true_spans&retained),
            'gold_mentions':len(true_spans),'output_mentions':len(mentioned),
            'output_mention_true_positive':len(true_spans&mentioned),
            'cluster_exact':{frozenset(c) for c in gold}=={frozenset(c) for c in pred}}

def summarize_records(records):
    result=aggregate([r['counts'] for r in records])
    result.update({'documents':len(records),'exact_documents':sum(r['cluster_exact'] for r in records),
                   'gold_mentions':sum(r['gold_mentions'] for r in records),
                   'candidate_gold_recalled':sum(r['candidate_gold_recalled'] for r in records),
                   'candidate_mentions':sum(r['candidate_mentions'] for r in records),
                   'output_mention_true_positive':sum(r['output_mention_true_positive'] for r in records),
                   'output_mentions':sum(r['output_mentions'] for r in records)})
    result['candidate_mention_recall']=result['candidate_gold_recalled']/result['gold_mentions']
    result['output_mention_prf']=prf(result['output_mention_true_positive'],result['output_mentions'],
                                   result['output_mention_true_positive'],result['gold_mentions'])
    return result

@torch.no_grad()
def evaluate_state(model,docs,vocab,state,arrays,predictions):
    model.eval()
    for i,d in enumerate(docs):
        item=tensorize(d,vocab);g,m,a,h,x=model.encode(item)
        pair=model.pair_scores(g,item['spans'])
        prefix=state+'_'+str(i).zfill(4)
        for key,t in [('mention',m),('pair',pair),('attention',a),('span_features',g),('context',h),('lexical',x),('spans',item['spans'])]:
            arrays[prefix+'_'+key]=t.numpy()
        for keep in [6,12,18,'all']:
            predictions.append(predict_record(d,item['spans'].numpy(),m.numpy(),pair.numpy(),keep,state))
    model.train()

def run():
    torch.set_num_threads(2);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    OUT.mkdir(parents=True,exist_ok=True)
    docs,vocab,groups=make_corpus()
    dump(OUT/'corpus.json',{'description':'Authored controlled coreference corpus; three entities, nested possessives; all gold clusters have more than one mention.',
                          'split_unit':'female_name,male_name,object combination','groups':groups,'vocabulary':vocab,'documents':docs})
    model=SpanCoreference(len(vocab))
    initial=copy.deepcopy(model.state_dict())
    torch.save({'config':CONFIG,'vocabulary':vocab,'state_dict':initial,'updates':0},OUT/'initial.pt')
    train=[tensorize(d,vocab) for d in docs['train']]
    rng=np.random.default_rng(SEED+1);opt=torch.optim.Adam(model.parameters(),lr=CONFIG['mention_lr'])
    history=[];started=time.perf_counter()
    for step in range(1,1401):
        joint=step>400
        if step==401:
            for pg in opt.param_groups:pg['lr']=CONFIG['joint_lr']
        selected=rng.integers(len(train),size=CONFIG['batch_documents'])
        opt.zero_grad();values=[]
        for idx in selected:
            loss,ml,rl=loss_for(model,train[int(idx)],joint)
            (loss/len(selected)).backward();values.append([loss.item(),ml.item(),rl.item()])
        torch.nn.utils.clip_grad_norm_(model.parameters(),CONFIG['clip']);opt.step()
        if step%50==0 or step==1:
            record={'step':step,'phase':'joint' if joint else 'mention','loss':np.mean(values,axis=0).tolist(),
                    'elapsed_seconds':time.perf_counter()-started}
            history.append(record);print(json.dumps(record),flush=True)
        if step==400:
            mention_state=copy.deepcopy(model.state_dict())
            torch.save({'config':CONFIG,'vocabulary':vocab,'state_dict':mention_state,'updates':400},OUT/'mention.pt')
    final=copy.deepcopy(model.state_dict())
    torch.save({'config':CONFIG,'vocabulary':vocab,'state_dict':final,'updates':1400},OUT/'final.pt')
    dump(OUT/'training-log.json',history)
    arrays={};predictions=[]
    for name,state in [('initial',initial),('mention',mention_state),('final',final)]:
        model.load_state_dict(state);evaluate_state(model,docs['test'],vocab,name,arrays,predictions)
        print(json.dumps({'evaluated':name,'documents':len(docs['test'])}),flush=True)
    np.savez_compressed(OUT/'test-forward-arrays.npz',**arrays)
    dump(OUT/'test-predictions.json',predictions)
    summary={}
    for state in ['initial','mention','final']:
        for keep in [6,12,18,'all']:
            rows=[r for r in predictions if r['state']==state and r['keep']==keep]
            summary[state+'-k'+str(keep)]=summarize_records(rows)
    # A fixed, deliberately simple distance baseline: link every gold mention to the preceding gold mention.
    nearest=[];oracle=[];model.load_state_dict(final);model.eval()
    with torch.no_grad():
        for i,d in enumerate(docs['test']):
            gold=gold_clusters(d)
            spans=np.array(sorted(s for c in gold for s in c))
            pred=clusters_from_links(spans,np.arange(len(spans))-1)
            nearest.append(metric_counts(gold,pred))
            item=tensorize(d,vocab);g,m,*_=model.encode(item)
            keep=torch.nonzero(item['cluster']>0).squeeze(1)
            scores=antecedent_scores(m[keep],model.pair_scores(g[keep],item['spans'][keep]))
            antecedents=scores.argmax(1).numpy()-1
            pred=clusters_from_links(item['spans'][keep].numpy(),antecedents)
            oracle.append({'id':d['id'],'kept_indices':keep.tolist(),'antecedents':antecedents.tolist(),
                           'clusters':pred,'counts':metric_counts(gold,pred),
                           'cluster_exact':{frozenset(c) for c in gold}=={frozenset(c) for c in pred}})
    dump(OUT/'oracle-mention-predictions.json',oracle)
    summary['nearest-gold-mentions']=aggregate(nearest)
    summary['final-gold-mentions']=aggregate([r['counts'] for r in oracle])
    summary['final-gold-mentions']['exact_documents']=sum(r['cluster_exact'] for r in oracle)
    # Same final checkpoint, no extra fitting or checkpoint selection, on the separate development combinations.
    dev_records=[]
    with torch.no_grad():
        for d in docs['dev']:
            item=tensorize(d,vocab);g,m,*_=model.encode(item);pair=model.pair_scores(g,item['spans'])
            dev_records.append(predict_record(d,item['spans'].numpy(),m.numpy(),pair.numpy(),18,'final'))
    dump(OUT/'dev-predictions.json',dev_records)
    summary['final-dev-k18']=summarize_records(dev_records)
    summary['training']={'config':CONFIG,'parameter_count':sum(p.numel() for p in model.parameters()),
                         'train_documents':len(docs['train']),'dev_documents':len(docs['dev']),'test_documents':len(docs['test']),
                         'vocabulary_size':len(vocab),'updates':1400,'seed':SEED,
                         'saved_states':['initial.pt','mention.pt','final.pt'],
                         'elapsed_seconds':time.perf_counter()-started,
                         'torch_version':torch.__version__,'numpy_version':np.__version__,
                         'candidate_counts':sorted({len(span_indices(d['tokens'])) for d in docs['test']}),
                         'gold_mentions_per_document':sorted({len(d['mentions']) for d in docs['test']})}
    dump(OUT/'metrics.json',summary)
    print(json.dumps({'done':True,'summary':summary},ensure_ascii=False),flush=True)

if __name__=='__main__':
    run()
