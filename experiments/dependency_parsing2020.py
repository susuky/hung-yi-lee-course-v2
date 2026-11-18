"""Tiny biaffine dependency parser on UD English EWT r2.5.

Run from the project root:
  python experiments/dependency_parsing2020.py
The fixed experiment trains for 600 updates on CPU and saves all selected data,
three checkpoints, full logits, predictions, and mechanism-lab results.
"""
from pathlib import Path
from collections import Counter
import json,random,time,sys,importlib.util
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/output/dependency-parsing-2020'
FIG=ROOT/'assets/diagrams/dependency-parsing-2020'
DATA=ROOT/'sources/data/dependency2020-ud-ewt-r2.5'
spec=importlib.util.spec_from_file_location('dependency_mechanisms',Path(__file__).with_name('dependency_parsing2020_mechanisms.py'))
mech=importlib.util.module_from_spec(spec);spec.loader.exec_module(mech)
write_json=mech.write_json
UPOS=['ADJ','ADP','ADV','AUX','CCONJ','DET','INTJ','NOUN','NUM','PART','PRON','PROPN','PUNCT','SCONJ','SYM','VERB','X']
LABELS=sorted('acl advcl advmod amod appos aux case cc ccomp clf compound conj cop csubj dep det discourse dislocated expl fixed flat goeswith iobj list mark nmod nsubj nummod obj obl orphan parataxis punct reparandum root vocative xcomp'.split())
CONFIG={'seed':20261114,'train_sentences':512,'dev_sentences':96,'test_sentences':128,
        'min_words':3,'max_words':12,'word_dim':32,'pos_dim':8,'hidden_per_direction':24,
        'arc_dim':24,'label_dim':16,'steps':600,'batch_size':32,'learning_rate':.003,
        'dropout':.15,'word_dropout':.1,'gradient_clip':5.,
        'threads':2,'dataset':'UD English EWT r2.5','pos_input':'provided annotated UPOS',
        'label_policy':'universal DEPREL before colon; fixed 37-label inventory',
        'decoding_label_policy':'head 0 forces root label; all other heads exclude root label',
        'checkpoint_policy':'fixed 600 updates; dev monitored every 100; test first evaluated after training'}

def read_conllu(path):
    records=[]
    for block in path.read_text(encoding='utf8').strip().split('\n\n'):
        rows=[];sentid='';text=''
        for line in block.splitlines():
            if line.startswith('# sent_id = '):sentid=line.split(' = ',1)[1]
            elif line.startswith('# text = '):text=line.split(' = ',1)[1]
            elif line and not line.startswith('#'):
                cols=line.split('\t')
                if cols[0].isdigit():rows.append(cols)
        if not rows:continue
        records.append({'sent_id':sentid,'text':text,'forms':[r[1] for r in rows],
                        'upos':[r[3] for r in rows],'heads':[0]+[int(r[6]) for r in rows],
                        'relations':[r[7].split(':')[0] for r in rows],
                        'original_relations':[r[7] for r in rows]})
    return records

def prepare_data(config=None):
    cfg=dict(CONFIG if config is None else config);splits={};stats={}
    for k,split in enumerate(['train','dev','test']):
        allrows=read_conllu(DATA/f'en_ewt-ud-{split}.conllu')
        eligible=[r for r in allrows if cfg['min_words']<=len(r['forms'])<=cfg['max_words']]
        rng=random.Random(cfg['seed']+k)
        chosen=rng.sample(eligible,cfg[split+'_sentences'])
        splits[split]=chosen
        stats[split]={'original_sentences':len(allrows),'eligible_sentences':len(eligible),
                      'selected_sentences':len(chosen),'words':sum(len(r['forms']) for r in chosen)}
    counts=Counter(w.lower() for r in splits['train'] for w in r['forms'])
    words=['<pad>','<unk>','<root>']+sorted(counts)
    pos=['<pad>','<root>']+UPOS
    wi={w:i for i,w in enumerate(words)};pi={p:i for i,p in enumerate(pos)}
    li={l:i for i,l in enumerate(LABELS)}
    width=cfg['max_words']+1;arrays={}
    for split,rows in splits.items():
        n=len(rows)
        word=np.zeros((n,width),dtype=np.int64);tags=np.zeros_like(word)
        heads=np.full_like(word,-100);labels=np.full_like(word,-100);lengths=[]
        for i,r in enumerate(rows):
            m=len(r['forms']);lengths.append(m+1)
            word[i,0]=wi['<root>'];tags[i,0]=pi['<root>']
            word[i,1:m+1]=[wi.get(w.lower(),wi['<unk>']) for w in r['forms']]
            tags[i,1:m+1]=[pi[t] for t in r['upos']]
            heads[i,1:m+1]=r['heads'][1:];labels[i,1:m+1]=[li[l] for l in r['relations']]
            if not mech.is_tree(r['heads'],True):raise ValueError('Selected basic tree is not single-rooted: '+r['sent_id'])
        arrays[split]={'words':word,'pos':tags,'heads':heads,'labels':labels,'lengths':np.array(lengths)}
        stats[split]['oov_tokens']=int((word==1).sum())
        stats[split]['oov_rate']=stats[split]['oov_tokens']/stats[split]['words']
        stats[split]['punctuation_tokens']=sum(t=='PUNCT' for r in rows for t in r['upos'])
    strings={s:{tuple(w.lower() for w in r['forms']) for r in rows} for s,rows in splits.items()}
    overlaps={a+'_'+b:len(strings[a]&strings[b]) for a,b in [('train','dev'),('train','test'),('dev','test')]}
    meta={'config':cfg,'vocabulary':words,'pos_inventory':pos,'label_inventory':LABELS,
          'stats':stats,'selected_text_overlap':overlaps,'splits':splits,
          'input_columns':['integer ID','FORM','UPOS'],'target_columns':['HEAD','DEPREL'],
          'ignored_rows':'multiword-token range IDs and enhanced empty-node decimal IDs',
          'enhanced_DEPS':'not used; this experiment predicts the basic HEAD/DEPREL tree'}
    OUT.mkdir(parents=True,exist_ok=True)
    write_json(OUT/'dataset.json',meta)
    np.savez_compressed(OUT/'dataset.npz',**{s+'_'+k:v for s,d in arrays.items() for k,v in d.items()})
    return meta,arrays

class BiaffineParser(nn.Module):
    def __init__(self,vocab_size,pos_size,config=None):
        super().__init__();self.cfg=dict(CONFIG if config is None else config)
        c=self.cfg;self.word=nn.Embedding(vocab_size,c['word_dim'],padding_idx=0)
        self.pos=nn.Embedding(pos_size,c['pos_dim'],padding_idx=0)
        self.encoder=nn.LSTM(c['word_dim']+c['pos_dim'],c['hidden_per_direction'],
                             batch_first=True,bidirectional=True)
        h=2*c['hidden_per_direction'];a=c['arc_dim'];l=c['label_dim']
        self.arc_head=nn.Linear(h,a);self.arc_dep=nn.Linear(h,a)
        self.label_head=nn.Linear(h,l);self.label_dep=nn.Linear(h,l)
        self.arc_U=nn.Parameter(torch.empty(a,a+1))
        self.label_U=nn.Parameter(torch.empty(len(LABELS),l+1,l+1))
        nn.init.xavier_uniform_(self.arc_U);nn.init.xavier_uniform_(self.label_U)
        self.dropout=nn.Dropout(c['dropout'])
    def forward(self,words,pos,lengths):
        x=self.dropout(torch.cat([self.word(words),self.pos(pos)],dim=-1))
        packed=pack_padded_sequence(x,lengths.cpu(),batch_first=True,enforce_sorted=False)
        encoded,_=self.encoder(packed)
        encoded,_=pad_packed_sequence(encoded,batch_first=True,total_length=words.shape[1])
        r=self.dropout(encoded)
        ah=torch.tanh(self.arc_head(r));ad=torch.tanh(self.arc_dep(r))
        lh=torch.tanh(self.label_head(r));ld=torch.tanh(self.label_dep(r))
        ad1=torch.cat([ad,torch.ones_like(ad[...,:1])],-1)
        arc=torch.einsum('bhk,kl,bil->bih',ah,self.arc_U,ad1)
        lh1=torch.cat([lh,torch.ones_like(lh[...,:1])],-1)
        ld1=torch.cat([ld,torch.ones_like(ld[...,:1])],-1)
        label=torch.einsum('bhk,rkl,bil->bihr',lh1,self.label_U,ld1)
        size=words.shape[1]
        headmask=torch.arange(size)[None,:]>=lengths[:,None]
        arc=arc.masked_fill(headmask[:,None,:],mech.NEG)
        arc=arc.masked_fill(torch.eye(size,dtype=torch.bool)[None],mech.NEG)
        arc[:,0,:]=mech.NEG
        return arc,label

def tensors(d,idx=None):
    return {k:torch.from_numpy(v if idx is None else v[idx]) for k,v in d.items()}

def loss_from_logits(arc,label,targets):
    valid=targets['heads']!=-100
    arc_loss=F.cross_entropy(arc[valid],targets['heads'][valid])
    pairs=label.gather(2,targets['heads'].clamp_min(0)[...,None,None].expand(-1,-1,1,len(LABELS))).squeeze(2)
    label_loss=F.cross_entropy(pairs[valid],targets['labels'][valid])
    return arc_loss+label_loss,arc_loss,label_loss

def forward_arrays(model,arr,batch=64):
    model.eval();arcs=[];labels=[]
    with torch.no_grad():
        for start in range(0,len(arr['words']),batch):
            t=tensors(arr,np.arange(start,min(start+batch,len(arr['words']))))
            a,l=model(t['words'],t['pos'],t['lengths']);arcs.append(a.numpy());labels.append(l.numpy())
    return np.concatenate(arcs),np.concatenate(labels)

def choose_labels(label_scores,heads):
    root=LABELS.index('root');out=[root]
    for d,h in enumerate(heads[1:],1):
        if h==0:out.append(root)
        else:
            logits=label_scores[d,h].copy();logits[root]=mech.NEG;out.append(int(logits.argmax()))
    return out

def metrics(rows,predictions):
    counts={name:{'words':0,'head_correct':0,'labeled_correct':0,'exact_head_sentences':0,
                  'exact_labeled_sentences':0} for name in ['all','without_punct']}
    cycles=multi=single=roots=0
    for row,pred in zip(rows,predictions):
        gold=row['heads'];ph=pred['heads'];pl=[LABELS[x] for x in pred['labels'][1:]]
        cycles+=not mech.is_tree(ph);multi+=sum(h==0 for h in ph[1:])>1
        single+=mech.is_tree(ph,True)
        roots+=([i for i,h in enumerate(ph[1:],1) if h==0]==[i for i,h in enumerate(gold[1:],1) if h==0])
        for scope in counts:
            idx=[i for i,t in enumerate(row['upos']) if scope=='all' or t!='PUNCT']
            hc=[ph[i+1]==gold[i+1] for i in idx]
            lc=[ph[i+1]==gold[i+1] and pl[i]==row['relations'][i] for i in idx]
            c=counts[scope];c['words']+=len(idx);c['head_correct']+=sum(hc);c['labeled_correct']+=sum(lc)
            c['exact_head_sentences']+=all(hc);c['exact_labeled_sentences']+=all(lc)
    for c in counts.values():
        c['uas']=c['head_correct']/c['words'];c['las']=c['labeled_correct']/c['words']
    return {'sentences':len(rows),'cyclic_sentences':int(cycles),'multiple_root_children':int(multi),
            'valid_single_root_trees':int(single),'correct_root_sets':int(roots),**counts}

def decode_all(rows,arc,label,modes=('greedy','mst','single_root')):
    predictions={mode:[] for mode in modes}
    for idx,row in enumerate(rows):
        n=len(row['forms']);s=arc[idx,:n+1,:n+1]
        for mode in modes:
            heads=([0]+s[1:].argmax(1).tolist()) if mode=='greedy' else mech.mst_decode(s,mode=='single_root')
            pred={'heads':heads,'labels':choose_labels(label[idx],heads),'score':mech.tree_score(s,heads)}
            predictions[mode].append(pred)
    return predictions,{mode:metrics(rows,p) for mode,p in predictions.items()}

def greedy_monitor(model,meta,arrays):
    out={}
    for split in ['train','dev']:
        a,l=forward_arrays(model,arrays[split])
        _,m=decode_all(meta['splits'][split],a,l,('greedy',));out[split]=m['greedy']
    return out

def train_model(meta,arrays,steps=None):
    cfg=meta['config'];steps=cfg['steps'] if steps is None else int(steps)
    torch.set_num_threads(cfg['threads']);torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed'])
    model=BiaffineParser(len(meta['vocabulary']),len(meta['pos_inventory']),cfg)
    torch.save(model.state_dict(),OUT/'initial-model.pt')
    opt=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'])
    rng=np.random.default_rng(cfg['seed']+100);history=[]
    began=time.perf_counter()
    history.append({'step':0,'elapsed':0.,'monitor':greedy_monitor(model,meta,arrays)})
    for step in range(1,steps+1):
        model.train()
        idx=rng.integers(0,len(arrays['train']['words']),size=cfg['batch_size'])
        batch=tensors(arrays['train'],idx)
        words=batch['words'].clone()
        replace=(torch.rand(words.shape)<cfg['word_dropout'])&(words>2)
        words[replace]=1
        opt.zero_grad();arc,label=model(words,batch['pos'],batch['lengths'])
        loss,al,ll=loss_from_logits(arc,label,batch);loss.backward()
        gradnorm=float(nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip']))
        opt.step()
        if step==100:torch.save(model.state_dict(),OUT/'step100-model.pt')
        if step==1 or step%100==0 or step==steps:
            rec={'step':step,'loss':loss.item(),'arc_loss':al.item(),'label_loss':ll.item(),
                 'gradient_norm_before_clip':gradnorm,'elapsed':time.perf_counter()-began}
            if step%100==0 or step==steps:rec['monitor']=greedy_monitor(model,meta,arrays)
            history.append(rec);print(json.dumps({'step':step,'loss':rec['loss'],'elapsed':rec['elapsed']}),flush=True)
    torch.save(model.state_dict(),OUT/'final-model.pt')
    write_json(OUT/'training.json',{'steps':steps,'history':history,'runtime_seconds':time.perf_counter()-began,
                'parameter_count':sum(p.numel() for p in model.parameters()),
                'parameter_groups':{k:p.numel() for k,p in model.named_parameters()}})
    return model,history

def evaluate_saved(meta,arrays):
    cfg=meta['config'];results={};predictions={};model=BiaffineParser(len(meta['vocabulary']),len(meta['pos_inventory']),cfg)
    for name in ['initial','step100','final']:
        p=OUT/(name+'-model.pt')
        if not p.exists():continue
        model.load_state_dict(torch.load(p,weights_only=True,map_location='cpu'));model.eval()
        splits=['train','dev','test'] if name=='final' else ['test']
        results[name]={};predictions[name]={}
        for split in splits:
            arc,label=forward_arrays(model,arrays[split])
            np.savez_compressed(OUT/f'{name}-{split}-logits.npz',arc=arc,label=label)
            pred,metric=decode_all(meta['splits'][split],arc,label)
            results[name][split]=metric;predictions[name][split]=pred
            print(json.dumps({'checkpoint':name,'split':split,'single_root_uas':metric['single_root']['without_punct']['uas'],
                              'single_root_las':metric['single_root']['without_punct']['las']}),flush=True)
    rows=meta['splits']['test'];pred=predictions['final']['test']
    delta=[]
    for i,row in enumerate(rows):
        n=len(row['forms']);g=pred['greedy'][i]['heads'];m=pred['single_root'][i]['heads'];gold=row['heads']
        delta.append(sum(x==y for x,y in zip(m[1:],gold[1:]))-sum(x==y for x,y in zip(g[1:],gold[1:])))
    eligible=[i for i,r in enumerate(rows) if len(r['forms'])<=8]
    cases={'improvement':max(eligible,key=lambda i:(delta[i],-i)),
           'harm':min(eligible,key=lambda i:(delta[i],i)),
           'error':max(eligible,key=lambda i:(sum(a!=b for a,b in zip(pred['single_root'][i]['heads'][1:],rows[i]['heads'][1:])), -i))}
    selected={}
    for name,i in cases.items():
        selected[name]={'test_index':i,'data':rows[i],'predictions':{m:pred[m][i] for m in pred},'head_correct_gain':delta[i]}
    strata={}
    wordset=set(meta['vocabulary'])
    for group in ['seen','oov']:
        total=hc=lc=0
        for row,p in zip(rows,pred['single_root']):
            for j,w in enumerate(row['forms']):
                if (w.lower() not in wordset)!=(group=='oov'):continue
                total+=1;ok=p['heads'][j+1]==row['heads'][j+1];hc+=ok
                lc+=ok and LABELS[p['labels'][j+1]]==row['relations'][j]
        strata[group]={'words':total,'head_correct':hc,'labeled_correct':lc,'uas':hc/total if total else None,'las':lc/total if total else None}
    write_json(OUT/'evaluation.json',results)
    write_json(OUT/'predictions.json',predictions)
    write_json(OUT/'cases.json',{'selection':'Among test sentences with <=8 words: largest gain, smallest gain, most single-root head errors; earliest index breaks ties.',
                               'cases':selected,'all_head_correct_deltas':delta,'vocabulary_strata_all_words':strata})
    return results,predictions,selected

def run(steps=600):
    torch.set_num_threads(CONFIG['threads'])
    cfg=dict(CONFIG);cfg['steps']=int(steps)
    write_json(OUT/'config.json',cfg)
    mechanics=mech.run_mechanisms()
    meta,arrays=prepare_data(cfg)
    model,history=train_model(meta,arrays,steps=steps)
    results,predictions,cases=evaluate_saved(meta,arrays)
    summary={'config':cfg,'data_stats':meta['stats'],'vocabulary_size':len(meta['vocabulary']),
             'selected_text_overlap':meta['selected_text_overlap'],
             'parameter_count':sum(p.numel() for p in model.parameters()),
             'parameter_groups':{k:p.numel() for k,p in model.named_parameters()},
             'evaluation':results,'case_indices':{k:v['test_index'] for k,v in cases.items()},
             'mechanism_file':'experiments/output/dependency-parsing-2020/mechanisms.json'}
    write_json(OUT/'results.json',summary)
    return summary

if __name__=='__main__':
    result=run()
    print(json.dumps({'complete':True,'parameters':result['parameter_count'],
                      'test':result['evaluation']['final']['test']}),flush=True)
