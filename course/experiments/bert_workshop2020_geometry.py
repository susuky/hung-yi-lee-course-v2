"""Saved-layer geometry and CTB structural probes for the HW4 workshop."""
from pathlib import Path
import math, gc, time, collections
import numpy as np
import torch
from torch.nn import functional as F
from scipy.stats import spearmanr
from transformers import BertModel
import bert_workshop2020 as w
def bert(nli=False):
    m=BertModel.from_pretrained(w.MODEL,local_files_only=True,attn_implementation='eager')
    if nli:
        state=torch.load(w.OUT/'nli-best.pt',weights_only=True)
        m.load_state_dict({k[5:]:v for k,v in state.items() if k.startswith('bert.')})
    m.eval();return m
def encode_geometry(nli=False):
    tok=w.tokenizer();rows=w.load('geometry-data.json');model=bert(nli)
    encoded=tok([r['premise'] for r in rows],[r['hypothesis'] for r in rows],padding='max_length',truncation=True,max_length=w.MAXLEN,return_tensors='pt')
    features=[]
    with torch.no_grad():
        for s in range(0,len(rows),w.BATCH):
            b={k:v[s:s+w.BATCH] for k,v in encoded.items()}
            out=model(**b,output_hidden_states=True)
            # HW4-1 explicitly asks for raw lexical lookup at layer 0.
            states=[model.embeddings.word_embeddings(b['input_ids'])]+list(out.hidden_states[1:])
            for j in range(len(b['input_ids'])):
                mask=~torch.isin(b['input_ids'][j],torch.tensor([0,101,102]))
                features.append(torch.stack([x[j,mask] for x in states]))
    result=dict(data=rows,input_ids=[x[~torch.isin(x,torch.tensor([0,101,102]))] for x in encoded['input_ids']],features=features)
    torch.save(result,w.OUT/('geometry-nli.pt' if nli else 'geometry-pretrained.pt'))
    del model;gc.collect();return result
def ratios(x):
    x=np.asarray(x,dtype=np.float64)
    a=np.linalg.eigvalsh(x@x.T);raw=float(a[-1]/a.sum()) if a.sum()>1e-24 else None
    z=x-x.mean(0,keepdims=True);b=np.linalg.eigvalsh(z@z.T);centered=float(b[-1]/b.sum()) if b.sum()>1e-20 else None
    return raw,centered
def geometry_metrics(d):
    ids=torch.cat(d['input_ids']).numpy();groups={int(t):np.flatnonzero(ids==t) for t in np.unique(ids)}
    groups={t:ix for t,ix in groups.items() if len(ix)>=2}
    rng=np.random.default_rng(w.SEED+9);pairs=np.array([rng.choice(len(ids),2,replace=False) for _ in range(1000)])
    sample=rng.choice(len(ids),min(1000,len(ids)),replace=False)
    rows=[]
    for layer in range(13):
        x=torch.cat([h[layer] for h in d['features']]).numpy().astype(np.float64)
        norms=np.linalg.norm(x,axis=1,keepdims=True);u=x/norms
        ani=float(np.mean(np.sum(u[pairs[:,0]]*u[pairs[:,1]],axis=1)))
        selfsim=[];raw=[];centered=[];per_word=[]
        for t,ix in groups.items():
            # Algebraically sums all ordered off-diagonal cosine pairs.
            n=len(ix);v=u[ix];sim=float(((v.sum(0)**2).sum()-n)/(n*(n-1)))
            mr,mc=ratios(x[ix]);selfsim.append(sim);raw.append(mr)
            if mc is not None:centered.append(mc)
            per_word.append(dict(token_id=t,occurrences=n,self_similarity=sim,raw_energy_ratio=mr,centered_pca_ratio=mc))
        intra=[]
        for h in d['features']:
            a=h[layer].numpy().astype(np.float64);c=a.mean(0);intra.append(float(np.mean((a@c)/(np.linalg.norm(a,axis=1)*np.linalg.norm(c)))))
        br,bc=ratios(x[sample])
        rows.append(dict(layer=layer,anisotropy=ani,self_similarity=float(np.mean(selfsim)),intra_pair_similarity=float(np.mean(intra)),adjusted_self=float(np.mean(selfsim))-ani,adjusted_intra=float(np.mean(intra))-ani,raw_energy_mev=float(np.mean(raw)),centered_pca_mev=float(np.mean(centered)) if centered else None,raw_baseline=br,centered_baseline=bc,adjusted_raw_mev=float(np.mean(raw))-br,adjusted_centered_mev=float(np.mean(centered))-bc if centered else None,defined_centered_word_types=len(centered),per_word=per_word))
        print('GEOMETRY',layer,ani,rows[-1]['adjusted_self'],flush=True)
    return dict(occurrences=len(ids),word_types=len(groups),random_pairs=pairs.tolist(),baseline_indices=sample.tolist(),layers=rows)
def geometry():
    results={}
    for name,flag in [('pretrained',False),('nli',True)]:
        d=encode_geometry(flag);results[name]=geometry_metrics(d);del d;gc.collect()
        w.dump('geometry-results.json',results)
    return results
def tree_targets(heads):
    n=len(heads);anc=[]
    for i in range(n):
        p=[i]
        while heads[p[-1]]!=-1:p.append(heads[p[-1]])
        anc.append(p)
    depth=np.array([len(p)-1 for p in anc],dtype=np.float32)
    dist=np.zeros((n,n),dtype=np.float32)
    for i in range(n):
        for j in range(n):
            dist[i,j]=min(a+anc[j].index(node) for a,node in enumerate(anc[i]) if node in anc[j])
    return dist,depth
def mst(matrix,keep=None):
    n=len(matrix);keep=list(range(n)) if keep is None else list(keep)
    parent=list(range(n))
    def find(i):
        while parent[i]!=i:i=parent[i]
        return i
    edges=[]
    for _,i,j in sorted((float(matrix[i,j]),i,j) for i in keep for j in keep if i<j):
        a,b=find(i),find(j)
        if a!=b:parent[a]=b;edges.append([i,j])
    return edges
def encode_ctb():
    tok=w.tokenizer();model=bert();rows=w.load('dataset.json')['ctb'];results={}
    with torch.no_grad():
        for split,examples in rows.items():
            pack=[]
            for r in examples:
                pieces=['[CLS]'];mapping=[]
                for word in r['words']:
                    wp=tok.wordpiece_tokenizer.tokenize(word)
                    mapping.append(list(range(len(pieces),len(pieces)+len(wp))));pieces+=wp
                pieces+=['[SEP]'];ids=tok.convert_tokens_to_ids(pieces)
                o=model(input_ids=torch.tensor([ids]),attention_mask=torch.ones(1,len(ids),dtype=torch.long),token_type_ids=torch.zeros(1,len(ids),dtype=torch.long),output_hidden_states=True)
                features=torch.stack([torch.stack([h[0,ix].mean(0) for ix in mapping]) for h in o.hidden_states])
                d,depth=tree_targets(r['heads'])
                pack.append(dict(**r,input_ids=torch.tensor(ids),wordpiece_to_word=mapping,features=features,distances=torch.tensor(d),depth=torch.tensor(depth)))
            results[split]=pack;print('CTB',split,len(pack),flush=True)
    torch.save(results,w.OUT/'ctb-features.pt');del model;gc.collect();return results
def probe_values(h,B,kind):
    z=h@B
    if kind=='distance':return ((z[:,None,:]-z[None,:,:])**2).sum(-1)
    squared=(z*z).sum(-1)
    return torch.sqrt(squared+1e-12) if kind=='depth-norm' else squared
def probe_loss(pred,r,kind):
    if kind=='distance':return (pred-r['distances']).abs().mean()
    if kind=='rank':
        i,j=torch.triu_indices(len(pred),len(pred),1);sign=torch.sign(r['depth'][i]-r['depth'][j])
        # Equal depths contribute a constant 1, exactly as in the slide.
        return F.relu(1-sign*(pred[i]-pred[j])).mean()
    return (pred-r['depth']).abs().mean()
def probe_eval(examples,B,layer,kind,save_name=None):
    records=[];losses=[];lengths=collections.defaultdict(list);tp=total=tp_pu=total_pu=roots=roots_pu=0
    with torch.no_grad():
        for r in examples:
            p=probe_values(r['features'][layer],B,kind);losses.append(float(probe_loss(p,r,kind)));a=p.numpy()
            keep=[i for i,t in enumerate(r['pos']) if t!='PU']
            if kind=='distance':
                gold=r['distances'].numpy();ge=mst(gold);pe=mst(a)
                gep=mst(gold,keep);pep=mst(a,keep)
                tp+=len(set(map(tuple,ge))&set(map(tuple,pe)));total+=len(ge)
                tp_pu+=len(set(map(tuple,gep))&set(map(tuple,pep)));total_pu+=len(gep)
                cors=[float(spearmanr(x,y).statistic) for x,y in zip(a,gold)]
                lengths[len(a)].extend(cors)
                record=dict(index=r['index'],prediction=a.tolist(),gold_edges=ge,predicted_edges=pe,gold_edges_no_pu=gep,predicted_edges_no_pu=pep)
            else:
                gold=r['depth'].numpy();true=int(np.argmin(gold));guess=int(a.argmin());guess_pu=min(keep,key=lambda i:a[i])
                roots+=guess==true;roots_pu+=guess_pu==true;lengths[len(a)].append(float(spearmanr(a,gold).statistic))
                record=dict(index=r['index'],prediction=a.tolist(),root=guess,root_no_pu=guess_pu,gold_root=true)
            records.append(record)
    length_means={str(k):float(np.mean(v)) for k,v in lengths.items()}
    result=dict(loss=float(np.mean(losses)),spearman_length_macro=float(np.mean(list(length_means.values()))),by_length=length_means)
    if kind=='distance':result.update(uuas_original=tp/total,correct=tp,edges=total,uuas_no_pu=tp_pu/total_pu,correct_no_pu=tp_pu,edges_no_pu=total_pu)
    else:result.update(root_accuracy_original=roots/len(examples),roots=roots,total=len(examples),root_accuracy_no_pu=roots_pu/len(examples),roots_no_pu=roots_pu)
    if save_name:w.dump(save_name,records)
    return result
def train_probes():
    data=encode_ctb();all_results={};saved={};started=time.time();rank=16
    # Identical initialization per layer and task makes the comparison explicit.
    torch.manual_seed(w.SEED+5);initial=torch.empty(768,rank).uniform_(-.05,.05);torch.save(initial,w.OUT/'probe-initial.pt')
    rng=np.random.default_rng(w.SEED+6);orders=[rng.permutation(len(data['train'])).tolist() for _ in range(w.PROBE_EPOCHS)];w.dump('probe-orders.json',orders)
    for kind in ['distance','depth','rank','depth-norm']:
        all_results[kind]=[]
        for layer in range(13):
            B=torch.nn.Parameter(initial.clone());opt=torch.optim.Adam([B],lr=.001)
            history=[];best=math.inf;best_epoch=-1;bestB=None
            for epoch,order in enumerate(orders,1):
                batch_losses=[]
                for s in range(0,len(order),8):
                    opt.zero_grad(set_to_none=True);selected=[data['train'][i] for i in order[s:s+8]]
                    loss=torch.stack([probe_loss(probe_values(r['features'][layer],B,kind),r,kind) for r in selected]).mean();loss.backward();opt.step();batch_losses.append(float(loss))
                with torch.no_grad():devloss=float(torch.stack([probe_loss(probe_values(r['features'][layer],B,kind),r,kind) for r in data['dev']]).mean())
                history.append(dict(epoch=epoch,train_loss=float(np.mean(batch_losses)),dev_loss=devloss))
                if devloss<best:best=devloss;best_epoch=epoch;bestB=B.detach().clone()
            saved[kind+'-'+str(layer)]=bestB
            row=dict(layer=layer,selected_epoch=best_epoch,history=history,parameters=768*rank)
            for split in ['dev','test']:row[split]=probe_eval(data[split],bestB,layer,kind,f'probe-{kind}-l{layer}-{split}.json')
            all_results[kind].append(row);print('PROBE',kind,layer,row['test'],flush=True)
            w.dump('probe-results.json',all_results);torch.save(saved,w.OUT/'probe-weights.pt')
    bestlayer=max(range(13),key=lambda i:all_results['distance'][i]['dev']['uuas_no_pu'])
    all_results['selection']=dict(distance_layer_by_dev_uuas_no_pu=bestlayer,rank=rank,epochs=w.PROBE_EPOCHS,elapsed=time.time()-started,original_script_layers='0..11 stock hidden_states; layer 12 added here',layer0='stock embedding output including position, segment and LayerNorm')
    return w.dump('probe-results.json',all_results)
