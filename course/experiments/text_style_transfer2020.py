"""Small, fully runnable unpaired translation lab for the 2020 lecture.
Synthetic vocabularies and grammar; sentence correspondences are only used in evaluation.
"""
from pathlib import Path
import argparse, copy, csv, itertools, json, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/output/text-style-transfer-2020'
SEED=20261114
torch.set_num_threads(2)
PAD,EOS,BOSA,BOSB,UNK=0,1,2,3,4

def save_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def normalize(x):
    x=x/np.linalg.norm(x,axis=1,keepdims=True)
    x=x-x.mean(0,keepdims=True)
    return x/np.linalg.norm(x,axis=1,keepdims=True)
def csls(x,z,k=5):
    sim=x@z.T
    a=np.partition(sim,-k,axis=1)[:,-k:].mean(1)
    b=np.partition(sim,-k,axis=0)[-k:,:].mean(0)
    return 2*sim-a[:,None]-b[None,:]
def structural_rows(x):
    u,s,_=np.linalg.svd(x,full_matrices=False)
    return normalize(np.sort((u*s)@u.T,axis=1))
def align(x,z,steps=12):
    first=csls(structural_rows(x),structural_rows(z))
    ab=first.argmax(1);ba=first.argmax(0);history=[]
    for iteration in range(steps):
        ii=np.r_[np.arange(len(x)),ba]
        jj=np.r_[ab,np.arange(len(z))]
        u,_,vt=np.linalg.svd(x[ii].T@z[jj],full_matrices=False)
        w=u@vt
        scores=csls(x@w,z)
        ab=scores.argmax(1);ba=scores.argmax(0)
        history.append({'iteration':iteration+1,'mean_score':float(scores[np.arange(len(x)),ab].mean()),'ab':ab.tolist()})
    return w,ab,history,first
def geometry():
    rng=np.random.default_rng(SEED)
    n,d=128,16
    raw=rng.normal(size=(n,d))*np.linspace(.4,2.0,d)
    raw[:32,:3]+=np.array([2.5,-1,1])
    raw[32:80,3:6]+=np.array([-2,1.6,.5])
    rotation=np.linalg.qr(rng.normal(size=(d,d)))[0]
    permutation=rng.permutation(n);gold=np.argsort(permutation)
    noise=rng.normal(size=(n,d))
    x=normalize(raw)
    records=[];saved={}
    for level in [.0,.04,.15,.45]:
        z=normalize((raw@rotation)[permutation]+level*noise)
        w,ab,hist,first=align(x,z)
        init=first.argmax(1)
        rec={'noise':level,'initial_correct':int((init==gold).sum()),'final_correct':int((ab==gold).sum()),'n':n,
             'history':[dict(iteration=h['iteration'],mean_score=h['mean_score'],correct=int((np.array(h['ab'])==gold).sum())) for h in hist]}
        records.append(rec)
        saved['z_'+str(level)]=z;saved['w_'+str(level)]=w;saved['ab_'+str(level)]=ab
        if level==.04: zmain=z;wmain=w;abmain=ab
    np.savez(OUT/'geometry.npz',x=x,raw=raw,rotation=rotation,permutation=permutation,gold=gold,noise=noise,**saved)
    save_json(OUT/'geometry.json',{'seed':SEED,'n':n,'dimensions':d,'method':'sorted rows of matrix square root, CSLS k=5, bidirectional Procrustes; 12 fixed iterations','conditions':records})
    return x,zmain,wmain,gold,abmain

def dataset(x,z,w,gold,ab):
    a=['ada','ben','cleo','dina','eli','faye','rice','soup','bread','beans','corn','fruit','cooks','buys','shares','tastes','often','today','quietly']
    b=['mipa','noru','savi','teka','vomu','zeli','banu','cori','dafu','feki','galo','huni','jaro','kebi','lomu','pesi','raku','senu','tovi']
    # B surface forms are in a shuffled order. Their vector rows follow that order.
    rng=np.random.default_rng(SEED+1)
    order=rng.permutation(19);b_for_concept=np.argsort(order)
    vocab=['<pad>','<eos>','<a>','<b>','<unk>']+a+b
    emb=rng.normal(0,.05,(len(vocab),16))
    emb[5:24]=x[:19]*2
    emb[24:43]=z[gold[order]]@w.T*2
    restricted=csls(x[:19]@w,z[gold[order]])
    a2b=restricted.argmax(1)+24
    b2a=restricted.argmax(0)+5
    examples=[]
    for person,food,verb,adverb in itertools.product(range(6),range(6,12),range(12,16),range(16,19)):
        concepts=[person,adverb,verb,food]
        aid=[5+i for i in concepts]+[EOS]
        bconcepts=[food,person,adverb,verb]
        bid=[24+int(b_for_concept[i]) for i in bconcepts]+[EOS]
        examples.append({'concepts':concepts,'a':aid,'b':bid})
    orderex=rng.permutation(len(examples))
    # 432 meanings: 144 seen only in A, 144 seen only in B, 144 held out entirely.
    split={'a_train':orderex[:144].tolist(),'b_train':orderex[144:288].tolist(),'test':orderex[288:].tolist()}
    data={'seed':SEED+1,'vocab':vocab,'examples':examples,'split':split,'b_surface_concept_order':order.tolist(),
          'a2b':a2b.tolist(),'b2a':b2a.tolist(),'description':'Synthetic language A: person adverb verb food; B: food person adverb verb. No paired training sentences.'}
    save_json(OUT/'dataset.json',data);np.save(OUT/'initial_embeddings.npy',emb)
    return data,emb

class Translator(nn.Module):
    def __init__(self,emb):
        super().__init__()
        self.embedding=nn.Embedding.from_pretrained(torch.tensor(emb,dtype=torch.float32),freeze=False,padding_idx=PAD)
        self.encoder=nn.GRU(16,32,batch_first=True,bidirectional=True)
        self.decoder=nn.GRUCell(80,64)
        self.initial=nn.Linear(64,64)
        self.output=nn.Linear(128,len(emb))
    def encode(self,src):
        valid=src.ne(PAD)
        enc,_=self.encoder(self.embedding(src))
        mean=(enc*valid.unsqueeze(-1)).sum(1)/valid.sum(1,keepdim=True)
        return enc,valid,torch.tanh(self.initial(mean))
    def forward(self,src,lang,target=None,steps=6):
        enc,valid,h=self.encode(src)
        previous=torch.full((len(src),),BOSA if lang==0 else BOSB,dtype=torch.long)
        logits=[];pred=[];att=[]
        allowed=torch.zeros(self.output.out_features,dtype=torch.bool)
        allowed[EOS]=True;allowed[5:24 if lang==0 else 5]=True
        if lang==1:allowed[24:43]=True
        for t in range(target.shape[1] if target is not None else steps):
            weights=(enc@h.unsqueeze(-1)).squeeze(-1)/8
            weights=weights.masked_fill(~valid,-1e9).softmax(-1)
            context=(weights.unsqueeze(-1)*enc).sum(1)
            h=self.decoder(torch.cat([self.embedding(previous),context],-1),h)
            logit=self.output(torch.cat([h,context],-1)).masked_fill(~allowed,-1e9)
            chosen=logit.argmax(-1)
            logits.append(logit);pred.append(chosen);att.append(weights)
            previous=target[:,t] if target is not None else chosen
        return torch.stack(logits,1),torch.stack(pred,1),torch.stack(att,1)
def pad(rows):
    m=max(map(len,rows));out=torch.zeros(len(rows),m,dtype=torch.long)
    for i,row in enumerate(rows):out[i,:len(row)]=torch.tensor(row)
    return out
def clean(row):
    out=[]
    for i in row:
        i=int(i)
        if i==EOS:break
        if i!=PAD:out.append(i)
    return out
def corrupt(rows,rng):
    result=[]
    for row in rows:
        words=clean(row)
        keep=[t for t in words if rng.random()>.1]
        if not keep:keep=[words[int(rng.integers(len(words)))]]
        scores=np.arange(len(keep))+rng.uniform(0,3,len(keep))
        result.append([keep[i] for i in np.argsort(scores)]+[EOS])
    return result
def lexical(rows,lang,data):
    lookup=data['a2b'] if lang==0 else data['b2a'];offset=5 if lang==0 else 24
    return [[lookup[i-offset] for i in clean(row)]+[EOS] for row in rows]
def batch_rows(data,lang,indices):
    key='a' if lang==0 else 'b'
    return [data['examples'][i][key] for i in indices]
def evaluate(model,data,label):
    model.eval();records=[];metrics={}
    with torch.no_grad():
        for src_lang in [0,1]:
            src=batch_rows(data,src_lang,data['split']['test'])
            ref=batch_rows(data,1-src_lang,data['split']['test'])
            pred=model(pad(src),1-src_lang,steps=6)[1].tolist()
            correct=content=token=total=0
            for meaning,s,r,p in zip(data['split']['test'],src,ref,pred):
                rc,pc=clean(r),clean(p)
                exact=pc==rc;bag=sorted(pc)==sorted(rc)
                correct+=exact;content+=bag;token+=sum(a==b for a,b in zip(pc,rc));total+=len(rc)
                records.append({'stage':label,'direction':'A-to-B' if src_lang==0 else 'B-to-A','meaning':meaning,
                    'source':' '.join(data['vocab'][i] for i in clean(s)),
                    'reference':' '.join(data['vocab'][i] for i in rc),
                    'prediction':' '.join(data['vocab'][i] for i in pc),
                    'sequence_correct':int(exact),'content_bag_correct':int(bag)})
            metrics['A-to-B' if src_lang==0 else 'B-to-A']={'correct':correct,'content_correct':content,'n':len(src),'token_correct':token,'token_total':total}
    model.train()
    return metrics,records

def train():
    OUT.mkdir(parents=True,exist_ok=True);torch.manual_seed(SEED)
    started=time.time();x,z,w,gold,ab=geometry();data,emb=dataset(x,z,w,gold,ab)
    model=Translator(emb);params=sum(p.numel() for p in model.parameters())
    save_json(OUT/'config.json',{'seed':SEED,'parameters':params,'encoder':'1-layer bidirectional GRU, 32 units per direction','decoder':'GRUCell 64, dot-product attention','embedding_dim':16,'batch_size':32,'learning_rate':.003,'shared_pretraining_updates':800,'branch_updates':1200,'backtranslation_rounds':3,'updates_per_round':400,'total_updates':3200,'paired_sentence_training':0,'threads':2,'initialization':'Learned synthetic cross-vocabulary orthogonal map; no paired sentences or semantic labels in losses.'})
    torch.save(model.state_dict(),OUT/'initial-model.pt')
    log=[];allpred=[];metrics={}
    # Lexical baseline does not use the network.
    def eval_stage(m,name):
        mt,pred=evaluate(m,data,name);metrics[name]=mt;allpred.extend(pred)
        print(json.dumps({'stage':name,'metrics':mt}),flush=True)
    # Evaluate lexical separately because no model has an eval() method.
    for src_lang in [0,1]:
        src=batch_rows(data,src_lang,data['split']['test']);ref=batch_rows(data,1-src_lang,data['split']['test']);pred=lexical(src,src_lang,data)
        direction='A-to-B' if src_lang==0 else 'B-to-A'
        metrics.setdefault('word-by-word',{})[direction]={'correct':sum(clean(p)==clean(r) for p,r in zip(pred,ref)),'content_correct':sum(sorted(clean(p))==sorted(clean(r)) for p,r in zip(pred,ref)),'n':144,'token_correct':sum(sum(a==b for a,b in zip(clean(p),clean(r))) for p,r in zip(pred,ref)),'token_total':576}
        for idx,s,r,p in zip(data['split']['test'],src,ref,pred):allpred.append({'stage':'word-by-word','direction':direction,'meaning':idx,'source':' '.join(data['vocab'][i] for i in clean(s)),'reference':' '.join(data['vocab'][i] for i in clean(r)),'prediction':' '.join(data['vocab'][i] for i in clean(p)),'sequence_correct':int(clean(p)==clean(r)),'content_bag_correct':int(sorted(clean(p))==sorted(clean(r)))})
    eval_stage(model,'initial')
    rng=np.random.default_rng(SEED+2);optim=torch.optim.Adam(model.parameters(),lr=.003)
    for step in range(800):
        lang=step%2;pool=data['split']['a_train' if lang==0 else 'b_train']
        ids=rng.choice(pool,32);target=batch_rows(data,lang,ids)
        inp=corrupt(target,rng)
        logits,_,_=model(pad(inp),lang,pad(target))
        loss=F.cross_entropy(logits.flatten(0,1),pad(target).flatten(),ignore_index=PAD)
        optim.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3);optim.step()
        if step%50==0:log.append({'branch':'shared-dae','step':step+1,'loss':float(loss.detach())})
    torch.save(model.state_dict(),OUT/'shared-dae-model.pt');eval_stage(model,'shared-dae-800')
    shared=copy.deepcopy(model.state_dict())
    for branch in ['dae-control','backtranslation']:
        model.load_state_dict(shared);optim=torch.optim.Adam(model.parameters(),lr=.003);rng=np.random.default_rng(SEED+3)
        for rd in range(3):
            pseudo={}
            if branch=='backtranslation':
                model.eval()
                for lang in [0,1]:
                    target=batch_rows(data,lang,data['split']['a_train' if lang==0 else 'b_train'])
                    if rd==0:pseudo[lang]=lexical(target,lang,data)
                    else:
                        with torch.no_grad():pseudo[lang]=[clean(p)+[EOS] for p in model(pad(target),1-lang,steps=6)[1].tolist()]
                    save_json(OUT/f'pseudo-round-{rd+1}-lang-{lang}.json',{'source_language':lang,'target_mono_ids':data['split']['a_train' if lang==0 else 'b_train'],'pseudo_inputs':pseudo[lang]})
                model.train()
            for j in range(400):
                step=rd*400+j;lang=step%2
                pool=data['split']['a_train' if lang==0 else 'b_train']
                positions=rng.integers(0,len(pool),32);ids=[pool[k] for k in positions];target=batch_rows(data,lang,ids)
                if branch=='backtranslation' and j%4<2:inp=corrupt([pseudo[lang][k] for k in positions],rng);kind='bt'
                else:inp=corrupt(target,rng);kind='dae'
                logits,_,_=model(pad(inp),lang,pad(target))
                loss=F.cross_entropy(logits.flatten(0,1),pad(target).flatten(),ignore_index=PAD)
                optim.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),3);optim.step()
                if step%50==0:log.append({'branch':branch,'step':step+1,'loss_kind':kind,'loss':float(loss.detach())})
            name=f'{branch}-{(rd+1)*400}'
            torch.save(model.state_dict(),OUT/(name+'.pt'));eval_stage(model,name)
    # Final attention from actual saved backtranslation weights.
    model.eval()
    with torch.no_grad():
        source=batch_rows(data,0,data['split']['test'][:8])
        logits,pred,attention=model(pad(source),1,steps=6)
        np.savez(OUT/'attention.npz',source=pad(source).numpy(),predictions=pred.numpy(),attention=attention.numpy(),logits=logits.numpy())
    save_json(OUT/'results.json',{'metrics':metrics,'training_log':log,'seconds':time.time()-started,'parameters':params,'total_actual_updates':3200,'test_meanings':144})
    with (OUT/'predictions.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(allpred[0]));writer.writeheader();writer.writerows(allpred)
    print(json.dumps({'complete':True,'parameters':params,'seconds':time.time()-started,'metrics':metrics}),flush=True)
if __name__=='__main__':
    train()
