"""Prepare the official 2017 Listen and Translate subset used in the lesson."""
from pathlib import Path
import argparse, collections, csv, json, pickle
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
SEED=20171201
def write_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def mean_pool(x,stride=4):
    return np.stack([x[i:i+stride].mean(0) for i in range(0,len(x),stride)]).astype(np.float32)
def pack(arrays,path):
    lengths=np.asarray([len(x) for x in arrays],dtype=np.int32)
    offsets=np.r_[0,np.cumsum(lengths)].astype(np.int64)
    np.savez_compressed(path,features=np.concatenate(arrays),offsets=offsets,lengths=lengths)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-dir',type=Path,default=ROOT/'sources/data/ml2017-fall-final-asr-translation/official/data')
    args=ap.parse_args();base=args.data_dir;OUT.mkdir(parents=True,exist_ok=True)
    captions=[line.split() for line in (base/'train.caption').read_text(encoding='utf-8').splitlines()]
    groups={}
    for i,c in enumerate(captions):
        if 3<=len(c)<=10:groups.setdefault(' '.join(c),[]).append(i)
    rng=np.random.default_rng(SEED)
    keys=list(groups);rng.shuffle(keys);chosen=keys[:5120]
    originals=[int(rng.choice(groups[k])) for k in chosen]
    split_names=['train']*4096+['validation']*512+['test']*512
    rows=[{'id':i,'official_train_index':originals[i],'split':split_names[i],'tokens':captions[originals[i]],'text':''.join(captions[originals[i]])} for i in range(5120)]
    vocabulary=['<PAD>','<BOS>','<EOS>','<UNK>']+sorted({c for r in rows[:4096] for c in r['tokens']})
    stoi={c:i for i,c in enumerate(vocabulary)}
    for r in rows:r['token_ids']=[stoi.get(c,3) for c in r['tokens']]
    split={n:[r['id'] for r in rows if r['split']==n] for n in ['train','validation','test']}
    split['train_probe']=sorted(rng.choice(split['train'],128,replace=False).tolist())
    candidates={}
    for name,ids in split.items():
        pool=split['train'] if name=='train_probe' else ids
        lengths=collections.defaultdict(list)
        for i in pool:lengths[len(rows[i]['tokens'])].append(i)
        gold=np.tile(np.arange(4),int(np.ceil(len(ids)/4)))[:len(ids)].copy();rng.shuffle(gold)
        examples=[]
        for pos,i in enumerate(ids):
            choices=[j for j in lengths[len(rows[i]['tokens'])] if j!=i]
            neg=rng.choice(choices,3,replace=False).tolist()
            c=neg[:];c.insert(int(gold[pos]),i)
            examples.append({'audio_id':i,'candidate_ids':c,'answer':int(gold[pos])})
        candidates[name]=examples
    # Both models see the identical audio-positive order.
    orders=np.stack([rng.choice(4096,32,replace=False) for _ in range(1200)]).astype(np.int32)
    by_len=collections.defaultdict(list)
    for r in rows[:4096]:by_len[len(r['tokens'])].append(r['id'])
    negatives=np.empty((1200,32,3),np.int32)
    for step,order in enumerate(orders):
        for b,i in enumerate(order):
            negatives[step,b]=rng.choice([j for j in by_len[len(rows[int(i)]['tokens'])] if j!=i],3,replace=False)
    np.savez_compressed(OUT/'batch_orders.npz',audio_ids=orders,negative_ids=negatives)
    print('Loading original training features',flush=True)
    with (base/'train.data').open('rb') as f:raw=pickle.load(f,encoding='latin1')
    assert len(raw)==len(captions)==45036
    arrays=[mean_pool(np.asarray(raw[i],dtype=np.float32)) for i in originals]
    raw_examples={f'raw_{i}':np.asarray(raw[i]) for i in range(12)}
    np.savez_compressed(OUT/'raw_examples.npz',**raw_examples)
    # Diagnostic only: input feature streams are already close to zero mean per utterance.
    diag=[]
    for i in range(12):
        a=np.asarray(raw[i],dtype=np.float64)
        c=a[:,:13];p=np.pad(c,((2,2),(0,0)),mode='edge')
        delta=sum(k*p[2+k:2+k+len(c)] for k in range(-2,3))/10
        dc=delta-delta.mean(0)
        coeff=np.convolve(np.arange(-2,3)/10,np.arange(-2,3)/10)
        p4=np.pad(c,((4,4),(0,0)),mode='edge')
        acc=sum(coeff[k+4]*p4[4+k:4+k+len(c)] for k in range(-4,5));ac=acc-acc.mean(0)
        diag.append({'official_index':i,'maxabs_channel_mean':float(abs(a.mean(0)).max()),'delta_after_cmn_maxabs':float(abs(dc-a[:,13:26]).max()),'acc_convolved_kernel_after_cmn_maxabs':float(abs(ac-a[:,26:]).max())})
    for i,r in enumerate(rows):r['raw_frames']=len(raw[originals[i]]);r['pooled_frames']=len(arrays[i])
    del raw
    train_flat=np.concatenate(arrays[:4096]).astype(np.float64)
    mean=train_flat.mean(0);std=train_flat.std(0)
    np.savez(OUT/'normalization.npz',mean=mean,std=std)
    pack(arrays,OUT/'data.npz');del train_flat,arrays
    print('Loading original test features',flush=True)
    with (base/'test.data').open('rb') as f:rawtest=pickle.load(f,encoding='latin1')
    official_options=list(csv.reader((base/'test.csv').open(encoding='utf-8',newline='')))
    assert len(rawtest)==len(official_options)==2000
    pack([mean_pool(np.asarray(x,dtype=np.float32)) for x in rawtest],OUT/'official-test-data.npz')
    official=[{'id':i+1,'raw_frames':len(rawtest[i]),'options':[s.split() for s in q],'token_ids':[[stoi.get(c,3) for c in s.split()] for s in q]} for i,q in enumerate(official_options)]
    write_json(OUT/'examples.json',rows);write_json(OUT/'vocabulary.json',vocabulary)
    write_json(OUT/'splits.json',split);write_json(OUT/'candidates.json',candidates);write_json(OUT/'official-test-options.json',official)
    stats={}
    for name,ids in split.items():
        allchars=[c for i in ids for c in rows[i]['tokens']]
        stats[name]={'rows':len(ids),'token_count':len(allchars),'unknown_tokens':sum(c not in stoi for c in allchars),'length_counts':dict(collections.Counter(len(rows[i]['tokens']) for i in ids)),'answer_counts':dict(collections.Counter(e['answer'] for e in candidates[name]))}
    stats['official_test']={'rows':2000,'same_length_options':sum(len({len(x) for x in r['options']})==1 for r in official),'unknown_token_occurrences':sum(t==3 for r in official for q in r['token_ids'] for t in q)}
    write_json(OUT/'data-summary.json',{'seed':SEED,'original_train_rows':len(captions),'eligible_caption_groups':len(groups),'selection':'3..10 characters; shuffle distinct captions, one uniformly selected audio per caption','selected':5120,'pool_stride':4,'stored_layout':'time x39','normalization':'mean and population standard deviation from pooled training frames only','vocabulary_size':len(vocabulary),'split_statistics':stats,'raw_feature_diagnostics':diag})
    print(json.dumps({'selected':len(rows),'vocabulary':len(vocabulary),'split_statistics':stats},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
