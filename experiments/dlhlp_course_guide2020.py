"""Same recordings, two learning targets: spoken digit and known-speaker classification."""
from pathlib import Path
import json,time,wave,copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"experiments/data/fsdd/recordings"
OUT=ROOT/"experiments/output/dlhlp-course-guide-2020"
SEED=20261114;UPDATES=600;BATCH=64;LR=.0015
KNOWN=["george","jackson","lucas","nicolas"]
UNSEEN=["theo","yweweler"]
def dump(name,value):
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def load(name):return json.loads((OUT/name).read_text(encoding="utf-8"))

def read_wave(path):
    with wave.open(str(path),"rb")as w:
        assert(w.getnchannels(),w.getsampwidth(),w.getframerate())==(1,2,8000),str(path)
        x=np.frombuffer(w.readframes(w.getnframes()),dtype="<i2").astype(np.float64)/32768.
    return x

def filterbank():
    frequencies=np.linspace(0,4000,129)
    mel=np.linspace(0,2595*np.log10(1+4000/700),34)
    knots=700*(10**(mel/2595)-1)
    bank=[]
    for i in range(32):
        a,b,c=knots[i:i+3]
        row=np.maximum(0,np.minimum((frequencies-a)/(b-a),(c-frequencies)/(c-b)))
        bank.append(row/row.sum())
    return np.array(bank,dtype=np.float64)

def feature(x,bank=None):
    bank=filterbank()if bank is None else bank
    peak=np.max(np.abs(x))
    if peak>0:x=x/peak
    padded=np.pad(x,(128,128),mode="reflect")
    windows=np.lib.stride_tricks.sliding_window_view(padded,256)[::64]*np.hanning(256)
    power=np.abs(np.fft.rfft(windows,axis=-1))**2
    spec=np.log1p(bank@power.T)
    grid=np.linspace(0,spec.shape[1]-1,64)
    result=np.stack([np.interp(grid,np.arange(spec.shape[1]),row)for row in spec])
    return result.astype(np.float32)

def prepare():
    started=time.monotonic();OUT.mkdir(parents=True,exist_ok=True);rows=[]
    for p in DATA.glob("*.wav"):
        digit,speaker,repeat=p.stem.split("_")
        assert speaker in KNOWN+UNSEEN,speaker
        repeat=int(repeat)
        split="unseen_test"if speaker in UNSEEN else("known_test"if repeat<5 else"dev"if repeat<10 else"train")
        rows.append(dict(path=p.relative_to(ROOT).as_posix(),file=p.name,digit=int(digit),speaker=speaker,speaker_index=KNOWN.index(speaker)if speaker in KNOWN else-1,repeat=repeat,split=split))
    rows.sort(key=lambda r:(r["speaker"],r["digit"],r["repeat"]))
    assert len(rows)==3000
    bank=filterbank();features=[]
    for i,row in enumerate(rows):
        x=read_wave(ROOT/row["path"]);row.update(samples=len(x),duration=len(x)/8000,peak=float(abs(x).max()),rms=float(np.sqrt(np.mean(x*x))))
        features.append(feature(x,bank))
    raw=np.stack(features);train=np.array([i for i,r in enumerate(rows)if r["split"]=="train"])
    mean=raw[train].mean(axis=(0,2),keepdims=True);std=raw[train].std(axis=(0,2),keepdims=True)
    assert np.all(std>0)
    normalized=(raw-mean)/std
    test=np.array([i for i,r in enumerate(rows)if r["split"]in["known_test","unseen_test"]])
    noisy=[]
    for i in test:
        x=read_wave(ROOT/rows[i]["path"]);rng=np.random.default_rng(SEED+10000+int(i));noise=rng.normal(size=len(x))
        noise*=np.sqrt(np.mean(x*x)/(10*np.mean(noise*noise)))
        noisy.append(feature(x+noise,bank))
    noisy=(np.stack(noisy)-mean)/std
    digit=np.array([r["digit"]for r in rows]);speaker=np.array([r["speaker_index"]for r in rows])
    plan=np.random.default_rng(SEED).choice(train,size=(UPDATES,BATCH),replace=True)
    np.savez_compressed(OUT/"features.npz",raw=raw,normalized=normalized,mean=mean,std=std,mel_bank=bank,digit=digit,speaker=speaker,noisy_test=noisy,noisy_indices=test)
    np.save(OUT/"training-batches.npy",plan)
    stats={s:dict(recordings=sum(r["split"]==s for r in rows),speakers=sorted({r["speaker"]for r in rows if r["split"]==s}),digit_counts=[sum(r["split"]==s and r["digit"]==k for r in rows)for k in range(10)])for s in["train","dev","known_test","unseen_test"]}
    dump("dataset.json",dict(rows=rows,statistics=stats,known_speakers=KNOWN,unseen_speakers=UNSEEN,duration_seconds=dict(min=min(r["duration"]for r in rows),max=max(r["duration"]for r in rows),median=float(np.median([r["duration"]for r in rows]))),source="FSDD, 6 speakers / 3000 English digit recordings, CC BY-SA 4.0",split_rule="Known speakers: repeat0-4 test,5-9 dev,10-49 train. Entire theo/yweweler excluded from training and development."))
    print("DATA_READY",json.dumps(dict(statistics=stats,seconds=round(time.monotonic()-started,2))),flush=True)
    return stats

class TwoTargets(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(1,12,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(12,24,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(24,32,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d((2,2)),nn.Flatten())
        self.digit=nn.Linear(128,10);self.speaker=nn.Linear(128,4)
    def forward(self,x):
        h=self.encoder(x)
        return self.digit(h),self.speaker(h),h

def metrics(logits,labels,classes):
    use=labels>=0;pred=logits.argmax(1)
    counts=np.zeros((classes,classes),dtype=np.int64)
    for t,p in zip(labels[use],pred[use]):counts[t,p]+=1
    if use.any():
        z=logits[use].astype(np.float64);z-=z.max(1,keepdims=True);logp=z-np.log(np.exp(z).sum(1,keepdims=True))
        loss=float(-logp[np.arange(len(z)),labels[use]].mean())
    else:loss=None
    z=logits.astype(np.float64);z-=z.max(1,keepdims=True);p=np.exp(z);p/=p.sum(1,keepdims=True)
    return dict(correct=int((pred[use]==labels[use]).sum()),scored=int(use.sum()),accuracy=float((pred[use]==labels[use]).mean())if use.any()else None,loss=loss,confusion=counts.tolist(),mean_max_probability=float(p.max(1).mean()),predicted_counts=np.bincount(pred,minlength=classes).tolist())

def evaluate(model,x,digit,speaker,indices,stem=None):
    model.eval();ld=[];ls=[];emb=[]
    with torch.no_grad():
        for start in range(0,len(indices),128):
            ids=indices[start:start+128];a,b,h=model(x[ids]);ld.append(a.numpy());ls.append(b.numpy());emb.append(h.numpy())
    a=np.concatenate(ld);b=np.concatenate(ls);h=np.concatenate(emb)
    result=dict(digit=metrics(a,digit[indices],10),speaker=metrics(b,speaker[indices],4),recordings=len(indices))
    if stem:
        np.savez_compressed(OUT/(stem+".npz"),indices=indices,digit_logits=a,speaker_logits=b,embeddings=h)
        dump(stem+".json",result)
    return result

def train_route(target,x,digit,speaker,split_ids,initial,plan):
    model=TwoTargets();model.load_state_dict(initial);optimizer=torch.optim.Adam(model.parameters(),lr=LR)
    labels=torch.from_numpy(digit if target=="digit"else speaker);history=[];best_key=(-1,float("-inf"));best_step=None
    started=time.monotonic()
    for step,indices in enumerate(plan,1):
        model.train();optimizer.zero_grad();a,b,h=model(x[indices]);logits=a if target=="digit"else b
        loss=F.cross_entropy(logits,labels[indices]);loss.backward();optimizer.step()
        if step==1 or step%60==0:
            dev=evaluate(model,x,digit,speaker,split_ids["dev"])
            item=dict(step=step,train_batch_loss=float(loss.detach()),dev=dev);history.append(item)
            score=dev[target];key=(score["correct"],-score["loss"])
            if key>best_key:
                best_key=key;best_step=step;torch.save(model.state_dict(),OUT/(target+"-best.pt"))
            print("TRAIN",target,json.dumps(dict(step=step,loss=item["train_batch_loss"],dev_correct=score["correct"],dev_total=score["scored"])),flush=True)
    torch.save(model.state_dict(),OUT/(target+"-final.pt"));model.load_state_dict(torch.load(OUT/(target+"-best.pt"),weights_only=True))
    evaluations={s:evaluate(model,x,digit,speaker,ids,target+"-best-"+s)for s,ids in split_ids.items()}
    result=dict(target=target,updates=UPDATES,best_step=best_step,seconds=round(time.monotonic()-started,3),metrics=evaluations)
    dump(target+"-history.json",history);dump(target+"-results.json",result)
    return model,result

def embedding_neighbors(stem,rows):
    a=np.load(OUT/(stem+".npz"));h=a["embeddings"].astype(np.float64);h/=np.linalg.norm(h,axis=1,keepdims=True)
    scores=h@h.T;np.fill_diagonal(scores,-np.inf);nearest=scores.argmax(1);indices=a["indices"]
    result=[]
    for i,j in enumerate(nearest):
        r=rows[int(indices[i])];n=rows[int(indices[j])]
        result.append(dict(query=r["file"],nearest=n["file"],cosine=float(scores[i,j]),same_digit=r["digit"]==n["digit"],same_speaker=r["speaker"]==n["speaker"]))
    return dict(queries=len(result),same_digit=sum(r["same_digit"]for r in result),same_speaker=sum(r["same_speaker"]for r in result),records=result)

def run():
    torch.set_num_threads(2);torch.manual_seed(SEED);started=time.monotonic()
    prepare();data=load("dataset.json");rows=data["rows"];a=np.load(OUT/"features.npz")
    x=torch.from_numpy(a["normalized"][:,None]);digit=a["digit"];speaker=a["speaker"];plan=np.load(OUT/"training-batches.npy")
    splits={s:np.array([i for i,r in enumerate(rows)if r["split"]==s])for s in["train","dev","known_test","unseen_test"]}
    model=TwoTargets();initial=copy.deepcopy(model.state_dict());torch.save(initial,OUT/"common-initial.pt")
    config=dict(seed=SEED,updates_per_route=UPDATES,batch_size=BATCH,learning_rate=LR,optimizer="Adam",threads=2,parameter_count=sum(p.numel()for p in model.parameters()),known_speakers=KNOWN,unseen_speakers=UNSEEN,feature=dict(sample_rate=8000,n_fft=256,hop_length=64,window="numpy.hanning(256)",center_padding=128,padding_mode="reflect",mel_filters=32,mel_scale="HTK; triangular filters normalized by row sum",power="squared RFFT magnitude",log="log1p",time_frames=64,time_resize="linear interpolation of each frequency channel across the full utterance",waveform_normalization="per-recording peak amplitude",standardization="per-mel mean/std from only 1600 training recordings"),noise_probe=dict(snr_db=10,construction="Gaussian samples independently seeded by global recording index, normalized to exact10dB energy SNR before feature extraction"),selection="dev correct count; then lower dev CE; test sets used after selection",source_license="CC BY-SA 4.0",source_url="https://github.com/Jakobovski/free-spoken-digit-dataset")
    dump("config.json",config)
    init={s:evaluate(model,x,digit,speaker,ids,"initial-"+s)for s,ids in splits.items()}
    all_results={};neighbors={"initial":embedding_neighbors("initial-known_test",rows)}
    noisy=torch.from_numpy(a["noisy_test"][:,None]);noise_indices=a["noisy_indices"];nd=digit[noise_indices];ns=speaker[noise_indices]
    for target in["digit","speaker"]:
        trained,result=train_route(target,x,digit,speaker,splits,initial,plan)
        noise={}
        for split in["known_test","unseen_test"]:
            local=np.array([j for j,i in enumerate(noise_indices)if rows[int(i)]["split"]==split])
            noise[split]=evaluate(trained,noisy,nd,ns,local,target+"-noise10-"+split)
        result["noise10"]=noise;all_results[target]=result
        neighbors[target]=embedding_neighbors(target+"-best-known_test",rows)
    dump("embedding-neighbors.json",neighbors)
    for target in["digit","speaker"]:
        for split in["known_test","unseen_test"]:
            aa=np.load(OUT/(target+"-best-"+split+".npz"));ids=aa["indices"];dp=aa["digit_logits"].argmax(1);sp=aa["speaker_logits"].argmax(1)
            predictions=[dict(**rows[int(i)],digit_prediction=int(p),speaker_prediction=KNOWN[int(q)],digit_correct=int(p)==rows[int(i)]["digit"],speaker_correct=(KNOWN[int(q)]==rows[int(i)]["speaker"])if rows[int(i)]["speaker_index"]>=0 else None)for i,p,q in zip(ids,dp,sp)]
            dump(target+"-"+split+"-predictions.json",predictions)
    result=dict(config=config,dataset=data["statistics"],initial=init,routes=all_results,neighbors={k:{a:b for a,b in v.items()if a!="records"}for k,v in neighbors.items()},seconds=round(time.monotonic()-started,3))
    dump("results.json",result)
    print("EXPERIMENT_COMPLETE",json.dumps(result,ensure_ascii=False),flush=True)
    return result
if __name__=="__main__":run()
