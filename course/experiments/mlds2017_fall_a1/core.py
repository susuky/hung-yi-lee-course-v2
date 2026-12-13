"""Real-speech companion for ADLxMLDS 2017 A1. See README for data protocol."""
from __future__ import annotations
from pathlib import Path
import csv, json, random
from collections import defaultdict, Counter
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

ROOT = Path(__file__).resolve().parent
IGNORE = -100

def read_maps(directory=ROOT / "maps"):
    directory = Path(directory)
    rows = [line.split() for line in (directory/"48phone_char.map").read_text().splitlines() if line.strip()]
    rows.sort(key=lambda row: int(row[1]))
    phones = [row[0] for row in rows]
    char = {row[0]: row[2] for row in rows}
    reduce = dict(line.split() for line in (directory/"48_39.map").read_text().splitlines() if line.strip())
    return phones, reduce, char

def clean_phones(phones, reduction):
    mapped = [reduction[p] for p in phones]
    collapsed = [p for i,p in enumerate(mapped) if i == 0 or p != mapped[i-1]]
    if collapsed and collapsed[0] == "sil": collapsed = collapsed[1:]
    if collapsed and collapsed[-1] == "sil": collapsed = collapsed[:-1]
    return collapsed

def mode_filter(phones, window=5):
    """Categorical majority, centered window; keep the center label on ties."""
    radius=window//2
    output=[]
    for i,current in enumerate(phones):
        counts=Counter(phones[max(0,i-radius):min(len(phones),i+radius+1)])
        largest=max(counts.values()); winners={p for p,c in counts.items() if c==largest}
        output.append(current if current in winners else next(p for p in counts if p in winners))
    return output

def levenshtein(reference, hypothesis, alignment=False):
    """Unit insertion/deletion/substitution costs; deterministic tie ordering."""
    n,m=len(reference),len(hypothesis)
    d=np.zeros((n+1,m+1),dtype=np.int32)
    d[:,0]=np.arange(n+1); d[0,:]=np.arange(m+1)
    for i in range(1,n+1):
        for j in range(1,m+1):
            d[i,j]=min(d[i-1,j]+1,d[i,j-1]+1,d[i-1,j-1]+(reference[i-1]!=hypothesis[j-1]))
    if not alignment: return int(d[n,m])
    pairs=[]; i,j=n,m
    while i or j:
        if i and j and d[i,j] == d[i-1,j-1]+(reference[i-1]!=hypothesis[j-1]):
            op="=" if reference[i-1]==hypothesis[j-1] else "S"
            pairs.append((op,reference[i-1],hypothesis[j-1])); i-=1; j-=1
        elif j and d[i,j]==d[i,j-1]+1:
            pairs.append(("I",None,hypothesis[j-1])); j-=1
        else:
            pairs.append(("D",reference[i-1],None)); i-=1
    return int(d[n,m]), list(reversed(pairs)), d

def read_ark(path, label_path=None):
    """The assignment's text ARK: frame_id followed by numeric features."""
    labels={}
    if label_path is not None:
        with Path(label_path).open(encoding="utf-8") as stream:
            for frame_id,phone in csv.reader(stream): labels[frame_id]=phone
    groups=defaultdict(list)
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            fields=line.split()
            if not fields: continue
            frame_id=fields[0]; utterance,number=frame_id.rsplit("_",1)
            groups[utterance].append((int(number),frame_id,np.asarray(fields[1:],dtype=np.float32)))
    records=[]
    for utterance, rows in sorted(groups.items()):
        rows.sort(key=lambda row:row[0])
        record={"id":utterance,"frame_ids":[row[1] for row in rows],
                "x":np.stack([row[2] for row in rows])}
        if label_path is not None: record["labels"]=[labels[row[1]] for row in rows]
        records.append(record)
    return records

class PhoneDataset(torch.utils.data.Dataset):
    def __init__(self, records, arrays, feature, mean, std):
        self.records=records; self.arrays=arrays
        self.feature=feature
        self.mean=np.asarray(mean,dtype=np.float32); self.std=np.asarray(std,dtype=np.float32)
    def __len__(self): return len(self.records)
    def __getitem__(self,index):
        record=self.records[index]; key=record["key"]
        x=(self.arrays[key+"_"+self.feature]-self.mean)/self.std
        return torch.from_numpy(x),torch.from_numpy(self.arrays[key+"_y"].astype(np.int64)),record

def collate(batch):
    x,y,records=zip(*batch)
    lengths=torch.tensor([len(v) for v in x],dtype=torch.int64)
    return pad_sequence(x,batch_first=True),pad_sequence(y,batch_first=True,padding_value=IGNORE),lengths,list(records)

class PhoneModel(nn.Module):
    def __init__(self, feature_dim, architecture="rnn", hidden=64, classes=48):
        super().__init__()
        self.architecture=architecture
        if architecture=="cnn-rnn":
            self.conv=nn.Sequential(nn.Conv2d(1,12,(3,5),padding=(1,2)),
                                    nn.ReLU(),nn.MaxPool2d((1,2)))
            self.project=nn.Linear(12*(feature_dim//2),64)
            input_size=64
        else:
            self.conv=None; self.project=None; input_size=feature_dim
        self.rnn=nn.LSTM(input_size,hidden,batch_first=True,bidirectional=True)
        self.classifier=nn.Linear(hidden*2,classes)
    def forward(self,x,lengths):
        if self.conv is not None:
            z=self.conv(x.unsqueeze(1))             # B, channels, time, feature/2
            x=torch.relu(self.project(z.permute(0,2,1,3).flatten(2)))
        packed=pack_padded_sequence(x,lengths.cpu(),batch_first=True,enforce_sorted=False)
        outputs,_=self.rnn(packed)
        outputs,_=pad_packed_sequence(outputs,batch_first=True,total_length=x.size(1))
        return self.classifier(outputs)

def make_loader(records, arrays, feature, mean, std, batch_size=8, shuffle=False, seed=20171005):
    generator=torch.Generator().manual_seed(seed)
    return torch.utils.data.DataLoader(PhoneDataset(records,arrays,feature,mean,std),
        batch_size=batch_size,shuffle=shuffle,collate_fn=collate,generator=generator,num_workers=0)

@torch.no_grad()
def evaluate(model, loader, phones, reduction, char, smoothing_window=1):
    model.eval(); correct48=0; correct39=0; smoothed_correct39=0; count=0; loss_sum=0.; rows=[]; confusion=np.zeros((39,39),dtype=np.int64)
    phones39=sorted(set(reduction.values())); index39={p:i for i,p in enumerate(phones39)}
    for x,y,lengths,records in loader:
        logits=model(x,lengths)
        loss_sum+=float(nn.functional.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=IGNORE,reduction="sum"))
        pred=logits.argmax(-1)
        for i,record in enumerate(records):
            n=int(lengths[i]); valid=y[i,:n]!=IGNORE
            yp=pred[i,:n][valid].tolist(); yt=y[i,:n][valid].tolist()
            correct48+=sum(a==b for a,b in zip(yp,yt));count+=len(yt)
            p39=[reduction[phones[a]] for a in yp];t39=[reduction[phones[a]] for a in yt]
            correct39+=sum(a==b for a,b in zip(p39,t39))
            for a,b in zip(t39,p39): confusion[index39[a],index39[b]]+=1
            # Frame accuracy ignores q labels; sequence decoding uses every predicted frame.
            reference=clean_phones([phones[a] for a in yt],reduction)
            raw_hypothesis=clean_phones([phones[a] for a in pred[i,:n].tolist()],reduction)
            mapped_all=[reduction[phones[a]] for a in pred[i,:n].tolist()]
            smoothed=mode_filter(mapped_all,smoothing_window)
            hypothesis=clean_phones(smoothed,reduction)
            valid_positions=valid.nonzero().flatten().tolist()
            smoothed_correct39+=sum(smoothed[pos]==t for pos,t in zip(valid_positions,t39))
            distance,alignment,_=levenshtein(reference,hypothesis,True)
            rows.append({"id":record["id"],"frames":n,"scored_frames":len(yt),
                "reference":reference,"hypothesis":hypothesis,"distance":distance,
                "raw_hypothesis":raw_hypothesis,"raw_distance":levenshtein(reference,raw_hypothesis),
                "reference_length":len(reference),"prediction_chars":"".join(char[p] for p in hypothesis),
                "reference_chars":"".join(char[p] for p in reference),
                "insertions":sum(a[0]=="I" for a in alignment),
                "deletions":sum(a[0]=="D" for a in alignment),
                "substitutions":sum(a[0]=="S" for a in alignment),
                "frame_predictions":pred[i,:n].tolist()})
    edits=sum(row["distance"] for row in rows); ref_length=sum(row["reference_length"] for row in rows)
    return {"utterances":len(rows),"scored_frames":count,"correct48":correct48,"correct39":correct39,
            "frame_accuracy48":correct48/count,"frame_accuracy39":correct39/count,
            "smoothed_correct39":smoothed_correct39,"smoothed_frame_accuracy39":smoothed_correct39/count,
            "smoothing_window":smoothing_window,"raw_mean_edit_distance":sum(r["raw_distance"] for r in rows)/len(rows),
            "cross_entropy":loss_sum/count,"total_edit_distance":edits,"mean_edit_distance":edits/len(rows),
            "reference_phones":ref_length,"micro_phone_error_rate":edits/ref_length,
            "rows":rows,"phone_order39":phones39,"confusion39":confusion.tolist()}

def seed_everything(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
