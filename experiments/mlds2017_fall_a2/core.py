"""S2VT with two distinct LSTMs, and an optional Luong general attention."""
from pathlib import Path
import collections,json,math,re,random
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

ROOT=Path(__file__).resolve().parent
PAD,BOS,EOS,UNK=0,1,2,3

def tokenize(text): return re.findall(r"[a-z]+(?:'[a-z]+)?|\d+",text.lower())

def bleu1(candidate,references):
    """2017 updated evaluator: clipped unigram precision times closest-length BP."""
    words=candidate.strip().lower().split()
    if not words:return 0.
    refs=[r.rstrip(".").strip().lower().split() for r in references]
    counts=collections.Counter(words); maximum=collections.Counter()
    for ref in refs:
        for token,count in collections.Counter(ref).items():maximum[token]=max(maximum[token],count)
    clipped=sum(min(count,maximum[token]) for token,count in counts.items())
    # Python min keeps the first reference when distances tie, as the official code does.
    r=min((len(ref) for ref in refs),key=lambda n:abs(n-len(words)))
    return clipped/len(words)*min(1.,math.exp(1-r/len(words)))

def old_bleu1(candidate,references):
    return float(np.mean([bleu1(candidate,[r]) for r in references]))

class CaptionDataset(torch.utils.data.Dataset):
    def __init__(self,records,features,vocabulary,max_words,caption_orders=None):
        self.records=records;self.features=features
        self.index={w:i for i,w in enumerate(vocabulary)};self.max_words=max_words
        self.orders=caption_orders;self.epoch=0
    def __len__(self):return len(self.records)
    def __getitem__(self,index):
        record=self.records[index]
        order=self.orders[record["id"]] if self.orders else list(range(len(record["caption"])))
        caption=record["caption"][order[self.epoch%len(order)]]
        token_ids=[BOS]+[self.index.get(w,UNK) for w in tokenize(caption)[:self.max_words]]+[EOS]
        return self.features[record["id"]],torch.tensor(token_ids,dtype=torch.int64),record

def collate(batch):
    features,tokens,records=zip(*batch)
    return torch.stack(features),pad_sequence(tokens,batch_first=True,padding_value=PAD),list(records)

class S2VT(nn.Module):
    def __init__(self,vocabulary_size,hidden=128,embedding=128,attention=False,dropout=.1):
        super().__init__();self.hidden=hidden;self.embedding_size=embedding;self.use_attention=attention
        self.video_projection=nn.Linear(4096,embedding)
        self.word_embedding=nn.Embedding(vocabulary_size,embedding,padding_idx=PAD)
        self.lstm1=nn.LSTM(embedding,hidden,batch_first=True)
        self.lstm2=nn.LSTM(hidden+embedding,hidden,batch_first=True)
        self.dropout=nn.Dropout(dropout)
        self.output=nn.Linear(hidden,vocabulary_size)
        if attention:
            self.attention_key=nn.Linear(hidden,hidden,bias=False)
            self.attention_mix=nn.Linear(2*hidden,hidden,bias=False)
    def encode(self,video):
        embedded=self.dropout(self.video_projection(video))
        red,red_state=self.lstm1(embedded)
        zeros=red.new_zeros(red.shape[0],red.shape[1],self.embedding_size)
        memory,green_state=self.lstm2(torch.cat([red,zeros],dim=-1))
        return memory,red_state,green_state
    def project_output(self,green,memory):
        weights=None
        if self.use_attention:
            # e[t,s] = decoder_h[t]^T W_a encoder_h[s], no sqrt(d) scaling.
            scores=torch.bmm(green,self.attention_key(memory).transpose(1,2))
            weights=scores.softmax(dim=-1)
            context=torch.bmm(weights,memory)
            green=torch.tanh(self.attention_mix(torch.cat([context,green],dim=-1)))
        return self.output(self.dropout(green)),weights
    def decode_teacher(self,inputs,memory,red_state,green_state):
        words=self.dropout(self.word_embedding(inputs))
        zeros=words.new_zeros(words.shape)
        red,_=self.lstm1(zeros,red_state)
        green,_=self.lstm2(torch.cat([red,words],dim=-1),green_state)
        return self.project_output(green,memory)
    def step(self,previous,memory,red_state,green_state):
        words=self.dropout(self.word_embedding(previous)).unsqueeze(1)
        red,red_state=self.lstm1(words.new_zeros(words.shape),red_state)
        green,green_state=self.lstm2(torch.cat([red,words],dim=-1),green_state)
        logits,weights=self.project_output(green,memory)
        return logits[:,0],red_state,green_state,None if weights is None else weights[:,0]
    def forward(self,video,inputs,teacher_probability=1.):
        memory,red_state,green_state=self.encode(video)
        if teacher_probability==1.:
            return self.decode_teacher(inputs,memory,red_state,green_state)[0]
        previous=inputs[:,0];outputs=[]
        for t in range(inputs.shape[1]):
            logits,red_state,green_state,_=self.step(previous,memory,red_state,green_state)
            outputs.append(logits)
            if t+1<inputs.shape[1]:
                predicted=logits.detach().argmax(-1)
                use_truth=torch.rand(len(previous),device=video.device)<teacher_probability
                previous=torch.where(use_truth,inputs[:,t+1],predicted)
        return torch.stack(outputs,dim=1)
    @torch.no_grad()
    def greedy(self,video,max_words=35):
        memory,red_state,green_state=self.encode(video)
        previous=torch.full((len(video),),BOS,dtype=torch.int64,device=video.device)
        ended=torch.zeros(len(video),dtype=torch.bool,device=video.device)
        outputs=[];attentions=[];scores=[]
        for t in range(max_words+1):
            logits,red_state,green_state,weights=self.step(previous,memory,red_state,green_state)
            logits[:,PAD]=-torch.inf;logits[:,BOS]=-torch.inf
            lp=logits.log_softmax(-1);token=lp.argmax(-1)
            outputs.append(token);scores.append(lp.gather(1,token[:,None])[:,0])
            if weights is not None:attentions.append(weights)
            ended|=token==EOS;previous=torch.where(ended,torch.full_like(token,EOS),token)
            if bool(ended.all()):break
        return torch.stack(outputs,1),None if not attentions else torch.stack(attentions,1),torch.stack(scores,1)
    @torch.no_grad()
    def beam(self,video,width=3,max_words=35,length_alpha=0.):
        """One video; rank by log probability / generated_length**alpha."""
        assert len(video)==1
        memory,rstate,gstate=self.encode(video)
        beams=[([],0.,BOS,rstate,gstate,False)]
        def value(item):return item[1]/max(1,len(item[0]))**length_alpha
        for _ in range(max_words+1):
            candidates=[]
            for tokens,score,previous,rs,gs,ended in beams:
                if ended:candidates.append((tokens,score,previous,rs,gs,ended));continue
                logits,new_rs,new_gs,_=self.step(torch.tensor([previous],device=video.device),memory,rs,gs)
                logits[:,PAD]=-torch.inf;logits[:,BOS]=-torch.inf
                lp=logits.log_softmax(-1)[0]
                values,indices=lp.topk(width)
                for v,k in zip(values.tolist(),indices.tolist()):
                    candidates.append((tokens+[k],score+v,k,new_rs,new_gs,k==EOS))
            beams=sorted(candidates,key=value,reverse=True)[:width]
            if all(item[-1] for item in beams):break
        best=max(beams,key=value)
        return best[0],best[1],value(best)

def text_from_ids(ids,vocabulary):
    words=[]
    for token in ids:
        if int(token)==EOS:break
        if int(token) not in [PAD,BOS]:words.append(vocabulary[int(token)])
    return " ".join(words)

@torch.no_grad()
def evaluate(model,loader,vocabulary,max_words=35,store_attention=False):
    model.eval();rows=[]
    for video,_,records in loader:
        ids,attention,logprobs=model.greedy(video,max_words)
        for i,record in enumerate(records):
            caption=text_from_ids(ids[i].tolist(),vocabulary)
            row={"id":record["id"],"prediction":caption,"references":record["caption"],
                 "bleu1_new":bleu1(caption,record["caption"]),"bleu1_old":old_bleu1(caption,record["caption"]),
                 "token_ids":ids[i].tolist()}
            if store_attention and attention is not None:row["attention"]=attention[i,:len(caption.split())].tolist()
            rows.append(row)
    return {"videos":len(rows),"bleu1_new":float(np.mean([r["bleu1_new"] for r in rows])),
            "bleu1_old":float(np.mean([r["bleu1_old"] for r in rows])),
            "mean_generated_words":float(np.mean([len(r["prediction"].split()) for r in rows])),
            "rows":rows}

def load_features(data_root,records):
    data_root=Path(data_root);features={}
    for r in records:
        split="testing_data" if r["split"]=="test" else "training_data"
        path=data_root/split/"feat"/(r["id"]+".npy")
        features[r["id"]]=torch.from_numpy(np.load(path).astype(np.float32))
    return features
