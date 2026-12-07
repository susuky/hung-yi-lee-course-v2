"""Small GRU encoder-decoder with dot attention; all model weights start random."""
import collections, json, math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence
from prepare import tokens
ROOT=Path(__file__).resolve().parent
PAD,BOS,EOS,UNK=0,1,2,3
def load_data(): return json.loads((ROOT/'data/data.json').read_text(encoding='utf-8'))
def batch(pairs,vocab):
    lookup={w:i for i,w in enumerate(vocab)}
    source=[[lookup.get(t,UNK) for t in p['input_tokens']]+[EOS] for p in pairs]
    reply=[[lookup.get(t,UNK) for t in p['reply_tokens']]+[EOS] for p in pairs]
    x=torch.full((len(pairs),max(map(len,source))),PAD,dtype=torch.long)
    y=torch.full((len(pairs),max(map(len,reply))),PAD,dtype=torch.long)
    for i,a in enumerate(source): x[i,:len(a)]=torch.tensor(a)
    for i,a in enumerate(reply): y[i,:len(a)]=torch.tensor(a)
    return x,torch.tensor(list(map(len,source))),y
def decode(ids,vocab):
    words=[]
    for idx in ids:
        idx=int(idx)
        if idx==EOS: break
        if idx not in (PAD,BOS): words.append(vocab[idx])
    return words
def display_sentence(words):
    return ' '.join(words).replace(' .','.').replace(' ,',',').replace(' !','!').replace(' ?','?')
def bleu2(hyp,ref):
    """Sentence BLEU-2, add-one n-gram smoothing, single reference, brevity penalty."""
    if not hyp: return 0.0
    precisions=[]
    for n in (1,2):
        hs=collections.Counter(tuple(hyp[i:i+n]) for i in range(len(hyp)-n+1))
        rs=collections.Counter(tuple(ref[i:i+n]) for i in range(len(ref)-n+1))
        matched=sum((hs&rs).values())
        total=sum(hs.values())
        precisions.append((matched+1)/(total+1))
    bp=math.exp(min(0.0,1-len(ref)/len(hyp)))
    return bp*math.sqrt(precisions[0]*precisions[1])
class Seq2Seq(nn.Module):
    def __init__(self,vocab_size,embedding=96,hidden=128):
        super().__init__()
        self.config={'vocab_size':vocab_size,'embedding':embedding,'hidden':hidden}
        self.embedding=nn.Embedding(vocab_size,embedding,padding_idx=PAD)
        self.encoder=nn.GRU(embedding,hidden,batch_first=True)
        self.decoder=nn.GRU(embedding,hidden,batch_first=True)
        self.out=nn.Linear(hidden*2,vocab_size)
    def encode(self,x,lengths):
        packed=pack_padded_sequence(self.embedding(x),lengths.cpu(),batch_first=True,enforce_sorted=False)
        encoded,h=self.encoder(packed)
        memory,_=pad_packed_sequence(encoded,batch_first=True,total_length=x.shape[1])
        return memory,h,x.ne(PAD)
    def attend(self,hidden,memory,mask):
        scores=torch.bmm(hidden,memory.transpose(1,2))
        weights=scores.masked_fill(~mask[:,None,:],-1e9).softmax(-1)
        return torch.bmm(weights,memory),weights
    def teacher_logits(self,x,lengths,y):
        memory,h,mask=self.encode(x,lengths)
        inputs=torch.cat([torch.full_like(y[:,:1],BOS),y[:,:-1]],dim=1)
        state,_=self.decoder(self.embedding(inputs),h)
        context,weights=self.attend(state,memory,mask)
        return self.out(torch.cat([state,context],-1)),weights
    def xent(self,x,lengths,y):
        logits,_=self.teacher_logits(x,lengths,y)
        return F.cross_entropy(logits.reshape(-1,logits.shape[-1]),y.reshape(-1),ignore_index=PAD)
    def generate(self,x,lengths,sample=False,max_steps=13):
        memory,h,mask=self.encode(x,lengths)
        b=len(x)
        prev=torch.full((b,1),BOS,dtype=torch.long)
        alive=torch.ones(b,dtype=torch.bool)
        sequences=[]; logps=[]; attentions=[]
        for _ in range(max_steps):
            state,h=self.decoder(self.embedding(prev),h)
            context,attn=self.attend(state,memory,mask)
            logits=self.out(torch.cat([state,context],-1))[:,0,:]
            # PAD and BOS are structural symbols; they are not response actions.
            logits=logits.clone(); logits[:,PAD]=-1e9; logits[:,BOS]=-1e9
            policy=torch.distributions.Categorical(logits=logits)
            nxt=policy.sample() if sample else logits.argmax(-1)
            logps.append(policy.log_prob(nxt)*alive.to(logits.dtype))
            sequences.append(torch.where(alive,nxt,torch.full_like(nxt,PAD)))
            attentions.append(attn[:,0,:])
            alive=alive & nxt.ne(EOS)
            prev=torch.where(alive,nxt,torch.full_like(nxt,EOS))[:,None]
            if not bool(alive.any()): break
        return torch.stack(sequences,1),torch.stack(logps,1).sum(1),torch.stack(attentions,1)
def evaluate(model,pairs,vocab,batch_size=64):
    model.eval(); outputs=[]; nll=0.; ntokens=0
    with torch.no_grad():
        for start in range(0,len(pairs),batch_size):
            ps=pairs[start:start+batch_size];x,l,y=batch(ps,vocab)
            logits,_=model.teacher_logits(x,l,y)
            nll+=float(F.cross_entropy(logits.reshape(-1,logits.shape[-1]),y.reshape(-1),ignore_index=PAD,reduction='sum'))
            ntokens+=int(y.ne(PAD).sum())
            ids,_,_=model.generate(x,l)
            for p,seq in zip(ps,ids):
                words=decode(seq,vocab)
                outputs.append({'input_id':p.get('input_id'),'reply_id':p.get('reply_id'),'movie':p.get('movie'),'input':p['input'],'reference':p['reply'],'hypothesis':display_sentence(words),'tokens':words,'bleu2':bleu2(words,p['reply_tokens'])})
    allwords=[w for r in outputs for w in r['tokens']]
    bigrams=[tuple(r['tokens'][i:i+2]) for r in outputs for i in range(len(r['tokens'])-1)]
    replies=collections.Counter(r['hypothesis'] for r in outputs)
    return {'metrics':{'mean_sentence_bleu2':sum(r['bleu2'] for r in outputs)/len(outputs),'token_nll':nll/ntokens,'perplexity':math.exp(nll/ntokens),'mean_length':len(allwords)/len(outputs),'distinct1':len(set(allwords))/max(1,len(allwords)),'distinct2':len(set(bigrams))/max(1,len(bigrams)),'unique_replies':len(replies),'largest_reply_count':replies.most_common(1)[0][1],'top_replies':replies.most_common(10),'unknown_tokens':sum(w=='<unk>' for w in allwords),'examples':len(outputs)},'outputs':outputs}
def save_model(model,vocab,path,extra):
    torch.save({'config':model.config,'state_dict':model.state_dict(),'vocab':vocab,'extra':extra},path)
def load_model(path):
    obj=torch.load(path,map_location='cpu',weights_only=False)
    model=Seq2Seq(**obj['config']);model.load_state_dict(obj['state_dict']);model.eval()
    return model,obj
