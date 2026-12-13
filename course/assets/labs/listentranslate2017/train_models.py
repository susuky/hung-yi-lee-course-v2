"""Two small modern reproductions of the official seq2seq / ranking baselines."""
from pathlib import Path
import argparse,csv,json,time
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence,pad_sequence

BASE=Path(__file__).resolve().parent
PAD,BOS,EOS,UNK=0,1,2,3
def jsave(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def jload(path):return json.loads(path.read_text(encoding='utf-8'))

class Corpus:
    def __init__(self,base=BASE):
        self.base=Path(base);self.rows=jload(self.base/'examples.json')
        self.vocab=jload(self.base/'vocabulary.json')
        self.splits=jload(self.base/'splits.json');self.candidates=jload(self.base/'candidates.json')
        a=np.load(self.base/'data.npz');self.features=a['features'];self.offsets=a['offsets']
        z=np.load(self.base/'normalization.npz');self.mean=z['mean'];self.std=z['std']
        self.official=jload(self.base/'official-test-options.json')
        a=np.load(self.base/'official-test-data.npz');self.official_features=a['features'];self.official_offsets=a['offsets']
    def audio(self,ids,official=False):
        data,off=(self.official_features,self.official_offsets) if official else (self.features,self.offsets)
        xs=[torch.tensor((data[off[i]:off[i+1]].astype(np.float64)-self.mean)/self.std,dtype=torch.float32) for i in ids]
        return pad_sequence(xs,batch_first=True),torch.tensor([len(x) for x in xs],dtype=torch.long)
    def tokens(self,ids):return [self.rows[int(i)]['token_ids'] for i in ids]

def text_batch(tokens,with_eos=False):
    q=[list(t)+([EOS] if with_eos else []) for t in tokens]
    lengths=torch.tensor([len(t) for t in q],dtype=torch.long)
    data=pad_sequence([torch.tensor(t,dtype=torch.long) for t in q],batch_first=True,padding_value=PAD)
    return data,lengths

class AudioEncoder(nn.Module):
    def __init__(self):
        super().__init__();self.project=nn.Linear(39,32);self.gru=nn.GRU(32,48,batch_first=True)
    def forward(self,x,lengths):
        x=torch.tanh(self.project(x))
        packed=pack_padded_sequence(x,lengths.cpu(),batch_first=True,enforce_sorted=False)
        _,h=self.gru(packed)
        return h[0]

class Seq2Seq(nn.Module):
    def __init__(self,vocab):
        super().__init__();self.audio=AudioEncoder()
        self.embedding=nn.Embedding(vocab,32,padding_idx=PAD)
        self.bridge=nn.Linear(48,48);self.decoder=nn.GRU(32,48,batch_first=True);self.output=nn.Linear(48,vocab)
    def conditioned(self,a,tokens):
        targets,lengths=text_batch(tokens,with_eos=True)
        inputs=torch.cat([torch.full((len(tokens),1),BOS,dtype=torch.long),targets[:,:-1]],1)
        hidden,_=self.decoder(self.embedding(inputs),torch.tanh(self.bridge(a)).unsqueeze(0))
        logits=self.output(hidden);logp=logits.log_softmax(-1)
        mask=torch.arange(targets.shape[1])[None,:]<lengths[:,None]
        chosen=logp.gather(-1,targets[...,None]).squeeze(-1)
        nll=-(chosen*mask).sum(1)
        return {'nll':nll,'lengths':lengths,'targets':targets,'inputs':inputs,'mask':mask,'logits':logits,'chosen_logp':chosen,'decoder_hidden':hidden}
    def loss(self,x,lengths,tokens):
        a=self.audio(x,lengths);v=self.conditioned(a,tokens)
        return v['nll'].sum()/v['lengths'].sum(),{'audio_hidden':a,**v}
    def scores(self,x,lengths,options):
        a=self.audio(x,lengths).repeat_interleave(4,dim=0)
        v=self.conditioned(a,[t for row in options for t in row])
        return -v['nll'].reshape(-1,4),v
    @torch.no_grad()
    def generate(self,x,lengths,max_steps=20):
        a=self.audio(x,lengths);h=torch.tanh(self.bridge(a)).unsqueeze(0)
        previous=torch.full((len(x),1),BOS,dtype=torch.long);done=[False]*len(x)
        tokens=[[] for _ in range(len(x))];logps=[[] for _ in range(len(x))]
        for _ in range(max_steps):
            z,h=self.decoder(self.embedding(previous),h);logits=self.output(z[:,0]);lp=logits.log_softmax(-1)
            selectable=logits.clone();selectable[:,[PAD,BOS]]=-float('inf')
            nxt=selectable.argmax(-1)
            for i,n in enumerate(nxt.tolist()):
                if not done[i]:
                    tokens[i].append(n);logps[i].append(float(lp[i,n]))
                    done[i]=n==EOS
            previous=nxt[:,None]
            if all(done):break
        return [{'tokens':t,'selected_log_probabilities':p,'ended_with_eos':bool(t and t[-1]==EOS)} for t,p in zip(tokens,logps)]

class DualEncoder(nn.Module):
    def __init__(self,vocab):
        super().__init__();self.audio=AudioEncoder()
        self.embedding=nn.Embedding(vocab,32,padding_idx=PAD)
        self.text_gru=nn.GRU(32,48,batch_first=True)
        self.audio_output=nn.Linear(48,32);self.text_output=nn.Linear(48,32)
    def audio_vector(self,x,lengths):
        return nn.functional.normalize(torch.tanh(self.audio_output(self.audio(x,lengths))),dim=-1)
    def text_vector(self,tokens):
        ids,lengths=text_batch(tokens)
        p=pack_padded_sequence(self.embedding(ids),lengths.cpu(),batch_first=True,enforce_sorted=False)
        _,h=self.text_gru(p)
        return nn.functional.normalize(torch.tanh(self.text_output(h[0])),dim=-1)
    def scores(self,x,lengths,options):
        a=self.audio_vector(x,lengths)
        t=self.text_vector([q for row in options for q in row]).reshape(len(x),4,32)
        scores=(a[:,None,:]*t).sum(-1)
        return scores,{'audio_vector':a,'text_vectors':t}
    def loss(self,x,lengths,options,margin=1.0):
        scores,v=self.scores(x,lengths,options)
        violations=(margin-scores[:,:1]+scores[:,1:]).relu()
        return violations.mean(),{'scores':scores,'violations':violations,**v}

def make_model(mode,vocabulary_size):
    return Seq2Seq(vocabulary_size) if mode=='seq2seq' else DualEncoder(vocabulary_size)
def checkpoint(path,model,opt,step,config):
    torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'step':step,'config':config},path)

def rotation(ids,corpus):
    by={}
    for i in ids:by.setdefault(len(corpus.rows[i]['tokens']),[]).append(i)
    mapping={}
    for members in by.values():
        for k,i in enumerate(members):mapping[i]=members[(k+1)%len(members)]
    return [mapping[i] for i in ids]

@torch.no_grad()
def evaluate(model,mode,corpus,examples,rotated=False,official=False,batch_size=64):
    model.eval();predictions=[]
    audio_ids=[int(x['id']-1 if official else x['audio_id']) for x in examples]
    input_ids=rotation(audio_ids,corpus) if rotated else audio_ids
    for start in range(0,len(examples),batch_size):
        sub=examples[start:start+batch_size]
        x,lengths=corpus.audio(input_ids[start:start+len(sub)],official=official)
        options=[q['token_ids'] if official else corpus.tokens(q['candidate_ids']) for q in sub]
        scores,v=model.scores(x,lengths,options)
        values=scores.tolist()
        for k,ex in enumerate(sub):
            selected=int(np.argmax(values[k]))
            r={'audio_id':audio_ids[start+k],'input_audio_id':input_ids[start+k],'scores':values[k],'prediction':selected}
            if not official:
                r.update(candidate_ids=ex['candidate_ids'],answer=ex['answer'],correct=selected==ex['answer'])
            else:r['id']=ex['id']
            if mode=='seq2seq':
                lens=v['lengths'].reshape(-1,4)[k].tolist()
                r['scored_token_counts_including_eos']=lens
                r['mean_log_probabilities']=[s/l for s,l in zip(values[k],lens)]
                r['length_normalized_prediction']=int(np.argmax(r['mean_log_probabilities']))
                if not official:r['gold_token_nll']=-values[k][ex['answer']]/lens[ex['answer']]
            predictions.append(r)
    result={'rows':len(predictions),'predictions':predictions}
    if not official:
        result['correct']=sum(r['correct'] for r in predictions);result['accuracy']=result['correct']/len(predictions)
        if mode=='seq2seq':result['mean_sentence_token_nll']=float(np.mean([r['gold_token_nll'] for r in predictions]))
        else:
            result['mean_hinge']=float(np.mean([max(0,1-r['scores'][r['answer']]+s) for r in predictions for j,s in enumerate(r['scores']) if j!=r['answer']]))
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['seq2seq','dual'],required=True)
    ap.add_argument('--steps',type=int,default=1200);ap.add_argument('--threads',type=int,default=4);ap.add_argument('--output',type=Path)
    args=ap.parse_args();torch.set_num_threads(args.threads);torch.manual_seed(20171202);np.random.seed(20171202)
    out=args.output or BASE/f'training-{args.mode}';out.mkdir(parents=True,exist_ok=True)
    c=Corpus();model=make_model(args.mode,len(c.vocab))
    opt=torch.optim.Adam(model.parameters(),lr=.001,betas=(.9,.999),eps=1e-8)
    config={'mode':args.mode,'seed':20171202,'data_seed':20171201,'steps':args.steps,'batch_size':32,'lr':.001,'adam_betas':[.9,.999],'adam_epsilon':1e-8,'clip_norm':5.,'dtype':'float32','device':'cpu','threads':args.threads,'audio_projection':32,'audio_gru':48,'text_embedding':32,'decoder_or_text_gru':48,'dual_projection':32,'dual_unit_norm':args.mode=='dual','hinge_margin':1.,'negative_count':3,'candidate_negatives':'distinct same-length captions','seq_loss_reduction':'sum all valid token NLL including EOS divided by valid token count','dual_loss_reduction':'mean over batch and 3 negatives','selection':'highest validation 4-choice accuracy, then lower validation loss','vocabulary_size':len(c.vocab),'parameters':sum(p.numel() for p in model.parameters()),'caption_split':'distinct entire caption groups; one audio per caption; 3..10 characters'}
    jsave(out/'config.json',config);checkpoint(out/'initial.pt',model,opt,0,config)
    orders=np.load(BASE/'batch_orders.npz');history=[]
    first=None;best_key=(-1.,-float('inf'));best_step=0;t0=time.time()
    validation=evaluate(model,args.mode,c,c.candidates['validation'])
    history.append({'step':0,'validation_accuracy':validation['accuracy'],'validation_loss':validation.get('mean_sentence_token_nll',validation.get('mean_hinge'))})
    best_key=(validation['accuracy'],-history[-1]['validation_loss']);checkpoint(out/'best.pt',model,opt,0,config)
    for step in range(1,args.steps+1):
        model.train();ids=orders['audio_ids'][step-1].tolist();x,lengths=c.audio(ids)
        opt.zero_grad(set_to_none=True)
        if args.mode=='seq2seq':loss,detail=model.loss(x,lengths,c.tokens(ids))
        else:
            neg=orders['negative_ids'][step-1]
            options=[c.tokens([i]+neg[b].tolist()) for b,i in enumerate(ids)]
            loss,detail=model.loss(x,lengths,options)
        loss.backward()
        if step==1:
            np.savez_compressed(out/'first-forward.npz',audio=x.detach().numpy(),audio_lengths=lengths.numpy(),**{k:v.detach().numpy() for k,v in detail.items() if torch.is_tensor(v)})
            np.savez_compressed(out/'first-raw-gradients.npz',**{n:p.grad.detach().numpy().copy() for n,p in model.named_parameters()})
        norm=nn.utils.clip_grad_norm_(model.parameters(),5.)
        if step==1:np.savez_compressed(out/'first-clipped-gradients.npz',**{n:p.grad.detach().numpy().copy() for n,p in model.named_parameters()})
        opt.step()
        record={'step':step,'batch_loss':float(loss.detach()),'gradient_norm_before_clip':float(norm),'seconds':time.time()-t0}
        if step==1:
            first={'audio_ids':ids,'negative_ids':orders['negative_ids'][0].tolist() if args.mode=='dual' else None,'loss':float(loss.detach()),'gradient_norm_before_clip':float(norm),'clip_max_norm':5.,'gradient_norm_dtype':'torch float32 reduction','forward':'first-forward.npz','raw_gradients':'first-raw-gradients.npz','clipped_gradients':'first-clipped-gradients.npz'}
            jsave(out/'first-update.json',first);checkpoint(out/'step1.pt',model,opt,1,config)
        if step%100==0 or step==args.steps:
            v=evaluate(model,args.mode,c,c.candidates['validation'])
            vloss=v.get('mean_sentence_token_nll',v.get('mean_hinge'))
            record.update(validation_accuracy=v['accuracy'],validation_loss=vloss)
            key=(v['accuracy'],-vloss)
            if key>best_key:best_key=key;best_step=step;checkpoint(out/'best.pt',model,opt,step,config)
            print(json.dumps({'mode':args.mode,**record}),flush=True)
        history.append(record)
        if step%100==0:jsave(out/'history.json',history)
    checkpoint(out/'last.pt',model,opt,args.steps,config);jsave(out/'history.json',history)
    summary={'config':config,'best_step':best_step,'elapsed_seconds':time.time()-t0,'checkpoints':{}}
    for name in ['initial','best','last']:
        saved=torch.load(out/f'{name}.pt',map_location='cpu',weights_only=False);model.load_state_dict(saved['model'])
        row={'step':saved['step']}
        for split in ['train_probe','validation','test']:
            r=evaluate(model,args.mode,c,c.candidates[split]);jsave(out/f'{name}-{split}-predictions.json',r)
            row[split]={k:v for k,v in r.items() if k!='predictions'}
        if name=='best':
            for split in ['validation','test']:
                r=evaluate(model,args.mode,c,c.candidates[split],rotated=True);jsave(out/f'{name}-{split}-rotated-predictions.json',r)
                row[f'{split}_rotated']={k:v for k,v in r.items() if k!='predictions'}
            official=evaluate(model,args.mode,c,c.official,official=True);jsave(out/'official-test-predictions.json',official)
            with (out/'submission.csv').open('w',encoding='utf-8',newline='') as f:
                w=csv.writer(f);w.writerow(['id','answer'])
                w.writerows((r['id'],r['prediction']) for r in official['predictions'])
            if args.mode=='seq2seq':
                ids=c.splits['test'][:16];x,lens=c.audio(ids);gen=model.generate(x,lens)
                for i,r in zip(ids,gen):
                    r.update(audio_id=i,gold=c.rows[i]['text'],decoded=''.join(c.vocab[t] for t in r['tokens'] if t!=EOS))
                jsave(out/'greedy-examples.json',gen)
        summary['checkpoints'][name]=row
    jsave(out/'results.json',summary);print(json.dumps(summary,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
