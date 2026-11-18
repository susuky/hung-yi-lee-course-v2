"""Character-level dialogue state tracking for the DLHLP 2020 lesson.
Run: python experiments/dialogue_state_tracking2020.py --output experiments/output/dialogue-state-tracking-2020
"""
from __future__ import annotations
import argparse,copy,itertools,json,math,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SEED=20261114
SLOTS=['hotel.name','hotel.checkin','hotel.nights','hotel.price','restaurant.name','taxi.destination']
LABELS=['旅館','入住','晚數','價位','餐廳','目的地']
GATES=['KEEP','DONTCARE','COPY']
CONFIG=dict(seed=SEED,embedding=24,hidden_per_direction=24,query=24,updates=600,batch_size=32,learning_rate=0.003,gradient_clip=5.0,threads=2)
DEFAULT_OUT=Path('experiments/output/dialogue-state-tracking-2020')

def save_json(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def build_dialogues():
    hotels=['松湖旅店','青山旅店','海風旅店','河岸旅店']
    restaurants=['竹香小館','禾風小館','海月小館','青庭小館']
    dates=['7月10日','7月12日','7月14日','7月16日']
    nights=['一晚','兩晚','三晚']
    prices=['便宜','中等','昂貴','不限']
    templates=[
        ['我要住{hotel}，{date}入住，住{nights}，價位{price}。','幫我訂{hotel}，入住日是{date}，{nights}，價格{price}。','住宿選{hotel}，{date}開始住{nights}，希望{price}。'],
        ['入住改成{date2}。','日期改到{date2}。','我要{date2}入住。'],
        ['晚餐訂{restaurant}。','餐廳選{restaurant}。','幫我訂{restaurant}。'],
        ['幫我叫車到剛剛那家餐廳。','叫車去前面訂的餐廳。','我要搭車到那家餐廳。'],
        ['車子改去旅館。','目的地改成剛剛的旅館。','我想回前面訂的旅館。'],
        ['晚數改成{nights2}，價位{price2}。','住宿改住{nights2}，價格{price2}。','我要住{nights2}，希望{price2}。']
    ]
    systems=['請告訴我住宿需求。','入住日期要改嗎？','晚餐想訂哪一家？','交通要怎麼安排？','目的地要改嗎？','住宿還有要改的嗎？']
    result={}
    for split,hs,rs,n,offset in [('train',hotels,restaurants,96,0),('dev',['松山旅店'],['竹庭小館'],24,1),('test',['青湖旅店'],['禾月小館'],24,2)]:
        combinations=list(itertools.product(hs,rs,dates,nights,prices))
        rng=np.random.default_rng(SEED+offset)
        chosen=rng.permutation(len(combinations))[:n]
        dialogs=[]
        for i,index in enumerate(chosen):
            h,r,dt,nt,pr=combinations[int(index)]
            vals=dict(hotel=h,restaurant=r,date=dt,nights=nt,price=pr,date2=dates[(dates.index(dt)+1)%len(dates)],nights2=nights[(nights.index(nt)+1)%len(nights)],price2='便宜' if pr=='不限' else '不限')
            updates=[
                {'hotel.name':h,'hotel.checkin':dt,'hotel.nights':nt,'hotel.price':pr},
                {'hotel.checkin':vals['date2']},{'restaurant.name':r},{'taxi.destination':r},{'taxi.destination':h},
                {'hotel.nights':vals['nights2'],'hotel.price':vals['price2']}]
            state={s:None for s in SLOTS};turns=[]
            for t,update in enumerate(updates):
                previous=state.copy();state={**state,**update}
                utterance=templates[t][(i+t+offset)%3].format(**vals)
                turns.append(dict(turn=t,system=systems[t],user=utterance,previous_state=previous,gold_state=state.copy()))
            dialogs.append(dict(id=f'{split}-{i:03d}',values=vals,turns=turns))
        result[split]=dialogs
    return result

def gate_targets(previous,gold):
    return [0 if gold[s]==previous[s] else 1 if gold[s]=='不限' else 2 for s in SLOTS]

def make_context(previous,turn,mode,reverse=False,wording=False):
    user=turn['user']
    if wording and turn['turn']==3:user='剛剛那家餐廳，我想搭車去。'
    if wording and turn['turn']==4:user='我想搭車回旅館，目的地改成那家旅館。'
    current='系統：'+turn['system']+'\n使用者：'+user
    if mode=='turn_only':return current
    indices=list(range(len(SLOTS)))
    if reverse:indices.reverse()
    state='；'.join(LABELS[i]+'='+str(previous[SLOTS[i]] if previous[SLOTS[i]] is not None else '未定') for i in indices)
    return '舊狀態：'+state+'\n'+current

def prepare(output=DEFAULT_OUT):
    torch.set_num_threads(CONFIG['threads']);torch.manual_seed(SEED)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    dialogs=build_dialogues()
    texts=[make_context(t['previous_state'],t,m) for m in ['turn_only','state_context'] for d in dialogs['train'] for t in d['turns']]
    vocab=['<PAD>','<UNK>']+sorted(set(''.join(texts)))
    batch_plan=np.random.default_rng(SEED+90).integers(0,96*6,size=(CONFIG['updates'],CONFIG['batch_size']),dtype=np.int64)
    np.save(output/'training-batches.npy',batch_plan)
    save_json(output/'dataset.json',dialogs);save_json(output/'vocabulary.json',vocab)
    save_json(output/'config.json',{**CONFIG,'slots':SLOTS,'gates':GATES,'vocabulary_size':len(vocab),'train_dialogues':96,'dev_dialogues':24,'test_dialogues':24,'turns_per_dialogue':6,'selection':'Fixed 600 updates; no checkpoint selected using dev or test.'})
    bundle=dict(dialogues=dialogs,vocab=vocab,char_to_id={ch:i for i,ch in enumerate(vocab)},batch_plan=batch_plan,output=output)
    model=Tracker(len(vocab));torch.save(model.state_dict(),output/'common-initial.pt')
    matrices={}
    for split,ds in dialogs.items():
        for mode in ['turn_only','state_context']:
            rows=training_rows(ds,mode)
            ids,lengths,gate,start,end=collate(rows,bundle['char_to_id'])
            prefix=mode+'_'+split
            for name,value in [('ids',ids),('lengths',lengths),('gates',gate),('starts',start),('ends',end)]:matrices[prefix+'_'+name]=value.numpy()
    np.savez_compressed(output/'data.npz',**matrices)
    return bundle

def training_rows(dialogues,mode):
    rows=[]
    for d in dialogues:
        for turn in d['turns']:
            context=make_context(turn['previous_state'],turn,mode)
            gates=gate_targets(turn['previous_state'],turn['gold_state'])
            starts=[];ends=[]
            for slot,gate in zip(SLOTS,gates):
                val=turn['gold_state'][slot]
                start=context.rfind(val) if gate==2 else -1
                starts.append(start);ends.append(start+len(val)-1 if start>=0 else -1)
            rows.append(dict(context=context,gates=gates,starts=starts,ends=ends,dialog_id=d['id'],turn=turn['turn']))
    return rows

def collate(rows,char_to_id):
    lengths=torch.tensor([len(r['context'])for r in rows],dtype=torch.long)
    ids=torch.zeros((len(rows),int(lengths.max())),dtype=torch.long)
    for i,row in enumerate(rows):ids[i,:lengths[i]]=torch.tensor([char_to_id.get(c,1)for c in row['context']])
    return ids,lengths,torch.tensor([r['gates']for r in rows]),torch.tensor([r['starts']for r in rows]),torch.tensor([r['ends']for r in rows])

class Tracker(nn.Module):
    def __init__(self,vocab_size):
        super().__init__()
        e=CONFIG['embedding'];h=CONFIG['hidden_per_direction'];q=CONFIG['query']
        self.embedding=nn.Embedding(vocab_size,e,padding_idx=0)
        self.encoder=nn.GRU(e,h,batch_first=True,bidirectional=True)
        self.queries=nn.Embedding(6,q)
        self.attention_query=nn.Linear(q,2*h,bias=False)
        self.start_query=nn.Linear(q,2*h,bias=False)
        self.end_query=nn.Linear(q,2*h,bias=False)
        self.gate_context=nn.Linear(2*h,2*h)
        self.gate_query=nn.Linear(q,2*h,bias=False)
        self.gate_out=nn.Linear(2*h,3)
    def forward(self,ids,lengths):
        embedded=self.embedding(ids)
        packed=nn.utils.rnn.pack_padded_sequence(embedded,lengths.cpu(),batch_first=True,enforce_sorted=False)
        packed_hidden,_=self.encoder(packed)
        hidden,_=nn.utils.rnn.pad_packed_sequence(packed_hidden,batch_first=True,total_length=ids.shape[1])
        mask=torch.arange(ids.shape[1],device=ids.device)[None,:]<lengths[:,None]
        q=self.queries.weight
        scores=torch.einsum('blh,sh->bsl',hidden,self.attention_query(q))/math.sqrt(hidden.shape[-1])
        attention=scores.masked_fill(~mask[:,None,:],-1e4).softmax(-1)
        context=torch.einsum('bsl,blh->bsh',attention,hidden)
        gate=self.gate_out(torch.tanh(self.gate_context(context)+self.gate_query(q)[None,:,:]))
        start=torch.einsum('blh,sh->bsl',hidden,self.start_query(q)).masked_fill(~mask[:,None,:],-1e4)
        end=torch.einsum('blh,sh->bsl',hidden,self.end_query(q)).masked_fill(~mask[:,None,:],-1e4)
        return gate,start,end,attention

def train_model(bundle,mode):
    model=Tracker(len(bundle['vocab']))
    model.load_state_dict(torch.load(bundle['output']/'common-initial.pt',weights_only=True))
    optimizer=torch.optim.Adam(model.parameters(),lr=CONFIG['learning_rate'])
    rows=training_rows(bundle['dialogues']['train'],mode)
    trace=[];started=time.perf_counter()
    for step,indices in enumerate(bundle['batch_plan'],1):
        ids,lengths,gold_gate,gold_start,gold_end=collate([rows[int(i)]for i in indices],bundle['char_to_id'])
        gate,start,end,_=model(ids,lengths)
        gate_loss=F.cross_entropy(gate.reshape(-1,3),gold_gate.reshape(-1))
        start_loss=F.cross_entropy(start.reshape(-1,start.shape[-1]),gold_start.reshape(-1),ignore_index=-1)
        end_loss=F.cross_entropy(end.reshape(-1,end.shape[-1]),gold_end.reshape(-1),ignore_index=-1)
        loss=gate_loss+0.5*(start_loss+end_loss)
        optimizer.zero_grad();loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),CONFIG['gradient_clip']);optimizer.step()
        trace.append(dict(step=step,loss=float(loss.detach()),gate_loss=float(gate_loss.detach()),start_loss=float(start_loss.detach()),end_loss=float(end_loss.detach()),gradient_norm_before_clip=float(norm)))
        if step==200:torch.save(model.state_dict(),bundle['output']/(mode+'-step0200.pt'))
        if step%200==0:print(mode,'update',step,'loss',round(trace[-1]['loss'],6),flush=True)
    elapsed=time.perf_counter()-started
    torch.save(model.state_dict(),bundle['output']/(mode+'-final.pt'))
    info=dict(mode=mode,parameters=sum(p.numel()for p in model.parameters()),updates=CONFIG['updates'],seconds=elapsed,trace=trace,
              training_copy_targets=sum(g==2 for r in rows for g in r['gates']),training_copy_spans_available=sum(s>=0 for r in rows for s in r['starts']))
    save_json(bundle['output']/(mode+'-training.json'),info)
    model.eval()
    return model,info

def legal_span(start,end,length):
    scores=start[:length,None]+end[None,:length]
    scores=np.where(np.arange(length)[:,None]<=np.arange(length)[None,:],scores,-np.inf)
    index=int(scores.argmax())
    return index//length,index%length

@torch.no_grad()
def evaluate(bundle,model,mode,split,protocol='teacher',reverse=False,wording=False):
    dialogs=bundle['dialogues'][split];previous=[{s:None for s in SLOTS}for _ in dialogs]
    records=[];arrays={};turn_joint=[];dialog_success=np.ones(len(dialogs),dtype=bool)
    confusion=np.zeros((3,3),dtype=np.int64);slot_correct=0;gate_correct=0;unk=0;chars=0
    for t in range(6):
        rows=[];prev_rows=[]
        for i,d in enumerate(dialogs):
            turn=d['turns'][t]
            prev=turn['previous_state'] if protocol=='teacher' else previous[i]
            context=make_context(prev,turn,mode,reverse,wording)
            rows.append(dict(context=context,gates=gate_targets(turn['previous_state'],turn['gold_state']),starts=[-1]*6,ends=[-1]*6))
            prev_rows.append(prev.copy())
        ids,lengths,gold_gate,_,_=collate(rows,bundle['char_to_id'])
        gate,start,end,attention=model(ids,lengths)
        ga=gate.numpy();sa=start.numpy();ea=end.numpy();aa=attention.numpy()
        pred_gates=ga.argmax(-1);joint=[]
        for name,array in [('gate',ga),('start',sa),('end',ea),('attention',aa),('ids',ids.numpy()),('lengths',lengths.numpy())]:arrays[f't{t}_{name}']=array
        for i,d in enumerate(dialogs):
            context=rows[i]['context'];gold=d['turns'][t]['gold_state'];pred={};spans=[]
            for j,slot in enumerate(SLOTS):
                lo,hi=legal_span(sa[i,j],ea[i,j],len(context));spans.append([lo,hi])
                pred[slot]=prev_rows[i][slot] if pred_gates[i,j]==0 else '不限' if pred_gates[i,j]==1 else context[lo:hi+1]
                confusion[int(gold_gate[i,j]),int(pred_gates[i,j])]+=1
            correct=[pred[s]==gold[s]for s in SLOTS]
            exact=all(correct);joint.append(exact);dialog_success[i]&=exact
            slot_correct+=sum(correct);gate_correct+=int((pred_gates[i]==gold_gate[i].numpy()).sum())
            unk+=sum(c not in bundle['char_to_id']for c in context);chars+=len(context)
            records.append(dict(dialog_id=d['id'],turn=t,context=context,previous_state=prev_rows[i],gold_state=gold,predicted_state=pred,gold_gates=gold_gate[i].tolist(),predicted_gates=pred_gates[i].tolist(),spans=spans,slot_correct=correct,joint_correct=exact))
            previous[i]=pred.copy()
        turn_joint.append(float(np.mean(joint)))
    suffix=('-reverse'if reverse else '')+('-wording'if wording else '')
    key=mode+'-'+split+'-'+protocol+suffix
    total=len(dialogs)*6
    result=dict(key=key,mode=mode,split=split,protocol=protocol,reverse_state_order=reverse,new_reference_wording=wording,
        dialogues=len(dialogs),turns=total,slot_exact=slot_correct/(total*6),slot_correct=slot_correct,slot_count=total*6,
        joint_accuracy=sum(r['joint_correct']for r in records)/total,joint_correct=sum(r['joint_correct']for r in records),
        joint_by_turn=turn_joint,perfect_dialogues=int(dialog_success.sum()),perfect_dialogue_rate=float(dialog_success.mean()),
        gate_accuracy=gate_correct/(total*6),gate_confusion=confusion.tolist(),unknown_characters=unk,total_characters=chars,
        predictions=key+'-predictions.json',scores=key+'-scores.npz')
    save_json(bundle['output']/(key+'-predictions.json'),records)
    np.savez_compressed(bundle['output']/(key+'-scores.npz'),**arrays)
    save_json(bundle['output']/(key+'-metrics.json'),result)
    return result

def evaluate_all(bundle,models,training):
    results={}
    for mode,model in models.items():
        for split in ['train','dev','test']:
            for protocol in ['teacher','rollout']:
                m=evaluate(bundle,model,mode,split,protocol)
                results[m['key']]=m
        for protocol in ['teacher','rollout']:
            for reverse,wording in [(True,False),(False,True)]:
                m=evaluate(bundle,model,mode,'test',protocol,reverse,wording);results[m['key']]=m
    base=training_rows(bundle['dialogues']['test'],'turn_only')
    answerability=dict(copy_targets=sum(g==2 for r in base for g in r['gates']),copy_spans_available=sum(x>=0 for r in base for x in r['starts']),
        keep_gate_accuracy=sum(g==0 for r in base for g in r['gates'])/(len(base)*6),
        keep_state_slot_accuracy=sum(v is None for d in bundle['dialogues']['test'] for t in d['turns'] for v in t['gold_state'].values())/(len(base)*6),
        keep_state_joint_accuracy=0.0)
    result=dict(config=CONFIG,versions={'torch':torch.__version__,'numpy':np.__version__},training={k:{a:b for a,b in v.items()if a!='trace'}for k,v in training.items()},metrics=results,answerability=answerability)
    save_json(bundle['output']/'results.json',result)
    return result

def run(output=DEFAULT_OUT):
    bundle=prepare(output);models={};training={}
    for mode in ['turn_only','state_context']:models[mode],training[mode]=train_model(bundle,mode)
    results=evaluate_all(bundle,models,training)
    print(json.dumps({k:{m:v[m]for m in ['joint_accuracy','slot_exact','perfect_dialogues']}for k,v in results['metrics'].items()if'-test-'in k},ensure_ascii=False,indent=2),flush=True)
    return results

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=DEFAULT_OUT)
    args=parser.parse_args();run(args.output)
