"""Small, executable mechanisms accompanying the dialogue state lesson."""
from pathlib import Path
import json,math
import numpy as np
import torch
from dialogue_state_tracking2020 import DEFAULT_OUT,SLOTS,LABELS,GATES,Tracker,collate,legal_span,make_context,save_json

def reconstruct_metrics(output=DEFAULT_OUT):
    output=Path(output);results={}
    for path in sorted(output.glob('*-predictions.json')):
        rows=json.loads(path.read_text(encoding='utf-8'))
        good=[[r['predicted_state'][s]==r['gold_state'][s] for s in SLOTS] for r in rows]
        per_dialog={}
        for r,g in zip(rows,good):per_dialog.setdefault(r['dialog_id'],[]).append(all(g))
        results[path.stem.replace('-predictions','')]=dict(turns=len(rows),slot_count=len(rows)*6,
            slot_correct=sum(sum(g) for g in good),joint_correct=sum(all(g) for g in good),
            perfect_dialogues=sum(all(v) for v in per_dialog.values()))
    return results

def pointer_mixture():
    tokens=['從','松湖旅店','去','竹香小館','再','回','松湖旅店']
    attn=np.array([.05,.20,.05,.40,.05,.05,.20])
    history={}
    for token,p in zip(tokens,attn):history[token]=history.get(token,0.0)+float(p)
    vocab={'松湖旅店':.20,'竹香小館':.10,'青山旅店':.70}
    p=.25;words=list(dict.fromkeys(tokens+list(vocab)))
    mixed={w:p*vocab.get(w,0)+(1-p)*history.get(w,0) for w in words}
    a=torch.tensor(math.log(p/(1-p)),dtype=torch.float64,requires_grad=True)
    probability=torch.sigmoid(a)*.2+(1-torch.sigmoid(a))*.4
    loss=-probability.log();loss.backward()
    derivative_a=float(a.grad);updated_a=float(a.detach())-.5*derivative_a
    updated_p=1/(1+math.exp(-updated_a));updated_prob=updated_p*.2+(1-updated_p)*.4
    return dict(tokens=tokens,attention=attn.tolist(),history=history,vocabulary=vocab,p_generate=p,mixture=mixed,
        target='松湖旅店',loss=float(loss.detach()),d_loss_d_p=(.4-.2)/mixed['松湖旅店'],
        d_loss_d_logit=derivative_a,learning_rate=.5,updated_p=updated_p,updated_probability=updated_prob,updated_loss=-math.log(updated_prob))

def span_example():
    start=np.array([.1,.6,.3]);end=np.array([.55,.1,.35]);product=start[:,None]*end[None,:]
    legal=np.triu(np.ones((3,3),dtype=bool));idx=int(np.where(legal,product,-np.inf).argmax())
    return dict(start=start.tolist(),end=end.tolist(),products=product.tolist(),legal=legal.tolist(),
        independent_start=int(start.argmax()),independent_end=int(end.argmax()),
        legal_start=idx//3,legal_end=idx%3,legal_probability=float(product.ravel()[idx]),indexing='zero-based')

def metric_example():
    a=np.ones((5,6),dtype=int);b=a.copy()
    for i in range(5):a[i,i]=0
    b[0,:5]=0
    return dict(scattered=a.tolist(),concentrated=b.tolist(),slot_correct=[int(a.sum()),int(b.sum())],
        slot_count=30,joint_correct=[int(a.all(1).sum()),int(b.all(1).sum())],turns=5)

def graph_example():
    nodes=np.array([[1.,0.],[0.,1.],[.5,.5]]) # hotel, restaurant, taxi
    query=np.array([0.,2.])
    scores=nodes@query;alpha=np.exp(scores-scores.max());alpha/=alpha.sum()
    z=nodes.T@alpha
    context=np.array([.8,.2]);gamma=.25;blended=(1-gamma)*context+gamma*z
    return dict(node_names=['旅館','餐廳','車程'],nodes=nodes.tolist(),query=query.tolist(),
        scores=scores.tolist(),attention=alpha.tolist(),graph_vector=z.tolist(),context=context.tolist(),
        graph_gate=gamma,blended=blended.tolist(),scope='Own two-dimensional arithmetic illustration; no learned DSTQA parameters.')

def database_example():
    rows=[dict(name='松湖旅店',area='東區',price='便宜',internet='yes'),
          dict(name='青山旅店',area='東區',price='昂貴',internet='yes'),
          dict(name='河岸旅店',area='西區',price='便宜',internet='no')]
    belief={'hotel.area':'東區','hotel.price':'便宜','hotel.internet':'yes'}
    matches=[r for r in rows if all(r[k.split('.')[1]]==v for k,v in belief.items())]
    response='找到 [value_count] 間，[value_name] 符合條件。'
    final=response.replace('[value_count]',str(len(matches))).replace('[value_name]',matches[0]['name'])
    return dict(rows=rows,belief=belief,matches=matches,db_summary={'matches':len(matches)},
        delexicalized=response,response=final,scope='Actual Python filter over three invented database rows; no booking action.')
    
def actual_forward(output=DEFAULT_OUT):
    output=Path(output)
    vocab=json.loads((output/'vocabulary.json').read_text(encoding='utf-8'));cti={c:i for i,c in enumerate(vocab)}
    dataset=json.loads((output/'dataset.json').read_text(encoding='utf-8'))
    d=dataset['test'][0];t=d['turns'][3];context=make_context(t['previous_state'],t,'state_context')
    model=Tracker(len(vocab));model.load_state_dict(torch.load(output/'state_context-final.pt',weights_only=True));model.eval()
    ids,lengths,_,_,_=collate([dict(context=context,gates=[0]*6,starts=[-1]*6,ends=[-1]*6)],cti)
    with torch.no_grad():gate,start,end,attention=model(ids,lengths)
    j=5;lo,hi=legal_span(start[0,j].numpy(),end[0,j].numpy(),len(context))
    top=np.argsort(attention[0,j].numpy())[-10:][::-1]
    return dict(dialog_id=d['id'],turn=3,context=context,slot=SLOTS[j],gold=t['gold_state'][SLOTS[j]],
        gate_probabilities=gate[0,j].softmax(-1).tolist(),start_probabilities=start[0,j].softmax(-1)[:len(context)].tolist(),
        end_probabilities=end[0,j].softmax(-1)[:len(context)].tolist(),attention=attention[0,j,:len(context)].tolist(),
        span=[int(lo),int(hi)],prediction=context[lo:hi+1],
        attention_top=[dict(index=int(i),character=context[int(i)],weight=float(attention[0,j,i])) for i in top])

def run(output=DEFAULT_OUT):
    output=Path(output)
    predictions={k:json.loads((output/(k+'-predictions.json')).read_text(encoding='utf-8')) for k in
        ['turn_only-test-rollout','state_context-test-rollout','state_context-test-rollout-reverse']}
    examples={k:[r for r in rows if r['dialog_id']=='test-000'] for k,rows in predictions.items()}
    obj=dict(pointer=pointer_mixture(),span=span_example(),metrics=metric_example(),graph=graph_example(),database=database_example(),
        normalization={'reference_date':'2020-07-01','input_date':'後天','normalized_date':'2020-07-03',
                       'input_time':'下午3:30','normalized_time':'15:30','price_alias':{'economical':'cheap'}},
        recovery_trace={'scope':'Hand-built two-slot example, not a learned result.',
            'rows':[{'turn':1,'gold':['松湖旅店',None],'predicted':['青山旅店',None]},
                    {'turn':2,'gold':['松湖旅店','松湖旅店'],'predicted':['青山旅店','青山旅店']},
                    {'turn':3,'gold':['松湖旅店','松湖旅店'],'predicted':['松湖旅店','青山旅店']},
                    {'turn':4,'gold':['松湖旅店','松湖旅店'],'predicted':['松湖旅店','松湖旅店']}]},
        actual_forward=actual_forward(output),reconstructed_metrics=reconstruct_metrics(output),examples=examples)
    save_json(output/'mechanisms.json',obj)
    print(json.dumps({k:obj[k] for k in ['pointer','span','metrics','graph','database']},ensure_ascii=False,indent=2))
    print('ACTUAL_FORWARD',json.dumps({k:v for k,v in obj['actual_forward'].items() if not k.endswith('probabilities') and k!='attention'},ensure_ascii=False))
    return obj
if __name__=='__main__':run()
