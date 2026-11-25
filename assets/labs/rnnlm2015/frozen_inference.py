from pathlib import Path
import json, re, math, shutil, os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
ROOT=Path(__file__).resolve().parent
TOKEN=re.compile(r"[a-z]+(?:['-][a-z]+)*|[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?|[.,!?;:]")
def tokenize(text):
    text=text.lower().replace('\u2019',"'").replace('\u2018',"'").replace('\u2014',' ').replace('\u2013',' ')
    return ['<num>' if w[0].isdigit() else w for w in TOKEN.findall(text)]
def sigmoid(x):return 1/(1+np.exp(-x))
def lse(x):
    m=x.max();return float(m+np.log(np.exp(x-m).sum()))
def load_model(folder=ROOT/'frozen-lstm'):
    vocabulary=json.loads((folder/'vocabulary.json').read_text(encoding='utf-8'))
    with np.load(folder/'weights.npz') as f: weights={k:f[k].astype(np.float64) for k in f.files}
    return vocabulary,weights
def forward_sentence(words,blank_position,vocabulary,weights,save_vectors=True):
    index={w:i for i,w in enumerate(vocabulary)};V=len(vocabulary);bos=V+1
    targets=[index.get(w,0) for w in words]+[1];inputs=[bos]+targets[:-1];h=np.zeros(64);c=np.zeros(64);steps=[]
    for t,(input_id,target_id) in enumerate(zip(inputs,targets)):
        embedding=weights['emb.weight'][input_id]
        a=weights['core.weight_ih_l0']@embedding+weights['core.weight_hh_l0']@h+weights['core.bias_ih_l0']+weights['core.bias_hh_l0']
        ii,ff,gg,oo=np.split(a,4);i=sigmoid(ii);f=sigmoid(ff);g=np.tanh(gg);o=sigmoid(oo)
        c=f*c+i*g;h=o*np.tanh(c);scores=weights['output.weight']@h+weights['output.bias']; logZ=lse(scores);lp=float(scores[target_id]-logZ)
        row=dict(position=t,input_id=input_id,input_token='<bos>' if input_id==bos else vocabulary[input_id],target_id=target_id,target_token=words[t] if t<len(words) else '<eos>',model_target=vocabulary[target_id],is_oov=target_id==0,log_probability=lp,probability=math.exp(lp),target_score=float(scores[target_id]),logZ=logZ)
        if save_vectors:row.update(embedding=embedding.tolist(),gate_preactivations=a.tolist(),input_gate=i.tolist(),forget_gate=f.tolist(),candidate_gate=g.tolist(),output_gate=o.tolist(),cell=c.tolist(),hidden=h.tolist())
        steps.append(row)
    logps=np.array([r['log_probability'] for r in steps]);end=len(words)
    return dict(tokens=words,target_ids=targets,input_ids=inputs,blank_position=blank_position,token_log_probabilities=logps.tolist(),steps=steps,prefix_log_score=float(logps[:blank_position].sum()),blank_log_score=float(logps[blank_position]),suffix_without_eos_log_score=float(logps[blank_position+1:end].sum()),eos_log_score=float(logps[-1]),continuation_without_eos_log_score=float(logps[blank_position:end].sum()),full_without_eos_log_score=float(logps[:-1].sum()),full_with_eos_log_score=float(logps.sum()),oov_positions=[r['position'] for r in steps if r['is_oov']])
def score_prompt(question,options,save_vectors=True,folder=ROOT/'frozen-lstm'):
    vocabulary,weights=load_model(folder);before,after=question.split('_____');prefix=tokenize(before);suffix=tokenize(after);rows=[]
    for option in options:
        opt=tokenize(option)
        if len(opt)!=1:raise ValueError('This exercise uses one-token options.')
        d=forward_sentence(prefix+opt+suffix,len(prefix),vocabulary,weights,save_vectors);d['option']=option;rows.append(d)
    names=['blank_log_score','continuation_without_eos_log_score','full_without_eos_log_score','full_with_eos_log_score']
    return dict(question=question,options=options,prefix=prefix,suffix=suffix,rows=rows,winners={name:options[int(np.argmax([r[name] for r in rows]))] for name in names},prefix_max_difference=max(r['prefix_log_score'] for r in rows)-min(r['prefix_log_score'] for r in rows),arithmetic='NumPy float64 inference from retained float32 checkpoint')
DEFAULT_PROMPTS=[
('Today is _____ hot',['very','was']),
('Thank you very _____',['much','large']),
('She _____ him with the frying pan',['hit','scrommed']),
('He was _____ to leave',['ready','door']),
('The _____ of the house was open',['door','child']),
('It was a _____ day',['fine','large'])]
def evaluate():
    vocab,W=load_model();cases=[score_prompt(q,o) for q,o in DEFAULT_PROMPTS]
    return dict(status='frozen_inference_complete',new_training_updates=0,model='retained lstm-s29 selected epoch 4',parameters=sum(v.size for v in W.values()),vocabulary_size=len(vocab),embedding=32,hidden=64,initial_state='zeros for each complete candidate sentence',eos_id=1,unk_id=0,pad_id=len(vocab),bos_id=len(vocab)+1,gate_order=['input','forget','candidate','output'],tokenizer=TOKEN.pattern,cases=cases)
if __name__=='__main__':
    d=evaluate();(ROOT/'frozen-inference.json').write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps([dict(question=x['question'],winners=x['winners'],rows=[{k:r[k] for k in ['option','blank_log_score','suffix_without_eos_log_score','eos_log_score','full_with_eos_log_score','oov_positions']} for r in x['rows']]) for x in d['cases']],ensure_ascii=False))
