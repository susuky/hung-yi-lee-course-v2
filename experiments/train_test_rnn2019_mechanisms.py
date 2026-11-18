"""Small exact examples for Train+Test as RNN, MANN/LRUA and causal SNAIL blocks."""
from pathlib import Path
import json,math
import numpy as np
import torch
from torch.nn import functional as F
from train_test_rnn2019 import OUT,MemoryHead,spec,flat,assign,make_input,read_eval_tapes,load_data

def softmax(a):
    e=np.exp(a-np.max(a,axis=-1,keepdims=True));return e/e.sum(axis=-1,keepdims=True)

def reachability(dilations,T=26):
    reach=np.eye(T,dtype=np.int64)
    layers=[reach.copy()]
    for d in dilations:
        nxt=reach.copy()
        if d<T:nxt[d:] |= reach[:-d]
        reach=nxt
        layers.append(reach.copy())
    return np.array(layers)

def main():
    OUT.mkdir(parents=True,exist_ok=True);a={};r={}
    # One query reads two support labels. The diagonal mask permits the query to read itself.
    K=np.array([[1.,0.],[0.,1.],[.8,.2]])
    V=np.array([[1.,0.],[0.,1.],[0.,0.]])
    raw=K@K.T/math.sqrt(2)
    causal=raw.copy();causal[np.triu_indices(3,1)]=-np.inf
    A=softmax(causal);read=A@V
    matching=softmax(raw[2,:2]);query_softmax=softmax(read[2])
    a.update(attention_key=K,attention_value=V,attention_raw=raw,attention_causal=A,
             attention_read=read,matching_support_only=matching,read_class_softmax=query_softmax)
    r['attention']={'last_weights':A[-1].tolist(),'last_read':read[-1].tolist(),
        'read_sum':float(read[-1].sum()),'support_only_weights':matching.tolist(),
        'note':'Causal SNAIL attention includes the diagonal. The query value is zero in this fixed example; learned affine value biases need not be zero.'}
    # One read head in a three-slot LRUA example, with a unique least-used location.
    memory=np.array([[1.,0.],[0.,1.],[-1.,0.]])
    key=np.array([.6,.8]);usage0=np.array([.1,.6,.3]);previous_read=np.array([.1,.8,.1])
    cosine=(memory@key)/(np.linalg.norm(memory,axis=1)*np.linalg.norm(key))
    rw=softmax(cosine);retrieved=rw@memory
    least=(usage0==usage0.min()).astype(float)
    gate=.25;ww=gate*previous_read+(1-gate)*least
    erased=memory*(1-least[:,None]);updated=erased+ww[:,None]*key
    usage1=.99*usage0+rw+ww
    a.update(lrua_memory=memory,lrua_key=key,lrua_cosine=cosine,lrua_read_weight=rw,
        lrua_read=retrieved,lrua_usage_before=usage0,lrua_previous_read=previous_read,
        lrua_least=least,lrua_write_weight=ww,lrua_after_erase=erased,lrua_memory_after=updated,lrua_usage_after=usage1)
    r['lrua']={'read_weight':rw.tolist(),'read':retrieved.tolist(),'gate_sigmoid_alpha':gate,
        'alpha':float(math.log(gate/(1-gate))),'write_weight':ww.tolist(),'usage_after':usage1.tolist(),
        'note':'Toy has one read head; original MANN uses four and selects at least four locations through the nth-smallest threshold.'}
    a['tc_from1_reach']=reachability([1,2,4,8,16])
    a['tc_from2_reach']=reachability([2,4,8,16,32])
    r['tc_receptive_field']={'from1_last_positions':np.flatnonzero(a['tc_from1_reach'][-1,-1]).tolist(),
        'from2_last_positions':np.flatnonzero(a['tc_from2_reach'][-1,-1]).tolist(),
        'from1_length':int(a['tc_from1_reach'][-1,-1].sum()),'from2_length':int(a['tc_from2_reach'][-1,-1].sum()),
        'convention':'0-based time; final index25. Original p4 loop starts i1 with2**i; our controlled head starts dilation1.'}
    # MANN delayed labels: image and current truth are distinct from the input label.
    a['delayed_image_class']=np.array([0,1,0,1])
    a['delayed_current_truth']=np.eye(2)[a['delayed_image_class']]
    a['delayed_input_label']=np.vstack([np.zeros((1,2)),a['delayed_current_truth'][:-1]])
    # Original source tables, retained with their experiment protocol and row labels.
    a['snail_omniglot_table']=np.array([[98.7,99.9,95.8,98.9],[99.07,99.78,97.64,99.36]])
    a['snail_omniglot_ci']=np.array([[.4,.3,.3,.2],[.16,.09,.30,.18]])
    a['mann_occurrence']=np.array([1,2,3,4,5,10])
    a['mann_vs_lstm']=np.array([[24.4,49.5,55.3,61.,63.6,62.5],[36.4,82.8,91.,92.6,94.9,98.1]])
    # Backprop through the support tokens: query-only CE still differentiates earlier inputs.
    E,_=load_data();t={k:v[:1] for k,v in read_eval_tapes()['dev'].items()}
    x,y=make_input(E,t,1);x.requires_grad_(True)
    model=MemoryHead('lstm',103);logit,tr=model(x,trace=True)
    loss=F.cross_entropy(logit[:,-1],y);loss.backward()
    a.update(lstm_example_input=x.detach().numpy(),lstm_example_target=y.numpy(),lstm_example_logits=logit.detach().numpy(),
        lstm_example_input_gradient=x.grad.numpy(),lstm_example_parameters=flat(model),
        lstm_example_parameter_gradient=flat(model,True))
    for k,v in tr.items():a['lstm_example_'+k]=v.detach().numpy()
    r['lstm_example']={'parameters':spec(model),'seed':103,'loss':float(loss.detach()),
        'support_gradient_norms':np.linalg.norm(x.grad.numpy()[0,:-1],axis=1).tolist(),
        'query_gradient_norm':float(np.linalg.norm(x.grad.numpy()[0,-1]))}
    # Three coordinate checks on the actual automatic gradient at the saved example.
    w=flat(model);g=flat(model,True);ids=np.array([10,2000,len(w)-6]);fd=[]
    for j in ids:
        wp=w.copy();wm=w.copy();wp[j]+=1e-6;wm[j]-=1e-6
        assign(model,wp);lp=float(F.cross_entropy(model(x.detach())[:,-1],y).detach())
        assign(model,wm);lm=float(F.cross_entropy(model(x.detach())[:,-1],y).detach())
        fd.append((lp-lm)/2e-6)
    assign(model,w)
    a.update(lstm_fd_coordinates=ids,lstm_fd=np.array(fd),lstm_autograd_selected=g[ids])
    r['finite_difference']={'coordinates':ids.tolist(),'central':fd,'autograd':g[ids].tolist(),'max_abs':float(np.max(np.abs(np.array(fd)-g[ids])))}
    # Frozen weights, append future tokens; compare prefix predictions before/after.
    future=torch.tensor(np.random.default_rng(280).normal(size=(1,3,37)),dtype=torch.float64)
    causal_results={}
    for method in ('lstm','tc','attention','snail'):
        net=MemoryHead(method,103)
        with torch.no_grad():
            prefix=net(x.detach());both=net(torch.cat([x.detach(),future],1))
            diff=float((prefix-both[:,:x.shape[1]]).abs().max())
            causal_results[method]=diff
            if method in ('attention','snail'):
                p=net(x.detach(),masked=False);b=net(torch.cat([x.detach(),future],1),masked=False)
                causal_results[method+'_unmasked']=float((p-b[:,:x.shape[1]]).abs().max())
    r['causality']=causal_results
    np.savez_compressed(OUT/'mechanisms.npz',**a)
    (OUT/'mechanisms.json').write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(r,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
