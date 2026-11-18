"""Mechanism labs for DLHLP 2020 dependency parsing. CPU; deterministic small inputs."""
from pathlib import Path
import itertools,json,math
import numpy as np
import networkx as nx
import torch
from torch import nn
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/output/dependency-parsing-2020'
NEG=-1e9

def write_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')

def is_tree(heads,single_root=False):
    """heads[0]=0; each real word follows its parent repeatedly to ROOT."""
    n=len(heads)-1
    if any(h<0 or h>n or h==d for d,h in enumerate(heads[1:],1)): return False
    if single_root and sum(h==0 for h in heads[1:])!=1:return False
    for d in range(1,n+1):
        seen=set();cur=d
        while cur!=0:
            if cur in seen:return False
            seen.add(cur);cur=heads[cur]
    return True

def tree_score(scores,heads):
    return float(sum(scores[d,h] for d,h in enumerate(heads[1:],1)))

def mst_decode(scores,single_root=False):
    """Maximum directed arborescence. Matrix rows=dependents, columns=heads.
    For single_root, enumerate the sole child of ROOT and optimize each graph.
    """
    scores=np.asarray(scores,dtype=np.float64);n=len(scores)-1
    greedy=[0]+scores[1:].argmax(axis=1).tolist()
    if is_tree(greedy,single_root):return greedy
    candidates=range(1,n+1) if single_root else [None]
    best=None
    for child in candidates:
        g=nx.DiGraph();g.add_nodes_from(range(n+1))
        for d in range(1,n+1):
            for h in range(n+1):
                if h==d:continue
                if child is not None and ((h==0 and d!=child) or (d==child and h!=0)):continue
                g.add_edge(h,d,weight=float(scores[d,h]))
        tree=nx.maximum_spanning_arborescence(g)
        heads=[0]*(n+1)
        for h,d in tree.edges:heads[d]=h
        value=tree_score(scores,heads)
        key=(value,tuple(-x for x in heads))
        if best is None or key>best[0]:best=(key,heads)
    return best[1]

def enumerate_heads(n):
    for p in itertools.product(*[[h for h in range(n+1) if h!=d] for d in range(1,n+1)]):
        yield [0]+list(p)

def trees_lab():
    lecture=np.array([[NEG,NEG,NEG],[.9,NEG,.3],[.2,.7,NEG]],dtype=float)
    cycle=np.array([[NEG]*4,[2,NEG,5,0],[1,6,NEG,0],[0,0,4,NEG]],dtype=float)
    star=np.array([[NEG]*3,[5,NEG,2.8],[6,4,NEG]],dtype=float)
    outputs={}
    for name,scores in [('lecture',lecture),('cycle',cycle),('root_star',star)]:
        rows=[]
        for heads in enumerate_heads(len(scores)-1):
            if is_tree(heads):
                rows.append({'heads':heads,'score':tree_score(scores,heads),
                             'single_root':is_tree(heads,True)})
        rows.sort(key=lambda x:(-x['score'],x['heads']))
        greedy=[0]+scores[1:].argmax(1).tolist()
        outputs[name]={'scores':scores.tolist(),'all_trees':rows,
                      'greedy':{'heads':greedy,'score':tree_score(scores,greedy),'valid':is_tree(greedy)},
                      'arborescence':mst_decode(scores),
                      'single_root':mst_decode(scores,True)}
    counts=[]
    for n in range(1,6):
        assignments=list(enumerate_heads(n))
        counts.append({'words':n,'assignments':len(assignments),
                       'rooted_trees':sum(is_tree(h) for h in assignments),
                       'single_root_trees':sum(is_tree(h,True) for h in assignments)})
    # Exact enumeration provides the reference for this instructional decoder.
    rng=np.random.default_rng(20261114);comparisons=[]
    for n in [2,3,4]:
        for trial in range(5):
            scores=rng.normal(size=(n+1,n+1));scores[0]=NEG;np.fill_diagonal(scores,NEG)
            for single in [False,True]:
                valid=[h for h in enumerate_heads(n) if is_tree(h,single)]
                exact=max(tree_score(scores,h) for h in valid)
                got=mst_decode(scores,single)
                comparisons.append({'n':n,'trial':trial,'single_root':single,
                                    'enumerated_max':exact,'decoded_score':tree_score(scores,got)})
    outputs.update(counts=counts,enumeration_checks=comparisons)
    # Softmax head normalization adds a constant per dependent to all tree scores.
    x=torch.tensor(cycle,dtype=torch.float64)
    logp=F.log_softmax(x[1:],dim=1).numpy()
    offsets=[]
    for row in outputs['cycle']['all_trees']:
        h=row['heads'];lp=sum(logp[d-1,h[d]] for d in range(1,4))
        offsets.append({'heads':h,'logit_sum':row['score'],'log_probability':float(lp),
                        'difference':float(row['score']-lp)})
    outputs['normalization']=offsets
    return outputs

def biaffine_lab():
    h=torch.tensor([[1.,0.],[0.,1.],[1.,1.]],dtype=torch.float64,requires_grad=True)
    d=torch.tensor([.5,-1.],dtype=torch.float64,requires_grad=True)
    u=torch.tensor([[.2,.4],[-.3,.1]],dtype=torch.float64,requires_grad=True)
    b=torch.tensor([.1,-.2],dtype=torch.float64,requires_grad=True)
    scores=h@u@d+h@b
    target=1;loss=F.cross_entropy(scores[None],torch.tensor([target]))
    scores.retain_grad();loss.backward()
    before={'heads':h.detach().tolist(),'dependent':d.detach().tolist(),'U':u.detach().tolist(),
            'head_bias_vector':b.detach().tolist(),'scores':scores.detach().tolist(),
            'probabilities':scores.detach().softmax(0).tolist(),'gold_head':target,
            'loss':loss.item(),'gradient_scores':scores.grad.tolist(),
            'gradient_U':u.grad.tolist(),'gradient_heads':h.grad.tolist(),
            'gradient_dependent':d.grad.tolist(),'gradient_head_bias':b.grad.tolist()}
    lr=.1
    with torch.no_grad():
        u2=u-lr*u.grad;b2=b-lr*b.grad
        s2=h@u2@d+h@b2
    before.update(step_updates=['U','head_bias_vector'],learning_rate=lr,
                  scores_after=s2.tolist(),
                  loss_after=F.cross_entropy(s2[None],torch.tensor([target])).item())
    z=torch.tensor([2.,1.,-2.],dtype=torch.float64)
    before['semantic']={'logits':z.tolist(),'softmax':z.softmax(0).tolist(),
                        'sigmoid':z.sigmoid().tolist(),'sigmoid_positive_indices':[0,1]}
    return before

def normalization_lab():
    # Same raw transition scores; two complete paths through A, one through B.
    logits=torch.tensor([3.,2.,0.],dtype=torch.float64,requires_grad=True)
    local=torch.stack([.5*torch.softmax(logits[:2],0)[0],
                       .5*torch.softmax(logits[:2],0)[1],logits[2]*0+.5])
    glob=logits.softmax(0);gold=0
    llocal=-torch.log(local[gold]);lglobal=-torch.log(glob[gold])
    gl=torch.autograd.grad(llocal,logits,retain_graph=True)[0]
    gg=torch.autograd.grad(lglobal,logits)[0]
    return {'paths':['A→x','A→y','B→z'],'first_step_logits':[0,0],
            'completion_logits':logits.detach().tolist(),'local':local.detach().tolist(),
            'global':glob.detach().tolist(),'local_winner':int(local.argmax()),
            'global_winner':int(glob.argmax()),'gold_path':gold,
            'local_loss':llocal.item(),'global_loss':lglobal.item(),
            'local_gradient_completions':gl.tolist(),'global_gradient_completions':gg.tolist(),
            'scope':'A fixed-score finite example; the expressivity theorem assumes restricted input lookahead.'}

def arc_standard(heads,labels=None):
    n=len(heads)-1;stack=[0];buffer=list(range(1,n+1));arcs=[];trace=[]
    labels=labels or ['root']+['dep']*n
    children={h:{d for d in range(1,n+1) if heads[d]==h} for h in range(n+1)}
    def complete(w):return children[w].issubset({d for _,d in arcs})
    while buffer or len(stack)>1:
        before={'step':len(trace)+1,'stack_before':stack.copy(),'buffer_before':buffer.copy()}
        action=None;new=None
        if len(stack)>=2:
            low,top=stack[-2:]
            if low!=0 and heads[low]==top and complete(low):
                action='LEFT_ARC';new=(top,low);stack.pop(-2)
            elif heads[top]==low and complete(top):
                # Final ROOT arc requires all words already shifted/reduced.
                if low!=0 or (not buffer and len(stack)==2):
                    action='RIGHT_ARC';new=(low,top);stack.pop()
        if action is None:
            if buffer:action='SHIFT';stack.append(buffer.pop(0))
            else:return {'complete':False,'trace':trace,'blocked_stack':stack,'arcs':arcs}
        if new:arcs.append(new)
        before.update(action=action,label=labels[new[1]] if new else None,
                      added_arc=list(new) if new else None,stack_after=stack.copy(),
                      buffer_after=buffer.copy())
        trace.append(before)
    return {'complete':True,'trace':trace,'arcs':arcs}

def stack_pointer(heads):
    """Oracle DFS trace: left children near-to-far, then right near-to-far.
    This table includes the final ROOT self-pointer/pop operation.
    """
    n=len(heads)-1;children={}
    for h in range(n+1):
        left=sorted([d for d in range(1,n+1) if heads[d]==h and d<h],reverse=True)
        right=sorted([d for d in range(1,n+1) if heads[d]==h and d>h])
        children[h]=left+right
    stack=[0];available=set(range(1,n+1));trace=[];arcs=[];last={}
    while stack:
        h=stack[-1];remaining=[d for d in children[h] if d in available]
        choice=remaining[0] if remaining else h
        before={'step':len(trace)+1,'stack_before':stack.copy(),'head':h,'choice':choice,
                'available_before':sorted(available),'grandparent':stack[-2] if len(stack)>1 else None,
                'previous_sibling':last.get(h)}
        if choice==h:stack.pop();action='POP'
        else:
            available.remove(choice);arcs.append((h,choice));last[h]=choice;stack.append(choice);action='PUSH_CHILD'
        before.update(action=action,stack_after=stack.copy(),available_after=sorted(available))
        trace.append(before)
    return {'trace':trace,'arcs':arcs,'complete':not available}

def transitions_lab():
    words=['ROOT','I','want','to','study','a','PhD']
    heads=[0,2,0,4,2,6,4];labels=['root','nsubj','root','mark','xcomp','det','obj']
    nonproj=[0,2,0,1,2]
    # Persistent stack LSTM: popping changes the state pointer, then pushing C extends A.
    torch.manual_seed(1705);cell=nn.LSTMCell(2,2).double()
    a=torch.tensor([[.2,-.5]],dtype=torch.float64)
    b=torch.tensor([[.7,.1]],dtype=torch.float64)
    c=torch.tensor([[-.1,.8]],dtype=torch.float64)
    z=(torch.zeros(1,2,dtype=torch.float64),torch.zeros(1,2,dtype=torch.float64))
    with torch.no_grad():
        ha=cell(a,z);hab=cell(b,ha);hac=cell(c,ha);habc=cell(c,hab)
    return {'words':words,'heads':heads,'labels':labels,
            'arc_standard':arc_standard(heads,labels),'stack_pointer':stack_pointer(heads),
            'nonprojective':{'heads':nonproj,'crossing_arcs':[[1,3],[2,4]],
                'arc_standard':arc_standard(nonproj),'stack_pointer':stack_pointer(nonproj)},
            'stack_lstm':{'inputs':[a.tolist(),b.tolist(),c.tolist()],
                'weights':{k:v.tolist() for k,v in cell.state_dict().items()},
                'after_A':ha[0].tolist(),'after_AB':hab[0].tolist(),
                'pop_then_C':hac[0].tolist(),'without_pop_ABC':habc[0].tolist(),
                'state_after_pop_equals_after_A':True}}

def run_mechanisms():
    OUT.mkdir(parents=True,exist_ok=True)
    data={'trees':trees_lab(),'biaffine':biaffine_lab(),'normalization':normalization_lab(),
          'transitions':transitions_lab()}
    write_json(OUT/'mechanisms.json',data)
    return data

if __name__=='__main__':
    d=run_mechanisms()
    print(json.dumps({'counts':d['trees']['counts'],'biaffine_loss':d['biaffine']['loss'],
                      'after':d['biaffine']['loss_after'],'arc_steps':len(d['transitions']['arc_standard']['trace']),
                      'pointer_steps':len(d['transitions']['stack_pointer']['trace'])}))
