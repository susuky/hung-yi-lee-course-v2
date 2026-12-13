"""Small, fully specified recurrent computations for Fall 2015 RNN lectures.

All state vectors are one-dimensional column-vector representations.
Matrices multiply on the left. Fixed examples use float64. This module contains
a small explicit reverse-mode engine so every saved gate and state derivative
can be inspected without an external automatic-differentiation package.
"""
from __future__ import annotations
import itertools
import math
from collections import OrderedDict
import numpy as np

def array(x): return np.asarray(x, dtype=np.float64)
def sigmoid(x):
    x=array(x)
    return np.exp(-np.logaddexp(0.,-x))
def softmax(x):
    x=array(x); e=np.exp(x-np.max(x,axis=-1,keepdims=True))
    return e/e.sum(axis=-1,keepdims=True)
def logsumexp(x):
    x=array(x);m=np.max(x)
    return float(m+np.log(np.exp(x-m).sum()))
def first_argmax(x,atol=0.):
    x=array(x);return int(np.flatnonzero(x>=x.max()-atol)[0])
def jsonable(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {str(k):jsonable(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [jsonable(v) for v in x]
    return x

def _unbroadcast(g,shape):
    g=array(g)
    while g.ndim>len(shape):g=g.sum(axis=0)
    for i,n in enumerate(shape):
        if n==1 and g.shape[i]!=1:g=g.sum(axis=i,keepdims=True)
    return g.reshape(shape)

class Tensor:
    """Each parent edge stores its local vector-Jacobian product."""
    __array_priority__=1000
    def __init__(self,value,parents=(),name=''):
        self.value=array(value);self.parents=tuple(parents);self.name=name
        self.grad=np.zeros_like(self.value)
    @property
    def shape(self):return self.value.shape
    def __add__(self,other):
        b=tensor(other)
        return Tensor(self.value+b.value,[(self,lambda g:_unbroadcast(g,self.shape)),(b,lambda g:_unbroadcast(g,b.shape))])
    __radd__=__add__
    def __neg__(self):return Tensor(-self.value,[(self,lambda g:-g)])
    def __sub__(self,b):return self+-tensor(b)
    def __rsub__(self,b):return tensor(b)+-self
    def __mul__(self,other):
        b=tensor(other)
        return Tensor(self.value*b.value,[(self,lambda g:_unbroadcast(g*b.value,self.shape)),(b,lambda g:_unbroadcast(g*self.value,b.shape))])
    __rmul__=__mul__
    def __truediv__(self,other):return self*tensor(other).power(-1)
    def __rtruediv__(self,other):return tensor(other)*self.power(-1)
    def __matmul__(self,other):
        b=tensor(other);a=self
        def ga(g):
            if a.value.ndim==2 and b.value.ndim==1:return np.outer(g,b.value)
            if a.value.ndim==2 and b.value.ndim==2:return g@b.value.T
            if a.value.ndim==1 and b.value.ndim==1:return g*b.value
            return g@b.value.T
        def gb(g):
            if a.value.ndim==2:return a.value.T@g
            if b.value.ndim==1:return g*a.value
            return np.outer(a.value,g)
        return Tensor(a.value@b.value,[(a,ga),(b,gb)])
    def __getitem__(self,index):
        def back(g):
            out=np.zeros_like(self.value);np.add.at(out,index,g);return out
        return Tensor(self.value[index],[(self,back)])
    def sum(self):
        return Tensor(self.value.sum(),[(self,lambda g:np.ones_like(self.value)*g)])
    def power(self,n):
        return Tensor(self.value**n,[(self,lambda g:g*n*self.value**(n-1))])
    def exp(self):
        y=np.exp(self.value);return Tensor(y,[(self,lambda g:g*y)])
    def log(self):
        return Tensor(np.log(self.value),[(self,lambda g:g/self.value)])
    def tanh(self):
        y=np.tanh(self.value);return Tensor(y,[(self,lambda g:g*(1-y*y))])
    def sigmoid(self):
        y=sigmoid(self.value);return Tensor(y,[(self,lambda g:g*y*(1-y))])
    def relu(self):
        y=np.maximum(0.,self.value);return Tensor(y,[(self,lambda g:g*(self.value>0.))])
    def detach(self):return Tensor(self.value.copy(),name=self.name+'_detached')
    @property
    def T(self):return Tensor(self.value.T,[(self,lambda g:g.T)])
    def backward(self,seed=None):
        order=[];seen=set()
        def visit(a):
            if id(a) in seen:return
            seen.add(id(a))
            for p,_ in a.parents:visit(p)
            order.append(a)
        visit(self)
        for a in order:a.grad=np.zeros_like(a.value)
        self.grad=np.ones_like(self.value) if seed is None else array(seed)
        for a in reversed(order):
            for p,vjp in a.parents:p.grad+=vjp(a.grad)
        return order

def tensor(x):return x if isinstance(x,Tensor) else Tensor(x)
def concatenate(xs):
    xs=[tensor(x) for x in xs];sizes=np.cumsum([0]+[len(x.value) for x in xs])
    return Tensor(np.concatenate([x.value for x in xs]),
      [(x,lambda g,a=int(sizes[i]),b=int(sizes[i+1]):g[a:b]) for i,x in enumerate(xs)])
def ce(logits,target):
    v=logits.value;m=float(v.max())
    return ((logits-m).exp().sum().log()+m)-logits[int(target)]
def probabilities(logits):return softmax(logits.value)
def variables(params):return OrderedDict((k,Tensor(v,name=k)) for k,v in params.items())
def activate(x,kind):
    if kind=='tanh':return x.tanh()
    if kind=='sigmoid':return x.sigmoid()
    if kind=='relu':return x.relu()
    if kind=='identity':return x
    raise ValueError(kind)

def _finish(P,X,steps,initial,targets,weights,reduction):
    losses=[]
    if targets is not None:
        for t,(s,y) in enumerate(zip(steps,targets)):
            losses.append(ce(s['logits'],y)*float(weights[t]))
    denom=1.
    if reduction=='mean':
        denom=float(np.sum(weights))
    elif reduction!='sum':raise ValueError(reduction)
    loss=sum(losses,Tensor(0.))/denom if losses else None
    return {'parameters':P,'inputs':X,'steps':steps,'initial':initial,
      'losses':losses,'loss':loss,'denominator':denom,'weights':array(weights)}

def vanilla_graph(X,params,h_initial,targets=None,activation='tanh',
                  loss_weights=None,reduction='sum',detach_before=()):
    P=variables(params);X=[Tensor(x,name=f'x{t}')for t,x in enumerate(X)]
    h=tensor(h_initial);initial={'h':h};steps=[]
    weights=np.ones(len(X)) if loss_weights is None else array(loss_weights)
    for t,x in enumerate(X):
        if t in detach_before:h=h.detach()
        hp=h;z=P['Wx']@x+P['Wh']@hp+P['b'];h=activate(z,activation)
        logits=P['Wy']@h+P['by']
        steps.append({'x':x,'h_previous':hp,'z':z,'h':h,'logits':logits})
    return _finish(P,X,steps,initial,targets,weights,reduction)

def lstm_graph(X,params,h_initial,c_initial,targets=None,peephole=False,
               coupled=False,loss_weights=None,reduction='sum',detach_before=()):
    P=variables(params);X=[Tensor(x,name=f'x{t}')for t,x in enumerate(X)]
    h=tensor(h_initial);c=tensor(c_initial);initial={'h':h,'c':c};steps=[]
    H=len(h.value);weights=np.ones(len(X)) if loss_weights is None else array(loss_weights)
    for t,x in enumerate(X):
        if t in detach_before:h=h.detach();c=c.detach()
        hp,cp=h,c;z=P['Wx']@x+P['Wh']@hp+P['b']
        if coupled:
            zf,zg,zo=z[:H],z[H:2*H],z[2*H:3*H]
            f=zf.sigmoid();i=1.-f;g=zg.tanh()
            zi=None
        else:
            zi,zf,zg,zo=z[:H],z[H:2*H],z[2*H:3*H],z[3*H:]
            if peephole:zi=zi+P['pi']*cp;zf=zf+P['pf']*cp
            i=zi.sigmoid();f=zf.sigmoid();g=zg.tanh()
        old=f*cp;new=i*g;c=old+new
        if peephole:zo=zo+P['po']*c
        o=zo.sigmoid();cell_output=c.tanh();h=o*cell_output
        logits=P['Wy']@h+P['by']
        s={'x':x,'h_previous':hp,'c_previous':cp,'affine':z,'zf':zf,'zg':zg,
           'zo':zo,'i':i,'f':f,'g':g,'o':o,'old_cell_term':old,
           'new_cell_term':new,'c':c,'tanh_c':cell_output,'h':h,'logits':logits}
        if zi is not None:s['zi']=zi
        steps.append(s)
    return _finish(P,X,steps,initial,targets,weights,reduction)

def gru_graph(X,params,h_initial,targets=None,convention='keep',reset='before',
              loss_weights=None,reduction='sum',detach_before=()):
    P=variables(params);X=[Tensor(x,name=f'x{t}')for t,x in enumerate(X)]
    h=tensor(h_initial);initial={'h':h};steps=[];H=len(h.value)
    weights=np.ones(len(X)) if loss_weights is None else array(loss_weights)
    for t,x in enumerate(X):
        if t in detach_before:h=h.detach()
        hp=h;zr=P['Wx'][:H]@x+P['Wh'][:H]@hp+P['b'][:H]
        zz=P['Wx'][H:2*H]@x+P['Wh'][H:2*H]@hp+P['b'][H:2*H]
        r=zr.sigmoid();z=zz.sigmoid()
        reset_input=r*hp
        recurrent=P['Wh'][2*H:]@reset_input if reset=='before' else r*(P['Wh'][2*H:]@hp)
        zn=P['Wx'][2*H:]@x+recurrent+P['b'][2*H:];n=zn.tanh()
        keep=z if convention=='keep' else 1.-z
        old=keep*hp;new=(1.-keep)*n;h=old+new
        logits=P['Wy']@h+P['by']
        steps.append({'x':x,'h_previous':hp,'zr':zr,'zz':zz,'r':r,'z':z,
          'reset_input':reset_input,'recurrent_candidate':recurrent,'zn':zn,
          'candidate':n,'old_term':old,'new_term':new,'h':h,'logits':logits})
    return _finish(P,X,steps,initial,targets,weights,reduction)

def scrn_graph(X,params,h_initial,s_initial,alpha=.95,targets=None,
               adaptive=False,loss_weights=None,reduction='sum',detach_before=()):
    P=variables(params);X=[Tensor(x,name=f'x{t}')for t,x in enumerate(X)]
    h=tensor(h_initial);s=tensor(s_initial);initial={'h':h,'s':s};steps=[]
    q=P['beta'].sigmoid() if adaptive else tensor(alpha)
    weights=np.ones(len(X)) if loss_weights is None else array(loss_weights)
    for t,x in enumerate(X):
        if t in detach_before:h=h.detach();s=s.detach()
        hp,sp=h,s;projected=P['B']@x;s=q*sp+(1.-q)*projected
        z=P['A']@x+P['R']@hp+P['P']@s+P['bh'];h=z.sigmoid()
        logits=P['U']@h+P['V']@s+P['by']
        steps.append({'x':x,'h_previous':hp,'s_previous':sp,'decay':q,
          'input_context':projected,'s':s,'z':z,'h':h,'logits':logits})
    return _finish(P,X,steps,initial,targets,weights,reduction)

def evaluate_graph(graph,backward=True):
    loss=graph['loss']
    if backward and loss is not None:loss.backward()
    steps=[]
    for i,s in enumerate(graph['steps']):
        q={'time':i,'forward':{k:v.value for k,v in s.items()}}
        q['forward']['probabilities']=probabilities(s['logits'])
        q['forward']['prediction']=first_argmax(q['forward']['probabilities'])
        if backward and loss is not None:q['backward']={k:v.grad for k,v in s.items() if k!='x'}
        steps.append(q)
    result={'loss':None if loss is None else loss.value,
      'loss_terms':[x.value for x in graph['losses']],'denominator':graph['denominator'],
      'steps':steps,'parameter_gradients':{k:p.grad for k,p in graph['parameters'].items()},
      'input_gradients':[x.grad for x in graph['inputs']],
      'initial_gradients':{k:p.grad for k,p in graph['initial'].items()},
      'parameter_count':sum(p.value.size for p in graph['parameters'].values())}
    if not backward or loss is None:
        for key in ['parameter_gradients','input_gradients','initial_gradients']:result.pop(key)
    return jsonable(result)

def jacobian(output,input_node):
    out=tensor(output);rows=[]
    for i in range(out.value.size):
        seed=np.zeros_like(out.value);seed.flat[i]=1.
        input_node.grad=np.zeros_like(input_node.value)
        out.backward(seed);rows.append(input_node.grad.copy().ravel())
    return np.array(rows).reshape(out.shape+input_node.shape)

def ctc_collapse(path,blank=0):
    collapsed=[]
    for i,a in enumerate(path):
        if (i==0 or a!=path[i-1]) and a!=blank:collapsed.append(int(a))
    return collapsed

def ctc_exact(probabilities_,target,blank=0):
    p=array(probabilities_);T,K=p.shape;target=list(target)
    extended=[blank]
    for c in target:extended +=[c,blank]
    S=len(extended);alpha=np.zeros((T,S));beta=np.zeros((T,S))
    alpha[0,0]=p[0,blank]
    if S>1:alpha[0,1]=p[0,extended[1]]
    def predecessors(s):
        out=[s]
        if s>0:out.append(s-1)
        if s>1 and extended[s]!=blank and extended[s]!=extended[s-2]:out.append(s-2)
        return out
    for t in range(1,T):
        for s in range(S):alpha[t,s]=p[t,extended[s]]*sum(alpha[t-1,j]for j in predecessors(s))
    end=[S-1] if S==1 else [S-2,S-1]
    beta[-1,end]=1.
    for t in reversed(range(T-1)):
        for s in range(S):
            beta[t,s]=sum(p[t+1,extended[j]]*beta[t+1,j] for j in range(S) if s in predecessors(j))
    mass=float(alpha[-1,end].sum());posterior=np.zeros_like(p);state_posterior=alpha*beta/mass
    for s,c in enumerate(extended):posterior[:,c]+=state_posterior[:,s]
    paths=[];enumerated=0.
    for path in itertools.product(range(K),repeat=T):
        val=float(np.prod([p[t,c]for t,c in enumerate(path)]));collapse=ctc_collapse(path,blank);match=collapse==target
        paths.append({'path':path,'collapsed':collapse,'probability':val,'target_match':match})
        if match:enumerated+=val
    return jsonable({'extended':extended,'alpha':alpha,'beta_excludes_current_emission':beta,
      'state_posterior':state_posterior,'symbol_posterior':posterior,'target_mass':mass,
      'enumerated_mass':enumerated,'nll':-math.log(mass),'logit_gradient':p-posterior,
      'all_paths':paths,'target_path_count':sum(x['target_match']for x in paths)})

def clip_gradient(g,threshold,kind='global'):
    g=array(g);norm=float(np.linalg.norm(g))
    if kind=='global':
        factor=min(1.,threshold/norm) if norm else 1.;clipped=g*factor
    elif kind=='coordinate':
        clipped=np.clip(g,-threshold,threshold);factor=None
    else:raise ValueError(kind)
    return {'gradient':g,'norm':norm,'factor':factor,'clipped':clipped,
      'clipped_norm':float(np.linalg.norm(clipped))}

def flatten_parameters(p):
    return np.concatenate([array(v).ravel()for v in p.values()])
def parameter_layout(p):
    start=0;rows=[]
    for k,v in p.items():
        a=array(v);rows.append({'name':k,'shape':list(a.shape),'start':start,'stop':start+a.size})
        start+=a.size
    return rows

def five_point(function,x,step=1e-5):
    x=array(x);g=np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        e=np.zeros_like(x);e[idx]=step
        g[idx]=(-function(x+2*e)+8*function(x+e)-8*function(x-e)+function(x-2*e))/(12*step)
    return g
