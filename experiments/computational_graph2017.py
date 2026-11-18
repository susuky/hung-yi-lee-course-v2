"""Computational graph lesson: explicit NumPy reverse AD, MLP, shared RNN and HVP.
All arrays are float64. W rows are output coordinates, matching the lecture.
Run with the project's Torch environment; all training uses this NumPy engine.
"""
from __future__ import annotations
import argparse, itertools, json, platform, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/computational-graph-2017"

def unbroadcast(g, shape):
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and g.shape[axis] != 1:
            g = g.sum(axis=axis, keepdims=True)
    return g.reshape(shape)

class Tensor:
    """A value plus incoming edges; each edge stores a local VJP."""
    def __init__(self, data, parents=(), name="", op="leaf"):
        self.data = np.asarray(data, dtype=np.float64)
        self.parents = tuple(parents)
        self.grad = np.zeros_like(self.data)
        self.name, self.op = name, op

    @staticmethod
    def as_tensor(x):
        return x if isinstance(x, Tensor) else Tensor(x)

    def __add__(self, other):
        a, b = self, Tensor.as_tensor(other)
        return Tensor(a.data + b.data, [
            (a, lambda g: unbroadcast(g, a.data.shape)),
            (b, lambda g: unbroadcast(g, b.data.shape))], op="add")

    __radd__ = __add__

    def __mul__(self, other):
        a, b = self, Tensor.as_tensor(other)
        return Tensor(a.data * b.data, [
            (a, lambda g: unbroadcast(g * b.data, a.data.shape)),
            (b, lambda g: unbroadcast(g * a.data, b.data.shape))], op="mul")

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-Tensor.as_tensor(other))

    def __rsub__(self, other):
        return Tensor.as_tensor(other) + (-self)

    def __truediv__(self, other):
        return self * (1.0 / float(other))

    def __matmul__(self, other):
        a, b = self, Tensor.as_tensor(other)
        return Tensor(a.data @ b.data, [
            (a, lambda g: g @ b.data.T),
            (b, lambda g: a.data.T @ g)], op="matmul")

    @property
    def T(self):
        return Tensor(self.data.T, [(self, lambda g: g.T)], op="transpose")

    def sum(self, axis=None, keepdims=False):
        a = self
        def pull(g):
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            return np.broadcast_to(g, a.data.shape)
        return Tensor(self.data.sum(axis=axis, keepdims=keepdims),
                      [(self, pull)], op="sum")

    def mean(self):
        return self.sum() / self.data.size

    def exp(self):
        v = np.exp(self.data)
        return Tensor(v, [(self, lambda g: g * v)], op="exp")

    def log(self):
        return Tensor(np.log(self.data),
                      [(self, lambda g: g / self.data)], op="log")

    def tanh(self):
        v = np.tanh(self.data)
        return Tensor(v, [(self, lambda g: g * (1.0-v*v))], op="tanh")

    def logsumexp(self, axis=1, keepdims=True):
        m = self.data.max(axis=axis, keepdims=True)
        e = np.exp(self.data-m)
        p = e/e.sum(axis=axis, keepdims=True)
        v = m + np.log(e.sum(axis=axis, keepdims=True))
        if not keepdims:
            v = np.squeeze(v, axis=axis)
        def pull(g):
            if not keepdims:
                g = np.expand_dims(g, axis)
            return g*p
        return Tensor(v, [(self, pull)], op="logsumexp")

    def backward(self, seed=None):
        order, seen = [], set()
        def visit(node):
            if id(node) in seen:
                return
            seen.add(id(node))
            for parent, _ in node.parents:
                visit(parent)
            order.append(node)
        visit(self)
        for node in order:
            node.grad = np.zeros_like(node.data)
        self.grad = np.ones_like(self.data) if seed is None else np.asarray(seed, dtype=np.float64)
        for node in reversed(order):
            for parent, pullback in node.parents:
                parent.grad += pullback(node.grad)
        return order

def ce(logits, labels):
    target = np.eye(logits.data.shape[1])[np.asarray(labels)]
    return (logits.logsumexp() - (logits*target).sum(axis=1, keepdims=True)).mean()

def softmax(z):
    e = np.exp(z-z.max(axis=-1, keepdims=True))
    return e/e.sum(axis=-1, keepdims=True)

def cross_entropy_np(z, labels):
    m = z.max(axis=1)
    return float(np.mean(m + np.log(np.exp(z-m[:, None]).sum(axis=1))
                         - z[np.arange(len(z)), labels]))

MLP_SHAPES = [(8,2), (8,), (3,8), (3,)]
RNN_SHAPES = [(8,2), (8,8), (8,), (2,8), (2,)]

def unpack(theta, shapes):
    arrays, pos = [], 0
    for shape in shapes:
        n = int(np.prod(shape))
        arrays.append(np.asarray(theta[pos:pos+n]).reshape(shape))
        pos += n
    return arrays

def flat(arrays):
    return np.concatenate([np.asarray(a).ravel() for a in arrays])

def mlp_init(seed):
    rng = np.random.default_rng(seed)
    return flat([rng.normal(0, 0.8, (8,2)), np.zeros(8),
                 rng.normal(0, 0.35, (3,8)), np.zeros(3)])

def mlp_graph(theta, x, y):
    p = [Tensor(a, name=n) for a,n in zip(unpack(theta, MLP_SHAPES),
                                         ["W1","b1","W2","b2"])]
    W1,b1,W2,b2 = p
    z1 = Tensor(x, name="X") @ W1.T + b1
    a1 = z1.tanh()
    z2 = a1 @ W2.T + b2
    loss = ce(z2, y)
    return loss, p, {"z1":z1, "a1":a1, "z2":z2}

def mlp_np(theta, x):
    W1,b1,W2,b2 = unpack(theta, MLP_SHAPES)
    a = np.tanh(x@W1.T+b1)
    return a@W2.T+b2

def mlp_manual(theta, x, y):
    W1,b1,W2,b2 = unpack(theta, MLP_SHAPES)
    z1 = x@W1.T+b1
    a = np.tanh(z1)
    z2 = a@W2.T+b2
    p = softmax(z2)
    d2 = (p-np.eye(3)[y])/len(x)
    d1 = (d2@W2)*(1-a*a)
    grad = flat([d1.T@x, d1.sum(0), d2.T@a, d2.sum(0)])
    return cross_entropy_np(z2,y), grad

def mlp_hvp_manual(theta, direction, x, y):
    """Forward directional derivatives of the ordinary backward equations."""
    W1,b1,W2,b2 = unpack(theta, MLP_SHAPES)
    V1,vb1,V2,vb2 = unpack(direction, MLP_SHAPES)
    z1 = x@W1.T+b1
    a = np.tanh(z1)
    rz1 = x@V1.T+vb1
    ra = (1-a*a)*rz1
    z2 = a@W2.T+b2
    rz2 = ra@W2.T+a@V2.T+vb2
    p = softmax(z2)
    rp = p*(rz2-(p*rz2).sum(1,keepdims=True))
    d2 = (p-np.eye(3)[y])/len(x)
    rd2 = rp/len(x)
    da = d2@W2
    rda = rd2@W2+d2@V2
    d1 = da*(1-a*a)
    rd1 = rda*(1-a*a)-2*da*a*ra
    return flat([rd1.T@x, rd1.sum(0),
                 rd2.T@a+d2.T@ra, rd2.sum(0)])

def make_rings():
    result = {}
    for key, seed, n in [("train",19073,80), ("validation",19074,40), ("test",19075,200)]:
        rng = np.random.default_rng(seed)
        y = np.repeat(np.arange(3), n)
        radius = np.repeat([0.4,1.2,2.0],n)+rng.normal(0,0.08,3*n)
        angle = rng.uniform(0,2*np.pi,3*n)
        x = np.c_[radius*np.cos(angle),radius*np.sin(angle)]
        perm = rng.permutation(len(y))
        result[key+"_x"] = x[perm]
        result[key+"_y"] = y[perm]
    mean = result["train_x"].mean(0)
    scale = result["train_x"].std(0)
    for key in ["train","validation","test"]:
        result[key+"_raw_x"] = result[key+"_x"].copy()
        result[key+"_x"] = (result[key+"_x"]-mean)/scale
    result["mean"],result["scale"] = mean,scale
    return result

def parity_data(length):
    bits = np.array(list(itertools.product([0,1],repeat=length)), dtype=np.int64)
    return np.eye(2)[bits], (np.cumsum(bits,axis=1)%2).astype(np.int64)

def rnn_init(seed):
    rng = np.random.default_rng(seed)
    q,_ = np.linalg.qr(rng.normal(size=(8,8)))
    return flat([rng.normal(0,0.5,(8,2)),0.8*q,np.zeros(8),
                 rng.normal(0,0.4,(2,8)),np.zeros(2)])

def rnn_graph(theta, x, y, detach=False):
    p = [Tensor(a,name=n) for a,n in zip(unpack(theta,RNN_SHAPES),
          ["Wi","Wh","bh","Wo","bo"])]
    Wi,Wh,bh,Wo,bo=p
    h=Tensor(np.zeros((len(x),8)))
    losses,states,logits=[],[],[]
    for t in range(x.shape[1]):
        if detach:
            h=Tensor(h.data.copy(),name=f"detached_h{t}")
        h=(Tensor(x[:,t])@Wi.T+h@Wh.T+bh).tanh()
        z=h@Wo.T+bo
        losses.append(ce(z,y[:,t]))
        states.append(h)
        logits.append(z)
    loss=sum(losses)/len(losses)
    return loss,p,states,logits

def rnn_np(theta,x):
    Wi,Wh,bh,Wo,bo=unpack(theta,RNN_SHAPES)
    h=np.zeros((len(x),8))
    hs,zs=[],[]
    for t in range(x.shape[1]):
        h=np.tanh(x[:,t]@Wi.T+h@Wh.T+bh)
        hs.append(h.copy())
        zs.append(h@Wo.T+bo)
    return np.stack(zs,1),np.stack(hs,1)

def rnn_metrics(theta,x,y):
    z,h=rnn_np(theta,x)
    pred=z.argmax(2)
    return {"loss":cross_entropy_np(z.reshape(-1,2),y.reshape(-1)),
            "accuracy":float((pred==y).mean()),
            "last_accuracy":float((pred[:,-1]==y[:,-1]).mean()),
            "per_step_accuracy":(pred==y).mean(0).tolist()}

def rnn_manual(theta,x,y,detach=False):
    Wi,Wh,bh,Wo,bo=unpack(theta,RNN_SHAPES)
    z,hs=rnn_np(theta,x)
    prob=softmax(z)
    dz=(prob-np.eye(2)[y])/(len(x)*x.shape[1])
    grad=[np.zeros_like(a) for a in [Wi,Wh,bh,Wo,bo]]
    carry=np.zeros((len(x),8))
    for t in range(x.shape[1]-1,-1,-1):
        h=hs[:,t]
        prev=hs[:,t-1] if t else np.zeros_like(h)
        grad[3]+=dz[:,t].T@h
        grad[4]+=dz[:,t].sum(0)
        d=(dz[:,t]@Wo+carry)*(1-h*h)
        grad[0]+=d.T@x[:,t]
        grad[1]+=d.T@prev
        grad[2]+=d.sum(0)
        carry=np.zeros_like(d) if detach else d@Wh
    return cross_entropy_np(z.reshape(-1,2),y.reshape(-1)),flat(grad)

def adam(theta,grad,m,v,step,lr):
    m=0.9*m+0.1*grad
    v=0.999*v+0.001*grad*grad
    theta=theta-lr*(m/(1-0.9**step))/(np.sqrt(v/(1-0.999**step))+1e-8)
    return theta,m,v

def train_mlp(seed,steps=1000,data=None,path=None):
    data=make_rings() if data is None else data
    theta=mlp_init(seed)
    m,v=np.zeros_like(theta),np.zeros_like(theta)
    rng=np.random.default_rng(seed+10000)
    weights=[theta.copy()]; grads=[]; losses=[]; batches=[]; metrics=[]; checks=[]
    def evaluate(step):
        row={"step":step}
        for split in ["train","validation","test"]:
            z=mlp_np(theta,data[split+"_x"])
            row[split+"_loss"]=cross_entropy_np(z,data[split+"_y"])
            row[split+"_accuracy"]=float((z.argmax(1)==data[split+"_y"]).mean())
        row["full_train_gradient_norm"]=float(np.linalg.norm(
            mlp_manual(theta,data["train_x"],data["train_y"])[1]))
        return row
    metrics.append(evaluate(0))
    for step in range(1,steps+1):
        idx=rng.integers(0,len(data["train_y"]),60)
        loss,pars,_=mlp_graph(theta,data["train_x"][idx],data["train_y"][idx])
        loss.backward()
        grad=flat([p.grad for p in pars])
        if step in [1,steps//2,steps]:
            lv,gv=mlp_manual(theta,data["train_x"][idx],data["train_y"][idx])
            checks.append({"step":step,"loss_abs":abs(lv-float(loss.data)),
                           "gradient_max_abs":float(np.max(np.abs(gv-grad)))})
        losses.append(float(loss.data));grads.append(grad.copy());batches.append(idx)
        theta,m,v=adam(theta,grad,m,v,step,0.02)
        weights.append(theta.copy())
        if step%50==0 or step==steps:
            metrics.append(evaluate(step))
    report={"task":"three_rings","seed":seed,"steps":steps,"parameters":51,
            "batch_size":60,"learning_rate":0.02,"optimizer":"Adam",
            "betas":[0.9,0.999],"epsilon":1e-8,
            "selection":"final fixed-step checkpoint","metrics":metrics,"checks":checks}
    arrays={"weights":np.array(weights),"gradients":np.array(grads),
            "batch_indices":np.array(batches),"batch_losses":np.array(losses),
            "m_final":m,"v_final":v}
    for split in ["train","validation","test"]:
        arrays[split+"_logits"]=mlp_np(theta,data[split+"_x"])
    if path:
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path.with_suffix(".npz"),**arrays)
        path.with_suffix(".json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report,arrays

def train_rnn(seed,steps=2000,detach=False,path=None):
    x,y=parity_data(5)
    xe,ye=parity_data(8)
    theta=rnn_init(seed)
    m,v=np.zeros_like(theta),np.zeros_like(theta)
    weights=[theta.copy()];grads=[];losses=[];metrics=[];checks=[]
    def evaluate(step):
        return {"step":step,"train":rnn_metrics(theta,x,y),
                "length8":rnn_metrics(theta,xe,ye),
                "full_gradient_norm":float(np.linalg.norm(rnn_manual(theta,x,y)[1]))}
    metrics.append(evaluate(0))
    for step in range(1,steps+1):
        loss,pars,_,_=rnn_graph(theta,x,y,detach=detach)
        loss.backward()
        grad=flat([p.grad for p in pars])
        if step in [1,steps//2,steps]:
            lv,gv=rnn_manual(theta,x,y,detach=detach)
            checks.append({"step":step,"loss_abs":abs(lv-float(loss.data)),
                           "gradient_max_abs":float(np.max(np.abs(gv-grad)))})
        losses.append(float(loss.data));grads.append(grad.copy())
        theta,m,v=adam(theta,grad,m,v,step,0.02)
        weights.append(theta.copy())
        if step%50==0 or step==steps:
            metrics.append(evaluate(step))
    report={"task":"running_parity","seed":seed,"steps":steps,"parameters":106,
            "detached_state_each_step":detach,"training_length":5,"training_sequences":32,
            "evaluation_length":8,"evaluation_sequences":256,
            "loss_reduction":"mean over all batch and time coordinates",
            "learning_rate":0.02,"optimizer":"Adam","betas":[0.9,0.999],"epsilon":1e-8,
            "selection":"final fixed-step checkpoint","metrics":metrics,"checks":checks}
    z,h=rnn_np(theta,x);ze,he=rnn_np(theta,xe)
    arrays={"weights":np.array(weights),"gradients":np.array(grads),
            "batch_losses":np.array(losses),"m_final":m,"v_final":v,
            "train_x":x,"train_y":y,"train_logits":z,"train_hidden":h,
            "length8_x":xe,"length8_y":ye,"length8_logits":ze,"length8_hidden":he}
    if path:
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path.with_suffix(".npz"),**arrays)
        path.with_suffix(".json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report,arrays

def rnn_occurrences():
    Wi=np.array([[0.4,-0.3],[0.2,0.5]])
    Wh=np.array([[0.3,0.1],[-0.2,0.4]])
    Wo=np.array([[0.6,-0.1],[-0.3,0.4]])
    x=np.array([[1.,0.],[0.,1.],[1.,1.]])
    target=np.array([0,1,0])
    h0=np.array([0.2,-0.1])
    states=[];zs=[];h=h0.copy()
    for t in range(3):
        h=np.tanh(Wi@x[t]+Wh@h)
        states.append(h.copy());zs.append(Wo@h)
    states,zs=np.array(states),np.array(zs)
    probs=softmax(zs)
    # axes: output loss time, weight occurrence time, Wh row, Wh column
    pieces=np.zeros((3,3,2,2))
    for t in range(3):
        carry=Wo.T@(probs[t]-np.eye(2)[target[t]])
        for k in range(t,-1,-1):
            d=carry*(1-states[k]**2)
            prev=h0 if k==0 else states[k-1]
            pieces[t,k]=np.outer(d,prev)
            carry=Wh.T@d
    w=Tensor(Wh,name="shared_Wh");ht=Tensor(h0[None,:]);losses=[]
    for t in range(3):
        ht=(Tensor(x[t:t+1])@Tensor(Wi).T+ht@w.T).tanh()
        losses.append(ce(ht@Tensor(Wo).T,target[t:t+1]))
    total=sum(losses);total.backward();shared=w.grad.copy()
    copies=[Tensor(Wh.copy(),name=f"Wh{t+1}") for t in range(3)]
    ht=Tensor(h0[None,:]);losses=[]
    for t in range(3):
        ht=(Tensor(x[t:t+1])@Tensor(Wi).T+ht@copies[t].T).tanh()
        losses.append(ce(ht@Tensor(Wo).T,target[t:t+1]))
    total_untied=sum(losses);total_untied.backward()
    occurrence=np.array([w.grad for w in copies])
    return {"Wi":Wi,"Wh":Wh,"Wo":Wo,"x":x,"target":target,"h0":h0,
            "hidden":states,"logits":zs,"probabilities":probs,
            "losses":-np.log(probs[np.arange(3),target]),"loss_sum":total.data,
            "loss_occurrence_gradients":pieces,"occurrence_gradients":occurrence,
            "shared_gradient":shared,
            "sum_max_abs":np.max(np.abs(pieces.sum((0,1))-shared)),
            "occurrence_max_abs":np.max(np.abs(pieces.sum(0)-occurrence))}

def mechanisms():
    arrays={};report={}
    scalar=[]
    for av,bv in [(2.,1.),(3.,2.)]:
        a,b=Tensor(av,name="a"),Tensor(bv,name="b")
        c=a+b;d=b+1;e=c*d
        e.backward()
        scalar.append({"a":av,"b":bv,"c":float(c.data),"d":float(d.data),
                       "e":float(e.data),"da":float(a.grad),"db":float(b.grad),
                       "dc":float(c.grad),"dd":float(d.grad)})
    report["scalar"]=scalar
    x=Tensor(1.);y=x*(x*x).exp();y.backward()
    xs=[Tensor(1.) for _ in range(3)]
    yy=xs[2]*(xs[0]*xs[1]).exp();yy.backward()
    report["sharing"]={"x":1.,"value":float(y.data),"gradient":float(x.grad),
                       "occurrences":[float(a.grad) for a in xs]}
    J=np.array([[1.,3.,2.],[0.,0.,2.]])
    v=np.array([2.,-1.,0.5]);w=np.array([0.25,-2.])
    arrays.update(jacobian=J,jvp_seed=v,jvp=J@v,vjp_seed=w,vjp=w@J)
    z=np.array([[1.,0.,-1.]])
    p=softmax(z)[0];Js=np.diag(p)-np.outer(p,p)
    dp=np.array([0.,-1/p[1],0.])
    arrays.update(softmax_logits=z,softmax_p=p,softmax_jacobian=Js,
                  ce_dp=dp,ce_dz=dp@Js,ce_delta=p-np.array([0.,1.,0.]))
    bias=Tensor(np.array([0.3,-0.2]))
    d=np.array([[1.,2.],[3.,4.],[5.,6.]])
    bcost=((Tensor(np.zeros((3,2)))+bias)*d).sum()
    bcost.backward()
    arrays.update(broadcast_upstream=d,broadcast_bias_gradient=bias.grad)
    h=np.logspace(-1,-15,71)
    f=lambda x:x*np.exp(x*x)
    exact=3*np.e
    forward=(f(1+h)-f(1))/h
    center=(f(1+h)-f(1-h))/(2*h)
    arrays.update(fd_h=h,fd_forward=forward,fd_center=center,fd_exact=np.array(exact))
    logits=np.linspace(-20,20,401)
    p=1/(1+np.exp(-logits))
    arrays.update(saturation_z=logits,saturation_p=p,
                  bce_gradient=p-1,mse_gradient=(p-1)*p*(1-p))
    report["finite_difference"]={"x":1.,"exact":exact,
         "center_best_error":float(np.min(np.abs(center-exact))),
         "center_best_h":float(h[np.argmin(np.abs(center-exact))])}
    arr=rnn_occurrences()
    arrays.update({"rnn_"+k:v for k,v in arr.items()})
    report["rnn_sharing"]={"total_loss":float(arr["loss_sum"]),
         "manual_vs_shared_max_abs":float(arr["sum_max_abs"]),
         "manual_vs_occurrence_max_abs":float(arr["occurrence_max_abs"])}
    return report,arrays

class Dual:
    edge_visits=0
    def __init__(self,value,tangent=0.):
        self.value=float(value);self.tangent=float(tangent)
    @staticmethod
    def coerce(x):
        return x if isinstance(x,Dual) else Dual(x)
    def __add__(self,other):
        other=Dual.coerce(other);Dual.edge_visits+=2
        return Dual(self.value+other.value,self.tangent+other.tangent)
    __radd__=__add__
    def __mul__(self,other):
        other=Dual.coerce(other);Dual.edge_visits+=2
        return Dual(self.value*other.value,
                    self.tangent*other.value+self.value*other.tangent)
    __rmul__=__mul__
    def exp(self):
        Dual.edge_visits+=1
        return Dual(np.exp(self.value),np.exp(self.value)*self.tangent)

def modes():
    x0=np.array([1.,2.,3.]);v=np.array([2.,-1.,.5]);w=np.array([.25,-2.])
    xd=[Dual(x,t) for x,t in zip(x0,v)]
    yd=[xd[0]+xd[1]*xd[2],2*xd[2]]
    xt=[Tensor(x) for x in x0]
    yt=[xt[0]+xt[1]*xt[2],2*xt[2]]
    q=w[0]*yt[0]+w[1]*yt[1];q.backward()
    table=[]
    for n in [1,2,4,8,16,32,64]:
        x=np.linspace(.1,.9,n)
        nodes=[Tensor(a) for a in x]
        terms=[(a*a).exp() for a in nodes]
        total=terms[0]
        for term in terms[1:]:
            total=total+term
        order=total.backward()
        reverse_edges=sum(len(t.parents) for t in order)
        Dual.edge_visits=0;df=[]
        for j in range(n):
            d=[Dual(a,float(i==j)) for i,a in enumerate(x)]
            t=[(a*a).exp() for a in d];s=t[0]
            for t0 in t[1:]:
                s=s+t0
            df.append(s.tangent)
        table.append({"n":n,"graph_operations":sum(t.op!="leaf" for t in order),
                      "reverse_edge_visits":reverse_edges,
                      "forward_all_columns_edge_visits":Dual.edge_visits,
                      "gradient_max_abs":float(np.max(np.abs(np.array(df)-
                                                 np.array([a.grad for a in nodes]))))})
    return {"jacobian_y":[a.value for a in yd],
            "forward_jvp":[a.tangent for a in yd],
            "reverse_vjp":[float(a.grad) for a in xt],
            "operation_counts":table}

def torch_mlp(theta,x,y):
    import torch
    W1,b1,W2,b2=unpack_torch(theta,MLP_SHAPES)
    z=torch.tanh(x@W1.T+b1)@W2.T+b2
    return torch.nn.functional.cross_entropy(z,y)

def unpack_torch(theta,shapes):
    arrays=[];pos=0
    for shape in shapes:
        n=int(np.prod(shape));arrays.append(theta[pos:pos+n].reshape(shape));pos+=n
    return arrays

def derivative_checks(data):
    import torch
    torch.set_num_threads(1);torch.set_default_dtype(torch.float64)
    theta=mlp_init(7);x=data["train_x"][:12];y=data["train_y"][:12]
    c,pars,_=mlp_graph(theta,x,y);c.backward()
    g=flat([p.grad for p in pars])
    tl=torch.tensor(theta,requires_grad=True)
    loss=torch_mlp(tl,torch.tensor(x),torch.tensor(y))
    loss.backward()
    gt=tl.grad.detach().numpy()
    fd=[]
    for i in range(len(theta)):
        a,b=theta.copy(),theta.copy();a[i]+=1e-6;b[i]-=1e-6
        fd.append((cross_entropy_np(mlp_np(a,x),y)-
                   cross_entropy_np(mlp_np(b,x),y))/2e-6)
    xa,ya=parity_data(5);tr=rnn_init(7)
    rnn=[]
    for detached in [False,True]:
        c,pars,_,_=rnn_graph(tr,xa,ya,detach=detached);c.backward()
        gr=flat([p.grad for p in pars]);lv,gm=rnn_manual(tr,xa,ya,detached)
        tt=torch.tensor(tr,requires_grad=True)
        Wi,Wh,bh,Wo,bo=unpack_torch(tt,RNN_SHAPES)
        h=torch.zeros((len(xa),8));loss=0.
        for t in range(5):
            if detached:h=h.detach()
            h=torch.tanh(torch.tensor(xa[:,t])@Wi.T+h@Wh.T+bh)
            loss=loss+torch.nn.functional.cross_entropy(
                h@Wo.T+bo,torch.tensor(ya[:,t]))/5
        loss.backward()
        gtorch=tt.grad.detach().numpy()
        rnn.append({"detached":detached,"manual_max_abs":float(np.max(np.abs(gr-gm))),
                    "torch_max_abs":float(np.max(np.abs(gr-gtorch))),
                    "loss_abs":abs(lv-float(c.data))})
    b=torch.tensor(2.,requires_grad=True);e=(3+b)*(b+1)
    e.backward(retain_graph=True);first=float(b.grad)
    e.backward(retain_graph=True);second=float(b.grad)
    b.grad.zero_();e.backward();third=float(b.grad)
    report={"torch_version":torch.__version__,"numpy_version":np.__version__,
            "mlp_torch_gradient_max_abs":float(np.max(np.abs(g-gt))),
            "mlp_fd_gradient_max_abs":float(np.max(np.abs(g-np.array(fd)))),
            "rnn":rnn,"torch_accumulation":[first,second,third]}
    arrays={"check_theta":theta,"check_x":x,"check_y":y,
            "check_engine_gradient":g,"check_torch_gradient":gt,
            "check_fd_gradient":np.array(fd)}
    return report,arrays

def hessian_report(data):
    import torch
    torch.set_num_threads(1);torch.set_default_dtype(torch.float64)
    final=np.load(OUT/"mlp-seed7.npz")["weights"][-1]
    xs,ys=data["train_x"],data["train_y"]
    x,y=torch.tensor(xs),torch.tensor(ys)
    directions=np.random.default_rng(7701).normal(size=(3,len(final)))
    directions/=np.linalg.norm(directions,axis=1,keepdims=True)
    report={};arrays={"directions":directions}
    for key,theta in [("initial",mlp_init(7)),("trained",final)]:
        t=torch.tensor(theta,requires_grad=True)
        cost=lambda th:torch_mlp(th,x,y)
        H=torch.autograd.functional.hessian(cost,t).detach().numpy()
        value,g=mlp_manual(theta,xs,ys)
        products=np.array([mlp_hvp_manual(theta,v,xs,ys) for v in directions])
        automatic=[];fd=[]
        for v in directions:
            loss=cost(t);gg=torch.autograd.grad(loss,t,create_graph=True)[0]
            hv=torch.autograd.grad((gg*torch.tensor(v)).sum(),t)[0]
            automatic.append(hv.detach().numpy())
            gp=mlp_manual(theta+1e-5*v,xs,ys)[1]
            gm=mlp_manual(theta-1e-5*v,xs,ys)[1]
            fd.append((gp-gm)/2e-5)
        automatic=np.array(automatic);fd=np.array(fd)
        eig=np.linalg.eigvalsh(H)
        report[key]={"loss":value,"gradient_norm":float(np.linalg.norm(g)),
           "lambda_min":float(eig[0]),"lambda_max":float(eig[-1]),
           "positive_raw":int((eig>0).sum()),"eigenvalue_tolerance":1e-8,"positive_above_tolerance":int((eig>1e-8).sum()),
           "negative_below_minus_tolerance":int((eig< -1e-8).sum()),
           "near_zero_tolerance":int((np.abs(eig)<=1e-8).sum()),
           "manual_vs_Hv_max_abs":float(np.max(np.abs(products-directions@H.T))),
           "manual_vs_torch_max_abs":float(np.max(np.abs(products-automatic))),
           "manual_vs_fd_max_abs":float(np.max(np.abs(products-fd))),
           "H_symmetry_max_abs":float(np.max(np.abs(H-H.T)))}
        arrays.update({key+"_theta":theta,key+"_H":H,key+"_gradient":g,
                       key+"_eigenvalues":eig,key+"_manual_hvp":products,
                       key+"_automatic_hvp":automatic,key+"_fd_hvp":fd})
    np.savez_compressed(OUT/"hessian.npz",**arrays)
    (OUT/"hessian.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--task",choices=["all","mlp","rnn","mechanisms","hvp"],default="all")
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    data=make_rings()
    np.savez_compressed(OUT/"rings-data.npz",**data)
    start=time.perf_counter()
    results={"source":"Computational Graph & Backpropagation, -yhm3WdGFok",
             "python":platform.python_version(),"training_engine":"NumPy explicit reverse graph",
             "training_dtype":"float64"}
    if args.task in ["all","mechanisms"]:
        report,arrays=mechanisms()
        report["modes"]=modes()
        stop,stop_arrays=stop_gradient_diagnostic()
        report["stop_gradient"]=stop;arrays.update(stop_arrays)
        check,checkarrays=derivative_checks(data)
        report["derivative_checks"]=check;arrays.update(checkarrays)
        np.savez_compressed(OUT/"mechanisms.npz",**arrays)
        (OUT/"mechanisms.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        results["mechanisms"]=report
        print("MECHANISMS",json.dumps(report),flush=True)
    if args.task in ["all","mlp"]:
        results["mlp"]=[]
        for seed in [7,19,43]:
            report,_=train_mlp(seed,1000,data,OUT/f"mlp-seed{seed}")
            results["mlp"].append(report)
            print("MLP",seed,json.dumps(report["metrics"][-1]),flush=True)
    if args.task in ["all","rnn"]:
        results["rnn"]=[]
        for detached in [False,True]:
            for seed in [7,19,43]:
                name=f"rnn-{'detached' if detached else 'full'}-seed{seed}"
                report,_=train_rnn(seed,2000,detached,OUT/name)
                results["rnn"].append(report)
                print("RNN",name,json.dumps(report["metrics"][-1]),flush=True)
    if args.task in ["all","hvp"]:
        results["hessian"]=hessian_report(data)
        print("HESSIAN",json.dumps(results["hessian"]),flush=True)
    results["seconds"]=time.perf_counter()-start
    name="results.json" if args.task=="all" else args.task+"-execution.json"
    (OUT/name).write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
    print("COMPLETE",args.task,results["seconds"],flush=True)


def stop_gradient_diagnostic():
    theta=rnn_init(7);x,y=parity_data(5)
    loss,g=rnn_manual(theta,x,y,False)
    _,cut=rnn_manual(theta,x,y,True)
    fd=[]
    for i in range(len(theta)):
        a,b=theta.copy(),theta.copy();a[i]+=1e-6;b[i]-=1e-6
        fd.append((rnn_metrics(a,x,y)["loss"]-rnn_metrics(b,x,y)["loss"])/2e-6)
    fd=np.array(fd)
    report={"seed":7,"loss":loss,"full_gradient_norm":float(np.linalg.norm(g)),
            "detached_gradient_norm":float(np.linalg.norm(cut)),
            "gradient_difference_norm":float(np.linalg.norm(g-cut)),
            "gradient_cosine":float(np.dot(g,cut)/(np.linalg.norm(g)*np.linalg.norm(cut))),
            "full_vs_fd_max_abs":float(np.max(np.abs(g-fd))),
            "detached_vs_fd_max_abs":float(np.max(np.abs(cut-fd)))}
    arrays={"stop_theta":theta,"stop_full_gradient":g,
            "stop_detached_gradient":cut,"stop_fd_gradient":fd}
    return report,arrays

if __name__=="__main__":
    main()
