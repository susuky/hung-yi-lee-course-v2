"""2017 Fall Introduction: transparent numerical companion examples."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size":11,"figure.dpi":140,"axes.spines.top":False,"axes.spines.right":False})

def emit_plot(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)

def hypotheses(validation_target=7.0):
    x=np.array([0.,1.,2.]); t=np.array([1.,3.,5.])
    funcs={"x^2":lambda x:x*x,"2x+1":lambda x:2*x+1,"x+1":lambda x:x+1}
    rows={k:{"predictions":f(x).tolist(),"mse":float(np.mean((f(x)-t)**2)),"prediction_x3":float(f(3.))} for k,f in funcs.items()}
    f=lambda x:2*x+1
    g=lambda x:2*x+1+x*(x-1)*(x-2)
    xx=np.linspace(-.25,3.25,600)
    fig,ax=plt.subplots(figsize=(8,4.6))
    ax.plot(xx,f(xx),label="f(x) = 2x + 1",color="#136b83",linewidth=2.5)
    ax.plot(xx,g(xx),"--",label="g(x) = 2x + 1 + x(x-1)(x-2)",color="#ab491d",linewidth=2)
    ax.scatter(x,t,s=65,color="#1d2428",zorder=5,label="Training pairs")
    ax.scatter([3],[validation_target],marker="*",s=180,color="#136b83",zorder=6,label=f"Held-out pair (3, {validation_target:g})")
    ax.scatter([3],[13],marker="x",s=85,color="#ab491d",zorder=6)
    ax.set(xlabel="Input x",ylabel="Output",title="Same training answers; different unseen predictions")
    ax.legend(fontsize=9)
    emit_plot(fig,"hypotheses.png")
    return {"train_x":x.tolist(),"train_targets":t.tolist(),"candidates":rows,"validation_target":float(validation_target),"two_exact_fits":{"f_train":f(x).tolist(),"g_train":g(x).tolist(),"f_x3":float(f(3.)),"g_x3":float(g(3.)),"validation_squared_error_f":float((f(3.)-validation_target)**2),"validation_squared_error_g":float((g(3.)-validation_target)**2)}}

def single_neuron(x=None, weights=None, bias=0.1):
    x=np.asarray([2.,-1.,.5] if x is None else x,dtype=float)
    w=np.asarray([.3,.8,-.4] if weights is None else weights,dtype=float)
    b=float(bias)
    products=x*w;z=float(products.sum()+b);y=float(1/(1+np.exp(-z)))
    zz=np.linspace(-7,7,700);ss=1/(1+np.exp(-zz))
    fig,ax=plt.subplots(figsize=(8,4.6))
    ax.plot(zz,ss,color="#136b83",linewidth=2.5,label="sigmoid(z)")
    ax.axhline(.5,color="#777",linewidth=.8,linestyle=":")
    ax.axvline(0,color="#777",linewidth=.8,linestyle=":")
    ax.scatter([z],[y],s=75,color="#ab491d",zorder=5,label=f"z = {z:.4g}, y = {y:.6f}")
    ax.set(xlabel="Weighted sum plus bias z",ylabel="Neuron output",ylim=(-.02,1.02),title="A smooth mapping from any finite z into (0, 1)")
    ax.legend()
    emit_plot(fig,"sigmoid.png")
    return {"x":x.tolist(),"weights":w.tolist(),"bias":b,"weighted_terms":products.tolist(),"z":z,"output":y,"derivative":y*(1-y),"table":[{"z":k,"sigmoid":float(1/(1+np.exp(-k)))} for k in [-4,-1,0,1,4]]}

def layer_forward():
    x=np.array([1.,-2.])
    w1=np.array([[1.,0.],[0.,1.],[1.,-1.]])
    b1=np.array([.5,0.,-1.])
    z1=w1@x+b1
    h=np.maximum(z1,0)
    w2=np.array([[2.,-1.,.5]]);b2=np.array([-.5])
    y=w2@h+b2
    return {"input":x.tolist(),"W1":w1.tolist(),"b1":b1.tolist(),"hidden_preactivation":z1.tolist(),"hidden_relu":h.tolist(),"W2":w2.tolist(),"b2":b2.tolist(),"linear_output":y.tolist(),"parameters":int(w1.size+b1.size+w2.size+b2.size)}

def end_to_end(x=2.0, target=4.0, weights=None, learning_rate=0.01, steps=60):
    x=float(x);target=float(target);lr=float(learning_rate)
    p=np.asarray([1.,2.,.5] if weights is None else weights,dtype=float).copy()
    def forward(p): return float(x*np.prod(p))
    def loss(p): return .5*(forward(p)-target)**2
    before=p.copy();pred=forward(p);err=pred-target
    grad=err*x*np.array([p[1]*p[2],p[0]*p[2],p[0]*p[1]])
    eps=1e-6
    fd=np.array([(loss(p+eps*np.eye(3)[i])-loss(p-eps*np.eye(3)[i]))/(2*eps) for i in range(3)])
    after=p-lr*grad
    history=[]
    for step in range(steps+1):
        history.append({"step":step,"prediction":forward(p),"loss":loss(p),"weights":p.tolist()})
        if step<steps:
            err=forward(p)-target
            grad_at_step=err*x*np.array([p[1]*p[2],p[0]*p[2],p[0]*p[1]])
            p=p-lr*grad_at_step
    fig,axs=plt.subplots(1,2,figsize=(9,4.2))
    axs[0].plot([r["step"] for r in history],[r["prediction"] for r in history],color="#136b83",label="Prediction",linewidth=2.2)
    axs[0].axhline(target,color="#ab491d",linestyle="--",label=f"Target {target:g}")
    axs[0].set(xlabel="Simultaneous gradient updates",ylabel="Output",title=f"One training pair: x = {x:g}")
    axs[0].legend(fontsize=9)
    axs[1].plot([r["step"] for r in history],[r["loss"] for r in history],color="#6b4194",linewidth=2.2)
    axs[1].set(xlabel="Updates",ylabel="Half squared error",title="Three weights learn together")
    emit_plot(fig,"chain-update.png")
    return {"x":x,"target":target,"learning_rate":lr,"steps":steps,"before_weights":before.tolist(),"before_prediction":pred,"before_loss":loss(before),"analytic_gradient":grad.tolist(),"finite_difference_gradient":fd.tolist(),"after_weights":after.tolist(),"after_prediction":forward(after),"after_loss":loss(after),"history":history}

def affine_collapse():
    W=np.array([[1.,2.],[-1.,1.]]);b=np.array([.5,-.5]);u=np.array([2.,3.]);c=.1
    x=np.array([1.,2.])
    combined_w=u@W;combined_b=float(u@b+c)
    y=float(u@(W@x+b)+c);collapsed=float(combined_w@x+combined_b)
    return {"x":x.tolist(),"first_W":W.tolist(),"first_b":b.tolist(),"second_w":u.tolist(),"second_b":c,"combined_w":combined_w.tolist(),"combined_b":combined_b,"two_layer_output":y,"collapsed_output":collapsed}

def xor_example():
    x=np.array([[0.,0.],[0.,1.],[1.,0.],[1.,1.]])
    h1=np.maximum(0,x[:,0]+x[:,1]);h2=np.maximum(0,x[:,0]+x[:,1]-1)
    y=h1-2*h2
    fig,ax=plt.subplots(figsize=(5.8,4.8))
    for i in range(4):
        color="#136b83" if y[i]==1 else "#ab491d"
        marker="o" if y[i]==1 else "s"
        ax.scatter(x[i,0],x[i,1],s=150,color=color,marker=marker)
        ax.annotate(f"({int(x[i,0])}, {int(x[i,1])}) -> {int(y[i])}",x[i]+np.array([.05,.05]),fontsize=11)
    ax.set(xlabel="x1",ylabel="x2",xlim=(-.2,1.6),ylim=(-.2,1.35),xticks=[0,1],yticks=[0,1],title="XOR from two ReLU hidden units")
    ax.set_aspect("equal")
    emit_plot(fig,"xor.png")
    return {"rows":[{"x":row.tolist(),"h1":float(a),"h2":float(b),"y":float(c)} for row,a,b,c in zip(x,h1,h2,y)],"construction":"h1=ReLU(x1+x2); h2=ReLU(x1+x2-1); y=h1-2*h2","parameters":9}

def parameter_counts():
    def count(widths):
        layers=[{"input":a,"output":b,"weights":a*b,"biases":b,"total":(a+1)*b} for a,b in zip(widths[:-1],widths[1:])]
        return {"widths":widths,"layers":layers,"total":sum(r["total"] for r in layers)}
    return {name:count(widths) for name,widths in [("forward",[2,3,1]),("shallow",[4,12,2]),("deep",[4,6,6,2]),("same_node_total_shallow",[4,40,2]),("same_node_total_deep",[4,20,20,2])]} 

def tent_composition():
    def T(x): return 2*np.maximum(0,x)-4*np.maximum(0,x-.5)+2*np.maximum(0,x-1)
    x=np.linspace(0,1,2001);vals=[T(x),T(T(x)),T(T(T(x)))]
    fig,axs=plt.subplots(3,1,figsize=(8,7),sharex=True)
    for i,(ax,y) in enumerate(zip(axs,vals),1):
        ax.plot(x,y,color=["#136b83","#ab491d","#6b4194"][i-1],linewidth=2)
        ax.set(ylabel=f"T repeated {i}x",ylim=(-.05,1.05),yticks=[0,.5,1])
        ax.set_title(f"{2**i} linear segments",loc="right",fontsize=10)
    axs[-1].set_xlabel("Input x in [0, 1]")
    fig.suptitle("A fixed nonlinear block creates more folds when composed",fontsize=12,y=1.01)
    emit_plot(fig,"composition.png")
    points=np.arange(9)/8
    return {"formula":"T(x)=2ReLU(x)-4ReLU(x-0.5)+2ReLU(x-1)","domain":[0,1],"rows":[{"x":float(v),"T":float(T(v)),"T2":float(T(T(v))),"T3":float(T(T(T(v))))} for v in points],"linear_segments":[2,4,8]}

def error_rates():
    return {"source":"Introduction PDF p22","benchmarks":[{"name":name,"traditional_WER_percent":a,"deep_WER_percent":b,"absolute_percentage_points":a-b,"relative_error_reduction_percent":(a-b)/a*100} for name,a,b in [("RT03S FSH",27.4,18.5),("Hub5 SWB",23.6,16.1)]],"worked_alignment":{"reference":["i","[gap]","like","this","blue","shirt"],"hypothesis":["i","really","like","that","[gap]","shirt"],"operations":["C","I","C","S","D","C"],"reference_words":5,"substitutions":1,"deletions":1,"insertions":1,"correct":3,"WER":3/5,"word_accuracy":1-3/5,"correct_reference_fraction":3/5}}

def word_order():
    from collections import Counter
    pairs=[(["我","是","誰"],["誰","是","我"]),(["我","喜歡","你"],["你","喜歡","我"])]
    return [{"first":a,"second":b,"bag_counts_equal":Counter(a)==Counter(b),"ordered_sequences_equal":a==b,"vocabulary":sorted(set(a+b)),"first_bag":[a.count(w) for w in sorted(set(a+b))],"second_bag":[b.count(w) for w in sorted(set(a+b))]} for a,b in pairs]

ALL_EXAMPLES=[hypotheses,single_neuron,layer_forward,end_to_end,affine_collapse,xor_example,parameter_counts,tent_composition,error_rates,word_order]
def run_all():
    result={f.__name__:f() for f in ALL_EXAMPLES}
    (OUT/"numbers.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    return result

if __name__=="__main__":
    result=run_all()
    print(json.dumps({"examples":len(result),"plots":len(list(OUT.glob("*.png"))),"neuron":result["single_neuron"]["output"],"step_prediction":result["end_to_end"]["after_prediction"],"step_loss":result["end_to_end"]["after_loss"],"final_loss":result["end_to_end"]["history"][-1]["loss"],"matched_parameter_counts":[result["parameter_counts"][k]["total"] for k in ["shallow","deep"]],"WER_relative_reductions":[r["relative_error_reduction_percent"] for r in result["error_rates"]["benchmarks"]]},ensure_ascii=False))
