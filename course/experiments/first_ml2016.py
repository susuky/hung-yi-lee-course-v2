"""Machine-learning first lecture: small editable calculations with saved numeric evidence."""
from pathlib import Path
import argparse, json, re
import numpy as np
import sympy as sp

LID="machine-learning-first-lecture-2016"
def rat(v):
    if isinstance(v,(sp.Basic,int,np.integer)):return sp.sympify(v)
    return sp.Rational(str(v))
def mat(v):return sp.Matrix([[rat(a) for a in row] for row in v])
def vec(v):return sp.Matrix([rat(a) for a in v])
def sigma_exact(z):return 1/(1+sp.exp(-z))
def sigmoid(z):
    a=np.asarray(z,dtype=float);out=np.empty_like(a);positive=a>=0
    out[positive]=1/(1+np.exp(-a[positive]));e=np.exp(a[~positive]);out[~positive]=e/(1+e)
    return out
def integer(n,low,high,name):
    if isinstance(n,bool) or int(n)!=n or not low<=n<=high:raise ValueError(f"{name}: {low} 至 {high} 的整數")
    return int(n)
def probability(p):
    p=rat(p)
    if not 0<p<1:raise ValueError("機率需介於 0 與 1 之間")
    return p
def training_arrays(X,y,theta=None):
    X=np.asarray(X,dtype=object);y=np.asarray(y,float)
    if X.ndim!=2 or len(X)==0 or X.shape[1]==0 or y.shape!=(len(X),):raise ValueError("X 每列一筆資料，y 長度需相同")
    X=np.array([[float(rat(a)) for a in row] for row in X],float)
    if not np.all(np.isfinite(X)) or not np.all(np.isin(y,[0,1])):raise ValueError("X 需有限，y 需為 0 或 1")
    A=np.column_stack([X,np.ones(len(X))])
    t=np.zeros(A.shape[1]) if theta is None else np.array([float(rat(v)) for v in theta],float)
    if t.shape!=(A.shape[1],) or not np.all(np.isfinite(t)):raise ValueError("theta 依序為權重與最後一項 bias")
    return X,y,A,t.copy()
def objective(A,y,t,l2=0):
    z=A@t;p=sigmoid(z);pen=.5*l2*np.dot(t[:-1],t[:-1])
    loss=np.logaddexp(0,z)-y*z
    g=A.T@(p-y)/len(y);g[:-1]+=l2*t[:-1]
    return float(loss.mean()+pen),g,p,loss,float(pen)

def feature_counts(texts=("Earn free free","Win free","Talk Meeting"),vocabulary=("free","hello")):
    if not texts or not vocabulary or len(set(vocabulary))!=len(vocabulary):raise ValueError("文字與互異詞彙需非空")
    words=[re.findall(r"[a-z]+",str(t).lower()) for t in texts]
    vocab=[str(t).lower() for t in vocabulary]
    if len(set(vocab))!=len(vocab) or any(re.fullmatch(r"[a-z]+",t) is None for t in vocab):raise ValueError("詞彙請用互異的英文字")
    C=sp.Matrix([[w.count(t) for t in vocab] for w in words])
    return {"counts":C,"presence":C.applyfunc(lambda z:int(bool(z>0))),"lengths":vec([len(w) for w in words]),"column_totals":sp.ones(1,len(texts))*C}

def link(probabilities=("1/10","2/5","1/2","4/5","9/10"),extent=6):
    ps=[probability(p) for p in probabilities];extent=float(extent)
    if not ps or extent<=0:raise ValueError("需有機率，extent 需正")
    zs=[sp.log(p/(1-p)) for p in ps];pg=np.linspace(.005,.995,401);zg=np.linspace(-extent,extent,401)
    return {"probabilities":vec(ps),"logits":vec(zs),"logit_derivatives":vec([1/(p*(1-p)) for p in ps]),
            "inverse_residual":vec([sp.simplify(sigma_exact(z)-p) for z,p in zip(zs,ps)]),
            "p_grid":pg,"logit_curve":np.log(pg/(1-pg)),"z_grid":zg,"sigmoid_curve":sigmoid(zg),"sigmoid_slope":sigmoid(zg)*(1-sigmoid(zg))}

def linear_clip(slope="1/5",intercept="1/10",sigmoid_weight="6/5",sigmoid_bias="-11/5",left=-2,right=8):
    a,b,c,d=map(rat,(slope,intercept,sigmoid_weight,sigmoid_bias))
    if float(left)>=float(right):raise ValueError("left 需小於 right")
    grid=np.linspace(float(left),float(right),401);raw=float(a)*grid+float(b)
    return {"parameters":vec([a,b,c,d]),"grid":grid,"linear":raw,"clipped":np.clip(raw,0,1),"sigmoid":sigmoid(float(c)*grid+float(d)),
            "x6_linear":6*a+b,"x6_clipped":sp.Min(1,sp.Max(0,6*a+b))}

def mail_score(features=(3,0),weights=("4/5","-1/2"),bias="-9/10",threshold="1/2"):
    x,w=vec(features),vec(weights);b=rat(bias);tau=probability(threshold)
    if x.rows!=w.rows or not x.rows:raise ValueError("特徵與權重長度需相同")
    terms=sp.Matrix([x[i]*w[i] for i in range(x.rows)]+[b]);z=sum(terms);cut=sp.log(tau/(1-tau));p=sigma_exact(z)
    return {"features":x,"weights":w,"bias":b,"contributions":terms,"score":z,"probability":p,"odds":sp.exp(z),
            "threshold":tau,"score_threshold":cut,"prediction":int(bool(z>=cut))}

def boundary(weights=("4/5","-1/2"),bias="-9/10",threshold="1/2",left=-1,right=6):
    w=vec(weights);b=rat(bias);tau=probability(threshold);cut=sp.log(tau/(1-tau))
    if w.rows!=2 or float(left)>=float(right):raise ValueError("兩個權重，且 left < right")
    grid=np.linspace(float(left),float(right),81);X,Y=np.meshgrid(grid,grid);Z=float(w[0])*X+float(w[1])*Y+float(b)
    axis=np.linspace(float(left),float(right),201)
    if w[1]!=0:line=np.vstack([axis,(float(cut-b)-float(w[0])*axis)/float(w[1])]);mode=1
    elif w[0]!=0:line=np.vstack([np.full_like(axis,float((cut-b)/w[0])),axis]);mode=2
    else:line=np.zeros((2,0));mode=0
    return {"weights":w,"bias":b,"threshold":tau,"score_threshold":cut,"line_mode":mode,"grid":grid,
            "score_grid":Z,"probability_grid":sigmoid(Z),"decision_grid":(Z>=float(cut)).astype(float),"line":line}

def odds_shift(score="3/2",change="4/5"):
    z,d=map(rat,(score,change));p=sigma_exact(z);q=sigma_exact(z+d)
    return {"scores":vec([z,z+d]),"probabilities":vec([p,q]),"odds":vec([sp.exp(z),sp.exp(z+d)]),
            "odds_ratio":sp.exp(d),"probability_change":q-p,"local_slope":p*(1-p)}

def loss_shapes(label=1,extent=8,wrong_probability="1/100"):
    label=integer(label,0,1,"label");extent=float(extent);p0=probability(wrong_probability)
    if extent<=0:raise ValueError("extent 需正")
    z=np.linspace(-extent,extent,601);p=sigmoid(z);res=p-label
    return {"label":label,"z_grid":z,"probability":p,"bce":np.logaddexp(0,z)-label*z,"half_mse":res*res/2,
            "bce_gradient":res,"mse_gradient":res*p*(1-p),"sigmoid_derivative":p*(1-p),
            "example_probability":p0,"example_bce":-label*sp.log(p0)-(1-label)*sp.log(1-p0),
            "example_half_mse":(p0-label)**2/2,"example_bce_gradient":p0-label,"example_mse_gradient":(p0-label)*p0*(1-p0)}

DEFAULT_X=((0,0),(1,0),(0,1),(2,1))
DEFAULT_Y=(0,1,0,1)
def batch_step(X=DEFAULT_X,y=DEFAULT_Y,theta=(0,0,0),learning_rate=1,l2=0):
    _,yn,An,tn=training_arrays(X,y,theta);eta,lam=map(rat,(learning_rate,l2))
    if eta<0 or lam<0:raise ValueError("learning_rate 與 l2 需非負")
    Xe=mat(X);A=Xe.row_join(sp.ones(len(y),1));ye=vec(y);t=vec(theta);z=A*t
    p=z.applyfunc(sigma_exact);r=p-ye;per=sp.diag(*list(r))*A
    reg=sp.Matrix(list(t[:-1])+[0]);g=A.T*r/len(y)+lam*reg
    H=A.T*sp.diag(*[q*(1-q) for q in p])*A/len(y)+sp.diag(*([lam]*(A.cols-1)+[0]))
    updated=t-eta*g;nt=np.array(updated,float).ravel()
    l0=objective(An,yn,tn,float(lam));l1=objective(An,yn,nt,float(lam))
    return {"X":Xe,"A":A,"labels":ye,"theta":t,"scores":z,"probabilities":p,"residuals":r,"per_example_gradients":per,
            "mean_gradient":g,"hessian":H,"new_theta":updated,"new_scores":A*updated,"new_probabilities":l1[2],
            "before_after_loss":np.array([l0[0],l1[0]]),"learning_rate":eta,"l2":lam}

def train(X=DEFAULT_X,y=DEFAULT_Y,theta=(0,0,0),learning_rate=1,steps=120,l2=0):
    X,y,A,t=training_arrays(X,y,theta);steps=integer(steps,0,2000,"steps");eta=float(rat(learning_rate));lam=float(rat(l2))
    if eta<0 or lam<0 or not np.isfinite(eta+lam):raise ValueError("learning_rate 與 l2 需為有限非負數")
    ts=[];losses=[];probs=[];norms=[];accuracy=[];penalties=[]
    for k in range(steps+1):
        loss,g,p,_,pen=objective(A,y,t,lam)
        ts.append(t.copy());losses.append(loss);probs.append(p.copy());norms.append(np.linalg.norm(g));accuracy.append(np.mean((p>=.5)==y));penalties.append(pen)
        if k<steps:t=t-eta*g
    return {"X":X,"labels":y,"step":np.arange(steps+1,dtype=float),"theta_history":np.array(ts),
            "loss_history":np.array(losses),"probability_history":np.array(probs),"gradient_norm":np.array(norms),
            "accuracy":np.array(accuracy),"penalty":np.array(penalties),"final_gradient":g,"final_sample_losses":objective(A,y,t,lam)[3]}

def learning_rates(rates=("1/10",1,10,50),steps=80,l2="1/10"):
    if not rates:raise ValueError("rates 需非空")
    out={"rates":vec(rates)};loss=[];norm=[];acc=[]
    for rate in rates:
        v=train(learning_rate=float(rat(rate)),steps=steps,l2=float(rat(l2)))
        loss.append(v["loss_history"]);norm.append(np.linalg.norm(v["theta_history"],axis=1));acc.append(v["accuracy"])
    out.update({"step":v["step"],"losses":np.array(loss),"theta_norms":np.array(norm),"accuracies":np.array(acc),"l2":rat(l2)})
    return out

def finite_difference(theta=("3/10","-1/5","1/10"),epsilon="1/1000000",l2="1/10"):
    _,y,A,t=training_arrays(DEFAULT_X,DEFAULT_Y,[float(rat(a)) for a in theta]);eps=float(rat(epsilon));lam=float(rat(l2))
    if eps<=0 or lam<0:raise ValueError("epsilon 需正，l2 需非負")
    f,g,p,_,_=objective(A,y,t,lam);fd=[];side=[]
    for i in range(len(t)):
        d=np.zeros_like(t);d[i]=eps;lo=objective(A,y,t-d,lam)[0];hi=objective(A,y,t+d,lam)[0]
        fd.append((hi-lo)/(2*eps));side.append([lo,hi])
    H=A.T@((p*(1-p))[:,None]*A)/len(y);H[:-1,:-1]+=lam*np.eye(len(t)-1)
    return {"theta":vec(theta),"epsilon":rat(epsilon),"l2":rat(l2),"loss":np.array([f]),"analytic_gradient":g,
            "finite_difference":np.array(fd),"gradient_difference":np.array(fd)-g,"side_losses":np.array(side),
            "hessian":H,"hessian_eigenvalues":np.linalg.eigvalsh(H)}

def repeated_features(positives=2,negatives=1):
    a=integer(positives,1,100,"positives");b=integer(negatives,1,100,"negatives");q=sp.Rational(a,a+b);z=sp.log(sp.Rational(a,b))
    grid=np.linspace(.005,.995,501);loss=-float(q)*np.log(grid)-(1-float(q))*np.log1p(-grid)
    return {"counts":vec([a,b]),"optimal_probability":q,"optimal_logit":z,"optimal_loss":-q*sp.log(q)-(1-q)*sp.log(1-q),
            "p_grid":grid,"loss_curve":loss,"derivative":(grid-float(q))/(grid*(1-grid))}

def separable(l2="1/10",maximum=12):
    lam=float(rat(l2));maximum=float(maximum)
    if lam<0 or maximum<=0:raise ValueError("l2 需非負，maximum 需正")
    grid=np.linspace(0,maximum,401);unreg=np.logaddexp(0,-grid);regularized=unreg+.5*lam*grid*grid
    if lam>0:
        lo=0.;hi=max(1.,1/lam)
        for _ in range(80):
            mid=(lo+hi)/2
            if lam*mid-float(sigmoid(-mid))>0:hi=mid
            else:lo=mid
        optimum=(lo+hi)/2;finite=1
    else:optimum=0.;finite=0
    return {"l2":rat(l2),"weight_grid":grid,"unregularized":unreg,"regularized":regularized,
            "unregularized_derivative":-sigmoid(-grid),"regularized_derivative":-sigmoid(-grid)+lam*grid,
            "has_finite_optimum":finite,"regularized_optimum":np.array([optimum]),
            "sample_weights":vec([0,1,2,5,10]),"sample_losses":np.logaddexp(0,-np.array([0,1,2,5,10],float))}

def feature_scaling(factors=(1,100),weights=("4/5","-1/2"),bias="-9/10"):
    f,w=vec(factors),vec(weights);b=rat(bias)
    if f.rows!=2 or w.rows!=2 or any(v==0 for v in f):raise ValueError("兩個非零尺度與兩個權重")
    X=mat(((0,0),(1,0),(3,0),(3,2),(1,4),(5,2)));S=sp.diag(*list(f));scaled=X*S;neww=S.inv()*w
    z=X*w+sp.ones(X.rows,1)*b;newz=scaled*neww+sp.ones(X.rows,1)*b
    return {"X":X,"factors":f,"weights":w,"scaled_X":scaled,"scaled_weights":neww,"bias":b,"scores":z,"new_scores":newz,
            "score_residual":newz-z,"weight_norm2":vec([(w.T*w)[0],(neww.T*neww)[0]])}

def thresholds(probabilities=("1/10","3/10","49/100","1/2","7/10","9/10"),labels=(0,1,0,1,1,0),
               cuts=("3/10","1/2","4/5"),false_positive_cost=4,false_negative_cost=1,abstain_low="2/5",abstain_high="3/5"):
    ps=[probability(p) for p in probabilities];ys=list(labels);ts=[probability(t) for t in cuts]
    if len(ps)!=len(ys) or not ps or not ts or any(y not in [0,1] for y in ys):raise ValueError("機率與 0/1 labels 長度需一致")
    fp,fn=map(rat,(false_positive_cost,false_negative_cost));lo,hi=map(probability,(abstain_low,abstain_high))
    if fp<=0 or fn<=0 or lo>=hi:raise ValueError("成本需正，abstain_low < abstain_high")
    decisions=sp.Matrix([[int(bool(p>=t)) for p in ps] for t in ts]);counts=[];metrics=[];valid=[];cost=[]
    for i in range(len(ts)):
        pr=list(decisions.row(i));TP=sum(p==1 and y==1 for p,y in zip(pr,ys));FP=sum(p==1 and y==0 for p,y in zip(pr,ys))
        TN=sum(p==0 and y==0 for p,y in zip(pr,ys));FN=sum(p==0 and y==1 for p,y in zip(pr,ys))
        counts.append([TP,FP,TN,FN]);cost.append(fp*FP+fn*FN);metrics.append([sp.Rational(TP,TP+FP) if TP+FP else 0,sp.Rational(TP,TP+FN) if TP+FN else 0]);valid.append([int(TP+FP>0),int(TP+FN>0)])
    return {"probabilities":vec(ps),"labels":vec(ys),"thresholds":vec(ts),"decisions":decisions,"counts_TP_FP_TN_FN":mat(counts),
            "precision_recall":mat(metrics),"metric_defined":mat(valid),"total_costs":vec(cost),"costs_FP_FN":vec([fp,fn]),
            "bayes_threshold":fp/(fp+fn),"bayes_logit_threshold":sp.log(fp/fn),"abstain_bounds":vec([lo,hi]),
            "abstain_decisions":vec([0 if p<lo else (1 if p>=hi else -1) for p in ps])}

def independent_sigmoids(logits=(2,1,-1),common_shift=2):
    z=vec(logits);d=rat(common_shift)
    if z.rows<2:raise ValueError("至少兩個類別")
    p=z.applyfunc(sigma_exact);zp=z+sp.ones(z.rows,1)*d;pp=zp.applyfunc(sigma_exact)
    zn=np.array(z,float).ravel();soft=np.exp(zn-zn.max());soft/=soft.sum();shifted=np.array(zp,float).ravel();ss=np.exp(shifted-shifted.max());ss/=ss.sum()
    return {"logits":z,"sigmoid_outputs":p,"sigmoid_sum":sum(p),"argmax_index":int(np.argmax(zn)),
            "shift":d,"shifted_logits":zp,"shifted_sigmoids":pp,"softmax_comparison":soft,"shifted_softmax":ss,
            "softmax_shift_difference":ss-soft}

def flatten_pixels(pixels=((0,1,0),(1,0,1),(0,1,1)),order="C"):
    P=mat(pixels)
    if order not in ("C","F") or not P.rows or not P.cols:raise ValueError("order 請用 C（逐列）或 F（逐欄）")
    arr=np.array(P,dtype=object);flat=list(arr.flatten(order=order));reconstructed=sp.Matrix(np.array(flat,dtype=object).reshape(P.shape,order=order).tolist())
    indices=np.arange(P.rows*P.cols).reshape(P.shape,order=order)
    return {"pixels":P,"vector":vec(flat),"index_grid":sp.Matrix(indices.tolist()),"reconstructed":reconstructed,
            "reconstruction_residual":reconstructed-P,"row_major":vec(list(arr.flatten(order="C"))),"column_major":vec(list(arr.flatten(order="F")))}

def multiclass_layer(weights=((1,0,-1,2),(-1,2,0,1),(0,-1,2,-1)),bias=(0,-1,1),inputs=((1,0,1,1),(0,1,1,0))):
    W=mat(weights);b=vec(bias);X=mat(inputs)
    if W.rows!=b.rows or W.cols!=X.cols:raise ValueError("weights 每列一個神經元，inputs 每列一筆特徵")
    Z=X*W.T+sp.ones(X.rows,1)*b.T;P=Z.applyfunc(sigma_exact)
    return {"W":W,"bias":b,"X":X,"scores":Z,"probabilities":P,"probability_sums":P*sp.ones(P.cols,1),
            "argmax_indices":vec([int(np.argmax(np.array(Z.row(i),float))) for i in range(Z.rows)]),
            "dimensions":vec([X.rows,X.cols,W.rows])}

XOR_X=((0,0),(0,1),(1,0),(1,1))
XOR_Y=(0,1,1,0)
def xor_linear(weights=(1,1),bias="-1/2"):
    W=vec(weights);b=rat(bias);X=mat(XOR_X)
    if W.rows!=2:raise ValueError("兩個權重")
    z=X*W+sp.ones(4,1)*b;p=z.applyfunc(sigma_exact);pred=vec([int(bool(v>=0)) for v in z]);y=vec(XOR_Y)
    return {"X":X,"labels":y,"weights":W,"bias":b,"scores":z,"probabilities":p,"predictions":pred,"errors":(pred-y).applyfunc(abs)}

def xor_interaction(weights=(1,1,-2),bias="-1/2",gain=10):
    X=mat(XOR_X);W=vec(weights);b,k=map(rat,(bias,gain))
    if W.rows!=3 or k<=0:raise ValueError("三個權重，gain 需正")
    Phi=sp.Matrix([[a,c,a*c] for a,c in XOR_X]);z=Phi*W+sp.ones(4,1)*b;p=(k*z).applyfunc(sigma_exact)
    return {"X":X,"labels":vec(XOR_Y),"features":Phi,"weights":W,"bias":b,"gain":k,"scores":z,"scaled_scores":k*z,
            "probabilities":p,"predictions":vec([int(bool(v>=0)) for v in z])}

def xor_hidden(gain=10,or_threshold="1/2",and_threshold="3/2",output_threshold="1/2"):
    k,a,b,c=map(rat,(gain,or_threshold,and_threshold,output_threshold))
    if k<=0:raise ValueError("gain 需正")
    X=mat(XOR_X);sums=X*sp.ones(2,1);Z=sp.Matrix.hstack(k*(sums-sp.ones(4,1)*a),k*(sums-sp.ones(4,1)*b));H=Z.applyfunc(sigma_exact)
    out=k*(H[:,0]-H[:,1]-sp.ones(4,1)*c);p=out.applyfunc(sigma_exact)
    axis=np.linspace(-.25,1.25,81);GX,GY=np.meshgrid(axis,axis);hs1=sigmoid(float(k)*(GX+GY-float(a)));hs2=sigmoid(float(k)*(GX+GY-float(b)));field=sigmoid(float(k)*(hs1-hs2-float(c)))
    return {"X":X,"labels":vec(XOR_Y),"gain":k,"thresholds":vec([a,b,c]),"hidden_scores":Z,"hidden_outputs":H,
            "output_scores":out,"probabilities":p,"predictions":vec([int(float(z)>=0) for z in out]),
            "axis":axis,"hidden_or_grid":hs1,"hidden_and_grid":hs2,"probability_grid":field}

def two_layer(W1=((1,-1),(2,1)),b1=(0,-1),W2=((1,2),),b2=("-1/2",),features=(1,2)):
    A,B=mat(W1),mat(W2);u,v,x=vec(b1),vec(b2),vec(features)
    if A.cols!=x.rows or A.rows!=u.rows or B.cols!=A.rows or B.rows!=v.rows:raise ValueError("矩陣相鄰維度與 bias 長度需吻合")
    z1=A*x+u;h=z1.applyfunc(sigma_exact);z2=B*h+v;p=z2.applyfunc(sigma_exact)
    return {"W1":A,"b1":u,"W2":B,"b2":v,"input":x,"first_contributions":A*sp.diag(*list(x)),
            "hidden_scores":z1,"hidden_outputs":h,"second_contributions":B*sp.diag(*list(h)),"output_scores":z2,"output_probabilities":p,
            "dimensions":vec([x.rows,h.rows,p.rows]),"parameter_count":A.rows*A.cols+u.rows+B.rows*B.cols+v.rows}

def affine_composition(W1=((1,-1),(2,1)),b1=(0,-1),W2=((1,2),),b2=("-1/2",),features=(1,2)):
    A,B=mat(W1),mat(W2);u,v,x=vec(b1),vec(b2),vec(features)
    if A.cols!=x.rows or A.rows!=u.rows or B.cols!=A.rows or B.rows!=v.rows:raise ValueError("矩陣維度需吻合")
    W=B*A;b=B*u+v;direct=B*(A*x+u)+v;collapsed=W*x+b;nonlinear=B*(A*x+u).applyfunc(sigma_exact)+v
    return {"W1":A,"b1":u,"W2":B,"b2":v,"input":x,"composed_W":W,"composed_bias":b,"two_affine_output":direct,
            "collapsed_output":collapsed,"composition_residual":direct-collapsed,"with_hidden_sigmoid_score":nonlinear,"nonlinear_difference":nonlinear-collapsed}

def background_bias(strength=4,threshold="1/2"):
    k=rat(strength);tau=probability(threshold)
    if k<=0:raise ValueError("strength 需正")
    datasets={"training":((0,0),(1,1)),"shifted":((0,1),(1,0)),"balanced":XOR_X};out={"strength":k,"threshold":tau}
    for name,rows in datasets.items():
        X=mat(rows);y=X[:,0];foreground=(k*(X[:,0]-sp.ones(X.rows,1)/2)).applyfunc(sigma_exact)
        background=(k*(X[:,1]-sp.ones(X.rows,1)/2)).applyfunc(sigma_exact)
        pred=sp.Matrix.hstack(vec([int(bool(q>=tau)) for q in foreground]),vec([int(bool(q>=tau)) for q in background]))
        accuracy=vec([sp.Rational(sum(pred[i,j]==y[i] for i in range(X.rows)),X.rows) for j in range(2)])
        out.update({name+"_X":X,name+"_labels":y,name+"_probabilities":sp.Matrix.hstack(foreground,background),name+"_predictions":pred,name+"_accuracy":accuracy})
    return out

FUNCTIONS={f.__name__:f for f in [feature_counts,link,linear_clip,mail_score,boundary,odds_shift,loss_shapes,batch_step,train,learning_rates,finite_difference,repeated_features,separable,feature_scaling,thresholds,independent_sigmoids,flatten_pixels,multiclass_layer,xor_linear,xor_interaction,xor_hidden,two_layer,affine_composition,background_bias]}
DEFAULTS=[(name,{}) for name in FUNCTIONS]
class Store:
    def __init__(self):self.arrays={};self.exact={};self.float_keys=[]
    def put(self,prefix,values):
        keys=[]
        for name,v in values.items():
            key=prefix+"_"+name
            if isinstance(v,np.ndarray):
                a=np.array(v,dtype=float);self.float_keys.append(key)
            else:
                M=v if isinstance(v,sp.MatrixBase) else sp.Matrix([v]);a=np.array(M.evalf(),dtype=float)
                self.exact[key]={"shape":list(M.shape),"values":[str(z) for z in M]}
            if not np.all(np.isfinite(a)):raise ValueError("Nonfinite output: "+key)
            self.arrays[key]=a;keys.append(key)
        return keys
    def save(self,out,cases,seed):
        out=Path(out);out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/"arrays.npz",**self.arrays)
        report={"lesson_id":LID,"seed":seed,"cases":cases,"exact_arrays":self.exact,"float_keys":self.float_keys,
                "array_count":len(self.arrays),"saved_values":sum(a.size for a in self.arrays.values()),
                "exact_array_count":len(self.exact),"float_array_count":len(self.float_keys)}
        (out/"results.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
        return report
def build(out,seed=84,fresh_count=10):
    S=Store();cases=[]
    for name,params in DEFAULTS:
        keys=S.put(name,FUNCTIONS[name](**params));cases.append({"name":name,"kind":name,"parameters":params,"array_keys":keys})
    rng=np.random.default_rng(seed)
    for i in range(fresh_count):
        params={"features":[int(z) for z in rng.integers(0,6,3)],"weights":[str(sp.Rational(int(z),4)) for z in rng.integers(-8,9,3)],
                "bias":str(sp.Rational(int(rng.integers(-5,6)),3)),"threshold":"1/2"}
        name=f"fresh_mail_{i:02d}";keys=S.put(name,mail_score(**params));cases.append({"name":name,"kind":"mail_score","parameters":params,"array_keys":keys})
    return S.save(out,cases,seed),S.arrays
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--out",default=f"experiments/output/{LID}/main");ap.add_argument("--seed",type=int,default=84);a=ap.parse_args()
    report,_=build(a.out,a.seed);print(json.dumps({k:v for k,v in report.items() if k not in ("cases","exact_arrays","float_keys")},ensure_ascii=False))
