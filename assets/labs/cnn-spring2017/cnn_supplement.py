from pathlib import Path
import json, math

def softmax(z):
    m=max(z); v=[math.exp(x-m) for x in z]
    return [x/sum(v) for x in v]

def max_pool_1d(x, size=2, stride=2, padding="valid", pad_value=-math.inf):
    if padding=="valid":
        n=max(0,(len(x)-size)//stride+1); padded=list(x)
    else:
        n=math.ceil(len(x)/stride)
        total=max(0,(n-1)*stride+size-len(x))
        before=total//2
        padded=[pad_value]*before+list(x)+[pad_value]*(total-before)
    return [max(padded[j*stride:j*stride+size]) for j in range(n)]

def max_and_mean():
    a=[3.,-1.,-3.,1.]; upstream=[2.,4.]
    def loss(x): return upstream[0]*max(x)+upstream[1]*sum(x)/len(x)
    gradient=[upstream[1]/len(a)+(upstream[0] if i==a.index(max(a)) else 0.) for i in range(len(a))]
    finite=[]
    for i in range(len(a)):
        u=a.copy();v=a.copy();u[i]+=1e-5;v[i]-=1e-5
        finite.append((loss(u)-loss(v))/2e-5)
    return {"input":[a[:2],a[2:]],"max":max(a),"mean":sum(a)/len(a),"upstream":upstream,
            "loss":loss(a),"gradient":[gradient[:2],gradient[2:]],"finite_difference_flat":finite}

def odd_pooling():
    x=[-4.,-3.,-2.]
    return {"input_1d":x,"valid":max_pool_1d(x),
            "same_masked":max_pool_1d(x,padding="same"),
            "literal_zero_padding":max_pool_1d(x,padding="same",pad_value=0.),
            "length11_valid":len(max_pool_1d(list(range(11)))),
            "length11_same":len(max_pool_1d(list(range(11)),padding="same"))}

def softmax_confidence():
    z0=[0.]*10; z10=[10.]+[0.]*9
    p0=softmax(z0);p10=softmax(z10)
    target=1.;other=[-1.,-3.]
    return {"logits0":z0,"p0":p0,"logits10":z10,"p10":p10,
            "own_logit_derivative0":p0[0]*(1-p0[0]),
            "own_logit_derivative10":p10[0]*(1-p10[0]),
            "fixed_target_score":target,"other_scores":other,
            "target_probabilities":[softmax([target,v])[0] for v in other]}

def local_sensitivity():
    x=[.5,1.];delta=[.01,0.]
    def score(v): return v[0]**2+3*v[1]
    gradient=[2*x[0],3.]
    rgb=[-2.,.3,1.2]
    changed=[v+d for v,d in zip(x,delta)]
    return {"input":x,"score":score(x),"gradient":gradient,"delta":delta,
            "linear_prediction":sum(g*d for g,d in zip(gradient,delta)),
            "actual_change":score(changed)-score(x),"rgb_gradient":rgb,"rgb_max_abs":max(abs(g) for g in rgb),
            "occlude_first_drop":score(x)-score([0.,x[1]]),
            "occlude_second_drop":score(x)-score([x[0],0.])}

def l1_l2():
    w=[2.,.4,-1.];lam=.5
    l1=[1. if v>lam else 0. for v in w]
    l2=[max(0.,min(1.,v/(2*lam))) for v in w]
    def objective(x,power): return sum(v*t for v,t in zip(w,x))-lam*sum(abs(t)**power for t in x)
    return {"linear_weights":w,"lambda":lam,"domain":"[0,1]^3",
            "l1_optimum":l1,"l2_optimum":l2,
            "l1_value":objective(l1,1),"l2_value":objective(l2,2),
            "l2_gradient_unconstrained":[v-2*lam*t for v,t in zip(w,l2)]}

def layouts():
    h,w,c=28,28,1;hwc=[[h,w,c]]
    for filters in (25,50):
        h,w,c=h-3+1,w-3+1,filters;hwc.append([h,w,c])
        h,w=(h-2)//2+1,(w-2)//2+1;hwc.append([h,w,c])
    indices=lambda col:[row*6+j+1 for row in range(3) for j in range(col,col+3)]
    return {"channels_last":hwc,"channels_first":[[c,h,w] for h,w,c in hwc],
            "flatten":h*w*c,"first_window_1based":indices(0),"next_window_1based":indices(1)}

def calculate():
    return {f.__name__:f() for f in (max_and_mean,odd_pooling,softmax_confidence,local_sensitivity,l1_l2,layouts)}

if __name__=="__main__":
    result=calculate()
    Path(__file__).with_name("results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))
