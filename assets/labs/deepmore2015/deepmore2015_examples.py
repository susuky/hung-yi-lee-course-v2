"""Worked calculations for MLDS 2015 More Tips (lecture-aligned conventions).

Run: python deepmore2015_examples.py
All parameter values and every update are saved to results.json.
"""
from pathlib import Path
import itertools, json, math
import numpy as np

HERE = Path(__file__).resolve().parent

def softmax(z):
    z = np.asarray(z, dtype=float)
    e = np.exp(z-z.max())
    return e/e.sum()

def sigmoid(z):
    z=np.asarray(z,dtype=float)
    return np.exp(-np.logaddexp(0,-z))

def finite_difference(fn, p, h=1e-5):
    p=np.array(p,dtype=float)
    ans=np.zeros_like(p)
    for i in range(p.size):
        a=p.copy();b=p.copy();a.flat[i]+=h;b.flat[i]-=h
        ans.flat[i]=(fn(a)-fn(b))/(2*h)
    return ans

def output_losses(z_values=(-10,-4,0,4,10), target=0.):
    rows=[]
    for z in z_values:
        a=float(sigmoid(z));s=a*(1-a)
        rows.append(dict(z=z,sigmoid=a,sigmoid_slope=s,
          half_sse=.5*(a-target)**2,half_sse_dz=(a-target)*s,
          binary_ce=float(np.logaddexp(0,z)-target*z),binary_ce_dz=a-target))
    return dict(z_values=z_values,target=target,rows=rows,
       source="v7 pp21-22: half squared error; stable BCE is an explicit comparison")

def maxout_example(eta=.01):
    x=np.array([1.,2.])
    A=np.array([[2.,1.],[.5,1.],[-1.,0.],[1.,0.]])
    ba=np.zeros(4)
    B=np.array([[0.,1.],[0.,2.],[.5,.5],[.5,-.5]])
    bb=np.zeros(4);target=np.array([.5,1.5])
    p=np.r_[A.ravel(),ba,B.ravel(),bb]
    def forward(p):
        A=p[:8].reshape(4,2);ba=p[8:12]
        B=p[12:20].reshape(4,2);bb=p[20:]
        z1=A@x+ba;i1=np.argmax(z1.reshape(2,2),axis=1)+[0,2]
        a=z1[i1];z2=B@a+bb;i2=np.argmax(z2.reshape(2,2),axis=1)+[0,2]
        y=z2[i2]
        return z1,i1,a,z2,i2,y,.5*float(np.sum((y-target)**2))
    z1,i1,a,z2,i2,y,L=forward(p)
    d2=np.zeros(4);d2[i2]=y-target
    da=B.T@d2;d1=np.zeros(4);d1[i1]=da
    dA=np.outer(d1,x);dB=np.outer(d2,a);dx=A.T@d1
    grad=np.r_[dA.ravel(),d1,dB.ravel(),d2]
    fd=finite_difference(lambda q:forward(q)[-1],p)
    pnew=p-eta*grad
    nz1,ni1,na,nz2,ni2,ny,nL=forward(pnew)
    return dict(x=x,A=A,bias1=ba,B=B,bias2=bb,target=target,
      z1=z1,winner1_1based=i1+1,a1=a,z2=z2,winner2_1based=i2+1,
      output=y,loss=L,delta2=d2,hidden_gradient=da,delta1=d1,
      gradient_A=dA,gradient_bias1=d1,gradient_B=dB,gradient_bias2=d2,
      gradient_x=dx,parameters=p,gradient=grad,finite_difference=fd,
      maximum_fd_error=float(np.max(np.abs(grad-fd))),eta=eta,
      updated_parameters=pnew,updated_z1=nz1,updated_a1=na,
      updated_z2=nz2,updated_output=ny,updated_loss=nL,
      updated_winner1_1based=ni1+1,updated_winner2_1based=ni2+1,
      source="v7 pp15-19 winner pattern; numerical parameters newly specified")

def softmax_example(z=(3.,1.,-3.), target=0):
    z=np.array(z);p=softmax(z);t=np.eye(len(z))[target]
    J=np.diag(p)-np.outer(p,p)
    loss=float(np.logaddexp.reduce(z)-z[target])
    grad=p-t
    fd=finite_difference(lambda q:float(np.logaddexp.reduce(q)-q[target]),z)
    return dict(logits=z,exponentials=np.exp(z),probabilities=p,target_index0=target,
      jacobian=J,target_probability_derivative=J[target],loss=loss,
      ce_gradient=grad,gradient_sum=float(grad.sum()),finite_difference=fd,
      shifted_probabilities=softmax(z+1000),
      source="v7 pp24-28; exact exponential values alongside rounded lecture values")

def preprocess_example():
    X=np.array([[1.,2.],[2.,1.],[3.,4.],[4.,5.]])
    mean=X.mean(axis=0);center=X-mean;std=np.sqrt((center**2).mean(axis=0))
    standard=center/std
    cov=center.T@center/len(X)
    eigenvalues,U=np.linalg.eigh(cov);order=np.argsort(eigenvalues)[::-1]
    eigenvalues=eigenvalues[order];U=U[:,order]
    for k in range(U.shape[1]):
        if U[np.argmax(np.abs(U[:,k])),k]<0:U[:,k]*=-1
    rotate=center@U
    whiten=rotate/np.sqrt(eigenvalues)
    x=np.array([2.,3.]);delta=-.4
    return dict(X=X,population_mean=mean,population_std=std,centered=center,
      standardized=standard,standardized_mean=standard.mean(axis=0),
      standardized_variance=(standard**2).mean(axis=0),covariance=cov,
      eigenvalues=eigenvalues,eigenvectors=U,rotated=rotate,whitened=whiten,
      whitened_covariance=whiten.T@whiten/len(X),
      one_sample_x=x,one_sample_delta=delta,one_sample_weight_gradient=x*delta,
      source="v7 pp30,90,94; population (1/n) covariance and standard deviation")

def momentum_example(eta=.08, momentum=.8, steps=120):
    H=np.diag([1.,10.]);initial=np.array([4.,2.])
    def loss(w):return .5*float(w@H@w)
    methods={}
    for name in ["gd","momentum","nag"]:
        w=initial.copy();v=np.zeros(2);rows=[]
        for t in range(1,steps+1):
            before=w.copy();oldv=v.copy()
            point=w+momentum*v if name=="nag" else w.copy()
            g=H@point
            v=-eta*g if name=="gd" else momentum*v-eta*g
            w=w+v
            rows.append(dict(step=t,before=before,velocity_before=oldv,
               gradient_point=point,gradient=g,velocity=v.copy(),after=w.copy(),loss=loss(w)))
        methods[name]=dict(steps=rows,final=w,final_loss=loss(w))
    theta=np.array([1.,-2.]);v=np.array([.3,.2]);look=theta+momentum*v
    return dict(H=H,initial=initial,eta=eta,momentum=momentum,steps=steps,
       initial_loss=loss(initial),methods=methods,
       one_step=dict(theta=theta,velocity=v,lookahead=look,
         gradient_current=H@theta,gradient_lookahead=H@look,
         cm_velocity=momentum*v-eta*(H@theta),
         nag_velocity=momentum*v-eta*(H@look)),
       quadratic_nag_effective_momentum=momentum*(1-eta*np.diag(H)),
       source="v7 pp36-41/92-93; eta=lecture mu, momentum=lecture lambda")

def sign_counterexample(eta=.1):
    g=np.array([.9,-.1,-.1,-.1,-.1]);sign=np.sign(g)
    return dict(gradients=g,signs=sign,mean_gradient=float(g.mean()),
      mean_sign=float(sign.mean()),sum_gradient=float(g.sum()),
      sum_sign=float(sign.sum()),eta=eta,mean_sgd_step=-eta*float(g.mean()),
      mean_sign_step=-eta*float(sign.mean()),successive_fixed_gradient_sgd=-eta*np.cumsum(g),
      successive_sign_steps=-eta*np.cumsum(sign),
      source="v7 p47, fixed-location expected update comparison")

def adagrad_rms_example(g=(-2.,-1.,0.,2.,.5),eta=.1,rho=.9,epsilon=1e-8):
    g=np.array(g);ss=0.;ema=None;w_ada=0.;w_rms=0.;rows=[]
    for i,gi in enumerate(g):
        ss+=gi*gi;mean=ss/(i+1)
        ema=gi*gi if i==0 else rho*ema+(1-rho)*gi*gi
        scheduled=eta/math.sqrt(i+1)
        cancelled=scheduled/math.sqrt(mean) if mean else None
        ada_step=-eta*gi/(math.sqrt(ss)+epsilon)
        rms_step=-eta*gi/(math.sqrt(ema)+epsilon)
        w_ada+=ada_step;w_rms+=rms_step
        rows.append(dict(index0=i,g=gi,sum_squares=ss,mean_square=mean,
          rms_all=math.sqrt(mean),scheduled_eta=scheduled,
          coefficient_before_epsilon=cancelled,
          equivalent_coefficient=eta/math.sqrt(ss) if ss else None,
          rmsprop_mean_square=ema,rmsprop_rms=math.sqrt(ema),
          adagrad_step=ada_step,rmsprop_step=rms_step,
          adagrad_parameter=w_ada,rmsprop_parameter=w_rms))
    return dict(gradients=g,eta=eta,rho=rho,epsilon=epsilon,epsilon_location="outside sqrt",
      initial_rmsprop_state="g0 squared",rows=rows,
      source="v7 pp49-52; sigma0=abs(g0), scheduled eta/sqrt(t+1)")

def rprop_example(initial=1.3,initial_step=.5,iterations=18):
    w=initial;step=initial_step;previous_g=0.;previous_delta=0.;rows=[]
    for t in range(1,iterations+1):
        before=w;g=w;product=previous_g*g;oldstep=step;oldg=previous_g
        if product>0:
            step=min(step*1.2,50.)
            delta=-float(np.sign(g))*step;w+=delta
            previous_g=g;previous_delta=delta;branch="same_sign"
        elif product<0:
            step=max(step*.5,1e-6)
            delta=-previous_delta;w+=delta
            previous_g=0.;branch="sign_flip_backtrack"
        else:
            delta=-float(np.sign(g))*step;w+=delta
            previous_g=g;previous_delta=delta;branch="zero_product"
        rows.append(dict(step=t,before=before,gradient=g,previous_gradient=oldg,
          sign_product=product,old_step_size=oldstep,step_size=step,branch=branch,
          actual_delta=delta,after=w,loss=.5*w*w,
          stored_gradient=previous_g,stored_previous_delta=previous_delta))
    return dict(objective="0.5*w*w",initial=initial,initial_step=initial_step,
      eta_plus=1.2,eta_minus=.5,delta_min=1e-6,delta_max=50.,rows=rows,
      source="Riedmiller/Braun 1993 pp2-3 original backtracking RPROP; v7 p85 is abbreviated")

def adadelta_adam_example(g=(2.,-1.,0.,3.),rho=.95,epsilon_delta=1e-6,
                         eta=.1,beta1=.9,beta2=.999,epsilon_adam=1e-8):
    eg2=edx2=m=v=wd=wa=0.;rows=[]
    for t,gi in enumerate(g,1):
        old_edx2=edx2
        eg2=rho*eg2+(1-rho)*gi*gi
        numerator=math.sqrt(edx2+epsilon_delta)
        denominator=math.sqrt(eg2+epsilon_delta)
        dd=-numerator/denominator*gi
        edx2=rho*edx2+(1-rho)*dd*dd;wd+=dd
        m=beta1*m+(1-beta1)*gi
        v=beta2*v+(1-beta2)*gi*gi
        mh=m/(1-beta1**t);vh=v/(1-beta2**t)
        da=-eta*mh/(math.sqrt(vh)+epsilon_adam);wa+=da
        rows.append(dict(step=t,g=gi,adadelta_previous_update_square=old_edx2,
         adadelta_gradient_square=eg2,adadelta_numerator=numerator,
         adadelta_denominator=denominator,adadelta_delta=dd,
         adadelta_update_square=edx2,adadelta_parameter=wd,
         adam_m=m,adam_v=v,adam_m_hat=mh,adam_v_hat=vh,
         adam_delta=da,adam_parameter=wa,
         uncorrected_adam_delta=-eta*m/(math.sqrt(v)+epsilon_adam)))
    return dict(gradients=g,rho=rho,epsilon_delta=epsilon_delta,
       eta=eta,beta1_old_value_weight=beta1,beta2_old_value_weight=beta2,
       v1_beta1_new_gradient_weight=1-beta1,v1_beta2_new_gradient_weight=1-beta2,
       epsilon_adam=epsilon_adam,rows=rows,
       source="ADADELTA2012 Algorithm1 p3; Adam2014v1 Algorithm1 p2 with beta convention converted")

def weight_decay_example(eta=.1,lam=.2,noise_variance=.04):
    x=np.array([1.,2.]);w=np.array([2.,-1.]);b=.5;y=1.
    pred=float(w@x+b);res=pred-y
    data_loss=.5*res*res;penalty=.5*lam*float(w@w)
    data_g=res*x;reg_g=lam*w;g=data_g+reg_g;gb=res
    nw=w-eta*g;nb=b-eta*gb
    newres=float(nw@x+nb-y)
    return dict(x=x,w=w,b=b,target=y,prediction=pred,residual=res,
      half_sse=data_loss,lambda_=lam,penalty=penalty,total=data_loss+penalty,
      data_gradient_w=data_g,penalty_gradient_w=reg_g,total_gradient_w=g,
      gradient_bias=gb,eta=eta,shrink_factor=1-eta*lam,
      shrink_part=(1-eta*lam)*w,data_step=-eta*data_g,
      updated_w=nw,updated_bias=nb,
      updated_data_loss=.5*newres*newres,updated_penalty=.5*lam*float(nw@nw),
      updated_total=.5*newres*newres+.5*lam*float(nw@nw),
      independent_input_noise_variance=noise_variance,
      expected_noisy_half_sse=data_loss+.5*noise_variance*float(w@w),
      noise_extra=.5*noise_variance*float(w@w),
      source="v7 pp60-62; lambda/2 sum weights squared, no bias penalty, no 1/n factor")

def dropout_example(q=.7):
    a=np.array([2.,1.,-1.]);w=np.array([1.,-1.,1.]);b=.2;y=1.
    W=np.array([[1.,-.5,.25],[-.5,.75,-1.]])
    bc=np.array([.2,-.1])
    H=np.array([[1.,1.,0.],[-1.,0.,1.]])
    bh=np.array([-.3,.2]);O=np.array([[1.,-1.],[-.5,1.]])
    rows=[]
    for tup in itertools.product((0,1),repeat=3):
        mask=np.array(tup);prob=q**mask.sum()*(1-q)**(3-mask.sum())
        inp=mask*a;z=float(w@inp+b);res=z-y
        logits=W@inp+bc;pred=softmax(logits)
        h=np.maximum(H@inp+bh,0);deep_logits=O@h+bc
        rows.append(dict(mask=mask,probability=prob,input=inp,z=z,
          relu=max(0,z),half_sse=.5*res*res,
          gradient_w=res*inp,gradient_bias=res,
          logits=logits,probabilities=pred,
          deep_hidden=h,deep_logits=deep_logits,deep_probabilities=softmax(deep_logits)))
    probs=np.array([r["probability"] for r in rows])
    def avg(key):return np.tensordot(probs,np.array([r[key] for r in rows]),axes=1)
    mean_logits=avg("logits")
    log_geomean=avg("logits")-sum(r["probability"]*float(np.logaddexp.reduce(r["logits"])) for r in rows)
    geometric=np.exp(log_geomean);normalized=geometric/geometric.sum()
    mean_deep_logits=avg("deep_logits");deep_scaled_hidden=np.maximum(H@(q*a)+bh,0)
    var=q*(1-q)*float(np.sum((w*a)**2))
    return dict(keep_probability=q,drop_probability=1-q,a=a,w=w,bias=b,target=y,
       classifier_W=W,classifier_bias=bc,deep_H=H,deep_hidden_bias=bh,deep_O=O,
       masks=rows,probability_sum=float(probs.sum()),expected_z=avg("z"),
       lecture_notes_linear=dict(inputs=[[0,0],[1,0],[0,-1],[1,-1]],
          weights=[1,2],outputs=[0,1,-2,-1],uniform_mean=-.5,
          mean_input=[.5,-.5],output_at_mean=-.5,keep_probability=.5),
       variance_z=sum(r["probability"]*(r["z"]-avg("z"))**2 for r in rows),
       analytic_variance_z=var,scaled_full_z=float(w@(q*a)+b),
       expected_relu=avg("relu"),relu_of_mean=max(0,float(avg("z"))),
       expected_half_sse=avg("half_sse"),
       half_sse_at_mean=.5*float(avg("z")-y)**2,
       variance_extra_half_sse=.5*var,expected_gradient_w=avg("gradient_w"),
       expected_gradient_bias=avg("gradient_bias"),
       expected_logits=mean_logits,arithmetic_mean_probabilities=avg("probabilities"),
       geometric_unnormalized=geometric,normalized_geometric_probabilities=normalized,
       softmax_expected_logits=softmax(mean_logits),scaled_full_probabilities=softmax(W@(q*a)+bc),
       expected_deep_hidden=avg("deep_hidden"),deep_hidden_at_scaled_input=deep_scaled_hidden,
       expected_deep_logits=mean_deep_logits,deep_normalized_geometric=softmax(mean_deep_logits),
       deep_scaled_full_logits=O@deep_scaled_hidden+bc,
       deep_scaled_full_probabilities=softmax(O@deep_scaled_hidden+bc),
       source="v7 pp64-74; traditional dropout, probability-weighted subnetworks, bias kept")

def dropconnect_example(q=.5):
    x=np.array([1.,2.]);W=np.array([[1.,-1.],[.5,1.]]);b=np.array([.1,-.2])
    rows=[]
    for tup in itertools.product((0,1),repeat=4):
        mask=np.array(tup).reshape(2,2)
        prob=q**mask.sum()*(1-q)**(4-mask.sum())
        u=(W*mask)@x+b
        rows.append(dict(mask=mask,probability=prob,preactivation=u,activation=np.maximum(u,0)))
    mean=sum(r["probability"]*r["preactivation"] for r in rows)
    var=sum(r["probability"]*(r["preactivation"]-mean)**2 for r in rows)
    return dict(x=x,W=W,bias=b,keep_probability=q,drop_probability=1-q,
      masks=rows,expected_preactivation=mean,analytic_mean=q*(W@x)+b,
      preactivation_variance=var,analytic_variance=q*(1-q)*((W*W)@(x*x)),
      expected_relu=sum(r["probability"]*r["activation"] for r in rows),
      relu_of_expected_preactivation=np.maximum(mean,0),
      source="Wan2013 DropConnect; enumerate independent weight masks before activation")

def evaluate():
    return dict(output_losses=output_losses(),maxout=maxout_example(),
       softmax=softmax_example(),preprocessing=preprocess_example(),
       momentum_nag=momentum_example(),sign_counterexample=sign_counterexample(),
       adagrad_rmsprop=adagrad_rms_example(),rprop=rprop_example(),
       adadelta_adam=adadelta_adam_example(),weight_decay=weight_decay_example(),
       dropout=dropout_example(),dropconnect=dropconnect_example())

def plain(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [plain(v) for v in x]
    return x

if __name__=="__main__":
    result=plain(dict(lesson_ids=["deepmore2015-activation-softmax",
          "deepmore2015-momentum-adaptive","deepmore2015-weight-decay-dropout"],
       dtype="float64",groups=evaluate()))
    out=HERE/"results.json";out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(dict(groups=list(result["groups"]),path=str(out),
      maxout_initial=result["groups"]["maxout"]["loss"],
      maxout_updated=result["groups"]["maxout"]["updated_loss"],
      dropout_expected_loss=result["groups"]["dropout"]["expected_half_sse"]),ensure_ascii=False))
