from pathlib import Path
import json, math
import numpy as np

ROOT=Path(__file__).resolve().parent
def sigmoid(z):
    z=np.asarray(z,dtype=float)
    return np.exp(-np.logaddexp(0,-z))
def softmax(z):
    z=np.asarray(z,dtype=float);v=np.exp(z-z.max(axis=-1,keepdims=True));return v/v.sum(axis=-1,keepdims=True)
def serial(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,dict):return {k:serial(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [serial(x) for x in v]
    return v
def fd(fn,p,eps=1e-6):
    p=np.asarray(p,float);out=np.zeros_like(p)
    for k in range(p.size):
        a=p.copy();b=p.copy();a.flat[k]+=eps;b.flat[k]-=eps
        out.flat[k]=(fn(a)-fn(b))/(2*eps)
    return out

def carry_addition():
    def add(a,b):
        aa=str(a)[::-1];bb=str(b)[::-1];carry=0;steps=[];digits=[]
        for t in range(max(len(aa),len(bb))):
            x=int(aa[t]) if t<len(aa) else 0;y=int(bb[t]) if t<len(bb) else 0
            s=x+y+carry;c=int(s>=10);d=s-10*c
            steps.append(dict(time=t+1,x=[x,y],carry_before=carry,total=s,carry_after=c,digit=d))
            carry=c;digits.append(d)
        if carry:digits.append(carry)
        return dict(a=a,b=b,steps=steps,least_significant_first=digits,result=sum(d*10**i for i,d in enumerate(digits)))
    return dict(original=add(144,177),boundary_ten=add(5,5),long_carry=add(999,1))

WI=np.array([[.4,-.3],[.2,.5]])
WH=np.array([[.6,-.2],[.1,.4]])
BH=np.array([-.1,.05]);WO=np.array([[.7,-.4],[-.2,.6]]);BO=np.array([.1,-.1])
H0=np.array([.2,-.1]);XX=np.array([[1.,0.],[0.,1.],[1.,0.]])
def rnn_forward(X=XX,h0=H0,jordan=False):
    h=np.array(h0,float);feedback=h.copy();steps=[]
    for t,x in enumerate(X):
        pre=WI@x+WH@feedback+BH;h=sigmoid(pre);logits=WO@h+BO;p=softmax(logits)
        steps.append(dict(t=t+1,x=x,feedback_before=feedback,pre=pre,h=h,logits=logits,p=p))
        feedback=p if jordan else h
    return steps
def state_and_order():
    return dict(Wi=WI,Wh=WH,bh=BH,Wo=WO,bo=BO,h0=H0,X=XX,forward=rnn_forward(),
       reversed=rnn_forward(XX[::-1][[1,0,2]]),reordered_X=XX[::-1][[1,0,2]],
       reset_each_step=[rnn_forward([x],H0)[0] for x in XX],
       same_current_input_times=[1,3])
def jordan_feedback():
    return dict(Wi=WI,Wh=WH,bh=BH,Wo=WO,bo=BO,initial_feedback=H0,X=XX,
       elman=rnn_forward(),jordan=rnn_forward(jordan=True),
       convention="Both feedback vectors have size2 here; Jordan feeds the previous softmax output.")
def parameter_counts():
    rows=[]
    for D,H,K in [(3,4,2),(40,500,1000)]:
        head=K*(H+1);dense=H*(D+1);rnn=H*(D+H+1);lstm=4*rnn
        rows.append(dict(input=D,hidden=H,classes=K,feedforward_hidden=dense,rnn_core=rnn,
            lstm_core=lstm,head=head,rnn_total=rnn+head,lstm_total=lstm+head,total_ratio=(lstm+head)/(rnn+head)))
    return dict(rows=rows,bias_convention="One bias per hidden affine transform; no peepholes; head is shared in the comparison.")

NINE=np.array([[1,0,0],[3,1,0],[2,0,0],[4,1,0],[2,0,0],[1,0,1],[3,-1,0],[6,1,0],[1,0,1]],float)
FIVE=np.array([[3,1,0],[4,1,0],[2,0,0],[1,0,1],[3,-1,0]],float)
def command_trace(X,finite):
    c=0.;rows=[]
    for t,(a,cmd,read) in enumerate(X):
        zi=100*cmd-10;zf=100*cmd+10;zo=100*read-10
        i=float(sigmoid(zi)) if finite else float(cmd==1)
        f=float(sigmoid(zf)) if finite else float(cmd!=-1)
        o=float(sigmoid(zo)) if finite else float(read==1)
        old=c;c=a*i+c*f;y=c*o
        rows.append(dict(t=t+1,x=[a,cmd,read],c_before=old,preactivations=[a,zi,zf,zo],
            candidate=a,input_gate=i,forget_gate=f,output_gate=o,c_after=c,y=y))
    return rows
def command_nine():return dict(inputs=NINE,ideal=command_trace(NINE,False),finite=command_trace(NINE,True),
    slide_blue_values_are_before_input=[0,0,3,3,7,7,7,0,6])
def command_five():return dict(inputs=FIVE,ideal=command_trace(FIVE,False),finite=command_trace(FIVE,True),
    candidate_weights=[1,0,0],gate_weights=[[0,100,0],[0,100,0],[0,0,100]],gate_biases=[-10,10,-10])
def soft_gate_derivatives():
    p=np.array([.7,-.2,1.1,-.4,1.5]) # candidate, zi,zf,zo,cprev
    z,zi,zf,zo,c0=p;i,f,o=sigmoid([zi,zf,zo]);c=z*i+c0*f;y=c*o
    g=np.array([i*o,z*i*(1-i)*o,c0*f*(1-f)*o,c*o*(1-o),f*o])
    def value(v):
        z,zi,zf,zo,c0=v;i,f,o=sigmoid([zi,zf,zo]);return (z*i+c0*f)*o
    return dict(parameter_names=["candidate","input_gate_logit","forget_gate_logit","output_gate_logit","c_previous"],
        parameters=p,gates=[i,f,o],c=c,y=y,gradient=g,finite_difference=fd(value,p),
        convention="Lecture construction uses identity g and h.")

LSTM_P=np.array([.4,-.2,.7,.3, .1,.2,-.3,.4, -.1,.5,0,.2, 1.1,-.05, .1,.2])
def lstm_value_grad(p=LSTM_P,last=False):
    W=p[:4];U=p[4:8];b=p[8:12];v,by,h,c=p[12:]
    X=np.array([.4,-.6,.8]);Y=np.array([.2,-.1,.4]);rows=[];loss=0.
    for t,x in enumerate(X):
        hp,cp=h,c;z=W*x+U*h+b
        i,f,o=sigmoid(z[[0,1,3]]);g=np.tanh(z[2]);c=f*c+i*g;h=o*np.tanh(c);pred=v*h+by
        weight=float(not last or t==len(X)-1);local=weight*(pred-Y[t])**2;loss+=local
        rows.append(dict(t=t+1,x=x,target=Y[t],h_before=hp,c_before=cp,z=z,gates=[i,f,g,o],
            c=c,h=h,prediction=pred,local_loss=local))
    grad=np.zeros(16);dh_next=0.;dc_next=0.;contrib=np.zeros((3,14));back=[]
    for t in range(2,-1,-1):
        r=rows[t];i,f,g,o=r['gates'];tc=np.tanh(r['c'])
        dy=2*(r['prediction']-Y[t])*float(not last or t==2)
        dh=dy*v+dh_next;dc=dc_next+dh*o*(1-tc*tc)
        dz=np.array([dc*g*i*(1-i),dc*r['c_before']*f*(1-f),dc*i*(1-g*g),dh*tc*o*(1-o)])
        q=np.r_[dz*X[t],dz*r['h_before'],dz,dy*r['h'],dy];contrib[t]=q;grad[:14]+=q
        dh_next=float(dz@U);dc_next=dc*f
        back.append(dict(t=t+1,dy=dy,dh=dh,dc=dc,dz=dz,dh_previous=dh_next,dc_previous=dc_next))
    grad[14:]=[dh_next,dc_next]
    return dict(X=X,Y=Y,parameters=p,loss=loss,steps=rows,backward=back[::-1],
        time_parameter_contributions=contrib,gradient=grad)
def lstm_bptt():
    a=lstm_value_grad();b=lstm_value_grad(last=True)
    a['finite_difference']=fd(lambda p:lstm_value_grad(p)['loss'],LSTM_P)
    b['finite_difference']=fd(lambda p:lstm_value_grad(p,last=True)['loss'],LSTM_P)
    return dict(parameter_order="W(i,f,g,o), U(i,f,g,o), b(i,f,g,o), head_weight, head_bias, h0, c0",
        all_labels=a,last_label=b,convention="Standard tanh candidate and tanh(c) output; one shared bias per gate.")

def bigram_smoothing():
    vocab=["ran","jumped","slept"];counts={"dog":[3,0,1],"cat":[0,2,2],"rabbit":[1,0,1]}
    alpha=.1;rows={}
    for k,n in counts.items():
        n=np.array(n,float);raw=n/n.sum();sm=(n+alpha)/(n.sum()+alpha*len(n))
        rows[k]=dict(counts=n,total=n.sum(),mle=raw,add_alpha=sm,sum_smoothed=sm.sum())
    return dict(vocabulary=vocab,alpha=alpha,rows=rows,source_floor_example=.0001,
        note="The normalized add-alpha table is a teaching calculation; the lecture displays a small replacement value.")
def shared_language_head():
    E=np.array([[1.,0.],[.8,.2],[.9,.1]])
    W=np.array([[.2,-.1],[-.2,.1]]);b=np.array([.05,-.05]);eta=.3;target=1
    P=softmax(E@W.T+b);d=P[1].copy();d[target]-=1;gW=np.outer(d,E[1]);gb=d
    Wn=W-eta*gW;bn=b-eta*gb;Pn=softmax(E@Wn.T+bn)
    return dict(contexts=["dog","cat","rabbit"],outputs=["ran","jumped"],fixed_hidden_vectors=E,
        W=W,b=b,probabilities_before=P,training_context="cat",target=target,eta=eta,
        gradient_W=gW,gradient_b=gb,W_after=Wn,b_after=bn,probabilities_after=Pn,
        context_dot_products_with_cat=E@E[1],loss_before=-np.log(P[1,target]),loss_after=-np.log(Pn[1,target]))
def language_sequence():
    tokens=["wreck","a","nice","beach","EOS"];truth_p=np.array([.2,.6,.7,.4,.8])
    return dict(inputs=["START"]+tokens[:-1],targets=tokens,correct_target_probabilities=truth_p,
        token_nll=-np.log(truth_p),sentence_probability=np.prod(truth_p),sentence_nll=-np.log(truth_p).sum(),
        prefix_probability_without_EOS=np.prod(truth_p[:-1]),mean_token_nll=-np.log(truth_p).mean(),
        convention="Each conditional is evaluated under the true prefix during this teacher-forcing calculation.")

RNN_P=np.r_[WI.ravel(),WH.ravel(),BH,WO.ravel(),BO,H0]
def unpack_rnn(p):return p[:4].reshape(2,2),p[4:8].reshape(2,2),p[8:10],p[10:14].reshape(2,2),p[14:16],p[16:18]
def rnn_value_grad(p=RNN_P,weights=None):
    wi,wh,bh,wo,bo,h=unpack_rnn(p);weights=np.ones(3) if weights is None else np.array(weights)
    Y=np.array([1,0,1]);rows=[];loss=0.
    for t,x in enumerate(XX):
        hp=h.copy();z=wi@x+wh@h+bh;h=sigmoid(z);logits=wo@h+bo;probs=softmax(logits)
        l=weights[t]*(np.logaddexp.reduce(logits)-logits[Y[t]]);loss+=l
        rows.append(dict(t=t+1,x=x,h_previous=hp,z=z,h=h,logits=logits,p=probs,target=Y[t],local_loss=l))
    grad=np.zeros(18);carry=np.zeros(2);contrib=np.zeros((3,16));back=[]
    for t in range(2,-1,-1):
        r=rows[t];d=r['p'].copy();d[Y[t]]-=1;d*=weights[t]
        dh=wo.T@d+carry;dz=dh*r['h']*(1-r['h'])
        q=np.r_[np.outer(dz,XX[t]).ravel(),np.outer(dz,r['h_previous']).ravel(),dz,
            np.outer(d,r['h']).ravel(),d];contrib[t]=q;grad[:16]+=q
        carry=wh.T@dz
        back.append(dict(t=t+1,dlogits=d,dh=dh,dz=dz,dh_previous=carry))
    grad[16:]=carry
    return dict(parameters=p,X=XX,Y=Y,loss_weights=weights,steps=rows,loss=loss,
        backward=back[::-1],time_parameter_contributions=contrib,gradient=grad)
def rnn_bptt():
    out={}
    for name,w in [("all",[1,1,1]),("last",[0,0,1])]:
        out[name]=rnn_value_grad(weights=w)
        out[name]['finite_difference']=fd(lambda p:rnn_value_grad(p,w)['loss'],RNN_P)
    return dict(parameter_order="Wi(4), Wh(4), bh(2), Wo(4), bo(2), trainable h0(2)",**out)
def frozen_update():
    eta=.2;a=rnn_value_grad();p_batch=RNN_P-eta*a['gradient']
    p=RNN_P.copy();seq=[]
    for t in range(3):
        w=np.zeros(3);w[t]=1.;r=rnn_value_grad(p,w);before=p.copy();p-=eta*r['gradient']
        seq.append(dict(t=t+1,parameters_before=before,gradient=r['gradient'],parameters_after=p.copy()))
    return dict(eta=eta,initial=RNN_P,batch_gradient=a['gradient'],batch_after=p_batch,
        batch_all_loss=rnn_value_grad(p_batch)['loss'],sequential_updates=seq,sequential_after=p,
        sequential_all_loss=rnn_value_grad(p)['loss'],
        note="The sequential procedure is three SGD updates, evaluated at changing parameters; the single frozen full-sequence gradient uses one parameter point.")
def shared_sum_mean():
    per_use={"recurrent":np.array([.6,-.3,.9]),"last_output":np.array([.5])};eta=.1
    return dict(eta=eta,groups={k:dict(contributions=v,count=len(v),sum=v.sum(),mean=v.mean(),
        sum_update=-eta*v.sum(),mean_update=-eta*v.mean(),eta_to_match_sum_using_mean=eta*len(v)) for k,v in per_use.items()},
        total_loss_mean_scale=1/3,
        note="A mean over whole-sequence losses scales every parameter uniformly; per-use means have group-dependent divisors.")

def scalar_last(p,X,h0,target,start=0):
    wi,wr,b=p;h=float(h0);rows=[]
    for t,x in enumerate(X):
        hp=h;z=wi*x+wr*h+b;h=float(sigmoid(z));rows.append(dict(t=t+1,x=x,h_previous=hp,z=z,h=h))
    loss=(h-target)**2;delta=2*(h-target);g=np.zeros(3);back=[]
    for t in range(len(X)-1,start-1,-1):
        r=rows[t];dz=delta*r['h']*(1-r['h']);q=dz*np.array([r['x'],r['h_previous'],1.])
        g+=q;delta=dz*wr;back.append(dict(t=t+1,dz=dz,parameter_contribution=q,dh_previous=delta))
    return dict(parameters=p,X=X,h0=h0,target=target,steps=rows,loss=loss,gradient=g,
        backward=back[::-1],boundary_hidden_gradient=delta,backward_start=start)
def truncated_bptt():
    p=np.array([.4,.8,-.1]);X=np.array([.2,-.4,.8,1.,-.5,.3]);full=scalar_last(p,X,.2,.6)
    cut=3;boundary=full['steps'][cut-1]['h'];trunc=scalar_last(p,X,.2,.6,cut)
    window=scalar_last(p,X[cut:],boundary,.6);reset=scalar_last(p,X[cut:],.2,.6)
    return dict(full=full,three_step_truncated=trunc,boundary=boundary,preserved_window=window,reset_window=reset,
        truncated_finite_difference=fd(lambda v:scalar_last(v,X[cut:],boundary,.6)['loss'],p),
        convention="The stored h3 is treated as a constant for the window derivative; forward loss is unchanged.")
def bidirectional():
    X=np.array([1.,-.5,.2,1.]);hf=0.;hb=0.;f=[];br=[]
    for x in X:hf=float(sigmoid(.6*x+.4*hf-.1));f.append(hf)
    for x in X[::-1]:hb=float(sigmoid(-.3*x+.7*hb+.2));br.append(hb)
    b=br[::-1];H=np.column_stack([f,b]);W=np.array([[.8,-.4],[-.2,.7]]);bias=np.array([.1,-.1])
    return dict(X=X,forward_params=[.6,.4,-.1],backward_params=[-.3,.7,.2],h0_forward=0,h0_backward=0,
        forward=f,backward_scan_order=br,backward_aligned=b,concatenated=H,Wo=W,bias=bias,probabilities=softmax(H@W.T+bias))
def lecture50(wi,wr,h0=.5):
    return scalar_last(np.array([wi,wr,0.]),np.ones(50),h0,.7)
def scalar_landscape():
    cases=[]
    for name,wi,wr in [("stable",.2,.8),("cliff", -2.5,5.),("saturated",1.,8.)]:
        q=lecture50(wi,wr);q['name']=name
        q['local_jacobians']=np.array([wr*r['h']*(1-r['h']) for r in q['steps']])
        q['initial_to_final_derivative']=float(np.prod(q['local_jacobians']))
        cases.append(q)
    r=1.25;gwi=2*(.5-.7)*.25*(r**50-1)/(r-1)
    return dict(cases=cases,cliff_closed_form=dict(y50=.5,C50=.04,g_wi=gwi,g_wr=.5*gwi,
        dy50_dh0=r**50,local_jacobian=r),source="Lecture PDF11: h0=.5, each input is1.")
def paper50(w,b,x0=.5):
    x=float(x0);dxw=0.;dxb=0.;dx0=1.;rows=[]
    for t in range(50):
        h=float(sigmoid(x));s=h*(1-h);dxw=h+w*s*dxw;dxb=1+w*s*dxb;dx0=w*s*dx0
        x=w*h+b;rows.append(dict(t=t+1,x=x,h=float(sigmoid(x)),dx_dw=dxw,dx_db=dxb,dx_dx0=dx0))
    y=float(sigmoid(x));outer=2*(y-.7)*y*(1-y)
    return dict(w=w,b=b,x0=x0,steps=rows,y50=y,loss=(y-.7)**2,gradient_w_b=[outer*dxw,outer*dxb],
        gradient_x0=outer*dx0)
def paper_initialization():
    w=5.;x0=.5;h0=float(sigmoid(x0));b=x0-w*h0;q=paper50(w,b,x0)
    eq=lecture50(b,w,h0);r=w*h0*(1-h0);geom=(r**50-1)/(r-1);outer=2*(h0-.7)*h0*(1-h0)
    return dict(paper_at_lecture_parameters=paper50(5,-2.5),paper_fixed_point=q,equivalent_activated_initial_state=eq,
        fixed_point_closed_form=dict(x=x0,h=h0,local_jacobian=r,gradient_w_b=[outer*h0*geom,outer*geom]),
        convention="Pascanu Eq8: x is preactivation, x0=.5, E=(sigmoid(x50)-.7)^2. Lecture PDF11 starts the activated state at .5.")
def clipping():
    g=lecture50(-2.5,5.)['gradient'][:2];tau=1.;eta=.05;norm=np.linalg.norm(g);cg=g*min(1,tau/norm)
    p=np.array([-2.5,5.]);un=p-eta*g;cl=p-eta*cg
    return dict(parameters_wi_wr=p,gradient=g,norm=norm,tau=tau,eta=eta,clipped_gradient=cg,clipped_norm=np.linalg.norm(cg),
        unbounded_step=un,clipped_step=cl,loss_before=.04,
        loss_unbounded=lecture50(*un)['loss'],loss_clipped=lecture50(*cl)['loss'],
        zero_gradient_input=[0.,0.],zero_gradient_output=[0.,0.])
def linear_three_paths():
    X=np.array([2.,-1.,3.]);p=np.array([.4,.7,1.2]);h0=.1
    def val(v):
        w,r,o=v;h=h0
        for x in X:h=w*x+r*h
        return o*h
    w,r,o=p;h=h0;states=[]
    for x in X:h=w*x+r*h;states.append(h)
    contributions=o*X*np.array([r*r,r,1.]);g_r=o*(3*r*r*h0+w*(2*X[0]*r+X[1]))
    grad=np.array([contributions.sum(),g_r,h])
    return dict(X=X,parameters_w_r_o=p,h0=h0,states=states,y=val(p),input_weight_contributions=contributions,
        gradient=grad,finite_difference=fd(val,p),convention="Identity activation; all three input-weight copies share w.")
def jacobian_products():
    A=np.array([[.5,4.],[0.,.5]]);D=np.diag([.25,.25]);J=D@A
    def powers(M):return [dict(n=n,matrix=np.linalg.matrix_power(M,n),spectral_norm=np.linalg.norm(np.linalg.matrix_power(M,n),2)) for n in range(1,9)]
    return dict(linear_matrix=A,eigenvalues=np.linalg.eigvals(A).real,linear_powers=powers(A),
        sigmoid_derivative_matrix=D,actual_local_jacobian=J,actual_powers=powers(J),
        convention="This teaching example holds the local Jacobian fixed; finite-time norm can grow even with eigenvalues below1.")
def lstm_cell_path():
    rows=[]
    for f in [.5,.9,.99,1.]:
        rows.append(dict(forget=f,derivatives=[f**n for n in [1,3,10,50,100]]))
    gates=np.array([.9,.8,.95]);writes=np.array([.3,-.2,.1]);c=2.;trace=[]
    for f,u in zip(gates,writes):c=f*c+u;trace.append(c)
    return dict(lengths=[1,3,10,50,100],constant_gates=rows,example=dict(c0=2,forget=gates,write=writes,c=trace,direct_derivative=np.prod(gates)),
        convention="Partial derivative along the cell-state self path, holding gates and write terms fixed.")
def music_probabilities():
    p=np.array([.8,.7,.2,.1]);t=np.array([1.,1.,0.,0.]);loss=-(t*np.log(p)+(1-t)*np.log1p(-p))
    melody=np.array([.4,.2,.1]);norm=melody/melody.sum()
    return dict(chord_probabilities=p,targets=t,note_bce=loss,total_bce=loss.sum(),logit_gradient=p-t,
        chord_threshold=.5,chord_on=(p>=.5).astype(int),melody_sigmoid_scores=melody,
        normalized_melody=norm,melody_cumulative=np.cumsum(norm),uniform_draw=.65,chosen_melody_index=int(np.searchsorted(np.cumsum(norm),.65)),
        bars=12,steps_per_bar=8,steps_per_song=96,chord_units=12,melody_units=13,total_units=25,
        source="Eck & Schmidhuber2002 PDF4–6: independent note sigmoids; threshold chords, normalize melody activations before sampling.")

def main():
    functions=[carry_addition,state_and_order,jordan_feedback,parameter_counts,command_nine,command_five,soft_gate_derivatives,
        lstm_bptt,bigram_smoothing,shared_language_head,language_sequence,rnn_bptt,frozen_update,shared_sum_mean,truncated_bptt,
        bidirectional,scalar_landscape,paper_initialization,clipping,linear_three_paths,jacobian_products,lstm_cell_path,music_probabilities]
    result={"description":"Original lecture calculations and explicitly labelled teaching examples; float64.",
        "examples":{f.__name__:f() for f in functions}}
    ROOT.mkdir(parents=True,exist_ok=True);(ROOT/'results.json').write_text(json.dumps(serial(result),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({"groups":len(functions),"path":str(ROOT/'results.json')}))
    return result
if __name__=='__main__':main()
