"""Small, fully exposed numerical examples for Listen and Translate."""
from pathlib import Path
import json, math, csv, io
import numpy as np
OUT=Path(__file__).resolve().parent
def clean(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    return x
def softmax(z):
    q=np.exp(z-np.max(z,axis=-1,keepdims=True));return q/q.sum(-1,keepdims=True)
def central(f,x,eps=1e-6):
    x=np.array(x,dtype=np.float64);g=np.zeros_like(x)
    for index in np.ndindex(x.shape):
        a=x.copy();b=x.copy();a[index]+=eps;b[index]-=eps
        g[index]=(f(a)-f(b))/(2*eps)
    return g
def dct_matrix(n):
    k=np.arange(n)[:,None];m=np.arange(n)[None,:]
    d=np.sqrt(2/n)*np.cos(np.pi/n*(m+.5)*k);d[0]=1/np.sqrt(n)
    return d
def delta(x,order=1,window=2):
    kernel=np.arange(-window,window+1,dtype=np.float64)
    kernel/=np.square(kernel).sum()
    coeff=np.array([1.])
    for _ in range(order):coeff=np.convolve(coeff,kernel)
    half=len(coeff)//2;p=np.pad(x,(half,half),mode='edge')
    return sum(c*p[j:j+len(x)] for j,c in enumerate(coeff))
def convolution():
    u=np.array([1.,0,1,0]);g=np.array([1.,.5,.25]);x=np.convolve(u,g)
    fx=np.fft.fft(x,8);product=np.fft.fft(u,8)*np.fft.fft(g,8)
    return dict(excitation=u,filter=g,convolution=x,fft_real=fx.real,fft_imag=fx.imag,frequency_product_real=product.real,frequency_product_imag=product.imag,max_difference=float(abs(fx-product).max()),pitch_period_samples=2,pitch_frequency_if_fs8000=4000)
def preemphasis_frames():
    x=np.array([1.,-1,1,-1,.5,.5,-.5,-.5]);a=.95
    y=x-a*np.r_[0,x[:-1]];starts=np.arange(0,5,2)
    window=.54-.46*np.cos(2*np.pi*np.arange(4)/3)
    frames=np.stack([y[s:s+4] for s in starts]);windowed=frames*window
    f=np.fft.rfft(windowed,8)
    return dict(input=x,previous_initial=0,coefficient=a,preemphasis=y,frame_length=4,hop=2,starts=starts,window=window,frames=frames,windowed=windowed,fft_real=f.real,fft_imag=f.imag,power=np.abs(f)**2,fs=8000,fft_size=8,frequency_hz=np.fft.rfftfreq(8,1/8000),example_1second_16000_samples_400frame_160hop_frames=1+(16000-400)//160)
def mel_dct():
    hz=np.array([0.,500,1000,2000,4000,8000]);mel=1127*np.log1p(hz/700)
    power=np.array([0.,1,4,9,16]);bank=np.array([[0,.5,1,.5,0],[0,0,.5,1,.5]])
    energy=bank@power;loge=np.log(energy);d=dct_matrix(2)
    four_log=np.arange(4,dtype=float);d4=dct_matrix(4)
    printed=np.sqrt(2/4)*np.cos(np.pi/4*(np.arange(4)[None,:]-.5)*np.arange(4)[:,None]);printed[0]=.5
    return dict(frequency_hz=hz,mel=mel,power=power,illustrative_triangle_weights=bank,band_energy=energy,log_energy=loge,dct_matrix=d,cepstra=d@loge,four_log_energy=four_log,dct4=d4,cepstra4=d4@four_log,orthogonality=d4@d4.T,constant_log_energy=np.full(4,2.),constant_correct=d4@np.full(4,2.),constant_with_slide_zero_based_minus_half=printed@np.full(4,2.))
def delta_cmn():
    x=np.array([1.,2,4,7,11])
    d=delta(x);dd=delta(x,2);twice=delta(d)
    return dict(input=x,kernel=np.array([-2,-1,0,1,2])/10,first=d,second_convolved_before_edge_repeat=dd,second_repeat_intermediate_edge=twice,delta_of_input_plus7=delta(x+7),first_after_mean_subtraction=d-d.mean(),second_after_mean_subtraction=dd-dd.mean(),linear_ramp_first=delta(np.arange(5,dtype=float)),slope_fit_center=float(np.dot(np.arange(-2,3),x)/10))
def normalization_pool():
    x=np.array([[1.,10],[2,20],[3,30],[4,40],[7,70]])
    pooled=np.stack([x[:4].mean(0),x[4:].mean(0)])
    zero_padded_tail=np.vstack([x[4:],np.zeros((3,2))]).mean(0)
    mean=x.mean(0);std=x.std(0)
    return dict(valid_frames=x,mean=mean,population_std=std,normalized=(x-mean)/std,pool_stride4=pooled,wrong_tail_divide_by4=zero_padded_tail,padded99_mean=np.vstack([x,[99,99]]).mean(0))
def masked_recurrence():
    x=np.array([[1.,10],[2,20],[3,99]]);lengths=np.array([3,2]);h=np.zeros(2);rows=[]
    for t in range(3):
        new=.5*h+x[t];mask=t<lengths;h=np.where(mask,new,h);rows.append(h.copy())
    return dict(time_by_batch=x,lengths=lengths,alpha=.5,masked_states=rows,last=h,unmasked_last=[4.25,111.5],last_gradient_wrt_time_by_batch=[[.25,.5],[.5,1.],[1.,0.]])
def teacher_forcing():
    logits=np.array([[[.2,-.3,.5,0],[-.2,.1,.4,.3],[.5,0,-.1,.2]],[[.3,.4,-.2,.1],[.1,.2,.3,.4],[9,-9,-9,-9]]],float)
    targets=np.array([[3,3,2],[3,2,0]]);mask=np.array([[1,1,1],[1,1,0]],bool)
    probs=softmax(logits);selected=np.take_along_axis(probs,targets[...,None],axis=-1)[...,0]
    nll=-np.log(selected);grad=probs.copy()
    for b,t in np.ndindex(targets.shape):grad[b,t,targets[b,t]]-=1
    grad*=mask[...,None]/mask.sum()
    return dict(vocabulary=['PAD','BOS','EOS','字'],inputs=[[1,3,3],[1,3,0]],targets=targets,mask=mask,logits=logits,probabilities=probs,selected_probabilities=selected,token_nll=nll,loss=float(nll[mask].mean()),valid_count=int(mask.sum()),gradient=grad,masked_token_gradient=grad[1,2])
def sequence_ranking():
    p=[[.8,.8,.4],[.7,.7,.7,.7,.8],[.5,.5,.9],[.9,.1,.9]]
    nll=[float(-np.log(x).sum()) for x in p];mean=[v/len(x) for v,x in zip(nll,p)]
    return dict(token_probabilities_including_eos=p,sequence_probabilities=[math.prod(x) for x in p],nll=nll,mean_nll=mean,sum_winner=int(np.argmin(nll)),mean_winner=int(np.argmin(mean)),interpretation='Illustrative unequal-length candidates; official test options have equal character length.')
def hinge_vectors():
    a=np.array([.2,-.1]);p=np.array([.5,.3]);n=np.array([-.2,.4]);eta=.1
    gp=-a;gn=a;ga=n-p
    def f(z):return max(0,1-z[:2]@z[2:4]+z[:2]@z[4:])
    z=np.r_[a,p,n];g=np.r_[ga,gp,gn];new=z-eta*g
    return dict(audio=a,positive=p,negative=n,margin=1.,positive_score=float(a@p),negative_score=float(a@n),loss=f(z),grad_audio=ga,grad_positive=gp,grad_negative=gn,finite_difference=central(f,z),learning_rate=eta,updated_audio=new[:2],updated_positive=new[2:4],updated_negative=new[4:],updated_loss=f(new),inactive_example={'positive_score':1.4,'negative_score':.2,'loss':0.},boundary_example={'positive_score':1.2,'negative_score':.2,'loss':0.,'chosen_subgradient':0.})
def shared_text_projection():
    a=np.array([.4,-.2]);b=np.array([[.2,-.1],[.3,.4]]);xp=np.array([1.,2]);xn=np.array([-1.,.5]);p=b@xp;n=b@xn
    gp=-np.outer(a,xp);gn=np.outer(a,xn);gb=gp+gn;ga=n-p
    z=np.r_[a,b.ravel()];g=np.r_[ga,gb.ravel()]
    def f(q):aa=q[:2];bb=q[2:].reshape(2,2);return max(0,1-aa@(bb@xp)+aa@(bb@xn))
    new=z-.2*g
    return dict(audio=a,shared_text_matrix=b,positive_input=xp,negative_input=xn,positive_vector=p,negative_vector=n,loss=f(z),positive_branch_gradient=gp,negative_branch_gradient=gn,shared_matrix_gradient=gb,audio_gradient=ga,finite_difference=central(f,z),learning_rate=.2,updated_parameters=new,updated_loss=f(new))
def cosine_scores():
    a=np.array([1.,0]);v=np.array([[1.,1],[3,5],[-1,0],[.2,0]])
    dot=v@a;cos=dot/(np.linalg.norm(v,axis=1)*np.linalg.norm(a))
    return dict(audio=a,candidates=v,dot_scores=dot,cosine_scores=cos,dot_winner=int(dot.argmax()),cosine_winner=int(cos.argmax()),candidate_norms=np.linalg.norm(v,axis=1))
def ngrams(word,n=3):s='<'+word+'>';return [s[i:i+n] for i in range(len(s)-n+1)]
def subword_oov():
    words=['where','there'];parts={w:ngrams(w)+['<'+w+'>'] for w in words}
    keys=sorted({p for a in parts.values() for p in a})
    vectors={s:np.array([(i+1)/10,(-1)**i*(i+2)/20]) for i,s in enumerate(keys)}
    oov='wherever';known=[s for s in ngrams(oov) if s in vectors];unknown=[s for s in ngrams(oov) if s not in vectors]
    total=sum((vectors[s] for s in known),np.zeros(2));average=total/len(known)
    q=np.array([1.,-.2]);cos=lambda v:float(v@q/np.linalg.norm(v)/np.linalg.norm(q))
    return dict(training_words=words,parts=parts,stored_vectors=vectors,training_word_vectors={w:sum((vectors[s] for s in p),np.zeros(2)) for w,p in parts.items()},oov_word=oov,oov_ngrams=ngrams(oov),known_ngrams=known,unseen_ngrams=unknown,oov_known_sum=total,oov_known_mean=average,cosine_sum=cos(total),cosine_mean=cos(average),single_character_example={'seen':'你','seen_trigrams':ngrams('你'),'unseen':'妳','unseen_trigrams':ngrams('妳'),'shared_trigrams':[]},note='Pedagogical explicit dictionary; OOV illustration sums only learned pieces. Full fastText implementations store additional subword parameters.')
def negative_sampling():
    z=np.array([[.2,.1],[-.1,.4]]);v=np.array([[.5,-.2],[-.3,.6],[.2,.2]])
    def calc(q,gradient=False):
        zz=q[:4].reshape(2,2);vv=q[4:].reshape(3,2);u=zz.sum(0);s=vv@u
        loss=np.logaddexp(0,-s[0])+np.logaddexp(0,s[1:]).sum()
        p=1/(1+np.exp(-s));g=p-np.array([1,0,0]);gu=g@vv;gz=np.tile(gu,(2,1));gv=g[:,None]*u
        return (float(loss),s,p,g,gz,gv) if gradient else float(loss)
    q=np.r_[z.ravel(),v.ravel()];loss,s,p,g,gz,gv=calc(q,True);full=np.r_[gz.ravel(),gv.ravel()]
    return dict(subword_vectors=z,context_vectors=v,input_sum=z.sum(0),scores=s,binary_probabilities=p,loss=loss,score_gradients=g,subword_gradients=gz,context_gradients=gv,finite_difference=central(calc,q),learning_rate=.1,updated_parameters=q-.1*full,updated_loss=calc(q-.1*full))
def tiny_seq2seq_forward(q,need_gradient=True):
    # Parameters: enc wx,wh,b; dec wx,wh,b; E[BOS,A,EOS]; output W[3], bias[3].
    ex,eh,eb,dx,dh,db=q[:6];e=q[6:9];w=q[9:12];bias=q[12:15]
    audio=np.array([.3,-.2]);enc=[0.]
    for x in audio:enc.append(np.tanh(ex*x+eh*enc[-1]+eb))
    prev=[0,1,1];target=[1,1,2];dec=[enc[-1]];prob=[];logits=[]
    for token in prev:
        h=np.tanh(dx*e[token]+dh*dec[-1]+db);dec.append(h)
        z=w*h+bias;logits.append(z);prob.append(softmax(z))
    loss=-sum(np.log(p[t]) for p,t in zip(prob,target))
    if not need_gradient:return float(loss)
    grad=np.zeros(15);carry=0.;embedding_contributions=[]
    for t in range(2,-1,-1):
        dz=prob[t].copy();dz[target[t]]-=1
        grad[9:12]+=dz*dec[t+1];grad[12:15]+=dz
        da=(dz@w+carry)*(1-dec[t+1]**2)
        grad[3]+=da*e[prev[t]];grad[4]+=da*dec[t];grad[5]+=da
        contribution=da*dx;grad[6+prev[t]]+=contribution
        embedding_contributions.append({'decoder_step':t+1,'previous_token':prev[t],'gradient_contribution':float(contribution)})
        carry=da*dh
    for t in range(1,-1,-1):
        da=carry*(1-enc[t+1]**2)
        grad[0]+=da*audio[t];grad[1]+=da*enc[t];grad[2]+=da
        carry=da*eh
    return dict(loss=float(loss),encoder_states=enc,decoder_states=dec,logits=logits,probabilities=prob,gradient=grad,embedding_contributions=embedding_contributions,inputs=prev,targets=target)
def tiny_seq2seq():
    q=np.array([.4,.3,-.1,.5,.2,.05,.1,.7,-.2,.6,-.4,.2,.1,-.1,0.])
    r=tiny_seq2seq_forward(q);g=r['gradient'];eta=.1;updated=q-eta*g
    return dict(parameters=q,parameter_names=['enc_wx','enc_wh','enc_b','dec_wx','dec_wh','dec_b','embed_BOS','embed_A','embed_EOS','out_w_BOS','out_w_A','out_w_EOS','out_b_BOS','out_b_A','out_b_EOS'],audio=[.3,-.2],**r,finite_difference=central(lambda z:tiny_seq2seq_forward(z,False),q),learning_rate=eta,updated_parameters=updated,updated_loss=tiny_seq2seq_forward(updated,False))
def same_length_ranking():
    p=np.array([[.3,.7,.8],[.6,.5,.6],[.4,.8,.7],[.8,.4,.4]])
    nll=-np.log(p).sum(1);l=np.full(4,3)
    return dict(token_probabilities_including_eos=p,lengths=l,nll=nll,mean_nll=nll/l,sum_ranking=np.argsort(nll),mean_ranking=np.argsort(nll/l),sequence_probabilities=p.prod(1),conditional_over_four_candidates=p.prod(1)/p.prod(1).sum())
def submission():
    truth=[0,3,2,1];pred=[0,2,2,1];stream=io.StringIO();w=csv.writer(stream,lineterminator='\n');w.writerow(['id','answer']);w.writerows(enumerate(pred,1))
    return dict(gold=truth,prediction=pred,correct=sum(a==b for a,b in zip(truth,pred)),total=4,accuracy=.75,csv=stream.getvalue(),constant_position_accuracy_on_balanced_gold=.25)
def main():
    groups={f.__name__:f() for f in [convolution,preemphasis_frames,mel_dct,delta_cmn,normalization_pool,masked_recurrence,teacher_forcing,sequence_ranking,hinge_vectors,shared_text_projection,cosine_scores,subword_oov,negative_sampling,tiny_seq2seq,same_length_ranking,submission]}
    result={'description':'Self-contained teaching examples. Original-slide formulas and explicit implementation conventions are discussed in the lesson.','dtype':'float64','groups':clean(groups)}
    (OUT/'numeric.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'groups':list(groups),'output':str(OUT/'numeric.json')},ensure_ascii=False))
    return result
if __name__=='__main__':main()
