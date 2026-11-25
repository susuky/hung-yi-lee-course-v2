"""Small, fully specified examples for ML2017 Fall HW4.
Run: python hw4_examples.py
All calculations here use the numbers printed in the lesson, independently of training.
"""
from pathlib import Path
import json, math, re, string, csv, io
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parent
KERAS_FILTERS = string.punctuation.replace("'", "") + "\t\n"
QUERY = ["today is a good day, but it is hot",
         "today is hot, but it is a good day"]

def sigmoid(z):
    z = np.asarray(z, dtype=float)
    return np.exp(-np.logaddexp(0., -z))

def bce(z, y):
    return np.logaddexp(0., z) - np.asarray(y) * z

def keras_tokens(text):
    return text.lower().translate(str.maketrans({c:" " for c in KERAS_FILTERS})).split()

def tokens(text, punctuation=True):
    ts = re.findall(r"\w+(?:['’]\w+)*|[^\w\s]", text.lower())
    return ts if punctuation else [t for t in ts if any(c.isalnum() for c in t)]

def format_example():
    labeled = ["1 +++$+++ thanks ! i love the color selectors , btw .",
               "0 +++$+++ i feel icky , i need a hug",
               "1 +++$+++ a literal +++$+++ remains in this text"]
    rows = []
    for line in labeled:
        y, sep, text = line.partition("+++$+++")
        rows.append({"label":int(y.strip()), "text":text.strip()})
    test = ["17,i love this, really!", '2,she said "yes", and smiled',
            "400,no, thanks"]
    parsed = []
    for line in test:
        idx, _, text = line.partition(",")
        parsed.append({"id":int(idx), "text":text})
    return {"labeled_lines":labeled, "parsed_labeled":rows,
            "test_lines":test, "parsed_test":parsed}

def tokenizer_example():
    text = "I can't wait!!! It's good, really."
    spaced = "i can ' t wait !"
    return {"text":text, "keras_2_0_8":keras_tokens(text),
            "teaching_keep":tokens(text, True),
            "teaching_drop":tokens(text, False),
            "already_spaced_apostrophe":spaced,
            "keras_spaced":keras_tokens(spaced),
            "query_tokens":[tokens(q, True) for q in QUERY]}

def vocabulary_padding():
    training = ["I have a pen.", "I have an apple."]
    counts = Counter(t for s in training for t in keras_tokens(s))
    ranked = sorted(counts, key=lambda t:-counts[t])
    wi = {t:i+1 for i,t in enumerate(ranked)}
    def encode(s, cap):
        return [wi[t] for t in keras_tokens(s) if t in wi and wi[t] < cap]
    seq = [[1,2], [1,2,3,4,5,6], []]; n = 4
    pre = np.zeros((3,n),dtype=int); post = pre.copy()
    for i,s in enumerate(seq):
        take=s[-n:]
        if take: pre[i,-len(take):]=take
        take=s[:n]
        if take: post[i,:len(take)]=take
    text="An orange and a pen."
    return {"training":training, "counts":dict(counts), "word_index":wi,
            "num_words":5, "actual_usable_indices":[1,2,3,4],
            "test_text":text, "encoded_cap5":encode(text,5),
            "encoded_cap7":encode(text,7),
            "sequences":seq,"maxlen":n,"pre_padding_pre_truncation":pre,
            "post_padding_post_truncation":post,
            "unseen_tokens":[t for t in keras_tokens(text) if t not in wi]}

def memory_parameters():
    n,t,v,d,h = 200000,30,20000,128,512
    emb=v*d; dense=h*256+256; out=256+1
    lstm=4*h*(d+h+1); gru=3*h*(d+h+1)
    return {"examples":n,"length":t,"vocab":v,"float32_bytes":4,
            "dense_onehot_bytes":n*t*v*4,"decimal_GB":n*t*v*4/1e9,
            "binary_GiB":n*t*v*4/2**30,
            "integer_index_bytes":n*t*4,
            "embedding_table_bytes":emb*4,
            "materialized_all_embeddings_bytes":n*t*d*4,
            "legacy_parameters":{"embedding":emb,"lstm":lstm,
                "dense256":dense,"output":out,"total_lstm":emb+lstm+dense+out,
                "gru":gru,"total_gru":emb+gru+dense+out},
            "pytorch_two_bias_lstm_extra":4*h,
            "shapes":{"embedding":[v,d],"lstm_kernel":[d,4*h],
                "lstm_recurrent":[h,4*h],"lstm_bias":[4*h],
                "dense":[h,256],"output":[256,1]}}

def embedding_gradient():
    E=np.array([[0.,0.],[.2,-.1],[-.3,.4],[.5,.6]])
    ids=np.array([1,2,1]); target=np.array([[.1,.2],[0.,.1],[-.1,.3]])
    x=E[ids]; diff=x-target; grad=np.zeros_like(E)
    np.add.at(grad,ids,diff)
    eta=.1; new=E-eta*grad
    return {"E":E,"ids":ids,"target":target,"lookup":x,
            "onehot_lookup":np.eye(4)[ids]@E,
            "loss_half_sum_squared":.5*np.sum(diff**2),
            "position_gradient":diff,"table_gradient":grad,"eta":eta,
            "updated_E":new,"new_loss":.5*np.sum((new[ids]-target)**2)}

def bow_order():
    vocab=["john","likes","to","watch","movies","also","football","games","mary","too"]
    ss=["John likes to watch movies. Mary likes movies too.",
        "John also likes to watch football games."]
    vectors=[[keras_tokens(s).count(t) for t in vocab] for s in ss]
    qv=sorted(set(t for q in QUERY for t in tokens(q,True)))
    qx=np.array([[tokens(q,True).count(t) for t in qv] for q in QUERY])
    w=np.linspace(-.3,.4,len(qv)); bias=.1
    z=qx@w+bias
    return {"source_sentences":ss,"source_vocabulary":vocab,"source_counts":vectors,
            "report_queries":QUERY,"query_vocabulary":qv,"query_counts":qx,
            "weights":w,"bias":bias,"logits":z,"positive_probability":sigmoid(z),
            "all_count_coordinates_equal":bool(np.array_equal(qx[0],qx[1]))}

def rnn_forward(theta, ids):
    e=theta[:3]; wx,wh,bh,wo,bo=theta[3:]; hs=[0.]; xs=[]
    for j in ids:
        x=e[j];xs.append(x);hs.append(float(np.tanh(wx*x+wh*hs[-1]+bh)))
    z=wo*hs[-1]+bo
    return np.array(xs),np.array(hs),z

def rnn_calc(theta, sequences, y):
    total=np.zeros_like(theta); traces=[]; losses=[]
    for ids,target in zip(sequences,y):
        xs,hs,z=rnn_forward(theta,ids); p=float(sigmoid(z)); dz=p-target
        g=np.zeros_like(theta);g[6]=dz*hs[-1];g[7]=dz
        dh=dz*theta[6]; local=[]
        for t in range(len(ids)-1,-1,-1):
            da=dh*(1-hs[t+1]**2)
            g[3]+=da*xs[t];g[4]+=da*hs[t];g[5]+=da
            g[ids[t]]+=da*theta[3]
            local.append({"t":t,"d_hidden":dh,"d_preactivation":da,
                "wx":da*xs[t],"wh":da*hs[t],"bh":da,
                "embedding_row":int(ids[t]),"embedding_contribution":da*theta[3]})
            dh=da*theta[4]
        losses.append(float(bce(z,target)));total+=g
        traces.append({"ids":ids,"inputs":xs,"hidden_including_h0":hs,"logit":z,
            "probability":p,"target":target,"loss":losses[-1],
            "parameter_gradient_before_batch_mean":g,
            "backward_time_steps":list(reversed(local))})
    return float(np.mean(losses)),total/len(y),traces

def rnn_bptt():
    theta=np.array([.8,0.,-.6,1.,.7,.1,1.2,-.1])
    seq=[[0,1,2],[2,1,0],[0,1,0]]; y=[0,1,1]
    loss,g,traces=rnn_calc(theta,seq,y); eps=1e-5;fd=[]
    for j in range(len(theta)):
        a=theta.copy();b=theta.copy();a[j]+=eps;b[j]-=eps
        fd.append((rnn_calc(a,seq,y)[0]-rnn_calc(b,seq,y)[0])/(2*eps))
    eta=.1;new=theta-eta*g; nl,_,nt=rnn_calc(new,seq,y)
    return {"parameter_names":["E_good","E_but","E_hot","wx","wh","bh","wo","bo"],
        "parameters":theta,"word_ids":{"good":0,"but":1,"hot":2},
        "sequences":seq,"targets":y,"loss":loss,"gradient":g,"finite_difference":fd,
        "finite_difference_epsilon":eps,"max_fd_error":float(np.max(np.abs(g-fd))),
        "traces":traces,"eta":eta,"updated_parameters":new,"new_loss":nl,
        "new_probabilities":[t["probability"] for t in nt]}

def lstm_gates():
    xs=np.array([.8,-.6]);wx=np.array([.4,-.2,.6,.3])
    wh=np.array([.1,.5,-.4,.2]);bias=np.array([0.,1.,0.,.1])
    def run(hard):
        h=c=0.;trace=[]
        for t,x in enumerate(xs):
            pre=wx*x+wh*h+bias
            gate=lambda z:np.clip(.2*z+.5,0.,1.) if hard else sigmoid(z)
            i,f,o=gate(pre[[0,1,3]]);g=np.tanh(pre[2])
            cp=c;hp=h;c=f*c+i*g;h=o*np.tanh(c)
            trace.append({"t":t,"x":x,"h_previous":hp,"c_previous":cp,
                "preactivation_ifgo":pre,"i":i,"f":f,"g":g,"o":o,"c":c,"h":h})
        return trace
    grid=np.array([-4.,-2.5,-1.,0.,1.,2.5,4.])
    return {"inputs":xs,"wx_ifgo":wx,"wh_ifgo":wh,"bias_ifgo":bias,
        "keras208_hard_sigmoid_trace":run(True),"sigmoid_trace":run(False),
        "grid":grid,"hard_sigmoid":np.clip(.2*grid+.5,0.,1.),"sigmoid":sigmoid(grid)}

def padding_mask():
    E=np.array([.2,.7,-.4]);wx=.4;wh=.7;b=.1
    def run(ids,mask):
        h=0.;states=[]
        for j in ids:
            proposal=float(np.tanh(wx*E[j]+wh*h+b))
            if not(mask and j==0):h=proposal
            states.append(h)
        return {"ids":ids,"states":states,"last":h}
    return {"embedding":E,"wx":wx,"wh":wh,"bias":b,
        "real_only":run([1,2],False),"pre_unmasked":run([0,0,1,2],False),
        "post_unmasked":run([1,2,0,0],False),
        "pre_masked":run([0,0,1,2],True),"post_masked":run([1,2,0,0],True)}

def bce_regularization():
    z=np.array([math.log(19),-.8,.2]);y=np.array([1.,0.,1.])
    W=np.array([[.2,-.3],[.4,.1]]);lam=.1
    losses=bce(z,y);reg=lam*np.sum(W*W)
    return {"logits":z,"labels":y,"probabilities":sigmoid(z),
        "per_example_bce":losses,"mean_bce":losses.mean(),
        "mean_logit_gradient":(sigmoid(z)-y)/len(y),"W":W,"lambda":lam,
        "l2_term":reg,"total_loss":losses.mean()+reg,"l2_weight_gradient":2*lam*W,
        "extreme_logits":[-1000.,1000.],"extreme_labels":[1.,0.],
        "stable_extreme_loss":bce(np.array([-1000.,1000.]),np.array([1.,0.]))}

def adam():
    start=np.array([.3,-.2,.1]);grads=[np.array([.2,-.4,1e-9]),np.array([.1,-.1,-1e-9])]
    lr=.001;b1=.9;b2=.999;eps=1e-8
    traces={}
    for legacy in [True,False]:
        p=start.copy();m=np.zeros(3);v=np.zeros(3);out=[]
        for t,g in enumerate(grads,1):
            m=b1*m+(1-b1)*g;v=b2*v+(1-b2)*g*g
            mh=m/(1-b1**t);vh=v/(1-b2**t)
            if legacy:delta=lr*np.sqrt(1-b2**t)/(1-b1**t)*m/(np.sqrt(v)+eps)
            else:delta=lr*mh/(np.sqrt(vh)+eps)
            p=p-delta;out.append({"t":t,"gradient":g,"m":m.copy(),"v":v.copy(),
                "m_hat":mh,"v_hat":vh,"delta":delta,"parameters":p.copy()})
        traces["keras208" if legacy else "bias_corrected_denominator"]=out
    return {"initial":start,"learning_rate":lr,"beta1":b1,"beta2":b2,
        "epsilon":eps,**traces}

def self_training_selection():
    p=np.array([.05,.1,.10001,.5,.89999,.9,.90001,.98]);truth=np.array([1,0,0,1,1,1,0,1])
    out=[]
    for th in [.1,.2]:
        selected=(p>1-th)|(p<th);labels=(p>.5).astype(int)
        ids=np.flatnonzero(selected)
        out.append({"threshold":th,"selected_indices":ids,"pseudo_labels":labels[ids],
            "probabilities":p[ids],"correct_against_toy_truth":labels[ids]==truth[ids],
            "selected_count":len(ids),"selected_accuracy":float(np.mean(labels[ids]==truth[ids]))})
    return {"probabilities":p,"toy_hidden_truth":truth,"strict_comparison":True,"results":out}

def pseudo_weighting():
    pr=np.array([.8,.3]);yr=np.array([1.,0.]);pu=np.array([.95,.05,.92,.08,.91,.09])
    yu=(pu>.5).astype(float);lr=-yr*np.log(pr)-(1-yr)*np.log1p(-pr)
    lu=-yu*np.log(pu)-(1-yu)*np.log1p(-pu);weight=.5;n=len(pr)+len(pu)
    return {"real_p":pr,"real_y":yr,"pseudo_p":pu,"fixed_pseudo_y":yu,
        "real_loss":lr,"pseudo_loss":lu,"concatenated_mean_loss":(lr.sum()+lu.sum())/n,
        "effective_real_weight":len(pr)/n,"effective_pseudo_weight":len(pu)/n,
        "balanced_lambda":weight,"separate_mean_loss":lr.mean()+weight*lu.mean(),
        "concat_logit_grad_real":(pr-yr)/n,"concat_logit_grad_pseudo":(pu-yu)/n,
        "separate_logit_grad_real":(pr-yr)/len(pr),
        "separate_logit_grad_pseudo":weight*(pu-yu)/len(pu)}

def callbacks():
    vals=[.70,.73,.73,.72,.71,.70,.74];best=-np.inf;wait=0;patience=3;trace=[]
    for ep,val in enumerate(vals,1):
        improved=val>best;stop=False
        if improved:best=val;wait=0
        else:
            if wait>=patience:stop=True
            wait+=1
        trace.append({"epoch":ep,"val_acc":val,"best":best,"wait_after":wait,
            "improved":improved,"stop":stop})
        if stop:break
    rounds=[[.72,.74],[.73,.735],[.741,.739]];globalbest=-np.inf;rt=[]
    for rnd,values in enumerate(rounds,1):
        localbest=-np.inf;wait=0
        for ep,val in enumerate(values,1):
            improved=val>localbest
            if improved:localbest=val;wait=0
            else:wait+=1
            save=val>globalbest
            if save:globalbest=val
            rt.append({"round":rnd,"epoch_in_fit":ep,"val_acc":val,
                "early_stop_best_in_this_fit":localbest,"wait":wait,
                "checkpoint_saved":save,"checkpoint_best_across_fits":globalbest})
    return {"patience":patience,"validation_sequence":vals,
        "keras208_early_stop_trace":trace,"two_epoch_fit_rounds":rt}

def accuracy_submission():
    y=np.array([0,1,1,0,1,0,0,1,1,0]);p=np.array([.1,.8,.4,.2,.9,.7,.3,.6,.5,.05])
    pred=(p>=.5).astype(int)
    cm=np.zeros((2,2),dtype=int)
    for a,b in zip(y,pred):cm[a,b]+=1
    ids=[17,2,400];probs=np.array([.8,.2,.5]);stream=io.StringIO(newline="")
    writer=csv.writer(stream,lineterminator="\n");writer.writerow(["id","label"])
    writer.writerows(zip(ids,(probs>=.5).astype(int)))
    return {"truth":y,"probability":p,"threshold":.5,"positive_on_tie":True,
        "prediction":pred,"correct":int(np.sum(pred==y)),"total":len(y),
        "accuracy":float(np.mean(pred==y)),"confusion_rows_truth_cols_prediction":cm,
        "mean_bce":float(np.mean(-y*np.log(p)-(1-y)*np.log1p(-p))),
        "ids_in_input_order":ids,"submission_probabilities":probs,"csv":stream.getvalue()}

def selection_protocol():
    train_text=["good movie","good day","bad day"];valid_text=["rare good word"]
    train_counts=Counter(" ".join(train_text).split())
    trainacc=[.63,.72,.81,.88];valacc=[.62,.70,.69,.68]
    best=int(np.argmax(valacc))
    return {"training_text":train_text,"validation_text":valid_text,
        "training_only_word_counts":dict(train_counts),
        "validation_unseen":["rare","word"],"epochs":[1,2,3,4],
        "train_accuracy":trainacc,"validation_accuracy":valacc,
        "best_epoch_selected_by_validation_accuracy":best+1,
        "best_train_accuracy":trainacc[best],"best_validation_accuracy":valacc[best],
        "last_epoch":4,"last_train_accuracy":trainacc[-1],
        "last_validation_accuracy":valacc[-1],
        "test_is_evaluated_after_selection":True}

def serial(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x).__name__)

def main(out=None):
    funcs=[format_example,tokenizer_example,vocabulary_padding,memory_parameters,
           embedding_gradient,bow_order,rnn_bptt,lstm_gates,padding_mask,bce_regularization,
           adam,self_training_selection,pseudo_weighting,callbacks,accuracy_submission,selection_protocol]
    result={"source":"ML2017 Fall HW4; original examples and explicitly specified teaching calculations",
        "dtype":"float64","groups":{f.__name__:f() for f in funcs}}
    dest=Path(out) if out else ROOT/"results.json"
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(result,ensure_ascii=False,indent=2,default=serial)+"\n",encoding="utf-8")
    print(json.dumps({"groups":len(funcs),"output":str(dest),
        "rnn_loss":result["groups"]["rnn_bptt"]["loss"],
        "updated_rnn_loss":result["groups"]["rnn_bptt"]["new_loss"],
        "rnn_max_fd":result["groups"]["rnn_bptt"]["max_fd_error"],
        "legacy_lstm_parameters":result["groups"]["memory_parameters"]["legacy_parameters"]["total_lstm"]}))
    return result

if __name__=="__main__":main()
