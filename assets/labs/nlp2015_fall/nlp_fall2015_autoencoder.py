"""Flat and hierarchical sequence autoencoders, with explicit NumPy BPTT.
The small corpus, dimensions and parameters are pedagogical choices.
identity output activation follows Li et al. (2015), printed Eq. 3/15;
tanh follows the standard LSTM equations used by Tai et al. (2015).
"""
from pathlib import Path
from collections import Counter
import json
import numpy as np
from nlp_fall2015_math import serial,sigmoid,softmax,zeros,add,step,parameter_rows

LAB=Path(__file__).resolve().parent
VOCAB=["Mary","was","hungry","she","found","food","<eos>","<eod>"]
EOS=6;EOD=7
DOCS=[
    [[0,1,2],[3,4,5]],
    [[0,4,5],[3,1,2]],
    [[3,1,2],[0,4,5]],
    [[3,4,5],[0,1,2]]
]

def cell(P,x,h,c,output_activation="identity"):
    a=np.concatenate([h,x]);z=P["W"]@a+P["b"];d=len(h)
    i,f,o=sigmoid(z[:d]),sigmoid(z[d:2*d]),sigmoid(z[2*d:3*d])
    u=np.tanh(z[3*d:]);cn=f*c+i*u
    exposed=cn if output_activation=="identity" else np.tanh(cn)
    hn=o*exposed
    q={"x":np.asarray(x),"h_previous":h.copy(),"c_previous":c.copy(),
       "concatenated":a,"preactivation":z,"i":i,"f":f,"o":o,"u":u,
       "retained":f*c,"written":i*u,"c":cn,"exposed_cell":exposed,"h":hn,
       "output_activation":output_activation}
    return hn,cn,q

def cell_backward(P,q,dh,dc):
    exposed=q["exposed_cell"]
    slope=np.ones_like(exposed) if q["output_activation"]=="identity" else 1-exposed**2
    total_dc=dc+dh*q["o"]*slope
    di=total_dc*q["u"]*q["i"]*(1-q["i"])
    df=total_dc*q["c_previous"]*q["f"]*(1-q["f"])
    do=dh*exposed*q["o"]*(1-q["o"])
    du=total_dc*q["i"]*(1-q["u"]**2)
    dz=np.concatenate([di,df,do,du])
    G={"W":np.outer(dz,q["concatenated"]),"b":dz}
    da=P["W"].T@dz;d=len(dh)
    trace={"incoming_h":dh.copy(),"incoming_c":dc.copy(),"total_c":total_dc,
           "gate_preactivation_gradient":dz,"input_gradient":da[d:],
           "previous_h_gradient":da[:d],"previous_c_gradient":total_dc*q["f"]}
    return G,da[d:],da[:d],total_dc*q["f"],trace

def cp(P,prefix): return {"W":P[prefix+"W"],"b":P[prefix+"b"]}

def addcell(G,prefix,grad):
    G[prefix+"W"]+=grad["W"];G[prefix+"b"]+=grad["b"]

def parameters(kind="flat",seed=19,d=2):
    rng=np.random.default_rng(seed)
    P={"E":rng.normal(0,.3,(len(VOCAB),d))}
    prefixes=["enc","dec"] if kind=="flat" else ["we","se","wd","sd"]
    for prefix in prefixes:
        P[prefix+"W"]=rng.normal(0,.35/np.sqrt(d),(4*d,2*d))
        P[prefix+"b"]=np.zeros(4*d)
        P[prefix+"b"][d:2*d]=.5
    out=len(VOCAB) if kind=="flat" else len(VOCAB)-1
    P["O"]=rng.normal(0,.3,(out,d));P["ob"]=np.zeros(out)
    if kind=="hierarchical":
        P["stopW"]=rng.normal(0,.2,d);P["stopb"]=np.array(-.2)
    return P

def encode_vectors(C,inputs,mode):
    d=C["W"].shape[0]//4;h=np.zeros(d);c=np.zeros(d);trace=[]
    for x in inputs:
        h,c,q=cell(C,x,h,c,mode);trace.append(q)
    return h,c,trace

def encode_backward(C,trace,dh):
    G=zeros(C);dc=np.zeros_like(dh);dx=[None]*len(trace);back=[None]*len(trace)
    for t in range(len(trace)-1,-1,-1):
        g,dx[t],dh,dc,back[t]=cell_backward(C,trace[t],dh,dc);add(G,g)
    return G,dx,back

def decode_words(P,prefix,initial_h,targets,mode,final_gradient=None):
    """Predict from h_t, then consume the gold token to obtain h_(t+1)."""
    C=cp(P,prefix);h=initial_h.copy();c=np.zeros_like(h)
    trace=[];loss=0.
    for token in targets:
        logits=P["O"]@h+P["ob"];probs=softmax(logits)
        ce=float(np.log(np.exp(logits-logits.max()).sum())+logits.max()-logits[token])
        before=h.copy();h,c,q=cell(C,P["E"][token],h,c,mode)
        trace.append({"target":int(token),"token":VOCAB[token],"state_for_prediction":before,
                      "logits":logits,"probabilities":probs,"negative_log_probability":ce,
                      "transition":q})
        loss+=ce
    return loss,h,c,trace

def decode_words_backward(P,prefix,trace,final_gradient=None):
    G=zeros(P);d=P["E"].shape[1]
    dh=np.zeros(d) if final_gradient is None else np.asarray(final_gradient).copy()
    dc=np.zeros(d);back=[None]*len(trace);C=cp(P,prefix)
    for t in range(len(trace)-1,-1,-1):
        q=trace[t];g,dx,dh,dc,b=cell_backward(C,q["transition"],dh,dc)
        addcell(G,prefix,g);G["E"][q["target"]]+=dx
        dz=q["probabilities"].copy();dz[q["target"]]-=1
        G["O"]+=np.outer(dz,q["state_for_prediction"]);G["ob"]+=dz
        dh+=P["O"].T@dz
        back[t]={"transition":b,"logit_gradient":dz,"state_gradient_after_readout":dh.copy()}
    return G,dh,back

def flat_tokens(doc):
    return [x for sentence in doc for x in list(sentence)+[EOS]]+[EOD]

def flat_run(P,doc,reverse_input=True,output_activation="identity",keep_trace=True):
    target=flat_tokens(doc);enc_tokens=(target[:-1][::-1] if reverse_input else target[:-1])+[EOD]
    h,_,enc=encode_vectors(cp(P,"enc"),[P["E"][x] for x in enc_tokens],output_activation)
    loss,_,_,dec=decode_words(P,"dec",h,target,output_activation)
    G,dh,bdec=decode_words_backward(P,"dec",dec)
    ge,dx,benc=encode_backward(cp(P,"enc"),enc,dh);addcell(G,"enc",ge)
    for token,g in zip(enc_tokens,dx):G["E"][token]+=g
    q={"kind":"flat","input_tokens":enc_tokens,"input_words":[VOCAB[t] for t in enc_tokens],
       "target_tokens":target,"target_words":[VOCAB[t] for t in target],
       "document_vector":h,"decisions":len(target),"nll_sum":loss,
       "mean_nll":loss/len(target),"encoder":enc,"decoder":dec,
       "encoder_backward":benc,"decoder_backward":bdec}
    return loss,G,q if keep_trace else {"decisions":len(target)}

def stop_forward(P,h,target):
    z=float(P["stopW"]@h+P["stopb"]);p=float(sigmoid(z))
    loss=float(np.logaddexp(0,z)-target*z)
    return loss,{"h":h.copy(),"target":target,"logit":z,"stop_probability":p,
                 "negative_log_probability":loss,"logit_gradient":p-target}

def hierarchical_run(P,doc,reverse_input=True,output_activation="identity",keep_trace=True):
    G=zeros(P)
    order=list(range(len(doc)))
    if reverse_input:order=order[::-1]
    word_enc=[];sent_inputs=[]
    for index in order:
        ids=(doc[index][::-1] if reverse_input else list(doc[index]))+[EOS]
        h,_,tr=encode_vectors(cp(P,"we"),[P["E"][i] for i in ids],output_activation)
        word_enc.append({"original_sentence":index,"tokens":ids,"trace":tr,"sentence_vector":h})
        sent_inputs.append(h)
    sent_inputs.append(P["E"][EOD])
    hD,_,sent_enc=encode_vectors(cp(P,"se"),sent_inputs,output_activation)
    h=hD.copy();c=np.zeros_like(h);sentence_dec=[];word_dec=[];stops=[];loss=0.
    for sentence in doc:
        sl,st=stop_forward(P,h,0);stops.append(st);loss+=sl
        wl,summary,_,wd=decode_words(P,"wd",h,list(sentence)+[EOS],output_activation)
        loss+=wl;word_dec.append(wd)
        h,c,sd=cell(cp(P,"sd"),summary,h,c,output_activation);sentence_dec.append(sd)
    sl,st=stop_forward(P,h,1);stops.append(st);loss+=sl
    dh=st["logit_gradient"]*P["stopW"];dc=np.zeros_like(h)
    G["stopW"]+=st["logit_gradient"]*st["h"];G["stopb"]+=st["logit_gradient"]
    sentence_back=[None]*len(doc);word_back=[None]*len(doc)
    for j in range(len(doc)-1,-1,-1):
        g,dfinal,dh,dc,bs=cell_backward(cp(P,"sd"),sentence_dec[j],dh,dc)
        addcell(G,"sd",g)
        gw,dstart,bw=decode_words_backward(P,"wd",word_dec[j],dfinal);add(G,gw);dh+=dstart
        st=stops[j];dz=st["logit_gradient"]
        G["stopW"]+=dz*st["h"];G["stopb"]+=dz;dh+=dz*P["stopW"]
        sentence_back[j]=bs;word_back[j]=bw
    gs,dsent,bse=encode_backward(cp(P,"se"),sent_enc,dh);addcell(G,"se",gs)
    G["E"][EOD]+=dsent[-1]
    bwords=[]
    for we,ds in zip(word_enc,dsent[:-1]):
        gw,dx,bw=encode_backward(cp(P,"we"),we["trace"],ds);addcell(G,"we",gw)
        for token,g in zip(we["tokens"],dx):G["E"][token]+=g
        bwords.append(bw)
    count=sum(len(s)+1 for s in doc)+len(doc)+1
    q={"kind":"hierarchical","document":doc,"encoder_sentence_order":order,
       "document_vector":hD,"decisions":count,"nll_sum":loss,"mean_nll":loss/count,
       "word_encoders":word_enc,"sentence_encoder":sent_enc,
       "word_decoders":word_dec,"sentence_decoder":sentence_dec,"document_stops":stops,
       "word_encoder_backward":bwords,"sentence_encoder_backward":bse,
       "word_decoder_backward":word_back,"sentence_decoder_backward":sentence_back}
    return loss,G,q if keep_trace else {"decisions":count}

def run(P,doc,kind,reverse_input=True,output_activation="identity",keep_trace=True):
    fn=flat_run if kind=="flat" else hierarchical_run
    return fn(P,doc,reverse_input,output_activation,keep_trace)

def one_update(kind="flat",seed=19,d=2,eta=.2,reverse_input=True,output_activation="identity"):
    P=parameters(kind,seed,d)
    total,G,q=run(P,DOCS[0],kind,reverse_input,output_activation)
    G={k:v/q["decisions"] for k,v in G.items()}
    P2=step(P,G,eta);total2,_,q2=run(P2,DOCS[0],kind,reverse_input,output_activation)
    return {"kind":kind,"seed":seed,"dimension":d,"eta":eta,
      "reverse_input":reverse_input,"output_activation":output_activation,
      "vocabulary":VOCAB,"parameters":P,"parameter_count":sum(np.asarray(v).size for v in P.values()),
      "forward_backward":q,"gradients_mean":G,"updated_parameters":P2,
      "updated_forward":q2,"parameter_rows":parameter_rows(P,G,P2),
      "before_mean_nll":total/q["decisions"],"after_mean_nll":total2/q2["decisions"]}

def greedy(P,doc,kind,reverse_input=True,output_activation="identity",max_sentences=4,max_words=8,with_trace=False):
    trace=[]
    def finish(tokens):return {"tokens":tokens,"trace":trace} if with_trace else tokens
    if kind=="flat":
        target=flat_tokens(doc)
        ids=(target[:-1][::-1] if reverse_input else target[:-1])+[EOD]
        h,_,_=encode_vectors(cp(P,"enc"),[P["E"][i] for i in ids],output_activation)
        c=np.zeros_like(h);tokens=[]
        for _ in range(2*len(target)):
            logits=P["O"]@h+P["ob"];token=int(logits.argmax())
            if with_trace:trace.append({"position":len(tokens),"probabilities":softmax(logits),"selected":token})
            tokens.append(token)
            if token==EOD:break
            h,c,_=cell(cp(P,"dec"),P["E"][token],h,c,output_activation)
        return finish(tokens)
    order=list(range(len(doc)))
    if reverse_input:order=order[::-1]
    sentence_inputs=[]
    for j in order:
        ids=(doc[j][::-1] if reverse_input else list(doc[j]))+[EOS]
        h,_,_=encode_vectors(cp(P,"we"),[P["E"][i] for i in ids],output_activation)
        sentence_inputs.append(h)
    sentence_inputs.append(P["E"][EOD])
    hs,_,_=encode_vectors(cp(P,"se"),sentence_inputs,output_activation)
    cs=np.zeros_like(hs);tokens=[]
    for sentence_index in range(max_sentences):
        probability=float(sigmoid(P["stopW"]@hs+P["stopb"]))
        if with_trace:trace.append({"sentence":sentence_index,"stop_probability":probability})
        if probability>=.5:
            tokens.append(EOD);return finish(tokens)
        h=hs.copy();c=np.zeros_like(h)
        for word_index in range(max_words):
            logits=P["O"]@h+P["ob"];token=int(logits.argmax())
            if with_trace:trace.append({"sentence":sentence_index,"word":word_index,"probabilities":softmax(logits),"selected":token})
            tokens.append(token)
            h,c,_=cell(cp(P,"wd"),P["E"][token],h,c,output_activation)
            if token==EOS:break
        hs,cs,_=cell(cp(P,"sd"),h,hs,cs,output_activation)
    if float(sigmoid(P["stopW"]@hs+P["stopb"]))>=.5:tokens.append(EOD)
    return finish(tokens)

def generation_details(P,kind,reverse_input=True,output_activation="identity"):
    rows=[]
    for j,doc in enumerate(DOCS):
        _,_,q=run(P,doc,kind,reverse_input,output_activation)
        generated=greedy(P,doc,kind,reverse_input,output_activation,with_trace=True)
        teacher=[]
        if kind=="flat":
            for t,row in enumerate(q["decoder"]):
                teacher.append({"position":t,"target":row["target"],"probabilities":row["probabilities"]})
        else:
            for si,sentence in enumerate(q["word_decoders"]):
                for t,row in enumerate(sentence):
                    teacher.append({"sentence":si,"word":t,"target":row["target"],"probabilities":row["probabilities"]})
        rows.append({"document":j,"mean_nll":q["mean_nll"],"document_vector":q["document_vector"],
            "teacher_forced":teacher,"generated_tokens":generated["tokens"],"generation_trace":generated["trace"]})
    return rows

def reconstructions(P,kind,reverse_input,output_activation):
    rows=[]
    for j,doc in enumerate(DOCS):
        target=flat_tokens(doc);pred=greedy(P,doc,kind,reverse_input,output_activation)
        rows.append({"document":j,"target_tokens":target,"prediction_tokens":pred,
          "target":" ".join(VOCAB[t] for t in target),
          "prediction":" ".join(VOCAB[t] for t in pred),"exact":pred==target})
    return rows

def train(kind="flat",seed=41,d=6,eta=1.,steps=500,reverse_input=True,output_activation="identity"):
    P=parameters(kind,seed,d);initial={k:v.copy() for k,v in P.items()}
    history=[];snapshots=[];first_gradient=None
    for it in range(steps+1):
        loss=0.;count=0;G=zeros(P)
        for doc in DOCS:
            v,g,q=run(P,doc,kind,reverse_input,output_activation,False)
            loss+=v;count+=q["decisions"];add(G,g)
        loss/=count;G={k:v/count for k,v in G.items()}
        norm=float(np.sqrt(sum(float((v*v).sum()) for v in G.values())))
        scale=min(1.,5./norm) if norm else 1.
        history.append({"step":it,"mean_nll":loss,"gradient_norm":norm,"clip_scale":scale})
        if it==0:first_gradient={k:v.copy() for k,v in G.items()}
        if it in sorted(set([0,1,steps//4,steps//2,3*steps//4,steps])):
            recon=reconstructions(P,kind,reverse_input,output_activation)
            snapshots.append({"step":it,"parameters":{k:v.copy() for k,v in P.items()},
              "mean_nll":loss,"reconstructions":recon,
              "exact_documents":sum(r["exact"] for r in recon)})
        if it<steps:
            P={k:v-eta*scale*G[k] for k,v in P.items()}
    return {"kind":kind,"seed":seed,"dimension":d,"eta":eta,"steps":steps,
        "reverse_input":reverse_input,"output_activation":output_activation,
        "vocabulary":VOCAB,"documents":DOCS,"objective":"sum NLL / all prediction decisions",
        "prediction_decisions_per_batch":count,"clip_norm":5.,"parameter_count":sum(v.size for v in P.values()),
        "initial_parameters":initial,"first_gradient":first_gradient,
        "history":history,"snapshots":snapshots,"final_parameters":P,
        "final_reconstructions":snapshots[-1]["reconstructions"],
        "final_exact_documents":snapshots[-1]["exact_documents"]}

def attention_example(eta=.1):
    H=np.array([[.2,-.1],[-.3,.4]]);query=np.array([.1,.2])
    P={"W1":np.array([[.3,-.2],[.1,.4]]),
       "W2":np.array([[.5,.1],[-.2,.3]]),"U":np.array([.4,-.3])}
    target=np.array([.1,.2])
    def calc(P):
        z=H@P["W2"].T+(P["W1"]@query)[None,:];v=np.tanh(z)
        scores=v@P["U"];a=softmax(scores);context=a@H
        loss=.5*float(((context-target)**2).sum());dm=context-target
        da=H@dm;ds=a*(da-a@da);dz=ds[:,None]*P["U"][None,:]*(1-v*v)
        G={"W1":np.outer(dz.sum(0),query),"W2":dz.T@H,"U":v.T@ds}
        q={"encoder_sentence_states":H,"previous_decoder_state":query,
           "target_context":target,"preactivations":z,"nonlinear_features":v,
           "scores":scores,"attention":a,"weighted_sentence_contributions":a[:,None]*H,
           "context":context,"loss":loss,"context_gradient":dm,
           "attention_gradient":da,"score_gradient":ds,
           "encoder_state_gradients":a[:,None]*dm[None,:]+dz@P["W2"],
           "decoder_query_gradient":P["W1"].T@dz.sum(0)}
        return loss,G,q
    loss,G,q=calc(P);after=step(P,G,eta);loss2,_,q2=calc(after)
    return {"parameters":P,"eta":eta,"forward_backward":q,"gradients":G,
      "updated_parameters":after,"updated_forward":q2,
      "parameter_rows":parameter_rows(P,G,after)}

def reconstruction_metrics():
    def ngrams(tokens,n):return Counter(tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1))
    reference="a b a c".split()
    candidates=["a a a b".split(),"a b".split()]
    out=[]
    for candidate in candidates:
        rows=[]
        for n in [1,2]:
            ref=ngrams(reference,n);cand=ngrams(candidate,n)
            overlap={k:min(v,ref.get(k,0)) for k,v in cand.items()}
            match=sum(overlap.values());rden=sum(ref.values());pden=sum(cand.values())
            rows.append({"n":n,"reference_counts":[[list(k),v] for k,v in ref.items()],
              "candidate_counts":[[list(k),v] for k,v in cand.items()],
              "clipped_matches":[[list(k),v] for k,v in overlap.items()],
              "matched":match,"precision":match/pden,"recall":match/rden})
        bp=float(np.exp(min(0,1-len(reference)/len(candidate))))
        p1,p2=[r["precision"] for r in rows]
        out.append({"reference":reference,"candidate":candidate,"ngram_counts":rows,
          "brevity_penalty":bp,"bleu1":bp*p1,"bleu2":bp*np.sqrt(p1*p2)})
    alignment=[2,1,3];pairs=[]
    for i in range(3):
        for j in range(i+1,3):
            output_gap=j-i;input_gap=alignment[j]-alignment[i]
            pairs.append({"output_positions":[i+1,j+1],"input_positions":[alignment[i],alignment[j]],
                 "output_gap":output_gap,"input_gap":input_gap,"penalty":abs(output_gap-input_gap)})
    return {"clipped_ngram_examples":out,"coherence_alignment":alignment,
      "coherence_pairs":pairs,"coherence_L":sum(p["penalty"] for p in pairs)/len(pairs)}

def evaluate(seed=19,eta=.2,reverse_input=True,output_activation="identity"):
    return {"A01_flat":one_update("flat",seed,2,eta,reverse_input,output_activation),
      "A02_hierarchical":one_update("hierarchical",seed,2,eta,reverse_input,output_activation),
      "A03_sentence_attention":attention_example(eta),
      "A04_reconstruction_metrics":reconstruction_metrics()}

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--train",action="store_true")
    parser.add_argument("--steps",type=int,default=500)
    parser.add_argument("--eta",type=float,default=1.)
    parser.add_argument("--seed",type=int,default=41)
    parser.add_argument("--dimension",type=int,default=6)
    parser.add_argument("--output",default="autoencoder-results.json")
    args=parser.parse_args()
    result=evaluate()
    if args.train:
        for kind in ["flat","hierarchical"]:
            print("training "+kind,flush=True)
            result["training_"+kind]=train(kind,args.seed,args.dimension,args.eta,args.steps)
            tr=result["training_"+kind]
            print(json.dumps({"kind":kind,"initial_nll":tr["history"][0]["mean_nll"],
                "final_nll":tr["history"][-1]["mean_nll"],
                "exact_documents":tr["final_exact_documents"]}),flush=True)
    (LAB/args.output).write_text(json.dumps(serial(result),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"groups":len(result),"output":str(LAB/args.output)},ensure_ascii=False),flush=True)
