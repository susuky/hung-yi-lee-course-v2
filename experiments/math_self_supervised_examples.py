"""Recomputable mechanisms for the 2021 BERT/GPT lessons.

Run from the project root into a new output directory:
  .qa\\torch-env\\Scripts\\python.exe experiments\\math_self_supervised_examples.py
The fixed miniature MLM is trained once; the data and all final weights are saved.
"""
from pathlib import Path
import argparse,hashlib,json,math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1]
CHECKS=[]
def plain(x):
    if isinstance(x,torch.Tensor): return x.detach().cpu().numpy().tolist()
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    raise TypeError(type(x))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def check(name,value,expected,atol=1e-10):
    a=np.asarray(value,dtype=float);b=np.asarray(expected,dtype=float)
    ok=a.shape==b.shape and bool(np.allclose(a,b,rtol=0,atol=atol))
    error=float(np.max(np.abs(a-b))) if a.size and a.shape==b.shape else None
    CHECKS.append({"name":name,"passed":ok,"max_absolute_error":error,"atol":atol})
    if not ok: raise AssertionError(name)
def softmax(a):
    a=np.asarray(a,dtype=float);x=np.exp(a-np.max(a,axis=-1,keepdims=True))
    return x/x.sum(axis=-1,keepdims=True)
def finite_difference(fun,x,eps=1e-6):
    out=np.zeros_like(x,dtype=float)
    for idx in np.ndindex(x.shape):
        xp=x.copy();xm=x.copy();xp[idx]+=eps;xm[idx]-=eps
        out[idx]=(fun(xp)-fun(xm))/(2*eps)
    return out

def masking_and_loss():
    # Content IDs 2..21; CLS=0, SEP=1, PAD=22, MASK=23.
    clean=np.array([0]+list(range(2,22))+[1,22,22])
    chosen=np.array([2,8,17])
    corrupted=clean.copy();corrupted[2]=23;corrupted[8]=5
    labels=np.full(len(clean),-100);labels[chosen]=clean[chosen]
    logits=torch.zeros((len(clean),24),requires_grad=True)
    loss=F.cross_entropy(logits,torch.tensor(labels))
    loss.backward()
    grad=logits.grad.detach().numpy()
    nonzero=np.flatnonzero(np.any(np.abs(grad)>1e-14,axis=1))
    check("three prediction positions out of twenty",len(chosen)/20,.15)
    check("labels exist only at selected positions",np.flatnonzero(labels!=-100),chosen)
    check("unchanged selected token still receives output loss",np.linalg.norm(grad[17])>0,1,0)
    check("unselected output logits have zero direct derivative",nonzero,chosen)
    check("uniform vocabulary loss",float(loss.detach()),math.log(24))
    branch=np.array([.15*.8,.15*.1,.15*.1,.85])
    check("branch probabilities sum to one",branch.sum(),1)
    return {"content_token_count":20,"clean_ids":clean,"corrupted_ids":corrupted,
            "selected_positions_zero_based":chosen,"labels_ignore_index_minus100":labels,
            "branch_names":["selected then MASK","selected then random","selected then unchanged","unselected"],
            "branch_probabilities":branch,
            "illustration_branch_counts":[1,1,1],"illustration_note":"Three selected positions display all three branches; their equal counts illustrate mechanisms, not the 80/10/10 frequencies.",
            "random_replacement_vocabulary_size_toy":20,
            "selected_input_unchanged_probability_toy":.1+.1/20,
            "uniform_logits_loss":float(loss.detach()),
            "direct_logit_gradient":grad}

def cross_entropy_step():
    p=np.array([.1,.7,.1,.1]);target=1
    logits=np.log(p);gradient=p-np.eye(4)[target]
    eta=.5;new_logits=logits-eta*gradient;new_p=softmax(new_logits)
    loss=-math.log(p[target]);new_loss=-math.log(new_p[target])
    fd=finite_difference(lambda x:-np.log(softmax(x)[target]),logits)
    check("CE derivative p minus one-hot",fd,gradient,2e-10)
    check("CE loss for target probability .7",loss,.35667494393873245)
    check("one SGD step lowers CE",new_loss<loss,1,0)
    return {"tokens":["北","灣","中","南"],"target_index":target,"probabilities":p,
            "logits":logits,"loss":loss,"gradient":gradient,"learning_rate":eta,
            "new_logits":new_logits,"new_probabilities":new_p,"new_loss":new_loss}

def reduction_and_context_gradient():
    nll=np.log([2.,2.,4.,8.])
    token_mean=nll.mean();sentence_mean=(nll[0]+nll[1:].mean())/2
    check("token reduction 7log2 divided by4",token_mean,7*math.log(2)/4)
    check("sentence equal weighting 3log2 divided by2",sentence_mean,1.5*math.log(2))
    score=torch.tensor([0.,math.log(3)],requires_grad=True)
    values=torch.tensor([2.,0.],requires_grad=True)
    weights=score.softmax(0);prediction=(weights*values).sum()
    loss=.5*(prediction-1.)**2;loss.backward()
    check("context attention weights",weights.detach(),[.25,.75])
    check("context gradient for both visible values",values.grad,[-.125,-.375])
    check("attention score gradient",score.grad,[-.1875,.1875])
    return {"negative_log_likelihoods":nll,"sample_selected_counts":[1,3],
            "token_mean":token_mean,"sentence_mean":sentence_mean,
            "token_weights":[.25]*4,"sentence_weights":[.5,1/6,1/6,1/6],
            "context":{"scores":score,"values":values,"weights":weights,"prediction":prediction,
                       "loss":loss,"value_gradient":values.grad,"score_gradient":score.grad,
                       "meaning":"Loss is attached to one prediction; visible context values receive gradient through attention."}}

def causal_and_shift():
    qk=np.array([[1.,0.],[0.,1.],[1.,1.],[-1.,1.]])
    scores=qk@qk.T/math.sqrt(2)
    full=softmax(scores)
    masked_scores=np.where(np.tril(np.ones((4,4),dtype=bool)),scores,-np.inf)
    causal=softmax(masked_scores)
    value=np.array([1.,2.,3.,4.]);changed=value.copy();changed[-1]+=100
    full_before=full@value;full_after=full@changed
    causal_before=causal@value;causal_after=causal@changed
    check("causal row sums",causal.sum(1),np.ones(4))
    check("causal future attention zero",causal[np.triu_indices(4,k=1)],np.zeros(6))
    check("future value change preserves earlier causal outputs",causal_after[:3],causal_before[:3])
    check("full attention reads future value",np.all(np.abs(full_after[:3]-full_before[:3])>0),1,0)
    copying_logits=np.eye(4)*10
    copied=softmax(copying_logits)
    wrong_loss=-np.log(copied[np.arange(3),np.arange(3)]).mean()
    correct_loss=-np.log(copied[np.arange(3),np.arange(1,4)]).mean()
    check("unshifted copy versus proper shifted target",correct_loss-wrong_loss,10.)
    return {"q_and_k":qk,"scores":scores,"full_attention":full,"causal_attention":causal,
            "values":value,"changed_values":changed,
            "full_outputs_before":full_before,"full_outputs_after":full_after,
            "causal_outputs_before":causal_before,"causal_outputs_after":causal_after,
            "copy_logits":copying_logits,"copy_model_unshifted_loss":wrong_loss,
            "copy_model_shifted_loss":correct_loss,
            "token_sequence":["台","灣","大","學"],"shifted_inputs":["台","灣","大"],"shifted_targets":["灣","大","學"]}

def transfer_step():
    x=np.array([1.,2.]);W=np.array([[.2,-.1],[.3,.4]]);v=np.array([.5,-.2])
    h=W@x;prediction=v@h;target=1.;error=prediction-target;loss=.5*error**2
    gv=error*h;gW=error*np.outer(v,x);eta=.1
    vf=v-eta*gv;Wf=W-eta*gW
    frozen_prediction=vf@(W@x);full_prediction=vf@(Wf@x)
    fd=finite_difference(lambda w:.5*(v@(w@x)-target)**2,W)
    check("finetune encoder derivative",fd,gW,2e-10)
    check("head derivative",gv,[0.,-1.342])
    check("frozen encoder remains exact",W,W.copy(),0)
    check("both update choices lower the loss",max(.5*(frozen_prediction-target)**2,.5*(full_prediction-target)**2)<loss,1,0)
    return {"x":x,"encoder":W,"head":v,"hidden":h,"target":target,"prediction":prediction,"loss":loss,
            "encoder_gradient_when_unfrozen":gW,"encoder_update_when_frozen":np.zeros_like(W),
            "head_gradient":gv,"learning_rate":eta,"head_after":vf,"encoder_after_full_tune":Wf,
            "frozen_prediction":frozen_prediction,"full_tune_prediction":full_prediction,
            "frozen_loss_after":.5*(frozen_prediction-target)**2,"full_tune_loss_after":.5*(full_prediction-target)**2}

def qa_spans():
    pstart=np.array([.2,.5,.3]);pend=np.array([.1,.2,.7])
    loss=-np.log(pstart[1])-np.log(pend[2])
    check("QA sum start/end NLL",loss,-math.log(.35))
    p2=np.array([.1,.1,.8]);q2=np.array([.7,.2,.1]);products=p2[:,None]*q2
    valid=np.where(np.triu(np.ones((3,3),dtype=bool)),products,-np.inf)
    s,e=np.unravel_index(np.argmax(valid),valid.shape)
    check("legal span wins at position3 through3",[s+1,e+1],[3,3],0)
    check("legal maximum product",products[s,e],.08)
    return {"start_probabilities":pstart,"end_probabilities":pend,"gold_one_based":[2,3],"loss":loss,
            "start_logit_gradient":pstart-[0,1,0],"end_logit_gradient":pend-[0,0,1],
            "second_start":p2,"second_end":q2,"span_products":products,
            "independent_argmax_one_based":[int(p2.argmax()+1),int(q2.argmax()+1)],
            "valid_argmax_one_based":[int(s+1),int(e+1)],"max_valid_product":products[s,e]}

def language_shift():
    semantic=np.array([[-1.5,.2],[-.5,-.8],[.7,.3],[1.3,.3]])
    source_offset=np.array([3.,1.]);target_offset=np.array([-2.,-1.])
    source=semantic+source_offset;target=semantic+target_offset
    shift=target.mean(0)-source.mean(0);moved=source+shift
    def metrics(x):
        distance=np.linalg.norm(x[:,None,:]-target[None,:,:],axis=-1)
        order=np.argsort(distance,axis=1,kind="stable")
        rank=np.array([int(np.flatnonzero(order[i]==i)[0]+1) for i in range(4)])
        return {"distances":distance,"rank_of_matching_row":rank,"mrr":float(np.mean(1/rank)),
                "top1_accuracy":float(np.mean(order[:,0]==np.arange(4)))}
    # Estimate the target mean from three extra copies of semantic item 3.
    target_corpus=np.vstack([target,target[3],target[3],target[3]])
    biased_shift=target_corpus.mean(0)-source.mean(0)
    biased=source+biased_shift
    check("balanced corpus recovers pure language shift",shift,target_offset-source_offset)
    check("balanced shift recovers target points",moved,target,1e-15)
    check("balanced shift MRR",metrics(moved)["mrr"],1)
    check("imbalanced corpus adds semantic bias",biased_shift-shift,3*semantic[3]/7,1e-15)
    return {"semantic":semantic,"source_offset":source_offset,"target_offset":target_offset,
            "source":source,"target":target,"source_mean":source.mean(0),"target_mean":target.mean(0),
            "mean_shift":shift,"moved":moved,"before":metrics(source),"after":metrics(moved),
            "biased_target_corpus":target_corpus,"biased_shift":biased_shift,"biased_points":biased,
            "semantic_bias":biased_shift-shift,"biased_metrics":metrics(biased),
            "retrieval_metric":"Euclidean distance; stable candidate-index tie break; matching row is relevant."}

def contrastive_and_byol():
    z=np.array([[1.,0.],[.8,.6],[-1.,0.],[-.8,-.6]])
    pos=np.array([1,0,3,2]);similarities=z@z.T;temperatures=[.5,1.]
    rows=[]
    for tau in temperatures:
        score=similarities/tau
        den=np.exp(score)*(1-np.eye(4))
        prob=den/den.sum(1,keepdims=True)
        nll=-np.log(prob[np.arange(4),pos])
        grad=prob.copy();grad[np.arange(4),pos]-=1
        check("InfoNCE probability rows",prob.sum(1),np.ones(4))
        check("self pair removed",np.diag(prob),np.zeros(4))
        rows.append({"temperature":tau,"probabilities":prob,"loss_per_anchor":nll,
                     "symmetric_loss":nll.mean(),"similarity_gradient_per_anchor":grad/tau})
    check("positive probability anchor0 tau.5",rows[0]["probabilities"][0,1],
          math.exp(1.6)/(math.exp(1.6)+math.exp(-2)+math.exp(-1.6)))
    online=torch.tensor([.6,.8],requires_grad=True)
    target=torch.tensor([1.,0.],requires_grad=True)
    loss=((F.normalize(online,dim=0)-F.normalize(target.detach(),dim=0))**2).sum()
    loss.backward()
    expected=-2*(np.array([1.,0.])-.6*np.array([.6,.8]))
    check("BYOL normalized online output derivative",online.grad,expected)
    check("target gets no backprop derivative",target.grad is None,1,0)
    ema_before=np.array([.2,.4]);online_after=np.array([.6,.8]);decay=.9
    ema_after=decay*ema_before+(1-decay)*online_after
    check("EMA parameter update",ema_after,[.24,.44])
    return {"unit_vectors":z,"positive_indices":pos,"similarities":similarities,"temperature_cases":rows,
            "byol":{"online_prediction":online,"target_output":target,"normalized_distance_loss":loss,
                    "online_output_gradient":online.grad,"target_gradient_is_none":target.grad is None,
                    "ema_target_parameters_before":ema_before,"ema_online_parameters_after":online_after,
                    "ema_decay":decay,"ema_target_parameters_after":ema_after,
                    "scope":"One normalized BYOL regression direction and a separate parameter EMA arithmetic example."}}

class MiniContextMLM(nn.Module):
    def __init__(self,vocab_size,d=8):
        super().__init__()
        self.token=nn.Embedding(vocab_size,d)
        self.position=nn.Parameter(torch.randn(6,d)*.05)
        self.query=nn.Linear(d,d,bias=False);self.key=nn.Linear(d,d,bias=False)
        self.value=nn.Linear(d,d,bias=False);self.head=nn.Linear(d,vocab_size)
    def forward(self,tokens):
        x=self.token(tokens)+self.position
        attention=(self.query(x)@self.key(x).transpose(-1,-2)/math.sqrt(x.shape[-1])).softmax(-1)
        hidden=x+attention@self.value(x)
        return self.head(hidden),hidden,attention

def miniature_mlm(out):
    seed=20261110
    torch.manual_seed(seed);rng=torch.Generator().manual_seed(seed+1)
    vocab=["[CLS]","[SEP]","[MASK]","今天","昨天","明天","週末","吃","切","買","更新","蘋果","香蕉","安卓","甜","熟","快","新"]
    index={word:i for i,word in enumerate(vocab)}
    sequences=[];cats=[];validation=[]
    for category in range(2):
        verbs=["吃","切"] if category==0 else ["買","更新"]
        objects=["蘋果","香蕉"] if category==0 else ["蘋果","安卓"]
        adjectives=["甜","熟"] if category==0 else ["快","新"]
        for t,time in enumerate(vocab[3:7]):
            for v,verb in enumerate(verbs):
                for o,object_ in enumerate(objects):
                    for a,adjective in enumerate(adjectives):
                        sequences.append([index[w] for w in ["[CLS]",time,verb,object_,adjective,"[SEP]"]])
                        cats.append(category);validation.append((t+v+o+a)%4==0)
    data=torch.tensor(sequences);category=np.array(cats);val_mask=np.array(validation,dtype=bool)
    train=data[~val_mask];valid=data[val_mask]
    check("training sentence count",len(train),48,0);check("heldout sentence count",len(valid),16,0)
    check("both heldout categories balanced",np.bincount(category[val_mask]),[8,8],0)
    check("every non-special word seen in training",np.unique(train[:,1:5]),np.arange(3,len(vocab)),0)
    model=MiniContextMLM(len(vocab))
    optimizer=torch.optim.Adam(model.parameters(),lr=.01)
    def evaluate(sentences):
        expanded=sentences.repeat_interleave(4,0)
        positions=torch.tensor([1,2,3,4]).repeat(len(sentences))
        targets=expanded[torch.arange(len(expanded)),positions].clone()
        expanded[torch.arange(len(expanded)),positions]=index["[MASK]"]
        with torch.no_grad():
            logits,hidden,attention=model(expanded)
            selected=logits[torch.arange(len(expanded)),positions]
            nll=F.cross_entropy(selected,targets,reduction="none")
            prediction=selected.argmax(1)
        return {"loss":float(nll.mean()),"accuracy":float((prediction==targets).double().mean()),
                "loss_by_position":nll.reshape(-1,4).mean(0),"predictions":prediction,
                "targets":targets,"selected_logits":selected,"masked_inputs":expanded}
    initial=evaluate(valid)
    with torch.no_grad(): _,initial_hidden,_=model(data)
    initial_weights={k:v.detach().numpy().copy() for k,v in model.state_dict().items()}
    history=[{"step":0,"validation_loss":initial["loss"],"validation_accuracy":initial["accuracy"]}]
    counts=np.zeros(3,dtype=int)
    for step in range(1,601):
        rows=torch.randint(len(train),(32,),generator=rng)
        batch=train[rows].clone()
        positions=torch.randint(1,5,(32,),generator=rng)
        target=batch[torch.arange(32),positions].clone()
        branch=torch.rand(32,generator=rng)
        mask_branch=branch<.8;random_branch=(branch>=.8)&(branch<.9)
        keep_branch=branch>=.9
        batch[torch.arange(32)[mask_branch],positions[mask_branch]]=index["[MASK]"]
        random_ids=torch.randint(3,len(vocab),(32,),generator=rng)
        batch[torch.arange(32)[random_branch],positions[random_branch]]=random_ids[random_branch]
        logits,_,_=model(batch)
        loss=F.cross_entropy(logits[torch.arange(32),positions],target)
        optimizer.zero_grad();loss.backward();optimizer.step()
        counts+=np.array([int(mask_branch.sum()),int(random_branch.sum()),int(keep_branch.sum())])
        if step%25==0:
            val=evaluate(valid)
            history.append({"step":step,"batch_training_loss":float(loss.detach()),
                            "validation_loss":val["loss"],"validation_accuracy":val["accuracy"]})
    final=evaluate(valid);train_final=evaluate(train)
    with torch.no_grad(): clean_logits,clean_hidden,clean_attention=model(data)
    weights={k:v.detach().numpy().copy() for k,v in model.state_dict().items()}
    np.savez(out/"mini-mlm-weights.npz",**weights)
    np.savez(out/"mini-mlm-initial-weights.npz",**initial_weights)
    np.savez(out/"mini-mlm-data.npz",tokens=data.numpy(),category=category,validation_mask=val_mask,
             initial_clean_hidden=initial_hidden.numpy(),final_clean_hidden=clean_hidden.numpy(),
             final_clean_logits=clean_logits.numpy(),final_clean_attention=clean_attention.numpy(),
             validation_masked_inputs=final["masked_inputs"].numpy(),validation_targets=final["targets"].numpy(),
             validation_selected_logits=final["selected_logits"].numpy(),validation_predictions=final["predictions"].numpy())
    apple_rows=np.flatnonzero(data[:,3].numpy()==index["蘋果"])
    apple_hidden=clean_hidden[apple_rows,3].numpy()
    apple_categories=category[apple_rows]
    centered=apple_hidden-apple_hidden.mean(0)
    _,singular,vt=np.linalg.svd(centered,full_matrices=False)
    projected=centered@vt[:2].T
    cat_means=np.array([apple_hidden[apple_categories==c].mean(0) for c in [0,1]])
    difference=np.linalg.norm(cat_means[0]-cat_means[1])
    normed=apple_hidden/np.linalg.norm(apple_hidden,axis=1,keepdims=True)
    cosine=normed@normed.T
    same=apple_categories[:,None]==apple_categories[None,:];np.fill_diagonal(same,False)
    cross=apple_categories[:,None]!=apple_categories[None,:]
    check("600 fixed optimizer updates",history[-1]["step"],600,0)
    check("corruption branches account for every example",counts.sum(),600*32,0)
    check("heldout MLM loss drops",final["loss"]<initial["loss"],1,0)
    check("contextual apple means differ",difference>1e-3,1,0)
    check("clean input token is identical at apple positions",data[apple_rows,3],np.full(len(apple_rows),index["蘋果"]),0)
    return {"seed":seed,"training_steps":600,"batch_size":32,"optimizer":"Adam","learning_rate":.01,
            "dtype":"float64","architecture":"one bidirectional attention head; d=8; residual; no FFN, LayerNorm or dropout",
            "vocabulary":vocab,"parameter_count":sum(p.numel() for p in model.parameters()),
            "train_count":48,"validation_count":16,"selection":"exactly one of the four content positions per sample (25%); conditional 80/10/10 corruption",
            "random_replacement":"uniform among the 15 content-token IDs; may equal the original",
            "observed_corruption_counts":counts,"history":history,
            "initial_validation":{"loss":initial["loss"],"accuracy":initial["accuracy"],"loss_by_position":initial["loss_by_position"]},
            "final_validation":{"loss":final["loss"],"accuracy":final["accuracy"],"loss_by_position":final["loss_by_position"]},
            "final_train":{"loss":train_final["loss"],"accuracy":train_final["accuracy"],"loss_by_position":train_final["loss_by_position"]},
            "complete_template_distribution_entropy_floor":(math.log(4)+3*math.log(2))/4,
            "entropy_floor_scope":"The full generative template has four equally likely time words and two choices for each other slot; the heldout split can alter finite-sample conditional frequencies.",
            "apple":{"row_indices":apple_rows,"categories":apple_categories,"sentence_token_ids":data[apple_rows],
                     "hidden":apple_hidden,"mean_by_category":cat_means,"distance_between_means":difference,
                     "pca_coordinates":projected,"pca_basis":vt[:2],"singular_values":singular,
                     "same_category_cosine_mean":float(cosine[same].mean()),
                     "cross_category_cosine_mean":float(cosine[cross].mean())},
            "saved_files":{name:{"path":(out/name).relative_to(ROOT).as_posix(),"sha256":sha(out/name)} for name in
                           ["mini-mlm-weights.npz","mini-mlm-initial-weights.npz","mini-mlm-data.npz"]}}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",default="experiments/output/self-supervised")
    args=parser.parse_args();out=ROOT/args.output
    if out.exists() and any(out.iterdir()): raise SystemExit("Output directory has existing artifacts; choose a new --output directory.")
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.set_default_dtype(torch.float64);torch.use_deterministic_algorithms(True)
    mechanisms={}
    for name,fun in [("masking",masking_and_loss),("cross_entropy_step",cross_entropy_step),
                    ("reduction_and_context_gradient",reduction_and_context_gradient),
                    ("causal_and_shift",causal_and_shift),("transfer_step",transfer_step),
                    ("qa_spans",qa_spans),("language_shift",language_shift),
                    ("contrastive_and_byol",contrastive_and_byol)]:
        mechanisms[name]=fun()
    mechanisms["miniature_mlm"]=miniature_mlm(out)
    result={"lesson_id":"self-supervised","helper_sha256":sha(Path(__file__)),
            "frameworks":{"torch":torch.__version__,"numpy":np.__version__},
            "mechanisms":mechanisms,"checks":CHECKS}
    target=out/"results.json";target.write_text(json.dumps(result,ensure_ascii=False,indent=2,default=plain)+"\n",encoding="utf-8")
    print(json.dumps({"path":target.relative_to(ROOT).as_posix(),"sha256":sha(target),
                      "groups":len(mechanisms),"checks":len(CHECKS),"passed":all(c["passed"] for c in CHECKS),
                      "miniature_mlm":{"initial":mechanisms["miniature_mlm"]["initial_validation"],
                                       "final":mechanisms["miniature_mlm"]["final_validation"]}},default=plain),flush=True)
if __name__=="__main__": main()
