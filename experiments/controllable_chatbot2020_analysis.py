"""Readouts, differentiable look-ahead and one reproducible KL follow-up."""
import json
import numpy as np
import torch
from torch.nn import functional as F
import controllable_chatbot2020 as lab
import controllable_chatbot2020_control as control

def read(name):
    return json.loads((lab.OUT/name).read_text(encoding="utf-8"))

def lookahead_analysis():
    base=lab.load_model("base").requires_grad_(False)
    head=lab.load_head()
    data,arrays,_,_=lab.load_data()
    rows,prefix=control.selected_prompts(data,arrays)
    prefix=prefix[:1].clone();prefix[:,1]=lab.NONE
    stored=np.load(lab.OUT/"base-decoding.npz")["token_ids"]
    # Five response tokens precede the adjective: the ITEM at PLACE was.
    x=torch.cat([prefix,torch.tensor(stored[:1,:5])],1)
    target=torch.tensor([rows[0]["style"]])
    with torch.no_grad():
        y,h,fullcache,_=base(x)
        cache=control.detach_cache(base(x[:,:-1])[2])
        history=h[:,:-1].sum(1)
        fullcache=control.detach_cache(fullcache)
    leaves=[(k.clone().requires_grad_(),v.clone().requires_grad_()) for k,v in cache]
    yl,hl,_,_=base(x[:,-1:],past=leaves)
    p=yl[:,-1].softmax(-1)
    expected=(p@base.embedding.weight)[:,None]
    future=base(embeds=expected,past=fullcache)[1][:,0]
    feature=(history+hl[:,0].detach()+future)/(x.shape[1]+1)
    attr=head(feature)
    loss=F.cross_entropy(attr,target)
    grads=torch.autograd.grad(loss,[z for kv in leaves for z in kv])
    with torch.no_grad():
        all_emb=base.embedding.weight[:,None,:]
        repeated=[(k.expand(len(lab.VOCAB),-1,-1,-1),v.expand(len(lab.VOCAB),-1,-1,-1)) for k,v in fullcache]
        each_future=base(embeds=all_emb,past=repeated)[1][:,0]
        each_feature=(history+hl[:,0].detach()+each_future)/(x.shape[1]+1)
        each_probability=head(each_feature).softmax(-1)[:,int(target)]
        exact_expected=float((p[0]*each_probability).sum())
        approximate=float(attr.softmax(-1)[0,int(target)])
        h_expected=(p.T*each_future).sum(0)
    # Enable grad to test the argmax branch itself; frozen weights and detached cache cannot supply a path.
    with torch.enable_grad():
        hard_embedding=base.embedding(p.argmax(-1))[:,None]
        hard_future=base(embeds=hard_embedding,past=fullcache)[1][:,0]
        hard_attr=head((history+hl[:,0].detach()+hard_future)/(x.shape[1]+1))
    report=dict(
        input_tokens=[lab.VOCAB[i] for i in x[0].tolist()],target=int(target),
        target_name="positive" if int(target) else "negative",
        expected_embedding_attribute_probability=approximate,
        exact_expected_discrete_attribute_probability=exact_expected,
        difference=approximate-exact_expected,
        hidden_jensen_max_abs=float((future[0].detach()-h_expected).abs().max()),
        gradient_l2=float(torch.sqrt(sum((g*g).sum() for g in grads))),
        hard_argmax_token=lab.VOCAB[int(p.argmax(-1))],
        hard_path_requires_grad=bool(hard_attr.requires_grad),
        mean_length=x.shape[1]+1)
    lab.write_json("lookahead-analysis.json",report)
    torch.save(dict(input_ids=x.detach(),target=target,cache=cache,
                    probability=p.detach(),expected_embedding=expected.detach(),
                    approximate_feature=feature.detach(),each_future_hidden=each_future,
                    each_attribute_probability=each_probability,cache_gradients=[g.detach() for g in grads]),
               lab.OUT/"lookahead-analysis.pt")
    return report

def followup_kl():
    base=lab.load_model("base").requires_grad_(False);head=lab.load_head()
    data,arrays,_,_=lab.load_data()
    prompts,prefix=control.selected_prompts(data,arrays);prefix=prefix.clone();prefix[:,1]=lab.NONE
    target=torch.tensor([r["style"] for r in prompts])
    old_scale=control.KL_SCALE
    control.KL_SCALE=1.0
    try:
        tokens=control.cache_control(base,head,prefix,target,4.0,route="followup-kl1p0")
        rows,summary=control.score_outputs("followup-kl1p0",tokens,prompts,base,head)
    finally:
        control.KL_SCALE=old_scale
    lab.write_json("followup-kl1p0-results.json",dict(alpha=4.0,kl_scale=1.0,original_kl_scale=old_scale,
                                                    iterations=control.ITERATIONS,summary=summary,rows=rows,
                                                    model_updates=0))
    return summary

def report():
    cfg=lab.config()
    data,arrays,_,_=lab.load_data()
    losses={}
    for name,conditioned in [("base",False),("conditional",True),("finetune-0",False),("finetune-1",False)]:
        model=lab.load_model(name)
        row={s:lab.teacher_metrics(model,a,conditioned) for s,a in arrays.items()}
        if name.startswith("finetune"):
            style=int(name[-1])
            for split,a in arrays.items():
                idx=[i for i,r in enumerate(data["records"][split]) if r["style"]==style]
                row[split+"_matching_style"]=lab.teacher_metrics(model,a[idx],False)
        losses[name]=row
    hf=np.load(lab.OUT/"head-forward.npz")
    confusion={}
    for split in ["train","dev","test"]:
        y=hf[split+"_labels"];pred=hf[split+"_logits"].argmax(-1)
        cm=np.zeros((2,2),dtype=int)
        np.add.at(cm,(y,pred),1)
        confusion[split]=cm.tolist()
    result=dict(config=cfg,lm_training=read("lm-training.json"),finetune_training=read("finetune-training.json"),
                head_training=read("head-training.json"),teacher_nll=losses,head_confusion=confusion,
                generation=read("generation-results.json"),case=read("selected-case.json"),
                mechanisms=read("mechanisms.json"),lookahead=read("lookahead-analysis.json"),
                cache_equivalence=read("cache-equivalence.json"),followup=read("followup-kl1p0-results.json")["summary"],
                updates=dict(base=lab.TRAIN_STEPS,conditional=lab.TRAIN_STEPS,
                             finetune_negative=lab.FT_STEPS,finetune_positive=lab.FT_STEPS,
                             attribute_head=lab.HEAD_STEPS,total=2*lab.TRAIN_STEPS+2*lab.FT_STEPS+lab.HEAD_STEPS))
    lab.write_json("config.json",cfg)
    lab.write_json("results.json",result)
    return result

if __name__=="__main__":
    lab.setup()
    import controllable_chatbot2020_mechanisms as mechanisms
    mechanisms.run();mechanisms.cache_equivalence()
    print(json.dumps(lookahead_analysis(),ensure_ascii=False),flush=True)
    print("KL follow-up",json.dumps(followup_kl()),flush=True)
    r=report()
    print("teacher NLL",json.dumps(r["teacher_nll"]),flush=True)
