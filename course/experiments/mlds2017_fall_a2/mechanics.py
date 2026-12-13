"""Executable attention, teacher-input and beam-search examples."""
from pathlib import Path
import argparse,copy,json,math
import numpy as np
import torch
from torch import nn
from core import ROOT,PAD,BOS,EOS,S2VT,CaptionDataset,collate,load_features,text_from_ids
from predict import load_model

def attention_toy(scores=None,values=None):
    scores=torch.tensor([0.,math.log(2),math.log(3)] if scores is None else scores,dtype=torch.float64,requires_grad=True)
    values=torch.tensor([[1.,0.],[0.,2.],[3.,1.]] if values is None else values,dtype=torch.float64)
    weights=scores.softmax(0);context=weights@values;loss=context.square().sum()/2
    loss.backward()
    return {"scores":scores.detach().tolist(),"values":values.tolist(),"weights":weights.detach().tolist(),
            "context":context.detach().tolist(),"loss":float(loss.detach()),"score_gradient":scores.grad.tolist(),
            "gradient_sum":float(scores.grad.sum())}

def beam_toy(width=2):
    tree={():{"A":.6,"B":.4},("A",):{"X":.5,"Y":.5},("B",):{"X":.9,"Y":.1},
          ("A","X"):{"EOS":1.},("A","Y"):{"EOS":1.},("B","X"):{"EOS":1.},("B","Y"):{"EOS":1.}}
    beams=[([],0.)];trace=[]
    for _ in range(3):
        candidates=[]
        for prefix,logp in beams:
            if prefix and prefix[-1]=="EOS":candidates.append((prefix,logp));continue
            candidates.extend((prefix+[token],logp+math.log(prob)) for token,prob in tree[tuple(prefix)].items())
        beams=sorted(candidates,key=lambda x:x[1],reverse=True)[:width]
        trace.append([{"tokens":p,"log_probability":lp,"probability":math.exp(lp)} for p,lp in beams])
    return {"width":width,"steps":trace,"best":trace[-1][0]}

def scheduled_trace(model,video,inputs,targets,probability,seed=20171028):
    """Dropout off to isolate the input decision; autograd and parameters stay active."""
    model.eval();model.zero_grad(set_to_none=True);torch.manual_seed(seed)
    memory,rs,gs=model.encode(video)
    previous=inputs[:,0];outputs=[];used_inputs=[];truth_decisions=[];valid_decisions=[]
    for t in range(inputs.shape[1]):
        used_inputs.append(previous.detach().tolist())
        logits,rs,gs,_=model.step(previous,memory,rs,gs);outputs.append(logits)
        if t+1<inputs.shape[1]:
            predicted=logits.detach().argmax(-1)
            choose=torch.rand(len(previous))<probability
            valid=targets[:,t+1]!=PAD
            truth_decisions.append(choose.detach().tolist());valid_decisions.append(valid.tolist())
            previous=torch.where(choose,inputs[:,t+1],predicted)
    logits=torch.stack(outputs,1)
    loss=nn.functional.cross_entropy(logits.flatten(0,1),targets.flatten(),ignore_index=PAD)
    loss.backward()
    choice=np.asarray(truth_decisions,dtype=bool);valid=np.asarray(valid_decisions,dtype=bool)
    gradients={name:float(parameter.grad.norm()) for name,parameter in model.named_parameters()
               if parameter.grad is not None and name in ["video_projection.weight","word_embedding.weight","attention_key.weight","lstm1.weight_ih_l0","lstm2.weight_ih_l0"]}
    first_length=int((targets[0]!=PAD).sum())
    result={"teacher_probability":probability,"dropout_enabled":False,"seed":seed,
            "loss":float(loss.detach()),"valid_decisions":int(valid.sum()),
            "truth_choices":int((choice&valid).sum()),"model_choices":int((~choice&valid).sum()),
            "first_example_input_ids":[step[0] for step in used_inputs[:first_length]],
            "first_example_truth_input_ids":inputs[0,:first_length].tolist(),
            "first_example_target_ids":targets[0,:first_length].tolist(),
            "gradient_norms":gradients,"argmax_requires_grad":False}
    return result,logits.detach()

def run(args):
    torch.set_num_threads(args.threads)
    meta=json.loads((ROOT/"data/data.json").read_text(encoding="utf-8"))
    records=[r for r in meta["records"] if r["split"]=="train"][:8]
    features=load_features(args.data_root,records)
    dataset=CaptionDataset(records,features,meta["vocabulary"],meta["max_words"],meta["caption_order"])
    video,tokens,_=collate([dataset[i] for i in range(len(dataset))])
    model,checkpoint=load_model(args.checkpoint);inputs=tokens[:,:-1];targets=tokens[:,1:]
    with torch.no_grad():batched=model(video,inputs,teacher_probability=1.)
    traces=[]
    for probability in [1.,.5,0.]:
        result,logits=scheduled_trace(model,video,inputs,targets,probability)
        result["first_example_inputs"]=[checkpoint["vocabulary"][i] for i in result["first_example_input_ids"]]
        result["first_example_targets"]=[checkpoint["vocabulary"][i] for i in result["first_example_target_ids"]]
        if probability==1.:teacher_difference=float((batched-logits).abs().max())
        traces.append(result)
    # The following one-batch update uses the same scheduled-sampling forward as train.py.
    update_model=copy.deepcopy(model);update_model.train();update_model.zero_grad(set_to_none=True)
    torch.manual_seed(20171028)
    before=update_model.video_projection.weight.detach().clone()
    optimizer=torch.optim.Adam(update_model.parameters(),lr=.001)
    logits=update_model(video,inputs,teacher_probability=.5)
    loss=nn.functional.cross_entropy(logits.flatten(0,1),targets.flatten(),ignore_index=PAD)
    loss.backward();grad_norm=nn.utils.clip_grad_norm_(update_model.parameters(),5.);optimizer.step()
    update={"teacher_probability":.5,"dropout_enabled":True,"loss":float(loss.detach()),
            "preclip_gradient_norm":float(grad_norm),
            "video_projection_max_parameter_change":float((before-update_model.video_projection.weight).abs().max().detach()),
            "optimizer":"Adam","learning_rate":.001,"videos":len(records)}
    result={"attention":attention_toy(),"greedy_toy":beam_toy(1),"beam_toy":beam_toy(2),
            "checkpoint":str(Path(args.checkpoint).resolve()),"checkpoint_epoch":checkpoint["epoch"],
            "data_version":meta["source_version"],"videos":[r["id"] for r in records],
            "teacher_batched_vs_step_max_abs_difference":teacher_difference,
            "scheduled_sampling":traces,"one_training_update":update}
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"output":str(output),"teacher_max_difference":teacher_difference,
                      "losses":[r["loss"] for r in traces],"attention":result["attention"],"one_update":update},ensure_ascii=False))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data-root",default=str(ROOT/"example_data"))
    p.add_argument("--checkpoint",default=str(ROOT/"results/s2vt-attention/best.pt"))
    p.add_argument("--output",default=str(ROOT/"results/mechanics.json"))
    p.add_argument("--threads",type=int,default=2);run(p.parse_args())
