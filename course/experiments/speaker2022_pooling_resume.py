"""2022 HW4 additions: SAEP pooling, margin training, and exact CPU continuation.

Run:
  .qa\\torch-env\\Scripts\\python.exe experiments/speaker2022_pooling_resume.py
The default demonstration uses four official utterances and eight small updates.
"""
from __future__ import annotations
import argparse,ast,copy,csv,json,math,os,random,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader,Dataset,random_split
from torch.nn.utils.rnn import pad_sequence
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.speaker_identification_workshop import (
    MaskedClassifier,AMSoftmaxHead,collate_speakers,records_from_metadata,
    split_records,write_predictions,evaluate,SpeakerDataset,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
DATA=ROOT/"sources/data/ml2022-hw04-mini"
OUT=ROOT/"experiments/output/speaker-identification-2022"
FIG=ROOT/"assets/diagrams/speaker-identification-2022"
NOTEBOOK=ROOT/"sources/code/ml2022-hw04.ipynb"

def original_2022_definitions():
    notebook=json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    namespace=dict(globals())
    cells=[5,7,9,11,13,15,19]
    for index in cells:
        tree=ast.parse("".join(notebook["cells"][index]["source"]))
        nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef))]
        exec(compile(ast.Module(body=nodes,type_ignores=[]),
                     f"hw04.ipynb:cell{index}","exec"),namespace)
    return namespace

class SAEPool(nn.Module):
    """Equation (5), Safari et al. 2020: one learned query and a weighted mean."""
    def __init__(self,d_model):
        super().__init__()
        self.query=nn.Parameter(torch.zeros(d_model))

    def forward(self,frames,padding):
        scores=frames @ self.query
        weights=scores.masked_fill(padding,float("-inf")).softmax(dim=1)
        pooled=(frames*weights.unsqueeze(-1)).sum(dim=1)
        return pooled,weights

class SAEPSpeaker(MaskedClassifier):
    """HW4 encoder + SAEP equation (5) + normalized AM-Softmax classifier."""
    def __init__(self,d_model=80,n_spks=600,nhead=2,dropout=0.1,scale=30.0,margin=0.4):
        super().__init__(d_model=d_model,n_spks=n_spks,nhead=nhead,dropout=dropout)
        self.pool=SAEPool(d_model)
        self.pred_layer=AMSoftmaxHead(d_model,n_spks,scale=scale,margin=margin)

    def forward(self,mels,lengths,targets=None,return_weights=False):
        frames,padding=self.encoded_frames(mels,lengths)
        pooled,weights=self.pool(frames,padding)
        logits=self.pred_layer(pooled,targets)
        return (logits,weights) if return_weights else logits

def train_one_epoch_am(model,loader,optimizer,device="cpu",scheduler=None):
    model.train()
    total_loss,correct,count=0.0,0,0
    for mels,lengths,targets,_ in loader:
        mels,lengths,targets=mels.to(device),lengths.to(device),targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits=model(mels,lengths,targets)
        loss=F.cross_entropy(logits,targets)
        loss.backward()
        optimizer.step()
        if scheduler is not None:scheduler.step()
        raw_logits=logits.detach()+model.pred_layer.scale*model.pred_layer.margin*F.one_hot(
            targets,num_classes=logits.shape[1])
        total_loss+=float(loss.detach())*len(targets)
        correct+=int((raw_logits.argmax(1)==targets).sum())
        count+=len(targets)
    return {"margin_loss":total_loss/count,"accuracy_cosine":correct/count,"count":count}

def capture_rng():
    state=np.random.get_state()
    return {"torch_cpu":torch.get_rng_state(),"python":random.getstate(),
            "numpy":{"name":state[0],"keys":state[1].tolist(),"position":state[2],
                     "has_gauss":state[3],"cached_gaussian":state[4]}}

def restore_rng(state):
    torch.set_rng_state(state["torch_cpu"])
    random.setstate(state["python"])
    n=state["numpy"]
    np.random.set_state((n["name"],np.asarray(n["keys"],dtype=np.uint32),
                         n["position"],n["has_gauss"],n["cached_gaussian"]))

def save_training(path,model,optimizer,scheduler,config,next_step,records):
    torch.save({"model":copy.deepcopy(model.state_dict()),
                "optimizer":copy.deepcopy(optimizer.state_dict()),
                "scheduler":copy.deepcopy(scheduler.state_dict()),
                "model_config":config,"next_step":next_step,"rng":capture_rng(),
                "sample_paths":[r["feature_path"]for r in records],
                "sample_rule":"At step s, use indices s%n and (s+1)%n; random crop each.",
                "schedule_config":{"num_warmup_steps":2,"num_training_steps":8},
                "optimizer_config":{"lr":1e-3,"weight_decay":0.01}},path)

def load_training(path):
    saved=torch.load(path,map_location="cpu",weights_only=True)
    model=SAEPSpeaker(**saved["model_config"])
    optimizer=torch.optim.AdamW(model.parameters(),**saved["optimizer_config"])
    scheduler=original_2022_definitions()["get_cosine_schedule_with_warmup"](
        optimizer,**saved["schedule_config"])
    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    scheduler.load_state_dict(saved["scheduler"])
    restore_rng(saved["rng"])
    return model,optimizer,scheduler,saved

def toy_pooling():
    frames=torch.tensor([[[1.,0.],[3.,2.],[100.,100.]]],dtype=torch.float64)
    padding=torch.tensor([[False,False,True]])
    pool=SAEPool(2).double()
    with torch.no_grad():pool.query.copy_(torch.tensor([math.log(3)/2,0.],dtype=torch.float64))
    before_query=pool.query.detach().clone()
    z,weights=pool(frames,padding)
    loss=0.5*(z[0,0]-3).square()
    loss.backward()
    grad=pool.query.grad.clone()
    assert torch.allclose(weights,torch.tensor([[.25,.75,0.]],dtype=torch.float64))
    assert torch.allclose(z,torch.tensor([[2.5,1.5]],dtype=torch.float64))
    assert torch.allclose(grad,torch.tensor([-.375,-.375],dtype=torch.float64))
    with torch.no_grad():pool.query-=0.2*grad
    after_z,after_weights=pool(frames,padding)
    after_loss=0.5*(after_z[0,0]-3).square()
    zero_pool=SAEPool(2).double()
    zero_z,zero_weights=zero_pool(frames,padding)
    shifted=(frames @ before_query).masked_fill(padding,float("-inf"))
    assert torch.allclose((shifted+123).softmax(1),weights)
    assert torch.allclose(zero_z,torch.tensor([[2.,1.]],dtype=torch.float64))
    assert after_loss<loss
    return {"frames":frames[0].tolist(),"padding":padding[0].tolist(),
            "query_before":before_query.tolist(),"scores_before":(frames@before_query)[0].tolist(),
            "weights_before":weights[0].detach().tolist(),"pooled_before":z[0].detach().tolist(),
            "loss_before":float(loss.detach()),"query_gradient":grad.tolist(),"learning_rate":0.2,
            "query_after":pool.query.detach().tolist(),"weights_after":after_weights[0].detach().tolist(),
            "pooled_after":after_z[0].detach().tolist(),"loss_after":float(after_loss.detach()),
            "zero_query_weights":zero_weights[0].detach().tolist(),"zero_query_mean":zero_z[0].detach().tolist(),
            "common_score_bias_cancels":True}

def local_order_example():
    a=torch.tensor([[[0.,1.,2.,3.]]],dtype=torch.float64)
    b=torch.tensor([[[0.,2.,1.,3.]]],dtype=torch.float64)
    kernel=torch.tensor([[[-1.,0.,1.]]],dtype=torch.float64)
    ya=F.conv1d(a,kernel);yb=F.conv1d(b,kernel)
    assert a.mean()==b.mean()==1.5
    assert ya.flatten().tolist()==[2.,2.] and yb.flatten().tolist()==[1.,1.]
    return {"sequence_a":a.flatten().tolist(),"sequence_b":b.flatten().tolist(),
            "kernel":kernel.flatten().tolist(),"input_means":[float(a.mean()),float(b.mean())],
            "local_outputs_a":ya.flatten().tolist(),"local_outputs_b":yb.flatten().tolist(),
            "local_output_means":[float(ya.mean()),float(yb.mean())]}

def main(threads=2):
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(87);random.seed(87);np.random.seed(87)
    OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    acquisition=json.loads((ROOT/"sources/notes/catalog-speaker2022-data-20261110.json").read_text(encoding="utf-8"))
    assert acquisition["status"]=="complete"
    mapping=json.loads((DATA/"mapping.json").read_text())
    old_mapping=json.loads((ROOT/"sources/data/ml2021-hw04-mini/mapping.json").read_text())
    all_rows=records_from_metadata(DATA)
    train_rows,valid_rows=split_records(all_rows,seed=87)
    selected=acquisition["selected_training_rows"][:4]
    assert len(selected)==4
    raw=[torch.load(DATA/r["feature_path"],map_location="cpu",weights_only=True).float()for r in selected]
    assert all(m.ndim==2 and m.shape[1]==40 and len(m)==r["mel_len"]for m,r in zip(raw,selected))
    common=sorted(set(mapping["speaker2id"])&set(old_mapping["speaker2id"]))
    changed=[s for s in common if mapping["speaker2id"][s]!=old_mapping["speaker2id"][s]]
    mapping_comparison={"shared_speaker_names":len(common),"changed_integer_ids":len(changed),
                        "only_2021":len(set(old_mapping["speaker2id"])-set(common)),
                        "only_2022":len(set(mapping["speaker2id"])-set(common)),
                        "examples":[{"speaker":s,"id_2021":old_mapping["speaker2id"][s],
                                     "id_2022":mapping["speaker2id"][s]}for s in changed[:3]]}
    pool_toy=toy_pooling();order_toy=local_order_example()
    source=original_2022_definitions()
    original=source["Classifier"]().eval()
    compatible=MaskedClassifier().eval()
    compatible.load_state_dict(original.state_dict())
    fixed=torch.stack([m[(len(m)-128)//2:(len(m)-128)//2+128]for m in raw if len(m)>=128][:2])
    assert len(fixed)==2
    with torch.no_grad():
        source_logits=original(fixed)
        corrected_logits=compatible(fixed,torch.tensor([128,128]))
    assert torch.allclose(source_logits,corrected_logits,atol=1e-6,rtol=1e-6)

    config=dict(d_model=80,n_spks=len(mapping["speaker2id"]),nhead=2,dropout=0.1,scale=30.0,margin=0.4)
    torch.manual_seed(87);random.seed(87);np.random.seed(87)
    model=SAEPSpeaker(**config)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=.01)
    scheduler=source["get_cosine_schedule_with_warmup"](optimizer,2,8)
    def batch_for(step):
        indices=[step%len(selected),(step+1)%len(selected)]
        items=[];starts=[]
        for index in indices:
            mel=raw[index]
            start=random.randint(0,len(mel)-128)if len(mel)>128 else 0
            starts.append(start)
            items.append((mel[start:start+128],mapping["speaker2id"][selected[index]["speaker"]],
                          selected[index]["feature_path"]))
        return collate_speakers(items),indices,starts
    def step_once(mod,opt,sch,step):
        batch,indices,starts=batch_for(step)
        mels,lengths,targets,paths=batch
        mod.train();opt.zero_grad(set_to_none=True)
        logits=mod(mels,lengths,targets)
        loss=F.cross_entropy(logits,targets)
        loss.backward()
        norm=float(torch.nn.utils.clip_grad_norm_(mod.parameters(),max_norm=float("inf")))
        assert math.isfinite(float(loss.detach()))and math.isfinite(norm)
        used_lr=opt.param_groups[0]["lr"]
        opt.step();sch.step()
        return {"step":step+1,"indices":indices,"crop_starts":starts,"margin_loss":float(loss.detach()),
                "gradient_norm":norm,"lr_used":used_lr,"lr_next":opt.param_groups[0]["lr"],
                "count":len(targets)}
    first=[step_once(model,optimizer,scheduler,s)for s in range(4)]
    checkpoint=OUT/"resume-step4.pt"
    save_training(checkpoint,model,optimizer,scheduler,config,4,selected)
    continuation=[step_once(model,optimizer,scheduler,s)for s in range(4,8)]
    resumed,resumed_optimizer,resumed_scheduler,saved=load_training(checkpoint)
    resumed_trace=[step_once(resumed,resumed_optimizer,resumed_scheduler,s)for s in range(saved["next_step"],8)]
    parameter_max=max(float((p-resumed.state_dict()[name]).abs().max())for name,p in model.state_dict().items())
    assert parameter_max==0.0
    assert continuation==resumed_trace

    restarted=SAEPSpeaker(**config);restarted.load_state_dict(saved["model"])
    restarted_optimizer=torch.optim.AdamW(restarted.parameters(),lr=1e-3,weight_decay=.01)
    restarted_scheduler=source["get_cosine_schedule_with_warmup"](restarted_optimizer,2,8)
    restore_rng(saved["rng"])
    wrong_trace=[step_once(restarted,restarted_optimizer,restarted_scheduler,s)for s in range(4,8)]
    wrong_delta=max(float((p-restarted.state_dict()[name]).abs().max())for name,p in model.state_dict().items())
    assert wrong_delta>1e-6
    model.eval()
    short=fixed[0,:96];long=fixed[1]
    padded,lengths,_,_=collate_speakers([(short,0,"short"),(long,1,"long")])
    with torch.no_grad():
        alone,alone_weights=model(short[None],torch.tensor([96]),return_weights=True)
        combined,combined_weights=model(padded,lengths,return_weights=True)
        permutation=torch.randperm(96,generator=torch.Generator().manual_seed(12))
        permuted,permuted_weights=model(short[None,permutation],torch.tensor([96]),return_weights=True)
        inference_logits=model(padded,lengths)
        target=torch.tensor([selected[0]["label"],selected[1]["label"]])
        train_logits=model(padded,lengths,target)
    padding_delta=float((alone-combined[:1]).abs().max())
    permutation_delta=float((alone-permuted).abs().max())
    assert padding_delta<1e-5 and permutation_delta<1e-5
    assert torch.equal(combined_weights[0,96:],torch.zeros_like(combined_weights[0,96:]))
    assert torch.allclose(combined_weights.sum(1),torch.ones(2))
    assert torch.allclose(inference_logits-train_logits,12*F.one_hot(target,num_classes=600).to(inference_logits.dtype),atol=1e-5)
    crop_rows=[]
    for r,m in zip(selected,raw):
        start=max(0,(len(m)-128)//2)
        crop_rows.append((m[start:start+128],mapping["speaker2id"][r["speaker"]],r["feature_path"]))
    mels,lengths,labels,paths=collate_speakers(crop_rows)
    with torch.no_grad():
        logits=model(mels,lengths)
        ce=float(F.cross_entropy(logits,labels))
        mini_accuracy=float((logits.argmax(1)==labels).float().mean())
    loop_model=SAEPSpeaker(**dict(config,dropout=0.0))
    loop_model.load_state_dict(model.state_dict())
    loop_model.eval()
    with torch.no_grad():
        expected_margin_loss=float(F.cross_entropy(loop_model(mels,lengths,labels),labels))
        expected_accuracy=float((loop_model(mels,lengths).argmax(1)==labels).float().mean())
    loop_optimizer=torch.optim.SGD(loop_model.parameters(),lr=0.0)
    loop_dataset=SpeakerDataset(DATA,selected,mapping["speaker2id"],crop="center")
    loop_loader=DataLoader(loop_dataset,batch_size=3,shuffle=False,collate_fn=collate_speakers,num_workers=0)
    loop_check=train_one_epoch_am(loop_model,loop_loader,loop_optimizer)
    assert loop_check["count"]==4
    assert abs(loop_check["margin_loss"]-expected_margin_loss)<1e-5
    assert loop_check["accuracy_cosine"]==expected_accuracy
    assert all(torch.equal(p,model.state_dict()[name])for name,p in loop_model.state_dict().items())
    loop_check.update({"batch_sizes":[3,1],"expected_all_four_margin_loss":expected_margin_loss,
                      "zero_learning_rate_parameters_unchanged":True})
    prediction_pairs=list(zip(paths,logits.argmax(1).tolist()))
    csv_path=OUT/"predictions-four-examples.csv"
    write_predictions(csv_path,list(reversed(prediction_pairs)),mapping["id2speaker"],paths)
    csv_rows=list(csv.DictReader(csv_path.open(encoding="utf-8")))
    assert [r["Id"]for r in csv_rows]==paths
    assert all(r["Category"]in mapping["speaker2id"]for r in csv_rows)
    model_only=OUT/"speaker-saep-demo.pt"
    torch.save({"model":model.state_dict(),"model_config":config,
                "speaker2id":mapping["speaker2id"],"source_year":2022},model_only)
    packed=torch.load(model_only,map_location="cpu",weights_only=True)
    loaded=SAEPSpeaker(**packed["model_config"]).eval();loaded.load_state_dict(packed["model"])
    with torch.no_grad():reload_delta=float((loaded(mels,lengths)-logits).abs().max())
    assert reload_delta==0.0

    plt.rcParams.update({"font.size":11,"figure.dpi":130})
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    x=np.arange(3)
    axes[0].bar(x-.18,pool_toy["weights_before"],.36,label="Before one update",color="#247e86")
    axes[0].bar(x+.18,pool_toy["weights_after"],.36,label="After one update",color="#d19034")
    axes[0].set_xticks(x,["Frame 1","Frame 2","Padding"])
    axes[0].set(ylabel="Pooling weight",ylim=(0,1),title="One learned query, three scores")
    axes[0].legend(fontsize=9)
    axes[1].bar(["Before","After"],[pool_toy["loss_before"],pool_toy["loss_after"]],color=["#247e86","#d19034"])
    axes[1].set(ylabel="0.5 * (pooled first coordinate - 3)^2",title="Gradient moves weight toward frame 2")
    fig.tight_layout();fig.savefig(FIG/"pooling-one-update.png");plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    axes[0].plot(order_toy["sequence_a"],"o-",label="A: 0, 1, 2, 3")
    axes[0].plot(order_toy["sequence_b"],"s--",label="B: 0, 2, 1, 3")
    axes[0].set(xlabel="Frame index",ylabel="One feature",title="Same values, different neighbors")
    axes[0].legend(fontsize=9)
    axes[1].bar(["Input mean A","Input mean B","Local mean A","Local mean B"],[1.5,1.5,2,1],color=["#247e86","#247e86","#d19034","#d19034"])
    axes[1].set(ylabel="Value",title="Valid convolution: kernel [-1, 0, 1]")
    axes[1].tick_params(axis="x",labelrotation=18)
    fig.tight_layout();fig.savefig(FIG/"convolution-and-order.png");plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    full=first+continuation
    axes[0].plot([r["step"]for r in full],[r["lr_used"]for r in full],"o-",label="Continuous")
    axes[0].plot([r["step"]for r in resumed_trace],[r["lr_used"]for r in resumed_trace],"x",ms=9,label="Resume all states")
    axes[0].plot([r["step"]for r in wrong_trace],[r["lr_used"]for r in wrong_trace],"s--",label="Reload weights only")
    axes[0].set(xlabel="Update",ylabel="Learning rate used",title="Saved after update 4")
    axes[0].legend(fontsize=8)
    axes[1].plot([r["step"]for r in full],[r["margin_loss"]for r in full],"o-",label="Continuous")
    axes[1].plot([r["step"]for r in resumed_trace],[r["margin_loss"]for r in resumed_trace],"x",ms=9,label="Resume all states")
    axes[1].plot([r["step"]for r in wrong_trace],[r["margin_loss"]for r in wrong_trace],"s--",label="Reload weights only")
    axes[1].set(xlabel="Update",ylabel="AM-Softmax training loss",title="Four utterances; random crops and dropout")
    axes[1].legend(fontsize=8)
    fig.tight_layout();fig.savefig(FIG/"resume-eight-updates.png");plt.close(fig)

    result={"dependency_helper":{"path":"experiments/speaker_identification_workshop.py"},
            "torch":torch.__version__,"device":"cpu","threads":threads,
            "data":acquisition["metadata_summary"],"mapping_comparison":mapping_comparison,
            "split_seed":87,"split":{"train":len(train_rows),"valid":len(valid_rows),
              "train_speakers":len({r["speaker"]for r in train_rows}),"valid_speakers":len({r["speaker"]for r in valid_rows}),
              "train_tail_bs32":len(train_rows)%32,"valid_tail_bs32":len(valid_rows)%32,
              "train_tail_bs64":len(train_rows)%64,"valid_tail_bs64":len(valid_rows)%64,
              "full_train_batches_bs32":len(train_rows)//32,
              "updates70000_examples_seen_bs32":70000*32},
            "selected_examples":[dict(r,shape=list(m.shape))for r,m in zip(selected,raw)],
            "original_model":{"parameters":sum(p.numel()for p in original.parameters()),"same_unpadded_masked_logits_max_delta":float((source_logits-corrected_logits).abs().max()),"dropout_zero_argument_actual":source["Classifier"](dropout=0).encoder_layer.dropout.p},
            "pooling_toy":pool_toy,"local_convolution_toy":order_toy,
            "model_config":config,"model_parameters":sum(p.numel()for p in model.parameters()),
            "pool_parameters":sum(p.numel()for p in model.pool.parameters()),
            "continuation":{"first_four":first,"continuous_last_four":continuation,"resumed_last_four":resumed_trace,
                 "weights_only_last_four":wrong_trace,"correct_final_parameter_max_delta":parameter_max,
                 "weights_only_final_parameter_max_delta":wrong_delta,"correct_trace_exact":continuation==resumed_trace,
                 "checkpoint":checkpoint.relative_to(ROOT).as_posix()},
            "padding_and_order":{"constructed_lengths":[96,128],"source":"First96/128 frames of two real128-frame center crops.",
                 "same_utterance_batch_max_logit_delta":padding_delta,"permutation_max_logit_delta":permutation_delta,
                 "attention_weights_sum":combined_weights.sum(1).tolist(),"padding_weight_max":float(combined_weights[0,96:].max()),
                 "AM_target_logit_subtraction":12.0,"inference_targets":None},
            "am_training_loop_check":loop_check,
            "mini_eval_same_four_training_examples":{"ce_loss_without_margin":ce,"accuracy":mini_accuracy,"count":4},
            "csv":{"path":csv_path.relative_to(ROOT).as_posix(),"rows":csv_rows,"reversed_predictions_restored":True},
            "model_only":{"path":model_only.relative_to(ROOT).as_posix(),"reload_logit_max_delta":reload_delta},
            "figures":[{"path":p.relative_to(ROOT).as_posix()}for p in sorted(FIG.glob("*.png"))],
            "all_checks_passed":True}
    output=OUT/"results.json"
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"result":output.relative_to(ROOT).as_posix(),
        "data":result["data"],"split":result["split"],"mapping":mapping_comparison,
        "pooling_toy":pool_toy,"parameters":result["model_parameters"],"correct_resume_max_delta":parameter_max,
        "weights_only_max_delta":wrong_delta,"padding_and_order":result["padding_and_order"],
        "figures":result["figures"],"all_checks_passed":True},ensure_ascii=False,indent=2),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--threads",type=int,default=2)
    main(parser.parse_args().threads)
