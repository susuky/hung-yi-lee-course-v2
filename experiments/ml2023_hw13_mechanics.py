"""Small exact replays of ML2023 HW13 pruning and parameter accounting."""
from __future__ import annotations
import argparse, copy, inspect
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import prune
import ml2023_hw13_models as M

DEFAULT = {"seed":202313, "threads":4, "q3_ratio":.2, "repeat_ratio":.2,
           "local_ratio":.4, "temperature":4., "alpha":.5,
           "teacher_logits":[[3.,1.,0.],[0.,2.,1.]],
           "student_logits":[[1.5,.5,0.],[1.,.5,0.]],
           "labels":[0,1], "keep_fraction":.5}

def kd_loss(student, teacher, labels, alpha=.5, temperature=4.):
    ce=F.cross_entropy(student,labels)
    kl=F.kl_div(F.log_softmax(student/temperature,dim=-1),
                F.softmax(teacher/temperature,dim=-1),reduction="batchmean")
    return (1-alpha)*ce+alpha*temperature**2*kl,ce,kl

def mask_rows(model):
    result=[]
    for name,mod in model.named_modules():
        if isinstance(mod,nn.Conv2d):
            weight=mod.weight.detach()
            mask=getattr(mod,"weight_mask",torch.ones_like(weight))
            result.append({"layer":name,"weights":weight.numel(),
                           "masked":int((mask==0).sum()),"zero_values":int((weight==0).sum()),
                           "fraction":float((mask==0).float().mean())})
    return result

def run(outdir, settings=None):
    cfg={**DEFAULT, **(settings or {})};torch.set_num_threads(cfg["threads"]);torch.manual_seed(cfg["seed"])
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    official=M.official_lenet();n_before=M.parameter_count(official)
    x=torch.randn(2,1,28,28)
    source=M.read_json(M.ROOT/"sources/notebooks/ml2023-hw13-pruning-official.ipynb")
    if cfg["q3_ratio"]==.2:
        # The complete original pruning cell, including ratio=0.2, runs unchanged.
        exec(compile("".join(source["cells"][3]["source"]),"official-q3-cell3","exec"),
             {"torch":torch,"model":official,"prune":prune})
    else:
        for _,module in official.named_modules():
            if isinstance(module,nn.Conv2d):
                prune.l1_unstructured(module,name="weight",amount=cfg["q3_ratio"])
    official.eval()
    with torch.no_grad():y=official(x)
    q3={"parameters_before":n_before,"parameters_after":M.parameter_count(official),
        "rows":mask_rows(official),"output_shape":list(y.shape),
        "input_shape":list(x.shape),"conv1_parameters":list(dict(official.conv1.named_parameters())),
        "conv1_buffers":list(dict(official.conv1.named_buffers())),
        "conv1_weight_is_parameter":isinstance(official.conv1.weight,nn.Parameter),
        "conv1_forward_pre_hooks":len(official.conv1._forward_pre_hooks)}
    q3["conv_weights"]=sum(r["weights"] for r in q3["rows"])
    q3["masked"]=sum(r["masked"] for r in q3["rows"])
    q3["all_parameter_fraction_masked"]=q3["masked"]/n_before
    try: official(torch.randn(1,1,32,32))
    except RuntimeError as error:q3["input32_error"]=str(error)

    # Same fixed five weights in two layers: local and global ranking give different masks.
    weights=[[.01,.02,.03,.04,.05],[1.,2.,3.,4.,5.]]
    def pair():
        ms=nn.ModuleList([nn.Conv2d(1,1,(1,5),bias=False) for _ in range(2)])
        with torch.no_grad():
            for m,w in zip(ms,weights):m.weight.copy_(torch.tensor(w).reshape_as(m.weight))
        return ms
    local=pair();glob=pair()
    for m in local:prune.l1_unstructured(m,"weight",amount=cfg["local_ratio"])
    prune.global_unstructured([(m,"weight") for m in glob],pruning_method=prune.L1Unstructured,
                              amount=cfg["local_ratio"])
    ranking={"weights":weights,"ratio":cfg["local_ratio"],
             "local_masks":[m.weight_mask.flatten().tolist() for m in local],
             "global_masks":[m.weight_mask.flatten().tolist() for m in glob]}

    repeated=nn.Linear(100,1,bias=False)
    with torch.no_grad():repeated.weight.copy_(torch.arange(1,101).reshape(1,-1))
    prune.l1_unstructured(repeated,"weight",amount=cfg["repeat_ratio"])
    first=int((repeated.weight_mask==0).sum())
    prune.l1_unstructured(repeated,"weight",amount=cfg["repeat_ratio"])
    second=int((repeated.weight_mask==0).sum())
    iterative={"elements":100,"round_ratio":cfg["repeat_ratio"],"masked_first":first,
               "masked_second":second,"ideal_remaining_fraction":(1-cfg["repeat_ratio"])**2}

    lin=nn.Linear(3,1,bias=False)
    with torch.no_grad():lin.weight.copy_(torch.tensor([[1.,2.,3.]]))
    prune.l1_unstructured(lin,"weight",amount=1)
    output=lin(torch.ones(1,3));loss=output.square().sum();loss.backward()
    gradient=lin.weight_orig.grad.detach().flatten().tolist()
    opt=torch.optim.SGD(lin.parameters(),lr=.1);opt.step();opt.zero_grad()
    with torch.no_grad():before_remove=lin(torch.ones(1,3))
    kept=lin.weight.detach().flatten().tolist()
    prune.remove(lin,"weight")
    with torch.no_grad():after_remove=lin(torch.ones(1,3))
    lin(torch.ones(1,3)).square().sum().backward();opt.step()
    regrowth={"masked_gradient":gradient,"effective_after_masked_step":kept,
              "remove_output_max_error":float((before_remove-after_remove).abs().max()),
              "after_unmasked_step":lin.weight.detach().flatten().tolist(),
              "mask_buffer_exists_after_remove":hasattr(lin,"weight_mask")}

    conv=nn.Conv2d(1,2,1,bias=False)
    bn=nn.BatchNorm2d(2);bn.eval()
    with torch.no_grad():
        conv.weight.copy_(torch.tensor([1.,0.]).reshape(2,1,1,1))
        bn.running_mean.zero_();bn.running_var.fill_(1.);bn.weight.fill_(1.);bn.bias.copy_(torch.tensor([0.,2.]))
        c=conv(torch.tensor([[[[3.]]]]));a=F.relu(bn(c))
    batchnorm={"convolution_output":c.flatten().tolist(),"after_bn_relu":a.flatten().tolist(),
               "sum_two_channels":float(a.sum()),"sum_after_gate":float(a[:,0].sum()),
               "bn_eps":bn.eps}
    btrain=nn.BatchNorm1d(2);btrain.train()
    bn_before=btrain.running_mean.clone()
    with torch.no_grad():btrain(torch.tensor([[2.,4.],[4.,8.]]))
    batchnorm["no_grad_running_mean_before"]=bn_before.tolist()
    batchnorm["no_grad_running_mean_after"]=btrain.running_mean.tolist()

    zs=torch.tensor(cfg["student_logits"],dtype=torch.float64,requires_grad=True)
    zt=torch.tensor(cfg["teacher_logits"],dtype=torch.float64)
    labels=torch.tensor(cfg["labels"])
    loss,ce,kl=kd_loss(zs,zt,labels,cfg["alpha"],cfg["temperature"]);loss.backward()
    q=F.softmax(zt/cfg["temperature"],-1);p=F.softmax(zs.detach()/cfg["temperature"],-1)
    direct=(q*(q.log()-p.log())).sum(-1).mean()
    grad_formula=((1-cfg["alpha"])*(F.softmax(zs.detach(),-1)-F.one_hot(labels,zs.shape[1]))+
                  cfg["alpha"]*cfg["temperature"]*(p-q))/len(zs)
    kd={"teacher_distribution":q.tolist(),"student_distribution":p.tolist(),
        "ce":float(ce.detach()),"kl_teacher_student":float(kl.detach()),"loss":float(loss.detach()),
        "manual_kl":float(direct),"gradient":zs.grad.tolist(),"formula_gradient":grad_formula.tolist(),
        "gradient_max_error":float((zs.grad-grad_formula).abs().max()),
        "batch":len(zs),"classes":zs.shape[1]}

    starter=M.VideoStarter().eval();compact=M.archived_student().eval()
    geometry={"video_starter":M.cost(starter),"archived_student":M.cost(compact)}
    input_image=torch.randn(2,3,224,224)
    for location in ("early","late"):
        gated,slim,keep=M.slim_channels(compact,location,cfg["keep_fraction"])
        with torch.no_grad():err=float((gated(input_image)-slim(input_image)).abs().max())
        geometry[location]={"keep":keep,"kept_channels":len(keep),"gate_slim_max_error":err,
                            "gated":M.cost(gated),"slim":M.cost(slim)}

    archive=M.read_json(M.ROOT/"sources/notes/ml2023-hw13-archive-training-metrics.json")
    epochs=archive["epochs"]
    best_acc=max(epochs,key=lambda r:r["valid"]["accuracy"])
    best_loss=min(epochs,key=lambda r:r["valid"]["loss"])
    archive_summary={"source":archive["source"],"epochs":len(epochs),
                     "best_validation_accuracy":best_acc,"minimum_validation_loss":best_loss,
                     "final":epochs[-1],"reported_by":"archived notebook author"}
    result={"settings":cfg,"torch":torch.__version__,"q3":q3,"ranking":ranking,"iterative":iterative,
            "regrowth":regrowth,"batchnorm":batchnorm,"kd":kd,"geometry":geometry,
            "archived_training":archive_summary}
    M.save_json(outdir/"mechanics.json",result)
    (outdir/"pytorch-prune-adopted-source.txt").write_text(
        inspect.getsource(prune._compute_nparams_toprune)+"\n"+
        inspect.getsource(prune.L1Unstructured.compute_mask),encoding="utf-8")
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--outdir",default="experiments/output/ml2023-hw13/default")
    p.add_argument("--variant",action="store_true");a=p.parse_args()
    cfg={"q3_ratio":.35,"repeat_ratio":.3,"local_ratio":.3,"temperature":1.,"keep_fraction":.75,
         "teacher_logits":[[2.,0.,-1.],[0.,1.,3.]],"student_logits":[[1.,0.,.5],[2.,.5,0.]],"labels":[0,2]} if a.variant else None
    r=run(a.outdir,cfg);print({"q3":r["q3"],"parameter_counts":{k:r["geometry"][k]["parameters"] for k in ["video_starter","archived_student"]}},flush=True)
