"""Executed mechanisms for HW7: the original optimizer bug, BN, KD and groups."""
import json,copy,math,inspect
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import hw7_compression2020 as h
torch.set_num_threads(1)

def flatten_params(model):return torch.cat([p.detach().reshape(-1) for p in model.parameters()]).double().numpy()
def flatten_grad(model):return torch.cat([p.grad.detach().reshape(-1) for p in model.parameters()]).double().numpy()
def state_distance(a,b,names):
    return float(np.linalg.norm(np.concatenate([(a[k].astype(np.float64)-b[k].astype(np.float64)).reshape(-1) for k in names])))

def run_stale():
    protocol,tx,vx,z=h.data()
    rng=np.random.default_rng(991);ids=rng.choice(len(tx),8,replace=False)
    probe=z["test_index"][:16]
    x=h.tensor_x(tx,ids);y=torch.from_numpy(z["train_y"][ids])
    initial,_=h.prune(h.original_model(),.95)
    initial_state=h.state_arrays(initial)
    param_names=list(dict(initial.named_parameters()))
    buffer_names=[k for k in initial_state if "running_" in k]
    folder=h.OUT/"mechanisms";folder.mkdir(exist_ok=True)
    arrays={"batch_indices":ids,"y":y.numpy(),"probe_indices":probe}
    results={}
    initial_vector=flatten_params(initial)
    for route in ("stale","bn-only","rebound"):
        old=h.original_model()
        model=h.StudentNet(width_mult=.95)
        model.load_state_dict({k:torch.from_numpy(v.copy()) for k,v in initial_state.items()})
        opt=torch.optim.AdamW((model if route=="rebound" else old).parameters(),lr=.001,foreach=False)
        ids_model={id(p) for p in model.parameters()}
        overlap=sum(id(p) in ids_model for group in opt.param_groups for p in group["params"])
        history=[]
        arrays.update({f"{route}::initial::{k}":v for k,v in initial_state.items()})
        before_probe=h.predict(model,vx,probe)
        arrays[f"{route}::probe0"]=before_probe
        first_gradient=None
        for step in range(1,5):
            model.train();opt.zero_grad(set_to_none=True)
            logits=model(x);loss=F.cross_entropy(logits,y)
            if route!="bn-only":
                loss.backward();grad=flatten_grad(model)
                if step==1:first_gradient=grad.copy()
                opt.step()
            else:grad=np.zeros_like(initial_vector)
            st=h.state_arrays(model);ev=h.predict(model,vx,probe)
            arrays[f"{route}::probe{step}"]=ev
            arrays[f"{route}::trainlogits{step}"]=logits.detach().numpy()
            history.append({"step":step,"train_ce_before_step":float(loss.detach()),"parameter_l2_change":float(np.linalg.norm(flatten_params(model)-initial_vector)),"bn_running_l2_change":state_distance(st,initial_state,buffer_names),"gradient_l2":float(np.linalg.norm(grad)),"gradient_minus_step_times_first_l2":float(np.linalg.norm(grad-step*first_gradient)) if first_gradient is not None else 0.0,"probe_logit_l2_change":float(np.linalg.norm(ev.astype(np.float64)-before_probe)),"optimizer_state_entries":len(opt.state)})
        arrays.update({f"{route}::final::{k}":v for k,v in h.state_arrays(model).items()})
        if first_gradient is not None:
            arrays[f"{route}::first_gradient"]=first_gradient
            arrays[f"{route}::final_gradient"]=flatten_grad(model)
        results[route]={"history":history,"optimizer_parameter_tensor_overlap":overlap,"new_model_parameter_tensors":len(param_names),"original_optimizer_parameters":sum(p.numel() for g in opt.param_groups for p in g["params"]),"final_probe":h.metrics(ev,z["validation_y"][probe])}
    arrays["stale_bn_only_probe_difference"]=arrays["stale::probe4"]-arrays["bn-only::probe4"]
    np.savez_compressed(folder/"stale-optimizer.npz",**arrays)
    (folder/"stale-optimizer.json").write_text(json.dumps({"routes":results,"batch_size":8,"repeated_same_batch":4,"stale_bn_only_probe_max_abs":float(np.max(np.abs(arrays["stale_bn_only_probe_difference"]))),"source":"original-3.ipynb: optimizer created for old net, then net replaced"},indent=2),encoding="utf-8")
    print("STALE",json.dumps({k:{"overlap":v["optimizer_parameter_tensor_overlap"],"last":v["history"][-1]} for k,v in results.items()}),flush=True)

def run_small():
    folder=h.OUT/"mechanisms";folder.mkdir(exist_ok=True)
    arrays={};details={}
    teacher=torch.tensor([[3.,1.,-2.]],dtype=torch.float64)
    base=torch.tensor([[1.5,.2,-.5]],dtype=torch.float64)
    y=torch.tensor([0]);kd=[]
    for T in (1.,5.,20.):
        s=base.clone().requires_grad_()
        loss,ce,kl=h.objective(s,y,teacher,T,.5);loss.backward()
        p1=torch.softmax(s,1).detach();pT=torch.softmax(s/T,1).detach();qT=torch.softmax(teacher/T,1)
        target=F.one_hot(y,3).double()
        analytic=.5*(p1-target)+.5*T*(pT-qT)
        arrays[f"T{int(T)}_probabilities"]=torch.cat([p1,pT,qT],0).numpy()
        arrays[f"T{int(T)}_grad"]=s.grad.numpy()
        arrays[f"T{int(T)}_analytic"]=analytic.numpy()
        kd.append({"T":T,"total":loss.item(),"hard_ce":ce.item(),"soft_T2_kl":kl.item(),"max_gradient_difference":float((s.grad-analytic).abs().max())})
    details["kd"]=kd
    # Twelve inputs, six outputs, group=3. Columns are inputs, rows outputs.
    group3=np.zeros((6,12),np.int64)
    for g in range(3):group3[2*g:2*g+2,4*g:4*g+4]=1
    a=np.zeros((12,12),np.int64);b=np.zeros_like(a)
    for g in range(3):a[4*g:4*g+4,4*g:4*g+4]=1
    for g in range(4):b[3*g:3*g+3,3*g:3*g+3]=1
    perm=np.array([0,4,8,1,5,9,2,6,10,3,7,11])
    p=np.eye(12,dtype=np.int64)[perm]
    arrays.update(group3=group3,group_first=a,group_second=b,permutation=perm,without_shuffle=(b@a>0).astype(np.int64),with_shuffle=(b@p@a>0).astype(np.int64))
    details["group_cost"]={"Cin":12,"Cout":6,"kernel":3,"standard_weights":12*6*9,"dw_pw_weights":12*9+12*6,"group3_weights":12*6*9//3,"standard_biases":6,"dw_pw_biases":12+6,"group3_biases":6,"with_shuffle_reachable_pairs":int(arrays["with_shuffle"].sum()),"without_shuffle_reachable_pairs":int(arrays["without_shuffle"].sum())}
    gamma=np.array([-2.,.1,.5]);signed=np.argsort(-gamma);absolute=np.argsort(-np.abs(gamma))
    arrays.update(gamma_example=gamma,signed_ranking=signed,absolute_ranking=absolute)
    details["gamma"]={"signed_first":int(signed[0]),"absolute_first":int(absolute[0]),"zero_gamma_beta_example":{"gamma":0.,"beta":2.,"relu6_output":2.}}
    # Full-width reordering is a consistent hidden-channel permutation.
    _,tx,vx,z=h.data();x=h.tensor_x(tx,np.arange(4))
    orig=h.original_model().eval();permuted,ix=h.prune(orig,1.);permuted.eval()
    with torch.no_grad():oa=orig(x).numpy();pa=permuted(x).numpy()
    arrays.update(original_logits=oa,permuted_logits=pa,**ix)
    details["full_width_permutation"]={"max_logit_abs":float(np.max(np.abs(oa-pa))),"predictions_equal":bool(np.array_equal(oa.argmax(1),pa.argmax(1)))}
    # Analytic exact parameter count with fixed stem/end widths.
    widths=np.array([.01,.02,.05,.1,.25,.5,.75,.9,1.])
    ledger=[]
    for w in widths:
        model=h.StudentNet(width_mult=float(w))
        c3,c4,c5,c6=model.bandwidth[3:7]
        formula=7563+77*c3+c3*c4+13*c4+c4*c5+13*c5+c5*c6+269*c6
        ledger.append({"width":float(w),"channels":model.bandwidth,"parameters":sum(p.numel() for p in model.parameters()),"formula":formula})
    details["width_formula"]={"fixed_term":7563,"formula":"7563+77*c3+c3*c4+13*c4+c4*c5+13*c5+c5*c6+269*c6","rows":ledger}
    np.savez_compressed(folder/"small-mechanisms.npz",**arrays)
    (folder/"small-mechanisms.json").write_text(json.dumps(details,indent=2),encoding="utf-8")
    print("SMALL",json.dumps(details),flush=True)

if __name__=="__main__":
    run_stale();run_small()
