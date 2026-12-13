"""CPU training-loop examples for the illustrated PyTorch lesson.
Run: python experiments/morning-pytorch2026-examples.py
Replot saved outputs: add --plots-only.
"""
from pathlib import Path
import argparse, copy, json, math, platform, time, warnings
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset, Subset

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/morning-pytorch2026"
FIG=ROOT/"assets/experiments/morning-pytorch2026"
OUT.mkdir(parents=True,exist_ok=True)
FIG.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)

def jsonable(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu().tolist()
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {str(k):jsonable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [jsonable(v) for v in value]
    return value

def params(model):
    return {n:p.detach().clone() for n,p in model.named_parameters()}

def grads(model):
    return {n:None if p.grad is None else p.grad.detach().clone()
            for n,p in model.named_parameters()}

def momentum(model,optimizer):
    return {n:optimizer.state[p]["momentum_buffer"].detach().clone()
            for n,p in model.named_parameters()
            if "momentum_buffer" in optimizer.state[p]}

def max_difference(a,b):
    return max((a[n]-b[n]).abs().max().item() for n in a)

class Points(Dataset):
    def __init__(self,x,y):
        self.x=x
        self.y=y.long()
    def __len__(self):return len(self.y)
    def __getitem__(self,index):
        return self.x[index],self.y[index],index

class SmallClassifier(nn.Module):
    def __init__(self,dropout=0.25):
        super().__init__()
        self.fc1=nn.Linear(2,4)
        self.dropout=nn.Dropout(dropout)
        self.fc2=nn.Linear(4,2)
    def forward(self,x,trace=False):
        pre=self.fc1(x)
        activated=F.relu(pre)
        hidden=self.dropout(activated)
        logits=self.fc2(hidden)
        if trace:return logits,{"pre":pre,"activated":activated,"hidden":hidden}
        return logits

def make_model():
    model=SmallClassifier()
    with torch.no_grad():
        model.fc1.weight.copy_(torch.tensor([[.5,-.25],[-.25,.5],[.5,.5],[-.5,-.5]]))
        model.fc1.bias.copy_(torch.tensor([.1,.1,.2,.2]))
        model.fc2.weight.copy_(torch.tensor([[.3,-.2,.1,-.3],[-.1,.4,-.2,.2]]))
        model.fc2.bias.copy_(torch.tensor([.05,-.05]))
    return model

def make_data():
    anchors=torch.tensor([[1.,0.],[0.,1.],[-1.,1.],[1.,-1.]])
    splits={}
    for name,count,seed in [("train",160,61131),("validation",40,61132),("test",40,61133)]:
        g=torch.Generator().manual_seed(seed)
        x=torch.randn(count,2,generator=g)
        if name=="train":x[:4]=anchors
        y=(x[:,0]+.5*x[:,1]>0).long()
        splits[name]=Points(x,y)
    return splits

def one_batch_example(dataset):
    loader=DataLoader(Subset(dataset,[0,1,2,3]),batch_size=4,shuffle=False,
                      generator=torch.Generator().manual_seed(61138),num_workers=0)
    x,y,ids=next(iter(loader))
    model=make_model()
    optimizer=torch.optim.SGD(model.parameters(),lr=.1,momentum=.9)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    before=params(model)
    shallow_state=model.state_dict()
    frozen_state=copy.deepcopy(model.state_dict())
    before_grads=grads(model)
    torch.manual_seed(61140)
    logits,t=model(x,trace=True)
    logits.retain_grad()
    loss=F.cross_entropy(logits,y)
    after_forward=params(model)
    loss.backward()
    gradient=grads(model)
    after_backward=params(model)
    with torch.no_grad():
        probabilities=logits.softmax(-1)
        one_hot=F.one_hot(y,2).to(logits.dtype)
        dz=(probabilities-one_hot)/len(y)
        # Only positive ReLU entries affect this derivative.
        dropout_multiplier=torch.where(t["activated"]>0,
                                       t["hidden"]/t["activated"].clamp_min(1e-30),
                                       torch.zeros_like(t["hidden"]))
        dh=(dz@before["fc2.weight"])*dropout_multiplier
        dpre=dh*(t["pre"]>0)
        manual={
            "fc1.weight":dpre.T@x,"fc1.bias":dpre.sum(0),
            "fc2.weight":dz.T@t["hidden"],"fc2.bias":dz.sum(0)
        }
        per_item=-probabilities[torch.arange(len(y)),y].log()
    optimizer.step()
    after_step=params(model)
    first_momentum=momentum(model,optimizer)
    gradient_after_step=grads(model)
    shallow_after={n:v.detach().clone() for n,v in shallow_state.items()}
    frozen_after={n:v.detach().clone() for n,v in frozen_state.items()}
    optimizer.zero_grad(set_to_none=True)
    after_clear=grads(model)
    momentum_after_clear=momentum(model,optimizer)
    second_logits,second_t=model(x,trace=True)
    second_loss=F.cross_entropy(second_logits,y)
    second_loss.backward()
    second_gradient=grads(model)
    second_before=params(model)
    optimizer.step()
    second_after=params(model)
    second_momentum=momentum(model,optimizer)
    expected_first={n:before[n]-.1*gradient[n] for n in before}
    expected_second_buffer={n:.9*first_momentum[n]+second_gradient[n] for n in before}
    expected_second={n:second_before[n]-.1*expected_second_buffer[n] for n in before}
    return {
        "dataset_ids":ids,"x":x,"y":y,"batch_size":len(y),
        "parameters":sum(p.numel() for p in model.parameters()),
        "dropout_p":.25,"learning_rate":.1,"momentum_factor":.9,
        "initial_parameters":before,"initial_gradients":before_grads,
        "pre":t["pre"],"relu":t["activated"],"after_dropout":t["hidden"],
        "positive_relu_dropout_multiplier":dropout_multiplier,
        "logits":logits,"probabilities":probabilities,"per_item_CE":per_item,
        "mean_CE":loss.item(),"dlogits":logits.grad,"manual_dlogits":dz,
        "gradients":gradient,"manual_gradients":manual,
        "manual_gradient_max_error":max_difference(gradient,manual),
        "parameter_change_after_forward":max_difference(before,after_forward),
        "parameter_change_after_backward":max_difference(before,after_backward),
        "parameters_after_step":after_step,"momentum_after_step":first_momentum,
        "gradient_change_after_step":max_difference(gradient,gradient_after_step),
        "first_update_formula_error":max_difference(after_step,expected_first),
        "gradients_after_clear":after_clear,
        "momentum_change_after_clear":max_difference(first_momentum,momentum_after_clear),
        "shallow_state_after_step":shallow_after,"deepcopy_state_after_step":frozen_after,
        "shallow_state_change":max_difference(before,shallow_after),
        "deepcopy_state_change":max_difference(before,frozen_after),
        "second_step":{"logits":second_logits,"after_dropout":second_t["hidden"],
                       "CE":second_loss.item(),"gradients":second_gradient,
                       "parameters_before":second_before,"parameters_after":second_after,
                       "momentum":second_momentum,
                       "momentum_formula_error":max_difference(second_momentum,expected_second_buffer),
                       "update_formula_error":max_difference(second_after,expected_second)}
    }

def gradients_and_shapes(dataset):
    x=torch.arange(24.).reshape(2,3,4)
    transposed=x.transpose(1,2)
    try:
        transposed.view(2,12)
        view_error=None
    except RuntimeError as error:view_error=str(error).splitlines()[0]
    a=torch.tensor([[1.,0.],[-1.,1.]],requires_grad=True)
    z=a.square().sum();z.backward()
    arr=np.array([1.,2.,3.])
    shared=torch.from_numpy(arr)
    copied=torch.tensor(arr)
    arr[0]=9.
    logits=torch.tensor([[2.,-1.],[.1,1.5]],requires_grad=True)
    target=torch.tensor([0,1])
    ce=F.cross_entropy(logits,target);ce.backward()
    double_logits=logits.detach().clone().requires_grad_()
    double_ce=F.cross_entropy(double_logits.softmax(-1),target);double_ce.backward()
    pred=torch.tensor([[1.],[3.]],requires_grad=True)
    target_reg=torch.tensor([1.,2.])
    correct_mse=F.mse_loss(pred,target_reg[:,None]);correct_mse.backward()
    correct_reg_grad=pred.grad.detach().clone()
    pred.grad=None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        wrong_mse=F.mse_loss(pred,target_reg)
    wrong_mse.backward()
    wrong_reg_grad=pred.grad.detach().clone()
    model=make_model().eval()
    bx=dataset.x[:4];by=dataset.y[:4]
    model.zero_grad(set_to_none=True)
    full=F.cross_entropy(model(bx),by);full.backward()
    full_grad=grads(model)
    F.cross_entropy(model(bx),by).backward()
    doubled=grads(model)
    model.zero_grad(set_to_none=True)
    micro_losses=[]
    for indices in [slice(0,1),slice(1,4)]:
        n=len(by[indices])
        loss=F.cross_entropy(model(bx[indices]),by[indices])
        micro_losses.append({"n":n,"mean_CE":loss.item(),"coefficient":n/4})
        (loss*n/4).backward()
    weighted=grads(model)
    model.zero_grad(set_to_none=True)
    for indices in [slice(0,1),slice(1,4)]:
        (F.cross_entropy(model(bx[indices]),by[indices])*.5).backward()
    unweighted=grads(model)
    maximum_values,maximum_indices=torch.max(torch.tensor([[1.,4.,2.],[3.,0.,5.]]),dim=0)
    return {
        "shape":{"input":x,"transpose_1_2":transposed,"transpose_stride":transposed.stride(),
                 "reshape_2_4_3":x.reshape(2,4,3),
                 "transpose_then_reshape_2_12":transposed.reshape(2,12),
                 "view_error":view_error,"unsqueeze_1_shape":list(x.unsqueeze(1).shape),
                 "squeeze_0_shape":list(x.squeeze(0).shape),
                 "flatten_1_shape":list(x.flatten(1).shape),
                 "cat_dim1_shape":list(torch.cat([x,x],1).shape),
                 "linear_4_2_shape":list(nn.Linear(4,2)(x).shape)},
        "autograd_square_sum":{"x":a,"z":z.item(),"gradient":a.grad},
        "numpy_storage":{"numpy_after_change":arr,"from_numpy":shared,"tensor_copy":copied},
        "cross_entropy":{"logits":logits,"target":target,"probabilities":logits.softmax(-1),
                         "CE":ce.item(),"gradient":logits.grad,
                         "softmax_then_CE":double_ce.item(),"double_gradient":double_logits.grad},
        "MSE_broadcasting":{"prediction":pred,"target_vector":target_reg,
                            "correct_difference":pred.detach()-target_reg[:,None],
                            "broadcast_difference":pred.detach()-target_reg,
                            "correct_MSE":correct_mse.item(),"broadcast_MSE":wrong_mse.item(),
                            "correct_gradient":correct_reg_grad,"broadcast_gradient":wrong_reg_grad,
                            "warning":[str(w.message) for w in caught]},
        "accumulation":{"mode":"eval to hold Dropout inactive while comparing fixed-parameter gradients",
                        "full_CE":full.item(),"microbatches":micro_losses,"full_gradient":full_grad,
                        "weighted_gradient":weighted,"unweighted_gradient":unweighted,
                        "weighted_max_error":max_difference(full_grad,weighted),
                        "unweighted_max_error":max_difference(full_grad,unweighted),
                        "two_backwards_max_error_from_twice_gradient":
                            max_difference(doubled,{n:2*g for n,g in full_grad.items()})},
        "torch_max_dim0":{"input":[[1,4,2],[3,0,5]],"values":maximum_values,"indices":maximum_indices}
    }

def mode_examples():
    cases={}
    for train in [True,False]:
        for record_grad in [True,False]:
            name=("train" if train else "eval")+("_grad" if record_grad else "_no_grad")
            dropout=nn.Dropout(.25);dropout.train(train)
            x=torch.ones(4,4,requires_grad=True)
            torch.manual_seed(61150)
            with torch.set_grad_enabled(record_grad):
                out=dropout(x)
                after_new_operation=out*2
            bn=nn.BatchNorm1d(2,momentum=.1)
            bn.train(train)
            bx=torch.tensor([[1.,2.],[3.,4.],[5.,8.],[7.,10.]],requires_grad=True)
            with torch.set_grad_enabled(record_grad):bout=bn(bx)
            cases[name]={
                "training":train,"grad_enabled":record_grad,
                "dropout_output":out,"dropout_requires_grad":out.requires_grad,
                "dropout_then_multiply_requires_grad":after_new_operation.requires_grad,
                "batchnorm_output":bout,"batchnorm_requires_grad":bout.requires_grad,
                "running_mean":bn.running_mean.clone(),"running_var":bn.running_var.clone(),
                "num_batches_tracked":bn.num_batches_tracked.item(),
                "batchnorm_state_dict_keys":list(bn.state_dict())
            }
    return {"dropout_p":.25,"batchnorm_input":[[1,2],[3,4],[5,8],[7,10]],
            "batch_mean":[4,6],"batch_biased_variance":[5,10],
            "batch_unbiased_variance":[20/3,40/3],"batchnorm_eps":1e-5,
            "batchnorm_momentum":.1,"cases":cases}

def gradient_states():
    base=nn.Linear(1,1,bias=False)
    with torch.no_grad():base.weight.fill_(1.)
    opt=torch.optim.SGD(base.parameters(),lr=.1,momentum=.9)
    base(torch.ones(1,1)).square().sum().backward()
    first_grad=base.weight.grad.item()
    opt.step()
    saved_model=copy.deepcopy(base.state_dict())
    saved_opt=copy.deepcopy(opt.state_dict())
    cases={}
    for kind in ["none","zero","stale"]:
        model=nn.Linear(1,1,bias=False);model.load_state_dict(saved_model)
        optimizer=torch.optim.SGD(model.parameters(),lr=.1,momentum=.9)
        optimizer.load_state_dict(copy.deepcopy(saved_opt))
        model.weight.grad=None if kind=="none" else torch.full_like(model.weight,0. if kind=="zero" else first_grad)
        model.eval()
        with torch.no_grad():optimizer.step()
        cases[kind]={"weight_after":model.weight.item(),
                     "gradient":None if model.weight.grad is None else model.weight.grad.item(),
                     "momentum_buffer":optimizer.state[model.weight]["momentum_buffer"].item()}
    return {"initial_weight":1.,"first_gradient":first_grad,"first_weight":base.weight.item(),
            "first_momentum":opt.state[base.weight]["momentum_buffer"].item(),
            "all_next_steps":"model.eval(); with torch.no_grad(): optimizer.step()",
            "cases":cases}


def evaluate(model,dataset,capture=False):
    loader=DataLoader(dataset,batch_size=32,shuffle=False,num_workers=0,
                      generator=torch.Generator().manual_seed(61162))
    model.eval()
    loss_sum=0.;correct=0;count=0;batches=[];all_logits=[];all_ids=[]
    with torch.no_grad():
        for x,y,ids in loader:
            logits=model(x)
            loss=F.cross_entropy(logits,y)
            n=len(y)
            loss_sum+=loss.item()*n
            correct+=(logits.argmax(1)==y).sum().item()
            count+=n
            batches.append({"count":n,"mean_CE":loss.item(),"loss_sum":loss.item()*n})
            if capture:
                all_logits.append(logits);all_ids.append(ids)
    result={"CE":loss_sum/count,"accuracy":correct/count,"correct":correct,"count":count,
            "batches":batches,"unweighted_batch_mean":sum(b["mean_CE"] for b in batches)/len(batches)}
    if capture:
        result["logits"]=torch.cat(all_logits);result["ids"]=torch.cat(all_ids)
    return result

def train_epoch(model,optimizer,loader,capture_first=False):
    model.train()
    loss_sum=0.;count=0;batch_losses=[];order=[];first=None
    for batch_index,(x,y,ids) in enumerate(loader):
        optimizer.zero_grad(set_to_none=True)
        logits,t=model(x,trace=True)
        loss=F.cross_entropy(logits,y)
        loss.backward()
        if batch_index==0 and capture_first:
            first={
                "ids":ids.detach().clone(),"x":x.detach().clone(),"y":y.detach().clone(),
                "logits_before_step":logits.detach().clone(),
                "relu":t["activated"].detach().clone(),
                "after_dropout":t["hidden"].detach().clone(),
                "gradients":grads(model),"parameters_before":params(model),
                "momentum_before":momentum(model,optimizer),"CE":loss.item()
            }
        optimizer.step()
        if first is not None and batch_index==0:
            first["parameters_after"]=params(model)
            first["momentum_after"]=momentum(model,optimizer)
        n=len(y);loss_sum+=loss.item()*n;count+=n
        batch_losses.append(loss.item());order.extend(ids.tolist())
    return {"online_CE":loss_sum/count,"batches":batch_losses,"count":count,"order":order,
            "first_batch":first}

def training_and_resume(splits):
    model=make_model()
    optimizer=torch.optim.SGD(model.parameters(),lr=.1,momentum=.9,weight_decay=0.)
    generator=torch.Generator().manual_seed(61161)
    loader=DataLoader(splits["train"],batch_size=32,shuffle=True,generator=generator,num_workers=0)
    initial_state=params(model)
    initial={"train":evaluate(model,splits["train"]),"validation":evaluate(model,splits["validation"])}
    torch.manual_seed(61160)
    history=[];states={0:params(model)};all_orders=[];reference_first={}
    best_loss=float("inf");best_state=None;best_epoch=None;checkpoint=None
    epochs=40;cut=20
    for epoch in range(1,epochs+1):
        train=train_epoch(model,optimizer,loader,capture_first=epoch in [1,cut+1])
        train_eval=evaluate(model,splits["train"])
        validation=evaluate(model,splits["validation"])
        states[epoch]=params(model);all_orders.append(train["order"])
        history.append({"epoch":epoch,"online_train_CE":train["online_CE"],
                        "train_eval_CE":train_eval["CE"],"train_eval_accuracy":train_eval["accuracy"],
                        "validation_CE":validation["CE"],"validation_accuracy":validation["accuracy"],
                        "batch_CE":train["batches"],"first_batch_ids":train["order"][:32]})
        if train["first_batch"] is not None:reference_first[epoch]=train["first_batch"]
        if validation["CE"]<best_loss:
            best_loss=validation["CE"];best_epoch=epoch;best_state=copy.deepcopy(model.state_dict())
        if epoch==cut:
            checkpoint={
                "epoch":epoch,"model_state_dict":copy.deepcopy(model.state_dict()),
                "optimizer_state_dict":copy.deepcopy(optimizer.state_dict()),
                "torch_rng_state":torch.get_rng_state().clone(),
                "loader_rng_state":generator.get_state().clone(),
                "best_model_state_dict":copy.deepcopy(best_state),
                "best_validation_loss":best_loss,"best_epoch":best_epoch,
                "model_training_at_save":model.training
            }
            torch.save(checkpoint,OUT/"epoch20.pt")
    final_state=params(model)
    final_validation=evaluate(model,splits["validation"])
    final_momentum=momentum(model,optimizer)
    torch.save(model.state_dict(),OUT/"final-weights.pt")
    selected=make_model();selected.load_state_dict(best_state);selected.eval()
    best_validation=evaluate(selected,splits["validation"],capture=True)
    test=evaluate(selected,splits["test"],capture=True)
    torch.save(selected.state_dict(),OUT/"best-weights.pt")
    reloaded=make_model()
    reloaded.load_state_dict(torch.load(OUT/"best-weights.pt",map_location="cpu",weights_only=True))
    mode_after_load=reloaded.training
    probe=splits["validation"].x[:8]
    with torch.no_grad():
        wanted=selected(probe)
        torch.manual_seed(61173)
        train_output_1=reloaded(probe)
        train_output_2=reloaded(probe)
        reloaded.eval()
        restored_output=reloaded(probe)
    reload_record={
        "fresh_model_training_after_load":mode_after_load,
        "eval_logits_max_error":(wanted-restored_output).abs().max().item(),
        "loaded_train_vs_selected_eval_max_error":(train_output_1-wanted).abs().max().item(),
        "loaded_train_two_forwards_max_difference":(train_output_1-train_output_2).abs().max().item(),
        "probe":probe,"selected_eval_logits":wanted,
        "loaded_train_logits_1":train_output_1,"loaded_train_logits_2":train_output_2,
        "loaded_eval_logits":restored_output
    }
    resume={}
    for variant in ["full","without_optimizer","without_shuffle_rng","without_dropout_rng"]:
        saved=torch.load(OUT/"epoch20.pt",map_location="cpu",weights_only=True)
        resumed=make_model();resumed.load_state_dict(saved["model_state_dict"])
        opt=torch.optim.SGD(resumed.parameters(),lr=.1,momentum=.9,weight_decay=0.)
        if variant!="without_optimizer":opt.load_state_dict(saved["optimizer_state_dict"])
        g=torch.Generator().manual_seed(61161)
        if variant!="without_shuffle_rng":g.set_state(saved["loader_rng_state"])
        branch_loader=DataLoader(splits["train"],batch_size=32,shuffle=True,generator=g,num_workers=0)
        if variant=="without_dropout_rng":torch.manual_seed(61160)
        else:torch.set_rng_state(saved["torch_rng_state"])
        branch_history=[];first=None
        for epoch in range(cut+1,epochs+1):
            train=train_epoch(resumed,opt,branch_loader,capture_first=epoch==cut+1)
            validation=evaluate(resumed,splits["validation"])
            if first is None:first=train["first_batch"]
            branch_history.append({
                "epoch":epoch,"online_train_CE":train["online_CE"],
                "validation_CE":validation["CE"],"validation_accuracy":validation["accuracy"],
                "parameter_max_difference_from_uninterrupted":max_difference(params(resumed),states[epoch])
            })
        first_ref=reference_first[cut+1]
        first_ids_same=torch.equal(first["ids"],first_ref["ids"])
        resume[variant]={
            "restored_optimizer":variant!="without_optimizer",
            "restored_shuffle_rng":variant!="without_shuffle_rng",
            "restored_dropout_rng":variant!="without_dropout_rng",
            "first_resumed_batch":first,
            "first_batch_ids_equal":first_ids_same,
            "first_logits_max_difference":(first["logits_before_step"]-first_ref["logits_before_step"]).abs().max().item(),
            "first_step_parameter_max_difference":
                max_difference(first["parameters_after"],first_ref["parameters_after"]),
            "final_parameter_max_difference":max_difference(params(resumed),final_state),
            "final_momentum_max_difference":max_difference(momentum(resumed,opt),final_momentum),
            "final_validation":evaluate(resumed,splits["validation"]),
            "history":branch_history
        }
        print("Resume",variant,"final parameter difference",
              resume[variant]["final_parameter_max_difference"],flush=True)
    shuffled_loader=DataLoader(splits["validation"],batch_size=13,shuffle=True,num_workers=0,
                               generator=torch.Generator().manual_seed(61170))
    ids_list=[];logits_list=[]
    selected.eval()
    with torch.no_grad():
        for x,y,ids in shuffled_loader:
            ids_list.append(ids);logits_list.append(selected(x))
    shuffled_ids=torch.cat(ids_list);shuffled_logits=torch.cat(logits_list)
    sorting=shuffled_ids.argsort()
    ordered_logits=shuffled_logits[sorting]
    y=splits["validation"].y
    order_record={
        "ids_in_prediction_order":shuffled_ids,
        "predictions_in_prediction_order":shuffled_logits.argmax(1),
        "original_order_targets":y,
        "accuracy_if_rows_are_compared_to_original_order":(shuffled_logits.argmax(1)==y).double().mean().item(),
        "accuracy_after_sorting_by_ids":(ordered_logits.argmax(1)==y).double().mean().item(),
        "sorted_logits_max_error":(ordered_logits-best_validation["logits"]).abs().max().item()
    }
    data={}
    for name,dataset in splits.items():
        data[name+"_x"]=dataset.x.numpy();data[name+"_y"]=dataset.y.numpy()
    data["training_orders"]=np.asarray(all_orders,dtype=np.int64)
    return {
        "task":"Class 1 iff x1 + 0.5*x2 > 0. The first four training samples are the displayed batch.",
        "configuration":{"split_sizes":{k:len(v) for k,v in splits.items()},
                         "data_seeds":{"train":61131,"validation":61132,"test":61133},
                         "dropout_rng_seed":61160,"loader_rng_seed":61161,
                         "model":"Linear(2,4), ReLU, Dropout(0.25), Linear(4,2)",
                         "parameters":22,"batch_size":32,"updates_per_epoch":5,"epochs":40,
                         "optimizer":"SGD","learning_rate":.1,"momentum":.9,"weight_decay":0.,
                         "criterion":"mean unweighted CrossEntropyLoss",
                         "device":"cpu","dtype":"float64","num_workers":0},
        "initial":initial,"history":history,"first_training_batch":reference_first[1],
        "best_epoch":best_epoch,"best_validation":best_validation,
        "final_validation":final_validation,"test":test,
        "model_states":{"initial":initial_state,"best":best_state,"final":final_state},
        "checkpoint":{"path":"experiments/output/morning-pytorch2026/epoch20.pt","epoch":cut,
                      "keys":list(checkpoint),"model_training_at_save":checkpoint["model_training_at_save"],
                      "optimizer_param_groups":checkpoint["optimizer_state_dict"]["param_groups"],
                      "optimizer_buffer_shapes":{n:list(v.shape) for n,v in final_momentum.items()},
                      "restart_boundary":"After epoch 20 validation; next operation is epoch 21 train().",
                      "randomness_used":"CPU Dropout global torch RNG and one DataLoader Generator; data is already generated; num_workers=0."},
        "uninterrupted_first_batch_after_checkpoint":reference_first[cut+1],
        "resume_comparisons":resume,"reload":reload_record,"prediction_order":order_record
    },data

def notebook_dataset():
    class Alphabet(Dataset):
        def __init__(self):self.data="abcdefghijklmnopqrstuvwxyz"
        def __len__(self):return 2*len(self.data)
        def __getitem__(self,index):
            value=self.data[index%26]
            return index,value.upper() if index>=26 else value
    dataset=Alphabet()
    loader=DataLoader(dataset,batch_size=5,shuffle=True,num_workers=0,
                      generator=torch.Generator().manual_seed(61180))
    batches=[{"ids":ids,"letters":list(letters)} for ids,letters in loader]
    return {"source":"2021 TA notebook cells 25-36","stored_lowercase_letters":26,
            "dataset_length":len(dataset),"selected_items":{i:dataset[i][1] for i in [0,25,26,51]},
            "batch_size":5,"batches":batches,"number_of_batches":len(batches),
            "last_batch_count":len(batches[-1]["letters"])}


def draw_figures(report,data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
                         "axes.spines.top":False,"axes.spines.right":False,
                         "figure.facecolor":"#f8fafc","axes.facecolor":"#ffffff",
                         "axes.titleweight":"bold","axes.titlesize":12,"savefig.facecolor":"#f8fafc"})
    blue="#2563eb";orange="#ea580c";green="#059669";purple="#7c3aed"
    def save(fig,name):
        fig.savefig(FIG/name,dpi=150,bbox_inches="tight")
        plt.close(fig)
    def mat(ax,a,title,cmap="Blues",signed=False,fmt=".3f"):
        a=np.atleast_2d(np.asarray(a,dtype=float))
        kwargs={}
        if signed:
            limit=max(.01,np.abs(a).max())
            kwargs={"vmin":-limit,"vmax":limit};cmap="RdBu_r"
        ax.imshow(a,cmap=cmap,aspect="auto",**kwargs)
        ax.set_xticks(range(a.shape[1]));ax.set_yticks(range(a.shape[0]))
        for i in range(a.shape[0]):
            for j in range(a.shape[1]):
                ax.text(j,i,format(a[i,j],fmt),ha="center",va="center",
                        color="black",fontsize=10,
                        bbox={"facecolor":"white","alpha":.72,"edgecolor":"none","pad":1.2})
        ax.set_title(title);ax.set_xlabel("column");ax.set_ylabel("sample")

    one=report["one_batch"]
    fig,axes=plt.subplots(2,3,figsize=(13,7.1),layout="constrained")
    for ax,key,title in zip(axes.flat,["x","pre","relu","after_dropout","logits","probabilities"],
                           ["Input X (4 x 2)","Linear 1 (4 x 4)","ReLU (4 x 4)",
                            "Dropout p=0.25 (4 x 4)","Logits (4 x 2)","Softmax for inspection"]):
        mat(ax,one[key],title,signed=key in ["x","pre","logits"])
    fig.suptitle("One actual batch: targets [1, 1, 0, 1]",fontsize=16,fontweight="bold")
    save(fig,"batch-forward.png")

    fig,axes=plt.subplots(1,3,figsize=(12.5,4.2),layout="constrained")
    names=["fc1.weight","fc1.bias","fc2.weight","fc2.bias"]
    labels=[];vectors={k:[] for k in ["initial","gradient","updated"]}
    for n in names:
        a=np.asarray(one["initial_parameters"][n])
        for index in np.ndindex(a.shape):labels.append(n.replace("fc","L")+str(index))
        vectors["initial"].extend(a.ravel())
        vectors["gradient"].extend(np.asarray(one["gradients"][n]).ravel())
        vectors["updated"].extend(np.asarray(one["parameters_after_step"][n]).ravel())
    pos=np.arange(22)
    for ax,key,title,color in zip(axes,vectors,
             ["22 initial parameters","Accumulated gradients","Parameters after SGD step"],
             [blue,orange,green]):
        ax.bar(pos,vectors[key],color=color)
        ax.axhline(0,color="#64748b",lw=.8);ax.set_xticks([0,7,8,11,12,19,20,21])
        ax.set_xticklabels(["W1[0]","W1[7]","b1[0]","b1[3]","W2[0]","W2[7]","b2[0]","b2[1]"],
                           rotation=50,ha="right")
        ax.set_title(title);ax.set_ylabel("value")
    fig.suptitle("backward() fills .grad; step() changes parameters",fontsize=15,fontweight="bold")
    save(fig,"gradient-and-update.png")

    shapes=report["tensors_and_gradients"]
    mse=shapes["MSE_broadcasting"]
    fig,axes=plt.subplots(1,2,figsize=(8.8,4),layout="constrained")
    mat(axes[0],mse["correct_difference"],"Matched shapes (2,1): MSE = 0.5",signed=True,fmt=".0f")
    mat(axes[1],mse["broadcast_difference"],"Broadcast (2,2): MSE = 1.5",signed=True,fmt=".0f")
    axes[0].set_xlabel("paired target");axes[1].set_xlabel("both targets")
    fig.suptitle("Prediction minus target",fontsize=15,fontweight="bold")
    for ax in axes:ax.images[0].set_clim(-2,2)
    save(fig,"mse-broadcast.png")

    cases=report["gradient_states"]["cases"]
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout="constrained")
    labels=["grad = None","grad = 0","stale grad = 2"]
    vals=[cases[k]["weight_after"] for k in ["none","zero","stale"]]
    buffers=[cases[k]["momentum_buffer"] for k in ["none","zero","stale"]]
    axes[0].bar(labels,vals,color=[blue,orange,purple]);axes[0].axhline(.8,color="#64748b",ls="--",lw=1)
    axes[0].set_ylim(0,1);axes[0].set_title("Parameter after the next step")
    for i,v in enumerate(vals):axes[0].text(i,v+.025,f"{v:.2f}",ha="center")
    axes[1].bar(labels,buffers,color=[blue,orange,purple]);axes[1].set_ylim(0,4.5)
    axes[1].set_title("Momentum buffer after the next step")
    for i,v in enumerate(buffers):axes[1].text(i,v+.1,f"{v:.1f}",ha="center")
    for ax in axes:ax.tick_params(axis="x",labelsize=9)
    fig.suptitle("All three calls run inside eval() + no_grad()",fontsize=15,fontweight="bold")
    save(fig,"none-zero-stale.png")

    modes=report["modes"]["cases"]
    fig,axes=plt.subplots(1,2,figsize=(9,4.4),layout="constrained")
    mat(axes[0],modes["train_grad"]["dropout_output"],"train(): zeros or 4/3",fmt=".2f")
    mat(axes[1],modes["eval_grad"]["dropout_output"],"eval(): all ones",fmt=".2f")
    fig.suptitle("Dropout on the same 4 x 4 input of ones",fontsize=15,fontweight="bold")
    for ax in axes:ax.images[0].set_clim(0,4/3)
    save(fig,"dropout-modes.png")

    fig,axes=plt.subplots(1,2,figsize=(10,4.7),layout="constrained")
    case_keys=["train_grad","train_no_grad","eval_grad","eval_no_grad"]
    short=["train + grad","train + no_grad","eval + grad","eval + no_grad"]
    xx=np.arange(4)
    for ax,key,title in zip(axes,["running_mean","running_var"],
                           ["BatchNorm running mean","BatchNorm running variance"]):
        for j,col in enumerate([blue,orange]):
            yy=[modes[k][key][j] for k in case_keys]
            ax.bar(xx+(j-.5)*.34,yy,width=.34,color=col,label=f"feature {j}")
            for i,v in enumerate(yy):ax.text(xx[i]+(j-.5)*.34,v+.025,f"{v:.3f}",ha="center",fontsize=8)
        ax.set_xticks(xx,short,rotation=20,ha="right");ax.set_title(title)
        ax.set_ylim(0,max(modes[k][key][j] for k in case_keys for j in range(2))*1.18+.1)
    handles,labels=axes[1].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=2)
    fig.suptitle("no_grad() leaves train-mode BatchNorm updates active",fontsize=15,fontweight="bold")
    save(fig,"batchnorm-modes.png")

    training=report["training"];hist=training["history"]
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    epochs=[h["epoch"] for h in hist]
    for key,label,col,ls in [
        ("online_train_CE","Train batches during updates",orange,"-"),
        ("train_eval_CE","Fixed model, train set in eval()",blue,"-"),
        ("validation_CE","Fixed model, validation set",purple,"-")]:
        axes[0].plot(epochs,[h[key] for h in hist],color=col,label=label,ls=ls)
    axes[0].axvline(training["best_epoch"],color="#64748b",ls="--",lw=1)
    axes[0].set_ylabel("Mean cross entropy");axes[0].set_title("Three losses answer different questions")
    axes[0].legend(fontsize=8,loc="upper right")
    for key,label,col in [("train_eval_accuracy","train in eval()",blue),
                           ("validation_accuracy","validation",purple)]:
        axes[1].plot(epochs,[100*h[key] for h in hist],color=col,label=label)
    axes[1].set_ylabel("Accuracy (%)");axes[1].set_ylim(0,103);axes[1].set_title("One stored model per epoch")
    axes[1].legend(loc="lower right")
    for ax in axes:ax.set_xlabel("epoch");ax.grid(alpha=.18)
    save(fig,"training-history.png")

    fig,axes=plt.subplots(1,3,figsize=(12.6,4.2),layout="constrained")
    gx,gy=np.meshgrid(np.linspace(-3,3,180),np.linspace(-3,3,180))
    points=torch.tensor(np.c_[gx.ravel(),gy.ravel()])
    for ax,key,title in zip(axes,["initial","best","final"],
                            ["Initial model",f"Selected epoch {training['best_epoch']}","Final epoch 40"]):
        model=make_model()
        model.load_state_dict({k:torch.tensor(v) for k,v in training["model_states"][key].items()})
        model.eval()
        with torch.no_grad():prob=model(points).softmax(1)[:,1].numpy().reshape(gx.shape)
        ax.contourf(gx,gy,prob,levels=np.linspace(0,1,11),cmap="RdBu",alpha=.55,vmin=0,vmax=1)
        ax.contour(gx,gy,prob,levels=[.5],colors=[purple],linewidths=1.5)
        ax.plot([-1.5,1.5],[3,-3],"k--",lw=1.2,label="true boundary")
        for split,marker,size in [("train","o",12),("validation","x",35),("test","^",25)]:
            x=data[split+"_x"];y=data[split+"_y"]
            ax.scatter(x[:,0],x[:,1],c=y,cmap="RdBu",vmin=0,vmax=1,marker=marker,s=size,
                       edgecolors="#334155" if marker!="x" else None,linewidths=.5,label=split)
        ax.set_xlim(-3,3);ax.set_ylim(-3,3);ax.set_aspect("equal");ax.set_title(title)
        ax.set_xlabel("x1");ax.set_ylabel("x2")
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=4)
    save(fig,"decision-boundaries.png")

    bv=training["best_validation"];batches=bv["batches"]
    fig,axes=plt.subplots(1,2,figsize=(9,4.3),layout="constrained")
    axes[0].bar(["32 examples","8 examples"],[b["mean_CE"] for b in batches],color=[blue,orange])
    for i,b in enumerate(batches):axes[0].text(i,b["mean_CE"]+.004,f'{b["mean_CE"]:.4f}',ha="center")
    axes[0].set_ylim(0,max(b["mean_CE"] for b in batches)*1.25+.01)
    axes[0].set_title("Validation batch means");axes[0].set_ylabel("Cross entropy")
    weights=[bv["CE"],bv["unweighted_batch_mean"]]
    axes[1].bar(["Weighted by sample count","Mean of two batch means"],weights,color=[green,purple])
    for i,v in enumerate(weights):axes[1].text(i,v+.004,f"{v:.4f}",ha="center")
    axes[1].set_ylim(0,max(weights)*1.25+.01);axes[1].tick_params(axis="x",labelsize=8)
    axes[1].set_title("The same 40 examples");axes[1].set_ylabel("Reported loss")
    save(fig,"validation-weighting.png")

    fig,axes=plt.subplots(1,2,figsize=(11,4.6),layout="constrained")
    variants=training["resume_comparisons"]
    colors={"full":green,"without_optimizer":orange,"without_shuffle_rng":blue,"without_dropout_rng":purple}
    labels={"full":"Restore all","without_optimizer":"Drop momentum",
            "without_shuffle_rng":"Reset shuffle RNG","without_dropout_rng":"Reset Dropout RNG"}
    for key,record in variants.items():
        ee=[h["epoch"] for h in record["history"]]
        dd=[h["parameter_max_difference_from_uninterrupted"] for h in record["history"]]
        axes[0].plot(ee,dd,label=labels[key],color=colors[key])
        axes[1].plot(ee,[h["validation_CE"] for h in record["history"]],label=labels[key],color=colors[key])
    axes[0].set_title("Distance from uninterrupted training")
    axes[0].set_ylabel("Maximum absolute parameter difference")
    axes[1].set_title("Validation loss after restart");axes[1].set_ylabel("Cross entropy")
    for ax in axes:ax.set_xlabel("epoch");ax.grid(alpha=.18)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=4,fontsize=9)
    save(fig,"checkpoint-resume.png")

    return sorted(p.name for p in FIG.glob("*.png"))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--plots-only",action="store_true")
    args=parser.parse_args()
    if args.plots_only:
        report=json.loads((OUT/"results.json").read_text(encoding="utf-8"))
        with np.load(OUT/"data.npz") as stored:data={k:stored[k] for k in stored.files}
        files=draw_figures(report,data)
        print("Replotted",len(files),"figures",flush=True)
        return
    started=time.perf_counter()
    splits=make_data()
    report={
        "runtime":{"python":platform.python_version(),"torch":torch.__version__,"numpy":np.__version__,
                   "device":"cpu","threads":torch.get_num_threads(),"dtype":str(torch.get_default_dtype())},
        "one_batch":one_batch_example(splits["train"]),
        "tensors_and_gradients":gradients_and_shapes(splits["train"]),
        "modes":mode_examples(),"gradient_states":gradient_states(),
        "notebook_dataset":notebook_dataset()
    }
    training,data=training_and_resume(splits)
    report["training"]=training
    report["runtime"]["compute_seconds"]=time.perf_counter()-started
    report=jsonable(report)
    np.savez(OUT/"data.npz",**data)
    (OUT/"results.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    report["figures"]=draw_figures(report,data)
    report["runtime"]["total_seconds"]=time.perf_counter()-started
    (OUT/"results.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"runtime":report["runtime"],"best_epoch":training["best_epoch"],
                      "best_validation":{k:v for k,v in training["best_validation"].items() if k not in ["logits","ids"]},
                      "test":{k:v for k,v in training["test"].items() if k not in ["logits","ids"]},
                      "figures":report["figures"]},ensure_ascii=False),flush=True)

if __name__=="__main__":main()
