"""ML2021 HW14: reproducible small experiments on continual learning.
Run: .qa/torch-env/Scripts/python.exe experiments/continual_learning_workshop.py
Downloads are acquired separately. This program uses local MNIST IDX files.
"""
from pathlib import Path
import ast
import copy
import gzip
import io
import json
import math
import re
import struct
import time
from contextlib import redirect_stdout
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/continual-learning-workshop"
FIG = ROOT / "assets/experiments/continual-learning-workshop"
CHECKS = []
def check(name, condition, **details):
    item = {"name": name, "passed": bool(condition), **details}
    CHECKS.append(item)
    if not condition:
        raise AssertionError(item)
def plain(value):
    if isinstance(value, torch.Tensor): return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    raise TypeError(type(value).__name__)
def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=plain), encoding="utf-8")
def snapshot(model):
    return {n: p.detach().clone() for n, p in model.named_parameters()}
def zeros(model):
    return {n: torch.zeros_like(p) for n, p in model.named_parameters()}
def tensor_summary(values):
    flat = torch.cat([v.detach().flatten().double() for v in values.values()])
    return {"elements": flat.numel(), "min": flat.min().item(), "max": flat.max().item(),
            "mean": flat.mean().item(), "sum": flat.sum().item(),
            "negative_count": int((flat < 0).sum()), "positive_count": int((flat > 0).sum())}

def load_source():
    notebook = json.loads((ROOT / "sources/code/ml2021-hw14.ipynb").read_text(encoding="utf-8"))
    namespace = {"torch": torch, "nn": nn, "F": F, "np": np}
    cells = [4, 8, 12, 19, 23, 27, 31, 35, 39]
    for index in cells:
        tree = ast.parse("".join(notebook["cells"][index]["source"]))
        nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
        # Data/Pad depend on torchvision; they are not executed in the experiments.
        nodes = [n for n in nodes if n.name not in {"Data", "Pad"}]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), f"HW14-cell-{index}", "exec"), namespace)
    return notebook, namespace

def load_idx(filename):
    raw = gzip.decompress((ROOT / "sources/data/mnist" / filename).read_bytes())
    magic, count = struct.unpack(">II", raw[:8])
    if magic == 2051:
        rows, cols = struct.unpack(">II", raw[8:16])
        array = np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(count, rows, cols).copy()
    elif magic == 2049:
        array = np.frombuffer(raw, dtype=np.uint8, offset=8).copy()
    else:
        raise ValueError(magic)
    return torch.from_numpy(array)

def fixed_split(labels, train_per_class=100, valid_per_class=20, seed=2021):
    generator = torch.Generator().manual_seed(seed)
    train_ids, valid_ids = [], []
    for label in range(10):
        ids = (labels == label).nonzero().flatten()
        ids = ids[torch.randperm(len(ids), generator=generator)]
        train_ids.extend(ids[:train_per_class].tolist())
        valid_ids.extend(ids[train_per_class:train_per_class + valid_per_class].tolist())
    return torch.tensor(train_ids), torch.tensor(valid_ids)

def normalize_images(images):
    return (images.float().flatten(1) / 255.0 - 0.1307) / 0.3081

@torch.no_grad()
def evaluate(model, inputs, labels, batch_size=128):
    was_training = model.training
    model.eval()
    count, correct, ce_sum = 0, 0, 0.0
    try:
        for begin in range(0, len(inputs), batch_size):
            x, y = inputs[begin:begin+batch_size], labels[begin:begin+batch_size]
            logits = model(x)
            ce_sum += F.cross_entropy(logits, y, reduction="sum").item()
            correct += int((logits.argmax(1) == y).sum())
            count += len(y)
    finally:
        model.train(was_training)
    return {"count": count, "correct": correct, "accuracy": correct / count, "ce": ce_sum / count}

def empirical_fisher(model, inputs, labels):
    """Mean of per-example squared label-loss gradients; no parameter .grad writes."""
    result = zeros(model)
    names, parameters = zip(*model.named_parameters())
    was_training = model.training
    model.eval()
    try:
        for x, y in zip(inputs, labels):
            loss = F.cross_entropy(model(x[None]), y[None])
            gradients = torch.autograd.grad(loss, parameters)
            for name, gradient in zip(names, gradients):
                result[name].add_(gradient.detach().square() / len(inputs))
    finally:
        model.train(was_training)
    return result

def mas_per_example(model, inputs):
    result = zeros(model)
    names, parameters = zip(*model.named_parameters())
    was_training = model.training
    model.eval()
    try:
        for x in inputs:
            squared_norm = model(x[None]).square().sum()
            gradients = torch.autograd.grad(squared_norm, parameters)
            for name, gradient in zip(names, gradients):
                result[name].add_(gradient.detach().abs() / len(inputs))
    finally:
        model.train(was_training)
    return result

def scp_per_projection(model, inputs, directions):
    """Algorithm 1 diagonal: one mean response over the chosen calibration set."""
    result = zeros(model)
    names, parameters = zip(*model.named_parameters())
    was_training = model.training
    model.eval()
    try:
        response = model(inputs).mean(0)
        directions = directions.to(response)
        for i, direction in enumerate(directions):
            gradients = torch.autograd.grad(direction @ response, parameters,
                                            retain_graph=i < len(directions)-1)
            for name, gradient in zip(names, gradients):
                result[name].add_(gradient.detach().square() / len(directions))
    finally:
        model.train(was_training)
    return result

class EWCPerTask:
    """Keep a separate anchor and empirical-Fisher diagonal for each completed task."""
    def __init__(self):
        self.banks = []
    def penalty(self, model):
        total = next(model.parameters()).new_zeros(())
        for anchor, importance in self.banks:
            for name, parameter in model.named_parameters():
                total = total + (importance[name] * (parameter-anchor[name]).square()).sum()
        return total
    def consolidate(self, model, inputs, labels):
        importance = empirical_fisher(model, inputs, labels)
        self.banks.append((snapshot(model), importance))
        return tensor_summary(importance)

class SIAfterStep:
    """Use unregularized task gradients and record every actual optimizer step."""
    def __init__(self, model, epsilon=0.1):
        self.epsilon = epsilon
        self.anchor = snapshot(model)
        self.importance = zeros(model)
        self.path = zeros(model)
    def penalty(self, model):
        return sum((self.importance[n] * (p-self.anchor[n]).square()).sum()
                   for n, p in model.named_parameters())
    @torch.no_grad()
    def record(self, model, before, task_gradients):
        for (name, parameter), gradient in zip(model.named_parameters(), task_gradients):
            self.path[name].add_(-gradient.detach() * (parameter-before[name]))
    @torch.no_grad()
    def consolidate(self, model):
        raw_summary = tensor_summary(self.path)
        for name, parameter in model.named_parameters():
            displacement = parameter.detach()-self.anchor[name]
            # Explicit experiment choice: nonnegative quadratic penalty.
            self.importance[name].add_(self.path[name].clamp_min(0) /
                                       (displacement.square()+self.epsilon))
        self.anchor = snapshot(model)
        self.path = zeros(model)
        return {"path_before_clipping": raw_summary, "importance": tensor_summary(self.importance)}

def matrix_metrics(matrix):
    a = np.asarray(matrix, dtype=float)
    k = len(a)
    result = {"average_accuracy": float(a[-1, :k].mean()),
              "current_task_accuracy": float(a[-1, k-1])}
    if k > 1:
        result["bwt"] = float(np.mean([a[-1,j]-a[j,j] for j in range(k-1)]))
        result["forgetting"] = float(np.mean([a[j:k-1,j].max()-a[-1,j] for j in range(k-1)]))
    return result

def source_saved_histories(notebook):
    result = {}
    for name, index in [("baseline",21),("ewc",25),("mas",29),("si",33),("rwalk",37),("scp",41)]:
        texts = []
        for output in notebook["cells"][index].get("outputs", []):
            if "text" in output:
                texts.append("".join(output["text"]))
        values = []
        for block in re.findall(r"\[[\s\d.,+\-eE]+\]", "\n".join(texts)):
            try:
                candidate = ast.literal_eval(block)
                if len(candidate) == 50 and all(isinstance(v,(float,int)) for v in candidate):
                    values.append(candidate)
            except (ValueError, SyntaxError):
                pass
        if not values:
            raise ValueError(f"saved 50-value history missing: {name}")
        result[name] = {"cell_index": index, "average_accuracy_percent": values[-1],
                        "final_average_accuracy_percent": values[-1][-1]}
    return result


class AffineToy(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))
    def forward(self, x):
        return self.weight * x[:, :1] + x[:, 1:2]

def source_counterexamples(ns):
    results = {}
    pixel_input = torch.arange(784).reshape(1,28,28)
    permutation = torch.randperm(784, generator=torch.Generator().manual_seed(0))
    original = ns["_permutate_image_pixels"](pixel_input, permutation)
    restored = original.flatten()[torch.argsort(permutation)]
    check("source_permutation_returns_784_by_1", list(original.shape) == [784,1])
    check("permutation_is_invertible", torch.equal(restored, pixel_input.flatten()))
    results["permutation"] = {"source_shape": list(original.shape),
        "restored_shape": list(original.reshape(1,28,28).shape),
        "first_ten_indices": permutation[:10], "inverse_exact": True}

    model = ns["Model"]()
    layer_parameters = {n: sum(p.numel() for p in layer.parameters())
                        for n,layer in model.named_children() if isinstance(layer,nn.Linear)}
    parameter_count = sum(p.numel() for p in model.parameters())
    check("source_model_parameter_count", parameter_count == 1462538)
    check("source_model_logits_shape", list(model(torch.zeros(3,784,1)).shape) == [3,10])
    results["model"] = {"parameters": parameter_count, "layer_parameters": layer_parameters,
                       "float32_parameter_bytes": parameter_count*4}

    theta = torch.tensor([1.,3.], requires_grad=True)
    anchor = torch.tensor([0.,1.])
    omega = torch.tensor([2.,0.5])
    penalty = 4*(omega*(theta-anchor).square()).sum()
    gradient, = torch.autograd.grad(penalty,theta)
    check("quadratic_penalty_value", penalty.item() == 16)
    check("quadratic_penalty_gradient", torch.equal(gradient,torch.tensor([16.,8.])))
    results["quadratic"] = {"theta":theta,"anchor":anchor,"omega":omega,
        "lambda":4,"penalty":penalty.item(),"gradient":gradient}
    a = [[.9,.1,.1],[.95,.85,.1],[.65,.9,.8]]
    metrics = matrix_metrics(a)
    check("matrix_average", abs(metrics["average_accuracy"]-47/60)<1e-12)
    check("matrix_bwt", abs(metrics["bwt"]+.1)<1e-12)
    check("matrix_forgetting", abs(metrics["forgetting"]-.125)<1e-12)
    results["matrix_example"] = {"matrix":a,**metrics}

    binary = nn.Linear(1,2,bias=False)
    with torch.no_grad(): binary.weight.zero_()
    x, y = torch.ones(2,1), torch.tensor([0,1])
    loaders = {b: DataLoader(TensorDataset(x,y),batch_size=b,shuffle=False) for b in (1,2)}
    source_values = {str(b): ns["ewc"](binary,[loader],"cpu")._precision_matrices["weight"]
                     for b,loader in loaders.items()}
    reference = empirical_fisher(binary,x,y)["weight"]
    check("ewc_batch2_cancellation", torch.equal(source_values["2"],torch.zeros(2,1)))
    check("ewc_per_example_quarter", torch.equal(reference,torch.full((2,1),.25)))
    check("ewc_batch1_matches_per_example", torch.equal(source_values["1"],reference))
    x3, y3 = torch.tensor([[1.],[2.],[3.]]),torch.zeros(3,dtype=torch.long)
    unequal = ns["ewc"](binary,[DataLoader(TensorDataset(x3,y3),batch_size=2)],"cpu")._precision_matrices["weight"]
    per_example3 = empirical_fisher(binary,x3,y3)["weight"]
    check("ewc_unequal_batch_square_mean", torch.allclose(unequal,torch.full((2,1),45/32)))
    check("ewc_equal_sample_weight", torch.allclose(per_example3,torch.full((2,1),7/6)))
    results["ewc"] = {"cancel_pair_source_by_batch_size":source_values,
        "cancel_pair_per_example":reference,"three_examples_x":[1,2,3],
        "source_batch_sizes":[2,1],"source_batch_weighted":unequal,
        "reference_sample_weighted":per_example3}

    affine = AffineToy()
    ax = torch.tensor([[1.,1.],[1.,-1.]])
    ay = torch.tensor([99,-13])  # Deliberately meaningless: MAS importance never reads labels.
    ma = ns["mas"](affine,[DataLoader(TensorDataset(ax,ay),batch_size=2)],"cpu")
    mr = mas_per_example(affine,ax)
    check("mas_abs_after_batch_cancel", ma._precision_matrices["weight"].item()==0)
    check("mas_mean_per_example_abs", mr["weight"].item()==2)
    results["mas"] = {"per_example_signed_gradients":[2,-2],
        "source_abs_batch_mean":ma._precision_matrices["weight"],
        "reference_mean_abs":mr["weight"],"labels_unused":[99,-13]}

    original_sampler = ns["sample_spherical"]
    directions = torch.tensor([[1.,0.],[-1.,0.]])
    ns["sample_spherical"] = lambda npoints,ndim: directions.T.clone()
    try:
        sc = ns["scp"](binary,[DataLoader(TensorDataset(x,y),batch_size=2)],2,"cpu")
    finally:
        ns["sample_spherical"] = original_sampler
    sr = scp_per_projection(binary,x,directions)
    check("scp_opposite_projection_cancel", torch.equal(sc._precision_matrices["weight"],torch.zeros(2,1)))
    check("scp_squared_projection_survives", torch.equal(sr["weight"],torch.tensor([[1.],[0.]])))
    results["scp"] = {"directions":directions,
        "source_abs_gradient_of_mean":sc._precision_matrices["weight"],
        "algorithm1_mean_squared_gradient":sr["weight"],
        "source_backwards":1,"algorithm1_backwards":2}

    path_results = {}
    for name in ["si","rwalk"]:
        scalar = nn.Linear(1,1,bias=False)
        with torch.no_grad(): scalar.weight.zero_()
        source = ns[name](scalar,[None],0.1,"cpu")
        optimizer = torch.optim.SGD(scalar.parameters(),lr=.1)
        trace = []
        scalar.zero_grad()
        for step in range(2):
            source.update(scalar)  # Same order as source train() cell 10.
            optimizer.zero_grad()
            loss = .5*(scalar.weight-2).square().sum()
            loss.backward()
            gradient = scalar.weight.grad.item()
            optimizer.step()
            trace.append({"step":step+1,"weight":scalar.weight.item(),"gradient":gradient,
                          "stored_path":source.W["weight"].item()})
        check(name+"_source_records_first_only",abs(source.W["weight"].item()-.4)<1e-6)
        path_results[name] = trace
    scalar = nn.Linear(1,1,bias=False)
    with torch.no_grad(): scalar.weight.zero_()
    corrected = SIAfterStep(scalar,.1)
    optimizer = torch.optim.SGD(scalar.parameters(),lr=.1)
    corrected_trace = []
    for step in range(2):
        before=snapshot(scalar)
        optimizer.zero_grad()
        loss=.5*(scalar.weight-2).square().sum()
        gradients=torch.autograd.grad(loss,tuple(scalar.parameters()),retain_graph=True)
        loss.backward();optimizer.step()
        corrected.record(scalar,before,gradients)
        corrected_trace.append({"step":step+1,"weight":scalar.weight.item(),
                                "stored_path":corrected.path["weight"].item()})
    full_path=corrected.path["weight"].item()
    consolidation=corrected.consolidate(scalar)
    check("si_corrected_two_steps",abs(full_path-.724)<1e-6)
    check("si_denominator",abs(corrected.importance["weight"].item()-(.724/(.38**2+.1)))<1e-5)
    single=nn.Linear(1,1,bias=False)
    with torch.no_grad():single.weight.zero_()
    single_si=ns["si"](single,[None],.1,"cpu")
    single_si.update(single)
    (.5*(single.weight-2).square().sum()).backward()
    torch.optim.SGD(single.parameters(),lr=.1).step()
    one_batch_error=None
    try:ns["si"](single,[object()],.1,"cpu")
    except AttributeError as error:one_batch_error=str(error)
    check("si_source_one_batch_missing_buffer",one_batch_error is not None and "weight_W" in one_batch_error)
    results["si_timing"]={"source":path_results,"corrected":corrected_trace,
        "corrected_consolidation":consolidation,"source_path":.4,"corrected_path":full_path,
        "source_omega":.4/(.38**2+.1),"corrected_omega":corrected.importance["weight"],
        "one_batch_source_error":one_batch_error}

    loader1=DataLoader(TensorDataset(torch.tensor([[1.]]),torch.tensor([0])),batch_size=1)
    loader3=DataLoader(TensorDataset(torch.tensor([[3.]]),torch.tensor([0])),batch_size=1)
    def original_rwalk_fisher(loaders):
        obj=ns["rwalk"].__new__(ns["rwalk"])
        obj.model=binary;obj.params=dict(binary.named_parameters())
        obj.dataloaders=loaders;obj.device="cpu";obj.update_ewc_parameter=.4
        return obj._calculate_importance_ewc()["weight"]
    forward=original_rwalk_fisher([loader1,loader3])
    reverse=original_rwalk_fisher([loader3,loader1])
    check("rwalk_loader_order_forward",torch.allclose(forward,torch.full((2,1),.48)))
    check("rwalk_loader_order_reverse",torch.allclose(reverse,torch.full((2,1),.32)))
    results["rwalk_loader_decay"]={"forward_x":[1,3],"reverse_x":[3,1],
        "forward_fisher":forward,"reverse_fisher":reverse,"decay_per_loader":.6,
        "new_gradient_coefficient":.4,"total_batches":2}

    class ModeProbe(nn.Module):
        def __init__(self):
            super().__init__();self.fc=nn.Linear(1,2);self.observations=[]
        def forward(self,x):
            self.observations.append({"training":self.training,"grad_enabled":torch.is_grad_enabled()})
            return self.fc(x)
    probe=ModeProbe().train()
    ns["evaluate"](probe,loaders[2],"cpu")
    original_observations=probe.observations.copy()
    original_mode=probe.training
    probe.observations=[];probe.train()
    reference_eval=evaluate(probe,x,y,batch_size=2)
    check("source_evaluate_leaves_eval",original_mode is False)
    check("source_evaluate_tracks_grad",original_observations[0]["grad_enabled"] is True)
    check("reference_evaluate_restores_train",probe.training is True)
    check("reference_evaluate_disables_grad",probe.observations[0]["grad_enabled"] is False)
    results["evaluation_mode"]={"source_after_training_flag":original_mode,
        "source_forward":original_observations,"reference_forward":probe.observations,
        "reference_after_training_flag":probe.training,"source_test_batch_sizes":[8192,1808],
        "source_test_count":10000,"reference_count":reference_eval["count"]}
    return results


def run_small_training(ns):
    train_images=load_idx("train-images-idx3-ubyte.gz")
    train_labels=load_idx("train-labels-idx1-ubyte.gz").long()
    test_images=load_idx("t10k-images-idx3-ubyte.gz")
    test_labels=load_idx("t10k-labels-idx1-ubyte.gz").long()
    check("real_mnist_train_shape",list(train_images.shape)==[60000,28,28])
    check("real_mnist_test_shape",list(test_images.shape)==[10000,28,28])
    train_ids,valid_ids=fixed_split(train_labels,100,20,2021)
    test_ids,_=fixed_split(test_labels,50,0,2022)
    check("train_valid_disjoint",not set(train_ids.tolist()) & set(valid_ids.tolist()))
    check("training_labels_balanced",torch.equal(torch.bincount(train_labels[train_ids]),torch.full((10,),100)))
    check("validation_labels_balanced",torch.equal(torch.bincount(train_labels[valid_ids]),torch.full((10,),20)))
    check("test_labels_balanced",torch.equal(torch.bincount(test_labels[test_ids]),torch.full((10,),50)))
    train_x,train_y=normalize_images(train_images[train_ids]),train_labels[train_ids]
    valid_x,valid_y=normalize_images(train_images[valid_ids]),train_labels[valid_ids]
    test_x,test_y=normalize_images(test_images[test_ids]),test_labels[test_ids]
    rng=np.random.RandomState(0)
    permutations=[torch.arange(784)]+[torch.from_numpy(rng.permutation(784)) for _ in range(4)]
    for i,p in enumerate(permutations):
        check(f"task_{i+1}_permutation_bijection",torch.equal(p.sort().values,torch.arange(784)))
    calibration_local=torch.cat([torch.arange(c*100,c*100+10) for c in range(10)])
    check("calibration_subset_of_training",len(calibration_local)==100 and int(calibration_local.max())<1000)
    plan=[]
    for task in range(5):
        plan.append([torch.randperm(1000,generator=torch.Generator().manual_seed(10000+100*task+epoch))
                     for epoch in range(10)])
    split={"training_original_ids":train_ids,"validation_original_ids":valid_ids,
        "test_original_ids":test_ids,"calibration_local_ids":calibration_local,
        "permutations":permutations,"batch_order_seeds":[[10000+100*t+e for e in range(10)]for t in range(5)]}
    split_path=OUT/"split-permutations.json";save(split_path,split)
    torch.manual_seed(2021)
    initial=copy.deepcopy(ns["Model"]().state_dict())
    settings={"device":"cpu","threads":2,"tasks":5,"epochs_per_task":10,"batch_size":128,
        "learning_rate":1e-4,"optimizer":"Adam","reset_optimizer_each_task":True,
        "train":1000,"validation":200,"test":500,"calibration_per_task":100,
        "selection":"fixed final epoch; validation is logged, no early stopping",
        "lambda":{"baseline":0.0,"ewc_per_task":100.0,"si_after_step":1.0},
        "si_epsilon":0.1,"si_negative_path":"clip task contribution to zero",
        "ewc_penalty":"sum across per-task anchors; no 1/2, absorbed in lambda",
        "source_notebook_defaults":{"train":60000,"test":10000,"test_batch_size":8192,
                                    "epochs_per_task":10,"batch_size":128,"learning_rate":1e-4},
        "split_path":split_path.relative_to(ROOT).as_posix()}
    runs={};first_task_reference=None;last_si=None
    for method in ["baseline","ewc_per_task","si_after_step"]:
        started=time.perf_counter()
        model=ns["Model"]()
        model.load_state_dict(initial)
        regularizer=EWCPerTask() if method=="ewc_per_task" else SIAfterStep(model) if method=="si_after_step" else None
        history=[];matrix=[];consolidations=[];updates=0
        for task,p in enumerate(permutations):
            tx=train_x[:,p]
            optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
            for epoch in range(10):
                model.train()
                ce_sum,total_sum,count=0.0,0.0,0
                for ids in plan[task][epoch].split(128):
                    x,y=tx[ids],train_y[ids]
                    optimizer.zero_grad(set_to_none=True)
                    task_loss=F.cross_entropy(model(x),y)
                    penalty=regularizer.penalty(model) if regularizer else task_loss.new_zeros(())
                    before=snapshot(model) if method=="si_after_step" else None
                    task_gradients=torch.autograd.grad(task_loss,tuple(model.parameters()),retain_graph=True) if before else None
                    total=task_loss+settings["lambda"][method]*penalty
                    total.backward()
                    optimizer.step()
                    if before:
                        regularizer.record(model,before,task_gradients)
                    ce_sum+=task_loss.item()*len(y)
                    total_sum+=total.item()*len(y)
                    count+=len(y);updates+=1
                seen=[evaluate(model,valid_x[:,q],valid_y) for q in permutations[:task+1]]
                history.append({"task":task+1,"epoch":epoch+1,"updates":updates,
                    "training_count":count,"training_ce":ce_sum/count,"training_total":total_sum/count,
                    "validation_average":float(np.mean([e["accuracy"] for e in seen])),
                    "validation_by_task":seen})
                check(f"{method}_task{task+1}_epoch{epoch+1}_complete",count==1000 and all(e["count"]==200 for e in seen))
            row=[e["accuracy"] for e in seen]+[None]*(4-task)
            matrix.append(row)
            if task==0:
                if first_task_reference is None:first_task_reference=snapshot(model)
                else:
                    difference=max((p-first_task_reference[n]).abs().max().item() for n,p in model.named_parameters())
                    check(method+"_same_first_task_weights",difference==0,max_abs_difference=difference)
            if method=="ewc_per_task" and task<4:
                info=regularizer.consolidate(model,tx[calibration_local],train_y[calibration_local])
                check(f"ewc_task{task+1}_nonnegative",info["negative_count"]==0)
                consolidations.append({"task":task+1,**info})
            elif method=="si_after_step":
                info=regularizer.consolidate(model)
                check(f"si_task{task+1}_nonnegative",info["importance"]["negative_count"]==0)
                consolidations.append({"task":task+1,**info})
            print(json.dumps({"phase":"task_complete","method":method,"task":task+1,
                "updates":updates,"validation_row":row}),flush=True)
        test_results=[evaluate(model,test_x[:,p],test_y) for p in permutations]
        check(method+"_400_updates",updates==400)
        check(method+"_held_out_counts",all(e["count"]==500 for e in test_results))
        runs[method]={"history":history,"validation_matrix":matrix,"validation_metrics":matrix_metrics(matrix),
            "test_by_task":test_results,"test_average":float(np.mean([e["accuracy"]for e in test_results])),
            "updates":updates,"training_examples_seen":50000,
            "consolidations":consolidations,"elapsed_seconds":time.perf_counter()-started}
        if method=="si_after_step":last_si=(model,optimizer,regularizer)
    model,optimizer,regularizer=last_si
    checkpoint={"model":model.state_dict(),"optimizer":optimizer.state_dict(),
        "regularizer":copy.deepcopy(regularizer.__dict__),"torch_rng":torch.get_rng_state(),
        "completed_tasks":5,"next_batch":"fixed two-batch continuation used only for a reload check",
        "settings":settings,"split_path":settings["split_path"]}
    checkpoint_path=OUT/"si-checkpoint.pt";torch.save(checkpoint,checkpoint_path)
    restored=ns["Model"]()
    payload=torch.load(checkpoint_path,map_location="cpu",weights_only=True)
    restored.load_state_dict(payload["model"])
    restored_opt=torch.optim.Adam(restored.parameters(),lr=1e-4)
    restored_opt.load_state_dict(payload["optimizer"])
    restored_reg=SIAfterStep(restored)
    restored_reg.__dict__.update(copy.deepcopy(payload["regularizer"]))
    torch.set_rng_state(payload["torch_rng"])
    def continue_two(m,opt,reg):
        losses=[]
        for ids in [torch.arange(64),torch.arange(64,128)]:
            before=snapshot(m);opt.zero_grad(set_to_none=True);m.train()
            loss=F.cross_entropy(m(train_x[ids][:,permutations[-1]]),train_y[ids])
            grad=torch.autograd.grad(loss,tuple(m.parameters()),retain_graph=True)
            total=loss+reg.penalty(m);total.backward();opt.step();reg.record(m,before,grad)
            losses.append(total.item())
        return losses
    original_losses=continue_two(model,optimizer,regularizer)
    restored_losses=continue_two(restored,restored_opt,restored_reg)
    max_difference=max((p-dict(restored.named_parameters())[n]).abs().max().item() for n,p in model.named_parameters())
    path_difference=max((regularizer.path[n]-restored_reg.path[n]).abs().max().item() for n in regularizer.path)
    check("checkpoint_two_steps_model_equal",max_difference==0,max_abs_difference=max_difference)
    check("checkpoint_two_steps_path_equal",path_difference==0,max_abs_difference=path_difference)
    check("checkpoint_two_steps_loss_equal",original_losses==restored_losses)
    summary={"settings":settings,"data":{"original_train_count":60000,"original_test_count":10000,
        "train_class_counts":torch.bincount(train_labels),"test_class_counts":torch.bincount(test_labels),
        "train_valid_overlap":0,"calibration_used_test_labels":False},"runs":runs,
        "checkpoint":{"path":checkpoint_path.relative_to(ROOT).as_posix(),
            "reload":"weights_only=True","model_max_difference":max_difference,
            "si_path_max_difference":path_difference,"two_step_losses":original_losses,
            "counts_in_curriculum":False}}
    return summary

def make_plots(results):
    FIG.mkdir(parents=True,exist_ok=True)
    runs=results["small_training"]["runs"]
    titles={"baseline":"Sequential baseline","ewc_per_task":"EWC: per-example + task anchors","si_after_step":"SI: after-step task gradient"}
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),constrained_layout=True)
    for ax,(name,run) in zip(axes,runs.items()):
        matrix=np.array(run["validation_matrix"],dtype=float)*100
        ax.imshow(matrix,vmin=0,vmax=100,cmap="viridis")
        for i in range(5):
            for j in range(i+1):
                ax.text(j,i,f"{matrix[i,j]:.1f}",ha="center",va="center",color="white" if matrix[i,j]<55 else "black",fontsize=10)
        ax.set(xticks=range(5),xticklabels=range(1,6),yticks=range(5),yticklabels=range(1,6),
               xlabel="Evaluated task",ylabel="After training task",title=titles[name])
    fig.savefig(FIG/"validation-matrices.png",dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
    for name,run in runs.items():
        axes[0].plot(range(1,51),[h["validation_average"]*100 for h in run["history"]],label=titles[name])
        axes[1].plot(range(1,6),[x["accuracy"]*100 for x in run["test_by_task"]],"o-",label=titles[name])
    for boundary in [10.5,20.5,30.5,40.5]:axes[0].axvline(boundary,color=".8",linestyle=":")
    axes[0].set(xlabel="Epoch (10 per task)",ylabel="Seen-task validation accuracy (%)",ylim=(0,100))
    axes[1].set(xlabel="Task",ylabel="Final held-out test accuracy (%)",xticks=range(1,6),ylim=(0,100))
    axes[0].legend(fontsize=8);axes[1].legend(fontsize=8)
    fig.savefig(FIG/"training-and-retention.png",dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(10.5,4),constrained_layout=True)
    for ax,title,reference in zip(axes,["EWC: canceling labels","MAS: opposing sensitivities","SCP: opposite projections"],[.25,2,1]):
        ax.bar(["Source order","Reference order"],[0,reference],color=["#c96b49","#27867c"])
        ax.set(title=title,ylabel="Importance of one parameter",ylim=(0,reference*1.25))
        ax.text(0,reference*.04,"0",ha="center");ax.text(1,reference*1.03,f"{reference:g}",ha="center")
        ax.tick_params(axis="x",labelsize=9)
    fig.savefig(FIG/"importance-order.png",dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,4.5),constrained_layout=True)
    for name,row in results["source_saved_histories"].items():
        ax.plot(range(1,51),row["average_accuracy_percent"],label=name.upper())
    for boundary in [10.5,20.5,30.5,40.5]:ax.axvline(boundary,color=".8",linestyle=":")
    ax.set(xlabel="Saved epoch (10 per task)",ylabel="Saved seen-task average accuracy (%)",
           title="Original HW14 notebook outputs",ylim=(40,100))
    ax.legend(ncol=3,fontsize=9);fig.savefig(FIG/"source-saved-histories.png",dpi=170);plt.close(fig)
    return [(FIG/name).relative_to(ROOT).as_posix() for name in [
        "validation-matrices.png","training-and-retention.png","importance-order.png","source-saved-histories.png"]]

def main():
    started=time.perf_counter()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(2021);np.random.seed(2021)
    OUT.mkdir(parents=True,exist_ok=True)
    notebook,ns=load_source()
    results={"source_notebook":"sources/code/ml2021-hw14.ipynb",
        "source_cells":{"Model":8,"train":10,"evaluate":12,"baseline":19,"ewc":23,"mas":27,"si":31,"rwalk":35,"scp":39},
        "runtime":{"torch":torch.__version__,"numpy":np.__version__,"threads":2,"device":"cpu"},
        "counterexamples":source_counterexamples(ns),"source_saved_histories":source_saved_histories(notebook)}
    print(json.dumps({"phase":"counterexamples_complete","checks":len(CHECKS)}),flush=True)
    save(OUT/"counterexamples.json",results)
    results["small_training"]=run_small_training(ns)
    results["plots"]=make_plots(results)
    results["checks"]=CHECKS
    results["elapsed_seconds"]=time.perf_counter()-started
    save(OUT/"checks.json",results)
    print(json.dumps({"phase":"complete","checks":len(CHECKS),"passed":all(c["passed"]for c in CHECKS),
        "elapsed_seconds":results["elapsed_seconds"],"output":str(OUT/"checks.json"),
        "final_validation":{k:v["validation_metrics"]for k,v in results["small_training"]["runs"].items()},
        "final_test":{k:v["test_average"]for k,v in results["small_training"]["runs"].items()}}),flush=True)

if __name__=="__main__":
    main()
