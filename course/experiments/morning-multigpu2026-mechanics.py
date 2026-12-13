"""Small CPU calculations accompanying multi-gpu-training.
Run: .qa/torch-env/Scripts/python.exe experiments/morning-multigpu2026-mechanics.py
"""
from pathlib import Path
import ast
import copy
import json
import math
import torch
from torch.utils.checkpoint import checkpoint
from torch.nn.utils.rnn import pad_sequence

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "experiments/output/morning-multigpu2026"
DS = ROOT / "sources/code/morning-multigpu2026-deepspeed-0.19.9/runtime/zero"
COURSE = ROOT / "sources/code/morning-multigpu2026-deepspeed-boilerplate/deepspeed-boilerplate-main"
DTYPE = torch.float64

def source_object(path, name, namespace=None):
    """Execute the selected pure function/class from the saved source file."""
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    node = next(n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name)
    scope = {} if namespace is None else dict(namespace)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    return scope[name]

def memory_examples():
    n = 8_000_000_000
    largest = 500_000_000
    z2 = source_object(DS / "stage_1_and_2.py", "estimate_zero2_model_states_mem_needs")
    z3 = source_object(DS / "stage3.py", "estimate_zero3_model_states_mem_needs")
    ideal = []
    estimates = []
    for d in [1, 2, 4, 8, 16]:
        for stage in [0, 1, 2, 3]:
            weights = 2*n if stage < 3 else 2*n/d
            gradients = 2*n if stage < 2 else 2*n/d
            optimizer = 12*n if stage == 0 else 12*n/d
            ideal.append({
                "data_parallel_ranks": d, "stage": stage,
                "weight_bytes": int(weights), "gradient_bytes": int(gradients),
                "optimizer_bytes": int(optimizer),
                "total_bytes": int(weights+gradients+optimizer),
                "total_GB": (weights+gradients+optimizer)/1e9
            })
        for offload in [False, True]:
            cpu, gpu = z2(n, num_gpus_per_node=d, num_nodes=1, cpu_offload=offload)
            estimates.append({
                "stage": 2, "ranks": d, "optimizer_offload": offload,
                "parameter_offload": False, "zero_init": None,
                "cpu_bytes": cpu, "gpu_bytes": gpu,
                "cpu_GB": cpu/1e9, "gpu_GB": gpu/1e9,
                "gpu_GiB": gpu/2**30,
            })
        for offload, params in [(False, False), (True, False), (True, True)]:
            cpu, gpu, layer = z3(
                n, largest, num_gpus_per_node=d, num_nodes=1,
                cpu_offload=offload, cpu_offload_params=params,
                zero_init=True, additional_buffer_factor=1.5
            )
            estimates.append({
                "stage": 3, "ranks": d, "optimizer_offload": offload,
                "parameter_offload": params, "zero_init": True,
                "cpu_bytes": cpu, "gpu_bytes": gpu,
                "largest_layer_bytes": layer,
                "cpu_GB": cpu/1e9, "gpu_GB": gpu/1e9,
                "gpu_GiB": gpu/2**30,
            })
    buffer_effect = []
    for factor in [1.0, 1.5, 2.0]:
        cpu, gpu, _ = z3(n, largest, num_gpus_per_node=8,
                        cpu_offload=False, cpu_offload_params=False,
                        additional_buffer_factor=factor)
        buffer_effect.append({"factor": factor, "cpu_bytes": cpu, "gpu_bytes": gpu})
    zero_init_effect = []
    for flag in [True, False]:
        cpu, gpu, _ = z3(n, largest, num_gpus_per_node=8, num_nodes=1,
                        cpu_offload=False, cpu_offload_params=False,
                        zero_init=flag, additional_buffer_factor=1.5)
        zero_init_effect.append({"zero_init":flag,"ranks":8,
                                 "cpu_GB":cpu/1e9,"gpu_GB":gpu/1e9})
    doc_formula = [{"ranks": d, "latest_doc_stage2_GB": (4*n+16*n/d)/1e9,
                    "source_0199_stage2_GB": (2*n+int(18*n/d))/1e9} for d in [4,8]]
    return {
        "assumptions": {
            "total_parameters": n, "largest_layer_parameters": largest,
            "nodes": 1, "CPU_estimator_buffer_factor": 1.5,
            "ideal_bytes_per_parameter": {
                "fp16_weights": 2, "fp16_gradients": 2,
                "fp32_master": 4, "Adam_first_moment": 4, "Adam_second_moment": 4
            },
            "source_version": "DeepSpeed 0.19.9",
            "estimator_execution": "original pure functions selected by AST from the saved official source",
        },
        "ideal_model_states": ideal, "actual_source_estimates": estimates,
        "stage2_documentation_comparison": doc_formula,
        "buffer_factor_effect": buffer_effect,
        "zero_init_effect": zero_init_effect,
        "attention_scores": [
            {"batch":1, "heads":32, "sequence":s, "bytes_per_element":2,
             "bytes":32*s*s*2, "GiB":32*s*s*2/2**30}
            for s in [8192,16384]
        ],
        "serial_transfer_example": {"bytes":32_000_000_000, "bytes_per_second":25_000_000_000, "seconds":1.28},
    }

def tensor_parallel_example():
    x_value = torch.tensor([[1.,2.],[2.,-1.]], dtype=DTYPE)
    a_value = torch.tensor([[1.,0.,-1.,2.],[0.,1.,1.,-1.]], dtype=DTYPE)
    b_value = torch.tensor([[1.,0.],[0.,1.],[1.,1.],[-1.,2.]], dtype=DTYPE)
    bias = torch.tensor([0.5,-0.5], dtype=DTYPE)
    x = x_value.clone().requires_grad_()
    a = a_value.clone().requires_grad_()
    b = b_value.clone().requires_grad_()
    h = torch.relu(x @ a)
    whole = h @ b + bias
    (0.5*whole.square().sum()).backward()
    xs = [x_value.clone().requires_grad_() for _ in range(2)]
    aa = [part.clone().requires_grad_() for part in a_value.chunk(2,dim=1)]
    bb = [part.clone().requires_grad_() for part in b_value.chunk(2,dim=0)]
    hh = [torch.relu(xx @ ai) for xx,ai in zip(xs,aa)]
    partial = [hi @ bi for hi,bi in zip(hh,bb)]
    split = partial[0] + partial[1] + bias
    (0.5*split.square().sum()).backward()
    errors = {
        "output":(split-whole.detach()).abs().max().item(),
        "input_gradient":(xs[0].grad+xs[1].grad-x.grad).abs().max().item(),
        "A_gradient":(torch.cat([q.grad for q in aa],dim=1)-a.grad).abs().max().item(),
        "B_gradient":(torch.cat([q.grad for q in bb],dim=0)-b.grad).abs().max().item()
    }
    assert max(errors.values()) < 1e-12
    return {
        "X":x_value.tolist(),"A":a_value.tolist(),"B":b_value.tolist(),"bias":bias.tolist(),
        "hidden":h.detach().tolist(),"hidden_shards":[q.detach().tolist() for q in hh],
        "partial_outputs":[q.detach().tolist() for q in partial],
        "output":split.detach().tolist(),
        "wrong_bias_twice_output":(partial[0]+partial[1]+2*bias).detach().tolist(),
        "reference_X_gradient":x.grad.tolist(),
        "shard_X_gradient_contributions":[q.grad.tolist() for q in xs],
        "max_abs_errors":errors,
        "execution":"single-process exact tensor-sharding calculation; no TP performance measurement",
    }

class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.first = torch.nn.Linear(2,3,bias=False,dtype=DTYPE)
        self.second = torch.nn.Linear(3,1,bias=False,dtype=DTYPE)
        with torch.no_grad():
            self.first.weight.copy_(torch.tensor([[1.,2.],[-1.,.5],[.25,-.75]],dtype=DTYPE))
            self.second.weight.copy_(torch.tensor([[.5,1.,-2.]],dtype=DTYPE))
        self.entered = 0
        self.completed = 0
    def forward(self,x):
        self.entered += 1
        y = self.second(torch.relu(self.first(x)))
        self.completed += 1
        return y

def checkpoint_example():
    x = torch.tensor([[1.,2.],[-1.,3.],[2.,-2.],[.5,-.5]],dtype=DTYPE)
    target = torch.tensor([[1.],[0.],[-1.],[.25]],dtype=DTYPE)
    normal = Block()
    replay = copy.deepcopy(normal)
    loss1 = (normal(x)-target).square().mean()
    loss1.backward()
    loss2 = (checkpoint(replay,x,use_reentrant=False)-target).square().mean()
    loss2.backward()
    errors = [(p.grad-q.grad).abs().max().item() for p,q in zip(normal.parameters(),replay.parameters())]
    assert max(errors) < 1e-12
    return {
        "input":x.tolist(),"target":target.tolist(),
        "normal":{"loss":loss1.item(),"forward_entries":normal.entered,"forward_completions":normal.completed},
        "checkpoint":{"loss":loss2.item(),"forward_entries":replay.entered,"forward_completions":replay.completed},
        "parameter_gradient_max_abs_error":max(errors),
        "gradient_tensors":[p.grad.tolist() for p in normal.parameters()],
        "setting":"use_reentrant=False; default early stopping may end replay before the function returns",
    }

def padding_example():
    original = source_object(COURSE/"8b/train.py","CustomDataCollator",{"torch":torch})
    rows = [torch.tensor([5,7,2]),torch.tensor([8,2])]
    original_batch = [{"input_ids":row[None,:],"attention_mask":torch.ones_like(row)[None,:],
                       "labels":row[None,:]} for row in rows]
    try:
        original()(original_batch)
    except RuntimeError as error:
        original_result = {"status":"RuntimeError","message":str(error)}
    else:
        original_result = {"status":"succeeded"}
    pad_id = 2
    input_ids = pad_sequence(rows,batch_first=True,padding_value=pad_id)
    attention_mask = pad_sequence([torch.ones_like(r) for r in rows],batch_first=True,padding_value=0)
    labels = input_ids.clone()
    labels[attention_mask==0] = -100
    wrong = input_ids.clone()
    wrong[input_ids==pad_id] = -100
    logits = torch.zeros((2,3,10),dtype=DTYPE)
    shifted = labels[:,1:].contiguous()
    ce_sum = torch.nn.functional.cross_entropy(
        logits[:,:-1,:].reshape(-1,10),shifted.reshape(-1),reduction="sum",ignore_index=-100
    )
    valid = shifted.ne(-100).sum().item()
    return {
        "original_collator":original_result,
        "EOS_and_padding_id":pad_id,"input_ids":input_ids.tolist(),
        "attention_mask":attention_mask.tolist(),"correct_labels":labels.tolist(),
        "wrong_labels_masked_by_token_id":wrong.tolist(),
        "valid_causal_targets":valid,"wrong_valid_causal_targets":wrong[:,1:].ne(-100).sum().item(),
        "uniform_logits_vocabulary":10,"cross_entropy_sum":ce_sum.item(),
        "global_token_mean":ce_sum.item()/valid,"expected_log10":math.log(10),
    }

def pipeline_schedule(stages,microbatches):
    phase = microbatches+stages-1
    duration = 2*phase
    events = []
    for stage in range(stages):
        for micro in range(microbatches):
            events.append({"stage":stage,"microbatch":micro+1,"kind":"F","slot":stage+micro})
            events.append({"stage":stage,"microbatch":micro+1,"kind":"B",
                           "slot":phase+(stages-1-stage)+(microbatches-1-micro)})
    return {
        "stages":stages,"microbatches":microbatches,"slots":duration,"events":events,
        "useful_slots_per_stage":2*microbatches,
        "utilization":microbatches/(microbatches+stages-1),
        "bubble_fraction":(stages-1)/(microbatches+stages-1),
        "assumption":"GPipe fill-drain, equal F/B stage time, no communication time; schedule arithmetic",
    }

def quantization_example():
    weights=torch.tensor([-1.,-.3,.2,.9],dtype=DTYPE)
    scale=weights.abs().max()/127
    integers=(weights/scale).round().clamp(-127,127).to(torch.int8)
    restored=integers.to(DTYPE)*scale
    return {"weights":weights.tolist(),"scale":scale.item(),"integers":integers.tolist(),
            "restored":restored.tolist(),"errors":(restored-weights).tolist(),
            "max_abs_error":(restored-weights).abs().max().item(),
            "format":"symmetric per-tensor int8, range -127..127"}

def main():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    report = {
        "torch_version":torch.__version__,"device":"cpu","dtype":"float64",
        "memory":memory_examples(),"tensor_parallel":tensor_parallel_example(),
        "checkpoint":checkpoint_example(),"padding":padding_example(),
        "pipeline":[pipeline_schedule(p,m) for p,m in [(2,1),(2,4),(4,4),(4,16)]],
        "hybrid":{"data_parallel":2,"tensor_parallel":2,"pipeline_stages":4,
                  "world_size":16,"microbatch_per_data_replica":2,"accumulation_steps":8,
                  "effective_samples":32},
        "quantization":quantization_example()
    }
    path=OUT/"mechanics-results.json"
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({
        "saved":str(path.relative_to(ROOT)),
        "TP_errors":report["tensor_parallel"]["max_abs_errors"],
        "checkpoint":report["checkpoint"],
        "padding":{"valid_targets":report["padding"]["valid_causal_targets"],
                   "mean_loss":report["padding"]["global_token_mean"]},
        "stage2_doc_comparison":report["memory"]["stage2_documentation_comparison"]
    },ensure_ascii=False))

if __name__=="__main__":
    main()
