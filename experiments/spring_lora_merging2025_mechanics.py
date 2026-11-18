"""Small, executable readings of the 2025 HW9 TA PEFT package."""
from pathlib import Path
from itertools import product
from unittest.mock import patch
import json, sys, math, warnings
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sources/code/merging-spring2025/src"))
sys.path.append(str(ROOT / ".qa/morning-merging2026-env/Lib/site-packages"))
import torch
torch.set_num_threads(2)
from torch import nn
import peft
from peft import LoraConfig, get_peft_model
from peft.utils import merge_utils
import transformers

OUT = ROOT / "experiments/spring_lora_merging2025"
DTYPE = torch.float32

def serial(t):
    return t.detach().cpu().tolist() if isinstance(t, torch.Tensor) else t

class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.proj.weight.zero_()
    def forward(self, x):
        return self.proj(x)

def make_toy(science_sign=1.0):
    cfg = LoraConfig(r=1, lora_alpha=2, target_modules=["proj"], lora_dropout=0.0)
    model = get_peft_model(Toy(), cfg, adapter_name="GSM8K")
    model.add_adapter("ARC", cfg)
    layer = model.base_model.model.proj
    with torch.no_grad():
        layer.lora_A["GSM8K"].weight.copy_(torch.tensor([[1.0, 0.0]]))
        layer.lora_B["GSM8K"].weight.copy_(torch.tensor([[1.0], [0.0]]))
        layer.lora_A["ARC"].weight.copy_(torch.tensor([[0.0, science_sign]]))
        layer.lora_B["ARC"].weight.copy_(torch.tensor([[0.0], [science_sign]]))
    return model, layer

def factor_examples(weights=(0.5, 0.5)):
    model, layer = make_toy()
    source_deltas = [layer.get_delta_weight(a).clone() for a in ["GSM8K", "ARC"]]
    weighted_delta = sum(w * d for w, d in zip(weights, source_deltas))
    model.add_weighted_adapter(["GSM8K", "ARC"], list(weights), "merge", combination_type="linear")
    model.set_adapter("merge")
    merged = layer.get_delta_weight("merge").clone()
    x = torch.tensor([[1.0, 1.0]])
    before = serial(model(x))
    model.add_weighted_adapter(["GSM8K", "ARC"], [1.0, 0.0], "merge", combination_type="linear")
    stale = layer.get_delta_weight("merge").clone()
    model.set_adapter("GSM8K")
    model.delete_adapter("merge")
    model.add_weighted_adapter(["GSM8K", "ARC"], [1.0, 0.0], "merge", combination_type="linear")
    model.set_adapter("merge")
    refreshed = layer.get_delta_weight("merge").clone()
    opposite, opposite_layer = make_toy(science_sign=-1.0)
    opposite.add_weighted_adapter(["GSM8K", "ARC"], list(weights), "merge", combination_type="linear")
    opposite.set_adapter("merge")
    record = {
        "weights": list(weights), "source_scale": [2.0, 2.0],
        "source_delta": [serial(t) for t in source_deltas],
        "weighted_delta": serial(weighted_delta),
        "factor_merge_delta": serial(merged),
        "cross_terms": serial(merged - weighted_delta),
        "factor_merge_input": serial(x), "factor_merge_output": before,
        "same_name_changed_weights": [1.0, 0.0],
        "same_name_delta": serial(stale),
        "same_name_unchanged": torch.equal(merged, stale),
        "delete_recreate_delta": serial(refreshed),
        "delete_recreate_output": serial(model(x)),
        "new_adapter_scale": float(layer.scaling["merge"]),
        "gauge_flip_source_unchanged": torch.equal(source_deltas[1], opposite_layer.get_delta_weight("ARC")),
        "gauge_flip_merge_delta": serial(opposite_layer.get_delta_weight("merge")),
        "gauge_flip_merge_output": serial(opposite(x)),
    }
    assert record["same_name_unchanged"]
    assert record["gauge_flip_source_unchanged"]
    assert torch.allclose(refreshed, source_deltas[0], atol=1e-6, rtol=1e-6)
    return record

def fixed_random_pruning(tensor, density, rescale):
    mask = torch.bernoulli(torch.full_like(input=tensor, fill_value=density))
    pruned = tensor * mask
    return pruned / density if rescale else pruned

def dare_examples(density=0.5):
    tau = torch.tensor([1.0, 2.0, 7.0])
    rows = []
    for bits in product([0.0, 1.0], repeat=3):
        mask = torch.tensor(bits)
        with patch.object(torch, "bernoulli", return_value=mask):
            original = merge_utils.random_pruning(tau, density, rescale=True)
        with patch.object(torch, "bernoulli", return_value=mask):
            corrected = fixed_random_pruning(tau, density, rescale=True)
        probability = density ** sum(bits) * (1-density) ** (3-sum(bits))
        rows.append({"mask": list(bits), "probability": probability,
                     "ta_result": serial(original), "assigned_division_result": serial(corrected)})
    raw_mean = sum(row["probability"] * torch.tensor(row["ta_result"]) for row in rows)
    fixed_mean = sum(row["probability"] * torch.tensor(row["assigned_division_result"]) for row in rows)
    model, layer = make_toy()
    matrix_rows = []
    for bits in product([0.0, 1.0], repeat=4):
        a0, a1, b0, b1 = bits
        masks = [torch.tensor([[a0, 1.0]]), torch.tensor([[1.0, a1]]),
                 torch.tensor([[b0], [1.0]]), torch.tensor([[1.0], [b1]])]
        probability = density ** sum(bits) * (1-density) ** (4-sum(bits))
        def calculate(fix):
            with patch.object(torch, "bernoulli", side_effect=[m.clone() for m in masks]):
                if fix:
                    with patch.object(merge_utils, "random_pruning", fixed_random_pruning):
                        a,b = model.base_model._generalized_task_arithmetic_weighted_adapter(
                            "dare_linear", ["GSM8K","ARC"], [0.5,0.5], layer, density, "total")
                else:
                    a,b = model.base_model._generalized_task_arithmetic_weighted_adapter(
                        "dare_linear", ["GSM8K","ARC"], [0.5,0.5], layer, density, "total")
                return b @ a
        matrix_rows.append({"bits": list(bits), "probability": probability,
                            "ta_delta": serial(calculate(False)), "assigned_division_delta": serial(calculate(True))})
    matrix_mean = sum(r["probability"] * torch.tensor(r["ta_delta"]) for r in matrix_rows)
    fixed_matrix_mean = sum(r["probability"] * torch.tensor(r["assigned_division_delta"]) for r in matrix_rows)
    assert torch.allclose(raw_mean, tau*density)
    assert torch.allclose(fixed_mean, tau)
    assert torch.allclose(matrix_mean, torch.ones(2,2)*density**2)
    assert torch.allclose(fixed_matrix_mean, torch.ones(2,2))
    return {"density": density, "tensor": serial(tau), "rows": rows,
            "ta_mean": serial(raw_mean), "assigned_division_mean": serial(fixed_mean),
            "four_nonzero_factor_coordinates": matrix_rows,
            "ta_factor_product_mean": serial(matrix_mean),
            "assigned_division_factor_product_mean": serial(fixed_matrix_mean)}

def utility_examples():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        direction = merge_utils.ties([torch.tensor([4.0]),torch.tensor([-5.0])],
                                     torch.tensor([2.0,0.1]),1.0,"total")
        count_denominator = merge_utils.ties([torch.tensor([4.0]),torch.tensor([2.0])],
                                             torch.tensor([2.0,1.0]),1.0,"total")
        small = merge_utils.prune(torch.tensor([3.0,2.0,1.0]),0.2,"magnitude")
    return {"ties_raw_values":[4.0,-5.0],"ties_internal_weights":[2.0,0.1],
            "ties_raw_sign_sum":-1.0,"ties_direction_result":serial(direction),
            "ties_same_sign_values":[4.0,2.0],"ties_same_sign_internal_weights":[2.0,1.0],
            "ties_count_denominator":2,"ties_count_denominator_result":serial(count_denominator),
            "prune_three_elements_density":0.2,"prune_keep_count":int(3*0.2),"prune_result":serial(small)}

def notebook_examples():
    import ast
    notebook = json.loads((ROOT/"sources/notebooks/merging-spring2025-official.ipynb").read_text(encoding="utf-8"))
    cell20 = "".join(notebook["cells"][20]["source"])
    ns = {}
    exec(compile(cell20, "official-cell20", "exec"), ns)
    arc = json.loads((ROOT/"sources/datasets/merging-spring2025/ARC.json").read_text(encoding="utf-8"))
    gsm = json.loads((ROOT/"sources/datasets/merging-spring2025/GSM8K.json").read_text(encoding="utf-8"))
    null_row = next(r for r in arc if r["options"].get("D","missing") is None)
    prompt = ns["generate_prompt"]("ARC", None, null_row)
    cfg_ns = {"GenerationConfig":transformers.GenerationConfig}
    exec(compile("".join(notebook["cells"][34]["source"]), "official-cell34","exec"), cfg_ns)
    fake = "[INST] prompt [/INST] A generated sentence. </s> trailing"
    response = fake.split("[/INST]")[-1].split("</s>")[0].strip()
    weight_cases = []
    for wm,ws in [(1.0,0.4),(0.0,1.0),(1.0,0.0)]:
        weight_cases.append({"math":wm,"science":ws,"official_weights":[wm,ws] if wm and ws else None})
    return {"dataset_counts":{"ARC":len(arc),"GSM8K":len(gsm)},
            "distinct_ids":len(set(r["id"] for r in arc+gsm)),
            "id_endpoints":{"ARC":[arc[0]["id"],arc[-1]["id"]],"GSM8K":[gsm[0]["id"],gsm[-1]["id"]]},
            "null_option_id":null_row["id"],"null_option_prompt":prompt,
            "no_repeat_dict":cfg_ns["hyperparameters"]["no_repeat_ngram_size"],
            "no_repeat_generation_config":cfg_ns["generation_config"].no_repeat_ngram_size,
            "generation_fields":{k:getattr(cfg_ns["generation_config"],k) for k in ["do_sample","temperature","num_beams","top_p","max_new_tokens","pad_token_id"]},
            "official_weight_truthiness":weight_cases,
            "synthetic_decoded_input":fake,"original_response_expression":response}

def adapter_shapes():
    from safetensors.torch import load_file
    report = {}
    for task in ["GSM8K","ARC"]:
        tensors = load_file(ROOT/"sources/models/merging-spring2025"/task/"adapter_model.safetensors")
        shapes = {}
        dtypes = {}
        for tensor in tensors.values():
            key = "x".join(str(x) for x in tensor.shape)
            shapes[key] = shapes.get(key,0)+1
            dtypes[str(tensor.dtype)] = dtypes.get(str(tensor.dtype),0)+1
        report[task] = {"tensors":len(tensors),"parameters":sum(t.numel() for t in tensors.values()),
                        "shapes":shapes,"dtypes":dtypes,"first_name":next(iter(tensors))}
    return report

def run(output_dir=None):
    target = Path(output_dir) if output_dir else OUT
    target.mkdir(parents=True,exist_ok=True)
    result = {"runtime":{"torch":torch.__version__,"transformers":transformers.__version__,
                         "peft":peft.__version__,"peft_path":str(Path(peft.__file__).relative_to(ROOT)),
                         "dtype":"float32","threads":2},
              "factor":factor_examples(),"official_weights_factor":factor_examples((1.0,0.4)),
              "dare":dare_examples(),"utility":utility_examples(),
              "notebook":notebook_examples(),"official_adapter_shapes":adapter_shapes()}
    (target/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"path":str(target/"results.json"),"factor":result["factor"],
                      "dare_means":[result["dare"]["ta_mean"],result["dare"]["assigned_division_mean"]],
                      "utility":result["utility"],"adapter_shapes":result["official_adapter_shapes"]},ensure_ascii=False))
    return result

if __name__ == "__main__":
    run()
