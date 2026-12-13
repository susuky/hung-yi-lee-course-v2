"""Run the completed SCE branch through the TA PEFT model, save, reload, generate."""
from pathlib import Path
import sys,json,math
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/".qa/merging-spring2025-peft-sce/src"))
sys.path.append(str(ROOT/".qa/morning-merging2026-env/Lib/site-packages"))
import torch
torch.set_num_threads(2)
from transformers import LlamaConfig,LlamaForCausalLM,AutoModelForCausalLM
from peft import LoraConfig,get_peft_model,PeftModel
from peft.utils.merge_utils import sce_details
import peft

def values(d):
    return {k:v.detach().cpu().tolist() for k,v in d.items()}

def run(output_dir=None,density=0.5):
    target=Path(output_dir).resolve() if output_dir else ROOT/"experiments/spring_lora_merging2025/sce"
    target.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(2025)
    base=LlamaForCausalLM(LlamaConfig(vocab_size=32,hidden_size=16,intermediate_size=32,
         num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=4,max_position_embeddings=128,
         bos_token_id=1,eos_token_id=2,pad_token_id=0))
    base.eval()
    base_parameters=sum(p.numel() for p in base.parameters())
    base.save_pretrained(target/"base")
    base.name_or_path=str(target/"base")
    cfg=LoraConfig(r=2,lora_alpha=4,target_modules=["q_proj","k_proj","v_proj"],lora_dropout=0.0,task_type="CAUSAL_LM")
    model=get_peft_model(base,cfg,adapter_name="GSM8K")
    model.add_adapter("ARC",cfg)
    with torch.no_grad():
        for name,p in model.named_parameters():
            if "lora_" in name:
                p.uniform_(-0.05,0.05)
    model.eval()
    layer=model.base_model.model.model.layers[0].self_attn.q_proj
    source_a=[layer.lora_A[name].weight.detach().clone() for name in ["GSM8K","ARC"]]
    source_b=[layer.lora_B[name].weight.detach().clone() for name in ["GSM8K","ARC"]]
    detail_a=sce_details([t*math.sqrt(2.0) for t in source_a],density)
    detail_b=sce_details([t*math.sqrt(2.0) for t in source_b],density)
    # This branch computes SCE coefficients internally, including source alpha/r.
    model.add_weighted_adapter(["GSM8K","ARC"],None,"merge",combination_type="sce",density=density)
    model.set_adapter("merge")
    expected=detail_b["result"] @ detail_a["result"]
    actual=layer.get_delta_weight("merge")
    assert torch.allclose(actual,expected,atol=1e-7,rtol=1e-6)
    inp=torch.tensor([[1,3,4,5]])
    with torch.no_grad():
        before=model(inp).logits
        generated=model.generate(inp,max_new_tokens=5,do_sample=False,pad_token_id=0)
    model.save_pretrained(target/"adapter",selected_adapters=["merge"])
    reloaded=PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(target/"base"),
             target/"adapter/merge",adapter_name="merge")
    reloaded.eval()
    with torch.no_grad():
        after=reloaded(inp).logits
        regenerated=reloaded.generate(inp,max_new_tokens=5,do_sample=False,pad_token_id=0)
    difference=float((before-after).abs().max())
    assert torch.equal(generated,regenerated)
    assert torch.allclose(before,after,atol=1e-7,rtol=1e-6)
    toy=[torch.tensor([4.0,2.0,-3.0,0.0]),torch.tensor([-5.0,1.0,-1.0,0.0])]
    result={
     "runtime":{"peft":peft.__version__,"peft_path":str(Path(peft.__file__).relative_to(ROOT)),"torch":torch.__version__},
     "scope":"seeded random tiny Llama and LoRA factors; no GSM8K/ARC accuracy evaluation",
     "config":{"hidden_size":16,"intermediate_size":32,"layers":2,"attention_heads":4,"kv_heads":4,
               "vocab_size":32,"r":2,"lora_alpha":4,"source_scale":2.0,"new_scale":float(layer.scaling["merge"]),
               "density":density,"input":inp.tolist(),"max_new_tokens":5},
     "base_parameters":base_parameters,"one_adapter_parameters":2*3*(2*16+16*2),
     "loaded_adapter_count":len(model.peft_config),
     "all_loaded_parameters":sum(p.numel() for p in model.parameters()),
     "q_proj_A":values(detail_a),"q_proj_B":values(detail_b),
     "q_proj_delta_max_error":float((actual-expected).detach().abs().max()),
     "logits_shape":list(before.shape),"reload_max_abs_difference":difference,
     "generated_tokens":generated.tolist(),"reloaded_tokens":regenerated.tolist(),
     "vector_density_half":values(sce_details(toy,0.5)),
     "vector_density_one":values(sce_details(toy,1.0)),
     "all_zero":values(sce_details([torch.zeros(4),torch.zeros(4)],0.5)),
     "saved_base":str((target/"base").relative_to(ROOT)),
     "saved_adapter":str((target/"adapter/merge").relative_to(ROOT))}
    (target/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k not in ["q_proj_A","q_proj_B","all_zero"]},ensure_ascii=False))
    return result
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--density",type=float,default=0.5)
    parser.add_argument("--output",default=None)
    args=parser.parse_args()
    run(args.output,args.density)
