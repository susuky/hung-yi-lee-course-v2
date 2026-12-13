from pathlib import Path
import shutil,json
root=Path(__file__).resolve().parents[1]
original=root/'sources/code/merging-spring2025'
published=root/'experiments/spring_lora_merging2025/modified-peft'
runtime=root/'.qa/merging-spring2025-peft-sce'
shutil.copytree(original/'src',runtime/'src',dirs_exist_ok=True)
u=(original/'src/peft/utils/merge_utils.py').read_text(encoding='utf-8')
u=u.replace('        torch.div(input=pruned_tensor, other=density)','        pruned_tensor = torch.div(input=pruned_tensor, other=density)')
helper=(root/'experiments/spring_lora_merging2025_sce.py').read_text(encoding='utf-8')
u+='\n\n# 2025 HW9 illustrated lesson: completed SCE, with original TA helpers above.\n'+helper
m=(original/'src/peft/tuners/lora/model.py').read_text(encoding='utf-8')
m=m.replace('from peft.utils.merge_utils import dare_linear, dare_ties, magnitude_prune, task_arithmetic, ties',
'from peft.utils.merge_utils import dare_linear, dare_ties, magnitude_prune, task_arithmetic, ties, sce')
m=m.replace('("linear", "ties", "dare_ties", "dare_linear", "magnitude_prune")','("linear", "ties", "dare_ties", "dare_linear", "magnitude_prune", "sce")')
m=m.replace('["linear", "ties", "dare_linear", "dare_ties", "magnitude_prune"]','["linear", "ties", "dare_linear", "dare_ties", "magnitude_prune", "sce"]')
m=m.replace('        # account weights for LoRA A and B layers.','        # SCE computes its own task coefficients. Preserve each source LoRA scale.\n        if combination_type == "sce":\n            weights = [1.0] * len(adapters)\n        # account weights for LoRA A and B layers.')
m=m.replace('            elif combination_type == "magnitude_prune":\n                lora_deltas[i] = magnitude_prune(task_tensors, valid_weights, density)',
'            elif combination_type == "magnitude_prune":\n                lora_deltas[i] = magnitude_prune(task_tensors, valid_weights, density)\n            elif combination_type == "sce":\n                scaled_factors = [tensor * scale for tensor, scale in zip(task_tensors, valid_weights)]\n                lora_deltas[i] = sce(scaled_factors, density, majority_sign_method)')
for relative,text in [('src/peft/utils/merge_utils.py',u),('src/peft/tuners/lora/model.py',m)]:
 for folder in [published,runtime]:
  p=folder/relative;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text,encoding='utf-8')
 compile(text,relative,'exec')
record={'source':'sources/code/merging-spring2025/ta-peft-20250521.zip','peft_version':'0.14.0',
 'published_files':['experiments/spring_lora_merging2025/modified-peft/src/peft/utils/merge_utils.py','experiments/spring_lora_merging2025/modified-peft/src/peft/tuners/lora/model.py'],
 'changes':['DARE assigns torch.div return','SCE helpers added','SCE imported in LoraModel','SCE allowed by rank check','SCE allowed by adapter dispatch','SCE uses unit external weights and sqrt(source scale) on A/B before its own coefficients','SCE dispatched in factor loop'],
 'definition':'SCE merges A/B factors separately after sqrt(alpha/r) scaling; new adapter scale=1. User weights are replaced by 1 for this SCE branch; SCE computes its own coefficients.'}
(root/'sources/notes/merging-spring2025-sce-patch-20261112.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(record,ensure_ascii=False))
