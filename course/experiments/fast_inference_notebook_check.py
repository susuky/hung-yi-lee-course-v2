"""Check the relevant official HW3 cells with tiny causal models and CPU tensors."""
from pathlib import Path
from typing import Dict, Tuple
import json
import math
import torch
from torch.nn import functional as F

torch.set_num_threads(2)
ROOT = Path(__file__).resolve().parents[1]
notebook = json.loads((ROOT / 'sources/code/ml2026-hw3.ipynb').read_text(encoding='utf-8'))
original = ''.join(notebook['cells'][7]['source'])
assert original.count('            diff =\n') == 1
filled = original.replace('            diff =\n', '            diff = torch.clamp(p_i - q_full, min=0)\n')
corrected = filled.replace(
    '    t_probs = F.softmax(t_out.logits, dim=-1)',
    '    t_probs = F.softmax(t_out.logits / max(temperature, eps), dim=-1)'
)
corrected = corrected.replace(
    '        accept = torch.rand_like(ratio) < ratio',
    '        accept = (torch.rand_like(ratio) < ratio) if do_sample else (token.squeeze(-1) == torch.argmax(p_i, dim=-1))'
)
corrected = corrected.replace(
    '            if bool((denom <= eps).item()):',
    '            if not do_sample or bool((denom <= eps).item()):'
)
env_original = {'torch': torch, 'F': F}
env_corrected = {'torch': torch, 'F': F}
exec(compile(filled, 'official-ml2026-hw3-cell7', 'exec'), env_original)
exec(compile(corrected, 'corrected-ml2026-hw3-cell7', 'exec'), env_corrected)

class TinyOutput:
    def __init__(self, logits):
        self.logits = logits

class ConstantCausalModel:
    def __init__(self, probabilities):
        self.logits = torch.log(torch.tensor(probabilities, dtype=torch.float64))
    def __call__(self, input_ids, attention_mask=None, use_cache=False):
        return TinyOutput(self.logits.view(1, 1, -1).expand(1, input_ids.shape[1], -1))

prefix = torch.tensor([[0]])
mask = torch.ones_like(prefix)

def one_step(env, target_p, draft_p, do_sample, temperature=1.0, step_idx=0):
    ids, _, accepted = env['manual_speculative_step_causal'](
        ConstantCausalModel(target_p), ConstantCausalModel(draft_p),
        prefix, mask, gamma=1, do_sample=do_sample, temperature=temperature,
        step_idx=step_idx
    )
    return {'new_token_ids': ids[0, 1:].tolist(), 'accepted': accepted}

greedy = {
    'target': [0.4, 0.6], 'draft': [0.9, 0.1],
    'original': one_step(env_original, [0.4, 0.6], [0.9, 0.1], False),
    'corrected': one_step(env_corrected, [0.4, 0.6], [0.9, 0.1], False)
}
assert greedy['original']['new_token_ids'][0] == 0
assert greedy['corrected']['new_token_ids'][0] == 1

trials = 10000
temperature_runs = {}
for label, env in [('original', env_original), ('corrected', env_corrected)]:
    counts = [0, 0]
    for seed in range(trials):
        out = one_step(env, [0.8, 0.2], [0.5, 0.5], True, temperature=2.0, step_idx=seed)
        counts[out['new_token_ids'][0]] += 1
    temperature_runs[label] = {'counts': counts, 'probability': [n / trials for n in counts]}
assert abs(temperature_runs['original']['probability'][0] - 0.8) < 0.02
assert abs(temperature_runs['corrected']['probability'][0] - 2 / 3) < 0.02

attention_env = {'torch': torch, 'Dict': Dict, 'Tuple': Tuple}
for index in [17, 20]:
    exec(compile(''.join(notebook['cells'][index]['source']), f'official-cell{index}', 'exec'), attention_env)
attention_checks = []
torch.manual_seed(20261110)
for n in [17, 64, 1024]:
    q, k, v = [torch.randn(n, 64) for _ in range(3)]
    full, standard_stats = attention_env['standard_attention_with_io_count'](q, k, v)
    tiled, flash_stats = attention_env['flash_attention_with_io_count'](q, k, v)
    max_error = (full - tiled).abs().max().item()
    assert torch.allclose(full, tiled, atol=2e-5, rtol=2e-4)
    attention_checks.append({'n': n, 'max_absolute_error': max_error,
                              'standard': standard_stats, 'flash': flash_stats})
out = {
    'source': 'sources/code/ml2026-hw3.ipynb',
    'read_cells': '0–39, all source text; notebook output screenshots were not treated as local measurements',
    'greedy': greedy,
    'temperature': {'temperature': 2.0, 'target_unscaled': [0.8, 0.2],
                    'target_after_temperature': [2/3, 1/3], 'trials': trials, **temperature_runs},
    'attention_cpu_checks': attention_checks,
    'patches': [
        'Apply the target sampling temperature before the target softmax.',
        'Use target argmax equality for greedy acceptance.',
        'Use target argmax after a greedy rejection; keep residual sampling for do_sample=True.'
    ]
}
folder = ROOT / 'experiments/output/fast-inference-workshop'
folder.mkdir(parents=True, exist_ok=True)
(folder / 'notebook-check.json').write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
(folder / 'corrected-manual-cell.py').write_text(corrected, encoding='utf-8')
print(json.dumps(out, indent=2, ensure_ascii=False))
