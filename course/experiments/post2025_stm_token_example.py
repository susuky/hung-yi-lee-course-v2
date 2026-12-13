# 四個答案位置的 STM 教學算例；機率由本例指定。
from pathlib import Path
import json
import math

probabilities = [0.8, 0.5, 0.1, 0.9]
threshold = 2.5
losses = [-math.log(p) for p in probabilities]
token_perplexities = [1 / p for p in probabilities]
keep = [ppl <= threshold for ppl in token_perplexities]
kept_count = sum(keep)
full_mean_loss = sum(losses) / len(losses)
masked_mean_loss = sum(loss for loss, selected in zip(losses, keep) if selected) / kept_count
# 獨立 softmax 輸出格中，對該格正解 logit 的直接梯度。
full_target_logit_gradient = [(p - 1) / len(losses) for p in probabilities]
masked_target_logit_gradient = [(p - 1) / kept_count if selected else 0 for p, selected in zip(probabilities, keep)]
result = dict(probabilities=probabilities, threshold=threshold, losses=losses,
              token_perplexities=token_perplexities, keep=keep, kept_count=kept_count,
              full_mean_loss=full_mean_loss, masked_mean_loss=masked_mean_loss,
              full_target_logit_gradient=full_target_logit_gradient,
              masked_target_logit_gradient=masked_target_logit_gradient)
dest = Path(__file__).resolve().parents[1] / "sources/notes/post2025-stm-token-example-results.json"
dest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
