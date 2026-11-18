"""Companion arithmetic for the 2025 speech-model survey sections."""
import json
import math
from pathlib import Path
import numpy as np

h = np.array([[1., 0.], [3., 2.], [0., 2.], [2., 4.]])
pooled = h.reshape(2, 2, 2).mean(axis=1)
projection = np.array([[1., 0., 1.], [0., 1., -1.]])
adapted = pooled @ projection
positive = [.6, .5, .8]
negative = [.5, .4, .6]
pairs = [(.24, .12), (.09, .125), (.04, .01), (.2, .1)]
result = {
    "example": "Invented teaching values; no pretrained SLM inference is performed.",
    "input": h.tolist(), "pooled": pooled.tolist(),
    "projection": projection.tolist(), "adapted": adapted.tolist(),
    "shapes": {"input": list(h.shape), "pooled": list(pooled.shape), "adapted": list(adapted.shape)},
    "large_shape_example": {"seconds": 10, "frames_per_second": 50, "input_positions": 500, "pool_factor": 5, "output_positions": 100, "encoder_width": 768, "lm_width": 4096},
    "vocabulary_example": {"new_ids": 1024, "embedding_width": 4096, "new_embedding_parameters": 1024*4096},
    "likelihood": {
        "positive_probabilities": positive, "negative_probabilities": negative,
        "positive_product": math.prod(positive), "negative_product": math.prod(negative),
        "positive_log_sum": sum(map(math.log, positive)), "negative_log_sum": sum(map(math.log, negative)),
        "log_difference": math.log(math.prod(positive)/math.prod(negative)),
        "pairs": [{"positive": a, "negative": b, "correct": a>b} for a,b in pairs],
        "correct": sum(a>b for a,b in pairs), "total": len(pairs),
        "accuracy": sum(a>b for a,b in pairs)/len(pairs)
    }
}
out = Path(__file__).resolve().parents[1]/"sources/notes/speech-survey2025-examples-results.json"
out.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
