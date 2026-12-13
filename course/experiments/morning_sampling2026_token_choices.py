"""Small numeric examples for nucleus sampling, clamping and MaskGIT schedules."""
import json
import math
from pathlib import Path
import numpy as np

out = Path("experiments/output/morning-sampling2026")
out.mkdir(parents=True, exist_ok=True)
p = np.array([.55, .25, .15, .05])
cut = int(np.searchsorted(np.cumsum(p), .8, side="left") + 1)
nucleus = np.zeros(4)
nucleus[:cut] = p[:cut] / p[:cut].sum()
temp = p ** 2
temp /= temp.sum()
embeddings = np.array([[0.,0.],[2.,0.],[0.,2.]])
pred = np.array([1.2,.4])
distances = ((embeddings-pred)**2).sum(1)

# Arithmetic corresponding to the official JAX decoder's eight-iteration setup.
# The actual JAX model is not launched here.
total, unknown, iterations = 256, 256, 8
schedule = []
for step in range(iterations):
    ratio = (step+1)/iterations
    mask_ratio = float(np.clip(math.cos(math.pi/2*ratio), 1e-6, 1.0))
    raw_len = math.floor(total*mask_ratio)
    next_unknown = max(1, min(unknown-1, raw_len))
    schedule.append({"iteration":step+1, "unknown_before":unknown,
                     "ratio":ratio, "mask_ratio":mask_ratio, "raw_mask_len":raw_len,
                     "internal_unknown_after":next_unknown,
                     "returned_snapshot_unknown":0,
                     "choice_temperature_factor":1-ratio})
    unknown = next_unknown

# Fixed supplied Gumbel values expose the effect of the temperature multiplier.
probs = np.array([.6,.55,np.inf])
gumbels = np.array([-1.,1.,0.])
score_rows = []
for temperature in (.5, 0.0):
    scores = np.log(probs)+temperature*gumbels
    mask_index = int(np.argmin(scores))
    score_rows.append({"temperature":temperature,
                       "scores":[float(v) if math.isfinite(v) else "infinity" for v in scores],
                       "masked_position_one_based":mask_index+1})

result = {
    "nucleus":{"tokens":["A","B","C","D"],"original":p.tolist(),"top_p":.8,
               "retained_count":cut,"retained_mass":float(p[:cut].sum()),"renormalized":nucleus.tolist(),
               "temperature":.5,"temperature_probabilities":temp.tolist()},
    "embedding":{"tokens":["A","B","C"],"vectors":embeddings.tolist(),"prediction":pred.tolist(),
                 "squared_distances":distances.tolist(),"nearest":"ABC"[int(np.argmin(distances))]},
    "maskgit_schedule":{"initial_unknown":total,"iterations":iterations,"rows":schedule,
                        "reference":"google-research/maskgit/main/maskgit/libml/parallel_decode.py",
                        "returned_snapshot":"sampled_ids saved in final_seqs before the next remasking"},
    "maskgit_confidence":{"probabilities":[.6,.55,"infinity"],"supplied_gumbels":gumbels.tolist(),"rows":score_rows},
    "mask_predict":{"length":12,"iterations":3,"masked_before_each_prediction":[12,8,4],
                    "token_rule":"argmax; stored confidence of unmasked tokens remains unchanged"},
}
(out/"token-choices.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(result,ensure_ascii=False,indent=2))
