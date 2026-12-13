"""BLEU-1 behavior of the supplied 2017 bleu_eval.py, plus explicit aggregation."""
from collections import Counter
import math
import numpy as np

def single_bleu1(candidate,reference):
    words=candidate.strip().split()
    ref=reference.strip().split()
    # The original Python 2 scorer divides by zero for an empty candidate.
    # The companion records that model failure as zero.
    if not words:return 0.0
    counts=Counter(w.lower() for w in words)
    ref_counts=Counter(w.lower() for w in ref)
    clipped=sum(min(n,ref_counts[w]) for w,n in counts.items())
    bp=1.0 if len(words)>len(ref) else math.exp(1-len(ref)/len(words))
    return clipped/len(words)*bp

def joint_bleu1(candidate,references):
    words=candidate.strip().split()
    if not words:return 0.0
    counts=Counter(w.lower() for w in words)
    ref_counts=[Counter(w.lower() for w in r.strip().split()) for r in references]
    clipped=sum(min(n,max(r[w] for r in ref_counts)) for w,n in counts.items())
    lengths=[len(r.strip().split()) for r in references]
    closest=min(enumerate(lengths),key=lambda x:(abs(x[1]-len(words)),x[0]))[1]
    bp=1.0 if len(words)>closest else math.exp(1-closest/len(words))
    return clipped/len(words)*bp

def evaluate(ids,predictions,references):
    per_video=[]
    for video,caption in zip(ids,predictions):
        scores=[single_bleu1(caption,r) for r in references[video]]
        per_video.append({"id":video,"caption":caption,"reference_count":len(scores),
                          "reference_scores":scores,"caption_average":float(np.mean(scores)),
                          "joint_multireference":joint_bleu1(caption,references[video])})
    return {"caption_average":float(np.mean([x["caption_average"] for x in per_video])),
            "joint_multireference":float(np.mean([x["joint_multireference"] for x in per_video])),
            "per_video":per_video,
            "aggregation":"First average the original single-reference BLEU-1 across references within a video; then give each video equal weight. The supplied CLI itself scores only one candidate/reference pair."}
