"""可跟跑的 GPT-4o 課堂例子：混合序列、評分與同步時間軸。

所有小型數值都是本講義指定的例子。研究結果與本機小模型分開保存。
"""
from pathlib import Path
import json
import math
import numpy as np

def default_config():
    return {
        "speech_hours": 1_000_000,
        "text_tokens_per_minute": 100,
        "text_pretrain_tokens": 15_000_000_000_000,
        "sample_rate": 16_000,
        "unit_rate": 50,
        "words": ["今天", "放假", "我們", "去", "散步"],
        "word_units": [[11, 12], [23, 24, 25], [31, 32], [41], [51, 52]],
        "ast_modalities": ["speech", "speech", "text", "text", "speech"],
        "cra_target_probs": [
            [[.8, .7], [.3, .5], [.2, .2]],
            [[.3, .3], [.8, .6], [.4, .3]],
            [[.5, .4], [.7, .6], [.6, .5]],
        ],
        "renorm_full_probs": [
            [[.30, .10, .40, .20], [.10, .30, .10, .50]],
            [[.40, .40, .10, .10], [.40, .40, .10, .10]],
        ],
        "renorm_targets": [0, 1],
        "aligned_a": [2, 2, 2, 0, 0, 4, 4, 0],
        "aligned_b": [0, 0, 5, 5, 0, 0, 3, 3],
        "edge_units": [2, 2, 2, 4, 4, 1, 1, 1],
        "edge_true_probs": [.8, .95, .95, .5, .95, .25, .95, .95],
        "duration_predictions": [2.5, 2.2, 4.0],
        "duration_delay": 1,
        "timeline_tick_ms": 100,
        "timeline_ticks": 40,
        "timeline_a_intervals": [[0, 12], [15, 23]],
        "timeline_b_intervals": [[8, 10], [27, 36]],
        "ipu_silence_threshold_ms": 200,
        "toy_seed": 19,
        "toy_train_steps": 80,
        "toy_learning_rate": .006,
    }

def run_lengths(units):
    starts, values, durations = [], [], []
    for i, u in enumerate(units):
        if i == 0 or u != units[i-1]:
            starts.append(i)
            values.append(int(u))
            durations.append(1)
        else:
            durations[-1] += 1
    return {"starts": starts, "units": values, "durations": durations}

def expand_runs(runs):
    return [u for u, n in zip(runs["units"], runs["durations"]) for _ in range(n)]

def mixed_formats(config):
    words = config["words"]
    groups = config["word_units"]
    modalities = config["ast_modalities"]
    units = [f"S{x}" for group in groups for x in group]
    text = ["<T>", *words, "<EOS>"]
    speech = ["<U>", *units, "<EOU>"]
    ast, trace = [], []
    previous = None
    for i, (word, group, modality) in enumerate(zip(words, groups, modalities)):
        if modality != previous:
            marker = "<U>" if previous is None and modality == "speech" else (
                "<T>" if previous is None else (
                    "<T2U>" if modality == "speech" else "<U2T>"
                )
            )
            ast.append(marker)
        part = [f"S{x}" for x in group] if modality == "speech" else [word]
        ast.extend(part)
        trace.append({"word_index": i, "word": word, "modality": modality, "tokens": part})
        previous = modality
    ast.append("<EOU>" if previous == "speech" else "<EOS>")
    return {"text": text, "speech": speech, "cst_speech_text": speech+text,
            "cst_text_speech": text+speech, "ast": ast, "ast_trace": trace,
            "semantic_word_counts": {"text": len(words), "speech": len(words),
                                     "cst": 2*len(words), "ast": len(words)}}

def continuation_scores(config):
    probs = np.asarray(config["cra_target_probs"], dtype=float)
    scores = probs.prod(axis=-1)
    choices = scores.argmax(axis=1)
    correct = choices == np.arange(len(scores))
    full = np.asarray(config["renorm_full_probs"], dtype=float)
    desired = full[:, :, :2]
    mass = desired.sum(axis=-1)
    conditional = desired / mass[:, :, None]
    targets = np.asarray(config["renorm_targets"])
    raw_targets = full[:, np.arange(len(targets)), targets]
    renorm_targets = conditional[:, np.arange(len(targets)), targets]
    return {
        "target_step_probabilities": probs.tolist(),
        "sequence_probabilities": scores.tolist(), "selected_prompt": choices.tolist(),
        "correct": correct.tolist(), "cra": float(correct.mean()),
        "full_probs": full.tolist(), "desired_modality_mass": mass.tolist(),
        "renormalized_speech_probs": conditional.tolist(),
        "raw_target_probs": raw_targets.tolist(),
        "conditional_target_probs": renorm_targets.tolist(),
        "raw_sequence_scores": raw_targets.prod(axis=1).tolist(),
        "conditional_sequence_scores": renorm_targets.prod(axis=1).tolist(),
        "raw_winner": int(raw_targets.prod(axis=1).argmax()),
        "conditional_winner": int(renorm_targets.prod(axis=1).argmax()),
    }

def repetition_example(config):
    prompt = config["words"]
    candidates = [prompt[:], ["晚風", "很", "舒服", "想", "吃飯"]]
    external_probabilities = [[.8]*len(candidates[0]), [.25]*len(candidates[1])]
    prompt_bigrams = set(zip(prompt, prompt[1:]))
    rows = []
    for label, words, probabilities in zip(["重念前綴", "接續新內容"], candidates, external_probabilities):
        bigrams = list(zip(words, words[1:]))
        repeated = sum(bg in prompt_bigrams for bg in bigrams)
        rows.append({"label": label, "words": words, "external_true_token_probs": probabilities,
                     "external_ppl": math.exp(-sum(math.log(p) for p in probabilities)/len(probabilities)),
                     "repeated_prompt_bigram_count": repeated,
                     "continuation_bigram_count": len(bigrams),
                     "repeated_prompt_bigram_ratio": repeated/len(bigrams)})
    return {"prompt": prompt, "candidates": rows}

def aligned_streams(config):
    a, b = config["aligned_a"], config["aligned_b"]
    ra, rb = run_lengths(a), run_lengths(b)
    return {"a": a, "b": b, "a_runs": ra, "b_runs": rb,
            "reconstructed_a": expand_runs(ra), "reconstructed_b": expand_runs(rb),
            "same_time_indices": list(range(len(a))),
            "tick_ms": 1000/config["unit_rate"]}

def edge_duration(config):
    units = config["edge_units"]
    runs = run_lengths(units)
    probabilities = np.asarray(config["edge_true_probs"], float)
    nll = -np.log(probabilities)
    edge_indices = np.asarray(runs["starts"])
    prediction_indices = edge_indices + config["duration_delay"]
    valid = prediction_indices < len(units)
    duration_predictions = np.asarray(config["duration_predictions"], float)[valid]
    duration_targets = np.asarray(runs["durations"], float)[valid]
    errors = np.abs(duration_predictions-duration_targets)
    edge_loss = float(nll[edge_indices].mean())
    duration_loss = float(errors.mean())
    # Autograd is run in the paired torch module; these are exact analytic
    # derivatives with respect to the true-token logit in independent rows.
    direct_true_logit_grad = np.zeros(len(units))
    direct_true_logit_grad[edge_indices] = (probabilities[edge_indices]-1)/len(edge_indices)
    return {
        "units": units, "runs": runs, "true_token_probabilities": probabilities.tolist(),
        "nll_each_position": nll.tolist(), "all_position_ce": float(nll.mean()),
        "edge_ce": edge_loss, "duration_delay": config["duration_delay"],
        "duration_prediction_indices": prediction_indices[valid].tolist(),
        "duration_targets": duration_targets.tolist(),
        "duration_predictions": duration_predictions.tolist(),
        "duration_absolute_errors": errors.tolist(), "duration_l1": duration_loss,
        "combined_equal_weight_loss": edge_loss+duration_loss,
        "direct_true_logit_grad": direct_true_logit_grad.tolist(),
        "per_channel_example": {
            "a_edge_losses": [1., 2.], "b_edge_losses": [1., 1., 1., 1.],
            "mean_of_channel_means": ((1+2)/2 + (1+1+1+1)/4)/2,
            "pooled_edge_mean": (1+2+1+1+1+1)/6,
        },
    }

def active_mask(intervals, length):
    result = np.zeros(length, dtype=bool)
    for start, end in intervals:
        result[start:end] = True
    return result

def ipu_intervals(mask, threshold_ticks):
    runs = run_lengths(mask.astype(int).tolist())
    voiced = [(s, s+n) for s, u, n in zip(runs["starts"], runs["units"], runs["durations"]) if u]
    merged = []
    for start, end in voiced:
        if merged and start-merged[-1][1] <= threshold_ticks:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return merged

def timeline(config):
    length = config["timeline_ticks"]
    tick = config["timeline_tick_ms"]/1000
    ia, ib = config["timeline_a_intervals"], config["timeline_b_intervals"]
    a, b = active_mask(ia, length), active_mask(ib, length)
    threshold = config["ipu_silence_threshold_ms"]/config["timeline_tick_ms"]
    return {
        "tick_seconds": tick, "total_seconds": length*tick,
        "a_mask": a.astype(int).tolist(), "b_mask": b.astype(int).tolist(),
        "a_intervals": ia, "b_intervals": ib,
        "a_ipus": ipu_intervals(a, threshold), "b_ipus": ipu_intervals(b, threshold),
        "a_voice_seconds": float(a.sum()*tick), "b_voice_seconds": float(b.sum()*tick),
        "overlap_seconds": float((a & b).sum()*tick),
        "both_silent_seconds": float((~a & ~b).sum()*tick),
        "either_voiced_seconds": float((a | b).sum()*tick),
        "a_same_speaker_pause_seconds": (ia[1][0]-ia[0][1])*tick,
        "selected_backchannel_fto_seconds": (ib[0][0]-ia[0][1])*tick,
        "selected_reply_fto_seconds": (ib[1][0]-ia[1][1])*tick,
        "interpretation": "第一個B片段由本例標作附和；FTO只計明列的兩組A→B配對。",
    }

def calculate(config=None):
    c = default_config() if config is None else dict(config)
    text_tokens = c["speech_hours"]*60*c["text_tokens_per_minute"]
    return {
        "config": c,
        "budget": {"estimated_text_tokens": text_tokens,
                   "text_pretraining_ratio": c["text_pretrain_tokens"]/text_tokens,
                   "samples_per_minute": c["sample_rate"]*60,
                   "units_per_minute": c["unit_rate"]*60,
                   "waveform_samples_per_unit": c["sample_rate"]/c["unit_rate"]},
        "formats": mixed_formats(c), "continuation": continuation_scores(c),
        "repetition": repetition_example(c), "alignment": aligned_streams(c),
        "edge_duration": edge_duration(c), "timeline": timeline(c),
    }

def save_result(result, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")

if __name__ == "__main__":
    result = calculate()
    destination = Path(__file__).with_suffix("")/"results.json"
    save_result(result, destination)
    print(json.dumps(result, ensure_ascii=False, indent=2))
