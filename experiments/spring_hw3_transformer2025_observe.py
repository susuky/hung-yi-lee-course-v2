"""Observation helpers for spring 2025 HW3; Gemma 2 and Transformers 4.47.0."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
PINNED = ROOT / ".qa/spring-hw3-transformer2025-packages"
if PINNED.exists():
    sys.path.insert(0, str(PINNED))
import torch
from transformers import HybridCache

def token_rows(tokenizer, text, add_special_tokens=True):
    ids = tokenizer.encode(text, add_special_tokens=add_special_tokens)
    tokens = tokenizer.convert_ids_to_tokens(ids)
    return [{"position": i, "id": t, "token": s,
             "decoded": tokenizer.decode([t])}
            for i, (t, s) in enumerate(zip(ids, tokens))]

def chat_ids(tokenizer, messages, device):
    """The template itself supplies special tokens."""
    return tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_tensors="pt").to(device)

@torch.no_grad()
def reply_from_ids(model, tokenizer, ids, max_new_tokens=384, **generation):
    model.eval()
    options = dict(max_new_tokens=max_new_tokens, do_sample=False)
    options.update(generation)
    full = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                          **options)
    new = full[0, ids.shape[1]:]
    return {"new_ids": new.tolist(),
            "text": tokenizer.decode(new, skip_special_tokens=True)}

@torch.no_grad()
def next_token_rows(model, tokenizer, ids, top_k=10):
    model.eval()
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                   use_cache=False).logits[0, -1].float()
    probabilities, indices = logits.softmax(-1).topk(top_k)
    return [{"id": int(i), "token": tokenizer.decode([int(i)]),
             "probability": float(p)}
            for i, p in zip(indices, probabilities)]

@torch.no_grad()
def coherence_score(question, answer, scoring_model, scoring_tokenizer):
    """Return the raw MS MARCO query/passage relevance logit used by HW3."""
    batch = scoring_tokenizer([question], [answer], padding=True,
                              truncation=True, return_tensors="pt")
    batch = batch.to(next(scoring_model.parameters()).device)
    scoring_model.eval()
    return float(scoring_model(**batch).logits.squeeze())

def pool_states(hidden, attention_mask):
    h = hidden.float()
    weights = attention_mask.unsqueeze(-1).to(h.dtype)
    return {"all_positions": h.mean(dim=1),
            "valid_positions": (h * weights).sum(dim=1) / weights.sum(dim=1)}

@torch.no_grad()
def sentence_vectors(model, tokenizer, sentences):
    model.eval()
    batch = tokenizer(sentences, padding=True, truncation=True,
                      return_tensors="pt").to(next(model.parameters()).device)
    output = model(**batch, output_hidden_states=True, use_cache=False)
    vectors = pool_states(output.hidden_states[-1], batch["attention_mask"])
    return {"input_ids": batch["input_ids"].cpu(),
            "attention_mask": batch["attention_mask"].cpu(),
            **{k: v.cpu() for k, v in vectors.items()}}

@torch.no_grad()
def short_cached_attention(model, input_ids, generation_tokens=20,
                           layer_index=10, head_index=7, spare_slot=1):
    """For the HW3 short prompt, N+G is below Gemma 2's local window.
    spare_slot=0 reproduces the worksheet's capacity;
    spare_slot=1 avoids the 4.47.0 premature final-slot rotation.
    """
    model.eval()
    n = input_ids.shape[1]
    used_length = n + generation_tokens - 1
    cache = HybridCache(config=model.config, max_batch_size=1,
                        max_cache_len=used_length + spare_slot,
                        device=input_ids.device, dtype=model.dtype)
    current = input_ids
    mask = torch.ones_like(input_ids)
    position = torch.arange(n, device=input_ids.device)
    processed, generated, pieces = [], [], []
    for _ in range(generation_tokens):
        processed.extend(current[0].tolist())
        out = model(input_ids=current, attention_mask=mask,
                    cache_position=position, past_key_values=cache,
                    use_cache=True, output_attentions=True)
        pieces.append(out.attentions[layer_index][0, head_index].float().cpu())
        next_id = out.logits[:, -1].argmax(-1)
        generated.append(int(next_id[0]))
        current = next_id[:, None]
        mask = torch.cat([mask, torch.ones_like(current)], dim=-1)
        position = position[-1:] + 1
        cache = out.past_key_values
    matrix = torch.cat(pieces, dim=0)[:, :used_length]
    return {"processed_ids": processed, "generated_ids": generated,
            "attention": matrix}

@torch.no_grad()
def post_block_from_ids(model, input_ids, block_index, attention_mask=None):
    """Capture the raw post-block residual, including for the final block."""
    saved = {}
    def capture(module, args, output):
        saved["state"] = output[0].detach()
    handle = model.model.layers[block_index].register_forward_hook(capture)
    model.eval()
    try:
        model(input_ids=input_ids,
              attention_mask=torch.ones_like(input_ids) if attention_mask is None else attention_mask,
              use_cache=False)
    finally:
        handle.remove()
    return saved["state"]

@torch.no_grad()
def sae_features(sae, state):
    parameter = next(sae.parameters())
    return sae.encode(state.to(device=parameter.device, dtype=parameter.dtype))

@torch.no_grad()
def feature_trace(model, tokenizer, sae, prompt, block_index=20,
                  feature_index=10004, include_special_tokens=False):
    """SAE layer L is applied to the raw output of zero-based block L."""
    ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(
        next(model.parameters()).device)
    state = post_block_from_ids(model, ids, block_index)
    values = sae_features(sae, state)[0, :, feature_index].float().cpu()
    tokens = tokenizer.convert_ids_to_tokens(ids[0].tolist())
    special = set(tokenizer.all_special_ids)
    rows = [{"position": i, "id": int(t), "token": token,
             "activation": float(a),
             "included": include_special_tokens or int(t) not in special}
            for i, (t, token, a) in enumerate(zip(ids[0], tokens, values))]
    selected = [row for row in rows if row["included"]]
    maximum = max(selected, key=lambda row: row["activation"])
    return {"block_index": block_index, "feature_index": feature_index,
            "rows": rows, "maximum": maximum}

@torch.no_grad()
def fixed_sae_across_states(sae, hidden_states, token_index, feature_index=10004):
    """Apply one fixed encoder to each returned state; preserve original scale."""
    return [{"state_index": i,
             "state_l2": float(state[0, token_index].float().norm()),
             "activation": float(sae_features(
                 sae, state[:, token_index:token_index+1])[0, 0, feature_index])}
            for i, state in enumerate(hidden_states)]
