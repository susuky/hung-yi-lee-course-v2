"""第 3 講 Notebook 的觀察函式。已用 transformers 4.55.2 實測。

在已載入 model、tokenizer 的 Notebook 中執行本檔，再呼叫函式。
python llm-anatomy-notebook-addons.py --self-test 會執行小型隨機模型檢查。
"""
from __future__ import annotations

import json
from pathlib import Path
import sys


def token_rows(tokenizer, text, add_special_tokens=True):
    ids = tokenizer.encode(text, add_special_tokens=add_special_tokens)
    return [
        {"position": i, "id": token_id,
         "token": tokenizer.convert_ids_to_tokens(token_id),
         "decoded": repr(tokenizer.decode([token_id]))}
        for i, token_id in enumerate(ids)
    ]


def target_positions(tokenizer, text, target, occurrence=0, add_special_tokens=True):
    """用字元範圍找出目標涵蓋的 token；occurrence 從 0 開始。"""
    start = -1
    for _ in range(occurrence + 1):
        start = text.find(target, start + 1)
        if start < 0:
            raise ValueError(f"找不到第 {occurrence + 1} 個 {target!r}")
    end = start + len(target)
    encoded = tokenizer(text, add_special_tokens=add_special_tokens,
                        return_offsets_mapping=True)
    return [i for i, (a, b) in enumerate(encoded["offset_mapping"])
            if b > a and a < end and b > start]


def observe(model, tokenizer, text, add_special_tokens=True, attentions=False):
    """每段文字只做一次前向；回傳同一批 token 與所有 hidden states。"""
    import torch
    model.eval()
    batch = tokenizer(text, return_tensors="pt", add_special_tokens=add_special_tokens)
    device = model.get_input_embeddings().weight.device
    batch = {name: value.to(device) for name, value in batch.items()}
    if attentions:
        model.config._attn_implementation = "eager"
        if hasattr(model.config, "text_config"):
            model.config.text_config._attn_implementation = "eager"
    with torch.no_grad():
        out = model(**batch, output_hidden_states=True,
                    output_attentions=attentions, use_cache=False, return_dict=True)
    return batch["input_ids"][0].tolist(), out


def nearest_embeddings(model, tokenizer, token_id, top_k=20):
    """比較輸入 embedding。分批轉 float32，避免複製整張大表。"""
    import torch
    import torch.nn.functional as F
    weight = model.get_input_embeddings().weight.detach()
    query = weight[token_id].float().unsqueeze(0)
    scores = []
    for start in range(0, weight.shape[0], 4096):
        scores.append(F.cosine_similarity(weight[start:start + 4096].float(), query, dim=-1))
    scores = torch.cat(scores)
    scores[token_id] = -torch.inf
    values, ids = scores.topk(min(top_k, weight.shape[0] - 1))
    return [{"id": int(i), "token": tokenizer.convert_ids_to_tokens(int(i)),
             "decoded": repr(tokenizer.decode([int(i)])), "cosine": float(v)}
            for v, i in zip(values, ids)]


def contextual_cosines(out_a, out_b, position_a, position_b):
    """對照原 Notebook：分母包含兩句所有位置的交叉配對。"""
    import torch.nn.functional as F
    rows = []
    for layer, (state_a, state_b) in enumerate(zip(out_a.hidden_states, out_b.hidden_states)):
        a = F.normalize(state_a[0].detach().float(), dim=-1)
        b = F.normalize(state_b[0].detach().float(), dim=-1)
        target = float(a[position_a] @ b[position_b])
        # mean_{i,j}(a_i dot b_j) = mean_i(a_i) dot mean_j(b_j)
        baseline = float(a.mean(0) @ b.mean(0))
        rows.append({"state_index": layer, "target_cosine": target,
                     "all_pairs_mean": baseline, "pair_count": a.shape[0] * b.shape[0],
                     "ratio": target / baseline if baseline != 0 else None})
    return rows


def direct_lens(model, tokenizer, hidden_states, position=-1, top_k=5):
    """本講 cell 37 的直接讀出：每層只投影指定位置，不再加 final norm。"""
    import torch
    rows = []
    head = model.get_output_embeddings()
    with torch.no_grad():
        for layer, state in enumerate(hidden_states):
            logits = head(state[:, position, :])[0].float()
            probs = logits.softmax(dim=-1)
            values, ids = logits.topk(top_k)
            rows.append({"state_index": layer, "top": [
                {"id": int(i), "token": tokenizer.convert_ids_to_tokens(int(i)),
                 "decoded": repr(tokenizer.decode([int(i)])), "logit": float(v),
                 "probability": float(probs[i])}
                for v, i in zip(values, ids)]})
    return rows


def head_matrix(outputs, layer_index, head_index):
    """索引從 0 開始；回傳矩陣的列是 query、欄是 key。"""
    return outputs.attentions[layer_index][0, head_index].detach().float().cpu()


def _self_test():
    import torch
    import torch.nn.functional as F
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    torch.manual_seed(42)
    torch.set_num_threads(2)
    core = Tokenizer(WordLevel({"[UNK]": 0, "[BOS]": 1, "apple": 2,
                               "green": 3, "is": 4, ".": 5, "red": 6}, unk_token="[UNK]"))
    core.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=core, unk_token="[UNK]", bos_token="[BOS]")
    config = LlamaConfig(vocab_size=7, hidden_size=16, intermediate_size=32,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         head_dim=4, tie_word_embeddings=True)
    config._attn_implementation = "eager"
    model = LlamaForCausalLM(config).eval()
    ids, a = observe(model, tok, "apple is green .", attentions=True)
    _, b = observe(model, tok, "apple is red .")
    rows = contextual_cosines(a, b, 0, 0)
    dense_errors = []
    for row, x, y in zip(rows, a.hidden_states, b.hidden_states):
        dense = (F.normalize(x[0].float(), dim=-1) @ F.normalize(y[0].float(), dim=-1).T).mean()
        dense_errors.append(abs(row["all_pairs_mean"] - float(dense)))
    lens = direct_lens(model, tok, a.hidden_states, top_k=3)
    last = lens[-1]["top"]
    expected = a.logits[0, -1].topk(3)
    assert [x["id"] for x in last] == expected.indices.tolist()
    assert max(dense_errors) < 1e-6
    assert all(abs(x["target_cosine"] - 1) < 1e-6 for x in rows)
    span = target_positions(tok, "apple is green apple", "apple", occurrence=1)
    assert span == [3]
    nearest = nearest_embeddings(model, tok, 2, top_k=6)
    assert 2 not in [x["id"] for x in nearest]
    matrix = head_matrix(a, 0, 0)
    assert float(matrix.triu(1).abs().max()) == 0
    result = {"token_ids": ids, "second_apple_positions": span,
              "all_pairs_mean_max_error": max(dense_errors),
              "same_prefix_cosines": [x["target_cosine"] for x in rows],
              "direct_lens_last_top_ids": [x["id"] for x in last],
              "forward_last_top_ids": expected.indices.tolist(),
              "attention_shape": list(matrix.shape), "causal_upper_triangle_max": 0.0,
              "nearest_excluded_query_id": True, "result": "passed"}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__" and "--self-test" in sys.argv:
    _self_test()
