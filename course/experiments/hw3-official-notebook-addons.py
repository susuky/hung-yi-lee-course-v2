"""2025 Fall HW3: append these functions after loading the official Notebook model."""
import torch

@torch.inference_mode()
def logit_lens_rows(model, tokenizer, text="The capital of the Netherlands is",
                    target_text=" Amsterdam"):
    """Follow the official readout at every index; also report the actual final output."""
    encoded = tokenizer(text, return_tensors="pt").to(model.device)
    target_ids = tokenizer.encode(target_text, add_special_tokens=False)
    if len(target_ids) != 1:
        raise ValueError(f"Choose a one-token target; got token IDs {target_ids}")
    target_id = target_ids[0]
    out = model(**encoded, output_hidden_states=True, use_cache=False)
    rows = []
    for index, state in enumerate(out.hidden_states):
        h = state[0, -1]
        # This retains the official cell's operation, including its final-index norm.
        logits = model.lm_head(model.model.norm(h)).float()
        top = int(logits.argmax())
        target_rank = int((logits > logits[target_id]).sum()) + 1
        rows.append({
            "index": index,
            "top_id": top,
            "top_token": tokenizer.convert_ids_to_tokens(top),
            "top_text": tokenizer.decode([top]),
            "target_id": target_id,
            "target_rank": target_rank,
            "target_probability": float(logits.softmax(-1)[target_id]),
            "target_is_top": top == target_id,
        })
    first = next((r["index"] for r in rows if r["target_is_top"]), None)
    stable = next((r["index"] for i, r in enumerate(rows)
                   if all(x["target_is_top"] for x in rows[i:])), None)
    final_logits = out.logits[0, -1].float()
    final_id = int(final_logits.argmax())
    return {
        "rows": rows,
        "first_top_index": first,
        "first_stable_top_index": stable,
        "actual_final": {
            "top_id": final_id,
            "top_token": tokenizer.convert_ids_to_tokens(final_id),
            "target_probability": float(final_logits.softmax(-1)[target_id]),
        },
    }

def print_logit_lens(result):
    for row in result["rows"]:
        print(f'{row["index"]:2d}  {row["top_token"]!r:20s}  '
              f'rank={row["target_rank"]:6d}  p={row["target_probability"]:.6f}')
    print("First top index:", result["first_top_index"])
    print("First stable top index:", result["first_stable_top_index"])
    print("Actual final output:", result["actual_final"])

@torch.inference_mode()
def extract_fv_all_layers(model, tokenizer, deny_prompts, normal_prompts,
                          layers=(1, 3, 6, 7, 10, 12, 14, 15)):
    """Collect all requested last-position vectors in one forward per prompt."""
    layers = tuple(layers)

    def means(prompts):
        collected = {layer: [] for layer in layers}
        for prompt in prompts:
            ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                return_tensors="pt", add_generation_prompt=True,
            ).to(model.device)
            out = model(ids, output_hidden_states=True, use_cache=False)
            for layer in layers:
                collected[layer].append(out.hidden_states[layer][0, -1].cpu())
        # Stack and mean in the model dtype, matching the official extraction.
        return {layer: torch.stack(values).mean(0, keepdim=True)
                for layer, values in collected.items()}

    deny_means, normal_means = means(deny_prompts), means(normal_prompts)
    return {layer: (deny_means[layer] - normal_means[layer]).to(model.device)
            for layer in layers}

# In the official Notebook:
# report = logit_lens_rows(model, tokenizer)
# print_logit_lens(report)
# fv_by_layer = extract_fv_all_layers(model, tokenizer, deny_prompts, normal_prompts)
# for layer, vector in fv_by_layer.items():
#     print(layer, get_response("Calculate 2 + 2.", fv=vector, layer=layer))
