"""2024 HW7: inspect actual Qwen replies and measure a fixed classifier score."""
from pathlib import Path
import json
import re
import time
import torch
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "sources/models/genai2024-hw2-qwen2.5-0.5b-instruct"
DEFAULT = {
    "review": "This film is a compelling drama that captivates audiences with its intricate storytelling and powerful performances.",
    "selected_words": ["compelling", "intricate", "powerful"],
    "threads": 4,
    "max_new_tokens": 256,
}
SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."

def words_with_spans(text):
    return [{"token": m.group(), "start": m.start(), "end": m.end()}
            for m in re.finditer(r"\w+|[^\w\s]", text)]

def without_indices(text, tokens, indices):
    deleted = set(indices)
    pieces, previous = [], 0
    for i, token in enumerate(tokens):
        pieces.append(text[previous:token["start"]])
        if i not in deleted:
            pieces.append(token["token"])
        previous = token["end"]
    pieces.append(text[previous:])
    return "".join(pieces).strip()

def label_prompt(review):
    return ("Classify this movie review. Answer with exactly one word: positive or negative."
            "\nReview: " + review + "\nSentiment:")

def load_model(threads):
    torch.set_num_threads(threads)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.float32,
        attn_implementation="eager").eval()
    return tokenizer, model

def encode(tokenizer, prompt):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    chat = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer(chat, return_tensors="pt"), chat

def classify_score(tokenizer, model, label_ids, review):
    encoded, chat = encode(tokenizer, label_prompt(review))
    with torch.no_grad():
        logits = model(**encoded, use_cache=False).logits[0, -1]
        pair_logits = logits[label_ids]
        conditional = pair_logits.softmax(-1)
        full = logits.softmax(-1)[label_ids]
    return {
        "review": review, "chat_input": chat, "input_ids": encoded["input_ids"][0].tolist(),
        "positive_logit": float(pair_logits[0]), "negative_logit": float(pair_logits[1]),
        "positive_full_vocabulary_probability": float(full[0]),
        "negative_full_vocabulary_probability": float(full[1]),
        "positive_given_two_labels": float(conditional[0]),
        "negative_given_two_labels": float(conditional[1]),
    }

def reply(tokenizer, model, prompt, cap):
    encoded, chat = encode(tokenizer, prompt)
    with torch.no_grad():
        sequence = model.generate(
            **encoded, do_sample=False, temperature=1.0, top_p=1.0, top_k=50,
            max_new_tokens=cap, pad_token_id=tokenizer.eos_token_id)
    new = sequence[0, encoded["input_ids"].shape[1]:].tolist()
    eos_ids = model.generation_config.eos_token_id
    eos_ids = eos_ids if isinstance(eos_ids, list) else [eos_ids]
    return {
        "prompt": prompt, "chat_input": chat, "response": tokenizer.decode(new, skip_special_tokens=True),
        "generated_ids": new, "new_token_count": len(new),
        "ended_with_eos": bool(new and new[-1] in eos_ids),
        "max_new_tokens": cap,
    }

def parse_tokens_and_scores(response, expected_tokens):
    text = response.strip()
    fence = chr(96) * 3
    if text.startswith(fence):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1]) if lines[-1].strip() == fence else text
    try:
        value = json.loads(text)
    except (ValueError, TypeError) as error:
        return {"valid": False, "reason": "JSON parse: " + str(error)}
    if not isinstance(value, dict):
        return {"valid": False, "reason": "expected a JSON object", "parsed": value}
    tokens, scores, classification = value.get("tokens"), value.get("scores"), value.get("class")
    valid_scores = (isinstance(scores, list) and len(scores) == len(expected_tokens)
                    and all(type(x) in (float, int) and -1 <= x <= 1 for x in scores))
    valid = tokens == expected_tokens and valid_scores and type(classification) is int and classification in (-1, 1)
    return {"valid": bool(valid), "tokens_aligned": tokens == expected_tokens,
            "scores_aligned": bool(valid_scores), "parsed": value}

def run(config=None, output_dir=None):
    start = time.perf_counter()
    config = dict(DEFAULT if config is None else config)
    tokenizer, model = load_model(config["threads"])
    label_tokens = {name: tokenizer.encode(name, add_special_tokens=False)
                    for name in ("positive", "negative")}
    if any(len(ids) != 1 for ids in label_tokens.values()):
        raise ValueError("This experiment scores one-token positive/negative labels.")
    label_ids = [label_tokens[name][0] for name in ("positive", "negative")]
    review = config["review"]
    tokens = words_with_spans(review)
    expected = [x["token"] for x in tokens]
    base = classify_score(tokenizer, model, label_ids, review)
    prompts = {
        "label": label_prompt(review),
        "reason": ("Read this exact movie review: " + review +
                   "\nState whether it is positive or negative, then give a brief reason quoting words from this review."),
        "tuples": ("For each word and punctuation in this exact movie review, output a tuple "
                   "(copied token, sentiment importance from -1 to 1). Keep the supplied review in order. "
                   "Then output class=1 for positive or class=-1 for negative.\n<review>" + review + "</review>"),
        "json": ("Read the exact review and the ordered tokens below. Return only one JSON object with keys "
                 "\"tokens\", \"scores\", and \"class\". Copy the tokens exactly in the same order. Give one "
                 "sentiment-importance number from -1 to 1 for each token. Use class 1 for positive or -1 for negative. "
                 "Every token, including punctuation, needs a score.\nReview: " + review +
                 "\nTokens: " + json.dumps(expected, ensure_ascii=False)),
    }
    replies = {name: reply(tokenizer, model, prompt, config["max_new_tokens"])
               for name, prompt in prompts.items()}
    replies["json"]["format_check"] = parse_tokens_and_scores(replies["json"]["response"], expected)
    deletions = []
    for index, token in enumerate(tokens):
        changed = without_indices(review, tokens, [index])
        scored = classify_score(tokenizer, model, label_ids, changed)
        deletions.append({
            "index": index, "token": token["token"], "modified_review": changed,
            "positive_given_two_labels": scored["positive_given_two_labels"],
            "drop": base["positive_given_two_labels"] - scored["positive_given_two_labels"],
            "input_ids": scored["input_ids"],
        })
    selected = [i for i, token in enumerate(tokens) if token["token"] in config["selected_words"]]
    removed_text = without_indices(review, tokens, selected)
    kept_text = " ".join(tokens[i]["token"] for i in selected)
    removed = classify_score(tokenizer, model, label_ids, removed_text)
    kept = classify_score(tokenizer, model, label_ids, kept_text)
    positive = base["positive_given_two_labels"]
    metrics = {
        "selected_indices": selected, "selected_tokens": [tokens[i]["token"] for i in selected],
        "removed": removed, "kept": kept,
        "positive_score_drop_when_removed": positive - removed["positive_given_two_labels"],
        "positive_score_difference_when_kept": positive - kept["positive_given_two_labels"],
    }
    data = {
        "config": config, "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "decoding": "greedy, no sampling", "label_token_ids": label_tokens,
        "tokens": tokens, "baseline": base, "replies": replies,
        "deletions": deletions, "selected_word_comparison": metrics,
        "scope": {
            "score": "softmax over the two observed next-token logits positive and negative, at a fixed classification prompt",
            "generation": "reason/tuple/JSON prompts are separate documented tasks",
            "deletion": "remove the exact span from the original string, keep other whitespace, tokenize the resulting prompt again",
            "selected_words": "chosen in the config; comparison uses a fixed classification prompt",
        },
        "elapsed_seconds": time.perf_counter() - start,
    }
    if output_dir is not None:
        path = Path(output_dir) / "sentiment-results.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data
