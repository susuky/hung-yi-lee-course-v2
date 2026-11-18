"""Small real BERT training and an execution of the 2023 inner training loop on CPU."""
from pathlib import Path
import ast, contextlib, copy, gc, io, json, math, random, time
from types import SimpleNamespace
import numpy as np
import torch
from transformers import BertConfig, BertForQuestionAnswering
from ml2023_hw7_mechanics import (
    NOTEBOOK, notebook, save_json, make_window, center_start, random_start, batch)

def tiny_model(config):
    torch.manual_seed(config["seed"])
    bc = BertConfig(vocab_size=21128, hidden_size=config["hidden_size"],
                    num_hidden_layers=2, num_attention_heads=4,
                    intermediate_size=2 * config["hidden_size"],
                    max_position_embeddings=config["qmax"] + config["width"] + 3,
                    hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
                    pad_token_id=0)
    bc._attn_implementation = "eager"
    return BertForQuestionAnswering(bc)

def state_difference(a, b):
    return max(float((a[k] - b[k]).abs().max()) for k in a)

def first_group_precision(rows, config, dtype):
    """Diagnose the observed AdamW difference from reducing one group in different orders."""
    windows = [make_window(r, center_start(r, config["width"]), config["qmax"], config["width"])
               for r in rows[:config["replay_count"]]]
    all_data = batch(windows)
    keys = tuple(all_data)
    count = min(config["replay_count"], config["replay_batch"] * config["accumulation"])
    initial = tiny_model(config).state_dict()
    models, grads = [], []
    for accumulated in (True, False):
        model = tiny_model(config)
        model.load_state_dict(initial)
        model = model.to(dtype=dtype)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["replay_lr"], weight_decay=0)
        optimizer.zero_grad()
        step = config["replay_batch"] if accumulated else count
        for start in range(0, count, step):
            end = min(start + step, count)
            b = {k: v[start:end] for k, v in all_data.items()}
            (model(**b).loss * (end - start) / count).backward()
        grads.append({k: p.grad.detach().clone() for k, p in model.named_parameters()})
        optimizer.step()
        models.append({k: p.detach().clone() for k, p in model.named_parameters()})
    deltas = {k: float((models[0][k] - models[1][k]).abs().max()) for k in models[0]}
    key = max(deltas, key=deltas.get)
    flat = int((models[0][key] - models[1][key]).abs().argmax())
    numerator = sum(float((grads[0][k] - grads[1][k]).square().sum()) for k in grads[0])
    denominator = sum(float(grads[1][k].square().sum()) for k in grads[1])
    return {"dtype": str(dtype), "examples": count,
        "gradient_max_abs_difference": max(float((grads[0][k] - grads[1][k]).abs().max()) for k in grads[0]),
        "gradient_relative_l2_difference": math.sqrt(numerator / denominator),
        "adamw_max_parameter_difference": deltas[key], "largest_difference_parameter": key,
        "flat_index": flat,
        "accumulated_gradient_at_that_parameter": float(grads[0][key].flatten()[flat]),
        "direct_gradient_at_that_parameter": float(grads[1][key].flatten()[flat]),
        "qa_output_bias_gradients": {
            "accumulated": grads[0]["qa_outputs.bias"].tolist(), "direct": grads[1]["qa_outputs.bias"].tolist()}}

def replay_unused_accumulation(rows, config):
    """Original epoch AST with fp32 CPU backward and torch.optim.AdamW; no AMP/Accelerate run."""
    torch.set_num_threads(config["threads"])
    initial = tiny_model(config).state_dict()
    windows = [make_window(r, center_start(r, config["width"]), config["qmax"], config["width"])
               for r in rows[:config["replay_count"]]]
    b = batch(windows)
    keys = ("input_ids", "token_type_ids", "attention_mask", "start_positions", "end_positions")
    dataset = torch.utils.data.TensorDataset(*(b[k] for k in keys))
    original = ast.parse("".join(notebook()["cells"][21]["source"]))
    epoch = next(n for n in original.body if isinstance(n, ast.For) and
                 isinstance(n.target, ast.Name) and n.target.id == "epoch")
    compiled = compile(ast.fix_missing_locations(ast.Module(body=[epoch], type_ignores=[])),
                       str(NOTEBOOK) + ":cell21_epoch", "exec")
    traces, states = [], []
    class CountAdamW(torch.optim.AdamW):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.calls, self.zero_calls = 0, 0
        def step(self, *args, **kwargs):
            self.calls += 1
            return super().step(*args, **kwargs)
        def zero_grad(self, *args, **kwargs):
            self.zero_calls += 1
            return super().zero_grad(*args, **kwargs)
    for declared in (1, config["accumulation"]):
        model = tiny_model(config)
        model.load_state_dict(initial)
        optimizer = CountAdamW(model.parameters(), lr=config["replay_lr"], weight_decay=0)
        losses = []
        def backward(loss):
            losses.append(float(loss.detach()))
            loss.backward()
        loader = torch.utils.data.DataLoader(dataset, batch_size=config["replay_batch"], shuffle=False)
        env = {"model": model.train(), "optimizer": optimizer, "train_loader": loader,
               "device": torch.device("cpu"), "torch": torch, "num_epoch": 1,
               "validation": False, "logging_step": 100, "tqdm": lambda x: x,
               "accelerator": SimpleNamespace(backward=backward),
               "gradient_accumulation_steps": declared}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compiled, env)
        traces.append({"declared_accumulation": declared, "optimizer_steps": optimizer.calls,
                       "zero_grad_calls": optimizer.zero_calls, "microbatch_losses": losses,
                       "batch_sizes": [len(x[0]) for x in loader]})
        states.append({k: v.detach().clone() for k, v in model.state_dict().items()})
    # Flush a correctly weighted final accumulation group, including a short last microbatch.
    model = tiny_model(config)
    model.load_state_dict(initial)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["replay_lr"], weight_decay=0)
    loader = list(torch.utils.data.DataLoader(dataset, batch_size=config["replay_batch"], shuffle=False))
    groups = [loader[i:i + config["accumulation"]] for i in range(0, len(loader), config["accumulation"])]
    group_sizes = []
    for group in groups:
        total = sum(len(x[0]) for x in group)
        optimizer.zero_grad()
        for x in group:
            loss = model(**dict(zip(keys, x))).loss
            (loss * len(x[0]) / total).backward()
        optimizer.step()
        group_sizes.append(total)
    accumulated = {k: v.detach().clone() for k, v in model.state_dict().items()}
    direct = tiny_model(config)
    direct.load_state_dict(initial)
    direct_optimizer = torch.optim.AdamW(direct.parameters(), lr=config["replay_lr"], weight_decay=0)
    for group in groups:
        whole = {k: torch.cat([x[i] for x in group]) for i, k in enumerate(keys)}
        direct_optimizer.zero_grad()
        direct(**whole).loss.backward()
        direct_optimizer.step()
    return {"scope": "Execute official cell21 epoch AST. Replace accelerator.backward with actual "
                     "CPU loss.backward; use current torch AdamW, no mixed precision.",
            "config": {k: config[k] for k in ("seed", "replay_count", "replay_batch",
                                             "replay_lr", "accumulation")},
            "original_loop": traces,
            "declaration_only_max_parameter_difference": state_difference(*states),
            "correct_accumulation": {"updates": len(groups), "examples_per_update": group_sizes},
            "correct_vs_direct_group_max_parameter_difference":
                state_difference(accumulated, direct.state_dict()),
            "original_vs_accumulated_max_parameter_difference":
                state_difference(states[0], accumulated),
            "float32_first_group": first_group_precision(rows, config, torch.float32),
            "float64_first_group": first_group_precision(rows, config, torch.float64)}

def legal_prediction(model, row, qmax, width, stride):
    starts = list(range(0, len(row["paragraph_ids"]), stride))
    windows = [make_window(row, x, qmax, width) for x in starts]
    b = batch(windows)
    with torch.inference_mode():
        out = model(input_ids=b["input_ids"], token_type_ids=b["token_type_ids"],
                    attention_mask=b["attention_mask"])
    winner = None
    for j, w in enumerate(windows):
        p, n = w["paragraph_offset"], w["paragraph_tokens"]
        s = out.start_logits[j, p:p + n].cpu().numpy()
        e = out.end_logits[j, p:p + n].cpu().numpy()
        scores = s[:, None] + e[None, :]
        scores[np.tril_indices(n, -1)] = -np.inf
        a, z = np.unravel_index(np.argmax(scores), scores.shape)
        score = float(scores[a, z])
        if winner is None or score > winner["score"]:
            ta, tb = starts[j] + int(a), starts[j] + int(z)
            ca, cb = row["offsets"][ta][0], row["offsets"][tb][1]
            winner = {"id": row["id"], "question": row["question"], "gold": row["answer"],
                      "prediction": row["context"][ca:cb], "score": score,
                      "window": j, "window_start": starts[j], "windows": len(windows),
                      "answer_token_span": [ta, tb], "answer_char_span_exclusive": [ca, cb]}
    winner["exact_match"] = winner["prediction"] == winner["gold"]
    return winner

def evaluate(model, rows, config):
    model.eval()
    predictions = [legal_prediction(model, r, config["qmax"], config["width"], config["stride"])
                   for r in rows]
    return {"correct": sum(r["exact_match"] for r in predictions),
            "questions": len(predictions), "predictions": predictions}

def train_comparison(records, config, output_dir):
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(config["threads"])
    initial = tiny_model(config).state_dict()
    result = {"config": dict(config), "train_ids": [r["id"] for r in records["train"]],
              "dev_ids": [r["id"] for r in records["dev"]],
              "train_contexts_overlap_dev": len(
                  {r["context"] for r in records["train"]} & {r["context"] for r in records["dev"]}),
              "train_scope": "Official train contexts absent from contexts referenced by official dev/test questions.",
              "dev_scope": "Fixed subset of the 605 official dev questions whose context is absent from train.",
              "arms": {}}
    for mode in ("centered", "random"):
        model = tiny_model(config)
        model.load_state_dict(initial)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=0)
        sampler = np.random.default_rng(config["seed"])
        window_rng = random.Random(config["seed"] + 1)
        history, positions = [], []
        begin = time.perf_counter()
        for step in range(config["steps"]):
            model.train()
            indexes = sampler.choice(len(records["train"]), size=config["batch_size"], replace=False)
            windows = []
            for idx in indexes:
                r = records["train"][int(idx)]
                start = (center_start(r, config["width"]) if mode == "centered" else
                         random_start(r, config["width"], window_rng))
                w = make_window(r, start, config["qmax"], config["width"])
                windows.append(w)
                positions.append(r["answer_tokens"][0] - start)
            b = batch(windows)
            lr = config["lr"] * (1 - step / config["steps"])
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad()
            output = model(**b)
            output.loss.backward()
            optimizer.step()
            if step == 0 or (step + 1) % config["log_every"] == 0 or step + 1 == config["steps"]:
                with torch.no_grad():
                    span_correct = ((output.start_logits.argmax(-1) == b["start_positions"]) &
                                    (output.end_logits.argmax(-1) == b["end_positions"])).sum().item()
                history.append({"update": step + 1, "loss": float(output.loss.detach()), "lr": lr,
                                "batch_span_correct": int(span_correct),
                                "batch_questions": config["batch_size"]})
        train_eval = evaluate(model, records["train"], config)
        dev_eval = evaluate(model, records["dev"], config)
        checkpoint = outdir / f"tiny-bert-{mode}-last"
        model.save_pretrained(checkpoint)
        reloaded = BertForQuestionAnswering.from_pretrained(checkpoint, local_files_only=True,
                                                            attn_implementation="eager").eval()
        r = records["dev"][0]
        b = batch([make_window(r, 0, config["qmax"], config["width"])])
        with torch.inference_mode():
            original = model(input_ids=b["input_ids"], token_type_ids=b["token_type_ids"],
                             attention_mask=b["attention_mask"])
            again = reloaded(input_ids=b["input_ids"], token_type_ids=b["token_type_ids"],
                             attention_mask=b["attention_mask"])
        reload_diff = max(float((original.start_logits - again.start_logits).abs().max()),
                          float((original.end_logits - again.end_logits).abs().max()))
        result["arms"][mode] = {"parameter_count": sum(p.numel() for p in model.parameters()),
            "history": history, "sampled_answer_starts_within_paragraph_window": positions,
            "train": train_eval, "dev": dev_eval, "reload_max_logit_difference": reload_diff,
            "checkpoint": checkpoint.as_posix(), "checkpoint_selection": "Last update",
            "seconds": time.perf_counter() - begin}
        save_json(result, outdir / "bert-results.json")
        print(json.dumps({"arm": mode, "train": [train_eval["correct"], train_eval["questions"]],
                          "dev": [dev_eval["correct"], dev_eval["questions"]],
                          "reload_max_logit_difference": reload_diff}, ensure_ascii=False), flush=True)
        del model, reloaded
        gc.collect()
    return result
