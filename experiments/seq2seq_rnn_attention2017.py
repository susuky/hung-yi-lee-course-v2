"""Recurrent conditional generation: fixed context, attention, scheduled inputs."""
from pathlib import Path
import copy, json, math, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

OUT = Path("experiments/output/seq2seq-rnn-attention-2017")
EMBED, HIDDEN = 16, 32
TRAIN_STEPS, BATCH_SIZE = 1200, 64
TEACHER_FLOOR = 0.5
PAD, BOS, EOS = 0, 1, 2
ROUTES = ("fixed_context_teacher", "attention_teacher", "attention_scheduled")
SEED = 20170324
torch.set_num_threads(2)

def save_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def make_data():
    OUT.mkdir(parents=True, exist_ok=True)
    used = set()
    splits = {}
    for j, (name, count, low, high) in enumerate([
        ("train", 3072, 3, 8), ("dev", 192, 3, 8),
        ("test", 384, 3, 8), ("long_test", 256, 9, 12)]):
        rng = np.random.default_rng(SEED + j)
        rows = []
        for i in range(count):
            length = low + i % (high - low + 1)
            while True:
                digits = tuple(int(x) for x in rng.integers(0, 10, length))
                if digits not in used:
                    used.add(digits)
                    break
            rows.append(list(digits))
        splits[name] = rows
    save_json(OUT / "dataset.json", {
        "task": "reverse digits then EOS", "splits": splits,
        "ids": {"PAD": PAD, "BOS": BOS, "EOS": EOS, "digit_offset": 3},
        "split_seeds": [SEED + i for i in range(4)],
        "unique_source_sequences": len(used)})
    return splits

def make_plan(updates=TRAIN_STEPS):
    rng = np.random.default_rng(SEED + 20)
    plan = {
        "batches": rng.integers(0, 3072, (updates, BATCH_SIZE), dtype=np.int64),
        "teacher_coins": rng.random((updates, BATCH_SIZE, 9)),
        "category_uniforms": rng.random((updates, BATCH_SIZE, 9))}
    np.savez_compressed(OUT / "training-plan.npz", **plan)
    return plan

def batch(rows):
    lengths = torch.tensor([len(x) for x in rows], dtype=torch.long)
    width = int(lengths.max())
    src = torch.zeros(len(rows), width, dtype=torch.long)
    y = torch.zeros(len(rows), width + 1, dtype=torch.long)
    for i, digits in enumerate(rows):
        src[i, :len(digits)] = torch.tensor(digits) + 3
        y[i, :len(digits)] = torch.tensor(digits[::-1]) + 3
        y[i, len(digits)] = EOS
    return src, lengths, y

class Generator(nn.Module):
    def __init__(self, attention=True):
        super().__init__()
        self.attention = attention
        self.embedding = nn.Embedding(13, EMBED, padding_idx=PAD)
        self.encoder = nn.GRU(EMBED, HIDDEN, batch_first=True)
        self.decoder = nn.GRUCell(EMBED + HIDDEN, HIDDEN)
        self.output = nn.Linear(2 * HIDDEN, 11)
        if attention:
            self.key = nn.Linear(HIDDEN, HIDDEN)
            self.query = nn.Linear(HIDDEN, HIDDEN, bias=False)
            self.energy = nn.Linear(HIDDEN, 1, bias=False)

    def encode(self, src, lengths):
        embeddings = self.embedding(src)
        packed = pack_padded_sequence(embeddings, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_h, final = self.encoder(packed)
        enc, _ = pad_packed_sequence(packed_h, batch_first=True, total_length=src.shape[1])
        allowed = torch.arange(src.shape[1])[None, :] < lengths[:, None]
        keys = self.key(enc) if self.attention else enc
        return enc, final[0], allowed, keys

    def step(self, previous, hidden, enc, last, allowed, keys):
        if self.attention:
            e = self.energy(torch.tanh(keys + self.query(hidden)[:, None, :])).squeeze(-1)
            a = e.masked_fill(~allowed, -torch.inf).softmax(-1)
            context = torch.bmm(a[:, None, :], enc).squeeze(1)
        else:
            context = last
            a = torch.zeros_like(allowed, dtype=enc.dtype)
            a.scatter_(1, (allowed.sum(1) - 1)[:, None], 1.0)
        hidden = self.decoder(torch.cat([self.embedding(previous), context], -1), hidden)
        logits = self.output(torch.cat([hidden, context], -1))
        return logits, hidden, a, context

    def forward(self, src, lengths, y, teacher_probability=1.0, coins=None, samples=None):
        enc, last, allowed, keys = self.encode(src, lengths)
        hidden = last
        previous = torch.full((src.shape[0],), BOS, dtype=torch.long)
        logits, weights, contexts, states, fed = [], [], [], [], []
        for t in range(y.shape[1]):
            fed.append(previous)
            z, hidden, a, c = self.step(previous, hidden, enc, last, allowed, keys)
            logits.append(z); weights.append(a); contexts.append(c); states.append(hidden)
            if teacher_probability == 1:
                previous = y[:, t]
            else:
                cdf = z.detach().double().softmax(-1).cumsum(-1)
                cdf[:, -1] = 1.0
                sampled = (samples[:, t, None] > cdf).sum(-1) + 2
                previous = torch.where(coins[:, t] < teacher_probability, y[:, t], sampled)
        return {"logits": torch.stack(logits, 1), "attention": torch.stack(weights, 1),
                "contexts": torch.stack(contexts, 1), "states": torch.stack(states, 1),
                "fed_tokens": torch.stack(fed, 1), "encoder": enc, "last": last}

    @torch.no_grad()
    def generate(self, src, lengths, max_steps):
        enc, last, allowed, keys = self.encode(src, lengths)
        hidden = last
        previous = torch.full((src.shape[0],), BOS, dtype=torch.long)
        finished = torch.zeros(src.shape[0], dtype=torch.bool)
        tokens, logits, weights = [], [], []
        for _ in range(max_steps):
            z, hidden, a, _ = self.step(previous, hidden, enc, last, allowed, keys)
            chosen = z.argmax(-1) + 2
            tokens.append(torch.where(finished, PAD, chosen))
            logits.append(z); weights.append(a)
            finished |= chosen.eq(EOS)
            previous = torch.where(finished, EOS, chosen)
        return {"tokens": torch.stack(tokens, 1), "logits": torch.stack(logits, 1),
                "attention": torch.stack(weights, 1)}

def token_loss(logits, y):
    targets = torch.where(y.eq(PAD), -100, y - 2)
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-100)

def trim(tokens):
    result = []
    for t in tokens:
        t = int(t)
        if t == PAD:
            break
        result.append(t)
        if t == EOS:
            break
    return result

def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        next_row = [i]
        for j, y in enumerate(b, 1):
            next_row.append(min(row[j] + 1, next_row[-1] + 1, row[j-1] + int(x != y)))
        row = next_row
    return row[-1]

def pretty(ids):
    return " ".join("<EOS>" if x == EOS else str(x-3) for x in ids)

@torch.no_grad()
def evaluate(model, rows, max_steps, save_to=None):
    model.eval()
    nll_sum = 0.0
    token_count = correct = exact = edits = ends = 0
    predictions = []
    chunks = {"teacher_logits": [], "teacher_attention": [], "greedy_tokens": [],
              "greedy_logits": [], "greedy_attention": []}
    full_width = max(map(len, rows))
    for first in range(0, len(rows), 64):
        current = rows[first:first+64]
        src, lengths, y = batch(current)
        tf = model(src, lengths, y)
        generated = model.generate(src, lengths, max_steps)
        valid = y.ne(PAD)
        count = int(valid.sum())
        nll_sum += float(token_loss(tf["logits"], y)) * count
        token_count += count
        correct += int(((tf["logits"].argmax(-1)+2).eq(y) & valid).sum())
        for i, digits in enumerate(current):
            gold = [x+3 for x in digits[::-1]] + [EOS]
            hyp = trim(generated["tokens"][i].tolist())
            ex = hyp == gold
            distance = edit_distance(gold, hyp)
            exact += int(ex); edits += distance; ends += int(bool(hyp) and hyp[-1] == EOS)
            predictions.append({"index": first+i, "source": digits,
                                "gold_ids": gold, "hypothesis_ids": hyp,
                                "gold": pretty(gold), "hypothesis": pretty(hyp),
                                "exact": ex, "edits": distance,
                                "ended": bool(hyp) and hyp[-1] == EOS})
        if save_to is not None:
            pad_t = full_width + 1 - y.shape[1]
            pad_s = full_width - src.shape[1]
            chunks["teacher_logits"].append(F.pad(tf["logits"], (0,0,0,pad_t)).cpu().numpy())
            chunks["teacher_attention"].append(F.pad(tf["attention"], (0,pad_s,0,pad_t)).cpu().numpy())
            chunks["greedy_tokens"].append(generated["tokens"].cpu().numpy())
            chunks["greedy_logits"].append(generated["logits"].cpu().numpy())
            chunks["greedy_attention"].append(F.pad(generated["attention"], (0,pad_s)).cpu().numpy())
    by_length = []
    for length in sorted(set(map(len, rows))):
        subset = [p for p in predictions if len(p["source"]) == length]
        by_length.append({"length": length, "sentences": len(subset),
                          "exact": sum(p["exact"] for p in subset),
                          "edits": sum(p["edits"] for p in subset)})
    metrics = {"sentences": len(rows), "reference_tokens_including_eos": token_count,
               "teacher_nll": nll_sum/token_count, "teacher_correct_tokens": correct,
               "teacher_token_accuracy": correct/token_count, "exact": exact,
               "sequence_accuracy": exact/len(rows), "edit_count": edits,
               "symbol_error_rate_including_eos": edits/token_count,
               "ended": ends, "max_steps": max_steps, "by_length": by_length}
    if save_to is not None:
        prefix = Path(save_to)
        np.savez_compressed(prefix.with_suffix(".npz"),
                            **{k: np.concatenate(v) for k,v in chunks.items()})
        save_json(prefix.with_suffix(".json"), {"metrics": metrics, "predictions": predictions})
    return metrics, predictions

def initialize_models():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED + 10)
    attention = Generator(True)
    fixed = Generator(False)
    fixed.load_state_dict({k:v for k,v in attention.state_dict().items()
                           if k in fixed.state_dict()})
    info = {}
    for name in ROUTES:
        model = fixed if name.startswith("fixed") else attention
        torch.save({"state_dict": model.state_dict(), "attention": model.attention,
                    "embedding": EMBED, "hidden": HIDDEN}, OUT/(name+"-initial.pt"))
        info[name] = {"parameters": sum(x.numel() for x in model.parameters()),
                      "parameter_shapes": {k:list(v.shape) for k,v in model.named_parameters()}}
    save_json(OUT/"models.json", info)
    return info

def restore(route, checkpoint="final", source_dir=None):
    root = OUT if source_dir is None else Path(source_dir)
    saved = torch.load(root/(route+"-"+checkpoint+".pt"), map_location="cpu", weights_only=True)
    model = Generator(saved["attention"])
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return model

def initial_gradients(data):
    saved = {}
    src, lengths, y = batch(data["train"][:8])
    for route in ("fixed_context_teacher", "attention_teacher"):
        model = restore(route, "initial")
        result = model(src, lengths, y)
        result["encoder"].retain_grad()
        result["last"].retain_grad()
        loss = token_loss(result["logits"], y)
        loss.backward()
        row = {"source": src, "lengths": lengths, "target": y,
               "loss": float(loss), **{k:v.detach().clone() for k,v in result.items()},
               "encoder_gradient": (result["encoder"].grad.detach().clone() if model.attention else torch.zeros_like(result["encoder"])),
               "last_gradient": result["last"].grad.detach().clone(),
               "direct_encoder_sequence_used": model.attention,
               "parameter_gradients": {k:p.grad.detach().clone() for k,p in model.named_parameters()}}
        saved[route] = row
    torch.save(saved, OUT/"initial-gradients.pt")
    summary = {k:{"loss":v["loss"],
                  "total_gradient_norm": float(torch.cat([g.flatten() for g in v["parameter_gradients"].values()]).norm()),
                  "encoder_output_gradient_norm": float(v["encoder_gradient"].norm()),
                  "target_tokens": int(v["target"].ne(PAD).sum())}
               for k,v in saved.items()}
    save_json(OUT/"initial-gradients.json", summary)
    return summary

def teacher_probability(step, updates, floor):
    warm = updates // 3
    return 1.0 if step <= warm else 1 - (1-floor)*(step-warm)/(updates-warm)

def train_route(route, data, plan, updates=TRAIN_STEPS, floor=TEACHER_FLOOR,
                output_dir=None, initial_dir=None):
    dest = OUT if output_dir is None else Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    model = restore(route, "initial", initial_dir)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    history = []
    start = time.perf_counter()
    for i in range(updates):
        model.train()
        rows = [data["train"][j] for j in plan["batches"][i]]
        src, lengths, y = batch(rows)
        probability = teacher_probability(i+1, updates, floor) if route == "attention_scheduled" else 1.0
        result = model(src, lengths, y, probability,
                       torch.tensor(plan["teacher_coins"][i]), torch.tensor(plan["category_uniforms"][i]))
        loss = token_loss(result["logits"], y)
        optimizer.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if i == 0 or (i+1) % 100 == 0 or i+1 == updates:
            metrics, _ = evaluate(model, data["dev"], 16)
            rec = {"step": i+1, "batch_loss": float(loss.detach()),
                   "gradient_norm_before_clip": float(norm), "teacher_probability": probability,
                   "dev": metrics}
            history.append(rec)
            print(route, i+1, "loss", round(rec["batch_loss"],5),
                  "dev_exact", metrics["exact"], "/", metrics["sentences"], flush=True)
    elapsed = time.perf_counter() - start
    torch.save({"state_dict": model.state_dict(), "attention": model.attention,
                "embedding": EMBED, "hidden": HIDDEN, "updates": updates,
                "teacher_floor": floor}, dest/(route+"-final.pt"))
    report = {"route": route, "updates": updates, "teacher_floor": floor,
              "elapsed_seconds": elapsed, "history": history}
    save_json(dest/(route+"-training.json"), report)
    return report

def evaluate_all(data):
    all_results = {}
    for route in ROUTES:
        model = restore(route)
        all_results[route] = {}
        for name, rows in data.items():
            cap = 20 if name == "long_test" else 16
            metrics, _ = evaluate(model, rows, cap, OUT/(route+"-"+name))
            all_results[route][name] = metrics
    save_json(OUT/"evaluation.json", all_results)
    return all_results

@torch.no_grad()
def beam_decode(model, digits, width, max_steps):
    src, lengths, _ = batch([digits])
    enc, last, allowed, keys = model.encode(src, lengths)
    beams = [{"ids": [], "score": 0., "h": last[0], "done": False}]
    trace, expanded, peak = [], 0, 1
    for t in range(max_steps):
        live = [x for x in beams if not x["done"]]
        if not live:
            break
        peak = max(peak, len(live))
        prev = torch.tensor([x["ids"][-1] if x["ids"] else BOS for x in live])
        h = torch.stack([x["h"] for x in live])
        n = len(live)
        logits, hs, _, _ = model.step(prev, h, enc.expand(n,-1,-1),
                                     last.expand(n,-1), allowed.expand(n,-1), keys.expand(n,-1,-1))
        logp = logits.log_softmax(-1)
        candidates = [x for x in beams if x["done"]]
        for i, old in enumerate(live):
            # Every output is considered; pruning is global across all parent prefixes.
            for out in range(11):
                token = out + 2
                candidates.append({"ids": old["ids"]+[token],
                                   "score": old["score"]+float(logp[i,out]),
                                   "h": hs[i], "done": token == EOS})
        expanded += 11*len(live)
        beams = sorted(candidates, key=lambda x:(-x["score"], x["ids"]))[:width]
        trace.append([{"ids":x["ids"],"score":x["score"],"ended":x["done"]} for x in beams])
    complete = [x for x in beams if x["done"]]
    best = (complete or beams)[0]
    return {"ids": best["ids"], "score": best["score"], "ended": best["done"],
            "peak_live": peak, "expanded_candidates": expanded, "trace": trace}

def beam_experiments(data):
    model = restore("attention_teacher")
    rows = []
    for split in ("test", "long_test"):
        for i, digits in enumerate(data[split][:32]):
            gold = [x+3 for x in digits[::-1]]+[EOS]
            for width in (1,2,4,8):
                result = beam_decode(model, digits, width, 20 if split=="long_test" else 16)
                rows.append({"split":split,"index":i,"width":width,"source":digits,
                             "gold":gold,"exact":result["ids"]==gold,
                             "edits":edit_distance(gold,result["ids"]),**result})
    save_json(OUT/"beam-results.json", rows)
    summary = []
    for split in ("test","long_test"):
        for width in (1,2,4,8):
            group=[x for x in rows if x["split"]==split and x["width"]==width]
            summary.append({"split":split,"width":width,"sentences":len(group),
                            "exact":sum(x["exact"] for x in group),
                            "edits":sum(x["edits"] for x in group),
                            "mean_log_probability":float(np.mean([x["score"] for x in group])),
                            "expanded_candidates":sum(x["expanded_candidates"] for x in group)})
    save_json(OUT/"beam-summary.json",summary)
    return summary

def diagnostic_cases(data):
    names = ("fixed_context_teacher","attention_teacher","attention_scheduled")
    saved = {name:json.loads((OUT/(name+"-test.json")).read_text(encoding="utf-8")) for name in names}
    candidates = [i for i in range(len(data["test"]))
                  if saved["attention_teacher"]["predictions"][i]["exact"]
                  and not saved["fixed_context_teacher"]["predictions"][i]["exact"]]
    chosen = candidates[0] if candidates else 0
    case = {"test_index":chosen,"selection":"first attention-teacher exact and fixed-context wrong; otherwise index0",
            "source":data["test"][chosen],"routes":{}}
    arrays = {}
    for name in names:
        model=restore(name); src,lengths,y=batch([case["source"]])
        with torch.no_grad():
            tf=model(src,lengths,y); gen=model.generate(src,lengths,16)
            # Change the first supplied target digit; keep the rest of the gold prefix.
            changed=y.clone(); changed[:,0]=(changed[:,0]-3+1)%10+3
            altered=model(src,lengths,changed)
        case["routes"][name]=saved[name]["predictions"][chosen]
        case["routes"][name]["changed_first_prefix"]=int(changed[0,0])
        case["routes"][name]["changed_prefix_second_distribution"]=altered["logits"][0,1].softmax(-1).tolist()
        case["routes"][name]["gold_prefix_second_distribution"]=tf["logits"][0,1].softmax(-1).tolist()
        for kind,values in [("teacher",tf),("greedy",gen),("altered",altered)]:
            for k,v in values.items(): arrays[name+"__"+kind+"__"+k]=v.detach().cpu().numpy()
    np.savez_compressed(OUT/"diagnostic-traces.npz",**arrays)
    save_json(OUT/"diagnostic-case.json",case)
    return case

def finalize_results(data):
    report={"configuration":{"embedding":EMBED,"hidden":HIDDEN,"updates":TRAIN_STEPS,
                             "batch":BATCH_SIZE,"teacher_floor":TEACHER_FLOOR,
                             "dtype":"float32","cpu_threads":2,"seed":SEED,
                             "torch":torch.__version__,"numpy":np.__version__},
            "models":json.loads((OUT/"models.json").read_text(encoding="utf-8")),
            "initial_gradients":json.loads((OUT/"initial-gradients.json").read_text(encoding="utf-8")),
            "evaluation":json.loads((OUT/"evaluation.json").read_text(encoding="utf-8")),
            "beam":json.loads((OUT/"beam-summary.json").read_text(encoding="utf-8")),
            "diagnostic":json.loads((OUT/"diagnostic-case.json").read_text(encoding="utf-8"))}
    save_json(OUT/"results.json",report)
    return report
