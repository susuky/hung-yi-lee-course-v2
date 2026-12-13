"""Controlled chatbot lab: shared initialization, fixed endpoints, explicit KV caches.

Sources: Li et al. ACL 2016; CTRL 2019; Dathathri et al. ICLR 2020.
The small corpus and Transformer are teaching constructions.
"""
from pathlib import Path
import copy, csv, json, math, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/controllable-chatbot-2020"
FIG = ROOT / "assets/diagrams/controllable-chatbot-2020"
SEED = 20261114
TRAIN_STEPS = 1200
FT_STEPS = 200
HEAD_STEPS = 400
BATCH = 64
D_MODEL = 32
HEADS = 4
LAYERS = 2
FF = 64
MAX_LEN = 40
PREFIX_LEN = 10
ITEMS = "pizza soup pasta curry salad noodles rice bread cake fish tofu beans".split()
PLACES = "harbor garden station market hill river plaza forest".split()
ADJECTIVES = {0: "awful bland stale dreadful".split(), 1: "lovely tasty fresh wonderful".split()}
TEMPLATES = ["how was the {item} at {place} ?", "tell me about {item} at {place} ?", "what about the {item} at {place} ?"]
SPECIAL = ["<pad>", "<bos>", "<eos>", "<none>", "<positive>", "<negative>", "<answer>"]
WORDS = sorted(set(ITEMS + PLACES + sum(ADJECTIVES.values(), []) +
                   "how was the at ? tell me about what .".split()))
VOCAB = SPECIAL + WORDS
V2I = {w: i for i, w in enumerate(VOCAB)}
PAD, BOS, EOS, NONE, POS, NEG, ANS = range(7)

def setup():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    np.random.seed(SEED)

def write_json(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def encode(words):
    return [V2I[w] for w in words]

def make_data():
    setup()
    rng = np.random.default_rng(SEED)
    pairs = [(i, p) for i in ITEMS for p in PLACES]
    order = rng.permutation(len(pairs)).tolist()
    pair_ids = {"train": order[:72], "dev": order[72:84], "test": order[84:]}
    records, arrays = {}, {}
    for split, ids in pair_ids.items():
        rs, seqs = [], []
        for pair_id in ids:
            item, place = pairs[pair_id]
            for t, template in enumerate(TEMPLATES):
                question = template.format(item=item, place=place)
                for style in [0, 1]:
                    for adj in ADJECTIVES[style]:
                        reply = f"the {item} at {place} was {adj} ."
                        rs.append(dict(id=f"{split}-{len(rs):04d}", pair_id=pair_id,
                                       item=item, place=place, template=t, style=style,
                                       question=question, reply=reply, adjective=adj))
                        control = POS if style else NEG
                        seqs.append([BOS, control] + encode(question.split()) + [ANS] +
                                    encode(reply.split()) + [EOS])
        records[split] = rs
        arrays[split] = torch.tensor(seqs, dtype=torch.long)
    train_rng = np.random.default_rng(SEED + 1)
    plan = train_rng.integers(0, len(records["train"]), (TRAIN_STEPS, BATCH), dtype=np.int64)
    ft_ids = {}
    for style in [0, 1]:
        ft_ids[str(style)] = [i for i, r in enumerate(records["train"])
                             if r["pair_id"] in pair_ids["train"][:8] and r["template"] == 0 and r["style"] == style]
    ft_plan = np.random.default_rng(SEED + 2).integers(0, 32, (FT_STEPS, 32), dtype=np.int64)
    data = dict(records=records, pair_ids=pair_ids, pairs=pairs, vocab=VOCAB,
                split_rule="96 item-place pairs: fixed permutation, 72/12/12; all 3 question templates and 8 adjectives per pair",
                ft_ids=ft_ids, prefix_length=PREFIX_LEN,
                training_targets="response tokens and EOS only; prompt targets ignored")
    write_json("dataset.json", data)
    np.savez_compressed(OUT / "data.npz", **{k: v.numpy() for k, v in arrays.items()},
                        batch_indices=plan, ft_batch_indices=ft_plan)
    return data, arrays, plan, ft_plan

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(D_MODEL)
        self.qkv = nn.Linear(D_MODEL, 3 * D_MODEL)
        self.proj = nn.Linear(D_MODEL, D_MODEL)
        self.ln2 = nn.LayerNorm(D_MODEL)
        self.fc1 = nn.Linear(D_MODEL, FF)
        self.fc2 = nn.Linear(FF, D_MODEL)

    def forward(self, x, past=None):
        b, t, _ = x.shape
        q, k, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        def heads(z):
            return z.reshape(b, t, HEADS, D_MODEL // HEADS).transpose(1, 2)
        q, k, v = heads(q), heads(k), heads(v)
        offset = 0 if past is None else past[0].shape[2]
        if past is not None:
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        scores = q @ k.transpose(-2, -1) / math.sqrt(D_MODEL // HEADS)
        query_pos = offset + torch.arange(t, device=x.device)
        key_pos = torch.arange(k.shape[2], device=x.device)
        allowed = key_pos[None, :] <= query_pos[:, None]
        attention = scores.masked_fill(~allowed[None, None], -torch.inf).softmax(-1)
        context = (attention @ v).transpose(1, 2).reshape(b, t, D_MODEL)
        x = x + self.proj(context)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x, (k, v), attention

class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(len(VOCAB), D_MODEL)
        self.position = nn.Embedding(MAX_LEN, D_MODEL)
        self.blocks = nn.ModuleList([Block() for _ in range(LAYERS)])
        self.final_norm = nn.LayerNorm(D_MODEL)
        self.output = nn.Linear(D_MODEL, len(VOCAB))

    def forward(self, ids=None, embeds=None, past=None):
        x = self.embedding(ids) if embeds is None else embeds
        offset = 0 if past is None else past[0][0].shape[2]
        positions = torch.arange(offset, offset + x.shape[1], device=x.device)
        x = x + self.position(positions)[None]
        caches, attentions = [], []
        for i, block in enumerate(self.blocks):
            x, cache, a = block(x, None if past is None else past[i])
            caches.append(cache); attentions.append(a)
        hidden = self.final_norm(x)
        return self.output(hidden), hidden, caches, attentions

def input_for(seq, conditioned):
    z = seq.clone()
    if not conditioned:
        z[:, 1] = NONE
    return z

def loss_for(model, seq, conditioned=False):
    seq = input_for(seq, conditioned)
    logits = model(seq[:, :-1])[0]
    labels = seq[:, 1:].clone()
    labels[:, :PREFIX_LEN-1] = -100
    return F.cross_entropy(logits.reshape(-1, len(VOCAB)), labels.reshape(-1), ignore_index=-100)

@torch.no_grad()
def teacher_metrics(model, seq, conditioned=False):
    losses = []
    for batch in seq.split(192):
        losses.append((float(loss_for(model, batch, conditioned)), len(batch)))
    return sum(v*n for v, n in losses) / sum(n for _, n in losses)

@torch.no_grad()
def save_forward(model, arrays, name, conditioned=False):
    result = {}
    for split, seq in arrays.items():
        xs = input_for(seq, conditioned)[:, :-1]
        logits, hidden = [], []
        for batch in xs.split(192):
            y, h, _, _ = model(batch)
            logits.append(y.numpy()); hidden.append(h.numpy())
        result[split+"_logits"] = np.concatenate(logits)
        result[split+"_hidden_mean"] = np.concatenate(hidden).mean(1)
    np.savez_compressed(OUT / (name+"-forward.npz"), **result)
    return result

def train_language_models(arrays, plan):
    setup()
    initial = TinyLM()
    torch.save(initial.state_dict(), OUT / "initial-weights.pt")
    initial_arrays = save_forward(initial, arrays, "initial", False)
    models, histories = {}, {}
    for route, conditioned in [("base", False), ("conditional", True)]:
        model = copy.deepcopy(initial)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
        history = [dict(step=0, train_nll=teacher_metrics(model, arrays["train"], conditioned),
                        dev_nll=teacher_metrics(model, arrays["dev"], conditioned))]
        for step, indices in enumerate(plan, 1):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for(model, arrays["train"][indices], conditioned)
            loss.backward()
            grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            optimizer.step()
            if step % 100 == 0 or step == len(plan):
                row = dict(step=step, batch_nll=float(loss.detach()), grad_norm_before_clip=grad_norm,
                           train_nll=teacher_metrics(model, arrays["train"], conditioned),
                           dev_nll=teacher_metrics(model, arrays["dev"], conditioned))
                history.append(row)
                print(route, json.dumps(row), flush=True)
        torch.save(model.state_dict(), OUT / (route+"-weights.pt"))
        save_forward(model, arrays, route, conditioned)
        models[route] = model.eval()
        histories[route] = history
    write_json("lm-training.json", histories)
    return models, histories

def train_finetunes(base, arrays, data, ft_plan):
    models, histories = {}, {}
    for style in [0, 1]:
        route = "finetune-" + str(style)
        model = copy.deepcopy(base)
        model.requires_grad_(True)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        subset = arrays["train"][data["ft_ids"][str(style)]]
        dev_match = arrays["dev"][[i for i,r in enumerate(data["records"]["dev"]) if r["style"] == style]]
        rows = []
        for step, pick in enumerate(ft_plan, 1):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for(model, subset[pick], False)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if step == 1 or step % 50 == 0 or step == len(ft_plan):
                row = dict(step=step, subset_nll=teacher_metrics(model, subset),
                           dev_nll_all_styles=teacher_metrics(model, arrays["dev"]),
                           dev_nll_matching_style=teacher_metrics(model, dev_match))
                rows.append(row)
                print(route, json.dumps(row), flush=True)
        models[route] = model.eval()
        histories[route] = rows
        torch.save(model.state_dict(), OUT/(route+"-weights.pt"))
        save_forward(model, {"test": arrays["test"]}, route)
    write_json("finetune-training.json", histories)
    return models, histories

@torch.no_grad()
def representations(model, arrays):
    out = {}
    for split, seq in arrays.items():
        full = input_for(seq, False)[:, :-1]  # include prompt and response, exclude EOS
        out[split] = torch.cat([model(x)[1].mean(1) for x in full.split(192)], 0)
    return out

def train_head(base, arrays, data):
    features = representations(base, arrays)
    torch.manual_seed(SEED + 3)
    head = nn.Linear(D_MODEL, 2)
    torch.save(head.state_dict(), OUT/"head-initial.pt")
    labels = {split: torch.tensor([r["style"] for r in rs]) for split, rs in data["records"].items()}
    optimizer = torch.optim.Adam(head.parameters(), lr=0.02)
    rows = []
    for step in range(1, HEAD_STEPS+1):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(head(features["train"]), labels["train"])
        loss.backward(); optimizer.step()
        if step == 1 or step % 50 == 0 or step == HEAD_STEPS:
            with torch.no_grad():
                row = {"step": step, "loss": float(loss.detach())}
                for split in features:
                    pred = head(features[split]).argmax(-1)
                    row[split+"_correct"] = int((pred == labels[split]).sum())
                    row[split+"_count"] = len(pred)
            rows.append(row); print("head", json.dumps(row), flush=True)
    head.eval().requires_grad_(False)
    torch.save(head.state_dict(), OUT/"head-final.pt")
    np.savez_compressed(OUT/"head-forward.npz",
                        **{k+"_features": v.numpy() for k,v in features.items()},
                        **{k+"_labels": v.numpy() for k,v in labels.items()},
                        **{k+"_logits": head(v).detach().numpy() for k,v in features.items()})
    write_json("head-training.json", rows)
    return head, rows

def load_model(route="base"):
    model = TinyLM()
    model.load_state_dict(torch.load(OUT/(route+"-weights.pt"), map_location="cpu", weights_only=True))
    return model.eval()

def load_head():
    head = nn.Linear(D_MODEL, 2)
    head.load_state_dict(torch.load(OUT/"head-final.pt", map_location="cpu", weights_only=True))
    return head.eval().requires_grad_(False)

def load_data():
    data = json.loads((OUT/"dataset.json").read_text(encoding="utf-8"))
    a = np.load(OUT/"data.npz")
    arrays = {k: torch.from_numpy(a[k]) for k in ["train","dev","test"]}
    return data, arrays, a["batch_indices"], a["ft_batch_indices"]

def config():
    return dict(seed=SEED, train_steps=TRAIN_STEPS, ft_steps=FT_STEPS, head_steps=HEAD_STEPS,
                batch=BATCH, d_model=D_MODEL, heads=HEADS, layers=LAYERS, ff=FF, max_len=MAX_LEN,
                vocab=len(VOCAB), lm_parameters=sum(p.numel() for p in TinyLM().parameters()),
                head_parameters=D_MODEL*2+2, optimizer="Adam; base/conditional lr .003; FT .001; head .02",
                initialization="base and conditional identical; two FT models start from final base",
                evaluation="fixed final endpoints; dev loss recorded every 100 base updates; test forward saved after final update",
                head_monitoring="train/dev/test accuracy logged every 50 steps; fixed step 400 retained",
                head_data="mean final hidden state of question+reply (EOS excluded); fixed base; training split only",
                pytorch=torch.__version__, numpy=np.__version__, device="CPU")
