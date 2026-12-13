"""2023 HW5: replay source helpers and prepare a declared TED subset."""
from __future__ import annotations
import ast, io, json, math, random
from pathlib import Path
from typing import Optional
import numpy as np
import torch
from torch import nn
import sentencepiece as spm
ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "sources/notebooks/ml2023-hw05-zhengjie9510.ipynb"
REF = ROOT / "sources/code/ml2023-hw05-reference"
PAD, EOS, BOS, UNK = 1, 2, 0, 3

def save_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

def source_helpers():
    """Execute only the named definitions, preserving their original bodies."""
    nb = json.loads(NB.read_text(encoding="utf-8"))
    scope = {"torch": torch, "nn": nn, "math": math, "Optional": Optional}
    for index, names in [(63, {"LabelSmoothedCrossEntropyCriterion"}),
                          (65, {"get_rate"}), (66, {"NoamOpt"})]:
        tree = ast.parse("".join(nb["cells"][index]["source"]))
        nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(NB) + f":cell{index}", "exec"), scope)
    text = (REF / "fairseq__modules__sinusoidal_positional_embedding.py").read_text(encoding="utf-8")
    cls = next(n for n in ast.parse(text).body if isinstance(n, ast.ClassDef))
    node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "get_embedding")
    node.decorator_list = []
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), "fairseq:get_embedding", "exec"), scope)
    text = (REF / "fairseq__utils.py").read_text(encoding="utf-8")
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "make_positions")
    exec(compile(ast.Module(body=[node], type_ignores=[]), "fairseq:make_positions", "exec"), scope)
    return scope

HELPERS = source_helpers()
OriginalCriterion = HELPERS["LabelSmoothedCrossEntropyCriterion"]
OriginalNoamOpt = HELPERS["NoamOpt"]
get_rate = HELPERS["get_rate"]
position_table = HELPERS["get_embedding"]
make_positions = HELPERS["make_positions"]

def default_settings():
    return dict(selection_seed=202305, seed=202305, train_count=256, valid_count=64,
                vocab_size=2048, d_model=64, heads=4, layers=2, ffn_dim=128,
                dropout=0.1, updates=600, micro_batch=8, accum_steps=2,
                smoothing=0.1, clip_norm=1.0, factor=0.1, warmup=40,
                constant_rate=0.1 / math.sqrt(64 * 40), cpu_threads=2,
                validation_every=100, max_generated_tokens=64)

def prepare_data(output, settings):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    candidates = {"train": [], "valid": []}
    data_path = ROOT / "assets/materials/ml2023-hw05/clean-pairs.jsonl"
    with data_path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if 3 <= row["en_length"] <= 12 and 4 <= row["zh_length"] <= 40:
                candidates[row["split"]].append(row)
    rng = random.Random(settings["selection_seed"])
    selected = {}
    for split in ("train", "valid"):
        selected[split] = sorted(rng.sample(candidates[split], settings[f"{split}_count"]), key=lambda r: r["raw_id"])
    corpus = output / "tokenizer-train.txt"
    corpus.write_text("\n".join(r[lang] for r in selected["train"] for lang in ("en", "zh")) + "\n", encoding="utf-8")
    prefix = output / "ted-unigram"
    model_writer = io.BytesIO()
    # The C++ file opener in this Windows build rejects the Chinese project path.
    # Pass Python strings and serialized model bytes; Path handles the real filenames.
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(corpus.read_text(encoding="utf-8").splitlines()),
        model_writer=model_writer,
        vocab_size=settings["vocab_size"], model_type="unigram", character_coverage=1.0,
        normalization_rule_name="nmt_nfkc_cf", shuffle_input_sentence=False,
        input_sentence_size=0, num_threads=1, hard_vocab_limit=False,
        bos_id=BOS, pad_id=PAD, eos_id=EOS, unk_id=UNK, minloglevel=2)
    model_bytes = model_writer.getvalue()
    Path(str(prefix) + ".model").write_bytes(model_bytes)
    sp = spm.SentencePieceProcessor(model_proto=model_bytes)
    Path(str(prefix) + ".vocab").write_text(
        "\n".join(f"{sp.id_to_piece(i)}\t{sp.get_score(i)}" for i in range(sp.get_piece_size())) + "\n",
        encoding="utf-8")
    for split in selected:
        for row in selected[split]:
            row["src"] = sp.encode(row["en"], out_type=int) + [EOS]
            row["tgt"] = sp.encode(row["zh"], out_type=int) + [EOS]
            row["normalized_reference"] = sp.decode(row["tgt"][:-1])
            row["source_pieces"] = sp.encode(row["en"], out_type=str)
            row["target_pieces"] = sp.encode(row["zh"], out_type=str)
    info = {
        "selection_seed": settings["selection_seed"],
        "eligible_counts": {s: len(r) for s,r in candidates.items()},
        "selected_counts": {s: len(r) for s,r in selected.items()},
        "vocab_size_actual": sp.get_piece_size(),
        "tokenizer_fit": "selected training pairs only, both languages",
        "special_ids": {"bos": sp.bos_id(), "pad": sp.pad_id(), "eos": sp.eos_id(), "unk": sp.unk_id()},
        "split_token_counts": {s: {"source": sum(len(r["src"]) for r in rows),
                                 "target_including_eos": sum(len(r["tgt"]) for r in rows),
                                 "source_unk": sum(r["src"].count(UNK) for r in rows),
                                 "target_unk": sum(r["tgt"].count(UNK) for r in rows),
                                 "max_source": max(len(r["src"]) for r in rows),
                                 "max_target": max(len(r["tgt"]) for r in rows)}
                               for s,rows in selected.items()},
        "rows": selected,
    }
    save_json(output / "data.json", info)
    return selected, sp, info

def collate(rows):
    src = nn.utils.rnn.pad_sequence([torch.tensor(r["src"]) for r in rows], batch_first=True, padding_value=PAD)
    target = nn.utils.rnn.pad_sequence([torch.tensor(r["tgt"]) for r in rows], batch_first=True, padding_value=PAD)
    prev = torch.full_like(target, PAD)
    for i, row in enumerate(rows):
        prev[i, :len(row["tgt"])] = torch.tensor([EOS] + row["tgt"][:-1])
    return src, prev, target

def run_mechanics(output, settings):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    source = json.loads((ROOT / "sources/notes/ml2023-hw05-data-replay-20261112.json").read_text(encoding="utf-8"))
    # A real optimizer step through the archived Noam wrapper, including its factor.
    p = nn.Parameter(torch.tensor(1.0))
    opt = OriginalNoamOpt(256, 2, 4000, torch.optim.SGD([p], lr=0))
    original_rates = []
    for step in [0, 1, 1000, 4000, 8000]:
        original_rates.append({"step": step, "completed_formula": opt.rate(step),
                               "video_constant_inside_get_rate": 0 if step == 0 else 2 * 0.001})
    p.grad = torch.tensor(1.0); opt.step()
    original_first_step = {"step": opt._step, "lr": opt._rate, "parameter": p.item()}
    logits = torch.tensor([[2.0, 0.0, -1.0, 1.0], [0.5, -0.5, 1.5, 0.0]], dtype=torch.float64)
    target = torch.tensor([2, PAD])
    criterion = OriginalCriterion(settings["smoothing"], ignore_index=PAD)
    loss = criterion(torch.log_softmax(logits, dim=-1), target)
    mass = [settings["smoothing"]/4] * 4; mass[2] += 1-settings["smoothing"]
    manual = -(torch.tensor(mass,dtype=torch.float64) * torch.log_softmax(logits[0], dim=-1)).sum()
    weights = position_table(1026, 256, PAD)
    normalized = torch.nn.functional.normalize(weights, dim=-1)
    similarity = normalized @ normalized.T
    tokens = torch.tensor([[PAD, 5, 7, EOS, PAD], [8, 9, EOS, PAD, PAD]])
    positions = make_positions(tokens, PAD)
    # A single total-token mean versus the unweighted mean of two microbatch means.
    first, second = [2.0, 4.0], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    norms = []
    for gradient, count in [([3.0, 4.0], 1), ([30.0, 40.0], 10)]:
        v=nn.Parameter(torch.zeros(2)); v.grad=torch.tensor(gradient)/count
        before=float(nn.utils.clip_grad_norm_([v], settings["clip_norm"]))
        norms.append({"summed_gradient": gradient, "token_count": count, "preclip_norm":before,
                      "postclip_gradient":v.grad.tolist(),"postclip_norm":float(v.grad.norm())})
    result={"settings":settings,"source_data_counts":{k:source[k] for k in ["raw_counts","clean_counts","classification","split_counts","test","mono_lines"]},
            "original_rates":original_rates,"original_first_step":original_first_step,
            "smoothing":{"logits":logits.tolist(),"target":target.tolist(),"q":mass,"original_loss":float(loss),"manual_loss":float(manual)},
            "positions":{"table_shape":list(weights.shape),"input_tokens":tokens.tolist(),"indices":positions.tolist(),
                         "pad_similarity":float(similarity[PAD,PAD]),"similarity_p2_p3":float(similarity[2,3]),
                         "lag24":float(similarity[2,26]),"lag25":float(similarity[2,27])},
            "token_average":{"batch_token_counts":[2,6],"batch_loss_sums":[sum(first),sum(second)],
                             "all_token_mean":sum(first+second)/8,"mean_of_batch_means":(sum(first)/2+sum(second)/6)/2},
            "clipping_examples":norms}
    np.savez(output/"mechanics-arrays.npz",positions=weights.numpy(),similarity=similarity.numpy())
    save_json(output/"mechanics.json",result)
    return result

if __name__ == "__main__":
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument("--output",required=True);args=ap.parse_args()
    s=default_settings();run_mechanics(args.output,s);prepare_data(args.output,s)
