"""ML2021 HW5 的小型可執行例子：21 組自建英中句子與原始 cell 行為核對。
執行：python experiments/machine_translation_workshop.py --threads 2 --steps 300
需要 PyTorch、SentencePiece、SacreBLEU。資料在本檔產生；輸出寫到 experiments/output/。
"""
from __future__ import annotations

import argparse
import ast
import copy
import json
import math
import random
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import sentencepiece as spm
import sacrebleu
from sacrebleu.metrics import BLEU
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

BOS, PAD, EOS, UNK = 0, 1, 2, 3
SPECIALS = ["<s>", "<pad>", "</s>", "<unk>"]


def demo_rows():
    rows = []
    for en_sub, zh_sub in [("i", "我"), ("you", "你"), ("we", "我們")]:
        for en_v, zh_v in [("like", "喜歡"), ("see", "看見")]:
            for en_n, zh_n in [("cats", "貓"), ("dogs", "狗"), ("birds", "鳥")]:
                rows.append({"id": len(rows), "en": f"{en_sub} {en_v} {en_n} .",
                             "zh": f"{zh_sub}{zh_v}{zh_n}。"})
    for en_n, zh_n in [("cats", "貓"), ("dogs", "狗"), ("birds", "鳥")]:
        rows.append({"id": len(rows), "en": f"{en_n} are cute .", "zh": f"{zh_n}很可愛。"})
    valid_ids = {2, 7, 15, 20}
    for row in rows:
        row["split"] = "valid" if row["id"] in valid_ids else "train"
    return rows


def train_tokenizer(rows, out):
    corpus = [r[lang] for r in rows if r["split"] == "train" for lang in ("en", "zh")]
    prefix = out / "demo_spm"
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(corpus), model_prefix=str(prefix),
        vocab_size=64, model_type="unigram", character_coverage=1.0,
        normalization_rule_name="nmt_nfkc_cf", hard_vocab_limit=False,
        shuffle_input_sentence=False, num_threads=2, minloglevel=2,
    )
    processor = spm.SentencePieceProcessor(model_file=str(prefix) + ".model")
    counts = Counter(piece for line in corpus for piece in processor.encode(line, out_type=str))
    symbols = SPECIALS + sorted((p for p in counts if p not in SPECIALS),
                                key=lambda p: (-counts[p], p))
    # Fairseq 的詞彙字典預設補成 8 的倍數；這裡沿相同規則建立小字典。
    while len(symbols) % 8:
        symbols.append(f"madeupword{len(symbols):04d}")
    vocab = {piece: i for i, piece in enumerate(symbols)}
    (out / "dictionary.json").write_text(
        json.dumps({"symbols": symbols, "special_ids": dict(zip(SPECIALS, range(4))),
                    "fitted_rows": [r["id"] for r in rows if r["split"] == "train"]},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return processor, symbols, vocab


def encode(text, processor, vocab):
    return [vocab.get(p, UNK) for p in processor.encode(text, out_type=str)] + [EOS]


def collate(rows, processor, vocab, source_lang="en", target_lang="zh"):
    if not rows:
        raise ValueError("batch 必須至少有一筆資料")
    src = [torch.tensor(encode(r[source_lang], processor, vocab)) for r in rows]
    tgt = [torch.tensor(encode(r[target_lang], processor, vocab)) for r in rows]
    previous = [torch.cat((torch.tensor([EOS]), y[:-1])) for y in tgt]
    source = pad_sequence(src, batch_first=True, padding_value=PAD)
    target = pad_sequence(tgt, batch_first=True, padding_value=PAD)
    return {
        "ids": [r["id"] for r in rows],
        "src": source,
        "lengths": torch.tensor([len(x) for x in src]),
        "target": target,
        "previous": pad_sequence(previous, batch_first=True, padding_value=PAD),
        "ntokens": int(target.ne(PAD).sum()),
    }


class TinyTranslator(nn.Module):
    """縮小的雙向 GRU + 原作業形式的 decoder-embedding attention；右側 padding。"""
    def __init__(self, vocab_size, embed_dim=32, hidden_dim=32):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, embed_dim=embed_dim, hidden_dim=hidden_dim)
        self.src_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD)
        self.tgt_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD)
        self.encoder = nn.GRU(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.query_projection = nn.Linear(embed_dim, 2 * hidden_dim, bias=False)
        self.context_projection = nn.Linear(embed_dim + 2 * hidden_dim, embed_dim, bias=False)
        self.decoder = nn.GRU(embed_dim, 2 * hidden_dim, batch_first=True)
        self.output_projection = nn.Linear(2 * hidden_dim, embed_dim)

    def encode(self, src, lengths):
        embedded = self.src_embedding(src)
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True,
                                      enforce_sorted=False)
        memory, hidden = self.encoder(packed)
        memory, _ = pad_packed_sequence(memory, batch_first=True, total_length=src.size(1))
        hidden = torch.cat((hidden[0], hidden[1]), dim=-1).unsqueeze(0)
        return memory, hidden, src.eq(PAD)

    def decode(self, previous, encoded):
        memory, hidden, source_padding = encoded
        embedded = self.tgt_embedding(previous)
        scores = torch.bmm(self.query_projection(embedded), memory.transpose(1, 2))
        scores = scores.masked_fill(source_padding.unsqueeze(1), float("-inf"))
        weights = scores.softmax(-1)
        context = torch.bmm(weights, memory)
        decoder_input = torch.tanh(self.context_projection(torch.cat((context, embedded), -1)))
        output, _ = self.decoder(decoder_input, hidden)
        logits = F.linear(self.output_projection(output), self.tgt_embedding.weight)
        return logits, weights

    def forward(self, src, lengths, previous):
        return self.decode(previous, self.encode(src, lengths))


def loss_sum(logits, target, smoothing=0.1):
    logp = F.log_softmax(logits, dim=-1)
    nll = -logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    uniform_loss = -logp.mean(-1)
    per_token = (1 - smoothing) * nll + smoothing * uniform_loss
    valid = target.ne(PAD)
    return per_token.masked_select(valid).sum(), int(valid.sum())


@torch.no_grad()
def evaluate(model, batches):
    model.eval()
    total_loss = total_tokens = correct = 0
    for batch in batches:
        logits, _ = model(batch["src"], batch["lengths"], batch["previous"])
        summed, n = loss_sum(logits, batch["target"])
        total_loss += summed.item()
        total_tokens += n
        correct += int(((logits.argmax(-1) == batch["target"]) & batch["target"].ne(PAD)).sum())
    return {"loss_per_token": total_loss / total_tokens, "tokens": total_tokens,
            "teacher_forced_accuracy": correct / total_tokens}


def noam_rate(step, d_model=256, factor=2.0, warmup=4000):
    if step == 0:
        return 0.0
    return factor * d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)


@torch.no_grad()
def generate(model, src, lengths, beam_size=1, max_new_tokens=32, length_penalty=1.0):
    """單句教學 beam：存活前綴按累積 log p 篩選；完成句以長度正規化分數排序。"""
    if src.size(0) != 1:
        raise ValueError("此教學解碼器一次處理一句")
    model.eval()
    encoded = model.encode(src, lengths)
    active, finished = [([EOS], 0.0)], []
    for _ in range(max_new_tokens):
        candidates = []
        for prefix, score in active:
            logits, _ = model.decode(torch.tensor([prefix]), encoded)
            logp = logits[0, -1].log_softmax(-1)
            logp[PAD] = logp[BOS] = float("-inf")
            values, indices = logp.topk(min(beam_size, logp.numel() - 2))
            for value, token in zip(values.tolist(), indices.tolist()):
                candidate = (prefix + [token], score + value)
                if token == EOS:
                    finished.append(candidate)
                else:
                    candidates.append(candidate)
        active = sorted(candidates, key=lambda x: x[1], reverse=True)[:beam_size]
        finished = sorted(finished, key=lambda x: x[1] / (len(x[0]) - 1) ** length_penalty,
                          reverse=True)[:beam_size]
        if not active:
            break
    pool = finished if finished else active
    tokens, score = max(pool, key=lambda x: x[1] / (len(x[0]) - 1) ** length_penalty)
    return {"tokens": tokens[1:], "log_probability": score,
            "normalized_score": score / (len(tokens) - 1) ** length_penalty,
            "ended_with_eos": tokens[-1] == EOS}


def decode_tokens(ids, processor, symbols):
    pieces = [symbols[i] for i in ids if i not in (BOS, PAD, EOS)]
    return processor.decode(pieces)


def restore_prediction_order(rows, expected_ids, outfile):
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("預測有重複 id")
    if len(expected_ids) != len(set(expected_ids)) or set(ids) != set(expected_ids):
        raise ValueError("預測 id 與原始資料不一致")
    lookup = {r["id"]: r["hypothesis"] for r in rows}
    ordered = [lookup[i] for i in expected_ids]
    if any("\n" in line or "\r" in line for line in ordered):
        raise ValueError("一筆譯文必須維持一行")
    Path(outfile).write_text("".join(line + "\n" for line in ordered), encoding="utf-8")
    return ordered


def source_cell_checks():
    """只執行已讀過的官方 class 定義；Fairseq base 用最小 nn.Module 介面接上。"""
    nb_path = Path("sources/code/ml2021-hw05-zh.ipynb")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))

    class EncoderBase(nn.Module):
        def __init__(self, dictionary):
            super().__init__()

    class DecoderBase(EncoderBase):
        def get_incremental_state(self, state, key):
            return state.get(key) if state is not None else None

        def set_incremental_state(self, state, key, value):
            if state is not None:
                state[key] = value

    class Dictionary:
        def pad(self):
            return PAD

        def __len__(self):
            return 24

    ns = {"torch": torch, "nn": nn, "F": F,
          "FairseqEncoder": EncoderBase, "FairseqIncrementalDecoder": DecoderBase}
    selected = {51: "RNNEncoder", 54: "AttentionLayer", 57: "RNNDecoder",
                68: "LabelSmoothedCrossEntropyCriterion", 70: "NoamOpt"}
    for index, name in selected.items():
        tree = ast.parse("".join(nb["cells"][index]["source"]))
        node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(nb_path) + f":cell{index}", "exec"), ns)

    torch.manual_seed(73)
    args = SimpleNamespace(encoder_embed_dim=8, encoder_ffn_embed_dim=6, encoder_layers=1,
                           decoder_embed_dim=8, decoder_ffn_embed_dim=12, decoder_layers=1,
                           dropout=0.0, share_decoder_input_output_embed=True)
    dictionary = Dictionary()
    encoder = ns["RNNEncoder"](args, dictionary, nn.Embedding(24, 8, padding_idx=PAD)).eval()
    decoder = ns["RNNDecoder"](args, dictionary, nn.Embedding(24, 8, padding_idx=PAD)).eval()
    alone = torch.tensor([[4, 5, EOS]])
    left_padded = torch.tensor([[PAD, PAD, PAD, 4, 5, EOS], [4, 6, 7, 8, 9, EOS]])
    right_padded = torch.tensor([[4, 5, EOS, PAD, PAD, PAD], [4, 6, 7, 8, 9, EOS]])
    lengths = torch.tensor([3, 6])
    previous = torch.tensor([[EOS, 10, 11]])

    def packed_encode(src, lens):
        packed = pack_padded_sequence(encoder.embed_tokens(src), lens, batch_first=True,
                                      enforce_sorted=False)
        packed_out, h = encoder.rnn(packed)
        memory, _ = pad_packed_sequence(packed_out, batch_first=False, total_length=src.size(1))
        return memory, encoder.combine_bidir(h, src.size(0)), src.eq(PAD).t()

    def first(out):
        return out[0][:, :1], out[1][:, :1], out[2][:, :1]

    with torch.no_grad():
        raw_single, raw_batch = encoder(alone), encoder(left_padded)
        fixed_single = packed_encode(alone, torch.tensor([3]))
        fixed_batch = packed_encode(right_padded, lengths)
        raw_logits = decoder(previous, raw_single)[0]
        raw_batch_logits = decoder(previous, first(raw_batch))[0]
        fixed_logits = decoder(previous, fixed_single)[0]
        fixed_batch_logits = decoder(previous, first(fixed_batch))[0]
        full, _ = decoder(previous, fixed_single)
        state, incremental = {}, []
        for t in range(previous.size(1)):
            incremental.append(decoder(previous[:, :t + 1], fixed_single, state)[0])
        incremental = torch.cat(incremental, dim=1)
        _, attention = decoder.attention(decoder.embed_tokens(previous).transpose(0, 1),
                                         fixed_batch[0][:, :1], fixed_batch[2][:, :1])
    padding = {
        "source_cells": [51, 54, 57], "source_hidden_shape": list(raw_single[1].shape),
        "alone_tokens": alone.tolist(), "left_padded_tokens": left_padded[0].tolist(),
        "raw_hidden_max_abs_difference": (raw_single[1] - first(raw_batch)[1]).abs().max().item(),
        "raw_logits_max_abs_difference": (raw_logits - raw_batch_logits).abs().max().item(),
        "packed_hidden_max_abs_difference": (fixed_single[1] - first(fixed_batch)[1]).abs().max().item(),
        "packed_logits_max_abs_difference": (fixed_logits - fixed_batch_logits).abs().max().item(),
        "attention_on_padding_max": attention[..., 3:].abs().max().item(),
        "attention_row_sums": attention.sum(-1).tolist(),
        "full_vs_incremental_logits_max_abs_difference": (full - incremental).abs().max().item(),
        "decoder_input_output_weight_tied": decoder.output_projection.weight is decoder.embed_tokens.weight,
    }
    assert padding["raw_hidden_max_abs_difference"] > 1e-5
    assert padding["packed_logits_max_abs_difference"] < 1e-6
    assert padding["attention_on_padding_max"] == 0
    assert padding["full_vs_incremental_logits_max_abs_difference"] < 1e-6

    logits = torch.tensor([[[0., 1., 2., -1., 3.], [1., 0., 2., 3., -2.], [4., 1., 0., 0., 0.]],
                           [[2., 0., -1., 3., 1.], [0., 1., 3., -1., 2.], [1., 2., 3., 0., -1.]]],
                          dtype=torch.float64)
    target = torch.tensor([[4, EOS, PAD], [3, 4, EOS]])
    criterion = ns["LabelSmoothedCrossEntropyCriterion"](0.1, ignore_index=PAD)
    original = criterion(logits.log_softmax(-1).reshape(-1, 5), target.reshape(-1))
    ours, ntokens = loss_sum(logits, target)
    torch_ce = F.cross_entropy(logits.reshape(-1, 5), target.reshape(-1),
                               ignore_index=PAD, label_smoothing=0.1, reduction="sum")
    extended_logits = torch.cat((logits, torch.randn(2, 2, 5, dtype=logits.dtype)), 1)
    extended_target = torch.cat((target, torch.full((2, 2), PAD)), 1)
    extended, extended_n = loss_sum(extended_logits, extended_target)
    assert torch.allclose(original, ours) and torch.allclose(ours, torch_ce)
    assert torch.allclose(extended, ours) and ntokens == extended_n == 5
    smoothing = {"source_cell": 68, "vocab_size": 5, "epsilon": 0.1,
                 "correct_class_target_probability": 0.92, "other_class_target_probability": 0.02,
                 "valid_tokens": ntokens, "loss_sum": ours.item(),
                 "loss_per_token": ours.item() / ntokens,
                 "source_minus_torch_ce": (original - torch_ce).abs().item(),
                 "extra_padding_loss_difference": (extended - ours).abs().item(),
                 "divide_by_all_slots": ours.item() / target.numel()}
    try:
        args.share_decoder_input_output_embed = False
        ns["RNNDecoder"](args, dictionary, nn.Embedding(24, 8, padding_idx=PAD))
        untied = "no error"
    except AttributeError as exc:
        untied = str(exc)
    return {"notebook_path": nb_path.as_posix(), "cells": selected,
            "padding_and_cache": padding, "smoothed_loss": smoothing,
            "untied_projection_branch": untied}


def adam_resume_check():
    p = nn.Parameter(torch.tensor([1.0], dtype=torch.float64))
    opt = torch.optim.AdamW([p], lr=0.1, betas=(0.9, 0.98), weight_decay=0.0)
    ((p - 3) ** 2).sum().backward()
    opt.step()
    saved_p, saved_opt = p.detach().clone(), copy.deepcopy(opt.state_dict())

    def next_value(restore_moments):
        q = nn.Parameter(saved_p.clone())
        qopt = torch.optim.AdamW([q], lr=0.1, betas=(0.9, 0.98), weight_decay=0.0)
        if restore_moments:
            qopt.load_state_dict(copy.deepcopy(saved_opt))
        ((q + 1) ** 2).sum().backward()
        qopt.step()
        return q.item()

    full, weights_only = next_value(True), next_value(False)
    return {"source_cell": 80, "after_first_step": saved_p.item(),
            "restore_weights_and_adam": full, "restore_weights_only": weights_only,
            "difference": abs(full - weights_only), "learning_rate_for_both": 0.1}


def toy_beam(beam_size):
    beams = [([], 0.0)]
    for _ in range(2):
        candidates = []
        for prefix, score in beams:
            if prefix and prefix[-1] == "EOS":
                candidates.append((prefix, score))
                continue
            probs = {"A": 0.6, "B": 0.4} if not prefix else (
                {"EOS": 0.6, "A": 0.4} if prefix[-1] == "A" else {"EOS": 0.95, "A": 0.05})
            candidates.extend((prefix + [token], score + math.log(p)) for token, p in probs.items())
        beams = sorted(candidates, key=lambda x: x[1], reverse=True)[:beam_size]
    tokens, score = beams[0]
    return {"tokens": tokens, "log_probability": score, "probability": math.exp(score)}


def bleu_checks():
    zh_metric = BLEU(tokenize="zh", smooth_method="exp", effective_order=False)
    example = zh_metric.corpus_score(["貓好可愛。"], [["貓咪真可愛。"]])
    metric = BLEU(tokenize="none", smooth_method="none", effective_order=False)
    hyps = ["a b c d e f g h", "x q r w"]
    refs = ["a b c d e f g h", "x y z w"]
    corpus = metric.corpus_score(hyps, [refs])
    per_sentence = [metric.corpus_score([h], [[r]]).score for h, r in zip(hyps, refs)]
    repetition = metric.corpus_score(["the the the the"], [["the cat is on the mat"]])
    return {
        "lecture_sentence": {"hypothesis": "貓好可愛。", "reference": "貓咪真可愛。",
                             "score": example.score, "counts": example.counts, "totals": example.totals,
                             "precisions": example.precisions, "bp": example.bp,
                             "hypothesis_length": example.sys_len, "reference_length": example.ref_len,
                             "signature": str(zh_metric.get_signature())},
        "corpus_vs_sentence_average": {"hypotheses": hyps, "references": refs,
                                      "corpus": corpus.score, "sentence_scores": per_sentence,
                                      "sentence_average": sum(per_sentence) / len(per_sentence),
                                      "signature": str(metric.get_signature())},
        "clipped_repetition": {"unigram_matches": repetition.counts[0],
                              "unigram_total": repetition.totals[0], "score": repetition.score},
    }


def gradient_accumulation_check(model, rows, processor, vocab):
    one, two = copy.deepcopy(model).eval(), copy.deepcopy(model).eval()
    by_length = sorted(rows, key=lambda r: len(encode(r["zh"], processor, vocab)))
    chosen = [by_length[0], by_length[-1]]
    batch = collate(chosen, processor, vocab)
    loss, n = loss_sum(one(batch["src"], batch["lengths"], batch["previous"])[0], batch["target"])
    (loss / n).backward()
    counts = []
    for row in chosen:
        micro = collate([row], processor, vocab)
        part, count = loss_sum(two(micro["src"], micro["lengths"], micro["previous"])[0],
                              micro["target"])
        counts.append(count)
        (part / n).backward()
    maximum = max((a.grad - b.grad).abs().max().item()
                  for a, b in zip(one.parameters(), two.parameters()) if a.grad is not None)
    assert maximum < 1e-5
    return {"microbatch_valid_tokens": counts, "combined_tokens": n,
            "combined_vs_accumulated_gradient_max_abs_difference": maximum,
            "example_batch_token_counts": [2, 8], "example_batch_means": [0.1, 1.1],
            "unweighted_batch_average": 0.6, "token_weighted_average": (2 * 0.1 + 8 * 1.1) / 10}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--output", default="experiments/output/machine-translation-workshop")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(73)
    random.seed(73)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rows = demo_rows()
    (out / "demo-data.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")
    processor, symbols, vocab = train_tokenizer(rows, out)
    train = [r for r in rows if r["split"] == "train"]
    valid = [r for r in rows if r["split"] == "valid"]
    train_batch, valid_batch = collate(train, processor, vocab), collate(valid, processor, vocab)
    model = TinyTranslator(len(symbols))
    accumulation = gradient_accumulation_check(model, train, processor, vocab)
    initial = evaluate(model, [train_batch])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0, betas=(0.9, 0.98), weight_decay=0.0001)
    curve = []
    for step in range(1, args.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(train_batch["src"], train_batch["lengths"], train_batch["previous"])
        summed, n = loss_sum(logits, train_batch["target"])
        loss = summed / n
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        rate = noam_rate(step, d_model=32, factor=0.3, warmup=30)
        for group in optimizer.param_groups:
            group["lr"] = rate
        optimizer.step()
        if step in (1, 30, 100, 200, args.steps):
            curve.append({"step": step, "loss_per_token": loss.item(), "learning_rate": rate})
            print(json.dumps({"phase": "tiny_train", **curve[-1]}), flush=True)
    final_train = evaluate(model, [train_batch])
    final_valid = evaluate(model, [valid_batch])
    translations = []
    for row in rows:
        batch = collate([row], processor, vocab)
        greedy = generate(model, batch["src"], batch["lengths"], beam_size=1)
        beam = generate(model, batch["src"], batch["lengths"], beam_size=3)
        translations.append({"id": row["id"], "split": row["split"], "source": row["en"],
                             "reference": row["zh"],
                             "hypothesis": decode_tokens(beam["tokens"], processor, symbols),
                             "greedy_hypothesis": decode_tokens(greedy["tokens"], processor, symbols),
                             "beam": beam, "greedy": greedy})
    metric = BLEU(tokenize="zh", smooth_method="exp", effective_order=False)
    for split, result in [("train", final_train), ("valid", final_valid)]:
        subset = [r for r in translations if r["split"] == split]
        result["bleu"] = metric.corpus_score([r["hypothesis"] for r in subset],
                                             [[r["reference"] for r in subset]]).score
        result["bleu_signature"] = str(metric.get_signature())
        result["sentences"] = len(subset)
    prediction_rows = [r for r in translations if r["split"] == "valid"][::-1]
    expected = [r["id"] for r in valid]
    ordered = restore_prediction_order(prediction_rows, expected, out / "prediction.txt")
    duplicate_rejected = False
    try:
        restore_prediction_order(prediction_rows + prediction_rows[:1], expected, out / "invalid.txt")
    except ValueError:
        duplicate_rejected = True
    source_checks = source_cell_checks()
    example = train[0]["en"]
    pieces = processor.encode(example, out_type=str)
    piece_ids = processor.encode(example, out_type=int)
    model_ids = [vocab.get(p, UNK) for p in pieces]
    checks = {
        "scope": "21 組自建英中短句；17 train、4 valid；CPU 小模型流程驗證。官方 398,066 句資料未加入此算例。",
        "environment": {"torch": torch.__version__, "sentencepiece": spm.__version__,
                        "sacrebleu": sacrebleu.__version__, "device": "cpu", "threads": args.threads},
        "dataset": {"rows": len(rows), "train_ids": [r["id"] for r in train],
                    "valid_ids": expected, "tokenizer_fitted_on": "train texts of both languages"},
        "tokenizer": {"sentencepiece_vocabulary_size": processor.get_piece_size(),
                      "model_dictionary_size": len(symbols), "example_text": example,
                      "pieces": pieces, "sentencepiece_ids": piece_ids, "model_dictionary_ids": model_ids,
                      "special_ids": dict(zip(SPECIALS, range(4)))},
        "teacher_forcing": {k: valid_batch[k].tolist() for k in ("src", "lengths", "target", "previous")},
        "shapes": {"source": list(valid_batch["src"].shape),
                   "target": list(valid_batch["target"].shape),
                   "logits": list(model(valid_batch["src"], valid_batch["lengths"],
                                        valid_batch["previous"])[0].shape),
                   "parameters": sum(p.numel() for p in model.parameters())},
        "initial_train": initial, "training_curve": curve,
        "final_train": final_train, "final_valid": final_valid,
        "source_notebook_checks": source_checks,
        "gradient_accumulation": accumulation,
        "optimizer_resume": adam_resume_check(),
        "noam_original_configuration": {str(s): noam_rate(s) for s in (0, 1, 4000, 16000)},
        "beam_hand_example": {"beam1": toy_beam(1), "beam2": toy_beam(2),
                             "equal_generated_length_including_eos": 2},
        "bleu": bleu_checks(),
        "output_order": {"iterator_ids": [r["id"] for r in prediction_rows], "expected_ids": expected,
                         "written_lines": ordered, "duplicate_ids_rejected": duplicate_rejected},
    }
    assert checks["beam_hand_example"]["beam1"]["tokens"] == ["A", "EOS"]
    assert checks["beam_hand_example"]["beam2"]["tokens"] == ["B", "EOS"]
    assert final_train["loss_per_token"] < initial["loss_per_token"]
    assert set(checks["dataset"]["train_ids"]).isdisjoint(expected)
    (out / "checks.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2) + "\n",
                                    encoding="utf-8")
    (out / "translations.json").write_text(json.dumps(translations, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": args.steps,
                "model_config": model.config, "symbols": symbols,
                "sentencepiece_path": (out / "demo_spm.model").as_posix(),
                "train_ids": checks["dataset"]["train_ids"], "valid_ids": expected,
                "torch_rng_state": torch.get_rng_state()}, out / "checkpoint.pt")
    print(json.dumps(checks, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
