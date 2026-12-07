"""2020 HW4: word embeddings, LSTM, BOW and self-training.

Inputs are the three text files linked inside the official RNN Colab.
The experiment command writes its selected source rows, learning curves and
per-example predictions beside the saved models.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

PAIR = [
    "today is a good day, but it is hot",
    "today is hot, but it is a good day",
]


def tokenize(text):
    """Keep punctuation as separate tokens, including each sentence's comma."""
    return re.findall(r"\w+|[^\w\s]", text.lower(), flags=re.UNICODE)


def seed_everything(seed=2020):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)


def read_labeled(path):
    rows = []
    with Path(path).open(encoding="utf-8-sig") as f:
        for i, line in enumerate(f):
            label, text = line.rstrip("\r\n").split("+++$+++", 1)
            rows.append({"row": i, "text": text.strip(), "label": int(label)})
    return rows


def read_unlabeled(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        return [{"row": i, "text": s.rstrip("\r\n")} for i, s in enumerate(f)]


def read_testing(path):
    rows = []
    with Path(path).open(encoding="utf-8-sig") as f:
        header = next(f).strip()
        if header != "id,text":
            raise ValueError("testing data must start with id,text")
        for line in f:
            ident, text = line.rstrip("\r\n").split(",", 1)
            rows.append({"id": ident, "text": text})
    return rows


def prepare_rows(labeled_path, unlabeled_path, train_n, valid_n, unlabeled_n, seed):
    rows = read_labeled(labeled_path)
    rng = random.Random(seed)
    buckets = [[r for r in rows if r["label"] == y] for y in (0, 1)]
    for b in buckets:
        rng.shuffle(b)
    # One fixed validation set is shared by every comparison.
    valid = buckets[0][:valid_n // 2] + buckets[1][:valid_n - valid_n // 2]
    held_text = {r["text"] for r in valid}
    train = []
    for y, b in enumerate(buckets):
        count = train_n // 2 if y == 0 else train_n - train_n // 2
        candidates = [r for r in b if r["text"] not in held_text]
        train.extend(candidates[:count])
    if len(train) != train_n or len(valid) != valid_n:
        raise ValueError("requested split is larger than the available examples")
    rng.shuffle(train)
    rng.shuffle(valid)
    excluded = held_text | {r["text"] for r in train}
    unlabel = read_unlabeled(unlabeled_path)
    rng.shuffle(unlabel)
    unlabel = [r for r in unlabel if r["text"] not in excluded][:unlabeled_n]
    return train, valid, unlabel


def make_embedding(train, unlabel, dim=64, seed=2020):
    from gensim.models import Word2Vec
    corpus = [tokenize(r["text"]) for r in train + unlabel]
    w2v = Word2Vec(
        corpus, vector_size=dim, window=5, min_count=2,
        workers=1, epochs=8, sg=1, seed=seed,
    )
    words = ["<PAD>", "<UNK>"] + w2v.wv.index_to_key
    vocab = {w: i for i, w in enumerate(words)}
    matrix = torch.zeros(len(words), dim)
    matrix[2:] = torch.from_numpy(w2v.wv.vectors.copy())
    matrix[1] = matrix[2:].mean(0)
    nearest = {
        w: [(a, float(b)) for a, b in w2v.wv.most_similar(w, topn=5)]
        for w in ["good", "bad", "love", "hate", "happy", "sad"]
        if w in w2v.wv
    }
    return vocab, matrix, nearest


class SentenceDataset(Dataset):
    def __init__(self, rows, vocab, max_len=20, bow=False):
        self.rows, self.vocab = rows, vocab
        self.max_len, self.bow = max_len, bow

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        tokens = tokenize(row["text"])
        if self.bow:
            x = torch.zeros(len(self.vocab), dtype=torch.float32)
            for token in tokens:
                j = self.vocab.get(token)
                if j is not None:
                    x[j] += 1
            length = len(tokens)
        else:
            ids = [self.vocab.get(t, 1) for t in tokens[:self.max_len]]
            if not ids:
                ids = [1]
            length = len(ids)
            x = torch.zeros(self.max_len, dtype=torch.long)
            x[:length] = torch.tensor(ids)
        return x, length, float(row.get("label", 0)), float(row.get("weight", 1))


class SentimentLSTM(nn.Module):
    def __init__(self, matrix, hidden=64, freeze=True, readout="length", dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(
            matrix.clone(), freeze=freeze, padding_idx=0
        )
        self.lstm = nn.LSTM(matrix.shape[1], hidden, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)
        self.readout = readout

    def forward(self, ids, lengths):
        outputs, _ = self.lstm(self.embedding(ids))
        if self.readout == "padded":
            last = outputs[:, -1, :]
        else:
            last = outputs[torch.arange(len(ids), device=ids.device), lengths - 1]
        return self.head(self.dropout(last)).squeeze(-1)


class BowDNN(nn.Module):
    def __init__(self, vocab_size, hidden=64, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(vocab_size, hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, 1),
        )

    def forward(self, x, lengths):
        return self.net(x).squeeze(-1)


def build_model(config, matrix=None):
    if config["kind"] == "bow":
        return BowDNN(config["vocab_size"], config["hidden"], config["dropout"])
    if matrix is None:
        matrix = torch.zeros(config["vocab_size"], config["embedding_dim"])
    return SentimentLSTM(
        matrix, config["hidden"], config["freeze"],
        config["readout"], config["dropout"]
    )


def loader(rows, vocab, config, shuffle=False, seed=2020):
    dataset = SentenceDataset(
        rows, vocab, config["max_len"], config["kind"] == "bow"
    )
    return DataLoader(
        dataset, batch_size=config["batch_size"], shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed), num_workers=0,
    )


@torch.inference_mode()
def predict(model, rows, vocab, config):
    model.eval()
    probabilities = []
    for x, lengths, _, _ in loader(rows, vocab, config):
        probabilities.extend(torch.sigmoid(model(x, lengths)).tolist())
    return np.array(probabilities, dtype=np.float64)


def evaluate(model, rows, vocab, config):
    p = predict(model, rows, vocab, config)
    y = np.array([r["label"] for r in rows])
    clipped = np.clip(p, 1e-7, 1 - 1e-7)
    loss = -(y * np.log(clipped) + (1 - y) * np.log(1 - clipped)).mean()
    return {
        "loss": float(loss), "accuracy": float(((p >= 0.5) == y).mean()),
        "correct": int(((p >= 0.5) == y).sum()), "n": len(y),
    }


def save_checkpoint(path, model, vocab, config, epoch, metrics):
    torch.save(
        {"state_dict": model.state_dict(), "vocab": vocab, "config": config,
         "epoch": epoch, "validation": metrics},
        path,
    )


def load_checkpoint(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(saved["config"])
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return model, saved["vocab"], saved["config"], saved


def fit(name, model, train, valid, vocab, config, out, epochs,
        seed=2020, steps_per_epoch=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dl = loader(train, vocab, config, shuffle=True, seed=seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    criterion = nn.BCEWithLogitsLoss(reduction="none")
    history, best, best_epoch = [], -1, 0
    started = time.perf_counter()
    total_steps = 0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, total_n, correct = 0.0, 0, 0
        iterator = iter(dl)
        for _ in range(steps_per_epoch or len(dl)):
            try:
                x, lengths, y, weight = next(iterator)
            except StopIteration:
                iterator = iter(dl)
                x, lengths, y, weight = next(iterator)
            y, weight = y.float(), weight.float()
            optimizer.zero_grad()
            logits = model(x, lengths)
            loss = (criterion(logits, y) * weight).mean()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
            total_n += len(y)
            correct += int(((logits.detach() >= 0) == y.bool()).sum())
            total_steps += 1
        val = evaluate(model, valid, vocab, config)
        item = {
            "epoch": epoch, "train_loss": total_loss / total_n,
            "train_accuracy": correct / total_n, "validation": val,
            "steps": total_steps,
        }
        history.append(item)
        print(name, epoch, "valid", round(val["accuracy"], 4), flush=True)
        if val["accuracy"] > best:
            best, best_epoch = val["accuracy"], epoch
            save_checkpoint(out / (name + ".pt"), model, vocab, config, epoch, val)
        (out / (name + "-history.json")).write_text(
            json.dumps(history, indent=2), encoding="utf-8"
        )
    model, _, _, saved = load_checkpoint(out / (name + ".pt"))
    p = predict(model, valid, vocab, config)
    predictions = [
        {"row": r["row"], "text": r["text"], "label": r["label"],
         "probability": float(prob), "prediction": int(prob >= 0.5)}
        for r, prob in zip(valid, p)
    ]
    (out / (name + "-validation.json")).write_text(
        json.dumps(predictions, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    result = {
        "name": name, "config": config, "best_epoch": best_epoch,
        "best_validation": saved["validation"], "history": history,
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters()
                                    if p.requires_grad),
        "train_examples": len(train), "optimizer_steps": total_steps,
        "seconds": time.perf_counter() - started,
    }
    return model, result


def bow_vocab(train, max_words=1200):
    counts = Counter(t for r in train for t in tokenize(r["text"]))
    return {word: i for i, (word, _) in enumerate(counts.most_common(max_words))}


def base_config(vocab, matrix, kind="lstm"):
    return {
        "kind": kind, "vocab_size": len(vocab), "embedding_dim": matrix.shape[1],
        "hidden": 64, "max_len": 20, "freeze": True, "readout": "length",
        "batch_size": 128, "dropout": 0.3, "lr": 0.001,
        "tokenizer": "lowercase; Unicode words and individual punctuation",
        "positive_label": 1,
    }


def run_experiment(data_dir, out, train_n=6000, valid_n=2000,
                   unlabeled_n=12000, epochs=7, seed=2020):
    seed_everything(seed)
    data_dir, out = Path(data_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    train, valid, unlabel = prepare_rows(
        data_dir / "training_label.txt", data_dir / "training_nolabel.txt",
        train_n, valid_n, unlabeled_n, seed,
    )
    selection = {
        "seed": seed, "training_rows": [r["row"] for r in train],
        "validation_rows": [r["row"] for r in valid],
        "unlabeled_rows": [r["row"] for r in unlabel],
    }
    (out / "selection.json").write_text(json.dumps(selection), encoding="utf-8")
    vocab, matrix, nearest = make_embedding(train, unlabel, seed=seed)
    torch.save({"vocab": vocab, "matrix": matrix}, out / "initial-embedding.pt")
    (out / "embedding-neighbors.json").write_text(
        json.dumps(nearest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    runs, models = [], {}
    settings = [
        ("lstm-padded", "padded", True),
        ("lstm-length", "length", True),
        ("lstm-tuned", "length", False),
    ]
    for name, readout, freeze in settings:
        seed_everything(seed)
        config = base_config(vocab, matrix)
        config.update(readout=readout, freeze=freeze)
        model = build_model(config, matrix)
        model, result = fit(name, model, train, valid, vocab, config,
                            out, epochs, seed)
        runs.append(result)
        models[name] = (model, vocab, config)
    bv = bow_vocab(train)
    seed_everything(seed)
    bc = base_config(bv, matrix, kind="bow")
    bm, br = fit("bow-dnn", build_model(bc), train, valid, bv, bc,
                 out, epochs, seed)
    runs.append(br)
    models["bow-dnn"] = (bm, bv, bc)

    teacher, _, tc = models["lstm-tuned"]
    probs = predict(teacher, unlabel, vocab, tc)
    pseudo = [
        {**r, "label": int(p > 0.8), "weight": 0.3, "probability": float(p)}
        for r, p in zip(unlabel, probs) if p > 0.8 or p < 0.2
    ]
    (out / "pseudo-labels.json").write_text(
        json.dumps(pseudo, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    semi_epochs = 3
    steps = math.ceil((len(train) + len(pseudo)) / tc["batch_size"])
    for name, training_rows in [
        ("lstm-continue", train),
        ("lstm-self-training", train + pseudo),
    ]:
        seed_everything(seed + 1)
        model = copy.deepcopy(teacher)
        model, result = fit(
            name, model, training_rows, valid, vocab, tc, out,
            semi_epochs, seed + 1, steps_per_epoch=steps,
        )
        runs.append(result)
        models[name] = (model, vocab, tc)

    paired = {}
    pair_rows = [{"text": text} for text in PAIR]
    for name, (model, v, config) in models.items():
        pp = predict(model, pair_rows, v, config)
        paired[name] = [float(v) for v in pp]
    original_tokens = [s.split(" ") for s in PAIR]
    normalized_tokens = [tokenize(s) for s in PAIR]
    report = {
        "seed": seed, "train_n": len(train), "valid_n": len(valid),
        "unlabeled_n": len(unlabel), "embedding_vocabulary": len(vocab),
        "embedding": {
            "algorithm": "skip-gram", "dimension": matrix.shape[1],
            "window": 5, "min_count": 2, "epochs": 8,
            "corpus": "selected training and unlabeled rows",
        },
        "runs": runs,
        "pseudo": {
            "positive": sum(r["label"] == 1 for r in pseudo),
            "negative": sum(r["label"] == 0 for r in pseudo),
            "selected": len(pseudo), "pool": len(unlabel),
            "positive_threshold": 0.8, "negative_threshold": 0.2,
            "pseudo_loss_weight": 0.3, "epochs": semi_epochs,
            "matched_steps_per_epoch": steps,
        },
        "report_sentences": PAIR, "paired_probabilities": paired,
        "pair_token_counts_equal": Counter(normalized_tokens[0]) == Counter(normalized_tokens[1]),
        "raw_space_token_counts_equal": Counter(original_tokens[0]) == Counter(original_tokens[1]),
        "validation_lengths": {
            "longer_than_20": sum(len(tokenize(r["text"])) > 20 for r in valid),
            "max": max(len(tokenize(r["text"])) for r in valid),
        },
        "python": __import__("sys").version.split()[0],
        "torch": str(torch.__version__),
        "gensim": __import__("gensim").__version__,
    }
    (out / "results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "runs": [(r["name"], r["best_validation"]["accuracy"]) for r in runs],
        "pseudo": report["pseudo"], "paired": paired,
    }, ensure_ascii=False), flush=True)
    return report


def write_predictions(checkpoint, testing_path, output_path):
    seed_everything()
    model, vocab, config, _ = load_checkpoint(checkpoint)
    rows = read_testing(testing_path)
    probabilities = predict(model, rows, vocab, config)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "label"])
        writer.writerows((r["id"], int(p >= 0.5)) for r, p in zip(rows, probabilities))
    print(json.dumps({"rows": len(rows), "output": str(output_path)}), flush=True)


def train_command(args):
    seed_everything(args.seed)
    out = Path(args.output).parent
    out.mkdir(parents=True, exist_ok=True)
    train, valid, unlabel = prepare_rows(
        args.labeled, args.unlabeled, args.train_n,
        args.valid_n, args.unlabeled_n, args.seed,
    )
    vocab, matrix, _ = make_embedding(train, unlabel, seed=args.seed)
    config = base_config(vocab, matrix)
    config["freeze"] = False
    config["max_len"] = args.max_len
    name = Path(args.output).stem
    _, result = fit(
        name, build_model(config, matrix), train, valid, vocab, config,
        out, args.epochs, args.seed,
    )
    (out / (name + "-result.json")).write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("experiment")
    e.add_argument("--data-dir", type=Path, required=True)
    e.add_argument("--output-dir", type=Path, required=True)
    e.add_argument("--train-n", type=int, default=6000)
    e.add_argument("--valid-n", type=int, default=2000)
    e.add_argument("--unlabeled-n", type=int, default=12000)
    e.add_argument("--epochs", type=int, default=7)
    e.add_argument("--seed", type=int, default=2020)
    t = sub.add_parser("train")
    t.add_argument("labeled", type=Path)
    t.add_argument("unlabeled", type=Path)
    t.add_argument("--output", type=Path, default=Path("model.pt"))
    t.add_argument("--train-n", type=int, default=170000)
    t.add_argument("--valid-n", type=int, default=20000)
    t.add_argument("--unlabeled-n", type=int, default=30000)
    t.add_argument("--epochs", type=int, default=7)
    t.add_argument("--max-len", type=int, default=40)
    t.add_argument("--seed", type=int, default=2020)
    t = sub.add_parser("test")
    t.add_argument("testing", type=Path)
    t.add_argument("output", type=Path)
    t.add_argument("--checkpoint", type=Path, default=Path("model.pt"))
    args = p.parse_args()
    if args.command == "experiment":
        run_experiment(args.data_dir, args.output_dir, args.train_n,
                       args.valid_n, args.unlabeled_n, args.epochs, args.seed)
    elif args.command == "test":
        write_predictions(args.checkpoint, args.testing, args.output)
    else:
        train_command(args)


if __name__ == "__main__":
    main()
