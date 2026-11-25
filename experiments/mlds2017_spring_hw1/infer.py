"""Read the original five-choice CSV and write id,answer using saved LSTM weights."""
import argparse
import csv
import json
import os
import re
import time
from pathlib import Path
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
ROOT = Path(__file__).resolve().parent
TOKEN = re.compile(r"[a-z]+(?:['-][a-z]+)*|[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?|[.,!?;:]")

def tokenize(text):
    text = text.lower().replace("\u2019", "'").replace("\u2018", "'").replace("\u2014", " ").replace("\u2013", " ")
    return ["<num>" if word[0].isdigit() else word for word in TOKEN.findall(text)]

class LSTM(nn.Module):
    def __init__(self, vocabulary):
        super().__init__()
        self.emb = nn.Embedding(vocabulary + 2, 32, padding_idx=vocabulary)
        self.core = nn.LSTM(32, 64, batch_first=True)
        self.output = nn.Linear(64, vocabulary)

    def forward(self, tokens):
        return self.output(self.core(self.emb(tokens))[0])

def prepare(rows, vocabulary):
    index = {word: i for i, word in enumerate(vocabulary)}
    sequences, blanks = [], []
    for row in rows:
        before, after = row["question"].split("_____")
        prefix, suffix = tokenize(before), tokenize(after)
        for key in ["a)", "b)", "c)", "d)", "e)"]:
            option = tokenize(row[key])
            if len(option) != 1:
                raise ValueError(f"Question {row['id']} option {key} needs one token: {option}")
            sequences.append([index.get(word, 0) for word in prefix + option + suffix] + [1])
            blanks.append(len(prefix))
    target = np.full((len(sequences), max(map(len, sequences))), len(vocabulary), dtype=np.int32)
    for i, sequence in enumerate(sequences):
        target[i, :len(sequence)] = sequence
    return target, np.array(blanks, dtype=np.int64)

@torch.no_grad()
def score_questions(rows, batch_size=32):
    vocabulary = json.loads((ROOT / "vocabulary.json").read_text(encoding="utf-8"))
    pad, bos = len(vocabulary), len(vocabulary) + 1
    target, blanks = prepare(rows, vocabulary)
    model = LSTM(len(vocabulary))
    with np.load(ROOT / "weights.npz") as weights:
        model.load_state_dict({key: torch.from_numpy(weights[key].copy()) for key in model.state_dict()})
    model.eval()
    logs = np.zeros(target.shape, dtype=np.float32)
    for start in range(0, len(target), batch_size):
        y = torch.from_numpy(target[start:start + batch_size]).long()
        x = torch.cat([torch.full((len(y), 1), bos, dtype=torch.long), y[:, :-1]], dim=1)
        mask = y != pad
        safe_y = torch.where(mask, y, 0)
        lp = F.log_softmax(model(x), dim=-1)
        picked = lp.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1)
        logs[start:start + len(y)] = torch.where(mask, picked, 0).numpy()
    blank = logs[np.arange(len(target)), blanks].reshape(-1, 5)
    full = logs.sum(axis=1, dtype=np.float64).reshape(-1, 5)
    return {"blank": blank, "full": full}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("testing_csv")
    parser.add_argument("output_csv")
    parser.add_argument("--method", choices=["blank", "full"], default="full")
    parser.add_argument("--scores", help="Optional NPZ of both five-candidate score tables.")
    args = parser.parse_args()
    started = time.perf_counter()
    with Path(args.testing_csv).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    scores = score_questions(rows)
    predictions = scores[args.method].argmax(axis=1)
    destination = Path(args.output_csv)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "answer"])
        writer.writerows((row["id"], chr(97 + int(prediction))) for row, prediction in zip(rows, predictions))
    if args.scores:
        np.savez_compressed(args.scores, **scores)
    print(json.dumps({"questions": len(rows), "method": args.method, "seconds_after_import": time.perf_counter() - started}, ensure_ascii=False))

if __name__ == "__main__":
    main()
