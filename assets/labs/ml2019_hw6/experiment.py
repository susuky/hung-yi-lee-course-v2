#!/usr/bin/env python3
"""自製語序對照資料：只需 NumPy 的 BOW+DNN / tanh RNN 教學實驗。"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA_SEED = 2019
SUBJECTS = ("這句話", "這則留言", "這段回覆", "這篇評論")
ADVERBS = ("其實", "明明", "看起來", "本來")
WORD_PAIRS = (("提醒", "辱罵"), ("建議", "嘲諷"), ("關心", "攻擊"), ("討論", "歧視"))
BOW_KEYS = ("W1", "b1", "W2", "b2")
RNN_KEYS = ("E", "Wx", "Wh", "bh", "Wo", "bo")


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_data(data_dir):
    """同一主詞／副詞／詞對的兩句一起分組；不將同詞袋拆到兩個 split。"""
    groups = []
    for s, subject in enumerate(SUBJECTS):
        for a, adverb in enumerate(ADVERBS):
            for p, (kind, attack) in enumerate(WORD_PAIRS):
                group_id = f"s{s}-a{a}-p{p}"
                groups.append([
                    {"group_id": group_id,
                     "text": f"{subject} {adverb} 不是 {kind} 而是 {attack}", "label": 1},
                    {"group_id": group_id,
                     "text": f"{subject} {adverb} 不是 {attack} 而是 {kind}", "label": 0},
                ])
    order = np.random.default_rng(DATA_SEED).permutation(len(groups))
    for split, indices in (("train", order[:48]), ("validation", order[48:])):
        rows = [row for index in indices for row in groups[index]]
        write_csv(data_dir / f"{split}.csv", rows, ("group_id", "text", "label"))
    print(json.dumps({"dataset": "自製語序對照資料", "data_seed": DATA_SEED,
                      "train_rows": 96, "validation_rows": 32,
                      "train_groups": 48, "validation_groups": 16}, ensure_ascii=False))


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["label"] = int(row["label"])
    return rows


def grouped_rows(rows):
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(row["group_id"], []).append(index)
    return groups


def check_data(train, validation):
    """檢查這個教學對照成立所需的條件。"""
    bags_by_split = []
    for rows in (train, validation):
        bags = set()
        for indices in grouped_rows(rows).values():
            assert len(indices) == 2, "每組應有兩句"
            left, right = (rows[index] for index in indices)
            assert {left["label"], right["label"]} == {0, 1}
            assert left["text"] != right["text"]
            bag = tuple(sorted(left["text"].split()))
            assert bag == tuple(sorted(right["text"].split()))
            bags.add(bag)
        bags_by_split.append(bags)
    assert set(grouped_rows(train)).isdisjoint(grouped_rows(validation))
    assert bags_by_split[0].isdisjoint(bags_by_split[1])
    train_words = {word for row in train for word in row["text"].split()}
    validation_words = {word for row in validation for word in row["text"].split()}
    assert validation_words <= train_words, "validation 詞彙必須在 train 出現"


def encode(texts, vocabulary):
    """空格就是本資料的詞界；可推論不同長度的單句，不截斷。"""
    word_to_index = {word: index for index, word in enumerate(vocabulary)}
    tokens = [text.split() for text in texts]
    if not tokens or any(not words for words in tokens):
        raise ValueError("請輸入至少一個詞，並以空格分詞。")
    if len({len(words) for words in tokens}) != 1:
        raise ValueError("同一批次的句長需相同；predict 會逐句處理。")
    unknown = sorted({word for words in tokens for word in words if word not in word_to_index})
    if unknown:
        raise ValueError("詞彙表沒有這些詞：" + "、".join(unknown))
    return np.asarray([[word_to_index[word] for word in words] for words in tokens],
                      dtype=np.int64)


def bow_features(tokens, vocabulary_size):
    """正規化詞頻；換語序時每一維都保持相同。"""
    features = np.zeros((len(tokens), vocabulary_size), dtype=np.float64)
    for row, sentence in enumerate(tokens):
        np.add.at(features[row], sentence, 1.0 / len(sentence))
    return features


def sigmoid(logits):
    return np.exp(-np.logaddexp(0.0, -logits))


def metrics(logits, labels):
    loss = np.mean(np.logaddexp(0.0, logits) - labels * logits)
    accuracy = np.mean((sigmoid(logits) >= 0.5) == labels)
    return {"loss": float(loss), "accuracy": float(accuracy)}


def init_bow(rng, vocabulary_size, hidden=12):
    return {
        "W1": rng.normal(0, 0.3, (vocabulary_size, hidden)),
        "b1": np.zeros(hidden),
        "W2": rng.normal(0, 0.3, hidden),
        "b2": np.array(0.0),
    }


def bow_forward(params, features):
    preactivation = features @ params["W1"] + params["b1"]
    hidden = np.maximum(preactivation, 0.0)
    logits = hidden @ params["W2"] + params["b2"]
    return logits, (preactivation, hidden)


def bow_gradient(params, features, labels):
    logits, (preactivation, hidden) = bow_forward(params, features)
    dz = (sigmoid(logits) - labels) / len(labels)
    dh = dz[:, None] * params["W2"] * (preactivation > 0)
    return {
        "W1": features.T @ dh,
        "b1": dh.sum(axis=0),
        "W2": hidden.T @ dz,
        "b2": np.asarray(dz.sum()),
    }


def init_rnn(rng, vocabulary_size, embedding=8, hidden=16):
    return {
        "E": rng.normal(0, 0.25, (vocabulary_size, embedding)),
        "Wx": rng.normal(0, 1.0 / np.sqrt(embedding), (embedding, hidden)),
        "Wh": rng.normal(0, 0.5 / np.sqrt(hidden), (hidden, hidden)),
        "bh": np.zeros(hidden),
        "Wo": rng.normal(0, 0.3, hidden),
        "bo": np.array(0.0),
    }


def rnn_forward(params, tokens):
    """h[t] = tanh(E[x[t]] @ Wx + h[t-1] @ Wh + bh)。"""
    states = [np.zeros((len(tokens), len(params["bh"])))]
    embeddings = params["E"][tokens]
    for time in range(tokens.shape[1]):
        states.append(np.tanh(embeddings[:, time] @ params["Wx"]
                              + states[-1] @ params["Wh"] + params["bh"]))
    logits = states[-1] @ params["Wo"] + params["bo"]
    return logits, (embeddings, states)


def rnn_gradient(params, tokens, labels):
    """完整 BPTT；共享參數在所有時間步累加梯度。"""
    logits, (embeddings, states) = rnn_forward(params, tokens)
    grads = {name: np.zeros_like(value) for name, value in params.items()}
    dz = (sigmoid(logits) - labels) / len(labels)
    grads["Wo"] = states[-1].T @ dz
    grads["bo"] = np.asarray(dz.sum())
    dh = dz[:, None] * params["Wo"]
    for time in reversed(range(tokens.shape[1])):
        da = dh * (1.0 - states[time + 1] ** 2)
        grads["Wx"] += embeddings[:, time].T @ da
        grads["Wh"] += states[time].T @ da
        grads["bh"] += da.sum(axis=0)
        # 同一詞在多句出現時，必須累加到同一個 embedding row。
        np.add.at(grads["E"], tokens[:, time], da @ params["Wx"].T)
        dh = da @ params["Wh"].T
    return grads


class Adam:
    def __init__(self, params, learning_rate):
        self.learning_rate = learning_rate
        self.first = {name: np.zeros_like(value) for name, value in params.items()}
        self.second = {name: np.zeros_like(value) for name, value in params.items()}
        self.step_number = 0

    def step(self, params, grads):
        self.step_number += 1
        for name in params:
            self.first[name] = 0.9 * self.first[name] + 0.1 * grads[name]
            self.second[name] = 0.999 * self.second[name] + 0.001 * grads[name] ** 2
            first = self.first[name] / (1.0 - 0.9 ** self.step_number)
            second = self.second[name] / (1.0 - 0.999 ** self.step_number)
            params[name] -= self.learning_rate * first / (np.sqrt(second) + 1e-8)


def gradient_check(tokens, labels, vocabulary_size, seed):
    """真實 central finite differences；每個參數張量測最多兩個非零座標。"""
    params = init_rnn(np.random.default_rng(seed), vocabulary_size)
    # 三句使標籤不平衡，output bias 的梯度也有實際訊號。
    tokens, labels = tokens[:3], labels[:3]
    analytic = rnn_gradient(params, tokens, labels)
    epsilon = 1e-5
    records = []
    for name in RNN_KEYS:
        # 選兩個梯度最大的座標，避免用未出現詞的零梯度當通過證據。
        flat_indices = np.argsort(np.abs(analytic[name]).ravel())[-2:]
        for flat_index in flat_indices:
            index = np.unravel_index(flat_index, params[name].shape)
            original = float(params[name][index])
            params[name][index] = original + epsilon
            plus = metrics(rnn_forward(params, tokens)[0], labels)["loss"]
            params[name][index] = original - epsilon
            minus = metrics(rnn_forward(params, tokens)[0], labels)["loss"]
            params[name][index] = original
            numerical = (plus - minus) / (2.0 * epsilon)
            exact = float(analytic[name][index])
            error = abs(numerical - exact)
            assert np.isclose(numerical, exact, rtol=2e-4, atol=2e-7), (name, index, error)
            records.append({"parameter": name, "index": [int(i) for i in index],
                            "analytic": exact, "finite_difference": numerical,
                            "absolute_error": error})
    print(json.dumps({"BPTT_gradient_checks": records,
                      "max_absolute_error": max(row["absolute_error"] for row in records)},
                     ensure_ascii=False))
    return records


def load_weights(path):
    with np.load(path, allow_pickle=False) as archive:
        vocabulary = archive["vocabulary"].tolist()
        bow = {name: archive["bow_" + name].copy() for name in BOW_KEYS}
        rnn = {name: archive["rnn_" + name].copy() for name in RNN_KEYS}
    return vocabulary, bow, rnn


def all_probabilities(bow, rnn, tokens, vocabulary_size):
    return (sigmoid(bow_forward(bow, bow_features(tokens, vocabulary_size))[0]),
            sigmoid(rnn_forward(rnn, tokens)[0]))


def pair_checks(rows, bow_probabilities, rnn_probabilities):
    bow_gaps, rnn_signed_gaps = [], []
    for indices in grouped_rows(rows).values():
        positive = next(i for i in indices if rows[i]["label"] == 1)
        negative = next(i for i in indices if rows[i]["label"] == 0)
        bow_gaps.append(abs(float(bow_probabilities[positive] - bow_probabilities[negative])))
        rnn_signed_gaps.append(float(rnn_probabilities[positive] - rnn_probabilities[negative]))
    assert max(bow_gaps) <= 1e-14, "BOW 對同詞袋應給完全相同的機率"
    assert max(abs(gap) for gap in rnn_signed_gaps) > 1e-6, "RNN 未呈現語序差異"
    return {"max_bow_pair_probability_gap": max(bow_gaps),
            "min_rnn_positive_minus_negative": min(rnn_signed_gaps),
            "mean_rnn_positive_minus_negative": float(np.mean(rnn_signed_gaps))}


def train_experiment(args):
    train = read_rows(args.data_dir / "train.csv")
    validation = read_rows(args.data_dir / "validation.csv")
    check_data(train, validation)
    vocabulary = sorted({word for row in train for word in row["text"].split()})
    train_x = encode([row["text"] for row in train], vocabulary)
    validation_x = encode([row["text"] for row in validation], vocabulary)
    train_y = np.asarray([row["label"] for row in train], dtype=np.float64)
    validation_y = np.asarray([row["label"] for row in validation], dtype=np.float64)
    gradient_check(train_x, train_y, len(vocabulary), args.seed + 1)
    rng = np.random.default_rng(args.seed)
    models = {"BOW+DNN": init_bow(rng, len(vocabulary)),
              "tanh RNN": init_rnn(rng, len(vocabulary))}
    curves, final = [], {}
    for name, params in models.items():
        if name == "BOW+DNN":
            forward, gradient = bow_forward, bow_gradient
            x = bow_features(train_x, len(vocabulary))
            xv = bow_features(validation_x, len(vocabulary))
        else:
            forward, gradient, x, xv = rnn_forward, rnn_gradient, train_x, validation_x
        optimizer = Adam(params, args.learning_rate)
        for epoch in range(args.epochs + 1):
            train_metrics = metrics(forward(params, x)[0], train_y)
            validation_metrics = metrics(forward(params, xv)[0], validation_y)
            curves.append({"epoch": epoch, "model": name,
                           "train_loss": train_metrics["loss"],
                           "train_accuracy": train_metrics["accuracy"],
                           "validation_loss": validation_metrics["loss"],
                           "validation_accuracy": validation_metrics["accuracy"]})
            if epoch == args.epochs:
                final[name] = {"train": train_metrics, "validation": validation_metrics}
            else:
                optimizer.step(params, gradient(params, x, train_y))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "training_curve.csv", curves,
              ("epoch", "model", "train_loss", "train_accuracy",
               "validation_loss", "validation_accuracy"))
    bow, rnn = models["BOW+DNN"], models["tanh RNN"]
    weights_path = args.output_dir / "weights.npz"
    np.savez_compressed(weights_path, vocabulary=np.asarray(vocabulary),
                        seed=np.array(args.seed), epochs=np.array(args.epochs),
                        learning_rate=np.array(args.learning_rate), data_seed=np.array(DATA_SEED),
                        **{"bow_" + name: value for name, value in bow.items()},
                        **{"rnn_" + name: value for name, value in rnn.items()})
    loaded_vocabulary, loaded_bow, loaded_rnn = load_weights(weights_path)
    assert loaded_vocabulary == vocabulary
    predictions, checks = [], {}
    roundtrip_max_error = 0.0
    for split, rows, tokens in (("train", train, train_x),
                                ("validation", validation, validation_x)):
        bow_p, rnn_p = all_probabilities(bow, rnn, tokens, len(vocabulary))
        loaded_bow_p, loaded_rnn_p = all_probabilities(
            loaded_bow, loaded_rnn, tokens, len(vocabulary))
        error = max(float(np.max(np.abs(bow_p - loaded_bow_p))),
                    float(np.max(np.abs(rnn_p - loaded_rnn_p))))
        assert error == 0.0, "保存／載入前後的推論必須一致"
        roundtrip_max_error = max(roundtrip_max_error, error)
        checks[split] = pair_checks(rows, bow_p, rnn_p)
        for index, row in enumerate(rows):
            predictions.append({"split": split, **row,
                                "bow_probability": float(bow_p[index]),
                                "bow_prediction": int(bow_p[index] >= 0.5),
                                "rnn_probability": float(rnn_p[index]),
                                "rnn_prediction": int(rnn_p[index] >= 0.5)})
    write_csv(args.output_dir / "predictions.csv", predictions,
              ("split", "group_id", "text", "label", "bow_probability",
               "bow_prediction", "rnn_probability", "rnn_prediction"))
    examples = [row for row in predictions if row["group_id"] == "s0-a0-p0"]
    print(json.dumps({"dataset": "自製語序對照資料", "seed": args.seed,
                      "data_seed": DATA_SEED, "epochs": args.epochs,
                      "learning_rate": args.learning_rate,
                      "train_rows": len(train), "validation_rows": len(validation),
                      "vocabulary_size": len(vocabulary), "metrics": final,
                      "paired_sentence_checks": checks,
                      "save_load_max_probability_error": roundtrip_max_error,
                      "example_predictions": examples,
                      "saved_files": ["training_curve.csv", "predictions.csv", "weights.npz"]},
                     ensure_ascii=False, indent=2))


def predict(args):
    vocabulary, bow, rnn = load_weights(args.weights)
    for text in args.text:
        tokens = encode([text], vocabulary)
        bow_p, rnn_p = all_probabilities(bow, rnn, tokens, len(vocabulary))
        print(json.dumps({"text": text, "bow_probability": float(bow_p[0]),
                          "rnn_probability": float(rnn_p[0]),
                          "rnn_prediction": int(rnn_p[0] >= 0.5)}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    data_parser = subparsers.add_parser("make-data", help="重建固定的自製 train / validation CSV")
    data_parser.add_argument("--data-dir", type=Path, default=HERE / "data")
    train_parser = subparsers.add_parser("train", help="訓練兩模型，做數值檢查並保存結果")
    train_parser.add_argument("--data-dir", type=Path, default=HERE / "data")
    train_parser.add_argument("--output-dir", type=Path, default=HERE / "results")
    train_parser.add_argument("--seed", type=int, default=2019)
    train_parser.add_argument("--epochs", type=int, default=300)
    train_parser.add_argument("--learning-rate", type=float, default=0.01)
    predict_parser = subparsers.add_parser("predict", help="載入權重，輸入以空格分詞的句子")
    predict_parser.add_argument("--weights", type=Path, default=HERE / "results" / "weights.npz")
    predict_parser.add_argument("text", nargs="+")
    gradient_parser = subparsers.add_parser("gradcheck", help="獨立執行 BPTT 有限差分檢查")
    gradient_parser.add_argument("--data-dir", type=Path, default=HERE / "data")
    gradient_parser.add_argument("--seed", type=int, default=2020)
    args = parser.parse_args()
    if args.command == "make-data":
        make_data(args.data_dir)
    elif args.command == "train":
        if args.epochs < 1 or args.learning_rate <= 0:
            parser.error("epochs 與 learning-rate 必須為正數")
        train_experiment(args)
    elif args.command == "predict":
        predict(args)
    else:
        rows = read_rows(args.data_dir / "train.csv")
        vocabulary = sorted({word for row in rows for word in row["text"].split()})
        tokens = encode([row["text"] for row in rows], vocabulary)
        labels = np.asarray([row["label"] for row in rows], dtype=np.float64)
        gradient_check(tokens, labels, len(vocabulary), args.seed)


if __name__ == "__main__":
    main()
