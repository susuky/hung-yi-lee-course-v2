"""2017 TensorFlow skip-gram, with the v1.0.0 tutorial's batch traversal.
Original algorithm: TensorFlow Authors, Apache-2.0.
Changes: compat.v1, explicit seeds/paths, saved parameters, readable run records.
"""
from pathlib import Path
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
import argparse
import collections
import json
import math
import random
import time
import zipfile
import numpy as np
import tensorflow.compat.v1 as tf

tf.disable_v2_behavior()
SESSION_CONFIG = tf.ConfigProto(intra_op_parallelism_threads=2,
                                inter_op_parallelism_threads=1)
ROOT = Path(__file__).resolve().parent

def load_dataset(path, vocabulary_size=50000, max_tokens=None):
    with zipfile.ZipFile(path) as z:
        words = z.read("text8").decode("utf-8").split()
    if max_tokens is not None:
        words = words[:max_tokens]
    counts = collections.Counter(words)
    count = [["UNK", 0]] + [[w, n] for w, n in counts.most_common(vocabulary_size - 1)]
    dictionary = {w: i for i, (w, _) in enumerate(count)}
    data = np.fromiter((dictionary.get(w, 0) for w in words),
                       dtype=np.int32, count=len(words))
    count[0][1] = int(np.count_nonzero(data == 0))
    metadata = {
        "tokens": len(words), "distinct_words": len(counts),
        "vocabulary_size": len(dictionary), "unk_tokens": count[0][1],
        "top_counts": count[:15], "first_tokens": words[:24],
        "first_ids": data[:24].tolist(),
        "source": "Matt Mahoney text8; TensorFlow v1.0.0 upstream tutorial",
    }
    return data, count, dictionary, [w for w, _ in count], metadata

class BatchGenerator:
    """Default traversal matches v1.0.0, including three skipped centers per batch.
    continuous=True rewinds the extra span to demonstrate contiguous traversal.
    """
    def __init__(self, data, seed=2017, continuous=False):
        self.data = data
        self.index = 0
        self.random = random.Random(seed)
        self.continuous = continuous

    def next(self, batch_size=128, num_skips=2, skip_window=1):
        if batch_size % num_skips or num_skips > 2 * skip_window:
            raise ValueError("batch_size must divide by num_skips; choose at most 2*window contexts")
        batch = np.empty(batch_size, dtype=np.int32)
        labels = np.empty((batch_size, 1), dtype=np.int32)
        span = 2 * skip_window + 1
        buffer = collections.deque(maxlen=span)
        for _ in range(span):
            buffer.append(self.data[self.index])
            self.index = (self.index + 1) % len(self.data)
        for i in range(batch_size // num_skips):
            target = skip_window
            used = [skip_window]
            for j in range(num_skips):
                while target in used:
                    target = self.random.randint(0, span - 1)
                used.append(target)
                batch[i * num_skips + j] = buffer[skip_window]
                labels[i * num_skips + j, 0] = buffer[target]
            buffer.append(self.data[self.index])
            self.index = (self.index + 1) % len(self.data)
        if self.continuous:
            self.index = (self.index - span) % len(self.data)
        return batch, labels

def build_graph(vocabulary_size, embedding_size=128, num_sampled=64,
                learning_rate=1.0, seed=2017):
    graph = tf.Graph()
    with graph.as_default():
        tf.set_random_seed(seed)
        inputs = tf.placeholder(tf.int32, [None], name="center_ids")
        labels = tf.placeholder(tf.int32, [None, 1], name="context_ids")
        with tf.device("/cpu:0"):
            embeddings = tf.Variable(
                tf.random_uniform([vocabulary_size, embedding_size], -1., 1.),
                name="input_embeddings")
            embed = tf.nn.embedding_lookup(embeddings, inputs, name="lookup")
            nce_weights = tf.Variable(
                tf.truncated_normal([vocabulary_size, embedding_size],
                                    stddev=1. / math.sqrt(embedding_size)),
                name="output_embeddings")
            nce_biases = tf.Variable(tf.zeros([vocabulary_size]), name="output_bias")
        per_pair_loss = tf.nn.nce_loss(
            weights=nce_weights, biases=nce_biases, labels=labels, inputs=embed,
            num_sampled=num_sampled, num_classes=vocabulary_size)
        loss = tf.reduce_mean(per_pair_loss, name="mean_nce")
        optimizer = tf.train.GradientDescentOptimizer(learning_rate).minimize(loss)
        norm = tf.sqrt(tf.reduce_sum(tf.square(embeddings), 1, keep_dims=True))
        normalized = embeddings / norm
        init = tf.global_variables_initializer()
    return {"graph": graph, "inputs": inputs, "labels": labels, "embeddings": embeddings,
            "nce_weights": nce_weights, "nce_biases": nce_biases, "embed": embed,
            "loss": loss, "optimizer": optimizer, "normalized": normalized, "init": init}

def nearest(embeddings, words, queries, top_k=8):
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normalized = embeddings / norms
    index = {word: i for i, word in enumerate(words)}
    result = {}
    for query in queries:
        if query not in index:
            continue
        q = index[query]
        scores = normalized @ normalized[q]
        scores[q] = -np.inf
        ids = np.argsort(-scores)[:top_k]
        result[query] = [{"word": words[int(i)], "cosine": float(scores[i])} for i in ids]
    return result

def pair_examples():
    sentence = "the quick brown fox jumped over the lazy dog".split()
    result = {"sentence": sentence,
              "window1_fox": [[sentence[3], sentence[i]] for i in [2, 4]],
              "window2_jumped": [[sentence[4], sentence[i]] for i in [2, 3, 5, 6]]}
    for contiguous in [False, True]:
        gen = BatchGenerator(np.arange(20, dtype=np.int32), continuous=contiguous)
        first = gen.next(8, 2, 1)
        second = gen.next(8, 2, 1)
        result["continuous" if contiguous else "original"] = {
            "first_centers": first[0].tolist(), "first_contexts": first[1].ravel().tolist(),
            "second_centers": second[0].tolist(), "second_contexts": second[1].ravel().tolist()}
    return result

def nce_numeric_example():
    weights = np.array([[.2, .5], [-.4, .2], [.3, -.2],
                        [.1, -.1], [.4, .1]], dtype=np.float32)
    x = np.array([[1., 2.]], dtype=np.float32)
    true_count = np.array([[.4]], dtype=np.float32)
    sampled_count = np.array([.8, .2], dtype=np.float32)
    graph = tf.Graph()
    with graph.as_default():
        inputs = tf.placeholder(tf.float32, [1, 2])
        per_pair = tf.nn.nce_loss(
            weights=tf.constant(weights), biases=tf.zeros([5]),
            labels=tf.constant([[2]], tf.int64), inputs=inputs,
            num_sampled=2, num_classes=5,
            sampled_values=(tf.constant([0, 4], tf.int64),
                            tf.constant(true_count), tf.constant(sampled_count)))
        gradient = tf.gradients(per_pair, inputs)[0]
    with tf.Session(graph=graph, config=SESSION_CONFIG) as session:
        value, grad = session.run([per_pair, gradient], {inputs: x})
    true_logit = float(weights[2] @ x[0]) - math.log(.4)
    noise_logits = [float(weights[i] @ x[0]) - math.log(q)
                    for i, q in [(0, .8), (4, .2)]]
    softplus = lambda z: math.log1p(math.exp(z))
    manual = softplus(-true_logit) + sum(softplus(z) for z in noise_logits)
    sigmoid = lambda z: 1. / (1. + math.exp(-z))
    manual_gradient = ((sigmoid(true_logit) - 1.) * weights[2] +
                       sigmoid(noise_logits[0]) * weights[0] +
                       sigmoid(noise_logits[1]) * weights[4])
    np.testing.assert_allclose(value[0], manual, atol=1e-6)
    np.testing.assert_allclose(grad[0], manual_gradient, atol=1e-6)
    return {"input": x.tolist(), "weights": weights.tolist(), "true_id": 2,
            "noise_ids": [0, 4], "true_expected_count": .4,
            "noise_expected_counts": [.8, .2], "corrected_true_logit": true_logit,
            "corrected_noise_logits": noise_logits, "manual_loss": manual,
            "tensorflow_loss": float(value[0]), "gradient": grad[0].tolist(),
            "manual_gradient": manual_gradient.tolist()}

def train(data_path, output, steps=100001, vocabulary_size=50000,
          max_tokens=None, seed=2017):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    data, count, dictionary, words, metadata = load_dataset(
        data_path, vocabulary_size, max_tokens)
    sampler = BatchGenerator(data, seed=seed)
    preview_x, preview_y = sampler.next(8, 2, 1)
    preview = [[words[int(a)], words[int(b)]]
               for a, b in zip(preview_x, preview_y[:, 0])]
    sampled = min(64, len(words) - 1)
    model = build_graph(len(words), num_sampled=sampled, seed=seed)
    queries = ["five", "seven", "six", "four", "one", "two", "three", "eight",
               "nine", "king", "queen", "man", "woman", "cat", "dog"]
    logs, neighbors = [], []
    started = time.perf_counter()
    with tf.Session(graph=model["graph"], config=SESSION_CONFIG) as session:
        session.run(model["init"])
        initial = session.run(model["embeddings"])
        before = nearest(initial, words, queries)
        average = 0.
        for step in range(steps):
            x, y = sampler.next(128, 2, 1)
            _, loss = session.run([model["optimizer"], model["loss"]],
                {model["inputs"]: x, model["labels"]: y})
            average += float(loss)
            if step % 2000 == 0:
                window = 1 if step == 0 else 2000
                item = {"source_step_index": step, "updates": step + 1,
                        "mean_loss": average / window,
                        "window_batches": window}
                logs.append(item)
                print(json.dumps(item), flush=True)
                average = 0.
            if step % 10000 == 0 or step == steps - 1:
                emb = session.run(model["embeddings"])
                neighbors.append({"source_step_index": step, "updates": step + 1,
                                  "nearest": nearest(emb, words, queries)})
            if step == steps - 1:
                final_params = session.run([model["embeddings"], model["nce_weights"],
                                           model["nce_biases"]])
        if steps > 1 and (steps - 1) % 2000:
            window = (steps - 1) % 2000
            logs.append({"source_step_index": steps - 1, "updates": steps,
                         "mean_loss": average / window, "window_batches": window})
    duration = time.perf_counter() - started
    np.savez_compressed(output / "parameters.npz", embeddings=final_params[0],
                        output_weights=final_params[1], output_bias=final_params[2])
    (output / "vocabulary.json").write_text(
        json.dumps({"words": words, "counts": count}, ensure_ascii=False), encoding="utf-8")
    result = {"runtime": {"tensorflow": tf.__version__, "numpy": np.__version__},
              "settings": {"seed": seed, "steps": steps, "pairs_per_update": 128,
                           "embedding_size": 128, "num_sampled": sampled,
                           "skip_window": 1, "num_skips": 2, "learning_rate": 1.,
                           "traversal": "TensorFlow v1.0.0, no rewind",
                           "max_tokens": max_tokens, "positive_pairs": steps * 128},
              "dataset": metadata, "preview_pairs": preview, "before": before,
              "loss_log": logs, "neighbor_log": neighbors,
              "final": neighbors[-1]["nearest"], "seconds": duration,
              "final_data_index": sampler.index}
    (output / "training.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("COMPLETED", json.dumps({"steps": steps, "seconds": duration,
                                 "last_loss": logs[-1]["mean_loss"]}), flush=True)
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "text8.zip")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "full")
    parser.add_argument("--steps", type=int, default=100001)
    parser.add_argument("--vocabulary-size", type=int, default=50000)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--seed", type=int, default=2017)
    args = parser.parse_args()
    train(args.data, args.output, args.steps, args.vocabulary_size, args.max_tokens, args.seed)
