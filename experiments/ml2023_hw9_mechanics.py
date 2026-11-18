"""2023 HW9: original TODOs, segment IDs, and exact-input helpers."""
from __future__ import annotations
import ast
import copy
import json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "sources/notebooks/ml2023-hw9-official.ipynb"
DEFAULT = {
    "threads": 4,
    "lime": {"image": "01-1_0.jpg", "segments": 200, "samples": 384,
             "heldout": 128, "seed": 16, "batch": 16},
    "bert": {"layer": 12, "pool": "蘋", "pca_sentence": 0, "top_k": 5},
}
VARIANT = copy.deepcopy(DEFAULT)
VARIANT['bert']['layer'] = 6


def cell_source(index):
    nb = json.loads(OFFICIAL.read_text(encoding="utf-8"))
    return "".join(nb["cells"][index]["source"])

def source_functions(index, names, namespace):
    tree = ast.parse(cell_source(index))
    tree.body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))
                 and n.name in names]
    exec(compile(tree, str(OFFICIAL) + f":cell{index}", "exec"), namespace)
    return namespace

def original_sentences():
    ns = {}
    exec(compile(ast.parse(cell_source(60)), str(OFFICIAL) + ":cell60", "exec"), ns)
    return ns["sentences"]

def original_word_indices():
    tree = ast.parse(cell_source(62))
    node = next(n for n in tree.body if isinstance(n, ast.Assign)
                and isinstance(n.targets[0], ast.Name)
                and n.targets[0].id == "select_word_index")
    first = ast.literal_eval(node.value)
    return {"蘋": first, "果": [i + 1 for i in first]}

def euclidean_distance(a, b):
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64) -
                                np.asarray(b, dtype=np.float64)))

def cosine_similarity(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

def matrices(vectors):
    v = np.asarray(vectors, dtype=np.float64)
    unit = v / np.linalg.norm(v, axis=1, keepdims=True)
    similarity = unit @ unit.T
    distances = cdist(v, v, metric="euclidean")
    normalized_squared = cdist(unit, unit, metric="sqeuclidean")
    return {"euclidean": distances, "cosine": similarity,
            "normalized_squared": normalized_squared,
            "identity_max_error": float(np.max(np.abs(
                normalized_squared - (2 - 2 * similarity))))}

def group_summary(matrix, kind):
    a = np.asarray(matrix)
    same, different = [], []
    for i in range(10):
        for j in range(i + 1, 10):
            (same if (i < 5) == (j < 5) else different).append(float(a[i, j]))
    return {"metric": kind, "within_pairs": len(same), "between_pairs": len(different),
            "within_mean": float(np.mean(same)), "between_mean": float(np.mean(different))}

def original_mask(row, segments):
    """Literal mask-building loop from LIME 0.1.1.37 data_labels."""
    zeros = np.where(np.asarray(row) == 0)[0]
    mask = np.zeros(segments.shape).astype(bool)
    for z in zeros:
        mask[segments == z] = True
    return mask

def run_mechanics():
    ns = source_functions(62, ["euclidean_distance", "cosine_similarity"], {})
    a, b = np.array([3., 4.]), np.array([6., 8.])
    regions = np.array([[1, 1, 2], [2, 3, 3]])
    row = np.zeros(3, dtype=int)
    q = np.array([1., 0.])
    candidates = np.array([[10., 0.], [.8, .2]])
    return {
        "source": str(OFFICIAL.relative_to(ROOT)),
        "source_cells": [3, 4, 20, 60, 62, 64],
        "drive_paths": {"mounted": "/content/drive",
                        "created_and_chdir": "/content/gdrive/My Drive/MLHW_XAI"},
        "todo_original": {"euclidean": ns["euclidean_distance"](a, b),
                          "cosine": ns["cosine_similarity"](a, b)},
        "filled_example": {"a": a.tolist(), "b": b.tolist(),
                           "euclidean": euclidean_distance(a, b),
                           "cosine": cosine_similarity(a, b)},
        "ranking_example": {"query": q.tolist(), "candidates": candidates.tolist(),
                            "euclidean": [euclidean_distance(q, x) for x in candidates],
                            "cosine": [cosine_similarity(q, x) for x in candidates]},
        "segment_example": {"segments": regions.tolist(), "all_off_row": row.tolist(),
                            "original_hidden": original_mask(row, regions).tolist(),
                            "relabeled_hidden": original_mask(row, regions - 1).tolist(),
                            "original_hidden_pixels": int(original_mask(row, regions).sum()),
                            "relabeled_hidden_pixels": int(original_mask(row, regions - 1).sum())},
        "q24_observed_counts": {
            "7": {"punct": 26, "det": 10, "aux": 9, "pron": 5},
            "8": {"propn": 29, "det": 8, "pron": 6, "noun": 5, "aux": 1, "punct": 1},
            "9": {"propn": 31, "noun": 14, "det": 3, "aux": 1, "pron": 1},
            "10": {"propn": 34, "noun": 10, "pron": 3, "det": 2, "aux": 1},
            "11": {"propn": 26, "noun": 12, "pron": 7, "det": 4, "aux": 1},
            "12": {"noun": 36, "pron": 12, "propn": 1, "punct": 1},
        },
        "q24_source": "Official Notebook cell40 embedded histogram; counts read from saved figure, not a new remote query.",
        "q24_denominator": 50,
    }

def write_json(path, data):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
