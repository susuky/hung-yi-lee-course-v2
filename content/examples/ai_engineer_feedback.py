"""Teaching companion for ML2026 HW2: score fixed validation predictions.

This file is an addition to the illustrated lesson. It is not part of the
official notebook. Each generated solution writes val_pred.json with the same
id/pred schema as the assignment's test predictions; this evaluator calculates
validation accuracy from the reference labels.
"""

import json
from pathlib import Path


def read_index(path, value_key):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: expected a nonempty JSON list")
    result = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{path}: each row must be an object")
        item_id = row.get("id")
        value = row.get(value_key)
        if type(item_id) is not int or not isinstance(value, str):
            raise ValueError(f"{path}: expected integer id and string {value_key}")
        if item_id in result:
            raise ValueError(f"{path}: duplicate id {item_id}")
        result[item_id] = value
    return result


def validation_accuracy(label_path, prediction_path, class_names):
    truth = read_index(label_path, "label")
    pred = read_index(prediction_path, "pred")
    if set(truth) != set(pred):
        raise ValueError("Validation prediction IDs do not match validation IDs")
    if not set(pred.values()) <= set(class_names):
        raise ValueError("Prediction contains a class name outside the task")
    correct = sum(pred[item_id] == answer for item_id, answer in truth.items())
    return correct / len(truth)


def apply_validation_feedback(node, exec_result, label_path, prediction_path, class_names):
    """Adapter for Agent.parse_exec_result; call after the generated code ran."""
    node.absorb_exec_result(exec_result)
    node.is_buggy = True
    node.metric = 0.0
    if node.exc_type is not None:
        node.analysis = f"Execution failed: {node.exc_type}\n{node.term_out}"
        return
    try:
        score = validation_accuracy(label_path, prediction_path, class_names)
    except (OSError, ValueError, KeyError, TypeError) as error:
        node.analysis = f"Validation output failed: {error}"
        return
    node.is_buggy = False
    node.metric = score
    node.analysis = f"Fixed validation set accuracy: {score:.6f}"


def clear_previous_outputs(output_dir="/content"):
    """Call immediately before each generated-code execution."""
    for name in ("val_pred.json", "pred.json"):
        (Path(output_dir) / name).unlink(missing_ok=True)
