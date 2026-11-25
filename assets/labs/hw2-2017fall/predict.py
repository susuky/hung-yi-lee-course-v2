"""CPU prediction from the selected HW2 model and its saved training transform."""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
def sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1 / (1 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1 + ez)
    return out

def load_model(role="best"):
    selection = json.loads((ROOT/"training/selection.json").read_text(encoding="utf-8"))
    name = selection.get(role, role)
    with np.load(ROOT/"training"/name/"best.npz") as f:
        state = {k: f[k].copy() for k in ("mu", "scale", "w", "b")}
    return name, state

def probabilities(X, state):
    Z = (np.asarray(X, dtype=np.float64) - state["mu"]) / state["scale"]
    logits = Z @ state["w"] + float(np.asarray(state["b"]).item())
    return logits, sigmoid(logits)

def predict_file(feature_path, output_path, role="best", threshold=0.5):
    name, state = load_model(role)
    frame = pd.read_csv(feature_path)
    logits, p = probabilities(frame.to_numpy(), state)
    pred = (p >= threshold).astype(np.int64)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": np.arange(1, len(pred)+1), "label": pred}).to_csv(out, index=False)
    return {"model":name, "rows":len(pred), "positive":int(pred.sum()),
            "threshold":float(threshold), "output":str(out)}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", default="best")
    parser.add_argument("--threshold", type=float, default=.5)
    parser.add_argument("raw_train")
    parser.add_argument("raw_test")
    parser.add_argument("train_feature")
    parser.add_argument("train_label")
    parser.add_argument("test_feature")
    parser.add_argument("output")
    args = parser.parse_args()
    print(json.dumps(predict_file(args.test_feature,args.output,args.role,args.threshold), ensure_ascii=False))
if __name__ == "__main__":
    main()
