"""Replay exact Transformers 4.49.0 decoding processors and a rank-1 update."""
import ast, json
from pathlib import Path
import torch
from spring_hw5_finetune2025 import SOURCE, OUT, FIG
import matplotlib.pyplot as plt

def run():
    path = SOURCE / "transformers-v4.49.0-logits_process.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in
               ["LogitsProcessor", "TemperatureLogitsWarper", "TopPLogitsWarper", "TopKLogitsWarper"]]
    ns = {"torch": torch, "add_start_docstrings": lambda *args: lambda f: f,
          "LOGITS_PROCESSOR_INPUTS_DOCSTRING": ""}
    exec(compile(ast.Module(body=classes, type_ignores=[]), str(path), "exec"), ns)
    ids = torch.tensor([[1]])
    probabilities = torch.tensor([[.12, .027, .019, .018] + [.816/100]*100], dtype=torch.float64)
    top_p = ns["TopPLogitsWarper"](.15)(ids, probabilities.log())
    retained = torch.isfinite(top_p)[0].nonzero().flatten().tolist()
    post = top_p.softmax(-1)[0]
    p = torch.tensor([[.4, .3, .2, .1]], dtype=torch.float64)
    temperatures = {str(t): ns["TemperatureLogitsWarper"](t)(ids, p.log()).softmax(-1)[0].tolist()
                    for t in [.5, 1., 1.5, 2.]}
    try:
        ns["TemperatureLogitsWarper"](0.)
    except ValueError as err:
        zero_error = str(err)
    topk = ns["TopKLogitsWarper"](2)(ids, p.log()).softmax(-1)[0].tolist()
    topp = ns["TopPLogitsWarper"](.75)(ids, p.log()).softmax(-1)[0].tolist()
    A = torch.tensor([[1., 2.]], dtype=torch.float64)
    B = torch.tensor([[3.], [4.]], dtype=torch.float64)
    delta = B @ A
    result = {"slide_top_p": {"original_first4": probabilities[0,:4].tolist(),
                "tail_count": 100, "tail_probability_each": .00816, "threshold": .15,
                "retained_indices": retained, "retained_original_mass": float(probabilities[0,retained].sum()),
                "renormalized_first4": post[:4].tolist()},
              "temperature": temperatures, "temperature_zero_error": zero_error,
              "top_k_2": topk, "top_p_075": topp,
              "dense_rank1": {"A": A.tolist(), "B": B.tolist(), "BA": delta.tolist(),
                             "rank": int(torch.linalg.matrix_rank(delta)), "nonzero": int(torch.count_nonzero(delta))}}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"decoding-results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    fig, ax = plt.subplots(figsize=(8,4.5))
    ax.bar([0,1,2,3],post[:4].tolist(),color=["#148579"]*3+["#aaa"])
    ax.set(xticks=[0,1,2,3],xticklabels=["Wind .12","Ice .027","Forest .019","Moon .018"],
           ylabel="Sampling probability",title="Top-p = .15 keeps the token that crosses the threshold")
    for i,v in enumerate(post[:4]): ax.text(i,float(v)+.015,f"{float(v):.4f}",ha="center")
    ax.set_ylim(0,.85)
    fig.tight_layout(); fig.savefig(FIG/"top-p-threshold.png",dpi=140,facecolor="white")
    plt.close(fig)
    return result

if __name__=="__main__":
    print(json.dumps(run(),indent=2))
