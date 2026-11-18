"""AACL 2022 Part 5: small, fully reproducible numerical examples."""
from pathlib import Path
import json
import math
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/aacl2022-fewshot"
FIG = ROOT / "assets/figures"
torch.set_num_threads(4)
DTYPE = torch.float64

def softmax(values, temperature=1.0):
    return torch.softmax(torch.as_tensor(values, dtype=DTYPE) / temperature, dim=-1)

def gain_measures(before=75.0, after=81.0):
    return {"before": before, "after": after,
            "percentage_points": after-before,
            "relative_score_gain_percent": 100*(after-before)/before,
            "relative_error_reduction_percent": 100*(after-before)/(100-before)}

def verbalizer_example():
    mass = torch.tensor([.12, .06, .02], dtype=DTYPE)
    logits = mass.log().requires_grad_()
    probability = logits.softmax(-1)
    loss = -probability[0].log()
    loss.backward()
    return {"words": ["yes", "maybe", "no"], "vocabulary_mass": mass.tolist(),
            "other_vocabulary_mass": .8, "class_probability": probability.detach().tolist(),
            "loss_entailment": loss.item(), "logit_gradient": logits.grad.tolist()}

def prompt_retrieval():
    query = torch.tensor([[1., 0.], [.6, .8]], dtype=DTYPE)
    sources = torch.tensor([[[.8, 0.], [.8, .6]], [[0., 1.], [-.2, .8]], [[-1., 0.], [-.8, -.2]]], dtype=DTYPE)
    scores = F.cosine_similarity(sources.mean(1), query.mean(0).unsqueeze(0), dim=-1)
    pairwise = (F.normalize(sources, dim=-1) @ F.normalize(query, dim=-1).T).mean((1, 2))
    return {"query_prompt": query.tolist(), "source_prompts": sources.tolist(),
            "query_mean": query.mean(0).tolist(), "source_means": sources.mean(1).tolist(),
            "cosine_of_means": scores.tolist(), "mean_pairwise_cosine": pairwise.tolist(),
            "ranking": torch.argsort(scores, descending=True).tolist()}

def prototype_query(temperature=1.0):
    query = torch.tensor([.8, .6], dtype=DTYPE)
    prototypes = torch.tensor([[1., 0.], [0., 1.], [-1., 0.]], dtype=DTYPE)
    cosine = F.cosine_similarity(prototypes, query.unsqueeze(0), dim=-1)
    return {"query": query.tolist(), "prototypes": prototypes.tolist(), "cosine": cosine.tolist(),
            "temperature": temperature, "class_probability": softmax(cosine, temperature).tolist()}

def train_prototypes(steps=120, learning_rate=.3, temperature=.5):
    vectors = torch.tensor([[1., .15], [1., -.15], [.9, 0.],
                            [-.45, .9], [-.6, .75], [-.5, 1.],
                            [-.5, -.9], [-.65, -.75], [-.4, -1.]], dtype=DTYPE)
    labels = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2])
    points = F.normalize(vectors, dim=-1)
    prototypes = torch.tensor([[0., 1.], [-1., -.1], [.8, -.5]], dtype=DTYPE, requires_grad=True)
    initial = F.normalize(prototypes.detach(), dim=-1).clone()
    optimizer = torch.optim.SGD([prototypes], lr=learning_rate)
    losses, accuracies = [], []
    for step in range(steps+1):
        logits = points @ F.normalize(prototypes, dim=-1).T / temperature
        loss = F.cross_entropy(logits, labels)
        losses.append(loss.item())
        accuracies.append((logits.argmax(-1) == labels).double().mean().item())
        if step < steps:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return {"steps": steps, "learning_rate": learning_rate, "temperature": temperature,
            "points": points.tolist(), "labels": labels.tolist(), "initial": initial.tolist(),
            "final": F.normalize(prototypes.detach(), dim=-1).tolist(),
            "loss": losses, "accuracy": accuracies}

def pet_example(temperature=2.0, learning_rate=.5):
    teachers = torch.tensor([[2., 1., 0.], [0., 2., 1.], [1., 0., 2.]], dtype=DTYPE)
    weights = torch.tensor([.5, .3, .2], dtype=DTYPE)
    mean_logits = (weights[:, None] * teachers).sum(0) / weights.sum()
    target = (mean_logits / temperature).softmax(-1)
    initial_probability = torch.tensor([.6, .3, .1], dtype=DTYPE)
    student_logits = initial_probability.log().requires_grad_()
    loss = -(target * student_logits.log_softmax(-1)).sum()
    loss.backward()
    gradient = student_logits.grad.detach().clone()
    updated = (student_logits.detach() - learning_rate * gradient).softmax(-1)
    new_loss = -(target * updated.log()).sum()
    hard_gradient = initial_probability.clone()
    hard_gradient[target.argmax()] -= 1
    return {"teacher_logits": teachers.tolist(), "teacher_weights": weights.tolist(),
            "mean_logits": mean_logits.tolist(), "temperature": temperature,
            "soft_target": target.tolist(), "student_before": initial_probability.tolist(),
            "soft_label_gradient": gradient.tolist(), "hard_label_gradient": hard_gradient.tolist(),
            "learning_rate": learning_rate, "student_after": updated.tolist(),
            "cross_entropy_before": loss.item(), "cross_entropy_after": new_loss.item()}

def build_demonstrations(query, examples, label_words, similarity):
    chosen = []
    for label in label_words:
        candidates = [x for x in examples if x["label"] == label and x["id"] != query["id"]]
        best = max(candidates, key=lambda x: similarity[x["id"]])
        chosen.append(best)
    formatted = [f'{query["text"]} It was [MASK].']
    formatted.extend(f'{x["text"]} It was {label_words[x["label"]]}.' for x in chosen)
    return {"text": " ".join(formatted), "demo_ids": [x["id"] for x in chosen]}

def demonstration_example():
    query = {"id": "q1", "text": "The film kept me smiling.", "label": "positive"}
    examples = [
        query,
        {"id": "p2", "text": "A cheerful story.", "label": "positive"},
        {"id": "p3", "text": "The camera looks beautiful.", "label": "positive"},
        {"id": "n1", "text": "A joyless story.", "label": "negative"},
        {"id": "n2", "text": "The audio is noisy.", "label": "negative"}]
    return build_demonstrations(query, examples, {"positive": "great", "negative": "terrible"},
                                {"q1": 1., "p2": .9, "p3": .4, "n1": .7, "n2": .2})

def make_figures(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    r = results["prototype_training"]
    points = torch.tensor(r["points"])
    labels = r["labels"]
    colors = ["#0b7285", "#d97706", "#7e57c2"]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    for ax, prototypes, title in zip(axes[:2], [r["initial"], r["final"]], ["Before training", "After 120 updates"]):
        circle = plt.Circle((0, 0), 1, fill=False, color="#cbd5e1", linestyle="--")
        ax.add_patch(circle)
        for cls in range(3):
            indices = [i for i, label in enumerate(labels) if label == cls]
            ax.scatter(points[indices, 0], points[indices, 1], color=colors[cls], s=48)
            ax.scatter(*prototypes[cls], color=colors[cls], marker="*", s=250, edgecolor="#111827", label=f"Class {cls}")
        ax.set(xlim=(-1.2, 1.2), ylim=(-1.2, 1.2), aspect="equal", title=title, xlabel="Dimension 1", ylabel="Dimension 2")
        ax.legend(loc="lower right", fontsize=9)
        ax.grid(alpha=.15)
    axes[2].plot(range(len(r["loss"])), r["loss"], color="#0b7285", linewidth=2.5)
    axes[2].set(title="Cross-entropy", xlabel="Optimizer updates", ylabel="Loss")
    axes[2].grid(alpha=.2)
    figure.savefig(FIG / "aacl2022-prototypes.png", dpi=160)
    plt.close(figure)
    p = results["pet"]
    fig, ax = plt.subplots(figsize=(8.5, 4.3), constrained_layout=True)
    x = torch.arange(3).numpy()
    ax.bar(x-.25, p["soft_target"], .25, label="Teacher soft target", color="#0b7285")
    ax.bar(x, p["student_before"], .25, label="Student before", color="#d97706")
    ax.bar(x+.25, p["student_after"], .25, label="Student after one update", color="#7e57c2")
    ax.set_xticks(x, ["Entailment", "Neutral", "Contradiction"])
    ax.set(ylabel="Probability", ylim=(0, .72), title="PET numerical example: preserve teacher uncertainty")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=.15)
    fig.savefig(FIG / "aacl2022-pet-soft-labels.png", dpi=160)
    plt.close(fig)

def main():
    results = {"description": "Author-created numerical examples; frozen 2-D points and trainable prototypes.",
               "torch_version": torch.__version__, "device": "cpu",
               "gains": gain_measures(), "verbalizer": verbalizer_example(),
               "retrieval": prompt_retrieval(), "prototype_query": prototype_query(),
               "prototype_training": train_prototypes(), "pet": pet_example(),
               "pet_temperature_grid": {str(t): pet_example(t)["soft_target"] for t in [.5, 1., 2., 4.]},
               "demonstrations": demonstration_example()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    make_figures(results)
    brief = dict(results)
    brief["prototype_training"] = {k: results["prototype_training"][k] for k in ["steps", "learning_rate", "temperature", "initial", "final"]}
    brief["prototype_training"].update({k: [results["prototype_training"][k][0], results["prototype_training"][k][-1]] for k in ["loss", "accuracy"]})
    print(json.dumps(brief, ensure_ascii=False, indent=2))
if __name__ == "__main__":
    main()
