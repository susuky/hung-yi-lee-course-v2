"""DLHLP 2020 ASR4: HMM, Tandem, and Hybrid, with a complete small training loop.
Run: python experiments/asr_hmm_2020.py
Outputs: experiments/output/asr-hmm-2020; figures: assets/diagrams/asr-hmm-2020.
Synthetic 2-D observations, two word lexicon entries, three HMM state IDs.
The true state sequence is used only by evaluation and labelled diagnostic plots.
"""
from pathlib import Path
import argparse
import copy
import itertools
import json
import math
import time

import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/asr-hmm-2020"
FIG = ROOT / "assets/diagrams/asr-hmm-2020"
LEXICON = ((0, 1, 2), (0, 2, 1))
STATE_NAMES = "ABC"
TRUE_MEANS = np.array([[-1.1, 0.0], [0.0, 1.1], [1.1, 0.0]])
TRUE_VARIANCES = np.full((3, 2), 0.8 ** 2)
TRUE_STAY = np.array([0.65, 0.84, 0.65])
COLORS = ["#c46e18", "#2876a8", "#458650"]

def plain(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, torch.Tensor):
        return v.detach().cpu().tolist()
    if isinstance(v, dict):
        return {k: plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    return v

def gaussian_log_density(x, means, variances):
    """x: (T,D), means/variances: (S,D); returns (T,S)."""
    return -0.5 * np.sum(
        np.log(2 * np.pi * variances)[None, :, :]
        + (x[:, None, :] - means[None, :, :]) ** 2 / variances[None, :, :],
        axis=-1,
    )

def forward_backward(log_emission, order, stay):
    """Complete left-to-right paths; initial entry 1, final exit 1-stay[last].
    Each of the three states is visited at least once. No state skips.
    order is the state order of a known word transcript, not a frame alignment.
    """
    order = np.asarray(order)
    b = np.asarray(log_emission, dtype=np.float64)[:, order]
    n, k = b.shape
    ls, le = np.log(stay[order]), np.log1p(-stay[order])
    a = np.full((n, k), -np.inf)
    a[0, 0] = b[0, 0]
    for t in range(1, n):
        for j in range(k):
            move = a[t - 1, j - 1] + le[j - 1] if j else -np.inf
            a[t, j] = np.logaddexp(a[t - 1, j] + ls[j], move) + b[t, j]
    log_z = a[-1, -1] + le[-1]
    beta = np.full_like(a, -np.inf)
    beta[-1, -1] = le[-1]
    for t in range(n - 2, -1, -1):
        for j in range(k):
            move = le[j] + b[t + 1, j + 1] + beta[t + 1, j + 1] if j + 1 < k else -np.inf
            beta[t, j] = np.logaddexp(ls[j] + b[t + 1, j] + beta[t + 1, j], move)
    gamma = np.exp(a + beta - log_z)
    self_counts = np.exp(
        a[:-1] + ls[None, :] + b[1:] + beta[1:] - log_z
    ).sum(axis=0)
    return float(log_z), gamma, self_counts, a

def viterbi(log_emission, order, stay):
    order = np.asarray(order)
    b = np.asarray(log_emission, dtype=np.float64)[:, order]
    n, k = b.shape
    ls, le = np.log(stay[order]), np.log1p(-stay[order])
    value = np.full((n, k), -np.inf)
    previous = np.zeros((n, k), dtype=np.int64)
    value[0, 0] = b[0, 0]
    for t in range(1, n):
        for j in range(k):
            same = value[t - 1, j] + ls[j]
            move = value[t - 1, j - 1] + le[j - 1] if j else -np.inf
            previous[t, j] = j if same >= move else j - 1
            value[t, j] = max(same, move) + b[t, j]
    q = np.empty(n, dtype=np.int64)
    q[-1] = k - 1
    for t in range(n - 1, 0, -1):
        q[t - 1] = previous[t, q[t]]
    return float(value[-1, -1] + le[-1]), order[q]

def sample_data(n_per_word, seed):
    rng = np.random.default_rng(seed)
    samples = []
    for word, order in enumerate(LEXICON):
        for _ in range(n_per_word):
            durations = rng.geometric(1 - TRUE_STAY[np.asarray(order)])
            truth = np.repeat(order, durations)
            x = rng.normal(TRUE_MEANS[truth], np.sqrt(TRUE_VARIANCES[truth]))
            samples.append({"x": x, "word": word, "truth": truth})
    rng.shuffle(samples)
    return samples

def save_data(samples, path):
    offsets = np.cumsum([0] + [len(s["x"]) for s in samples])
    np.savez(path, features=np.concatenate([s["x"] for s in samples]),
             true_states=np.concatenate([s["truth"] for s in samples]),
             offsets=offsets, word_ids=np.array([s["word"] for s in samples]))

def fit_gaussian_hmm(samples, iterations=20):
    """Baum-Welch on known word transcripts; no true boundary labels accessed."""
    labels = []
    for s in samples:
        order = LEXICON[s["word"]]
        blocks = np.array_split(np.arange(len(s["x"])), len(order))
        labels.append(np.concatenate([np.full(len(b), q) for b, q in zip(blocks, order)]))
    x = np.concatenate([s["x"] for s in samples])
    y = np.concatenate(labels)
    means = np.stack([x[y == q].mean(axis=0) for q in range(3)])
    variances = np.stack([x[y == q].var(axis=0) for q in range(3)])
    occupancy = np.bincount(y, minlength=3)
    stay = (occupancy - len(samples)) / occupancy
    history = []
    for iteration in range(iterations + 1):
        counts = np.zeros(3)
        sum_x = np.zeros_like(means)
        sum_x2 = np.zeros_like(means)
        self_counts = np.zeros(3)
        ll = 0.0
        for s in samples:
            order = np.asarray(LEXICON[s["word"]])
            emission = gaussian_log_density(s["x"], means, variances)
            z, gamma, self_n, _ = forward_backward(emission, order, stay)
            ll += z
            counts[order] += gamma.sum(axis=0)
            sum_x[order] += gamma.T @ s["x"]
            sum_x2[order] += gamma.T @ (s["x"] ** 2)
            self_counts[order] += self_n
        history.append({"iteration": iteration, "log_likelihood": ll,
                        "mean_nll_per_frame": -ll / len(x),
                        "means": means.copy(), "variances": variances.copy(),
                        "stay": stay.copy()})
        if iteration == iterations:
            break
        means = sum_x / counts[:, None]
        variances = np.maximum(sum_x2 / counts[:, None] - means ** 2, 1e-6)
        # Every complete utterance exits each state once, including the last state.
        stay = self_counts / (self_counts + len(samples))
    return {"means": means, "variances": variances, "stay": stay,
            "history": history, "free_parameters": 15}

def gaussian_scores(model, x):
    return gaussian_log_density(x, model["means"], model["variances"])

def align(samples, score_function, stay):
    return [viterbi(score_function(s["x"]), LEXICON[s["word"]], stay)[1] for s in samples]

class StateDNN(nn.Module):
    """2 -> 8 tanh -> 2 linear bottleneck -> 3 logits: 51 trainable parameters."""
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("input_mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("input_std", torch.as_tensor(std, dtype=torch.float32))
        self.fc1 = nn.Linear(2, 8)
        self.bottleneck = nn.Linear(8, 2)
        self.head = nn.Linear(2, 3)

    def features(self, x):
        x = (x - self.input_mean) / self.input_std
        return self.bottleneck(torch.tanh(self.fc1(x)))

    def forward(self, x):
        return self.head(self.features(x))

def train_dnn(samples, labels, steps=1200):
    torch.manual_seed(77)
    x_np = np.concatenate([s["x"] for s in samples])
    x = torch.tensor(x_np, dtype=torch.float32)
    y = torch.tensor(np.concatenate(labels), dtype=torch.long)
    model = StateDNN(x_np.mean(axis=0), x_np.std(axis=0))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    generator = torch.Generator().manual_seed(91)
    curve = []
    for step in range(steps + 1):
        if step % 100 == 0 or step == steps:
            with torch.no_grad():
                logits = model(x)
                curve.append({"step": step,
                              "cross_entropy": nn.functional.cross_entropy(logits, y).item(),
                              "pseudo_label_accuracy": (logits.argmax(-1) == y).float().mean().item()})
        if step == steps:
            break
        idx = torch.randint(len(x), (128,), generator=generator)
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(model(x[idx]), y[idx])
        loss.backward()
        optimizer.step()
    priors = np.bincount(y.numpy(), minlength=3) / len(y)
    return model.eval(), priors, curve

def hybrid_scores(model, priors, x):
    with torch.no_grad():
        log_post = model(torch.as_tensor(x, dtype=torch.float32)).log_softmax(-1).numpy()
    return log_post.astype(np.float64) - np.log(priors)[None, :]

def bottleneck_data(samples, model):
    with torch.no_grad():
        return [{"x": model.features(torch.tensor(s["x"], dtype=torch.float32)).numpy().astype(np.float64),
                 "word": s["word"], "truth": s["truth"]} for s in samples]

def boundaries(path):
    return np.flatnonzero(path[1:] != path[:-1]) + 1

def evaluate(samples, score_function, stay):
    records = []
    n_correct_words = n_correct_frames = n_frames = 0
    boundary_error = []
    for index, s in enumerate(samples):
        emission = score_function(s["x"])
        # Uniform word prior. Sum over all complete paths for each word.
        scores = np.array([forward_backward(emission, order, stay)[0] + math.log(0.5)
                           for order in LEXICON])
        pred = int(np.argmax(scores))
        _, h = viterbi(emission, LEXICON[s["word"]], stay)
        n_correct_words += pred == s["word"]
        n_correct_frames += int((h == s["truth"]).sum())
        n_frames += len(h)
        errors = np.abs(boundaries(h) - boundaries(s["truth"]))
        boundary_error.extend(errors)
        records.append({"index": index, "word": s["word"], "predicted_word": pred,
                        "word_log_scores": scores, "forced_path": h,
                        "boundary_abs_errors": errors})
    return {"word_correct": int(n_correct_words), "utterances": len(samples),
            "word_accuracy": n_correct_words / len(samples),
            "forced_frame_correct": n_correct_frames, "frames": n_frames,
            "forced_frame_accuracy": n_correct_frames / n_frames,
            "boundary_mae_frames": float(np.mean(boundary_error)), "records": records}

def mechanism_labs():
    # A continuous density has units inverse to the observed feature.
    density = {"sigma": 0.1, "peak": 1 / (0.1 * math.sqrt(2 * math.pi)),
               "mass_between_minus_point1_and_point1": math.erf(1 / math.sqrt(2))}
    x = np.array([-1.2, -0.7, -0.1, 0.2, 0.8, 1.1])[:, None]
    means = np.array([-1., 0., 1.])[:, None]
    variance = np.full((3, 1), 0.25)
    stay = np.full(3, 0.6)
    emission = gaussian_log_density(x, means, variance)
    paths = []
    for n_a in range(1, 5):
        for n_b in range(1, 6 - n_a):
            n_c = 6 - n_a - n_b
            path = np.repeat([0, 1, 2], [n_a, n_b, n_c])
            log_prior = 3 * math.log(.6) + 3 * math.log(.4)
            log_joint = float(emission[np.arange(6), path].sum() + log_prior)
            paths.append({"states": "".join(STATE_NAMES[q] for q in path),
                          "durations": [n_a, n_b, n_c], "path_prior": math.exp(log_prior),
                          "joint_density": math.exp(log_joint), "log_joint": log_joint})
    log_z, gamma, self_counts, alpha = forward_backward(emission, (0, 1, 2), stay)
    best, h = viterbi(emission, (0, 1, 2), stay)
    enum_z = sum(p["joint_density"] for p in paths)
    for p in paths:
        p["posterior"] = p["joint_density"] / enum_z
    assert abs(enum_z - math.exp(log_z)) < 1e-14
    assert np.max(np.abs(gamma.sum(1) - 1)) < 1e-12
    assert abs(best - max(p["log_joint"] for p in paths)) < 1e-12
    hand = {"x": x, "means": means, "variances": variance, "stay": stay,
            "emission_density": np.exp(emission), "paths": paths, "path_count": len(paths),
            "sum_joint_density": enum_z, "forward_log_density": log_z,
            "best_path": "".join(STATE_NAMES[q] for q in h),
            "best_joint_density": math.exp(best), "best_posterior": math.exp(best-log_z),
            "gamma": gamma, "expected_self_counts": self_counts, "log_alpha": [[float(v) if np.isfinite(v) else None for v in row] for row in alpha]}
    priors = np.array([.9, .1])
    likelihood = np.array([.1, .6])
    marginal = float(priors @ likelihood)
    posterior = likelihood * priors / marginal
    lm = np.array([.7, .3])
    raw = posterior * lm
    correct = likelihood * lm
    ratio = posterior / priors * lm
    prior = {"training_state_prior": priors, "likelihood_x1": likelihood,
             "training_marginal_x1": marginal, "posterior": posterior,
             "decoding_word_prior": lm, "raw_posterior_word_scores": raw,
             "likelihood_word_scores": correct, "ratio_word_scores": ratio,
             "raw_normalized": raw / raw.sum(), "correct_normalized": correct / correct.sum()}
    matrices = np.array([[[1., 0.], [0., 1.]], [[1., .5], [-.5, 1.]]])
    vectors = np.array([[1., 0.], [0., 1.]])
    weight_vectors = np.array([[.7, -.2], [-.4, .6]])
    sg_means = np.einsum("idr,sr->sid", matrices, vectors)
    energies = vectors @ weight_vectors.T
    weights = np.exp(energies - energies.max(1, keepdims=True))
    weights /= weights.sum(1, keepdims=True)
    sg_variances = np.array([[.5, .8], [.7, .4]])
    probe = np.array([[.2, .4]])
    component = np.stack([np.exp(gaussian_log_density(probe, sg_means[s], sg_variances))[0]
                          for s in range(2)])
    sgmm = {"shared_mean_projections": matrices, "state_vectors": vectors,
            "shared_weight_vectors": weight_vectors, "shared_variances": sg_variances,
            "state_component_means": sg_means, "state_weights": weights,
            "probe_x": probe, "component_density": component,
            "state_density": (weights * component).sum(1)}
    counts = {"raw_states": 30 ** 3 * 3, "mixtures_per_state": 32, "feature_dimensions": 39,
              "gmm_parameters_per_state": 32 * (2 * 39 + 1) - 1,
              "untied_gmm_parameters": 30 ** 3 * 3 * (32 * (2 * 39 + 1) - 1),
              "tied_5000_gmm_parameters": 5000 * (32 * (2 * 39 + 1) - 1),
              "state_dnn_parameters": 51, "gaussian_hmm_parameters": 15}
    return {"density": density, "hand_hmm": hand, "prior_correction": prior,
            "sgmm": sgmm, "parameter_counts": counts}

def sharing_probe(model):
    updated = copy.deepcopy(model)
    before_weights = copy.deepcopy(updated.state_dict())
    for p in updated.head.parameters():
        p.requires_grad_(False)
    x = torch.tensor([[0., 0.]], dtype=torch.float32)
    before = updated(x).detach()
    target = before[0, 0] + 1.
    optimizer = torch.optim.SGD([p for p in updated.parameters() if p.requires_grad], lr=.02)
    optimizer.zero_grad()
    loss = .5 * (updated(x)[0, 0] - target) ** 2
    loss.backward()
    grads = {name: p.grad.detach().clone() for name, p in updated.named_parameters() if p.grad is not None}
    optimizer.step()
    after = updated(x).detach()
    head_delta = max(float((updated.state_dict()[k]-before_weights[k]).abs().max())
                     for k in ("head.weight", "head.bias"))
    result = {"input": x, "target_A_logit": target, "learning_rate": .02,
              "loss_before": loss.detach(), "logits_before": before, "logits_after": after,
              "logit_change": after-before, "head_parameter_max_change": head_delta,
              "updated_parameters": sum(p.numel() for p in updated.parameters() if p.requires_grad),
              "gradients": grads}
    return result, {"before": before_weights, "after": updated.state_dict(), "gradients": grads}

def save_figure(fig, name):
    fig.tight_layout()
    png = FIG / (name + ".png")
    webp = FIG / (name + ".webp")
    fig.savefig(png, dpi=160, facecolor="white")
    with Image.open(png) as im:
        im.save(webp, quality=93)
    plt.close(fig)
    return webp.relative_to(ROOT).as_posix()

def make_figures(result, datasets, models, evaluations, transformed):
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    figures = []
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.7))
    x = np.linspace(-.5, .5, 501)
    y = np.exp(gaussian_log_density(x[:, None], np.array([[0.]]), np.array([[.01]])))[:, 0]
    ax[0].plot(x, y, color=COLORS[1], lw=2.5)
    ax[0].fill_between(x, y, where=np.abs(x)<=.1, alpha=.3, color=COLORS[1])
    ax[0].set(title="Density peak = 3.9894", xlabel="Observed feature x", ylabel="Density")
    ax[0].text(-.46, 3.5, "Shaded probability = 0.6827", fontsize=11)
    x2 = np.linspace(-1.7, 1.9, 501)
    components = np.exp(gaussian_log_density(x2[:,None], np.array([[-.6],[.5]]), np.array([[.25**2],[.35**2]])))
    weighted = components * [.4,.6]
    ax[1].plot(x2, weighted[:,0], "--", color=COLORS[0], label="0.4 x component 1")
    ax[1].plot(x2, weighted[:,1], "--", color=COLORS[2], label="0.6 x component 2")
    ax[1].plot(x2, weighted.sum(1), color=COLORS[1], lw=2.5, label="Mixture density")
    ax[1].set(title="One state, two Gaussian components", xlabel="Observed feature x", ylabel="Density")
    ax[1].legend(fontsize=10)
    figures.append(save_figure(fig, "01-emission-density"))

    paths = sorted(result["mechanisms"]["hand_hmm"]["paths"], key=lambda p:p["posterior"], reverse=True)
    fig, ax = plt.subplots(figsize=(10,5.5))
    ax.barh([p["states"] for p in paths][::-1], [p["posterior"] for p in paths][::-1], color=COLORS[1])
    ax.set(xlabel="Posterior probability of complete path, given X and ABC",
           title="Six frames, three states: all 10 complete paths")
    figures.append(save_figure(fig, "02-alignment-paths"))

    prior = result["mechanisms"]["prior_correction"]
    fig, ax = plt.subplots(figsize=(9,5))
    xx = np.arange(2)
    ax.bar(xx-.17, prior["raw_normalized"], .34, label="Raw posterior x word prior", color=COLORS[0])
    ax.bar(xx+.17, prior["correct_normalized"], .34, label="Prior-corrected x word prior", color=COLORS[1])
    ax.set(xticks=xx, xticklabels=["Word/state A","Word/state B"], ylim=(0,1),
           ylabel="Normalized candidate score", title="Removing the training state prior changes the choice")
    ax.legend(loc="upper right", fontsize=10)
    figures.append(save_figure(fig, "03-prior-correction"))

    fig, ax = plt.subplots(1,2,figsize=(11,4.8))
    for name, model, color in [("Original features", models["gmm"], COLORS[1]), ("Bottleneck features", models["tandem"], COLORS[2])]:
        hist=model["history"]
        dest=ax[0] if name=="Original features" else ax[1]
        dest.plot([h["iteration"] for h in hist],[h["mean_nll_per_frame"] for h in hist],"o-",color=color)
        dest.set(title=name, xlabel="Baum-Welch iteration", ylabel="Mean negative log density / frame")
    fig.suptitle("Each curve uses its own feature coordinates", fontsize=14)
    figures.append(save_figure(fig, "04-baum-welch"))

    fig, ax = plt.subplots(1,2,figsize=(11.5,4.8))
    for name,color in [("dnn1",COLORS[1]),("dnn2",COLORS[0])]:
        curve=result["dnn_training"][name]
        ax[0].plot([q["step"] for q in curve],[q["cross_entropy"] for q in curve],label=name.upper(),color=color)
    ax[0].set(title="Training against each round's frame labels",xlabel="Adam update",ylabel="Mean cross entropy")
    ax[0].legend()
    names=["gmm","dnn1","dnn2","tandem"]
    vals=[evaluations[n]["test"]["word_accuracy"]*100 for n in names]
    bars=ax[1].bar([n.upper() for n in names],vals,color=[COLORS[2],COLORS[1],COLORS[0],"#6c5797"])
    ax[1].set(ylim=(0,110),ylabel="Word accuracy (%)",title="80 held-out synthetic utterances")
    for b,val in zip(bars,vals):ax[1].text(b.get_x()+b.get_width()/2,val+1,f"{val:.2f}",ha="center",fontsize=10)
    figures.append(save_figure(fig, "05-dnn-training-and-decoding"))

    selected=result["alignment_probe"]
    xx=np.asarray(selected["x"])
    fig, ax=plt.subplots(2,1,figsize=(11,6.7),gridspec_kw={"height_ratios":[2,1.3]})
    ax[0].plot(np.arange(len(xx)),xx[:,0],"o-",ms=3,label="Feature 1",color=COLORS[1])
    ax[0].plot(np.arange(len(xx)),xx[:,1],"o-",ms=3,label="Feature 2",color=COLORS[0])
    ax[0].set(title=f"Training index {selected['index']}: largest GMM to DNN1 alignment change",ylabel="Feature value",xlim=(-.5,len(xx)-.5))
    ax[0].legend(ncol=2,fontsize=10)
    from matplotlib.colors import ListedColormap
    ribbons=np.array([selected[k] for k in ("truth","gmm","dnn1","dnn2")])
    ax[1].imshow(ribbons,aspect="auto",interpolation="nearest",cmap=ListedColormap(COLORS),vmin=0,vmax=2)
    ax[1].set(yticks=range(4),yticklabels=["Known synthetic truth","GMM forced","DNN1 forced","DNN2 forced"],xlabel="Frame index (zero based)")
    for i,label in enumerate(STATE_NAMES):ax[1].plot([],[],color=COLORS[i],lw=7,label=label)
    ax[1].legend(loc="upper right",bbox_to_anchor=(1,1.5),ncol=3,fontsize=10)
    figures.append(save_figure(fig,"06-realignment"))

    raw=np.concatenate([s["x"] for s in datasets["train"]])
    z=np.concatenate([s["x"] for s in transformed["train"]])
    truth=np.concatenate([s["truth"] for s in datasets["train"]])
    fig, ax=plt.subplots(1,2,figsize=(11,5))
    for state,color in enumerate(COLORS):
        ax[0].scatter(raw[truth==state,0],raw[truth==state,1],s=8,alpha=.35,color=color,label=STATE_NAMES[state])
        ax[1].scatter(z[truth==state,0],z[truth==state,1],s=8,alpha=.35,color=color)
    ax[0].set(title="Original observations",xlabel="Feature 1",ylabel="Feature 2")
    ax[1].set(title="DNN1 linear bottleneck",xlabel="Bottleneck coordinate 1",ylabel="Bottleneck coordinate 2")
    ax[0].legend(title="Synthetic truth (plot only)",fontsize=10,title_fontsize=10)
    figures.append(save_figure(fig,"07-tandem-features"))

    sharing=result["sharing_probe"]
    before=np.asarray(plain(sharing["logits_before"]))[0]
    after=np.asarray(plain(sharing["logits_after"]))[0]
    fig, ax=plt.subplots(figsize=(9,5))
    xx=np.arange(3)
    ax.bar(xx-.18,before,.36,color=COLORS[1],label="Before shared-feature update")
    ax.bar(xx+.18,after,.36,color=COLORS[0],label="After one update targeting logit A")
    ax.set(xticks=xx,xticklabels=list(STATE_NAMES),ylabel="Logit",title="The output head stays fixed; shared features change")
    ax.legend(fontsize=10)
    figures.append(save_figure(fig,"08-shared-features"))
    return figures

def run(steps=1200, em_iterations=20):
    started=time.perf_counter()
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    FIG.mkdir(parents=True,exist_ok=True)
    datasets={"train":sample_data(60,20261114),"validation":sample_data(20,20261115),"test":sample_data(40,20261116)}
    for name,samples in datasets.items():save_data(samples,OUT/f"{name}-data.npz")
    mechanisms=mechanism_labs()
    print("Training transcript-conditioned Gaussian HMM",flush=True)
    gmm=fit_gaussian_hmm(datasets["train"],em_iterations)
    labels0=align(datasets["train"],lambda x:gaussian_scores(gmm,x),gmm["stay"])
    print("Training DNN1 from GMM forced alignments",flush=True)
    dnn1,prior1,curve1=train_dnn(datasets["train"],labels0,steps)
    labels1=align(datasets["train"],lambda x:hybrid_scores(dnn1,prior1,x),gmm["stay"])
    print("Training DNN2 from DNN1 forced alignments",flush=True)
    dnn2,prior2,curve2=train_dnn(datasets["train"],labels1,steps)
    transformed={name:bottleneck_data(s,dnn1) for name,s in datasets.items()}
    print("Training Tandem Gaussian HMM on DNN1 bottleneck features",flush=True)
    tandem=fit_gaussian_hmm(transformed["train"],em_iterations)
    models={"gmm":gmm,"dnn1":dnn1,"dnn2":dnn2,"tandem":tandem}
    functions={"gmm":lambda x:gaussian_scores(gmm,x),
               "dnn1":lambda x:hybrid_scores(dnn1,prior1,x),
               "dnn2":lambda x:hybrid_scores(dnn2,prior2,x),
               "tandem":lambda x:gaussian_scores(tandem,x)}
    evaluations={}
    for name in functions:
        source=transformed if name=="tandem" else datasets
        stay=tandem["stay"] if name=="tandem" else gmm["stay"]
        evaluations[name]={split:evaluate(samples,functions[name],stay) for split,samples in source.items()}
    changed=np.array([int((a!=b).sum()) for a,b in zip(labels0,labels1)])
    index=int(changed.argmax())
    sample=datasets["train"][index]
    labels2=align(datasets["train"],functions["dnn2"],gmm["stay"])
    sharing,sharing_weights=sharing_probe(dnn1)
    result={"id":"asr-hmm-2020","seed":20261114,"source_video":"XWTGY_PNABo",
            "mechanisms":mechanisms,
            "data_spec":{"lexicon":LEXICON,"state_mean":TRUE_MEANS,"state_variance":TRUE_VARIANCES,
                         "state_stay":TRUE_STAY,"duration":"independent positive geometric; no clipping",
                         "true_states_usage":"evaluation and labelled diagnostic plots only",
                         "split_sizes":{k:len(v) for k,v in datasets.items()},
                         "split_frames":{k:sum(len(s["x"]) for s in v) for k,v in datasets.items()}},
            "training_spec":{"em_iterations":em_iterations,"dnn_updates_each":steps,"dnn_seed":77,
                             "minibatch_seed":91,"batch_size":128,"optimizer":"Adam","learning_rate":.02,
                             "fixed_update_budget":True,"test_checkpoint_selection":False,
                             "dnn_architecture":"2 -> 8 tanh -> 2 linear bottleneck -> 3 logits",
                             "dnn_parameters":sum(p.numel() for p in dnn1.parameters()),
                             "hybrid_transition_parameters":"fixed from Gaussian HMM",
                             "decoder":"sum all complete paths per word, uniform word prior",
                             "alignment":"Viterbi constrained to known training word"},
            "gaussian_hmm":gmm,"tandem_hmm":tandem,"dnn_state_priors":{"dnn1":prior1,"dnn2":prior2},
            "dnn_training":{"dnn1":curve1,"dnn2":curve2},
            "evaluation":evaluations,
            "realignment":{"changed_frames":int(changed.sum()),
                           "changed_utterances":int((changed>0).sum()),"per_utterance":changed,
                           "total_frames":sum(len(a) for a in labels0)},
            "alignment_probe":{"index":index,"selection":"first training utterance attaining maximal GMM-to-DNN1 changed-frame count",
                               "word":sample["word"],"x":sample["x"],"truth":sample["truth"],
                               "gmm":labels0[index],"dnn1":labels1[index],"dnn2":labels2[index]},
            "sharing_probe":sharing,
            "versions":{"python_torch":torch.__version__,"numpy":np.__version__}}
    np.savez(OUT/"training-alignments.npz",gmm=np.concatenate(labels0),dnn1=np.concatenate(labels1),dnn2=np.concatenate(labels2))
    torch.save({"dnn1":dnn1.state_dict(),"dnn2":dnn2.state_dict(),"sharing":sharing_weights},OUT/"state-dnn-weights.pt")
    for split,samples in datasets.items():
        with torch.no_grad():
            x=torch.tensor(np.concatenate([s["x"] for s in samples]),dtype=torch.float32)
            np.savez(OUT/f"{split}-dnn-outputs.npz",dnn1_logits=dnn1(x).numpy(),dnn2_logits=dnn2(x).numpy(),
                     dnn1_bottleneck=dnn1.features(x).numpy())
    result["figures"]=make_figures(result,datasets,models,evaluations,transformed)
    result["elapsed_seconds"]=time.perf_counter()-started
    (OUT/"results.json").write_text(json.dumps(plain(result),ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    brief={name:{k:v for k,v in evaluations[name]["test"].items() if k!="records"} for name in evaluations}
    print(json.dumps(plain({"test":brief,"realignment":result["realignment"],"prior1":prior1,"prior2":prior2,
                            "elapsed_seconds":result["elapsed_seconds"],"figures":result["figures"]}),ensure_ascii=False),flush=True)
    return plain(result)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--steps",type=int,default=1200)
    parser.add_argument("--em-iterations",type=int,default=20)
    args=parser.parse_args()
    run(args.steps,args.em_iterations)
