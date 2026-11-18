"""ML2021 HW9: original checkpoint, attribution arithmetic and BERT coordinates.
Run from the project root with the pinned requirements in requirements-explainable-ai.txt.
"""
from __future__ import annotations
import ast
import copy
import contextlib
import importlib.metadata
import itertools
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/explainable-ai-workshop"
FIG = ROOT / "assets/experiments/explainable-ai-workshop"
SOURCE = ROOT / "sources/code/ml2021-hw09.ipynb"


@contextlib.contextmanager
def evaluation(model):
    previous = model.training
    model.eval()
    try:
        yield
    finally:
        model.train(previous)


def safe_scale(array):
    array = np.asarray(array)
    span = float(array.max() - array.min())
    return np.zeros_like(array) if span == 0 else (array - array.min()) / span


def load_official_classifier():
    notebook = json.loads(SOURCE.read_text(encoding="utf-8"))
    namespace = {"torch": torch, "nn": nn}
    exec(compile(ast.parse("".join(notebook["cells"][14]["source"])), str(SOURCE)+":cell14", "exec"), namespace)
    model = namespace["Classifier"]()
    checkpoint = torch.load(ROOT / "sources/data/ml2021-hw09/checkpoint.pth",
                            map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    model.requires_grad_(False)
    return model, int(checkpoint["epoch"])


def load_rgb(path):
    with Image.open(path) as source:
        image = source.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
        rgb = np.array(image, dtype=np.float32) / 255.0
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)


def selected_score(logits, target, kind="logit"):
    labels = torch.full((logits.shape[0],), int(target), device=logits.device, dtype=torch.long)
    if kind == "logit":
        return logits[:, target]
    if kind == "probability":
        return logits.softmax(-1)[:, target]
    if kind == "cross_entropy":
        return F.cross_entropy(logits, labels, reduction="none")
    raise ValueError(kind)


def input_gradient(model, inputs, target, kind="logit"):
    x = inputs.detach().clone().requires_grad_(True)
    with evaluation(model), torch.enable_grad():
        score = selected_score(model(x), target, kind)
        gradient, = torch.autograd.grad(score.sum(), x)
    return gradient.detach()


def integrated_gradients(model, inputs, baseline, target, steps=32):
    """Trapezoid rule with both endpoints; returns signed attributions."""
    if steps < 1 or inputs.shape != baseline.shape:
        raise ValueError("steps and baseline shape")
    delta = inputs.detach() - baseline.detach()
    total = torch.zeros_like(inputs)
    with evaluation(model), torch.enable_grad():
        for index in range(steps + 1):
            alpha = index / steps
            x = (baseline + alpha * delta).detach().requires_grad_(True)
            score = selected_score(model(x), target).sum()
            gradient, = torch.autograd.grad(score, x)
            total += gradient.detach() * (0.5 if index in (0, steps) else 1.0)
    return delta * total / steps


def smooth_grad(model, inputs, target, samples=24, fraction=0.15, seed=16,
                absolute_before_average=False):
    if samples < 1 or fraction < 0:
        raise ValueError("samples or noise fraction")
    generator = torch.Generator(device=inputs.device).manual_seed(seed)
    std = fraction * float(inputs.max() - inputs.min())
    total = torch.zeros_like(inputs)
    for _ in range(samples):
        noise = torch.randn(inputs.shape, generator=generator,
                            device=inputs.device, dtype=inputs.dtype) * std
        gradient = input_gradient(model, inputs + noise, target)
        total += gradient.abs() if absolute_before_average else gradient
    return total / samples, std


def filter_activation_and_ascent(model, inputs, layer_index=6, channel=0, steps=16, lr=0.03):
    """Start from a cloned image, ascend a mean activation, project to [0,1]."""
    captured = {}
    def hook(_module, _args, output):
        captured["output"] = output
    layer = model.cnn[layer_index]
    handle = layer.register_forward_hook(hook)
    original = inputs.detach().clone()
    x = original.clone().requires_grad_(True)
    history = []
    try:
        with evaluation(model):
            with torch.no_grad():
                model(original)
                activation = captured["output"][:, channel].clone()
            optimizer = torch.optim.Adam([x], lr=lr)
            for _ in range(steps):
                optimizer.zero_grad(set_to_none=True)
                model(x)
                objective = captured["output"][:, channel].mean()
                gradient, = torch.autograd.grad(-objective, x)
                x.grad = gradient
                optimizer.step()
                with torch.no_grad():
                    x.clamp_(0, 1)
                history.append(float(objective.detach()))
            with torch.no_grad():
                model(x)
                final = float(captured["output"][:, channel].mean())
    finally:
        handle.remove()
    return activation, x.detach(), history, final


def original_ig_class_on_cpu():
    """Use original cell35 class, changing only .cuda() calls to identity."""
    class RemoveCuda(ast.NodeTransformer):
        def visit_Call(self, node):
            node = self.generic_visit(node)
            if isinstance(node.func, ast.Attribute) and node.func.attr == "cuda":
                return node.func.value
            return node
    notebook = json.loads(SOURCE.read_text(encoding="utf-8"))
    tree = ast.parse("".join(notebook["cells"][35]["source"]))
    tree.body = [node for node in tree.body if isinstance(node, ast.ClassDef)]
    tree = ast.fix_missing_locations(RemoveCuda().visit(tree))
    namespace = {"np": np, "torch": torch}
    exec(compile(tree, str(SOURCE)+":cell35-cpu", "exec"), namespace)
    return namespace["IntegratedGradients"]


def attribution_arithmetic():
    class LinearScores(nn.Module):
        def forward(self, x):
            weights = x.new_tensor([[2.0, -1.0], [-1.0, 3.0]])
            return x @ weights.T
    model = LinearScores()
    x = torch.tensor([[0.5, 0.25]], dtype=torch.float64)
    gradients = {kind: input_gradient(model, x, 0, kind).tolist()
                 for kind in ["logit", "probability", "cross_entropy"]}
    probabilities = model(x).softmax(-1)
    expected_ce = probabilities @ x.new_tensor([[2., -1.], [-1., 3.]]) - x.new_tensor([[2., -1.]])
    assert torch.allclose(torch.tensor(gradients["cross_entropy"], dtype=expected_ce.dtype), expected_ce, atol=1e-12)
    repeated = x.repeat(2, 1).requires_grad_(True)
    batch_loss = F.cross_entropy(model(repeated), torch.tensor([0, 0]))
    batch_gradient, = torch.autograd.grad(batch_loss, repeated)
    assert torch.allclose(batch_gradient[0] * 2, expected_ce[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        raw_constant = (np.ones((2, 2)) - 1) / 0
    assert not np.isfinite(raw_constant).all() and np.isfinite(safe_scale(np.ones((2, 2)))).all()

    class AffineScore(nn.Module):
        def forward(self, values):
            return (2 * values[:, 0] + 3 * values[:, 1] + 5).unsqueeze(-1)
    affine = AffineScore()
    original = original_ig_class_on_cpu()
    inp = torch.tensor([[2.0, 4.0]])
    old = original(affine).generate_integrated_gradients(inp, 0, 10)
    fixed = integrated_gradients(affine, inp, torch.zeros_like(inp), 0, 10)
    output_delta = float((affine(inp) - affine(torch.zeros_like(inp))).item())
    assert np.allclose(old, [2, 3]) and torch.allclose(fixed, torch.tensor([[4., 12.]]))
    assert abs(float(fixed.sum()) - output_delta) < 1e-7
    shifted_base = torch.ones_like(inp)
    shifted = integrated_gradients(affine, inp, shifted_base, 0, 10)
    assert torch.allclose(shifted, torch.tensor([[2., 9.]]))

    class QuadraticScore(nn.Module):
        def forward(self, values):
            return (3 * values[:, 0] + 2 * values[:, 1].square()).unsqueeze(-1)
    quadratic = QuadraticScore()
    qx = torch.tensor([[2., 3.]], dtype=torch.float64)
    qbase = torch.tensor([[0., 1.]], dtype=torch.float64)
    qig = integrated_gradients(quadratic, qx, qbase, 0, 10)
    assert torch.allclose(qig, qx.new_tensor([[6., 16.]]), atol=1e-12)

    generator = torch.Generator().manual_seed(16)
    unit_noise = torch.randn(200000, generator=generator, dtype=torch.float64)
    noise = []
    for image_range in [1.0, 0.5, 0.2]:
        original_sigma = 0.4 / image_range
        original_std = original_sigma ** 2
        corrected_std = 0.4 * image_range
        noise.append({"range":image_range, "original_sigma_variable":original_sigma,
                      "original_normal_std":original_std,
                      "empirical_original_std":float((unit_noise * original_std).std(unbiased=False)),
                      "fraction_times_range_std":corrected_std})
    return {"logits":model(x).tolist(), "probabilities":probabilities.tolist(),
            "gradients":gradients, "cross_entropy_mean_batch2_gradient":batch_gradient.tolist(),
            "constant_normalization_original_finite":bool(np.isfinite(raw_constant).all()),
            "constant_normalization_fixed":safe_scale(np.ones((2,2))).tolist(),
            "original_ig":{"input":inp.tolist(), "baseline":[[0.,0.]], "average_gradient":old.tolist(),
                           "sum":float(np.sum(old)), "score_difference":output_delta},
            "fixed_ig":{"attributions":fixed.tolist(), "sum":float(fixed.sum()),
                        "shifted_baseline":shifted_base.tolist(), "shifted_attributions":shifted.tolist(),
                        "quadratic_attributions":qig.tolist(), "quadratic_delta":22.0},
            "smoothgrad_noise":noise,
            "absolute_order":{"signed_gradients":[1.,-1.],"abs_mean":0.,"mean_abs":1.}}


def lime_arithmetic():
    from lime.lime_image import LimeImageExplainer
    from lime.lime_base import LimeBase
    from sklearn.metrics import pairwise_distances
    from sklearn.linear_model import Ridge
    image = np.ones((2, 2, 3), dtype=np.float64)
    one_based = np.array([[1,1],[2,2]])
    captured = []
    def observe(batch):
        captured.extend(np.array(batch))
        return np.ones((len(batch), 2)) * 0.5
    results = []
    for segments in [one_based, one_based - 1]:
        captured.clear()
        explainer = LimeImageExplainer(random_state=16)
        data, _ = explainer.data_labels(image, np.zeros_like(image), segments, observe, 64, batch_size=8)
        zero_rows = np.flatnonzero((data == 0).all(axis=1))
        assert len(zero_rows) > 0
        all_off = captured[int(zero_rows[0])]
        results.append({"segments":segments.tolist(),"all_zero_mask_index":int(zero_rows[0]),
                        "all_zero_image_channel0":all_off[:,:,0].tolist(),
                        "last_region_always_one":bool(all(np.all(a[segments == segments.max()] == 1) for a in captured))})
    assert results[0]["last_region_always_one"] and not results[1]["last_region_always_one"]
    z = np.array([[1,1],[1,0],[0,1],[0,0]], dtype=float)
    values = 0.2 + 0.6*z[:,0] - 0.1*z[:,1]
    distances = pairwise_distances(z, z[:1], metric="cosine").ravel()
    base = LimeBase(lambda d: np.sqrt(np.exp(-d*d / 0.25**2)), random_state=16)
    intercept, coefficients, r2, local_prediction = base.explain_instance_with_data(
        z, values[:,None], distances, 0, 2, feature_selection="none",
        model_regressor=Ridge(alpha=0.0, fit_intercept=True))
    coeff = dict(coefficients)
    assert np.allclose([intercept, coeff[0], coeff[1]], [.2,.6,-.1])
    constant11 = lambda batch: np.tile(np.arange(11,dtype=float), (len(batch),1))
    e = LimeImageExplainer(random_state=16).explain_instance(
        image, constant11, num_samples=32, segmentation_fn=lambda _:one_based-1, num_features=2)
    try:
        e.get_image_and_mask(0)
        missing_label_rejected=False
    except KeyError:
        missing_label_rejected=True
    explicit = LimeImageExplainer(random_state=16).explain_instance(
        image, constant11, labels=(0,), top_labels=None, num_samples=32,
        segmentation_fn=lambda _:one_based-1, num_features=2)
    assert missing_label_rejected and 0 in explicit.local_exp
    return {"segmentation_index_counterexample":results, "weighted_surrogate":{
        "z":z.tolist(),"scores":values.tolist(),"distances":distances.tolist(),
        "intercept":float(intercept),"coefficients":{str(k):float(v) for k,v in coeff.items()},
        "weighted_r2":float(r2),"local_prediction":float(local_prediction[0])},
        "default_top_labels":[int(i) for i in e.top_labels], "requested_label0_missing":missing_label_rejected,
        "explicit_label0_available":0 in explicit.local_exp}


def cnn_examples():
    from lime.lime_image import LimeImageExplainer
    from skimage.segmentation import slic, mark_boundaries
    model, epoch = load_official_classifier()
    acquisition = json.loads((ROOT / "sources/notes/catalog-explainable-ai-extra-images.json").read_text(encoding="utf-8"))
    rows = acquisition["images"]
    images = [load_rgb(ROOT / row["path"]) for row in rows]
    with torch.no_grad():
        logits = model(torch.cat(images))
        probabilities = logits.softmax(-1)
    predictions = [{"path":r["path"],"label":r["label"],"prediction":int(logits[i].argmax()),
                    "logits":logits[i].tolist(),"probabilities":probabilities[i].tolist()}
                   for i,r in enumerate(rows)]
    x = images[0]
    original_pixels = x.clone()
    target = predictions[0]["prediction"]
    started = time.perf_counter()
    ce = input_gradient(model, x, target, "cross_entropy")
    logit_gradient = input_gradient(model, x, target)
    smooth_signed, std = smooth_grad(model, x, target, samples=24, fraction=.15)
    smooth_magnitude, _ = smooth_grad(model, x, target, samples=24, fraction=.15,
                                     absolute_before_average=True)
    # Reuse one fine grid for the 16,32,64-step comparisons.
    delta = x.clone()
    path_gradients = []
    with torch.enable_grad():
        for index in range(65):
            point = (x * (index / 64)).detach().requires_grad_(True)
            value = model(point)[:, target].sum()
            gradient, = torch.autograd.grad(value, point)
            path_gradients.append(gradient.detach())
    with torch.no_grad():
        output_difference = float((model(x) - model(torch.zeros_like(x)))[0,target])
    convergence = []
    attrs = None
    for steps in [16,32,64]:
        subset = path_gradients[::64//steps]
        integral = sum(subset[1:-1], torch.zeros_like(x)) + .5*(subset[0]+subset[-1])
        attrs = delta * integral / steps
        convergence.append({"steps":steps,"attribution_sum":float(attrs.sum()),
                            "output_difference":output_difference,
                            "absolute_residual":abs(float(attrs.sum())-output_difference)})
    activation, ascended, ascent_history, final_activation = filter_activation_and_ascent(model,x)
    assert torch.equal(x, original_pixels)
    assert len(model.cnn[6]._forward_hooks) == 0
    assert all(parameter.grad is None for parameter in model.parameters())

    rgb = x[0].permute(1,2,0).numpy()
    segments = slic(rgb, n_segments=25, compactness=5, sigma=1, start_label=0)
    _, dense = np.unique(segments, return_inverse=True)
    segments = dense.reshape(segments.shape)
    @torch.no_grad()
    def predict_probability(batch):
        inputs = torch.from_numpy(np.asarray(batch,dtype=np.float32)).permute(0,3,1,2)
        return model(inputs).softmax(-1).numpy()
    explanation = LimeImageExplainer(random_state=16).explain_instance(
        rgb.astype(np.float64), predict_probability, labels=(target,), top_labels=None,
        segmentation_fn=lambda _:segments, num_samples=128, batch_size=4, num_features=8)
    highlighted, mask = explanation.get_image_and_mask(
        target, positive_only=False, hide_rest=False, num_features=8, min_weight=0.0)
    coeffs = [(int(k),float(v)) for k,v in explanation.local_exp[target]]
    elapsed = time.perf_counter()-started

    fig,axes=plt.subplots(2,3,figsize=(12,8))
    axes[0,0].imshow(rgb);axes[0,0].set_title(f"Official HW3 image; CNN target={target}")
    for ax,g,title in [(axes[0,1],ce,"CE sensitivity"),(axes[0,2],logit_gradient,"Target-logit sensitivity"),
                       (axes[1,0],smooth_magnitude,"Mean absolute noisy gradients; n=24")]:
        values=g[0].abs().amax(0).numpy()
        ax.imshow(values,cmap="inferno",vmin=0,vmax=max(float(np.quantile(values,.99)),1e-12))
        ax.set_title(title)
    signed=attrs[0].sum(0).numpy();vmax=max(float(np.quantile(np.abs(signed),.99)),1e-12)
    axes[1,1].imshow(signed,cmap="RdBu_r",vmin=-vmax,vmax=vmax)
    axes[1,1].set_title("Signed IG; baseline=black; 64 steps")
    axes[1,2].imshow(mark_boundaries(np.clip(highlighted,0,1),segments))
    axes[1,2].set_title(f"LIME target probability; R2={explanation.score:.3f}")
    for ax in axes.ravel():ax.axis("off")
    fig.tight_layout();fig.savefig(FIG/"cnn-attributions.png",dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(10,3.6))
    axes[0].imshow(rgb);axes[0].set_title("Start: original image")
    axes[1].imshow(activation[0].numpy(),cmap="viridis");axes[1].set_title("cnn[6], channel 0: activation")
    axes[2].imshow(ascended[0].permute(1,2,0).numpy());axes[2].set_title("16 ascent steps; clamp [0,1]")
    for ax in axes:ax.axis("off")
    fig.tight_layout();fig.savefig(FIG/"filter-ascent.png",dpi=150);plt.close(fig)
    np.savez_compressed(OUT/"cnn-attributions.npz",input=rgb,
                        ce_gradient=ce.numpy(),logit_gradient=logit_gradient.numpy(),
                        smooth_signed=smooth_signed.numpy(),smooth_mean_abs=smooth_magnitude.numpy(),
                        ig=attrs.numpy(),segments=segments,lime_mask=mask,
                        filter_activation=activation.numpy(),ascended=ascended.numpy())
    return {"source_notebook_cell":14,"checkpoint_epoch":epoch,"parameters":sum(p.numel() for p in model.parameters()),
            "input_shape":list(x.shape),"input_range":[float(x.min()),float(x.max())],
            "predictions":predictions,"attribution_target":target,"smoothgrad_samples":24,"smoothgrad_std":std,
            "smoothgrad_abs_mean_vs_mean_abs_max_difference":float((smooth_signed.abs()-smooth_magnitude).abs().max()),
            "ig":convergence,"filter":{"layer_index":6,"channel":0,"activation_shape":list(activation.shape),
             "objective":"mean of chosen filter; image starts from the source image; projection [0,1]",
             "history":ascent_history,"final":final_activation,"input_max_change":float((x-original_pixels).abs().max()),
             "remaining_hooks":len(model.cnn[6]._forward_hooks),"model_parameter_gradients":sum(p.grad is not None for p in model.parameters())},
            "lime":{"samples":128,"seed":16,"segment_count":int(np.unique(segments).size),
             "segment_min":int(segments.min()),"segment_max":int(segments.max()),
             "target":target,"target_kind":"softmax probability","top_labels":None,
             "coefficients":coeffs,"intercept":float(explanation.intercept[target]),
             "local_prediction":float(explanation.local_pred[0]),"model_probability":float(probabilities[0,target]),
             "weighted_training_r2":float(explanation.score),"mask_unique":np.unique(mask).tolist()},
            "attribution_elapsed_seconds":elapsed}


def cosine_matrix(x):
    x=np.asarray(x,dtype=np.float64)
    norms=np.linalg.norm(x,axis=1,keepdims=True)
    if np.any(norms==0):raise ValueError("zero vector has undefined cosine")
    normalized=x/norms
    return normalized@normalized.T


def euclidean_matrix(x):
    x=np.asarray(x,dtype=np.float64)
    return np.linalg.norm(x[:,None]-x[None,:],axis=-1)


def pca_arithmetic():
    from sklearn.decomposition import PCA
    x=np.array([[10,0,0],[-10,0,0],[0,6,0],[0,-6,0],[0,0,1],[0,0,-1]],dtype=float)
    pca=PCA(n_components=2,svd_solver="full")
    xy=pca.fit_transform(x)
    full_distance=float(np.linalg.norm(x[-2]-x[-1]))
    projected_distance=float(np.linalg.norm(xy[-2]-xy[-1]))
    assert full_distance==2 and projected_distance < 1e-12
    vectors=np.array([[1,0],[2,0],[0,1]],dtype=float)
    cosine=cosine_matrix(vectors);l2=euclidean_matrix(vectors)
    assert cosine[0,1]==1 and l2[0,1]==1
    return {"input":x.tolist(),"pca_components":pca.components_.tolist(),
            "explained_variance_ratio":pca.explained_variance_ratio_.tolist(),
            "retained_fraction":float(pca.explained_variance_ratio_.sum()),
            "pair_full_distance":full_distance,"pair_projected_distance":projected_distance,
            "simple_vectors":vectors.tolist(),"simple_cosine":cosine.tolist(),"simple_l2":l2.tolist()}


def bert_examples():
    from transformers import BertModel,BertTokenizerFast
    from sklearn.decomposition import PCA
    folder=ROOT/"sources/code/ml2021-hw09-bert-base-chinese"
    tokenizer=BertTokenizerFast.from_pretrained(folder,local_files_only=True)
    model=BertModel.from_pretrained(folder,local_files_only=True,add_pooling_layer=False,
                                   attn_implementation="eager").eval()
    model.requires_grad_(False)
    namespace={}
    notebook=json.loads(SOURCE.read_text(encoding="utf-8"))
    exec("".join(notebook["cells"][58]["source"]),namespace)
    sentences=namespace["sentences"];indices=namespace["select_word_index"]
    encoded=tokenizer(sentences,padding=True,return_tensors="pt",return_offsets_mapping=True)
    offsets=encoded.pop("offset_mapping")
    with torch.no_grad():
        outputs=model(**encoded,output_hidden_states=True)
    alignments=[];all_layers=[]
    for index,sentence in enumerate(sentences):
        start=sentence.index("蘋果");end=start+2
        token_ids=[j for j,(a,b) in enumerate(offsets[index].tolist()) if b>start and a<end]
        first=encoded.word_to_tokens(index,indices[index]).start
        expected=encoded.char_to_token(index,start)
        assert first==expected==token_ids[0]
        alignments.append({"id":index,"sentence":sentence,"source_word_index":indices[index],
                           "char_span":[start,end],"first_token_index":first,"token_indices":token_ids,
                           "tokens":tokenizer.convert_ids_to_tokens(encoded["input_ids"][index,token_ids].tolist())})
    for hidden in outputs.hidden_states:
        all_layers.append(np.stack([hidden[i,row["first_token_index"]].numpy()
                                    for i,row in enumerate(alignments)]))
    all_layers=np.stack(all_layers)
    statistics=[]
    matrices={}
    for layer in [0,6,12]:
        vectors=all_layers[layer];cos=cosine_matrix(vectors);l2=euclidean_matrix(vectors)
        fruit=cos[:5,:5][np.triu_indices(5,1)]
        company=cos[5:,5:][np.triu_indices(5,1)]
        across=cos[:5,5:].ravel()
        statistics.append({"layer":layer,"fruit_mean_cosine":float(fruit.mean()),
                           "company_mean_cosine":float(company.mean()),
                           "across_mean_cosine":float(across.mean()),
                           "cosine_0_7":float(cos[0,7]),"cosine_0_2":float(cos[0,2]),
                           "l2_0_7":float(l2[0,7]),"l2_0_2":float(l2[0,2])})
        matrices[str(layer)]={"cosine":cos.tolist(),"l2":l2.tolist()}
    phrase_embeddings=np.stack([outputs.hidden_states[12][i,row["token_indices"]].mean(0).numpy()
                                for i,row in enumerate(alignments)])
    phrase_cos=cosine_matrix(phrase_embeddings)
    mixed_sentence="今天 bought 蘋果"
    mixed=tokenizer(mixed_sentence,return_offsets_mapping=True)
    char_index=mixed_sentence.index("蘋")
    wrong=mixed.word_to_tokens(char_index)
    right=mixed.char_to_token(char_index)
    assert wrong is None and right is not None
    question="艾蜜莉害怕什麼？";context="艾蜜莉是一隻狼。狼害怕貓。貓害怕羊。"
    pair=tokenizer(question,context,return_tensors="pt",return_offsets_mapping=True)
    pair_offsets=pair.pop("offset_mapping");sequence_ids=pair.sequence_ids(0)
    answer_start=context.index("貓");answer_end=answer_start+1
    answer_tokens=[i for i,((a,b),seq) in enumerate(zip(pair_offsets[0].tolist(),sequence_ids))
                   if seq==1 and b>answer_start and a<answer_end]
    decoded_match=[i for i,t in enumerate(tokenizer.convert_ids_to_tokens(pair["input_ids"][0].tolist())) if t=="貓"]
    assert len(answer_tokens)==1 and len(decoded_match)==2
    with torch.no_grad():
        pair_output=model(**pair,output_hidden_states=True,output_attentions=True)
    hidden_shapes=[list(h.shape) for h in pair_output.hidden_states]
    attention=pair_output.attentions[2][0,2].numpy()
    valid=pair["attention_mask"][0].bool().numpy()
    assert np.max(np.abs(attention.sum(-1)-1))<1e-5
    qindex=1
    top=np.argsort(attention[qindex])[::-1][:5].tolist()
    pca_views=[]
    for layer in [1,6,12]:
        hidden=pair_output.hidden_states[layer][0].numpy()
        pca=PCA(n_components=2,svd_solver="full")
        xy=pca.fit_transform(hidden)
        pca_views.append({"layer":layer,"xy":xy.tolist(),
                          "explained_variance_ratio":pca.explained_variance_ratio_.tolist()})
    # A shared projection provides a single basis for the layers being compared.
    selected=np.concatenate([pair_output.hidden_states[layer][0].numpy() for layer in [1,6,12]])
    shared=PCA(n_components=2,svd_solver="full").fit(selected)
    shared_xy=[shared.transform(pair_output.hidden_states[layer][0].numpy()) for layer in [1,6,12]]

    fig,axes=plt.subplots(1,4,figsize=(17,4.4))
    for ax,layer in zip(axes[:3],[0,6,12]):
        image=ax.imshow(matrices[str(layer)]["cosine"],vmin=-1,vmax=1,cmap="coolwarm")
        ax.set_title(f"Apple token: layer {layer} cosine");ax.set_xticks(range(10));ax.set_yticks(range(10))
    fig.colorbar(image,ax=axes[:3].tolist(),shrink=.7,location="bottom")
    image2=axes[3].imshow(matrices["12"]["l2"],cmap="viridis")
    axes[3].set_title("Layer 12 Euclidean distance");axes[3].set_xticks(range(10));axes[3].set_yticks(range(10))
    fig.colorbar(image2,ax=axes[3],shrink=.7,location="bottom")
    fig.savefig(FIG/"bert-apple-matrices.png",dpi=150,bbox_inches="tight");plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.8))
    for ax,view in zip(axes,pca_views):
        xy=np.array(view["xy"])
        colors=["blue" if i in answer_tokens else "red" if seq==0 else "green" if seq==1 else "gray"
                for i,seq in enumerate(sequence_ids)]
        ax.scatter(xy[:,0],xy[:,1],c=colors,s=24)
        for i in answer_tokens+[qindex]:ax.annotate(str(i),xy[i],xytext=(3,3),textcoords="offset points")
        ratio=sum(view["explained_variance_ratio"])
        ax.set_title(f"Layer {view['layer']}; variance={ratio:.1%}")
        ax.set_xlabel("PC1 (fit separately)");ax.set_ylabel("PC2")
    fig.tight_layout();fig.savefig(FIG/"bert-pca-layers.png",dpi=150);plt.close(fig)
    np.savez_compressed(OUT/"bert-selected-states.npz",apple_first_character=all_layers,
                        apple_phrase_layer12=phrase_embeddings,
                        pair_hidden_states=np.stack([h[0].numpy() for h in pair_output.hidden_states]),
                        pair_attention_layer3_head3=attention,shared_xy=np.stack(shared_xy))
    del model
    return {"model_id":"google-bert/bert-base-chinese","weights":"sources/code/ml2021-hw09-bert-base-chinese/model.safetensors",
            "source_cell":58,"source_sentences_unchanged":True,"input_shape":list(encoded["input_ids"].shape),
            "hidden_state_count":len(outputs.hidden_states),"selected_embeddings_shape":list(all_layers.shape),
            "selection":"first character 蘋, matching original source for these ten sentences",
            "alignment":alignments,"statistics":statistics,"matrices":matrices,
            "phrase_mean_pool_cosine_layer12":phrase_cos.tolist(),
            "mixed_script_counterexample":{"sentence":mixed_sentence,"character_index":char_index,
              "word_to_tokens_at_character_index":None,"char_to_token":right,
              "tokens":tokenizer.convert_ids_to_tokens(mixed["input_ids"])},
            "pca_demo":{"question":question,"context":context,"answer":"貓","answer_char_span":[answer_start,answer_end],
              "sequence_ids":sequence_ids,"tokens":tokenizer.convert_ids_to_tokens(pair["input_ids"][0].tolist()),
              "hidden_shapes":hidden_shapes,"true_answer_token_indices":answer_tokens,
              "decoded_word_match_indices":decoded_match,"views":pca_views,
              "shared_explained_variance_ratio":shared.explained_variance_ratio_.tolist()},
            "attention_demo":{"layer_index":2,"head_index":2,"query_token_index":qindex,
              "matrix_shape":list(attention.shape),"row_sum_max_error":float(np.max(np.abs(attention.sum(-1)-1))),
              "top_key_token_indices":top,"top_key_weights":[float(attention[qindex,i]) for i in top]}}


def main():
    OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);torch.manual_seed(2021);np.random.seed(2021)
    report={"date":"2026-11-10","python":platform.python_version(),"device":"cpu","threads":2,
            "versions":{k:importlib.metadata.version(k) for k in
                        ["torch","numpy","matplotlib","transformers","lime","scikit-image","scikit-learn","Pillow"]}}
    started=time.perf_counter()
    for name,function in [("attribution_arithmetic",attribution_arithmetic),("lime_arithmetic",lime_arithmetic),
                          ("pca_arithmetic",pca_arithmetic),("cnn",cnn_examples),("bert",bert_examples)]:
        print(json.dumps({"phase":name,"status":"started"}),flush=True)
        report[name]=function()
        (OUT/"checks.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        print(json.dumps({"phase":name,"status":"complete"}),flush=True)
    report["elapsed_seconds"]=time.perf_counter()-started
    report["passed"]=True
    (OUT/"checks.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({"passed":True,"results":str(OUT/"checks.json"),"elapsed_seconds":report["elapsed_seconds"]}),flush=True)


if __name__=="__main__":
    main()
