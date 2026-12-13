"""Run 2023 LIME functions with the available 2021 checkpoint and HW3 images."""
from __future__ import annotations
import ast
import contextlib
import io
from pathlib import Path
import numpy as np
import torch
from torch import nn
from PIL import Image
from lime import lime_image
from skimage.segmentation import slic
from sklearn.metrics import pairwise_distances, r2_score
from ml2023_hw9_mechanics import ROOT, OFFICIAL, cell_source, source_functions, original_mask, write_json

class CpuCalls(ast.NodeTransformer):
    def visit_Call(self, node):
        node = self.generic_visit(node)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "cuda":
            return node.func.value
        return node

class CapturingExplainer(lime_image.LimeImageExplainer):
    def data_labels(self, *args, **kwargs):
        data, labels = super().data_labels(*args, **kwargs)
        self.captured_data = data.copy()
        self.captured_labels = labels.copy()
        return data, labels

def load_classifier():
    ns = source_functions(13, ["Classifier"], {"nn": nn})
    model = ns["Classifier"]()
    checkpoint_path = ROOT / "sources/data/ml2021-hw09/checkpoint.pth"
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval().requires_grad_(False)
    return model, {"definition": str(OFFICIAL.relative_to(ROOT)) + ":cell13",
                   "checkpoint": str(checkpoint_path.relative_to(ROOT)),
                   "checkpoint_year": 2021, "epoch": int(ckpt["epoch"]),
                   "parameters": sum(p.numel() for p in model.parameters())}

def make_predict(model):
    tree = ast.parse(cell_source(20))
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "predict"]
    tree = ast.fix_missing_locations(CpuCalls().visit(tree))
    ns = {"torch": torch, "model": model}
    exec(compile(tree, str(OFFICIAL) + ":cell20-cpu", "exec"), ns)
    original_predict = ns["predict"]
    def predict(x):
        with torch.no_grad():
            return original_predict(x)
    return predict

def load_image(name):
    path = ROOT / "sources/data/ml2021-hw09/hw3-validation" / name
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR),
                         dtype=np.float32) / 255.
    return rgb.astype(np.float64), path

def region_means(image, regions):
    out = image.copy()
    for region in np.unique(regions):
        out[regions == region] = image[regions == region].mean(axis=0)
    return out

def linear_values(exp, target, data):
    coefs = np.zeros(data.shape[1], dtype=np.float64)
    for feature, weight in exp.local_exp[target]:
        coefs[feature] = weight
    return float(exp.intercept[target]) + data @ coefs, coefs

def neighborhood_weights(data):
    d = pairwise_distances(data, np.ones((1, data.shape[1])), metric="cosine").ravel()
    return np.sqrt(np.exp(-(d ** 2) / .25 ** 2))

def run(config, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    model, model_meta = load_classifier()
    predict = make_predict(model)
    image, image_path = load_image(config["image"])
    true_label = int(config["image"].split("-")[1].split("_")[0])
    logits = predict(image[None])[0]
    target = int(logits.argmax())
    top5 = np.argsort(logits)[-5:][::-1].tolist()
    regions1 = slic(image, n_segments=int(config["segments"]), compactness=1, sigma=1,
                    start_label=1)
    k = len(np.unique(regions1))
    summaries = {}
    saved_masks = {}
    log = io.StringIO()
    for name, regions in [("one_based", regions1), ("zero_based", regions1 - 1)]:
        explainer = CapturingExplainer(random_state=int(config["seed"]))
        with contextlib.redirect_stderr(log):
            exp = explainer.explain_instance(
                image=image, classifier_fn=predict, segmentation_fn=lambda _x, r=regions: r,
                num_samples=int(config["samples"]), batch_size=int(config["batch"]))
        train_data = explainer.captured_data.copy()
        train_y = explainer.captured_labels.copy()
        saved_masks[name] = train_data
        fitted, coefficients = linear_values(exp, target, train_data)
        train_weights = neighborhood_weights(train_data)
        train_r2 = r2_score(train_y[:, target], fitted, sample_weight=train_weights)
        mean_image = region_means(image, regions)
        all_off = image.copy()
        off_mask = original_mask(np.zeros(k, dtype=int), regions)
        all_off[off_mask] = mean_image[off_mask]
        all_off_logits = predict(all_off[None])[0]

        explainer.random_state = np.random.RandomState(int(config["seed"]) + 1)
        with contextlib.redirect_stderr(log):
            heldout_data, heldout_y = explainer.data_labels(
                image, mean_image, regions, predict, int(config["heldout"]) + 1,
                batch_size=int(config["batch"]))
        # data_labels forces row0=all-on; remove that repeated original from fresh masks.
        heldout_data, heldout_y = heldout_data[1:], heldout_y[1:]
        heldout_fitted, _ = linear_values(exp, target, heldout_data)
        heldout_weights = neighborhood_weights(heldout_data)
        heldout_r2 = r2_score(heldout_y[:, target], heldout_fitted,
                             sample_weight=heldout_weights)
        shown, shown_mask = exp.get_image_and_mask(
            target, positive_only=False, hide_rest=False, num_features=11, min_weight=.05)
        try:
            exp.get_image_and_mask(true_label, positive_only=False, hide_rest=False,
                                   num_features=11, min_weight=.05)
            original_request = {"label": true_label, "status": "available"}
        except KeyError as exc:
            original_request = {"label": true_label, "status": "KeyError", "message": str(exc)}

        # Display only an observed missing-label request using the same saved explanation.
        missing_label = next(label for label in range(11) if label not in exp.local_exp)
        try:
            exp.get_image_and_mask(missing_label)
        except KeyError as exc:
            omitted_example = {"label": missing_label, "status": "KeyError", "message": str(exc)}

        np.savez_compressed(output / f"lime-{name}.npz",
            image=image, regions=regions, region_mean_image=mean_image,
            all_off_image=all_off, all_off_hidden_mask=off_mask,
            train_data=train_data, train_logits=train_y, train_fitted=fitted,
            train_weights=train_weights, coefficients=coefficients,
            heldout_data=heldout_data, heldout_logits=heldout_y,
            heldout_fitted=heldout_fitted, heldout_weights=heldout_weights,
            displayed_image=shown, displayed_mask=shown_mask)
        summaries[name] = {
            "region_ids": [int(regions.min()), int(regions.max())],
            "mask_columns": k, "first_column_pixel_count": int((regions == 0).sum()),
            "uncontrolled_region_id": int(regions.max()) if name == "one_based" else None,
            "all_off_unreplaced_pixels": int((~off_mask).sum()),
            "all_off_unreplaced_fraction": float((~off_mask).mean()),
            "all_off_target_logit": float(all_off_logits[target]),
            "original_target_logit": float(logits[target]),
            "intercept": float(exp.intercept[target]),
            "original_local_prediction": float(fitted[0]),
            "first_column_coefficient": float(coefficients[0]),
            "training_weighted_r2": float(train_r2),
            "heldout_weighted_r2": float(heldout_r2),
            "heldout_masks": len(heldout_data),
            "top11_features": [[int(i), float(w)] for i, w in exp.local_exp[target][:11]],
            "original_true_label_request": original_request,
            "omitted_label_example": omitted_example,
            "arrays": str((output / f"lime-{name}.npz").relative_to(ROOT))
                      if output.is_relative_to(ROOT) else str(output / f"lime-{name}.npz")
        }
        print(f"LIME {name}: K={k}; target={target}; train R2={train_r2:.6f}; heldout R2={heldout_r2:.6f}", flush=True)
    (output / "lime-progress.txt").write_text(log.getvalue(), encoding="utf-8")
    result = {"config": dict(config), "model": model_meta,
              "input": str(image_path.relative_to(ROOT)),
              "input_origin": "Actual HW3 validation image previously acquired with 2021 HW9 lesson",
              "shape": list(image.shape), "true_label": true_label,
              "true_label_rank": int(np.where(np.argsort(logits)[::-1] == true_label)[0][0] + 1),
              "logits": logits.tolist(), "top5": top5, "target": target,
              "paired_training_masks_equal": bool(np.array_equal(
                  saved_masks["one_based"], saved_masks["zero_based"])),
              "replacement": "Mean RGB within each SLIC region; hide_color=None",
              "score_units": "raw CNN logits returned by original2023 predict",
              "branches": summaries}
    write_json(output / "lime-results.json", result)
    return result
