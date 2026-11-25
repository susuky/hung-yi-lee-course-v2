"""Small, reproducible numerical examples for the 2021 GAN TA survey.

Run: python gan_ta.py --input data/input-default.json --output data/output-default.json
The examples use Python's standard library. Figures and notebook execution use
Matplotlib/Jupyter in the companion build script. All experiments are CPU-sized.
"""
import argparse
import copy
import json
import math
from pathlib import Path

DEFAULT = {
    "gradient": {"theta": 0.5, "z": 2.0, "w": 0.8, "b": -0.2,
                 "scale": 1.5, "offset": 0.1, "learning_rate": 0.1},
    "mask": {"x": [1, 2, 3, 4], "mask": [1, 0, 1, 0],
             "upstream": [2, 5, -1, 7], "shift": 1},
    "color": {
        "x": [[[0.1, 0.2], [0.3, 0.4]], [[0.4, 0.5], [0.6, 0.7]], [[0.7, 0.8], [0.9, 1.0]]],
        "brightness_bias": 0.1, "saturation": 0.8, "contrast": 1.2,
        "upstream": [[[1, 2], [3, 4]], [[4, 3], [2, 1]], [[-1, 0], [1, 2]]]},
    "cr": {"x": [1, 2], "augmented_x": [2, 1], "fake": [-1, 0],
           "w": [0.4, -0.1], "b": 0.2, "coefficient": 10.0, "learning_rate": 0.01},
    "shape": {"initial_side": 8, "initial_channels": 384, "stages": 3, "patch_grid_side": 8},
    "reported": {
        "comparisons": [
            {"label": "TransGAN-S: no DA -> DiffAugment", "before": 41.41, "after": 19.85,
             "source": "TransGAN v1 Table 2"},
            {"label": "BigGAN* -> CR-BigGAN*, CIFAR-10", "before": 20.42, "after": 11.67,
             "source": "Consistency Regularization v1 Table 2"}],
        "training_images": 50000, "fraction": 0.2,
        "full_data_baseline_fid": 11.07, "selected_diffaugment_fid": 12.15},
    "attention": {"side": 3, "query": [0, 0], "radius": 1,
                  "scores": [-0.4, 0.2, 0.8, 1.2, -0.1, 0.4, 0.5, -0.3, 2.0],
                  "values": [1, 2, 3, 4, 5, 6, 7, 8, 9]},
    "multitask": {"low_resolution_value": 0.3, "target_value": 0.6,
                  "coefficient": 50.0, "learning_rate": 0.001}
}

CUSTOM = copy.deepcopy(DEFAULT)
CUSTOM["gradient"] = {"theta": 0.3, "z": 1.5, "w": 0.6, "b": -0.1,
                      "scale": 1.2, "offset": -0.05, "learning_rate": 0.05}
CUSTOM["mask"] = {"x": [2, -1, 0.5, 3, 4], "mask": [0, 1, 1, 0, 1],
                  "upstream": [1, -2, 3, 4, -1], "shift": -1}
CUSTOM["color"]["brightness_bias"] = -0.05
CUSTOM["color"]["saturation"] = 1.5
CUSTOM["color"]["contrast"] = 0.7
CUSTOM["cr"] = {"x": [0.5, 1.5], "augmented_x": [1.5, 0.5], "fake": [-1, 0.5],
                "w": [0.2, 0.1], "b": -0.1, "coefficient": 5.0, "learning_rate": 0.05}
CUSTOM["shape"] = {"initial_side": 12, "initial_channels": 512, "stages": 3, "patch_grid_side": 8}
CUSTOM["reported"] = {
    "comparisons": [
        {"label": "TransGAN-S -> XL, after all Table 4 training additions", "before": 18.58, "after": 11.89,
         "source": "TransGAN v1 Table 4"},
        {"label": "CR-BigGAN -> +DiffAugment, CIFAR-10, 10% data", "before": 37.45, "after": 18.70,
         "source": "DiffAugment v1 Table 3"}],
    "training_images": 50000, "fraction": 0.1,
    "full_data_baseline_fid": 11.07, "selected_diffaugment_fid": 14.50}
CUSTOM["attention"] = {
    "side": 4, "query": [1, 1], "radius": 1,
    "scores": [0.2, -0.1, 0.6, 1.1, 0.3, 0, -0.3, 0.7, 0.9, -0.2, 0.1, 0.4, -0.5, 1, 0.8, 2],
    "values": list(range(1, 17))}
CUSTOM["multitask"] = {"low_resolution_value": 0.4, "target_value": 0.4,
                       "coefficient": 10.0, "learning_rate": 0.002}


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def softplus(x):
    return max(x, 0.0) + math.log1p(math.exp(-abs(x)))


def sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def generator_case(p):
    raw = p["theta"] * p["z"]
    transformed = p["scale"] * raw + p["offset"]
    logit = p["w"] * transformed + p["b"]
    loss = softplus(-logit)
    dloss_dlogit = sigmoid(logit) - 1.0
    grad = dloss_dlogit * p["w"] * p["scale"] * p["z"]
    raw_logit = p["w"] * raw + p["b"]
    raw_grad = (sigmoid(raw_logit) - 1.0) * p["w"] * p["z"]
    theta_after = p["theta"] - p["learning_rate"] * grad
    logit_after = p["w"] * (p["scale"] * theta_after * p["z"] + p["offset"]) + p["b"]
    return {"raw_image": raw, "augmented_image": transformed, "logit": logit,
            "sigmoid": sigmoid(logit), "loss": loss,
            "chain_factors": [dloss_dlogit, p["w"], p["scale"], p["z"]],
            "gradient": grad, "theta_after": theta_after,
            "loss_after": softplus(-logit_after),
            "no_augmentation": {"logit": raw_logit, "loss": softplus(-raw_logit), "gradient": raw_grad},
            "detached_augmentation_gradient": 0.0}


def mask_case(p):
    x, m, g = p["x"], p["mask"], p["upstream"]
    n = len(x)
    source_indices = [j - p["shift"] if 0 <= j - p["shift"] < n else None for j in range(n)]
    shifted = [0.0 if i is None else x[i] for i in source_indices]
    translation_grad = [0.0] * n
    for j, i in enumerate(source_indices):
        if i is not None:
            translation_grad[i] += g[j]
    return {
        "cutout": {"output": [a * b for a, b in zip(x, m)],
                   "gradient": [a * b for a, b in zip(g, m)]},
        "translation": {"source_indices": source_indices, "output": shifted,
                        "gradient": translation_grad},
        "upstream": g}


def flatten(x):
    if isinstance(x, list):
        return [a for item in x for a in flatten(item)]
    return [float(x)]


def color_case(p):
    x, g = p["x"], p["upstream"]
    c, h, w = len(x), len(x[0]), len(x[0][0])
    bright = [[[x[k][i][j] + p["brightness_bias"] for j in range(w)] for i in range(h)] for k in range(c)]
    channel_mean = [[sum(bright[k][i][j] for k in range(c)) / c for j in range(w)] for i in range(h)]
    saturated = [[[(bright[k][i][j] - channel_mean[i][j]) * p["saturation"] + channel_mean[i][j]
                   for j in range(w)] for i in range(h)] for k in range(c)]
    global_mean = sum(flatten(saturated)) / (c * h * w)
    contrasted = [[[(saturated[k][i][j] - global_mean) * p["contrast"] + global_mean
                    for j in range(w)] for i in range(h)] for k in range(c)]
    g_channel = [[sum(g[k][i][j] for k in range(c)) / c for j in range(w)] for i in range(h)]
    g_global = sum(flatten(g)) / (c * h * w)
    a, b = p["saturation"], p["contrast"]
    grad = [[[a * b * g[k][i][j] + b * (1-a) * g_channel[i][j] + (1-b) * g_global
              for j in range(w)] for i in range(h)] for k in range(c)]
    return {"after_brightness": bright, "per_pixel_channel_mean": channel_mean,
            "after_saturation": saturated, "per_image_mean": global_mean,
            "after_contrast": contrasted, "gradient": grad,
            "weighted_output": dot(flatten(contrasted), flatten(g)),
            "min_output": min(flatten(contrasted)), "max_output": max(flatten(contrasted))}


def cr_losses(p, weights):
    real, aug, fake = (dot(weights, v) + p["b"] for v in (p["x"], p["augmented_x"], p["fake"]))
    delta = real - aug
    hinge = max(0.0, 1.0-real) + max(0.0, 1.0+fake)
    return {"real_score": real, "augmented_real_score": aug, "fake_score": fake,
            "difference": delta, "hinge": hinge, "squared_consistency": delta*delta,
            "weighted_consistency": p["coefficient"] * delta*delta,
            "total": hinge + p["coefficient"] * delta*delta}


def cr_case(p):
    before = cr_losses(p, p["w"])
    real_active = before["real_score"] < 1
    fake_active = before["fake_score"] > -1
    adversarial_grad = [(-x if real_active else 0) + (f if fake_active else 0)
                        for x, f in zip(p["x"], p["fake"])]
    consistency_grad = [2*p["coefficient"]*before["difference"]*(x-t)
                        for x, t in zip(p["x"], p["augmented_x"])]
    total_grad = [a+b for a, b in zip(adversarial_grad, consistency_grad)]
    b_grad = (-1 if real_active else 0) + (1 if fake_active else 0)
    new_w = [w-p["learning_rate"]*g for w, g in zip(p["w"], total_grad)]
    new_p = dict(p, b=p["b"]-p["learning_rate"]*b_grad)
    return {"before": before, "adversarial_weight_gradient": adversarial_grad,
            "weighted_consistency_weight_gradient": consistency_grad,
            "total_weight_gradient": total_grad, "bias_gradient": b_grad,
            "weights_after": new_w, "bias_after": new_p["b"],
            "after": cr_losses(new_p, new_w)}


def shape_case(p):
    if p["initial_channels"] % (4**(p["stages"]-1)):
        raise ValueError("PixelShuffle requires channels divisible by 4 at each stage.")
    if (p["initial_side"] * 2**(p["stages"]-1)) % p["patch_grid_side"]:
        raise ValueError("The image side must be divisible by the patch grid side.")
    stages = []
    for stage in range(p["stages"]):
        side = p["initial_side"] * 2**stage
        channels = p["initial_channels"] // 4**stage
        tokens = side**2
        stages.append({"stage": stage+1, "side": side, "tokens": tokens, "channels": channels,
                       "feature_elements": tokens*channels, "attention_scores_per_head": tokens**2,
                       "qk_multiplications_one_head_width_channels": tokens**2*channels})
    final_side = stages[-1]["side"]
    grid = p["patch_grid_side"]
    patch_side = final_side // grid
    return {"generator_stages": stages,
            "discriminator": {"patch_grid_side": grid, "patches": grid**2,
                              "patch_side_pixels": patch_side, "raw_values_per_rgb_patch": patch_side**2*3,
                              "tokens_including_cls": grid**2+1},
            "pixelshuffle_example": {
                "channels_at_single_input_location": [0, 1, 2, 3],
                "single_channel_2x2_output": [[0, 1], [2, 3]]}}


def reported_case(p):
    rows = []
    for a in p["comparisons"]:
        rows.append(dict(a, absolute_change=a["before"]-a["after"],
                         relative_reduction_percent=(a["before"]-a["after"])/a["before"]*100))
    return {"comparisons": rows, "selected_training_images": p["training_images"]*p["fraction"],
            "selected_diffaugment_fid": p["selected_diffaugment_fid"],
            "full_data_baseline_fid": p["full_data_baseline_fid"],
            "fid_gap_to_full_data_baseline": p["selected_diffaugment_fid"]-p["full_data_baseline_fid"]}


def attention_case(p):
    side = p["side"]
    coordinates = [(i//side, i%side) for i in range(side**2)]
    allowed = [max(abs(r-p["query"][0]), abs(c-p["query"][1])) <= p["radius"] for r, c in coordinates]
    def weights(keep):
        maximum = max(s for s, k in zip(p["scores"], keep) if k)
        exps = [math.exp(s-maximum) if k else 0.0 for s, k in zip(p["scores"], keep)]
        return [e/sum(exps) for e in exps]
    local = weights(allowed)
    global_ = weights([True]*len(allowed))
    return {"coordinates": coordinates, "local_allowed": allowed, "local_allowed_count": sum(allowed),
            "global_allowed_count": side**2, "local_weights": local, "global_weights": global_,
            "local_value": dot(local, p["values"]), "global_value": dot(global_, p["values"])}


def multitask_case(p, g):
    prediction = g["theta"]*p["low_resolution_value"]
    error = prediction-p["target_value"]
    mse = error*error
    mse_gradient = 2*error*p["low_resolution_value"]
    adversarial = generator_case(g)
    total_gradient = adversarial["gradient"] + p["coefficient"]*mse_gradient
    theta_after = g["theta"]-p["learning_rate"]*total_gradient
    after_g = dict(g, theta=theta_after)
    after_adversarial = generator_case(after_g)["loss"]
    after_mse = (theta_after*p["low_resolution_value"]-p["target_value"])**2
    return {"sr_prediction": prediction, "sr_error": error, "sr_mse": mse,
            "weighted_sr_mse": p["coefficient"]*mse, "sr_gradient": mse_gradient,
            "weighted_sr_gradient": p["coefficient"]*mse_gradient,
            "adversarial_loss": adversarial["loss"], "adversarial_gradient": adversarial["gradient"],
            "total_loss": adversarial["loss"]+p["coefficient"]*mse,
            "total_gradient": total_gradient, "theta_after": theta_after,
            "after": {"adversarial_loss": after_adversarial, "sr_mse": after_mse,
                      "total_loss": after_adversarial+p["coefficient"]*after_mse}}


def run(config):
    return {"G01_generator_chain_rule": generator_case(config["gradient"]),
            "G02_cutout_translation": mask_case(config["mask"]),
            "G03_color": color_case(config["color"]),
            "G04_consistency_update": cr_case(config["cr"]),
            "G05_transgan_shapes": shape_case(config["shape"]),
            "G06_reported_comparisons": reported_case(config["reported"]),
            "G07_local_attention": attention_case(config["attention"]),
            "G08_shared_multitask": multitask_case(config["multitask"], config["gradient"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).parent/"data/input-default.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run(json.loads(args.input.read_text(encoding="utf-8")))
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered+"\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
