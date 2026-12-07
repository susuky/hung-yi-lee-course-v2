"""Re-run the full 200-image HW6 study: two proxies, epsilon, loss, transfer and smoothing."""
from __future__ import annotations
import argparse, json, platform, time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torchvision
import attack as a

def compact(score):
    return {k: v for k, v in score.items() if k != "predictions"}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory containing images, labels.csv and categories.csv")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    x, y, names, raw = a.load_data(args.data/"images", args.data/"labels.csv", args.limit)
    category = a.categories(args.data/"categories.csv")
    models = {name: a.load_model(name, args.device) for name in ("vgg16", "densenet121")}
    print("Loaded data and both official V1 models", len(x), flush=True)
    clean = {name: a.predict(model, x, args.batch_size) for name, model in models.items()}
    result = {
        "date": "2026-11-20", "data": str(args.data), "count": len(x), "names": names,
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "torchvision": torchvision.__version__, "numpy": np.__version__,
                        "device": args.device, "threads": args.threads, "batch_size": args.batch_size},
        "models": {name: "IMAGENET1K_V1; input 224x224 RGB /255, then ImageNet mean/std" for name in models},
        "clean": {name: a.score(logits, y, logits) for name, logits in clean.items()},
        "tiny_math": a.tiny_math(), "methods": {}, "defense": {}, "top3": [],
    }
    configs = {
        "vgg16-fgsm-2": {"proxy": "vgg16", "method": "FGSM", "epsilon_pixels": 2},
        "vgg16-fgsm-6": {"proxy": "vgg16", "method": "FGSM", "epsilon_pixels": 6},
        "vgg16-fgsm-8": {"proxy": "vgg16", "method": "FGSM", "epsilon_pixels": 8},
        "vgg16-legacy-z001": {"proxy": "vgg16", "method": "original NLL(logits), normalized epsilon", "epsilon_z": .01},
        "vgg16-legacy-z01": {"proxy": "vgg16", "method": "original NLL(logits), normalized epsilon", "epsilon_z": .1},
        "vgg16-ifgsm-8": {"proxy": "vgg16", "method": "I-FGSM", "epsilon_pixels": 8, "alpha_pixels": 2, "steps": 4},
        "densenet121-fgsm-8": {"proxy": "densenet121", "method": "FGSM", "epsilon_pixels": 8},
    }
    raw_legacy = {"vgg16-legacy-z001": [], "vgg16-legacy-z01": []}
    raw_legacy_outside = {name: 0 for name in raw_legacy}
    generation_start = time.perf_counter()
    for index in range(0, len(x), args.batch_size):
        bx, by = x[index:index+args.batch_size].to(args.device), y[index:index+args.batch_size].to(args.device)
        ce_grad, _ = a.gradient(models["vgg16"], bx, by)
        nll_grad, logits = a.gradient(models["vgg16"], bx, by, "nll_logits")
        good = logits.argmax(1).eq(by).view(-1, 1, 1, 1)
        images = {f"vgg16-fgsm-{eps}": (bx+eps/255*ce_grad.sign()).clamp(0, 1) for eps in (2, 6, 8)}
        for tag, eps in (("vgg16-legacy-z001", .01), ("vgg16-legacy-z01", .1)):
            pixels = torch.where(good, bx+eps*models["vgg16"].std*nll_grad.sign(), bx)
            images[tag] = pixels
            raw_legacy_outside[tag] += int(((pixels < 0) | (pixels > 1)).sum())
            with torch.no_grad():
                raw_legacy[tag].append(models["vgg16"](pixels).cpu())
        images["vgg16-ifgsm-8"] = a.ifgsm(models["vgg16"], bx, by, 8, 2, 4)
        images["densenet121-fgsm-8"] = a.fgsm(models["densenet121"], bx, by, 8)
        for name, pixels in images.items():
            a.write_pngs(pixels, names[index:index+args.batch_size], args.output/"png"/name)
        if (index // args.batch_size) % 5 == 0 or index+args.batch_size >= len(x):
            print("Generated", min(index+args.batch_size, len(x)), "/", len(x),
                  "seconds", round(time.perf_counter()-generation_start, 1), flush=True)
    result["generation_seconds_all_seven_methods"] = time.perf_counter()-generation_start
    scores = {}
    for name, config in configs.items():
        arrays = np.stack([np.array(Image.open(args.output/"png"/name/fn)) for fn in names])
        images = a.pixels_from_array(arrays)
        scores[name] = {mn: a.predict(model, images, args.batch_size) for mn, model in models.items()}
        entry = {"parameters": config, "png": {mn: a.score(lg, y, clean[mn]) for mn, lg in scores[name].items()},
                 "pixels": a.distances(raw, arrays)}
        if name in raw_legacy:
            entry["before_png"] = a.score(torch.cat(raw_legacy[name]), y, clean["vgg16"])
            entry["out_of_range_float_components"] = raw_legacy_outside[name]
        result["methods"][name] = entry
        print("EVALUATED", name, json.dumps({mn: compact(s) for mn, s in entry["png"].items()}), flush=True)
    chosen = "vgg16-ifgsm-8"
    chosen_raw = np.stack([np.array(Image.open(args.output/"png"/chosen/fn)) for fn in names])
    for filter_name, parameters in (("median", {"size": 3}), ("gaussian", {"radius": 1})):
        smoothed_clean = a.smooth(raw, filter_name, **parameters)
        smoothed_adv = a.smooth(chosen_raw, filter_name, **parameters)
        entry = {"method": filter_name, **parameters, "attack": chosen, "models": {}}
        for mn, model in models.items():
            clean_filtered_logits = a.predict(model, a.pixels_from_array(smoothed_clean), args.batch_size)
            adv_filtered_logits = a.predict(model, a.pixels_from_array(smoothed_adv), args.batch_size)
            entry["models"][mn] = {
                "clean_filtered": a.score(clean_filtered_logits, y, clean[mn]),
                "adversarial_filtered": a.score(adv_filtered_logits, y, clean[mn]),
                "cohort": "conditional rates use the same original-clean-correct images",
            }
        result["defense"][filter_name] = entry
        print("DEFENSE", filter_name, flush=True)
    for i in range(min(3, len(x))):
        row = {"name": names[i], "true_label": int(y[i]), "true_name": category[int(y[i])],
               "method": chosen, "model": "vgg16"}
        for stage, logits in (("clean", clean["vgg16"][i]), ("adversarial", scores[chosen]["vgg16"][i])):
            probabilities, indices = logits.softmax(0).topk(3)
            row[stage] = [{"id": int(k), "label": category[int(k)], "probability": float(p)}
                          for p, k in zip(probabilities, indices)]
        result["top3"].append(row)
    result["archive"] = a.archive_images(args.output/"png"/chosen, names, args.output/"images.tgz")
    result["elapsed_seconds"] = time.perf_counter()-started
    target = args.output/"results.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED", str(target), "total seconds", round(result["elapsed_seconds"], 2), flush=True)

if __name__ == "__main__":
    main()
