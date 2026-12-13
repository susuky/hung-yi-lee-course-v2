"""2023 HW10：重播官方 FGSM，並比較動量、輸入變換與 logits 集合。"""
from pathlib import Path
import ast, csv, importlib.metadata, json, tempfile, time
import numpy as np
from PIL import Image
import imageio.v2 as imageio
import torch
import torch.nn.functional as F
import adversarial_attack_workshop as old

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "sources/data/ml2023-hw10/data"
NOTEBOOK = ROOT / "sources/notebooks/ml2023-hw10-official.ipynb"
DEFAULT = dict(seed=0, batch_size=8, epsilon_pixels=8., alpha_pixels=.8,
               steps=20, momentum=.3, diversity_probability=.5,
               resize_min=28, resize_max=32, jpeg_compression=70, ensemble_reduce="sum", threads=4)
MODEL_NAMES = list(old.NAMES)
METHODS = ["fgsm", "ifgsm", "mifgsm", "difgsm", "mdifgsm", "ensemble_mdi"]


def official_fgsm():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    code = "".join(nb["cells"][13]["source"])
    node = next(n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef) and n.name == "fgsm")
    scope = {"torch": torch, "epsilon": 8 / 255 / old.STD.squeeze(0)}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(NOTEBOOK), "exec"), scope)
    return scope["fgsm"]


def original_jpeg():
    path = ROOT / "sources/code/ml2023-hw10/imgaug040-arithmetic.py"
    node = next(n for n in ast.parse(path.read_text(encoding="utf-8")).body
                if isinstance(n, ast.FunctionDef) and n.name == "compress_jpeg")
    scope = {"np": np, "tempfile": tempfile, "imageio": imageio}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    return scope["compress_jpeg"]


def jpeg_quality(compression):
    return int(np.clip(np.round(1 + 99 * (1 - compression / 101)), 1, 100))


def normalized(pixels):
    return (pixels - old.MEAN) / old.STD


def to_pixels(z):
    return z * old.STD + old.MEAN


def diversity(z, generator, cfg, probability):
    """一次 batch 共用幾何變換；零填充位於 normalized 空間。"""
    # 每次都取齊抽樣值，改機率時仍可對照相同的尺寸與位置。
    draw = float(torch.rand((), generator=generator))
    size = int(torch.randint(cfg["resize_min"], cfg["resize_max"] + 1, (), generator=generator))
    remaining = 32 - size
    top = int(torch.randint(0, remaining + 1, (), generator=generator))
    left = int(torch.randint(0, remaining + 1, (), generator=generator))
    applied = draw < probability
    if applied:
        view = F.interpolate(z, size=(size, size), mode="nearest")
        view = F.pad(view, (left, remaining - left, top, remaining - top), value=0.)
    else:
        view = z
    return view, {"applied": applied, "draw": draw, "size": size,
                  "top": top, "bottom": remaining-top,
                  "left": left, "right": remaining-left}


def iterative(models, z0, labels, cfg, momentum, probability, seed):
    eps = cfg["epsilon_pixels"] / 255 / old.STD
    alpha = cfg["alpha_pixels"] / 255 / old.STD
    lo = torch.maximum(z0 - eps, -old.MEAN / old.STD)
    hi = torch.minimum(z0 + eps, (1 - old.MEAN) / old.STD)
    z = z0.detach().clone()
    velocity = torch.zeros_like(z)
    generator = torch.Generator().manual_seed(seed)
    history, previous = [], None
    for step in range(cfg["steps"]):
        z = z.detach().requires_grad_(True)
        view, geometry = diversity(z, generator, cfg, probability)
        # 本篇預設依 TODO 註解加總；原片口述採平均，可由 ensemble_reduce 切換。
        logits = torch.stack([m.base(view) for m in models]).sum(0)
        if cfg["ensemble_reduce"] == "mean":
            logits = logits / len(models)
        loss = F.cross_entropy(logits, labels)
        gradient, = torch.autograd.grad(loss, z)
        norm = gradient.abs().flatten(1).sum(1).view(-1, 1, 1, 1)
        denominator = torch.where(norm == 0, torch.ones_like(norm), norm)
        unit = gradient / denominator
        velocity = momentum * velocity + unit
        direction = velocity.sign()
        flip = None if previous is None else float((direction != previous).float().mean())
        z = torch.maximum(lo, torch.minimum(hi, z + alpha * direction)).detach()
        history.append({"step": step + 1, "view_loss_before_update": float(loss.detach()),
                        "direction_flip_fraction": flip,
                        "zero_gradient_images": int((norm == 0).sum()),
                        "max_pixel_delta_after_update": float(((z-z0)*old.STD*255).abs().max()),
                        "geometry": geometry})
        previous = direction.detach()
    return z, history


def save_pngs(array, names, folder):
    folder.mkdir(parents=True, exist_ok=True)
    reloaded = []
    for row, name in zip(array, names):
        p = folder / name
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(row).save(p)
        with Image.open(p) as im:
            reloaded.append(np.asarray(im).copy())
    return np.stack(reloaded)


def evaluate(models, array, labels, clean_logits):
    tensor = old.array_pixels(array)
    logits = {name: old.logits_batched(model, tensor, batch_size=8) for name, model in models.items()}
    metrics = {name: old.score_logits(v, labels, clean_logits[name]) for name, v in logits.items()}
    return metrics, {name: v.argmax(1).tolist() for name, v in logits.items()}, logits


def classify_one(model, row):
    with torch.no_grad():
        probabilities = model(old.array_pixels(row[None])).softmax(1)[0]
    k = int(probabilities.argmax())
    return {"class_id": k, "class_name": old.CLASSES[k],
            "probability": float(probabilities[k]), "probabilities": probabilities.tolist()}


def run_suite(output, config=None):
    cfg = dict(DEFAULT)
    if config:
        cfg.update(config)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg["threads"])
    torch.manual_seed(cfg["seed"])
    started = time.perf_counter()
    models, manifest = old.load_models()
    x, labels, names, clean_u8 = old.load_images(DATA)
    z0 = normalized(x)
    clean_logits = {name: old.logits_batched(model, x, batch_size=cfg["batch_size"])
                    for name, model in models.items()}
    results = {"config": cfg, "device": "cpu",
               "versions": {p: importlib.metadata.version(p) for p in
                            ["torch", "pytorchcv", "numpy", "Pillow", "imageio"]},
               "data": {"folder": DATA.relative_to(ROOT).as_posix(), "count": len(x),
                        "names": names, "labels": labels.tolist(),
                        "classes": old.CLASSES, "counts": torch.bincount(labels).tolist()},
               "models": [{"name": m["name"], "weights": m["path"], "parameters": m["parameters"]}
                          for m in manifest["models"]],
               "proxy_models": MODEL_NAMES[:2], "held_out_model": MODEL_NAMES[2],
               "methods": {}, "clean": {n: old.score_logits(v, labels) for n,v in clean_logits.items()},
               "source_notebook": NOTEBOOK.relative_to(ROOT).as_posix()}
    arrays = {"clean": clean_u8}
    predictions = {"clean": {n: v.argmax(1).tolist() for n,v in clean_logits.items()}}
    fgsm = official_fgsm()
    for method in METHODS:
        begin = time.perf_counter()
        pieces, histories = [], []
        if method == "ifgsm": mu, prob, sources = 0., 0., MODEL_NAMES[:1]
        elif method == "mifgsm": mu, prob, sources = cfg["momentum"], 0., MODEL_NAMES[:1]
        elif method == "difgsm": mu, prob, sources = 0., cfg["diversity_probability"], MODEL_NAMES[:1]
        elif method == "mdifgsm": mu, prob, sources = cfg["momentum"], cfg["diversity_probability"], MODEL_NAMES[:1]
        elif method == "ensemble_mdi": mu, prob, sources = cfg["momentum"], cfg["diversity_probability"], MODEL_NAMES[:2]
        else: mu, prob, sources = 0., 0., MODEL_NAMES[:1]
        for start in range(0, len(x), cfg["batch_size"]):
            z = z0[start:start+cfg["batch_size"]]
            y = labels[start:start+cfg["batch_size"]]
            if method == "fgsm":
                attacked = fgsm(models[sources[0]].base, z, y, F.cross_entropy,
                                cfg["epsilon_pixels"]/255/old.STD.squeeze(0)).detach()
            else:
                attacked, history = iterative([models[n] for n in sources], z, y, cfg,
                                               mu, prob, cfg["seed"] + start)
                histories.append({"batch_start": start, "count": len(z), "steps": history})
            pieces.append(to_pixels(attacked))
        pixels = torch.cat(pieces)
        if method == "fgsm":
            results["official_fgsm_raw"] = old.score_logits(old.logits_batched(models[MODEL_NAMES[0]], pixels), labels, clean_logits[MODEL_NAMES[0]])
            results["official_fgsm_raw"].update(min_pixel=float(pixels.min()*255), max_pixel=float(pixels.max()*255))
        array = old.png_array(pixels)
        restored = save_pngs(array, names, output / method)
        metrics, preds, _ = evaluate(models, restored, labels, clean_logits)
        arrays[method], predictions[method] = restored, preds
        delta = np.abs(restored.astype(np.int16) - clean_u8.astype(np.int16))
        results["methods"][method] = {"momentum":mu, "diversity_probability":prob,
                                     "proxies":sources, "ensemble":cfg["ensemble_reduce"]+"_logits",
                                     "metrics":metrics, "histories":histories,
                                     "max_pixel_delta":int(delta.max()),
                                     "images_over_budget":int((delta.reshape(len(x),-1).max(1)>cfg["epsilon_pixels"]).sum()),
                                     "png_reload_equal":bool(np.array_equal(array,restored)),
                                     "elapsed_seconds":time.perf_counter()-begin}
        print(json.dumps({"method":method,"correct":{n:v["correct"] for n,v in metrics.items()},
                          "seconds":round(time.perf_counter()-begin,2)}),flush=True)
    compress = original_jpeg()
    jpeg = {}
    for kind in ["clean","fgsm"]:
        result = np.stack([compress(row, cfg["jpeg_compression"]) for row in arrays[kind]])
        arrays[kind+"_jpeg"] = result
        metrics, preds, _ = evaluate(models, result, labels, clean_logits)
        predictions[kind+"_jpeg"] = preds
        transitions = {}
        for n in MODEL_NAMES:
            before = np.array(predictions[kind][n]) == labels.numpy()
            after = np.array(preds[n]) == labels.numpy()
            transitions[n] = {"before_correct":int(before.sum()),"after_correct":int(after.sum()),
                              "wrong_to_right":int((~before & after).sum()),
                              "right_to_wrong":int((before & ~after).sum()),
                              "both_correct":int((before & after).sum()),
                              "both_wrong":int((~before & ~after).sum())}
        jpeg[kind] = {"metrics":metrics,"transitions":transitions,
                      "max_abs_pixel_change_from_uncompressed":int(np.abs(result.astype(np.int16)-arrays[kind].astype(np.int16)).max())}
    dog = names.index("dog/dog2.png")
    # 官方 cell32 的 ToTensor → *255 → uint8 路徑，實際逐像素核對。
    u8_path = (old.array_pixels(arrays["fgsm"][dog:dog+1])[0].permute(1,2,0).numpy()*255).astype(np.uint8)
    dog_defense = compress(u8_path,cfg["jpeg_compression"])
    results["jpeg"] = {"compression":cfg["jpeg_compression"],"pillow_quality":jpeg_quality(cfg["jpeg_compression"]),
                       "function_source":"sources/code/ml2023-hw10/imgaug040-arithmetic.py:compress_jpeg",
                       "cohorts":jpeg,
                       "report_dog":{"name":names[dog],"index":dog,
                                     "cell32_conversion_changed_scalars":int((u8_path!=arrays["fgsm"][dog]).sum()),
                                     "compression_equal_full_array":bool(np.array_equal(dog_defense,arrays["fgsm_jpeg"][dog])),
                                     "clean":classify_one(models[MODEL_NAMES[0]],clean_u8[dog]),
                                     "fgsm_png":classify_one(models[MODEL_NAMES[0]],arrays["fgsm"][dog]),
                                     "jpeg":classify_one(models[MODEL_NAMES[0]],dog_defense)}}
    results["predictions"] = predictions
    results["elapsed_seconds"] = time.perf_counter()-started
    np.savez_compressed(output/"images.npz",**arrays)
    with (output/"predictions.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f)
        header=["name","label"]+[f"{m}/{n}" for m in predictions for n in MODEL_NAMES]
        writer.writerow(header)
        for i,name in enumerate(names):
            writer.writerow([name,int(labels[i])]+[predictions[m][n][i] for m in predictions for n in MODEL_NAMES])
    (output/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"stage":"complete","seconds":results["elapsed_seconds"],"dog":results["jpeg"]["report_dog"]}),flush=True)
    return results


def pack_images(output, method="ensemble_mdi"):
    """依作業指定的 class/filename.png 相對路徑打包現有 200 張輸出。"""
    import tarfile
    output = Path(output)
    results = json.loads((output / "results.json").read_text(encoding="utf-8"))
    destination = output / (method + ".tgz")
    with tarfile.open(destination, "w:gz") as archive:
        for name in results["data"]["names"]:
            archive.add(output / method / name, arcname=name)
    with tarfile.open(destination, "r:gz") as archive:
        members = archive.getnames()
    record = {"path":destination.relative_to(ROOT).as_posix(), "bytes":destination.stat().st_size,
              "image_members":len(members), "top_levels":sorted({n.split("/")[0] for n in members}),
              "first_members":members[:3]}
    (output/"archive.json").write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return record


if __name__ == "__main__":
    run_suite(ROOT/"experiments/output/ml2023-hw10/default")
