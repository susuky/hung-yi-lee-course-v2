"""Spring 2025 HW10: original data paths, CPU tensor traces and score examples.
Run: .qa/torch-env/Scripts/python.exe experiments/spring_hw10_diffusion2025.py
The model architecture is instantiated on meta; no diffusion model weights are loaded.
"""
from pathlib import Path
from types import SimpleNamespace
import ast, json, math, os, random, sys, inspect
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".qa/morning-diffusioncustom2025-deps"))
import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import CLIPTokenizer, BitImageProcessor, CLIPImageProcessor
from diffusers import PNDMScheduler, UNet2DConditionModel
from diffusers.models.attention_processor import CustomDiffusionAttnProcessor2_0
import diffusers, transformers

P = "spring-hw10-diffusion2025"
DATA = ROOT / f"assets/materials/{P}/ml2025-hw10-main"
PRIMARY = ROOT / f"sources/code/{P}/primary"
OLD_PRIMARY = ROOT / "sources/code/morning-diffusioncustom2025/primary"
OUT = ROOT / f"experiments/output/{P}"
FIGURES = ROOT / f"assets/figures/{P}"
NOTEBOOK = ROOT / f"sources/notebooks/{P}-official.ipynb"
torch.set_num_threads(2)

def original_cell(index):
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return "".join(nb["cells"][index]["source"])

def metadata():
    return json.loads((DATA / "metadata.json").read_text(encoding="utf-8"))

def data_inventory():
    rows = []
    for name, info in metadata().items():
        paths = sorted((DATA / "data" / name).glob("*.jpg"), key=lambda p: int(p.stem))
        images = []
        for p in paths:
            with Image.open(p) as im:
                images.append({"file": p.name, "shape_hwc": [im.height, im.width, len(im.getbands())],
                               "mode": im.mode})
        rows.append({"object": name, **info, "reference_count": len(images), "images": images})
    return rows

def tokenizer_traces():
    custom = CLIPTokenizer.from_pretrained(PRIMARY / "sd14-tokenizer", local_files_only=True)
    initial = custom.encode(["ktn"], add_special_tokens=False)
    initial_string = custom.encode("ktn", add_special_tokens=False)
    custom.add_tokens("<new1>")
    prompts = ["photo of a <new1> toy", "a <new1> toy in the snow",
               "photo of a <new1> turtle plushie", "a <new1> turtle plushie on a plate"]
    custom_rows = []
    for text in prompts:
        ids = custom(text)["input_ids"]
        custom_rows.append({"text": text, "ids": ids, "tokens": custom.convert_ids_to_tokens(ids)})
    # Execute the saved Diffusers 0.33.1 prompt builder verbatim.
    tree = ast.parse((OLD_PRIMARY / "pipeline_blip_diffusion.py").read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "BlipDiffusionPipeline")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_build_prompt")
    module = ast.Module(body=[method], type_ignores=[])
    env = {}
    exec(compile(ast.fix_missing_locations(module), "pipeline_blip_diffusion.py", "exec"), env)
    builder = env["_build_prompt"]
    blip = CLIPTokenizer.from_pretrained(PRIMARY / "blip-tokenizer", local_files_only=True)
    blip_rows = []
    for name, info in metadata().items():
        text = builder(None, [info["text_cond"]], [info["name"]])[0]
        full = blip(text, verbose=False)["input_ids"]
        cut = blip(text, padding="max_length", truncation=True, max_length=61)["input_ids"]
        blip_rows.append({"object": name, "single_phrase": f'a {info["name"]} {info["text_cond"]}',
                          "repeat_count": 20, "full_token_count": len(full), "input_length": len(cut),
                          "ids_61": cut, "tokens_61": blip.convert_ids_to_tokens(cut),
                          "context_vectors": 16, "final_sequence_length": 77,
                          "context_begin_position": 2})
    return {"initializer_list_ids": initial, "initializer_string_ids": initial_string,
            "new_id": custom.convert_tokens_to_ids("<new1>"), "vocabulary": len(custom),
            "custom": custom_rows, "blip": blip_rows}

def original_dataset_trace():
    env = {"Dataset": torch.utils.data.Dataset, "Image": Image, "Path": Path,
           "np": np, "torch": torch, "random": random, "os": os}
    exec(compile(original_cell(21), "official-cell-21.py", "exec"), env)
    exec(compile(original_cell(23), "official-cell-23.py", "exec"), env)
    cls, collate = env["CustomDiffusionDataset"], env["collate_fn"]
    tok = CLIPTokenizer.from_pretrained(PRIMARY / "sd14-tokenizer", local_files_only=True)
    tok.add_tokens("<new1>")
    rows = []
    for obj in ("object-5", "object-6"):
        paths = sorted((DATA / "data" / obj).glob("*.jpg"), key=lambda p: int(p.stem))
        # Supply the original methods' fields directly: isolate no augmentation,
        # and show each horizontal-flip branch explicitly instead of randomizing it.
        ds = cls.__new__(cls)
        ds.size, ds.mask_size, ds.aug = 512, 64, False
        ds.interpolation, ds.with_prior_preservation = Image.Resampling.BILINEAR, False
        ds.num_instance_images, ds.tokenizer = len(paths), tok
        prompt = "photo of a <new1> toy" if obj == "object-5" else "photo of a <new1> turtle plushie"
        ds.instance_images_path = [(p, prompt) for p in paths]
        ds.flip = lambda im: im
        np.random.seed(42)
        examples = [ds[i] for i in range(len(paths))]
        batch = collate(examples[:2])
        first = examples[0]["instance_images"].clone()
        ds.flip = ImageOps.mirror
        flipped = ds[0]["instance_images"]
        rows.append({"object": obj, "samples_executed": len(examples),
                     "image_shape": list(first.shape), "dtype": str(first.dtype),
                     "min": float(first.min()), "max": float(first.max()),
                     "mask_shape": list(examples[0]["mask"].shape),
                     "mask_valid": int(examples[0]["mask"].sum()), "mask_fraction": float(examples[0]["mask"].mean()),
                     "batch_shapes": {k: list(v.shape) for k, v in batch.items()},
                     "all_masks_equal": all(torch.equal(e["mask"], examples[0]["mask"]) for e in examples),
                     "horizontal_flip_max_difference": float((flipped - first.flip(-1)).abs().max()),
                     "prompt_ids": examples[0]["instance_prompt_ids"][0].tolist()})
    return {"source_cells": [21,23], "branches": {"aug": False, "hflip": "both branches explicitly executed",
            "with_prior_preservation": False}, "objects": rows}

def batch_budget(batch_size=2, steps=100):
    rows = []
    for info in data_inventory():
        n = info["reference_count"]
        # The original DataLoader uses shuffle=True and drop_last=False.
        # The generator below fixes this isolated sampler run; training also consumes
        # random values in the VAE, noise and time draws, so its exact order differs.
        loader = torch.utils.data.DataLoader(list(range(n)), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(42), num_workers=0)
        all_batches, epochs = [], 0
        while len(all_batches) < steps:
            epochs += 1
            for ids in loader:
                all_batches.append(ids.tolist())
                if len(all_batches) == steps:
                    break
        sizes = [len(b) for b in all_batches]
        rows.append({"object": info["object"], "references": n, "batch_size_setting": batch_size,
                     "batches_per_epoch": len(loader), "updates": steps, "epochs_entered": epochs,
                     "images_presented": sum(sizes), "partial_batches": sum(s < batch_size for s in sizes),
                     "first_epoch_batch_sizes": sizes[:min(len(loader), steps)],
                     "batch_sizes": sizes, "first_20_source_indices": [i for b in all_batches for i in b][:20]})
    return rows

def parameter_counts():
    cfg = json.loads((PRIMARY / "sd14-unet-config.json").read_text())
    with torch.device("meta"):
        unet = UNet2DConditionModel.from_config(cfg)
    modules = dict(unet.named_modules())
    rows = []
    for name in unet.attn_processors:
        if name.endswith("attn1.processor"):
            continue
        layer = modules[name.rsplit(".processor", 1)[0]]
        hidden, cross = layer.to_k.weight.shape
        with torch.device("meta"):
            kv = CustomDiffusionAttnProcessor2_0(train_kv=True, train_q_out=False,
                                                hidden_size=hidden, cross_attention_dim=cross)
            full = CustomDiffusionAttnProcessor2_0(train_kv=True, train_q_out=True,
                                                  hidden_size=hidden, cross_attention_dim=cross)
        rows.append({"layer": name, "hidden": hidden, "text_dimension": cross,
                     "kv_parameters": sum(p.numel() for p in kv.parameters()),
                     "all_cross_parameters": sum(p.numel() for p in full.parameters())})
    kv = sum(r["kv_parameters"] for r in rows)
    full = sum(r["all_cross_parameters"] for r in rows)
    return {"instantiation": "meta architecture from original SD1.4 config",
            "unet_parameters": sum(p.numel() for p in unet.parameters()), "processors": len(unet.attn_processors),
            "cross_attention_layers": len(rows), "layer_counts_by_hidden": {str(h):sum(r["hidden"]==h for r in rows) for h in (320,640,1280)},
            "new_embedding_parameters": 768, "entire_embedding_table": 49409*768,
            "kv_adapter": kv, "qkvo_adapter": full, "kv_plus_new_row": kv+768,
            "qkvo_plus_new_row": full+768, "kv_optimizer_parameter_count": kv+49409*768,
            "qkvo_optimizer_parameter_count": full+49409*768, "layers": rows}

def adamw_trace(input_lr=2e-5, batch_size=2, steps=100):
    lr = input_lr * batch_size
    rows = []
    for dtype in (torch.float32, torch.float64):
        p = torch.nn.Parameter(torch.tensor([[1.,2.],[-3.,4.],[.1,-.2]], dtype=dtype))
        before = p.detach().clone()
        opt = torch.optim.AdamW([p], lr=lr, betas=(.9,.999), weight_decay=.01, eps=1e-8, foreach=False)
        history = [{"step": 0, "old_row_coordinate": float(p[1,1].detach())}]
        for step in range(1, steps+1):
            p.grad = torch.zeros_like(p)
            p.grad[2] = torch.tensor([.2,-.1],dtype=dtype)
            opt.step(); opt.zero_grad(set_to_none=False)
            if step % max(1, steps//10) == 0 or step == steps:
                history.append({"step": step, "old_row_coordinate": float(p[1,1].detach())})
        rows.append({"dtype": str(dtype), "old_before": before[:2].tolist(), "old_after": p[:2].detach().tolist(),
                     "new_before": before[2].tolist(), "new_after": p[2].detach().tolist(),
                     "max_old_difference": float((p[:2].detach()-before[:2]).abs().max()),
                     "factor_in_dtype": torch.tensor(1-lr*.01,dtype=dtype).item(), "history": history})
    return {"input_lr": input_lr, "batch_size_setting": batch_size, "processes": 1,
            "effective_lr": lr, "weight_decay": .01, "steps": steps,
            "math_decay_factor": (1-lr*.01)**steps, "rows": rows}

def scheduler_budget(blip_steps=10, custom_steps=100, images_per_object=15, custom_objects=1):
    configs = {"blip": OLD_PRIMARY/"blip-scheduler-config.json", "custom": PRIMARY/"sd14-scheduler-config.json"}
    result = {}
    for method, steps in [("blip",blip_steps),("custom",custom_steps)]:
        scheduler = PNDMScheduler.from_config(json.loads(configs[method].read_text()))
        scheduler.set_timesteps(steps)
        result[method] = {"requested_steps": steps, "calls_per_image": len(scheduler.timesteps),
                          "timesteps": scheduler.timesteps.tolist(), "accepts_eta": "eta" in inspect.signature(scheduler.step).parameters,
                          "guidance_branches_at_defaults": 2}
    b,c = result["blip"]["calls_per_image"],result["custom"]["calls_per_image"]
    result.update({"objects":6, "images_per_object":images_per_object, "custom_objects":custom_objects,
                   "all_blip_calls":6*images_per_object*b,
                   "final_mixed_route_calls":(6-custom_objects)*images_per_object*b+custom_objects*images_per_object*c,
                   "blip_then_replace_calls":6*images_per_object*b+custom_objects*images_per_object*c,
                   "final_image_count":6*images_per_object})
    return result


def metric_examples():
    refs = np.array([[4.,3.,0.],[0.,5.,0.]])
    generated = np.array([[3.,4.,0.],[4.,0.,3.],[0.,3.,4.]])
    ru = refs/np.linalg.norm(refs,axis=1,keepdims=True)
    gu = generated/np.linalg.norm(generated,axis=1,keepdims=True)
    pairwise = ru@gu.T
    rmean,gmean = ru.mean(0),gu.mean(0)
    text = np.array([1.,0.,0.])
    clip_images = np.array([[1.,2.,2.],[0.,3.,4.],[2.,3.,6.]])
    cu = clip_images/np.linalg.norm(clip_images,axis=1,keepdims=True)
    clip_scores = cu@text
    # Scores below are a teaching fixture in the numeric units used by the course thresholds.
    samples = [(69,18),(60.1,17.1),(61,18.1),(69,20),(62,18.9),(57.1,17.1)]
    thresholds=[]
    for (obj,info),(d,c) in zip(metadata().items(),samples):
        bd,bc=info["baseline"]["DINO"],info["baseline"]["CLIP-T"]
        thresholds.append({"object":obj,"dino":d,"clip_t":c,"dino_threshold":bd,"clip_threshold":bc,
                           "dino_pass":d>bd,"clip_pass":c>bc,"point":int(d>bd and c>bc)})
    return {"dino_fixture":{"reference_vectors":refs.tolist(),"generated_vectors":generated.tolist(),
                            "unit_references":ru.tolist(),"unit_generated":gu.tolist(),
                            "pairwise_cosine":pairwise.tolist(),"per_generated_mean":pairwise.mean(0).tolist(),
                            "all_pairs_mean":float(pairwise.mean()),"display_times_100":float(100*pairwise.mean()),
                            "dot_of_mean_unit_vectors":float(rmean@gmean),
                            "cosine_of_mean_unit_vectors":float((rmean@gmean)/(np.linalg.norm(rmean)*np.linalg.norm(gmean))),
                            "aggregation":"all 2 references by all 3 generated vectors, six equally weighted pairs"},
            "clip_fixture":{"text_vector":text.tolist(),"image_vectors":clip_images.tolist(),
                            "norms":np.linalg.norm(clip_images,axis=1).tolist(),
                            "cosines":clip_scores.tolist(),"mean":float(clip_scores.mean()),
                            "display_times_100":float(100*clip_scores.mean())},
            "threshold_fixture":thresholds,"fixture_points":sum(r["point"] for r in thresholds),
            "object5_tradeoff":[{"label":"A","dino":59.,"clip_t":21.},{"label":"B","dino":62.,"clip_t":20.},
                               {"label":"C","dino":66.,"clip_t":18.}],
            "fifteen_image_mean":{"cosines":[.2]*14+[0.],"mean":float(np.mean([.2]*14+[0.])),
                                  "display_times_100":float(100*np.mean([.2]*14+[0.]))}}

def preprocessor_trace():
    source=DATA/"data/object-5/0.jpg"
    im=Image.open(source).convert("RGB")
    dc=json.loads((PRIMARY/"dinov2-large-preprocessor.json").read_text())
    cc=json.loads((PRIMARY/"clip-large-336-preprocessor.json").read_text())
    processors={"dino":BitImageProcessor(**dc),"clip":CLIPImageProcessor(**cc)}
    configs={"dino":dc,"clip":cc}
    out={}
    OUT.mkdir(parents=True,exist_ok=True)
    for name,proc in processors.items():
        cfg=configs[name]
        values=proc(images=im,return_tensors="pt")["pixel_values"]
        a=values[0].numpy().transpose(1,2,0)
        mean=np.array(cfg["image_mean"]);std=np.array(cfg["image_std"])
        rgb=np.rint(np.clip((a*std+mean)*255,0,255)).astype(np.uint8)
        path=OUT/f"{name}-preprocessed.png"
        Image.fromarray(rgb).save(path)
        out[name]={"tensor_shape":list(values.shape),"min":float(values.min()),"max":float(values.max()),
                   "mean":cfg["image_mean"],"std":cfg["image_std"],"image":path.relative_to(ROOT).as_posix()}
    out["source"]=source.relative_to(ROOT).as_posix()
    out["original_shape"]=[512,512,3]
    out["dino_source_crop_box"]=[32,32,480,480]
    out["dino_patch_count_at_224"]=16*16
    out["dino_with_cls_sequence_length"]=16*16+1
    out["dino_feature_dimension"]=1024
    out["clip_patch_count_at_336"]=24*24
    out["clip_with_cls_sequence_length"]=24*24+1
    out["clip_projected_feature_dimension"]=768
    return out

def original_generation_calls():
    calls=[]
    class OutputImage:
        def __init__(self,record):self.record=record
        def save(self,path):self.record["saved_path"]=str(path).replace("\\","/")
    class RecordingPipeline:
        def __call__(self,*args,**kwargs):
            record={"prompt":args[0],"arguments":kwargs,"subject_categories":list(args[2:4])}
            calls.append(record)
            return SimpleNamespace(images=[OutputImage(record)])
    def local_image(path):
        rel=Path(path).as_posix().removeprefix("ml2025-hw10/")
        return Image.open(DATA/rel).convert("RGB")
    env={"os":SimpleNamespace(makedirs=lambda *a,**kw:None,path=os.path),"load_image":local_image}
    exec(compile(original_cell(12),"official-cell-12.py","exec"),env)
    pipe=RecordingPipeline()
    for obj,info in metadata().items():
        env["InferenceBlipDiffusion"](pipe,info["path"],info["name"],info["text_cond"],2,10,
                                     f"results/{obj}",15)
    blip_calls=[dict(x) for x in calls]
    calls.clear()
    env.update(pipe=pipe,instance_data_dir="ml2025-hw10/data/object-5")
    exec(compile(original_cell(33),"official-cell-33.py","exec"),env)
    custom_calls=[dict(x) for x in calls]
    blip_paths={r["saved_path"] for r in blip_calls}
    custom_paths={r["saved_path"] for r in custom_calls}
    return {"execution":"original helper cell 12 and generation cell 33 using a recording pipeline",
            "blip_call_count":len(blip_calls),"custom_call_count":len(custom_calls),
            "overwritten_paths":sorted(blip_paths&custom_paths,key=lambda s:int(Path(s).stem)),
            "final_unique_paths":len(blip_paths|custom_paths),
            "first_blip_call":blip_calls[0],"last_blip_call":blip_calls[-1],
            "first_custom_call":custom_calls[0],"last_custom_call":custom_calls[-1],
            "all_blip_paths":[r["saved_path"] for r in blip_calls],
            "all_custom_paths":[r["saved_path"] for r in custom_calls]}

def mask_loss_example():
    errors=torch.tensor([[[[1.,0.],[9.,9.]],[[2.,-2.],[9.,9.]],
                          [[0.,1.],[9.,9.]],[[-1.,1.],[9.,9.]]]],requires_grad=True)
    mask=torch.tensor([[[[1.,1.],[0.,0.]]]])
    loss=((errors.square()*mask).sum([1,2,3])/mask.sum([1,2,3])).mean()
    loss.backward()
    # Equal four-channel errors: the final singleton has no 1/2 batch factor.
    sample=torch.ones(2,4,1,1,requires_grad=True)
    mask2=torch.ones(2,1,1,1)
    mean2=((sample.square()*mask2).sum([1,2,3])/mask2.sum([1,2,3])).mean()
    grad2=torch.autograd.grad(mean2,sample)[0]
    singleton=torch.ones(1,4,1,1,requires_grad=True)
    mean1=singleton.square().sum()
    grad1=torch.autograd.grad(mean1,singleton)[0]
    return {"error":errors.detach().tolist(),"mask":mask.tolist(),"loss":float(loss.detach()),
            "sum_of_valid_squares":float((errors.detach().square()*mask).sum()),
            "spatial_denominator":2,"coordinate_denominator":8,"coordinate_mean":float(loss.detach()/4),
            "gradient":errors.grad.tolist(),"equal_error_batch_two_gradient_per_coordinate":float(grad2[0,0,0,0]),
            "equal_error_singleton_gradient_per_coordinate":float(grad1[0,0,0,0])}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    results={"versions":{"torch":torch.__version__,"diffusers":diffusers.__version__,
                         "transformers":transformers.__version__,"device":"cpu","threads":2},
             "data":data_inventory(),"tokenizer":tokenizer_traces(),"dataset":original_dataset_trace(),
             "batch_budget":batch_budget(),"parameters":parameter_counts(),"adamw":adamw_trace(),
             "scheduler":scheduler_budget(),"metrics":metric_examples(),"preprocessors":preprocessor_trace(),
             "generation_calls":original_generation_calls(),"loss":mask_loss_example()}
    (OUT/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"output":str(OUT/"results.json"),
                      "images":[r["images_presented"] for r in results["batch_budget"]],
                      "kv":results["parameters"]["kv_adapter"],"qkvo":results["parameters"]["qkvo_adapter"],
                      "dino_example":results["metrics"]["dino_fixture"]["display_times_100"],
                      "clip_example":results["metrics"]["clip_fixture"]["display_times_100"],
                      "call_counts":{k:results["scheduler"][k] for k in ("all_blip_calls","final_mixed_route_calls","blip_then_replace_calls")}},
                     ensure_ascii=False),flush=True)
    return results

if __name__=="__main__":
    main()
