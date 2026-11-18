"""Food-11 (ML2023 HW3): real images, original CNN, two training views."""
from pathlib import Path
from collections import Counter
import copy, csv, json, random, time, zipfile
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "sources/data/root-ml2023-hw3"
DEFAULT = dict(seed=6666, train_per_class=60, valid_per_class=30,
               updates=80, batch_size=22, learning_rate=0.0003,
               weight_decay=0.00001, checkpoint_every=20,
               perplexity=30, tsne_seed=42, tsne_iterations=1000)
torch.set_num_threads(4)

def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")

def official_classifier():
    nb = json.loads((ROOT/"sources/notebooks/root-ml2023-hw03-official.ipynb").read_text(encoding="utf-8"))
    scope = {"torch": torch, "nn": nn}
    exec("".join(nb["cells"][15]["source"]), scope)
    return scope["Classifier"]

def fixed_transform():
    return T.Compose([T.Resize((128,128)), T.ToTensor()])

def augmented_transform():
    return T.Compose([
        T.RandomResizedCrop(128, scale=(0.8,1.0), ratio=(0.9,1.1)),
        T.RandomHorizontalFlip(0.5),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        T.ToTensor(),
    ])

def prepare(config, output):
    inventory = json.loads((DATA/"archive-files.json").read_text(encoding="utf-8"))
    files = [r["path"] for r in inventory["images"]]
    selected = {}
    counts = {}
    for split_index, (split, amount) in enumerate([("train",config["train_per_class"]),
                                                  ("valid",config["valid_per_class"])]):
        rng = random.Random(config["seed"]+split_index)
        selected[split] = []
        counts[split] = {}
        for label in range(11):
            group = sorted(p for p in files if p.startswith(split+"/")
                           and int(Path(p).stem.split("_")[0]) == label)
            counts[split][label] = len(group)
            selected[split].extend(sorted(rng.sample(group, amount)))
    selected["test"] = [f"test/{i:04d}.jpg" for i in [0,1499,2999]]
    with zipfile.ZipFile(DATA/"food-11.zip") as archive:
        for paths in selected.values():
            for name in paths:
                dest = DATA/"selected"/name
                if not dest.exists():
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    dest.write_bytes(archive.read(name))
    result = {"official_counts":inventory["image_counts"],"per_class_counts":counts,
              "selection_seed":config["seed"],"selected":selected,
              "sample_counts":{k:len(v) for k,v in selected.items()}}
    dump(Path(output)/"selected-images.json", result)
    return result

def read_photo(name):
    with Image.open(DATA/"selected"/name) as image:
        return image.convert("RGB")

def batch_images(paths, transform):
    return torch.stack([transform(read_photo(p)) for p in paths])

def labels_for(paths):
    return torch.tensor([int(Path(p).stem.split("_")[0]) for p in paths],dtype=torch.long)

@torch.no_grad()
def evaluate(model, paths, batch_size=22):
    model.eval()
    total_loss = 0.
    predictions, labels, logits_all = [], [], []
    for i in range(0,len(paths),batch_size):
        group = paths[i:i+batch_size]
        x, y = batch_images(group,fixed_transform()), labels_for(group)
        logits = model(x)
        total_loss += float(F.cross_entropy(logits,y,reduction="sum"))
        predictions.extend(logits.argmax(1).tolist())
        labels.extend(y.tolist())
        logits_all.extend(logits.tolist())
    correct = sum(a==b for a,b in zip(predictions,labels))
    return {"count":len(paths),"correct":correct,"accuracy":correct/len(paths),
            "ce":total_loss/len(paths),"predictions":predictions,"labels":labels,
            "logits":logits_all}

def make_batch_plan(count, config):
    rng = np.random.default_rng(config["seed"]+3)
    batches = []
    while len(batches) < config["updates"]:
        order = rng.permutation(count).tolist()
        batches.extend([order[i:i+config["batch_size"]]
                        for i in range(0,count,config["batch_size"])])
    return batches[:config["updates"]]

def train_arm(name, config, selected, initial, batch_plan, output):
    started = time.time()
    model = official_classifier()()
    model.load_state_dict(initial)
    optimizer = torch.optim.Adam(model.parameters(),lr=config["learning_rate"],
                                 weight_decay=config["weight_decay"])
    transform = fixed_transform() if name=="fixed" else augmented_transform()
    torch.manual_seed(config["seed"]+5)
    rows, validations = [], []
    best_key, best_state, best_step = None, None, None
    for step, indices in enumerate(batch_plan,1):
        paths = [selected["train"][i] for i in indices]
        images, labels = batch_images(paths,transform), labels_for(paths)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = F.cross_entropy(logits,labels)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
        optimizer.step()
        rows.append({"update":step,"count":len(indices),"ce":float(loss.detach()),
                     "correct":int((logits.argmax(1)==labels).sum()),
                     "gradient_norm_before_clip":float(grad_norm)})
        if step % config["checkpoint_every"]==0 or step==config["updates"]:
            valid = evaluate(model,selected["valid"],config["batch_size"])
            validations.append({"update":step,**valid})
            key = (valid["correct"],-valid["ce"])
            if best_key is None or key > best_key:
                best_key,best_step = key,step
                best_state = copy.deepcopy(model.state_dict())
            print(json.dumps({"arm":name,"update":step,"correct":valid["correct"],
                              "n":valid["count"],"ce":valid["ce"]}),flush=True)
    model.load_state_dict(best_state)
    model.eval()
    train_eval = evaluate(model,selected["train"],config["batch_size"])
    valid_eval = evaluate(model,selected["valid"],config["batch_size"])
    destination = Path(output)/f"{name}-best.pt"
    torch.save({"model":best_state,"update":best_step,"config":config},destination)
    result = {"arm":name,"train_steps":rows,"validation":validations,"chosen_update":best_step,
              "train_fixed_view":train_eval,"valid_fixed_view":valid_eval,
              "checkpoint":destination.relative_to(ROOT).as_posix(),
              "elapsed_seconds":time.time()-started}
    dump(Path(output)/f"{name}-training.json",result)
    return model,result

def train_experiment(config, inventory, output):
    output = Path(output); output.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(config["seed"])
    model = official_classifier()()
    initial = copy.deepcopy(model.state_dict())
    plan = make_batch_plan(len(inventory["selected"]["train"]),config)
    dump(output/"batch-plan.json",plan)
    models, result = {}, {"config":config,"parameter_count":sum(p.numel() for p in model.parameters()),
                         "initial_valid":evaluate(model,inventory["selected"]["valid"],config["batch_size"]),
                         "arms":{}}
    for name in ["fixed","augmented"]:
        models[name],result["arms"][name] = train_arm(
            name,config,inventory["selected"],initial,plan,output)
    dump(output/"training-results.json",result)
    return models,result

@torch.no_grad()
def collect_features(model, paths, batch_size=22):
    model.eval()
    mid, top, labels = [], [], []
    for i in range(0,len(paths),batch_size):
        group = paths[i:i+batch_size]
        images = batch_images(group,fixed_transform())
        middle = model.cnn[:12](images)
        last = model.cnn[12:](middle)
        mid.append(middle.flatten(1).numpy())
        top.append(last.flatten(1).numpy())
        labels.extend(labels_for(group).tolist())
    return {"mid":np.concatenate(mid),"top":np.concatenate(top),
            "labels":np.asarray(labels),"paths":np.asarray(paths)}

def original_notebook_examples():
    features = np.array([[1.,2.],[3.,4.],[5.,6.]])
    labels = [0,1,0]
    masks = [(labels==label).tolist() for label in np.unique(labels)]
    labels = [0]
    try:
        features[labels == np.unique(labels)[0],0]
        overwrite = "completed"
    except Exception as exc:
        overwrite = type(exc).__name__+": "+str(exc)
    original = np.squeeze(np.arange(6).reshape(1,6))
    fixed = np.arange(6).reshape(1,6)
    singleton = torch.tensor([[1.,3.,2.]]).argmax(1)
    original_prediction = singleton.squeeze().tolist()
    try:
        accumulator=[]
        accumulator += original_prediction
        prediction_error = "completed"
    except Exception as exc:
        prediction_error = type(exc).__name__+": "+str(exc)
    return {"numpy_scalar_reverse_comparison_masks":masks,
            "overwritten_labels_error":overwrite,
            "squeezed_shape":list(original.shape),
            "original_extend_items":original.tolist(),
            "preserved_batch_shape":list(fixed.shape),
            "safe_prediction":singleton.tolist(),
            "squeezed_prediction_type":type(original_prediction).__name__,
            "list_add_error":prediction_error,
            "official_full_valid_last_batch":3643%64,
            "official_full_test_last_batch":3000%64}

@torch.no_grad()
def export_predictions(model, paths, output):
    model.eval()
    rows=[]
    for i in range(0,len(paths),2):
        group=paths[i:i+2]
        logits=model(batch_images(group,fixed_transform()))
        for path,pred in zip(group,logits.argmax(1).tolist()):
            rows.append({"Id":Path(path).stem,"Category":pred})
    with Path(output).open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["Id","Category"]);writer.writeheader();writer.writerows(rows)
    return rows

def report_transform():
    return T.Compose([
        T.RandomResizedCrop(128, scale=(0.8,1.0), ratio=(0.9,1.1)),
        T.RandomHorizontalFlip(0.5),
        T.RandomRotation(15),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        T.RandomPerspective(distortion_scale=0.12,p=0.5),
        T.ToTensor(),
    ])
