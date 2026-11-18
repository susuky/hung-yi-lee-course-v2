r"""2025 MyGO HW6: official split/CNN, two CPU training recipes.
Run from project root:
.qa\torch-env\Scripts\python.exe experiments\morning_imageclass2025.py
"""
from pathlib import Path
import argparse, ast, copy, json, math, os, platform, time
import numpy as np
import PIL
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["anon", "mutsumi", "nyamuchi", "rana", "sakiko",
          "soyo", "taki", "tomori", "uika", "umiri"]
label2class = {name: i for i, name in enumerate(LABELS)}
NOTEBOOK = ROOT / "sources/code/morning-imageclass2025-official.ipynb"

def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

def official_class(cell, name):
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    tree = ast.parse("".join(notebook["cells"][cell]["source"]))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    namespace = dict(nn=nn, Dataset=Dataset, Image=Image, os=os,
                     json=json, label2class=label2class)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(NOTEBOOK), "exec"),
         namespace)
    return namespace[name]

MyGOCharacterDataset = official_class(23, "MyGOCharacterDataset")
MyCNNModel = official_class(34, "MyCNNModel")
MyLinearModel = official_class(30, "MyLinearModel")

def fixed_transform(image):
    image = image.resize((128, 128), resample=Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(image, dtype=np.uint8)).permute(2, 0, 1).float().div(255)

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    rows, batch_means = [], []
    for images, labels, ids in loader:
        logits = model(images)
        loss = F.cross_entropy(logits, labels, reduction="none")
        batch_means.append(float(loss.mean()))
        for image_id, label, z, ce in zip(ids, labels, logits, loss):
            rows.append(dict(id=int(image_id), label=int(label),
                             logits=z.tolist(), loss=float(ce), pred=int(z.argmax())))
    correct = sum(r["pred"] == r["label"] for r in rows)
    return dict(n=len(rows), correct=correct, accuracy=correct/len(rows),
                loss=sum(r["loss"] for r in rows)/len(rows),
                mean_of_batch_means=sum(batch_means)/len(batch_means)), rows

def mechanics(model, first_image):
    model.eval()
    shape_rows, x = [], first_image.unsqueeze(0)
    with torch.no_grad():
        for i, layer in enumerate(model.simple_CNN):
            x = layer(x)
            shape_rows.append(dict(index=i, layer=type(layer).__name__, shape=list(x.shape)))
    params = [dict(name=n, shape=list(p.shape), count=p.numel())
              for n, p in model.named_parameters()]
    buffers = [dict(name=n, shape=list(p.shape), count=p.numel(), dtype=str(p.dtype))
               for n, p in model.named_buffers()]
    conv = nn.Conv2d(3, 9, 2, 1, 1)
    p = torch.tensor([[.4,.3,.3],[.3,.4,.3],[.5,.2,.3],[.8,.1,.1]],
                     dtype=torch.float64)
    y = torch.tensor([0,1,0,2])
    logits = p.log().requires_grad_()
    nll = F.cross_entropy(logits, y, reduction="none")
    nll.mean().backward()
    with torch.device("meta"):
        wrong_model = MyLinearModel()
    mismatch = wrong_model.load_state_dict(model.state_dict(), strict=False)
    try:
        wrong_model.load_state_dict(model.state_dict(), strict=True)
    except RuntimeError as exc:
        strict_message = str(exc)
    one_d = torch.tensor([[[0.,0.,1.,1.,1.,0.,1.,0.,0.,0.]]])
    one_k = torch.tensor([[[-1.,1.,-1.]]])
    pool_input = torch.tensor([[[[2.,2.,7.,3.],[9.,4.,6.,1.],
                                [8.,5.,2.,4.],[3.,1.,2.,6.]]]])
    mlp_layers = [49152*4096+4096,4096*512+512,512*10+10]
    return dict(cnn_parameters=params, cnn_parameter_count=sum(p["count"] for p in params),
                cnn_buffers=buffers, layer_shapes=shape_rows,
                example_conv=dict(weight_shape=list(conv.weight.shape),
                                  weight_count=conv.weight.numel(), bias_count=conv.bias.numel(),
                                  total=sum(t.numel() for t in conv.parameters())),
                mlp=dict(layer_counts=mlp_layers, total=sum(mlp_layers),
                         float32_bytes=sum(mlp_layers)*4, MiB=sum(mlp_layers)*4/1024**2),
                cross_entropy=dict(probabilities=p.tolist(), labels=y.tolist(),
                    logits=logits.detach().tolist(), nats_per_row=nll.tolist(),
                    nats_sum=float(nll.detach().sum()), nats_mean=float(nll.detach().mean()),
                    bits_per_row=(nll/math.log(2)).tolist(),
                    bits_sum=float(nll.detach().sum()/math.log(2)),
                    incorrect_probabilities_as_logits=float(F.cross_entropy(p,y)),
                    mean_gradient=logits.grad.tolist()),
                conv1d=dict(input=one_d.flatten().tolist(), kernel=one_k.flatten().tolist(),
                            output=F.conv1d(one_d,one_k).flatten().tolist()),
                pooling=dict(input=pool_input[0,0].tolist(),
                             max=F.max_pool2d(pool_input,2)[0,0].tolist(),
                             average=F.avg_pool2d(pool_input,2)[0,0].tolist()),
                wrong_class_load=dict(missing=mismatch.missing_keys,
                    unexpected=mismatch.unexpected_keys, strict_error=strict_message))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path,
                    default=ROOT/"sources/data/morning-imageclass2025")
    ap.add_argument("--out", type=Path, default=ROOT/"experiments/output/morning-imageclass2025")
    ap.add_argument("--epochs", type=int, default=0,
                    help="0: choose 2..20 from first paired epoch timing, targeting 600 seconds")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    np.random.seed(42)
    started = time.perf_counter()
    datasets = {s: MyGOCharacterDataset(str(args.data_dir/s/(s+".json")),
                                       str(args.data_dir/s), fixed_transform)
                for s in ["train","valid","test"]}
    train, valid, test = [datasets[s] for s in ["train","valid","test"]]
    valid_loader = DataLoader(valid, batch_size=32, shuffle=False, num_workers=0)
    test_loader = DataLoader(test, batch_size=32, shuffle=False, num_workers=0)
    initial_model = MyCNNModel()
    initial = copy.deepcopy(initial_model.state_dict())
    torch.save(initial, out/"initial.pt")
    save(out/"mechanics.json", mechanics(initial_model, train[0][0]))
    orders = [np.random.default_rng(2025+epoch).permutation(len(train)).tolist()
              for epoch in range(max(20, args.epochs))]
    recipes = ["fixed", "hflip"]
    models = {name: MyCNNModel() for name in recipes}
    optimizers = {}
    for name in recipes:
        models[name].load_state_dict(initial)
        optimizers[name] = torch.optim.Adam(models[name].parameters(), lr=2e-4,
                                            weight_decay=1e-5)
    flip_rng = torch.Generator().manual_seed(4242)
    config = dict(seed=42, order_seed_rule="2025 + zero-based epoch", flip_seed=4242,
                  batch_size=32, learning_rate=2e-4, weight_decay=1e-5,
                  optimizer="Adam", threads=2, device="cpu",
                  transforms="PIL RGB/bilinear 128x128; CHW float32 /255; hflip uses torch.flip on width",
                  selection="highest valid correct count; first completed epoch wins ties",
                  epoch_policy="explicit --epochs or clamp(floor(600/first paired epoch seconds),2,20)",
                  counts={s:len(ds) for s,ds in datasets.items()},
                  versions=dict(python=platform.python_version(),torch=str(torch.__version__),
                                numpy=np.__version__,pillow=PIL.__version__))
    save(out/"inputs.json",dict(config=config, labels=label2class,
         metadata={s:ds.metadata for s,ds in datasets.items()},
         planned_orders=orders))
    history, best, updates, flip_records = {n:[] for n in recipes}, {n:-1 for n in recipes}, {n:0 for n in recipes}, []
    initial_metrics, initial_rows = evaluate(initial_model, valid_loader)
    save(out/"initial-valid.json",dict(metrics=initial_metrics,rows=initial_rows))
    target_epochs = args.epochs if args.epochs else 20
    epoch = 0
    while epoch < target_epochs:
        pair_started = time.perf_counter()
        for name in recipes:
            model, optimizer = models[name], optimizers[name]
            model.train()
            loader = DataLoader(Subset(train,orders[epoch]),batch_size=32,
                                shuffle=False,num_workers=0)
            loss_sum, correct, count = 0.,0,0
            run_started = time.perf_counter()
            for batch_index,(images,labels,ids) in enumerate(loader):
                if name == "hflip":
                    mask = torch.rand(len(images),generator=flip_rng) < .5
                    images[mask] = images[mask].flip(-1)
                    flip_records.append(dict(epoch=epoch+1,batch=batch_index,
                                             ids=ids.tolist(),flipped=mask.tolist()))
                optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                loss = F.cross_entropy(logits,labels)
                loss.backward()
                first = epoch == 0 and batch_index == 0
                if first:
                    trace = dict(ids=ids.tolist(),labels=labels.tolist(),
                                 logits=logits.detach().tolist(),loss=float(loss.detach()),
                                 first_weight_before=float(model.simple_CNN[0].weight[0,0,0,0].detach()),
                                 first_weight_grad=float(model.simple_CNN[0].weight.grad[0,0,0,0]))
                optimizer.step()
                if first:
                    trace["first_weight_after"]=float(model.simple_CNN[0].weight[0,0,0,0].detach())
                    save(out/name/"first-update.json",trace)
                n=len(labels)
                loss_sum += float(loss.detach())*n
                correct += int((logits.argmax(1)==labels).sum())
                count += n
                updates[name] += 1
            metrics, rows = evaluate(model,valid_loader)
            record = dict(epoch=epoch+1,updates=updates[name],
                          train_seen_loss=loss_sum/count,train_seen_accuracy=correct/count,
                          valid=metrics,seconds=time.perf_counter()-run_started)
            history[name].append(record)
            save(out/name/f"valid-epoch-{epoch+1:02d}.json",dict(metrics=metrics,rows=rows))
            if metrics["correct"] > best[name]:
                best[name] = metrics["correct"]
                torch.save(dict(model=model.state_dict(),epoch=epoch+1,config=config,
                                valid=metrics),out/name/"best.pt")
            save(out/name/"history.json",history[name])
            print(json.dumps(dict(recipe=name,**record)),flush=True)
        epoch += 1
        if epoch == 1 and not args.epochs:
            pair_seconds = time.perf_counter()-pair_started
            target_epochs = max(2,min(20,int(600/pair_seconds)))
            config["first_pair_seconds"]=pair_seconds
            print(json.dumps(dict(first_pair_seconds=pair_seconds,selected_epochs=target_epochs)),flush=True)
    config["epochs"] = target_epochs
    save(out/"orders-used.json",orders[:target_epochs])
    save(out/"flips.json",flip_records)
    for name in recipes:
        torch.save(dict(model=models[name].state_dict(),epoch=epoch,config=config,
                        valid=history[name][-1]["valid"]),out/name/"last.pt")
    summaries = {}
    for name in recipes:
        saved = torch.load(out/name/"best.pt",map_location="cpu",weights_only=True)
        saved["config"] = config
        torch.save(saved,out/name/"best.pt")
        model = MyCNNModel()
        model.load_state_dict(saved["model"])
        metrics, rows = evaluate(model,valid_loader)
        original_rows = json.loads((out/name/f"valid-epoch-{saved['epoch']:02d}.json").read_text())["rows"]
        max_diff=max(abs(a-b) for x,y in zip(rows,original_rows)
                     for a,b in zip(x["logits"],y["logits"]))
        train_metrics, train_rows = evaluate(model,DataLoader(train,batch_size=32,
                                                              shuffle=False,num_workers=0))
        confusion = [[0]*10 for _ in range(10)]
        for row in rows: confusion[row["label"]][row["pred"]] += 1
        save(out/name/"best-valid.json",dict(metrics=metrics,rows=rows,confusion=confusion))
        save(out/name/"best-train.json",dict(metrics=train_metrics,rows=train_rows))
        summaries[name] = dict(best_epoch=saved["epoch"],best_valid=metrics,
             last_valid=history[name][-1]["valid"],fixed_train_at_best=train_metrics,
             confusion=confusion,checkpoint_reload_max_logit_difference=max_diff,
             train_seconds=sum(r["seconds"] for r in history[name]),
             best_file_bytes=(out/name/"best.pt").stat().st_size)
        models[name] = model
    selected = max(recipes,key=lambda name: summaries[name]["best_valid"]["correct"])
    save(out/"selection.json",dict(selected_recipe=selected,
         rule="highest validation correct; recipe order fixed,hflip breaks ties",
         summaries=summaries))
    for name in recipes:
        model=models[name]
        model.eval()
        predictions,test_rows=[],[]
        with torch.no_grad():
            for images,ids in test_loader:
                logits=model(images)
                for image_id,z in zip(ids,logits):
                    predictions.append(dict(id=int(image_id),pred=int(z.argmax())))
                    test_rows.append(dict(id=int(image_id),logits=z.tolist()))
        save(out/name/"predictions.json",predictions)
        save(out/name/"test-logits.json",test_rows)
        if name==selected: save(out/"predictions.json",predictions)
    save(out/"results.json",dict(config=config,initial_valid=initial_metrics,
         selected_recipe=selected,summaries=summaries,history=history,
         total_elapsed_seconds=time.perf_counter()-started))
    print(json.dumps(dict(complete=True,selected=selected,
          epochs=target_epochs,elapsed_seconds=time.perf_counter()-started)),flush=True)

if __name__ == "__main__":
    main()
