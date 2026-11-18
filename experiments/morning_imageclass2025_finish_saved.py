"""Finish the completed 11-epoch run from saved local checkpoints; no training."""
from pathlib import Path
import json,time
import torch
from torch.utils.data import DataLoader
from morning_imageclass2025 import (ROOT,MyGOCharacterDataset,MyCNNModel,
                                  fixed_transform,evaluate,save)
out=ROOT/"experiments/output/morning-imageclass2025"
data=ROOT/"sources/data/morning-imageclass2025"
torch.set_num_threads(2)
started=time.perf_counter()
inputs=json.loads((out/"inputs.json").read_text(encoding="utf-8"))
config=inputs["config"]
config.update(epochs=11,first_pair_seconds=54.516588900005445)
recipes=["fixed","hflip"]
history={n:json.loads((out/n/"history.json").read_text()) for n in recipes}
sets={s:MyGOCharacterDataset(str(data/s/(s+".json")),str(data/s),fixed_transform)
      for s in ["train","valid","test"]}
valid_loader=DataLoader(sets["valid"],batch_size=32,shuffle=False,num_workers=0)
test_loader=DataLoader(sets["test"],batch_size=32,shuffle=False,num_workers=0)
models,summaries={},{}
for name in recipes:
    # These files were produced by this experiment. Permit exactly the saved
    # version-string subclass once, then save plain string metadata.
    for filename in ["best.pt","last.pt"]:
        path=out/name/filename
        if not path.exists(): continue
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            checkpoint=torch.load(path,map_location="cpu",weights_only=True)
        checkpoint["config"]=config
        torch.save(checkpoint,path)
    saved=torch.load(out/name/"best.pt",map_location="cpu",weights_only=True)
    model=MyCNNModel()
    model.load_state_dict(saved["model"])
    metrics,rows=evaluate(model,valid_loader)
    original=json.loads((out/name/f"valid-epoch-{saved['epoch']:02d}.json").read_text())["rows"]
    maximum=max(abs(a-b) for x,y in zip(rows,original)
                for a,b in zip(x["logits"],y["logits"]))
    train_metrics,train_rows=evaluate(model,DataLoader(sets["train"],batch_size=32,
                                                        shuffle=False,num_workers=0))
    confusion=[[0]*10 for _ in range(10)]
    for row in rows: confusion[row["label"]][row["pred"]]+=1
    save(out/name/"best-valid.json",dict(metrics=metrics,rows=rows,confusion=confusion))
    save(out/name/"best-train.json",dict(metrics=train_metrics,rows=train_rows))
    summaries[name]=dict(best_epoch=saved["epoch"],best_valid=metrics,
        last_valid=history[name][-1]["valid"],fixed_train_at_best=train_metrics,
        confusion=confusion,checkpoint_reload_max_logit_difference=maximum,
        train_seconds=sum(r["seconds"] for r in history[name]),
        best_file_bytes=(out/name/"best.pt").stat().st_size,
        last_checkpoint_saved=(out/name/"last.pt").exists())
    models[name]=model
selected=max(recipes,key=lambda n:summaries[n]["best_valid"]["correct"])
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
initial=json.loads((out/"initial-valid.json").read_text())["metrics"]
save(out/"results.json",dict(config=config,initial_valid=initial,
    selected_recipe=selected,summaries=summaries,history=history,
    training_epoch_and_validation_seconds=sum(s["train_seconds"] for s in summaries.values()),
    postprocessing_seconds=time.perf_counter()-started,
    recovery=dict(reason="TorchVersion metadata rejected by weights_only=True after all 22 training epochs.",
                  training_repeated=False,last_hflip_weights_saved=False,
                  last_hflip_validation_logits_saved=True)))
print(json.dumps(dict(complete=True,selected=selected,summaries=summaries,
    seconds=time.perf_counter()-started)),flush=True)
