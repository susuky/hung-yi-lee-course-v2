from pathlib import Path
import importlib.util,json,copy
import torch
ROOT=Path.cwd()
spec=importlib.util.spec_from_file_location("hw3",ROOT/"experiments/facial_expression_2019.py")
hw=importlib.util.module_from_spec(spec);spec.loader.exec_module(hw)
x,y=hw.read_csv(hw.OUT/"shapes_train.csv")
model,run=hw.fit("cnn_unit_diagnosis","cnn",x,y,255.,False)
mask=torch.arange(len(y))%10!=0
xt,yt=x[mask]/255,y[mask]
xv,yv=x[~mask]/255,y[~mask]
before=hw.evaluate(model,xv,yv)
torch.save({"state_dict":model.state_dict(),"scale":255.,"classes":hw.SHAPES,"epoch":run["best_epoch"]},hw.OUT/"shapes_cnn_unit.pth")
def describe_bn(m):
    rows=[]
    with torch.no_grad():
        current=xt
        for layer in m.cnn:
            if isinstance(layer,torch.nn.BatchNorm2d):
                rows.append({"channels":layer.num_features,"num_batches_tracked":int(layer.num_batches_tracked),
                    "first_running_means":layer.running_mean[:4].tolist(),
                    "first_running_variances":layer.running_var[:4].tolist(),
                    "first_current_means":current.mean((0,2,3))[:4].tolist(),
                    "first_current_variances":current.var((0,2,3),unbiased=True)[:4].tolist(),
                    "mean_running_variance":float(layer.running_var.mean()),
                    "mean_current_variance":float(current.var((0,2,3),unbiased=True).mean())})
            current=layer(current)
    return rows
before_bn=describe_bn(model)
calibrated=copy.deepcopy(model)
calibrated.eval()
for layer in calibrated.modules():
    if isinstance(layer,torch.nn.BatchNorm2d):
        layer.reset_running_stats()
        layer.momentum=None
        layer.train()
with torch.no_grad():
    calibrated(xt)
calibrated.eval()
after=hw.evaluate(calibrated,xv,yv)
after_bn=describe_bn(calibrated)
result={"method":"Same selected CNN weights; reset BatchNorm buffers; one full training-only forward with only BatchNorm in train mode; Dropout stays eval; then evaluate validation.",
        "checkpoint_epoch":run["best_epoch"],"checkpoint_updates":run["best_epoch"]*3,
        "initial_variance_weight":.9**(run["best_epoch"]*3),"before":before,"after":after,
        "before_bn":before_bn,"after_bn":after_bn,
        "source_run":run["name"],"train_count":126,"val_count":14}
(hw.OUT/"batchnorm-diagnosis.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
fig,axs=hw.plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
for ax,metric in zip(axs,["loss","accuracy"]):
    vals=[before[metric],after[metric]]
    bars=ax.bar(["Stored BN statistics","Training-only refresh"],vals,color=["#b67137","#167b8b"])
    ax.bar_label(bars,fmt="%.4f",padding=4);ax.set_title("Validation "+metric)
    ax.set_ylim(0,max(vals)*1.25 if metric=="loss" else 1.2)
fig.suptitle("Same selected CNN weights, changed BatchNorm buffers; 14 constructed validation images")
hw.save_figure(fig,"batchnorm-diagnosis.png")
print(json.dumps({"epoch":result["checkpoint_epoch"],"updates":result["checkpoint_updates"],
"initial_variance_weight":result["initial_variance_weight"],
"before":{"accuracy":before["accuracy"],"loss":before["loss"]},
"after":{"accuracy":after["accuracy"],"loss":after["loss"]},
"first_bn_before":before_bn[0],"first_bn_after":after_bn[0]},ensure_ascii=False),flush=True)
