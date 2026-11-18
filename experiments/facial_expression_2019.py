"""2019 HW3 follow-along: exact sample CNN, matched DNN and constructed grayscale images.
Run: python experiments/facial_expression_2019.py experiment
Train your CSV: python experiments/facial_expression_2019.py train train.csv model.pth --epochs 32
Predict: python experiments/facial_expression_2019.py predict test.csv model.pth prediction.csv
"""
from pathlib import Path
import argparse, csv, json, math, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/results/facial-expression-2019"
FIG = ROOT / "assets/figures/facial-expression-2019"
SHAPES = ["vertical", "horizontal", "plus", "ring", "square", "triangle", "H"]
torch.set_num_threads(2)

class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1,64,4,2,1), nn.BatchNorm2d(64), nn.LeakyReLU(.2),
            nn.Conv2d(64,64,3,1,1), nn.BatchNorm2d(64), nn.LeakyReLU(.2), nn.MaxPool2d(2,2),
            nn.Conv2d(64,128,3,1,1), nn.BatchNorm2d(128), nn.LeakyReLU(.2),
            nn.Conv2d(128,128,3,1,1), nn.BatchNorm2d(128), nn.LeakyReLU(.2), nn.MaxPool2d(2,2),
            nn.Conv2d(128,256,3,1,1), nn.BatchNorm2d(256), nn.LeakyReLU(.2),
            nn.Conv2d(256,256,3,1,1), nn.BatchNorm2d(256), nn.LeakyReLU(.2), nn.MaxPool2d(2,2))
        self.fc = nn.Sequential(
            nn.Linear(256*3*3,1024), nn.LeakyReLU(.2), nn.Dropout(.5),
            nn.Linear(1024,512), nn.LeakyReLU(.2), nn.Dropout(.5), nn.Linear(512,7))
        # The original sample changes Conv weights; its Linear weights keep their defaults.
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.normal_(module.weight, 0., .02)
    def forward(self,x):
        return self.fc(self.cnn(x).flatten(1))

class MatchedDNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Flatten(), nn.Linear(2304,1431), nn.LeakyReLU(.2), nn.Dropout(.5),
            nn.Linear(1431,512), nn.LeakyReLU(.2), nn.Dropout(.5), nn.Linear(512,7))
    def forward(self,x):
        return self.fc(x)

def read_csv(path, labelled=True):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows=list(csv.reader(f))[1:]
    x=np.stack([np.fromstring(row[1],sep=" ",dtype=np.float32).reshape(1,48,48) for row in rows])
    y=np.array([int(row[0]) for row in rows],dtype=np.int64)
    return torch.from_numpy(x),torch.from_numpy(y)

def make_shapes():
    rng=np.random.default_rng(2026)
    yy,xx=np.mgrid[:48,:48]
    images=[]
    for i in range(140):
        cls=i%7
        cx,cy=rng.integers(10,38,size=2)
        dx,dy=xx-cx,yy-cy
        if cls==0: mask=(abs(dx)<=2)&(abs(dy)<=9)
        elif cls==1: mask=(abs(dy)<=2)&(abs(dx)<=9)
        elif cls==2: mask=((abs(dx)<=2)&(abs(dy)<=9))|((abs(dy)<=2)&(abs(dx)<=9))
        elif cls==3: mask=(dx*dx+dy*dy>=36)&(dx*dx+dy*dy<=81)
        elif cls==4: mask=(abs(dx)<=7)&(abs(dy)<=7)
        elif cls==5: mask=(dy>=-9)&(dy<=8)&(abs(dx)<=(dy+9)*.55)
        else: mask=(((abs(dx-5)<=1)|(abs(dx+5)<=1))&(abs(dy)<=8))|((abs(dy)<=1)&(abs(dx)<=6))
        pixels=rng.uniform(18,38)+rng.normal(0,6,(48,48))
        pixels[mask]=rng.uniform(170,240)+rng.normal(0,6,int(mask.sum()))
        images.append(np.clip(np.rint(pixels),0,255).astype(np.uint8))
    return np.stack(images),np.arange(140)%7

def write_csvs(images, labels):
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"shapes_train.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f);w.writerow(["label","feature"])
        for y,x in zip(labels,images):w.writerow([int(y)," ".join(map(str,x.ravel()))])
    with (OUT/"shapes_test.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f);w.writerow(["id","feature"])
        for i,x in enumerate(images[::10]):w.writerow([i," ".join(map(str,x.ravel()))])

def evaluate(model,x,y):
    model.eval()
    with torch.no_grad():
        logits=torch.cat([model(x[i:i+128]) for i in range(0,len(x),128)],dim=0)
        losses=F.cross_entropy(logits,y,reduction="none")
        pred=logits.argmax(1)
        return {"loss":float(losses.mean()),"accuracy":float((pred==y).float().mean()),
                "logits":logits.tolist(),"predictions":pred.tolist(),"losses":losses.tolist()}

def fit(name, kind, raw_x, y, scale=255., flip=False, epochs=32, batch_size=42):
    torch.manual_seed(31415)
    model=Classifier() if kind=="cnn" else MatchedDNN()
    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    train_mask=torch.arange(len(y))%10!=0
    x=raw_x/scale
    xt,yt=x[train_mask],y[train_mask]
    xv,yv=x[~train_mask],y[~train_mask]
    # Separate generators preserve shuffle order and model Dropout draws across CNN variants.
    shuffle=torch.Generator().manual_seed(2718)
    augmentation=torch.Generator().manual_seed(1618)
    history=[];best_acc=-1.;best_state=None;best_epoch=0;first_step={}
    start=time.perf_counter()
    for epoch in range(1,epochs+1):
        model.train()
        order=torch.randperm(len(yt),generator=shuffle)
        online_loss=0.;correct=0
        for start_i in range(0,len(yt),batch_size):
            ids=order[start_i:start_i+batch_size]
            xb,yb=xt[ids].clone(),yt[ids]
            if flip:
                choices=torch.rand(len(ids),generator=augmentation)<.5
                xb[choices]=xb[choices].flip(3)
            optimizer.zero_grad()
            logits=model(xb)
            loss=F.cross_entropy(logits,yb)
            loss.backward()
            if epoch==1 and start_i==0:
                last=model.fc[-1]
                first_step={"first_indices":ids.tolist(),"first_target":int(yb[0]),
                            "first_logits":logits[0].detach().tolist(),
                            "first_probabilities":logits[0].softmax(0).detach().tolist(),
                            "batch_loss":float(loss.detach()),
                            "last_bias_gradient":last.bias.grad.tolist(),
                            "last_bias_expected_gradient":
                                (logits.softmax(1)-F.one_hot(yb,7)).mean(0).detach().tolist(),
                            "first_weight_gradient_norm":float(next(model.parameters()).grad.norm())}
            optimizer.step()
            online_loss+=float(loss.detach())*len(ids)
            correct+=int((logits.argmax(1)==yb).sum())
        train_eval=evaluate(model,xt,yt)
        val_eval=evaluate(model,xv,yv)
        history.append({"epoch":epoch,"train_loss":train_eval["loss"],"train_accuracy":train_eval["accuracy"],
                        "val_loss":val_eval["loss"],"val_accuracy":val_eval["accuracy"],
                        "online_train_loss":online_loss/len(yt),"online_train_accuracy":correct/len(yt)})
        if val_eval["accuracy"]>best_acc:
            best_acc=val_eval["accuracy"];best_epoch=epoch
            best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
        if epoch in (1,8,16,24,32) or epoch==epochs:
            print(json.dumps({"run":name,**history[-1]},ensure_ascii=False),flush=True)
    model.load_state_dict(best_state)
    chosen=evaluate(model,xv,yv)
    matrix=np.zeros((7,7),dtype=int)
    for a,b in zip(yv.tolist(),chosen["predictions"]):matrix[a,b]+=1
    return model,{"name":name,"kind":kind,"scale":scale,"flip":flip,
                  "epochs":epochs,"updates":epochs*math.ceil(len(yt)/batch_size),
                  "batch_size":batch_size,"train_count":len(yt),"validation_count":len(yv),
                  "parameters":sum(p.numel() for p in model.parameters()),
                  "history":history,"best_epoch":best_epoch,"best_validation":chosen,
                  "confusion_matrix":matrix.tolist(),"first_step":first_step,
                  "elapsed_seconds":time.perf_counter()-start}

def arithmetic():
    a=torch.arange(16,dtype=torch.float64).reshape(1,1,4,4)/15
    kernel=torch.ones(1,1,4,4,dtype=torch.float64)/16
    conv=F.conv2d(a,kernel,stride=2,padding=1)
    logits=torch.tensor([2.,0.,-1.,1.,0.,-2.,.5],dtype=torch.float64,requires_grad=True)
    ce=F.cross_entropy(logits[None],torch.tensor([3]));ce.backward()
    step=logits.detach()-.2*logits.grad
    bn=nn.BatchNorm2d(1).double()
    binput=torch.tensor([0.,2.],dtype=torch.float64).reshape(1,1,1,2)
    btrain=bn(binput).detach();bn.eval();beval=bn(binput).detach()
    dropout=nn.Dropout(.5)
    dinput=torch.tensor([2.,4.,6.,8.])
    torch.manual_seed(47);dtrain=dropout(dinput);dropout.eval();deval=dropout(dinput)
    model=Classifier()
    shapes=[];v=torch.zeros(2,1,48,48);model.eval()
    with torch.no_grad():
        for i,layer in enumerate(model.cnn):
            v=layer(v);shapes.append({"index":i,"layer":layer.__class__.__name__,"shape":list(v.shape)})
    conv_params=sum(p.numel() for m in model.cnn if isinstance(m,nn.Conv2d) for p in m.parameters())
    bn_params=sum(p.numel() for m in model.cnn if isinstance(m,nn.BatchNorm2d) for p in m.parameters())
    fc_params=sum(p.numel() for p in model.fc.parameters())
    layers=[{"name":name,"type":m.__class__.__name__,"parameters":sum(p.numel() for p in m.parameters(recurse=False))}
            for name,m in model.named_modules() if isinstance(m,(nn.Conv2d,nn.Linear,nn.BatchNorm2d))]
    means=[.15,.35,2.]
    return {"pixels_4x4":a.flatten().tolist(),"horizontal_flip":a.flip(3).flatten().tolist(),
            "conv_4x4":conv.flatten().tolist(),"pool":float(F.max_pool2d(conv,2)),
            "logits":logits.detach().tolist(),"target":3,"probabilities":logits.detach().softmax(0).tolist(),
            "cross_entropy":float(ce.detach()),"logit_gradient":logits.grad.tolist(),
            "logits_after_step":step.tolist(),"ce_after_step":float(F.cross_entropy(step[None],torch.tensor([3]))),
            "bn":{"input":[0.,2.],"train":btrain.flatten().tolist(),"running_mean":bn.running_mean.tolist(),
                  "running_var":bn.running_var.tolist(),"eval":beval.flatten().tolist(),"eps":bn.eps,"momentum":bn.momentum},
            "dropout":{"input":dinput.tolist(),"train":dtrain.tolist(),"eval":deval.tolist(),"p":.5,"seed":47},
            "epoch_loss":{"per_sample":[.1,.2,.3,.4,2.],"batch_sizes":[2,2,1],"batch_means":means,
                          "sample_mean":.6,"source_sum":sum(means),"mean_of_batch_means":sum(means)/3},
            "shapes":shapes,"layers":layers,
            "parameters":{"conv":conv_params,"batch_norm":bn_params,"fc":fc_params,
                          "cnn":conv_params+bn_params+fc_params,
                          "dnn":sum(p.numel() for p in MatchedDNN().parameters()),
                          "first_conv":layers[0]["parameters"],"dense_to_same_output":2305*64*24*24}}

def save_figure(fig,name):
    FIG.mkdir(parents=True,exist_ok=True)
    fig.savefig(FIG/name,dpi=150,facecolor="white",bbox_inches=None)
    plt.close(fig)

def figures(images,labels,stats,runs):
    plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    fig,axs=plt.subplots(1,4,figsize=(12,4.3),constrained_layout=True)
    panels=[(np.arange(16).reshape(4,4)/15,"Pixels / 15"),
            (np.arange(16).reshape(4,4)[:,::-1]/15,"Horizontal flip"),
            (np.array(stats["conv_4x4"]).reshape(2,2),"4 x 4 convolution\nstride 2, padding 1"),
            (np.array([[stats["pool"]]]),"2 x 2 max pool")]
    for ax,(arr,title) in zip(axs,panels):
        ax.imshow(arr,cmap="Blues",vmin=0,vmax=1)
        for (i,j),v in np.ndenumerate(arr):ax.text(j,i,f"{v:.3f}",ha="center",va="center",fontsize=9,color="white" if v>.6 else "black")
        ax.set_title(title);ax.set_xticks([]);ax.set_yticks([])
    save_figure(fig,"pixels-convolution.png")
    fig,axs=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    vals=[stats["parameters"][k] for k in ["conv","batch_norm","fc"]]
    axs[0].barh(["Conv weights + biases","BatchNorm gamma + beta","Fully connected"],vals,color=["#167b8b","#b5d3d7","#ef9840"])
    for i,v in enumerate(vals):axs[0].text(v+30000,i,f"{v:,}",va="center",fontsize=10)
    axs[0].set_xlim(0,3500000);axs[0].set_xlabel("Trainable parameters");axs[0].set_title("Where the sample CNN spends its parameters")
    totals=[stats["parameters"]["cnn"],stats["parameters"]["dnn"]]
    axs[1].bar(["CNN","Matched DNN"],totals,color=["#167b8b","#ef9840"])
    for i,v in enumerate(totals):axs[1].text(i,v+45000,f"{v:,}",ha="center")
    axs[1].set_ylim(0,4600000);axs[1].set_title(f"Difference: {totals[1]-totals[0]} parameters")
    save_figure(fig,"parameter-counts.png")
    fig,axs=plt.subplots(2,7,figsize=(12,4),constrained_layout=True)
    train_mask=np.arange(140)%10!=0
    for c in range(7):
        for r,mask in enumerate([train_mask,~train_mask]):
            idx=np.where((labels==c)&mask)[0][0]
            axs[r,c].imshow(images[idx],cmap="gray",vmin=0,vmax=255)
            axs[r,c].set_title(f"{SHAPES[c]}\nrow {idx}",fontsize=10);axs[r,c].set_xticks([]);axs[r,c].set_yticks([])
    fig.suptitle("Constructed images: 126 training (top), 14 validation (bottom)")
    save_figure(fig,"constructed-shapes.png")
    fig,axs=plt.subplots(2,2,figsize=(12,7),constrained_layout=True)
    for col,key in enumerate(["cnn_unit","dnn_unit"]):
        h=runs[key]["history"];epochs=[v["epoch"] for v in h]
        for row,metric in enumerate(["loss","accuracy"]):
            for split,color in [("train","#167b8b"),("val","#df7e28")]:
                axs[row,col].plot(epochs,[v[f"{split}_{metric}"] for v in h],label=split,color=color)
            axs[row,col].set_title(f"{key}: {metric}");axs[row,col].set_xlabel("Epoch");axs[row,col].legend()
            if metric=="accuracy":axs[row,col].set_ylim(0,1.04)
    fig.suptitle("Same images, 4.035 M parameters, 96 optimizer steps; epoch-end eval mode")
    save_figure(fig,"cnn-dnn-curves.png")
    fig,axs=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
    for key,color in [("cnn_raw","#8b67a5"),("cnn_unit","#167b8b"),("cnn_flip","#df7e28")]:
        h=runs[key]["history"]
        for ax,metric in zip(axs,["loss","accuracy"]):
            ax.plot([v["epoch"] for v in h],[v[f"val_{metric}"] for v in h],label=key,color=color)
            ax.set_title(f"Validation {metric}");ax.set_xlabel("Epoch");ax.legend()
    axs[1].set_ylim(0,1.04)
    fig.suptitle("Same initial CNN and 96 updates; one view per training row per epoch")
    save_figure(fig,"normalization-augmentation.png")
    fig,axs=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
    positions=np.arange(2);w=.24;b=stats["bn"]
    for off,k in [(-w,"input"),(0,"train"),(w,"eval")]:axs[0].bar(positions+off,b[k],w,label=k)
    axs[0].set_xticks(positions,["x=0","x=2"]);axs[0].legend();axs[0].set_title("BatchNorm: one training call, then eval")
    positions=np.arange(4);d=stats["dropout"]
    for off,k in [(-w,"input"),(0,"train"),(w,"eval")]:axs[1].bar(positions+off,d[k],w,label=k)
    axs[1].set_xticks(positions,["2","4","6","8"]);axs[1].legend();axs[1].set_title("Dropout p=0.5: retained values double")
    save_figure(fig,"train-eval-behavior.png")
    fig,axs=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    for ax,key in zip(axs,["cnn_flip","dnn_unit"]):
        m=np.array(runs[key]["confusion_matrix"])
        ax.imshow(m,cmap="Blues",vmin=0,vmax=2)
        for (i,j),v in np.ndenumerate(m):ax.text(j,i,str(v),ha="center",va="center",color="white" if v==2 else "black")
        ax.set_xticks(np.arange(7),SHAPES,rotation=45,ha="right");ax.set_yticks(np.arange(7),SHAPES)
        ax.set_xlabel("Predicted");ax.set_ylabel("True")
        ax.set_title(f"{key}, best epoch {runs[key]['best_epoch']}\n14 constructed validation images; counts")
    save_figure(fig,"confusion-matrices.png")
    fig,axs=plt.subplots(1,7,figsize=(14,3.5),constrained_layout=True)
    xv=images[::10];yv=labels[::10];v=runs["cnn_flip"]["best_validation"]
    order=np.argsort(v["losses"])[::-1][:7]
    for ax,i in zip(axs,order):
        ax.imshow(xv[i],cmap="gray",vmin=0,vmax=255);ax.set_xticks([]);ax.set_yticks([])
        ax.set_title(f"true {SHAPES[yv[i]]}\npred {SHAPES[v['predictions'][i]]}\nrow {10*i}, CE {v['losses'][i]:.3g}",fontsize=9)
    fig.suptitle("Largest validation losses from the selected CNN checkpoint")
    save_figure(fig,"largest-loss-images.png")

def predict(test_csv,checkpoint,output_csv):
    x,ids=read_csv(test_csv,labelled=False)
    payload=torch.load(checkpoint,map_location="cpu",weights_only=True)
    model=Classifier();model.load_state_dict(payload["state_dict"]);model.eval()
    with torch.no_grad():
        pred=torch.cat([model(x[i:i+128]/payload["scale"]).argmax(1) for i in range(0,len(x),128)]).tolist()
    with open(output_csv,"w",encoding="utf-8",newline="") as f:
        w=csv.writer(f);w.writerow(["id","label"]);w.writerows(zip(ids.tolist(),pred))
    return pred

def experiment():
    OUT.mkdir(parents=True,exist_ok=True)
    images,labels=make_shapes();write_csvs(images,labels)
    x,y=read_csv(OUT/"shapes_train.csv")
    stats=arithmetic();runs={}
    for name,kind,scale,flip in [("cnn_raw","cnn",1.,False),("cnn_unit","cnn",255.,False),
                                 ("cnn_flip","cnn",255.,True),("dnn_unit","dnn",255.,False)]:
        model,result=fit(name,kind,x,y,scale,flip)
        runs[name]=result
        if name=="cnn_flip":
            torch.save({"state_dict":model.state_dict(),"scale":255.,"classes":SHAPES,
                        "epoch":result["best_epoch"]},OUT/"shapes_cnn.pth")
        (OUT/"training-progress.json").write_text(json.dumps(runs,indent=2),encoding="utf-8")
    pred=predict(OUT/"shapes_test.csv",OUT/"shapes_cnn.pth",OUT/"prediction.csv")
    figures(images,labels,stats,runs)
    result={"data":{"kind":"constructed seven geometric shapes","seed":2026,"total":140,
                    "train_count":126,"validation_count":14,"split":"original index % 10 == 0 for validation",
                    "label_counts_train":[18]*7,"label_counts_validation":[2]*7,
                    "test_csv":"unlabelled validation images to demonstrate the inference interface"},
            "config":{"torch":torch.__version__,"numpy":np.__version__,"device":"cpu","threads":2,
                      "model_seed":31415,"shuffle_seed":2718,"augmentation_seed":1618,
                      "epochs":32,"batch_size":42,"optimizer":"Adam","learning_rate":.001,
                      "curve_mode":"epoch-end eval with no_grad on original images",
                      "checkpoint_rule":"first strictly better validation accuracy"},
            "arithmetic":stats,"runs":runs,
            "inference":{"predictions":pred,"matches_selected_checkpoint":
                         pred==runs["cnn_flip"]["best_validation"]["predictions"],
                         "csv_first_lines":(OUT/"prediction.csv").read_text().splitlines()[:5]},
            "figures":[str(p.relative_to(ROOT)).replace("\\","/") for p in sorted(FIG.glob("*.png"))]}
    (OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"parameters":stats["parameters"],"arithmetic":{k:stats[k] for k in ["conv_4x4","pool","cross_entropy","ce_after_step","bn","dropout"]},
                      "runs":{k:{"best_epoch":v["best_epoch"],"best_accuracy":v["best_validation"]["accuracy"],
                                   "final_loss":v["history"][-1]["val_loss"],"elapsed_seconds":v["elapsed_seconds"]} for k,v in runs.items()},
                      "figures":result["figures"],"inference":result["inference"]},ensure_ascii=False),flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command")
    sub.add_parser("experiment")
    train=sub.add_parser("train");train.add_argument("csv");train.add_argument("checkpoint");train.add_argument("--epochs",type=int,default=32)
    infer=sub.add_parser("predict");infer.add_argument("csv");infer.add_argument("checkpoint");infer.add_argument("output")
    args=parser.parse_args()
    if args.command in (None,"experiment"):experiment()
    elif args.command=="train":
        x,y=read_csv(args.csv);model,result=fit("your_cnn","cnn",x,y,255.,True,args.epochs)
        torch.save({"state_dict":model.state_dict(),"scale":255.,"classes":["angry","disgust","fear","happy","sad","surprise","neutral"],
                    "epoch":result["best_epoch"]},args.checkpoint)
        Path(str(args.checkpoint)+".training.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    elif args.command=="predict":print(predict(args.csv,args.checkpoint,args.output))
if __name__=="__main__":main()
