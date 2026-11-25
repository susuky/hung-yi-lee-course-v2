"""ADL x MLDS 2017 Fall A0: Fashion-MNIST follow-along.
Data: https://github.com/zalandoresearch/fashion-mnist (MIT).
The three models and experiment settings below are companion implementations.
"""
from pathlib import Path
import argparse, csv, gzip, json, struct, time, platform
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

LABELS = ["T-shirt/top","Trouser","Pullover","Dress","Coat","Sandal","Shirt","Sneaker","Bag","Ankle boot"]

def read_images(path):
    with gzip.open(path, "rb") as f:
        magic, count, rows, cols = struct.unpack(">IIII", f.read(16))
        pixels = np.frombuffer(f.read(), dtype=np.uint8).reshape(count, rows, cols).copy()
    return pixels, {"magic":magic, "count":count, "rows":rows, "columns":cols, "pixel_bytes":pixels.size}

def read_labels(path):
    with gzip.open(path, "rb") as f:
        magic, count = struct.unpack(">II", f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8).copy()
    return labels, {"magic":magic, "count":count, "label_bytes":labels.size}

def load_data(data_dir):
    data_dir=Path(data_dir)
    x, ix = read_images(data_dir / "train-images-idx3-ubyte.gz")
    y, iy = read_labels(data_dir / "train-labels-idx1-ubyte.gz")
    xt, itx = read_images(data_dir / "t10k-images-idx3-ubyte.gz")
    yt, ity = read_labels(data_dir / "t10k-labels-idx1-ubyte.gz")
    return x,y,xt,yt,{"training_images":ix,"training_labels":iy,"test_images":itx,"test_labels":ity}

def split_indices(labels, seed=20170914):
    rng=np.random.default_rng(seed); train=[]; dev=[]
    for label in range(10):
        ids=rng.permutation(np.flatnonzero(labels==label))
        dev.extend(ids[:500].tolist()); train.extend(ids[500:].tolist())
    return np.asarray(sorted(train)),np.asarray(sorted(dev))

def as_tensor(images):
    return torch.from_numpy(images.astype(np.float32)/255.0).unsqueeze(1)

def make_model(name):
    if name=="linear":
        return nn.Sequential(nn.Flatten(),nn.Linear(784,10))
    if name=="mlp":
        return nn.Sequential(nn.Flatten(),nn.Linear(784,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,10))
    if name=="cnn":
        return nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                             nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
                             nn.Flatten(),nn.Linear(32*7*7,64),nn.ReLU(),nn.Linear(64,10))
    raise ValueError(name)

@torch.no_grad()
def evaluate(model, x, y, batch_size=512):
    model.eval(); loss=0.;correct=0;preds=[];probs=[]
    for s in range(0,len(x),batch_size):
        logits=model(x[s:s+batch_size]); target=y[s:s+batch_size]
        loss+=nn.functional.cross_entropy(logits,target,reduction="sum").item()
        pred=logits.argmax(-1);correct+=int((pred==target).sum())
        preds.extend(pred.tolist());probs.extend(logits.softmax(-1).max(-1).values.tolist())
    return {"loss":loss/len(x),"correct":correct,"count":len(x),"accuracy":correct/len(x)},np.asarray(preds),np.asarray(probs)

def train_one(name, x, y, train_ids, dev_ids, out, epochs, batch_size, seed):
    torch.manual_seed(seed)
    model=make_model(name)
    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    generator=torch.Generator().manual_seed(seed)
    loader=DataLoader(TensorDataset(x[train_ids],y[train_ids]),batch_size=batch_size,shuffle=True,generator=generator)
    history=[];best=-1;best_epoch=0;t0=time.perf_counter()
    for epoch in range(1,epochs+1):
        model.train();total_loss=0.;correct=0;count=0
        for xb,yb in loader:
            optimizer.zero_grad()
            logits=model(xb);loss=nn.functional.cross_entropy(logits,yb);loss.backward();optimizer.step()
            total_loss+=float(loss.detach())*len(xb);correct+=int((logits.argmax(-1)==yb).sum());count+=len(xb)
        dev,_,_=evaluate(model,x[dev_ids],y[dev_ids])
        entry={"epoch":epoch,"train_loss":total_loss/count,"train_accuracy":correct/count,
               "dev_loss":dev["loss"],"dev_correct":dev["correct"],"dev_accuracy":dev["accuracy"]}
        history.append(entry)
        if dev["accuracy"]>best:
            best=dev["accuracy"];best_epoch=epoch
            torch.save({"variant":name,"state_dict":model.state_dict(),"epoch":epoch,"seed":seed},out/f"{name}-best.pt")
        print(json.dumps({"variant":name,**entry}),flush=True)
    checkpoint=torch.load(out/f"{name}-best.pt",weights_only=True)
    model.load_state_dict(checkpoint["state_dict"]);model.eval()
    record={"variant":name,"parameters":sum(p.numel() for p in model.parameters()),"epochs":epochs,
            "selected_epoch":best_epoch,"selected_dev_accuracy":best,"seconds":time.perf_counter()-t0,"history":history}
    (out/f"{name}-training.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
    return model,record

def write_predictions(ids, predictions, path):
    with Path(path).open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(["id","label"]);w.writerows(zip(ids,map(int,predictions)))

def infer(checkpoint, image_path, output_path, threads=2):
    torch.set_num_threads(threads)
    ckpt=torch.load(checkpoint,weights_only=True);model=make_model(ckpt["variant"]);model.load_state_dict(ckpt["state_dict"]);model.eval()
    images,_=read_images(image_path);x=as_tensor(images);pred=[]
    with torch.no_grad():
        for s in range(0,len(x),512):pred.extend(model(x[s:s+512]).argmax(-1).tolist())
    write_predictions(range(len(pred)),pred,output_path)
    return {"rows":len(pred),"first_rows":list(enumerate(pred[:10]))}

def figures(images,labels,test_images,test_labels,results,output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output=Path(output)
    fig,axes=plt.subplots(4,10,figsize=(15,6))
    for k in range(10):
        chosen=np.flatnonzero(labels==k)[:4]
        for r,i in enumerate(chosen):
            axes[r,k].imshow(images[i],cmap="gray",vmin=0,vmax=255);axes[r,k].axis("off")
            if r==0:axes[r,k].set_title(f"{k}: {LABELS[k]}",fontsize=9)
    fig.suptitle("Four training examples from each Fashion-MNIST class")
    fig.tight_layout();fig.savefig(output/"fashion-examples.png",dpi=130);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for r in results["models"]:
        h=r["training"]["history"];e=[x["epoch"] for x in h]
        axes[0].plot(e,[x["train_loss"] for x in h],label=r["variant"]+" train")
        axes[1].plot(e,[x["dev_accuracy"] for x in h],marker="o",ms=3,label=r["variant"])
    axes[0].set(xlabel="Epoch",ylabel="Mean cross-entropy");axes[1].set(xlabel="Epoch",ylabel="Accuracy on 5,000 development images")
    axes[1].axhline(.85,color="gray",linestyle="--",label="0.85 reference")
    for a in axes:a.legend();a.grid(alpha=.2)
    fig.tight_layout();fig.savefig(output/"learning-curves.png",dpi=150);plt.close(fig)
    best=next(r for r in results["models"] if r["variant"]==results["selected_variant"])
    cm=np.asarray(best["confusion_matrix"])
    fig,ax=plt.subplots(figsize=(9.8,8))
    im=ax.imshow(cm,cmap="Blues",vmin=0,vmax=1000)
    ax.set(xticks=range(10),yticks=range(10),xticklabels=LABELS,yticklabels=LABELS,
           xlabel="Predicted class",ylabel="True class",title=f'{best["variant"]}: {best["test"]["correct"]}/10,000 correct')
    plt.setp(ax.get_xticklabels(),rotation=40,ha="right")
    for i in range(10):
        for j in range(10):
            ax.text(j,i,str(cm[i,j]),ha="center",va="center",fontsize=8,color="white" if cm[i,j]>500 else "black")
    fig.colorbar(im,ax=ax,label="Images");fig.tight_layout();fig.savefig(output/"confusion.png",dpi=140);plt.close(fig)
    preds=np.asarray(best["predictions"]);errors=np.flatnonzero(preds!=test_labels)[:12]
    fig,axes=plt.subplots(3,4,figsize=(10.5,8))
    for ax,idx in zip(axes.flat,errors):
        ax.imshow(test_images[idx],cmap="gray",vmin=0,vmax=255);ax.axis("off")
        ax.set_title(f"id {idx}: true {LABELS[int(test_labels[idx])]}\npred {LABELS[int(preds[idx])]} ({best['confidence'][idx]:.2f})",fontsize=10)
    fig.suptitle("First twelve errors in test-file order")
    fig.tight_layout();fig.savefig(output/"prediction-errors.png",dpi=130);plt.close(fig)

def run(data_dir,output,epochs=12,batch_size=256,seed=20170914,threads=2):
    torch.set_num_threads(threads)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    images,labels,test_images,test_labels,headers=load_data(data_dir)
    train_ids,dev_ids=split_indices(labels,seed)
    x=as_tensor(images);y=torch.from_numpy(labels.astype(np.int64))
    xt=as_tensor(test_images);yt=torch.from_numpy(test_labels.astype(np.int64))
    np.savez(output/"split-indices.npz",training=train_ids,development=dev_ids)
    results={"source":"https://github.com/zalandoresearch/fashion-mnist","data_headers":headers,
             "split":{"training":len(train_ids),"development":len(dev_ids),"test":len(test_labels),"development_per_class":500},
             "settings":{"seed":seed,"epochs":epochs,"batch_size":batch_size,"optimizer":"Adam","learning_rate":.001,
                         "normalization":"uint8 / 255, no mean/std fit","threads":threads,"checkpoint_selection":"highest development accuracy; earliest epoch on ties"},
             "environment":{"python":platform.python_version(),"torch":torch.__version__,"numpy":np.__version__},"models":[]}
    trained=[]
    for name in ["linear","mlp","cnn"]:
        model,record=train_one(name,x,y,train_ids,dev_ids,output,epochs,batch_size,seed)
        trained.append((name,model,record))
    results["selected_variant"]=max(trained,key=lambda z:z[2]["selected_dev_accuracy"])[0]
    for name,model,record in trained:
        score,pred,conf=evaluate(model,xt,yt)
        cm=np.zeros((10,10),dtype=int);np.add.at(cm,(test_labels,pred),1)
        results["models"].append({"variant":name,"training":record,"test":score,"confusion_matrix":cm.tolist(),
                                  "predictions":pred.tolist(),"confidence":conf.tolist()})
        write_predictions(range(len(pred)),pred,output/f"{name}-submission.csv")
        print(json.dumps({"variant":name,"test":score}),flush=True)
    first=images[0]
    results["byte_examples"]={"first_training_label":int(labels[0]),"first_training_pixels":first.reshape(-1)[:32].tolist(),
                              "row_14":first[14].tolist(),"normalized_row_14":(first[14]/255).tolist(),
                              "labels_train_counts":np.bincount(labels,minlength=10).tolist(),
                              "labels_test_counts":np.bincount(test_labels,minlength=10).tolist()}
    # Cross-entropy example: equivalent log-softmax and a hand-checkable target probability.
    logits=torch.tensor([[2.,1.,0.]],dtype=torch.float64)
    results["loss_example"]={"logits":logits.tolist()[0],"probabilities":logits.softmax(-1).tolist()[0],
                            "target":0,"cross_entropy":nn.functional.cross_entropy(logits,torch.tensor([0])).item(),
                            "gradient":(logits.softmax(-1)-torch.tensor([[1.,0.,0.]])).tolist()[0]}
    (output/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
    figures(images,labels,test_images,test_labels,results,output)
    summary={"selected_variant":results["selected_variant"],"models":[{"variant":x["variant"],"parameters":x["training"]["parameters"],
              "selected_epoch":x["training"]["selected_epoch"],"dev_accuracy":x["training"]["selected_dev_accuracy"],"test":x["test"]} for x in results["models"]]}
    (output/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary),flush=True)
    return results

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    train=sub.add_parser("train");train.add_argument("--data",type=Path,required=True);train.add_argument("--output",type=Path,default=Path("results"))
    train.add_argument("--epochs",type=int,default=12);train.add_argument("--batch-size",type=int,default=256);train.add_argument("--seed",type=int,default=20170914);train.add_argument("--threads",type=int,default=2)
    pred=sub.add_parser("predict");pred.add_argument("--checkpoint",type=Path,required=True);pred.add_argument("--images",type=Path,required=True);pred.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.mode=="train":run(a.data,a.output,a.epochs,a.batch_size,a.seed,a.threads)
    else:print(json.dumps(infer(a.checkpoint,a.images,a.output)),flush=True)

if __name__=="__main__":main()
