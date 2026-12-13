"""2020 HW12: original network, three controlled training arms and report figures.
Run from the project root: python experiments/ml2020_hw12.py
"""
from pathlib import Path
from copy import deepcopy
import argparse, ast, csv, json, math, random, time
import numpy as np
from PIL import Image
import cv2
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/ml2020-hw12"
FIG = ROOT / "assets/experiments/ml2020-hw12"
MANIFEST = ROOT / "sources/data/ml2023-hw11/manifest.json"
ORIGINAL = ROOT / "sources/notebooks/ml2020-hw12-transfer.ipynb"

def load_original_classes():
    nb=json.loads(ORIGINAL.read_text(encoding="utf-8"))
    tree=ast.parse("".join(nb["cells"][11]["source"]))
    body=[n for n in tree.body if isinstance(n,ast.ClassDef)]
    ns={"nn":nn}
    exec(compile(ast.Module(body=body,type_ignores=[]),str(ORIGINAL)+":cell11","exec"),ns)
    return ns["FeatureExtractor"],ns["LabelPredictor"],ns["DomainClassifier"]
OriginalF, C, D = load_original_classes()

class FeatureExtractor(OriginalF):
    def forward(self,x):
        return self.conv(x).flatten(1)

def models(states=None):
    ms=[FeatureExtractor(),C(),D()]
    if states is not None:
        for m,s in zip(ms,states): m.load_state_dict(s)
    return ms

def read_image(row):
    with Image.open(ROOT/row["path"]) as im:
        im=im.convert("L")
        if row["domain"]=="source":
            arr=cv2.Canny(np.asarray(im),170,300)
        else:
            arr=np.asarray(im.resize((32,32),Image.Resampling.BILINEAR))
        return torch.from_numpy(arr.copy()).float().unsqueeze(0)/255

def load_data():
    m=json.loads(MANIFEST.read_text(encoding="utf-8"))
    groups=[[r for r in m["rows"] if r["domain"]=="source" and r["split"]==split] for split in ("train","valid")]
    groups.append(sorted([r for r in m["rows"] if r["domain"]=="target"],key=lambda r:r["id"]))
    xs=[torch.stack([read_image(r) for r in rows]) for rows in groups]
    ys=[torch.tensor([r["label"] for r in rows]) for rows in groups[:2]]
    return groups,xs,ys

def optimizers(ms):
    return [torch.optim.Adam(m.parameters(),lr=.001) for m in ms]

def step(ms,opts,xs,ys,xt,arm):
    feat,cl,dom=ms
    for m in ms:m.train()
    for o in opts:o.zero_grad(set_to_none=True)
    if arm=="source_only":
        z=cl(feat(xs));ce=F.cross_entropy(z,ys)
        ce.backward();opts[0].step();opts[1].step()
        return {"ce":float(ce.detach()),"hits":int((z.argmax(1)==ys).sum()),"n":len(ys)}
    h=feat(torch.cat([xs,xt]))
    labels=torch.zeros(len(h),1);labels[:len(xs)]=1
    before=F.binary_cross_entropy_with_logits(dom(h.detach()),labels)
    before.backward();opts[2].step();opts[2].zero_grad(set_to_none=True)
    for p in dom.parameters():p.requires_grad_(False)
    z=cl(h[:len(xs)]);ce=F.cross_entropy(z,ys)
    after=F.binary_cross_entropy_with_logits(dom(h),labels)
    lamb=0.0 if arm=="mixed_lambda_0" else .1
    obj=ce-lamb*after
    obj.backward();opts[0].step();opts[1].step()
    for p in dom.parameters():p.requires_grad_(True)
    return {"ce":float(ce.detach()),"domain_before":float(before.detach()),
            "domain_after":float(after.detach()),"objective":float(obj.detach()),
            "hits":int((z.argmax(1)==ys).sum()),"n":len(ys)}

@torch.no_grad()
def features(ms,x):
    for m in ms:m.eval()
    return torch.cat([ms[0](part) for part in x.split(64)])

@torch.no_grad()
def scores(ms,x,y=None):
    h=features(ms,x);z=ms[1](h);p=z.softmax(1)
    result={"n":len(x),"entropy":float(-(p*p.clamp_min(1e-12).log()).sum(1).mean()),
            "predicted_counts":torch.bincount(z.argmax(1),minlength=10).tolist()}
    if y is not None:
        result.update(accuracy=float((z.argmax(1)==y).float().mean()),ce=float(F.cross_entropy(z,y)))
    return result

def trace_original(ms,xs,ys,xt):
    feat,cl,dom=ms;opts=optimizers(ms)
    for m in ms:m.train()
    h=feat(torch.cat([xs,xt]));labels=torch.zeros(len(h),1);labels[:len(xs)]=1
    before=F.binary_cross_entropy_with_logits(dom(h.detach()),labels);before.backward()
    phase1={"F_has_gradient":any(p.grad is not None for p in feat.parameters()),
            "D_has_gradient":any(p.grad is not None for p in dom.parameters())}
    opts[2].step()
    after=F.binary_cross_entropy_with_logits(dom(h),labels)
    ce=F.cross_entropy(cl(h[:len(xs)]),ys);obj=ce-.1*after;obj.backward()
    phase2={"F_gradient_norm":math.sqrt(sum(float(p.grad.square().sum()) for p in feat.parameters() if p.grad is not None)),
            "D_bn_calls":[int(m.num_batches_tracked) for m in dom.modules() if isinstance(m,nn.BatchNorm1d)],
            "F_bn_calls":[int(m.num_batches_tracked) for m in feat.modules() if isinstance(m,nn.BatchNorm2d)]}
    return {"phase1":phase1,"phase2":phase2,"ce":float(ce.detach()),"domain_before":float(before.detach()),
            "domain_after":float(after.detach()),"objective":float(obj.detach())}

def make_report(ms,xs,xt,ys,arm):
    hs=features(ms,xs).numpy();ht=features(ms,xt).numpy();h=np.concatenate([hs,ht])
    domains=np.r_[np.ones(len(hs),dtype=int),np.zeros(len(ht),dtype=int)]
    candidates=NearestNeighbors(n_neighbors=11).fit(h).kneighbors(h,return_distance=False)
    neighbors=np.array([row[row!=i][:10] for i,row in enumerate(candidates)])
    cross=float((domains[neighbors]!=domains[:,None]).mean())
    xy=TSNE(n_components=2,perplexity=30,random_state=2020,init="pca",learning_rate="auto",max_iter=1000).fit_transform(h)
    np.savez_compressed(OUT/f"{arm}-features.npz",features=h,xy=xy,domain=domains,source_labels=ys.numpy())
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    axes[0].scatter(*xy[:len(hs)].T,s=12,c="#b52b47",alpha=.7,label="Source photo")
    axes[0].scatter(*xy[len(hs):].T,s=12,c="#1767aa",alpha=.7,label="Target sketch")
    axes[1].scatter(*xy[len(hs):].T,s=10,c="#b5b5b5",alpha=.4,marker="x",label="Target: label unknown")
    sc=axes[1].scatter(*xy[:len(hs)].T,s=15,c=ys.numpy(),cmap="tab10",vmin=-.5,vmax=9.5)
    cb=fig.colorbar(sc,ax=axes[1],ticks=range(10));cb.set_label("Source class")
    for ax in axes:ax.set(xlabel="t-SNE 1",ylabel="t-SNE 2");ax.grid(alpha=.15)
    axes[0].legend(fontsize=9);axes[1].legend(fontsize=8)
    axes[0].set_title("Domain colours");axes[1].set_title("Same coordinates, source class colours")
    fig.suptitle(f"{arm} | 500 source + 500 target | 512D cross-domain 10-NN: {cross:.2%}")
    fig.tight_layout();fig.savefig(FIG/f"{arm}-report.png",dpi=140);plt.close(fig)
    return {"cross_domain_10nn":cross,"tsne_seed":2020,"perplexity":30,"n_source":len(hs),"n_target":len(ht),
            "feature_path":f"experiments/output/ml2020-hw12/{arm}-features.npz"}

def predict_directory(checkpoint,data_directory,csv_path,batch_size=128):
    pack=torch.load(checkpoint,map_location="cpu",weights_only=True);ms=models()
    ms[0].load_state_dict(pack["F"]);ms[1].load_state_dict(pack["C"])
    directory=Path(data_directory)/"test_data"/"0"
    paths=sorted(directory.glob("*.bmp"),key=lambda p:int(p.stem))
    if not paths: raise ValueError(f"No BMP images in {directory}")
    rows=[]
    for start in range(0,len(paths),batch_size):
        part=paths[start:start+batch_size];xx=[]
        for p in part:
            with Image.open(p) as im:
                a=np.asarray(im.convert("L").resize((32,32),Image.Resampling.BILINEAR)).copy()
                xx.append(torch.from_numpy(a).float().unsqueeze(0)/255)
        with torch.no_grad():pred=ms[1](features(ms,torch.stack(xx))).argmax(1).tolist()
        rows.extend(zip([int(p.stem) for p in part],pred))
    Path(csv_path).parent.mkdir(parents=True,exist_ok=True)
    with open(csv_path,"w",encoding="utf-8",newline="") as out:
        w=csv.writer(out);w.writerow(["id","label"]);w.writerows(rows)
    return {"rows":len(rows),"first":rows[:3],"last":rows[-3:]}

def main():
    began=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);torch.manual_seed(2020);np.random.seed(2020);random.seed(2020)
    rows,xx,yy=load_data();sx,vx,tx=xx;sy,vy=yy
    base=models();initial=[deepcopy(m.state_dict()) for m in base]
    result={"seed":2020,"epochs":12,"learning_rate":.001,"device":"cpu","threads":4,
            "torch":torch.__version__,"data_manifest":MANIFEST.relative_to(ROOT).as_posix(),
            "data":{"source_train":len(sx),"source_valid":len(vx),"target_unlabeled":len(tx),"augmentation":False},
            "parameters":dict(zip(["F","C","D"],[sum(p.numel() for p in m.parameters()) for m in base])),
            "original_trace":trace_original(models(initial),sx[:8],sy[:8],tx[:32]),"arms":{}}
    generator=torch.Generator().manual_seed(2020)
    plans=[(torch.randperm(len(sx),generator=generator),torch.randperm(len(tx),generator=generator)) for _ in range(12)]
    for arm in ["source_only","mixed_lambda_0","dann_lambda_0.1"]:
        ms=models(initial);opts=optimizers(ms);history=[]
        for epoch,(sp,tp) in enumerate(plans,1):
            logs=[step(ms,opts,sx[sp[i:i+32]],sy[sp[i:i+32]],tx[tp[i:i+32]],arm) for i in range(0,len(sx),32)]
            r={"epoch":epoch,"source_train":scores(ms,sx,sy),"source_valid":scores(ms,vx,vy),
               "target":scores(ms,tx),"batch_logs":logs}
            history.append(r)
            print(json.dumps({"arm":arm,"epoch":epoch,"valid_accuracy":r["source_valid"]["accuracy"]}),flush=True)
        checkpoint={"F":ms[0].state_dict(),"C":ms[1].state_dict(),"D":ms[2].state_dict(),
                    "optimizers":[o.state_dict() for o in opts],"completed_epochs":12,"arm":arm,
                    "torch_rng_state":torch.get_rng_state()}
        torch.save(checkpoint,OUT/f"{arm}.pt")
        report=make_report(ms,sx,tx,sy,arm)
        result["arms"][arm]={"history":history,"report":report}
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for arm,r in result["arms"].items():
        axes[0].plot(range(1,13),[x["source_valid"]["accuracy"] for x in r["history"]],marker="o",label=arm)
        axes[1].plot(range(1,13),[x["target"]["entropy"] for x in r["history"]],marker="o",label=arm)
    axes[0].set(title="100 held-out source photos",ylabel="Classification accuracy",xlabel="Completed epochs",ylim=(0,1))
    axes[1].set(title="500 unlabeled target sketches",ylabel="Prediction entropy (nats)",xlabel="Completed epochs")
    for ax in axes:ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(FIG/"training-curves.png",dpi=150);plt.close(fig)
    result["prediction"]=predict_directory(OUT/"dann_lambda_0.1.pt",ROOT/"sources/data/ml2023-hw11/real_or_drawing",OUT/"predictions.csv",batch_size=7)
    result["elapsed_seconds"]=time.perf_counter()-began
    (OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"completed":True,"seconds":result["elapsed_seconds"],"prediction":result["prediction"]}),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--predict",nargs=3,metavar=("CHECKPOINT","DATA_DIRECTORY","CSV"))
    args=parser.parse_args()
    if args.predict:
        torch.set_num_threads(4);print(json.dumps(predict_directory(*args.predict)))
    else:main()
