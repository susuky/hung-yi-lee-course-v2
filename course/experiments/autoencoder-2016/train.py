from __future__ import annotations
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key] = "2"
import copy, gzip, json, pathlib, struct, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/autoencoder-2016"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 20261114
torch.set_num_threads(2)
torch.set_num_interop_threads(2)
torch.use_deterministic_algorithms(True)
CONFIG = {
    "seed": SEED, "train_size": 12000, "dev_size": 2000, "test_size": 2000,
    "epochs": 30, "batch_size": 256, "learning_rate": 0.001,
    "architecture": [784, 128, 64, "code", 64, 128, 784],
    "hidden_activation": "ReLU", "code_activation": "linear",
    "output_activation": "sigmoid", "reconstruction_loss": "mean squared pixel error",
    "mask_probability": 0.30, "code_l2_lambda": 0.001,
    "retrieval_reference_size": 2000, "retrieval_query_size": 500,
    "checkpoint_rule": "smallest dev reconstruction MSE on the model's training input condition",
    "threads": 2,
    "source_images": "sources/data/mnist",
    "note": "Labels are used after fitting for plotting and nearest-neighbor evaluation. Train/dev are disjoint subsets of official training data; test comes from the official test split."
}

def read_idx(name: str):
    with gzip.open(ROOT / "sources/data/mnist" / name, "rb") as handle:
        magic = struct.unpack(">I", handle.read(4))[0]
        if magic == 2051:
            n, h, w = struct.unpack(">III", handle.read(12))
            return np.frombuffer(handle.read(), dtype=np.uint8).reshape(n, h*w).copy()
        if magic == 2049:
            n = struct.unpack(">I", handle.read(4))[0]
            return np.frombuffer(handle.read(), dtype=np.uint8).reshape(n).copy()
        raise ValueError(magic)

def load_data():
    tr_x = read_idx("train-images-idx3-ubyte.gz")
    tr_y = read_idx("train-labels-idx1-ubyte.gz")
    te_x = read_idx("t10k-images-idx3-ubyte.gz")
    te_y = read_idx("t10k-labels-idx1-ubyte.gz")
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(tr_x))
    train_ids, dev_ids = order[:12000], order[12000:14000]
    test_ids = rng.permutation(len(te_x))[:2000]
    raw = {"train_x":tr_x[train_ids], "train_y":tr_y[train_ids],
           "dev_x":tr_x[dev_ids], "dev_y":tr_y[dev_ids],
           "test_x":te_x[test_ids], "test_y":te_y[test_ids],
           "train_ids":train_ids, "dev_ids":dev_ids, "test_ids":test_ids}
    np.savez_compressed(OUT / "data.npz", **raw)
    return {k: torch.from_numpy(v.astype(np.float32)/255) if k.endswith("_x") else v
            for k,v in raw.items()}

def corruptions(x, seed):
    generator = torch.Generator().manual_seed(seed)
    uniforms = torch.rand(x.shape, generator=generator)
    gaussian = torch.randn(x.shape, generator=generator)
    return {"clean":x, "mask30":x*(uniforms >= .30), "mask60":x*(uniforms >= .60),
            "gauss30":torch.clamp(x+.30*gaussian, 0, 1)}

class Autoencoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(784,128),nn.ReLU(),
                                     nn.Linear(128,64),nn.ReLU(),nn.Linear(64,dim))
        self.decoder = nn.Sequential(nn.Linear(dim,64),nn.ReLU(),
                                     nn.Linear(64,128),nn.ReLU(),nn.Linear(128,784),nn.Sigmoid())
    def forward(self,x):
        z = self.encoder(x)
        return self.decoder(z), z

@torch.no_grad()
def infer(model, x):
    model.eval()
    recons, codes = [], []
    for batch in x.split(512):
        y,z = model(batch)
        recons.append(y); codes.append(z)
    return torch.cat(recons), torch.cat(codes)

def train_model(name, dim, denoise, code_lambda, data, dev_conditions):
    torch.manual_seed(SEED + dim)
    model = Autoencoder(dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"])
    shuffle = torch.Generator().manual_seed(SEED + 101)
    noise = torch.Generator().manual_seed(SEED + 202)
    dev_input = dev_conditions["mask30" if denoise else "clean"]
    started = time.perf_counter()
    y0,z0 = infer(model,dev_input)
    history = [{"epoch":0,"train_mse":None,"train_code_l2":None,
                "dev_mse":float(F.mse_loss(y0,data["dev_x"])),
                "dev_code_l2":float(z0.square().mean())}]
    best = float("inf"); best_state = None; best_epoch = None
    for epoch in range(1,CONFIG["epochs"]+1):
        model.train(); count=0; mse_total=0.; code_total=0.
        order = torch.randperm(len(data["train_x"]),generator=shuffle)
        for ids in order.split(CONFIG["batch_size"]):
            clean = data["train_x"][ids]
            inp = clean * (torch.rand(clean.shape,generator=noise) >= .30) if denoise else clean
            prediction,z = model(inp)
            mse = F.mse_loss(prediction,clean)
            code_l2 = z.square().mean()
            loss = mse + code_lambda*code_l2
            optimizer.zero_grad(set_to_none=True)
            loss.backward(); optimizer.step()
            n=len(ids);count+=n;mse_total+=float(mse.detach())*n;code_total+=float(code_l2.detach())*n
        pred,code = infer(model,dev_input)
        dev_mse = float(F.mse_loss(pred,data["dev_x"]))
        history.append({"epoch":epoch,"train_mse":mse_total/count,
                        "train_code_l2":code_total/count,"dev_mse":dev_mse,
                        "dev_code_l2":float(code.square().mean())})
        if dev_mse < best:
            best = dev_mse;best_epoch=epoch;best_state=copy.deepcopy(model.state_dict())
        if epoch == 1 or epoch % 5 == 0:
            print(json.dumps({"model":name,"epoch":epoch,"train_mse":mse_total/count,
                              "dev_mse":dev_mse,"seconds":time.perf_counter()-started}),flush=True)
    model.load_state_dict(best_state);model.eval()
    torch.save({"state_dict":best_state,"dim":dim,"name":name,"denoise":denoise,
                "code_lambda":code_lambda,"best_epoch":best_epoch},OUT/(name+".pt"))
    np.savez_compressed(OUT/(name+"-weights.npz"), **{k:v.numpy() for k,v in best_state.items()})
    report = {"name":name,"code_dim":dim,"denoise":denoise,"code_l2_lambda":code_lambda,
              "best_epoch":best_epoch,"best_dev_mse":best,"history":history,
              "parameters":sum(v.numel() for v in model.parameters()),
              "seconds":time.perf_counter()-started}
    (OUT/(name+"-training.json")).write_text(json.dumps(report,indent=2),encoding="utf-8")
    return model, report

def mse_report(pred, target):
    errors = (pred-target).square().mean(1).numpy()
    return {"mse":float(errors.mean(dtype=np.float64)),
            "rmse":float(np.sqrt(errors.mean(dtype=np.float64))),
            "median_image_mse":float(np.median(errors)),
            "image_mse_q10":float(np.quantile(errors,.10)),
            "image_mse_q90":float(np.quantile(errors,.90))}, errors

def neighbors(reference, query, reference_labels, query_labels):
    ref = reference.numpy().astype(np.float64)
    qry = query.numpy().astype(np.float64)
    squared = (qry*qry).sum(1)[:,None]+(ref*ref).sum(1)[None,:]-2*qry@ref.T
    order = np.argsort(squared,axis=1,kind="stable")[:,:5]
    hits = reference_labels[order]==query_labels[:,None]
    return {"p_at_1":float(hits[:,0].mean()),"p_at_5":float(hits.mean()),
            "same_digit_top1_count":int(hits[:,0].sum()),"queries":len(qry)}, order

def run():
    start=time.perf_counter()
    (OUT/"config.json").write_text(json.dumps(CONFIG,indent=2),encoding="utf-8")
    data=load_data()
    dev_conditions=corruptions(data["dev_x"],SEED+303)
    test_conditions=corruptions(data["test_x"],SEED+404)
    arrays={k:v for k,v in data.items() if k.endswith("_ids")}
    arrays.update({f"test_input_{k}":v.numpy() for k,v in test_conditions.items() if k!="clean"})
    reference=data["train_x"][:CONFIG["retrieval_reference_size"]]
    ref_y=data["train_y"][:len(reference)]
    query_y=data["test_y"][:CONFIG["retrieval_query_size"]]
    mean=data["train_x"].double().mean(0)
    centered=data["train_x"].double()-mean
    covariance=centered.T@centered/len(centered)
    eigenvalues,eigenvectors=torch.linalg.eigh(covariance)
    eigenvalues=eigenvalues.flip(0);components=eigenvectors.flip(1)[:,:30]
    arrays.update({"pca_mean":mean.numpy(),"pca_components":components.numpy(),
                   "pca_eigenvalues":eigenvalues.numpy()})
    report={"config":CONFIG,"data_shapes":{k:list(v.shape) for k,v in data.items()},
            "models":{},"baselines":{},"retrieval":{}}
    for name,input_x in test_conditions.items():
        m,e=mse_report(input_x,data["test_x"])
        report["baselines"]["input_"+name]=m;arrays["mse_input_"+name]=e
    constant=mean.float().expand_as(data["test_x"])
    m,e=mse_report(constant,data["test_x"])
    report["baselines"]["mean_image"]=m;arrays["mse_mean_image"]=e
    for dim in (2,30):
        name=f"pca{dim}";W=components[:,:dim]
        ref_z=(reference.double()-mean)@W
        model_report={"code_dim":dim,"retained_variance":float(eigenvalues[:dim].sum()/eigenvalues.sum()),"conditions":{}}
        for condition,inp in test_conditions.items():
            z=(inp.double()-mean)@W
            recon=z@W.T+mean
            metric,err=mse_report(recon,data["test_x"].double())
            model_report["conditions"][condition]=metric
            arrays[f"{name}_{condition}_mse"]=err
            arrays[f"{name}_{condition}_code"]=z.numpy()
            arrays[f"{name}_{condition}_preview"]=recon[:64].numpy()
            if condition in ("clean","mask30"):
                score,idx=neighbors(ref_z,z[:len(query_y)],ref_y,query_y)
                report["retrieval"][name+"_"+condition]=score
                arrays[f"{name}_{condition}_neighbors"]=idx
        arrays[name+"_reference_code"]=ref_z.numpy()
        report["models"][name]=model_report
    for condition in ("clean","mask30"):
        score,idx=neighbors(reference,test_conditions[condition][:len(query_y)],ref_y,query_y)
        report["retrieval"]["pixel_"+condition]=score;arrays["pixel_"+condition+"_neighbors"]=idx
    specs=[("ae2",2,False,0.),("ae30",30,False,0.),("dae30",30,True,0.),("ae2_l2",2,False,.001)]
    models={}
    for name,dim,denoise,code_lambda in specs:
        model,model_report=train_model(name,dim,denoise,code_lambda,data,dev_conditions)
        models[name]=model
        _,ref_z=infer(model,reference)
        arrays[name+"_reference_code"]=ref_z.numpy()
        model_report["conditions"]={}
        for condition,inp in test_conditions.items():
            recon,z=infer(model,inp)
            metric,err=mse_report(recon,data["test_x"])
            metric["code_mean_l2"]=float(z.square().mean())
            model_report["conditions"][condition]=metric
            arrays[f"{name}_{condition}_mse"]=err
            arrays[f"{name}_{condition}_code"]=z.numpy()
            arrays[f"{name}_{condition}_preview"]=recon[:64].numpy()
            if condition in ("clean","mask30"):
                score,idx=neighbors(ref_z,z[:len(query_y)],ref_y,query_y)
                report["retrieval"][name+"_"+condition]=score
                arrays[f"{name}_{condition}_neighbors"]=idx
        report["models"][name]=model_report
        (OUT/"results-partial.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    # A change of code coordinates with exactly compensated decoder weights.
    base=models["ae2_l2"];scaled=copy.deepcopy(base)
    with torch.no_grad():
        scaled.encoder[4].weight.mul_(.1);scaled.encoder[4].bias.mul_(.1)
        scaled.decoder[0].weight.mul_(10)
        y,z=infer(base,data["test_x"]);ys,zs=infer(scaled,data["test_x"])
    report["code_scaling"]={"factor":.1,"max_reconstruction_difference":float((y-ys).abs().max()),
                            "mean_code_square_before":float(z.square().mean()),
                            "mean_code_square_after":float(zs.square().mean()),
                            "encoder_last_weight_norm_before":float(base.encoder[4].weight.norm().detach()),
                            "encoder_last_weight_norm_after":float(scaled.encoder[4].weight.norm().detach()),
                            "decoder_first_weight_norm_before":float(base.decoder[0].weight.norm().detach()),
                            "decoder_first_weight_norm_after":float(scaled.decoder[0].weight.norm().detach())}
    # Decode regular grids spanning the central 98% of training codes.
    for name in ("ae2","ae2_l2"):
        model=models[name];_,train_z=infer(model,data["train_x"])
        low=torch.quantile(train_z,.01,dim=0);high=torch.quantile(train_z,.99,dim=0)
        xs=torch.linspace(float(low[0]),float(high[0]),13)
        ys=torch.linspace(float(high[1]),float(low[1]),13)
        grid=torch.cartesian_prod(ys,xs)[:,[1,0]]
        with torch.no_grad(): pictures=model.decoder(grid)
        train_np=train_z.numpy().astype(np.float64);grid_np=grid.numpy().astype(np.float64)
        sq=(grid_np*grid_np).sum(1)[:,None]+(train_np*train_np).sum(1)[None,:]-2*grid_np@train_np.T
        nearest=np.sqrt(np.maximum(sq.min(1),0))
        arrays[name+"_train_code"]=train_z.numpy()
        arrays[name+"_grid_code"]=grid.numpy();arrays[name+"_grid_images"]=pictures.numpy()
        arrays[name+"_grid_nearest_train_distance"]=nearest
        report["models"][name]["grid"]={"low_q01":low.tolist(),"high_q99":high.tolist(),
                                        "side":13,"nearest_train_distance_max":float(nearest.max())}
    # Keep all indices and measured values for the notebook and independent review.
    np.savez_compressed(OUT/"arrays.npz",**arrays)
    report["seconds"]=time.perf_counter()-start
    (OUT/"results.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print("FINISHED "+json.dumps({"seconds":report["seconds"],"models":list(report["models"]),
                                 "clean_mse":{k:v["conditions"]["clean"]["mse"]for k,v in report["models"].items()},
                                 "mask30_mse":{k:v["conditions"]["mask30"]["mse"]for k,v in report["models"].items()},
                                 "retrieval":report["retrieval"],"code_scaling":report["code_scaling"]}),flush=True)
    return report
if __name__=="__main__":
    run()
