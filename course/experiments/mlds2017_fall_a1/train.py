"""Train and evaluate; choose the checkpoint using mean dev edit distance."""
from pathlib import Path
import argparse,csv,json,time
import numpy as np
import torch
from torch import nn
from core import ROOT,IGNORE,read_maps,PhoneModel,make_loader,evaluate,seed_everything

def compact(result):
    return {k:v for k,v in result.items() if k not in {"rows","confusion39","phone_order39"}}

def train(args):
    torch.set_num_threads(args.threads); seed_everything(args.seed)
    data=Path(args.data); out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    metadata=json.loads((data/"data.json").read_text(encoding="utf-8"))
    with np.load(data/"features.npz",allow_pickle=False) as archive:
        arrays={key:archive[key] for key in archive.files}
    phones,reduction,char=read_maps()
    split={s:[r for r in metadata["records"] if r["split"]==s] for s in ["train","dev","test"]}
    normalization=metadata["normalization"][args.feature];mean=normalization["mean"];std=normalization["std"]
    loaders={s:make_loader(split[s],arrays,args.feature,mean,std,args.batch_size,s=="train",args.seed) for s in split}
    train_eval_loader=make_loader(split["train"],arrays,args.feature,mean,std,args.batch_size)
    config={"feature":args.feature,"feature_dim":len(mean),"architecture":args.architecture,
            "hidden":args.hidden,"classes":len(phones)}
    model=PhoneModel(config["feature_dim"],args.architecture,args.hidden,len(phones))
    optimizer=torch.optim.Adam(model.parameters(),lr=args.learning_rate)
    history=[]; best=(float("inf"),float("inf")); best_epoch=0
    initial=evaluate(model,loaders["dev"],phones,reduction,char,args.smoothing_window)
    history.append({"epoch":0,"train_cross_entropy":None,**{"dev_"+k:v for k,v in compact(initial).items()}})
    start=time.perf_counter()
    for epoch in range(1,args.epochs+1):
        model.train();loss_sum=0.;count=0
        for x,y,lengths,_ in loaders["train"]:
            optimizer.zero_grad()
            logits=model(x,lengths)
            loss=nn.functional.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=IGNORE)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.)
            optimizer.step()
            n=int((y!=IGNORE).sum());loss_sum+=float(loss.detach())*n;count+=n
        dev=evaluate(model,loaders["dev"],phones,reduction,char,args.smoothing_window)
        entry={"epoch":epoch,"train_cross_entropy":loss_sum/count,**{"dev_"+k:v for k,v in compact(dev).items()}}
        history.append(entry)
        score=(dev["mean_edit_distance"],dev["cross_entropy"])
        if score<best:
            best=score;best_epoch=epoch
            torch.save({"state_dict":model.state_dict(),"config":config,"normalization":normalization,
                        "phones":phones,"epoch":epoch,"smoothing_window":args.smoothing_window},out/"best.pt")
        (out/"history.json").write_text(json.dumps(history,ensure_ascii=False,indent=2),encoding="utf-8")
        if epoch==1 or epoch%5==0:
            print(json.dumps({"epoch":epoch,"train_ce":entry["train_cross_entropy"],
                              "dev_edit":dev["mean_edit_distance"],"dev_frame_acc39":dev["frame_accuracy39"],
                              "elapsed_seconds":time.perf_counter()-start}),flush=True)
    elapsed=time.perf_counter()-start
    checkpoint=torch.load(out/"best.pt",map_location="cpu",weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    results={}
    for name,loader in [("train",train_eval_loader),("dev",loaders["dev"]),("test",loaders["test"])]:
        result=evaluate(model,loader,phones,reduction,char,args.smoothing_window);results[name]=compact(result)
        (out/(name+".json")).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
        with (out/(name+"-predictions.csv")).open("w",newline="",encoding="utf-8") as f:
            w=csv.writer(f);w.writerow(["id","phone_sequence","reference","edit_distance"])
            for row in result["rows"]:w.writerow([row["id"],row["prediction_chars"],row["reference_chars"],row["distance"]])
    training={"config":config,"seed":args.seed,"epochs":args.epochs,"selected_epoch":best_epoch,
              "selection":"lowest dev mean edit distance after the configured decoder, then lowest dev cross entropy",
              "smoothing_window":args.smoothing_window,
              "optimizer":"Adam","learning_rate":args.learning_rate,"batch_size":args.batch_size,"gradient_clip":5.,
              "parameters":sum(p.numel() for p in model.parameters()),"threads":args.threads,
              "seconds":elapsed,"torch_version":torch.__version__,"results":results}
    (out/"training.json").write_text(json.dumps(training,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(training,ensure_ascii=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",default=str(ROOT/"data"))
    p.add_argument("--output",default=str(ROOT/"results/rnn-mfcc"))
    p.add_argument("--feature",choices=["mfcc","fbank"],default="mfcc")
    p.add_argument("--architecture",choices=["rnn","cnn-rnn"],default="rnn")
    p.add_argument("--smoothing-window",type=int,choices=[1,3,5,7,9],default=5)
    p.add_argument("--epochs",type=int,default=40);p.add_argument("--hidden",type=int,default=64)
    p.add_argument("--batch-size",type=int,default=8);p.add_argument("--learning-rate",type=float,default=.001)
    p.add_argument("--seed",type=int,default=20171005);p.add_argument("--threads",type=int,default=2)
    train(p.parse_args())
