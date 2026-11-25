from pathlib import Path
import argparse,csv,json,random,time
import numpy as np
import torch
from torch import nn
from core import ROOT,PAD,CaptionDataset,collate,S2VT,load_features,evaluate

def train(args):
    torch.set_num_threads(args.threads);random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    meta=json.loads(Path(args.metadata).read_text(encoding="utf-8"));out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    records=meta["records"];vocab=meta["vocabulary"];max_words=meta["max_words"]
    start_load=time.perf_counter();features=load_features(args.data_root,records)
    print(json.dumps({"loaded_videos":len(features),"feature_load_seconds":time.perf_counter()-start_load}),flush=True)
    split={s:[r for r in records if r["split"]==s] for s in ["train","dev","test"]}
    datasets={s:CaptionDataset(split[s],features,vocab,max_words,meta["caption_order"]) for s in split}
    generators={s:torch.Generator().manual_seed(args.seed) for s in split}
    loaders={s:torch.utils.data.DataLoader(datasets[s],batch_size=args.batch_size,shuffle=s=="train",
                collate_fn=collate,num_workers=0,generator=generators[s]) for s in split}
    config={"vocabulary_size":len(vocab),"hidden":args.hidden,"embedding":args.embedding,
            "attention":args.attention,"dropout":.1}
    model=S2VT(**config);optimizer=torch.optim.Adam(model.parameters(),lr=args.learning_rate)
    history=[];best=-1.;best_epoch=0;best_new=-1.;best_old=-1.;best_new_epoch=0;best_old_epoch=0;start=time.perf_counter()
    for epoch in range(1,args.epochs+1):
        model.train();datasets["train"].epoch=epoch-1
        loss_sum=0.;count=0;prob=1-(1-args.teacher_final)*(epoch-1)/max(1,args.epochs-1)
        for video,tokens,_ in loaders["train"]:
            optimizer.zero_grad()
            logits=model(video,tokens[:,:-1],teacher_probability=prob)
            targets=tokens[:,1:]
            loss=nn.functional.cross_entropy(logits.flatten(0,1),targets.flatten(),ignore_index=PAD)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
            n=int((targets!=PAD).sum());loss_sum+=float(loss.detach())*n;count+=n
        dev=evaluate(model,loaders["dev"],vocab,max_words)
        entry={"epoch":epoch,"train_token_ce":loss_sum/count,"teacher_probability":prob,
               "dev_bleu1_new":dev["bleu1_new"],"dev_bleu1_old":dev["bleu1_old"],
               "dev_mean_generated_words":dev["mean_generated_words"],"elapsed_seconds":time.perf_counter()-start}
        history.append(entry)
        payload={"state_dict":model.state_dict(),"config":config,"vocabulary":vocab,
                 "max_words":max_words,"epoch":epoch}
        if dev["bleu1_new"]>best_new:
            best_new=dev["bleu1_new"];best_new_epoch=epoch
            torch.save(payload,out/"best-new.pt")
        if dev["bleu1_old"]>best_old:
            best_old=dev["bleu1_old"];best_old_epoch=epoch
            torch.save(payload,out/"best-old.pt")
        selected_score=dev["bleu1_"+args.selection]
        if selected_score>best:
            best=selected_score;best_epoch=epoch
            torch.save(payload,out/"best.pt")
        (out/"history.json").write_text(json.dumps(history,indent=2),encoding="utf-8")
        if epoch==1 or epoch%5==0:print(json.dumps(entry),flush=True)
    elapsed=time.perf_counter()-start
    torch.save({"state_dict":model.state_dict(),"config":config,"vocabulary":vocab,"max_words":max_words,"epoch":args.epochs},out/"final.pt")
    checkpoint=torch.load(out/"best.pt",map_location="cpu",weights_only=True)
    model.load_state_dict(checkpoint["state_dict"]);results={}
    for s in ["train","dev","test"]:
        result=evaluate(model,loaders[s],vocab,max_words,store_attention=s=="test")
        results[s]={k:v for k,v in result.items() if k!="rows"}
        (out/(s+".json")).write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
        # Original homework format has no header; split only the first comma when reading.
        with (out/(s+"-captions.csv")).open("w",newline="",encoding="utf-8") as f:
            for row in result["rows"]:f.write(row["id"]+","+row["prediction"]+"\n")
    training={"config":config,"seed":args.seed,"epochs":args.epochs,"selected_epoch":best_epoch,
              "selection":"largest dev "+args.selection+" BLEU-1, first checkpoint on ties",
              "best_new_epoch":best_new_epoch,"best_old_epoch":best_old_epoch,
              "optimizer":"Adam","learning_rate":args.learning_rate,"batch_size":args.batch_size,
              "teacher_final":args.teacher_final,"gradient_clip":5.,"threads":args.threads,
              "parameters":sum(p.numel() for p in model.parameters()),"seconds":elapsed,
              "data_version":meta["source_version"],"split_summary":meta["split_summary"],
              "captions_exposed":sum(min(args.epochs,len(r["caption"])) for r in split["train"]),
              "max_caption_count":meta["max_training_captions_per_video"],
              "torch_version":torch.__version__,"results":results}
    (out/"training.json").write_text(json.dumps(training,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(training,ensure_ascii=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data-root",required=True)
    p.add_argument("--metadata",default=str(ROOT/"data/data.json"));p.add_argument("--output",default=str(ROOT/"results/s2vt"))
    p.add_argument("--attention",action="store_true");p.add_argument("--epochs",type=int,default=40)
    p.add_argument("--selection",choices=["new","old"],default="new")
    p.add_argument("--hidden",type=int,default=128);p.add_argument("--embedding",type=int,default=128)
    p.add_argument("--batch-size",type=int,default=16);p.add_argument("--learning-rate",type=float,default=.001)
    p.add_argument("--teacher-final",type=float,default=1.);p.add_argument("--seed",type=int,default=20171028)
    p.add_argument("--threads",type=int,default=2);train(p.parse_args())
