"""DLHLP 2020 HW1: execute the archived ASR/RNNLM on real assignment audio.
The source repository remains unchanged. Commands select a concrete stage.
"""
from pathlib import Path
import argparse, copy, csv, json, math, sys, time, wave
import numpy as np
import torch
import torch.nn.functional as F
import yaml
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "sources/code/dlhlp2020-end-to-end-asr-pytorch"
sys.path.insert(0, str(SOURCE))
from src.asr import ASR
from src.audio import create_transform
from src.text import CharacterTextEncoder
from src.lm import RNNLM
from asr_hw1_beam_2020 import BeamDecoder
import editdistance
DATA = ROOT / "sources/data/dlhlp2020-hw1/DLHLP"
OUT = ROOT / "experiments/output/asr-hw1-2020"
FIG = ROOT / "assets/diagrams/asr-hw1-2020"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(4)
CONFIG = dict(seed=2020, train_count=96, dev_count=24, test_count=8, batch_size=8,
              steps=800, learning_rate=0.003, gradient_clip=5.0, teacher_forcing=1.0,
              lm_steps=600, lm_batch_size=32, lm_weight=0.3, beam_sizes=[2,5,10,20,50],
              beam_sweep_count=8, max_len_ratio=0.3, device="cpu")
AUDIO = dict(feat_type="fbank",feat_dim=40,frame_length=25,frame_shift=10,
             dither=0,apply_cmvn=True,delta_order=2,delta_window_size=2)
ARCH = dict(init_adadelta=False,emb_drop=0.0,
    encoder=dict(prenet="",module="LSTM",bidirection=True,dim=[64],dropout=[0.0],
                 layer_norm=[False],proj=[True],sample_rate=[2],sample_style="drop"),
    attention=dict(mode="loc",dim=64,num_head=1,v_proj=False,temperature=0.5,
                   loc_kernel_size=10,loc_kernel_num=4),
    decoder=dict(module="LSTM",dim=64,layer=1,dropout=0.0))
LM_ARCH = dict(emb_tying=False,emb_dim=64,module="LSTM",dim=64,n_layers=1,dropout=0.0)

def save_json(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")

def texts(split):
    return dict(line.split(" ",1) for line in (DATA/split/"bopomo.trans.txt").read_text(encoding="utf-8").splitlines() if line.strip())

def prepare():
    train_text=texts("train"); dev_text=texts("dev"); test_text=texts("test")
    supplied=(DATA/"text-data.txt").read_text(encoding="utf-8").splitlines()
    vocab=sorted(set("".join(train_text.values())))
    tokenizer=CharacterTextEncoder(vocab)
    (OUT/"vocab.txt").write_text("\n".join(vocab)+"\n",encoding="utf-8")
    transform,featdim=create_transform(copy.deepcopy(AUDIO))
    full={}; rows={}
    for split,td,count in [("train",train_text,CONFIG["train_count"]),("dev",dev_text,CONFIG["dev_count"]),("test",test_text,CONFIG["test_count"])]:
        paths=sorted((DATA/split).glob("*.wav"))
        durations=[]
        for p in paths:
            with wave.open(str(p),"rb") as w:durations.append(w.getnframes()/w.getframerate())
        full[split]=dict(recordings=len(paths),seconds=sum(durations),min_seconds=min(durations),max_seconds=max(durations))
        chosen=np.linspace(0,len(paths)-1,count,dtype=int)
        rows[split]=[]
        for i in chosen:
            p=paths[i]; feat=transform(str(p))
            token=torch.tensor(tokenizer.encode(td[p.stem]),dtype=torch.long)
            adjacent=int((token[1:]==token[:-1]).sum())
            rows[split].append(dict(id=p.stem,path=p.relative_to(ROOT).as_posix(),
                 text=td[p.stem],features=feat,tokens=token,duration=durations[i],
                 feature_frames=len(feat),encoder_frames=len(feat)//2,
                 ctc_min_frames=len(token)+adjacent))
        print("prepared",split,len(rows[split]),sum(r["feature_frames"] for r in rows[split]),flush=True)
    lm_train=[torch.tensor(tokenizer.encode(t),dtype=torch.long) for t in train_text.values()]
    lm_dev=[torch.tensor(tokenizer.encode(t),dtype=torch.long) for t in dev_text.values()]
    bundle=dict(rows=rows,vocab=vocab,lm_train=lm_train,lm_dev=lm_dev,config=CONFIG,audio=AUDIO,arch=ARCH)
    torch.save(bundle,OUT/"features.pt")
    meta=dict(config=CONFIG,audio=AUDIO,arch=ARCH,lm_arch=LM_ARCH,vocab=vocab,vocab_size=tokenizer.vocab_size,
      original_source=SOURCE.relative_to(ROOT).as_posix(),full_dataset=full,
      supplied_text_lines=len(supplied),
      supplied_text_equals_train_then_dev=supplied==list(train_text.values())+list(dev_text.values()),
      lm_training_source="8000 train transcripts only; dev transcripts excluded",
      selected={split:[{k:v for k,v in r.items() if k not in ("features","tokens")} for r in rr] for split,rr in rows.items()})
    save_json(OUT/"dataset.json",meta)
    save_json(OUT/"config.json",dict(config=CONFIG,audio=AUDIO,arch=ARCH,lm_arch=LM_ARCH))
    (OUT/"lm-config.yaml").write_text(yaml.safe_dump(dict(model=LM_ARCH)),encoding="utf-8")
    print("dataset",json.dumps({k:v for k,v in meta.items() if k not in ("selected","vocab","arch","audio","config")},ensure_ascii=False),flush=True)
    return bundle

def bundle():
    return torch.load(OUT/"features.pt",map_location="cpu",weights_only=False)

def batch(rows,indices):
    picked=[rows[int(i)] for i in indices]
    x=torch.nn.utils.rnn.pad_sequence([r["features"] for r in picked],batch_first=True)
    y=torch.nn.utils.rnn.pad_sequence([r["tokens"] for r in picked],batch_first=True)
    lengths=torch.tensor([len(r["features"]) for r in picked])
    ylens=torch.tensor([len(r["tokens"]) for r in picked])
    return x,lengths,y,ylens

def make_model(kind,vocab_size):
    torch.manual_seed(CONFIG["seed"])
    common=ASR(120,vocab_size,ctc_weight=0.5,**copy.deepcopy(ARCH))
    if kind=="joint":return common
    # Copy identical shared weights; only the joint model has a CTC head.
    model=ASR(120,vocab_size,ctc_weight=0.0,**copy.deepcopy(ARCH))
    model.load_state_dict({k:v for k,v in common.state_dict().items() if not k.startswith("ctc_layer.")})
    return model

def losses(model,b):
    x,lens,y,ylens=b
    ctc,enc_lens,att,align,_=model(x,lens,y.shape[1],tf_rate=1.0,teacher=y)
    ce=F.cross_entropy(att.reshape(-1,att.shape[-1]),y.reshape(-1),ignore_index=0)
    if ctc is not None:
        ctc_loss=F.ctc_loss(ctc.transpose(0,1),y,enc_lens,ylens,blank=0,reduction="mean",zero_infinity=False)
    else:ctc_loss=ce.new_zeros(())
    combined=(1-model.ctc_weight)*ce+model.ctc_weight*ctc_loss
    return combined,ce,ctc_loss,align

@torch.no_grad()
def teacher_eval(model,rows):
    model.eval()
    accum=[]
    for i in range(0,len(rows),CONFIG["batch_size"]):
        loss,ce,ctc,_=losses(model,batch(rows,range(i,min(i+CONFIG["batch_size"],len(rows)))))
        accum.append([float(loss),float(ce),float(ctc)])
    return np.mean(accum,axis=0).tolist()

def train(kind,to_step=800,resume=True):
    d=bundle(); model=make_model(kind,len(d["vocab"])+3)
    optimizer=torch.optim.Adam(model.parameters(),lr=CONFIG["learning_rate"])
    checkpoint=OUT/(kind+".pt"); history=[]; start=0
    if resume and checkpoint.exists():
        ck=torch.load(checkpoint,map_location="cpu",weights_only=False)
        model.load_state_dict(ck["model"]);optimizer.load_state_dict(ck["optimizer"])
        history=ck["history"];start=ck["step"]
    started=time.monotonic()
    for step in range(start+1,to_step+1):
        model.train()
        rng=np.random.default_rng(CONFIG["seed"]+step)
        ids=rng.choice(len(d["rows"]["train"]),CONFIG["batch_size"],replace=False)
        optimizer.zero_grad(set_to_none=True)
        loss,ce,ctc,_=losses(model,batch(d["rows"]["train"],ids))
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),CONFIG["gradient_clip"])
        optimizer.step()
        row=dict(step=step,loss=float(loss.detach()),attention_loss=float(ce.detach()),
                 ctc_loss=float(ctc.detach()),grad_norm_before_clip=float(grad))
        if step==1 or step%50==0:
            row["dev_teacher_forced"]=teacher_eval(model,d["rows"]["dev"])
            print(kind,json.dumps(row),flush=True)
        history.append(row)
    torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),step=to_step,
      history=history,config=CONFIG,arch=ARCH,vocab=d["vocab"],parameters=sum(p.numel() for p in model.parameters())),
      checkpoint)
    save_json(OUT/(kind+"-history.json"),history)
    print("SAVED",kind,to_step,"seconds",round(time.monotonic()-started,2),flush=True)
    return history

def train_lm(to_step=600,resume=True):
    d=bundle(); torch.manual_seed(CONFIG["seed"])
    model=RNNLM(len(d["vocab"])+3,**LM_ARCH)
    optimizer=torch.optim.Adam(model.parameters(),lr=CONFIG["learning_rate"])
    cp=OUT/"lm.pt"; history=[]; start=0
    if resume and cp.exists():
        ck=torch.load(cp,map_location="cpu",weights_only=False)
        model.load_state_dict(ck["model"]);optimizer.load_state_dict(ck["optimizer"])
        history=ck["history"];start=ck["step"]
    for step in range(start+1,to_step+1):
        model.train()
        ids=np.random.default_rng(CONFIG["seed"]+step).choice(len(d["lm_train"]),CONFIG["lm_batch_size"],replace=False)
        seq=[d["lm_train"][i] for i in ids]
        y=torch.nn.utils.rnn.pad_sequence(seq,batch_first=True)
        x=F.pad(y[:,:-1],(1,0),value=0)
        logits,_=model(x,torch.tensor([len(t) for t in seq]))
        loss=F.cross_entropy(logits.reshape(-1,logits.shape[-1]),y.reshape(-1),ignore_index=0)
        optimizer.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),CONFIG["gradient_clip"]);optimizer.step()
        history.append(dict(step=step,loss=float(loss.detach())))
        if step==1 or step%100==0:print("lm",history[-1],flush=True)
    torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),step=to_step,history=history,
                    config=LM_ARCH,parameters=sum(p.numel() for p in model.parameters())),cp)
    save_json(OUT/"lm-history.json",history)
    return history

def load_model(kind):
    ck=torch.load(OUT/(kind+".pt"),map_location="cpu",weights_only=False)
    model=make_model(kind,len(ck["vocab"])+3);model.load_state_dict(ck["model"]);model.eval()
    return model

def score(rows):
    per=[]
    for r in rows:
        truth,hyp=r["truth"],r["hyp"]
        dc=editdistance.eval(truth,hyp);dw=editdistance.eval(truth.split(),hyp.split())
        literal=editdistance.eval(truth.split(" "),hyp.split(" "))
        per.append(dict(id=r["id"],character_distance=dc,reference_characters=len(truth),
                        syllable_distance=dw,reference_syllables=len(truth.split()),
                        cer=dc/len(truth),ser=dw/len(truth.split()),
                        literal_space_distance=literal,reference_literal_space_tokens=len(truth.split(" ")),
                        literal_space_ser=literal/len(truth.split(" "))))
    return dict(sentences=len(per),mean_edit_distance=float(np.mean([r["character_distance"] for r in per])),
        mean_cer=float(np.mean([r["cer"] for r in per])),mean_ser=float(np.mean([r["ser"] for r in per])),
        corpus_cer=sum(r["character_distance"] for r in per)/sum(r["reference_characters"] for r in per),
        corpus_ser=sum(r["syllable_distance"] for r in per)/sum(r["reference_syllables"] for r in per),
        mean_literal_space_ser=float(np.mean([r["literal_space_ser"] for r in per])),
        corpus_literal_space_ser=sum(r["literal_space_distance"] for r in per)/sum(r["reference_literal_space_tokens"] for r in per),
        ser_tokenization="SER uses str.split(); literal_space_SER uses str.split(' ') as in original evaluator",
        per_utterance=per)

@torch.no_grad()
def decode(kind="attention",split="dev",beam=2,lm_weight=0.0,ctc_only=False,count=None):
    d=bundle();tok=CharacterTextEncoder(d["vocab"]);model=load_model(kind)
    selected=d["rows"][split] if count is None else d["rows"][split][:count]
    dec=None
    if not ctc_only:
        dec=BeamDecoder(model,None,beam_size=beam,min_len_ratio=0.01,max_len_ratio=CONFIG["max_len_ratio"],
          lm_path=str(OUT/"lm.pt"),lm_config=str(OUT/"lm-config.yaml"),lm_weight=lm_weight,ctc_weight=0.0)
        dec.eval()
    result=[];started=time.monotonic()
    for row in selected:
        x=row["features"].unsqueeze(0);lens=torch.tensor([len(row["features"])])
        if ctc_only:
            enc,elens=model.encoder(x,lens)
            ids=model.ctc_layer(enc)[0,:int(elens[0])].argmax(-1).tolist()
            hyp=tok.decode(ids,ignore_repeat=True);details=dict(raw_ids=ids)
        else:
            hyps=dec(x,lens)
            best=hyps[0]
            hyp=tok.decode(best.outIndex)
            details=dict(output_ids=best.outIndex,score=float(best.avgScore()))
        result.append(dict(id=row["id"],truth=row["text"],hyp=hyp,**details))
    name=f"{kind}-{split}-"+("ctc-greedy" if ctc_only else f"beam{beam}-lm{lm_weight:g}")
    if count is not None:name+=f"-n{len(selected)}"
    elapsed=time.monotonic()-started
    output=dict(name=name,split=split,beam=None if ctc_only else beam,lm_weight=lm_weight,
        ctc_only=ctc_only,count=len(result),seconds=elapsed,rows=result)
    if split!="test":output["metrics"]=score(result)
    with (OUT/(name+".tsv")).open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f,delimiter="\t");w.writerow(["idx","hyp","truth"])
        w.writerows([[r["id"],r["hyp"],r["truth"]] for r in result])
    save_json(OUT/(name+".json"),output)
    print("DECODE",name,round(elapsed,2),output.get("metrics",{}).get("mean_cer"),flush=True)
    return output

@torch.no_grad()
def predict_directory(dataset_root=DATA,output_csv=None):
    """Decode every test WAV without consulting its placeholder transcript."""
    dataset_root=Path(dataset_root)
    target=dataset_root/"test" if (dataset_root/"test").is_dir() else dataset_root
    output_csv=Path(output_csv) if output_csv else OUT/"submission-test1000.csv"
    output_csv.parent.mkdir(parents=True,exist_ok=True)
    ck=torch.load(OUT/"joint.pt",map_location="cpu",weights_only=False)
    tok=CharacterTextEncoder(ck["vocab"]);model=load_model("joint")
    transform,_=create_transform(copy.deepcopy(AUDIO))
    paths=sorted(target.glob("*.wav"));rows=[];started=time.monotonic()
    for i,path in enumerate(paths,1):
        feat=transform(str(path));x=feat.unsqueeze(0);lens=torch.tensor([len(feat)])
        enc,elens=model.encoder(x,lens)
        ids=model.ctc_layer(enc)[0,:int(elens[0])].argmax(-1).tolist()
        rows.append(dict(id=path.stem,hyp=tok.decode(ids,ignore_repeat=True),
                         feature_frames=len(feat),encoder_valid_frames=int(elens[0])))
        if i%200==0:print("FULL TEST",i,len(paths),flush=True)
    tsv=output_csv.with_suffix(".tsv")
    with tsv.open("w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f,delimiter="\t");writer.writerow(["idx","hyp","truth"])
        writer.writerows([[r["id"],r["hyp"],""] for r in rows])
    import subprocess
    formatter=ROOT/"sources/code/dlhlp2020-hw1-speech-recognition/format.py"
    subprocess.run([sys.executable,"-X","utf8",str(formatter),str(tsv),str(output_csv)],check=True)
    output=dict(model="joint",checkpoint_step=ck["step"],decoder="CTC frame argmax + original CharacterTextEncoder",
       count=len(rows),dataset_root=str(dataset_root),csv=output_csv.relative_to(ROOT).as_posix()
         if output_csv.is_relative_to(ROOT) else str(output_csv),
       seconds=time.monotonic()-started,ground_truth_used=False,rows=rows)
    save_json(OUT/"full-test-export.json",output)
    print("EXPORTED",len(rows),str(output_csv),round(output["seconds"],2),flush=True)
    return output

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["prepare","attention","joint","lm","decode","predict"])
    p.add_argument("--steps",type=int,default=800);p.add_argument("--fresh",action="store_true")
    p.add_argument("--kind",default="attention");p.add_argument("--split",default="dev")
    p.add_argument("--beam",type=int,default=2);p.add_argument("--lm-weight",type=float,default=0)
    p.add_argument("--ctc-only",action="store_true");p.add_argument("--count",type=int)
    p.add_argument("--data",default=str(DATA));p.add_argument("--output",default=str(OUT/"submission-test1000.csv"))
    a=p.parse_args()
    if a.stage=="prepare":prepare()
    elif a.stage in ("attention","joint"):train(a.stage,a.steps,resume=not a.fresh)
    elif a.stage=="lm":train_lm(a.steps,resume=not a.fresh)
    elif a.stage=="predict":predict_directory(a.data,a.output)
    else:decode(a.kind,a.split,a.beam,a.lm_weight,a.ctc_only,a.count)
