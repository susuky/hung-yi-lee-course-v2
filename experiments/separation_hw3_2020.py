"""DLHLP 2020 HW3: original Conv-TasNet fork, fixed real-data subsets.
Run with .qa/hw1-asr-env/Scripts/python.exe -X utf8.
Original model, loss, data loader and Solver are imported without edits.
"""
from pathlib import Path
from types import SimpleNamespace
from contextlib import redirect_stdout
import argparse, collections, io, json, math, os, random, subprocess, sys, time, zipfile
import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "sources/code/dlhlp2020-hw3-conv-tasnet/src"
sys.path.insert(0, str(SRC))
from conv_tasnet import ConvTasNet, ChannelwiseLayerNorm, GlobalLayerNorm
from pit_criterion import cal_loss
from data import AudioDataset, AudioDataLoader
from preprocess import preprocess_one_dir
from solver import Solver
from evaluate import cal_SISNR

OUT = ROOT / "experiments/output/separation-hw3-2020"
DATA = ROOT / "sources/datasets/dlhlp2020-hw3"
SEED = 20261114
BASE = dict(N=64, L=40, B=32, H=64, P=3, X=5, R=1, C=2,
            norm_type="gLN", causal=False, mask_nonlinear="relu")
RUNS = {
 "dependent-fixed": ("dependent", False, {}),
 "dependent-pit": ("dependent", True, {}),
 "independent-fixed": ("independent", False, {}),
 "independent-pit": ("independent", True, {}),
 "independent-n128": ("independent", True, {"N":128}),
 "independent-x6": ("independent", True, {"X":6}),
}

def relative(p): return Path(p).relative_to(ROOT).as_posix()
def save_json(p, x):
 p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def load_json(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def speakers(name):
 a=Path(name).stem.split("_")
 return [a[0][:3],a[2][:3]]
def utterances(name):
 a=Path(name).stem.split("_")
 return [a[0],a[2]]
def ready_archive(regime):
 name="only2speaker" if regime=="dependent" else "all_speakers"
 rec=load_json(ROOT/f"sources/notes/20261114-tenth-separation-hw3-2020-data-{name}.json")
 if rec["status"]!="ready": raise RuntimeError(f"{name} download is still {rec['status']}")
 return ROOT/rec["archive"]

def prepare(regime, counts=None):
 """Select complete original mixtures, retaining official tr/cv/tt assignments."""
 counts = counts or {"tr":96,"cv":16,"tt":24}
 archive=ready_archive(regime)
 dest=DATA/regime
 rng=random.Random(SEED)
 record={"regime":regime,"archive":relative(archive),"seed":SEED,
         "sample_rate":8000,"selection":"sorted names, seeded shuffle, duration 2–8 s",
         "counts_requested":counts,"splits":{}}
 with zipfile.ZipFile(archive) as z:
  all_names=z.namelist()
  for split,nwant in counts.items():
   candidates=sorted(n for n in all_names if f"/{split}/mix/" in n and n.endswith(".wav"))
   if not candidates:
    candidates=sorted(n for n in all_names if n.startswith(f"{split}/mix/") and n.endswith(".wav"))
   sp=sorted({s for n in candidates for s in speakers(n)})
   u=set(u for n in candidates for u in utterances(n))
   rng.shuffle(candidates)
   chosen=[]
   for member in candidates:
    raw=z.read(member); inf=sf.info(io.BytesIO(raw))
    if not 16000<=inf.frames<=64000: continue
    name=Path(member).name
    entry={"name":name,"speakers":speakers(name),"utterances":utterances(name),
           "frames":inf.frames,"seconds":inf.frames/inf.samplerate,"sample_rate":inf.samplerate,
           "channels":inf.channels,"subtype":inf.subtype,"paths":{}}
    for channel in ("mix","s1","s2"):
     source=member.replace(f"/{split}/mix/",f"/{split}/{channel}/")
     if source==member and channel!="mix":
      source=member.replace(f"{split}/mix/",f"{split}/{channel}/")
     b=raw if channel=="mix" else z.read(source)
     target=dest/"min"/split/channel/name;target.parent.mkdir(parents=True,exist_ok=True)
     target.write_bytes(b)
     entry["paths"][channel]=relative(target)
    chosen.append(entry)
    if len(chosen)==nwant: break
   record["splits"][split]={"archive_mixtures":len(candidates),"archive_speakers":sp,
      "archive_utterance_ids":sorted(u),"selected":chosen,
      "selected_speakers":sorted({s for e in chosen for s in e["speakers"]}),
      "selected_utterance_ids":sorted({u for e in chosen for u in e["utterances"]}),
      "selected_seconds":sum(e["seconds"] for e in chosen)}
   if len(chosen)!=nwant: raise RuntimeError(f"Only {len(chosen)} usable items in {split}")
   for channel in ("mix","s1","s2"):
    preprocess_one_dir(str(dest/"min"/split/channel), str(dest/"json"/split),channel,8000)
 record["archive_speaker_train_test_overlap"]=sorted(set(record["splits"]["tr"]["archive_speakers"])&set(record["splits"]["tt"]["archive_speakers"]))
 record["selected_utterance_train_test_overlap"]=sorted(set(record["splits"]["tr"]["selected_utterance_ids"])&set(record["splits"]["tt"]["selected_utterance_ids"]))
 record["selected_mixture_train_test_overlap"]=sorted({e["name"] for e in record["splits"]["tr"]["selected"]}&{e["name"] for e in record["splits"]["tt"]["selected"]})
 max_mix_error=0.
 for split in record["splits"].values():
  for e in split["selected"]:
   mix,_=sf.read(ROOT/e["paths"]["mix"],dtype="float32")
   s1,_=sf.read(ROOT/e["paths"]["s1"],dtype="float32")
   s2,_=sf.read(ROOT/e["paths"]["s2"],dtype="float32")
   max_mix_error=max(max_mix_error,float(np.max(np.abs(mix-s1-s2))))
 record["mixture_minus_source_sum_max_abs"]=max_mix_error
 save_json(OUT/f"dataset-{regime}.json",record)
 print("DATA_PREPARED",regime,{k:len(v["selected"]) for k,v in record["splits"].items()},flush=True)
 return record

def make_model(**change): return ConvTasNet(**(BASE|change))
def mechanisms():
 torch.manual_seed(SEED); torch.set_num_threads(2)
 configs=[]
 for label,chg in [("base",{}),("N128",{"N":128}),("X6",{"X":6})]:
  m=make_model(**chg)
  configs.append({"name":label,"config":BASE|chg,"parameters":sum(p.numel() for p in m.parameters()),
    "parameter_groups":[{"name":n,"shape":list(p.shape),"count":p.numel()} for n,p in m.named_parameters()]})
 y=torch.tensor([[[1.,3.],[2.,4.]]],dtype=torch.float64)
 extended=torch.cat((y,torch.tensor([[[100.],[101.]]],dtype=torch.float64)),dim=-1)
 norm={}
 for name,cls in [("channelwise",ChannelwiseLayerNorm),("global",GlobalLayerNorm)]:
  n=cls(2).double()
  a=n(y);b=n(extended)
  norm[name]={"short":a.tolist(),"extended_prefix":b[:,:,:2].tolist(),
    "max_prefix_change":float((a-b[:,:,:2]).abs().max())}
 s1=torch.tensor([1.,-1.,1.,-1.],dtype=torch.float64)
 s2=torch.tensor([1.,1.,-1.,-1.],dtype=torch.float64)
 refs=torch.stack([s1,s2])[None]; estimates=torch.stack([2*s2+.5*s1,3*s1+s2])[None]
 hand={"reference":refs[0].tolist(),"estimate":estimates[0].tolist(),
       "pairwise_sisnr":[[float(cal_SISNR(refs[0,j].numpy(),estimates[0,i].numpy())) for j in range(2)]for i in range(2)]}
 for pit in (False,True):
  leaf=estimates.clone().requires_grad_()
  loss,score,est,reordered=cal_loss(refs,leaf*1,torch.tensor([4]),pit)
  loss.backward()
  hand["pit" if pit else "fixed"]={"loss":float(loss),"score":score.detach().tolist(),
    "gradient":leaf.grad.tolist(),"reordered":reordered.detach().tolist()}
 m=make_model()
 with torch.no_grad():
  x=torch.linspace(-1,1,16113)[None]
  w=m.encoder(x); masks=m.separator(w); decoded=m.decoder(w,masks); final=m(x)
 torch.save({"config":BASE,"state_dict":m.state_dict()},OUT/"mechanism-model.pt")
 trace={"input_shape":list(x.shape),"encoder_shape":list(w.shape),"mask_shape":list(masks.shape),
        "decoder_shape":list(decoded.shape),"output_shape":list(final.shape),
        "last_13_samples":final[0,:,-13:].tolist(),
        "relu_mask_max":float(masks.max()),"relu_sum_over_speakers_range":[float(masks.sum(1).min()),float(masks.sum(1).max())],
        "convolution_receptive_frames":1+(BASE["P"]-1)*(2**BASE["X"]-1)*BASE["R"],
        "convolution_receptive_samples":BASE["L"]+(BASE["P"]-1)*(2**BASE["X"]-1)*BASE["R"]*(BASE["L"]//2)}
 np.savez(OUT/"mechanism-arrays.npz",input=x.numpy(),encoder=w.numpy(),masks=masks.numpy(),decoded=decoded.numpy(),output=final.numpy())
 result={"configurations":configs,"normalization":norm,"pit_hand":hand,"trace":trace,
  "depthwise":{"H":64,"B":32,"P":3,"depthwise_plus_pointwise":64*3+64*32,"dense":64*32*3},
  "versions":{"torch":torch.__version__,"numpy":np.__version__}}
 save_json(OUT/"mechanisms.json",result)
 print("MECHANISMS",{x["name"]:x["parameters"] for x in configs},flush=True)
 return result

def train_run(name, epochs=30):
 regime,pit,changes=RUNS[name]
 torch.set_num_threads(2);torch.manual_seed(SEED);np.random.seed(SEED);random.seed(SEED)
 cfg=BASE|changes;rd=OUT/name;rd.mkdir(parents=True,exist_ok=True)
 tr=AudioDataset(str(DATA/regime/"json/tr"),batch_size=8,sample_rate=8000,segment=2.)
 cv=AudioDataset(str(DATA/regime/"json/cv"),batch_size=1,sample_rate=8000,segment=-1.)
 loader=AudioDataLoader(tr,batch_size=1,shuffle=True,num_workers=0)
 cvloader=AudioDataLoader(cv,batch_size=1,num_workers=0)
 net=ConvTasNet(**cfg)
 initial={k:v.clone() for k,v in net.state_dict().items()}
 torch.save({"config":cfg,"state_dict":initial},rd/"initial.pt")
 # The original Solver saves self.model.module. CPU DataParallel supplies that interface.
 wrapped=torch.nn.DataParallel(net)
 optimizer=torch.optim.Adam(wrapped.parameters(),lr=.001)
 args=SimpleNamespace(use_cuda=0,epochs=epochs,half_lr=0,early_stop=0,max_norm=5.,
      save_folder=str(rd),checkpoint=0,continue_from="",model_path="best.pth.tar",
      print_freq=10000,visdom=0,visdom_epoch=0,visdom_id=name,pit=pit)
 solver=Solver({"tr_loader":loader,"cv_loader":cvloader},wrapped,optimizer,args)
 start=time.monotonic()
 with (rd/"train.log").open("w",encoding="utf-8") as log,redirect_stdout(log):
  solver.train()
 seconds=time.monotonic()-start
 best=torch.load(rd/"best.pth.tar",map_location="cpu",weights_only=False)
 history={"name":name,"regime":regime,"pit":pit,"config":cfg,"seed":SEED,"epochs":epochs,
       "updates_per_epoch":len(loader),"updates":epochs*len(loader),"train_segment_seconds":2,
       "max_segments_per_batch":8,"validation_batch_size":1,"learning_rate":.001,
       "max_gradient_norm":5,"selected_epoch":best["epoch"],"parameters":sum(p.numel() for p in net.parameters()),
       "train_loss":solver.tr_loss.tolist(),"validation_loss":solver.cv_loss.tolist(),
       "seconds":seconds,"checkpoint":relative(rd/"best.pth.tar"),"log":relative(rd/"train.log")}
 save_json(rd/"training.json",history)
 print("TRAINED",name,"selected",best["epoch"],"last train",history["train_loss"][-1],"seconds",round(seconds,1),flush=True)
 return history

def evaluate_run(name):
 regime,pit,changes=RUNS[name];rd=OUT/name
 model=ConvTasNet.load_model(str(rd/"best.pth.tar")).eval()
 dataset=load_json(OUT/f"dataset-{regime}.json")
 rows=[];arrays={}
 with torch.no_grad():
  for i,e in enumerate(dataset["splits"]["tt"]["selected"]):
   mix,_=sf.read(ROOT/e["paths"]["mix"],dtype="float32")
   refs=np.stack([sf.read(ROOT/e["paths"][c],dtype="float32")[0] for c in ("s1","s2")])
   out=model(torch.from_numpy(mix)[None])[0].numpy()
   matrix=np.array([[cal_SISNR(refs[j],out[k]) for j in range(2)] for k in range(2)])
   diag=float((matrix[0,0]+matrix[1,1])/2)
   swap=float((matrix[1,0]+matrix[0,1])/2)
   perm=[0,1] if diag>=swap else [1,0]
   baseline=float(np.mean([cal_SISNR(refs[j],mix) for j in range(2)]))
   row={"index":i,"name":e["name"],"frames":len(mix),"pairwise_sisnr":matrix.tolist(),
    "permutation":perm,"mixture_sisnr":baseline,"fixed_sisnr":diag,"aligned_sisnr":max(diag,swap),
    "fixed_sisnri":diag-baseline,"aligned_sisnri":max(diag,swap)-baseline,
    "native_sisnri":(max(diag,swap) if pit else diag)-baseline}
   rows.append(row)
   arrays[f"estimate_{i:03}"]=out
 # Original evaluate.py is also executed as its own command, preserving its logging.
 cmd=[sys.executable,"-X","utf8",str(SRC/"evaluate.py"),"--model_path",str(rd/"best.pth.tar"),
      "--data_dir",str(DATA/regime/"json/tt"),"--batch_size","1","--cal_sdr","0","--use_cuda","0"]
 if pit:cmd+=["--pit"]
 env=os.environ.copy();env["OMP_NUM_THREADS"]="2";env["MKL_NUM_THREADS"]="2";env["PYTHONIOENCODING"]="utf-8"
 with (rd/"evaluate.log").open("w",encoding="utf-8") as log:
  cp=subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 np.savez_compressed(rd/"test-estimates.npz",**arrays)
 keys=["mixture_sisnr","fixed_sisnr","aligned_sisnr","fixed_sisnri","aligned_sisnri","native_sisnri"]
 result={"name":name,"test_count":len(rows),"evaluation_batch_size":1,
       "means":{k:float(np.mean([r[k] for r in rows])) for k in keys},
       "swap_count":sum(r["permutation"]==[1,0] for r in rows),"items":rows,
       "original_evaluate_command":cmd,"original_evaluate_exit":cp.returncode}
 save_json(rd/"evaluation.json",result)
 print("EVALUATED",name,result["means"],flush=True)
 return result

def export_run(name):
 """Run the original separate.py with its removed WAV API replaced in a local copy."""
 regime,pit,changes=RUNS[name];rd=OUT/name
 original=(SRC/"separate.py").read_text(encoding="utf-8")
 modern=original.replace("import librosa\n","import librosa\nimport soundfile as sf\n")
 modern=modern.replace("librosa.output.write_wav(filename, inputs, sr, norm=True)",
   "sf.write(filename, librosa.util.normalize(inputs, norm=float('inf'), axis=None), sr, subtype='FLOAT')")
 compat=OUT/"separate-modern.py";compat.write_text(modern,encoding="utf-8")
 dest=rd/"separate";env=os.environ.copy();env["PYTHONPATH"]=str(SRC);env["OMP_NUM_THREADS"]="2";env["MKL_NUM_THREADS"]="2";env["PYTHONIOENCODING"]="utf-8"
 cmd=[sys.executable,"-X","utf8",str(compat),"--model_path",str(rd/"best.pth.tar"),
      "--mix_json",str(DATA/regime/"json/tt/mix.json"),"--out_dir",str(dest),"--batch_size","1","--use_cuda","0"]
 with (rd/"separate.log").open("w",encoding="utf-8") as log:
  cp=subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 target=rd/"separate.zip"
 with zipfile.ZipFile(target,"w",compression=zipfile.ZIP_DEFLATED) as z:
  for p in sorted(dest.glob("*.wav")):z.write(p,p.name)
 result={"name":name,"wav_files":len(list(dest.glob("*.wav"))),"zip":relative(target),
       "zip_bytes":target.stat().st_size,"compatibility_copy":relative(compat),
       "normalization":"each exported file independently peak-normalized, matching librosa write_wav(norm=True)",
       "command":cmd,"exit_code":cp.returncode}
 save_json(rd/"export.json",result)
 print("EXPORTED",name,result["wav_files"],flush=True)
 return result

def summarize():
 result={"seed":SEED,"base_config":BASE,"source_repo":"https://github.com/nobel861017/Conv-TasNet",
         "mechanisms":load_json(OUT/"mechanisms.json"),"datasets":{},"runs":{}}
 for regime in ("dependent","independent"):
  if (OUT/f"dataset-{regime}.json").exists():
   result["datasets"][regime]=load_json(OUT/f"dataset-{regime}.json")
 for name in RUNS:
  if (OUT/name/"evaluation.json").exists():
   result["runs"][name]={"training":load_json(OUT/name/"training.json"),
                        "evaluation":load_json(OUT/name/"evaluation.json")}
   if (OUT/name/"export.json").exists():result["runs"][name]["export"]=load_json(OUT/name/"export.json")
 save_json(OUT/"results.json",result);return result

def external_probe():
 """Two outside-dataset speakers, plus a mixture-consistency postprocessor."""
 folder=ROOT/"sources/datasets/fsdd-v1.0.10/recordings"
 clips={}
 for speaker in ("jackson","nicolas"):
  names=[f"0_{speaker}_0.wav",f"1_{speaker}_0.wav",f"2_{speaker}_0.wav",
         f"0_{speaker}_1.wav",f"1_{speaker}_1.wav"]
  waves=[]
  for name in names:
   a,sr=sf.read(folder/name,dtype="float32")
   if sr!=8000: raise ValueError(f"{name}: {sr}")
   waves.extend([a,np.zeros(640,dtype="float32")])
  clips[speaker]=(names,np.concatenate(waves))
 T=max(len(v[1]) for v in clips.values())
 refs=np.stack([np.pad(v[1],(0,T-len(v[1]))) for v in clips.values()])
 # One common gain keeps the original relative levels and avoids mixture clipping.
 gain=.8/max(float(np.max(np.abs(refs.sum(0)))),1e-8)
 refs*=gain;mix=refs.sum(0)
 model=ConvTasNet.load_model(str(OUT/"independent-pit/best.pth.tar")).eval()
 with torch.no_grad():est=model(torch.from_numpy(mix)[None])[0].numpy()
 # Fit source gains using only the observed mixture, then share the unexplained residual.
 coefficient=np.linalg.lstsq(est.T.astype(np.float64),mix.astype(np.float64),rcond=None)[0]
 fitted=est.astype(np.float64)*coefficient[:,None]
 residual=mix-fitted.sum(0)
 corrected=fitted+residual[None]/2
 base=np.mean([cal_SISNR(refs[j],mix)for j in range(2)])
 results={}
 for label,out in [("raw",est),("consistent",corrected)]:
  mat=np.array([[cal_SISNR(refs[j],out[k])for j in range(2)]for k in range(2)])
  p=[0,1] if mat.trace()>=mat[0,1]+mat[1,0] else [1,0]
  score=float((mat[p[0],0]+mat[p[1],1])/2)
  results[label]={"pairwise_sisnr":mat.tolist(),"permutation":p,"aligned_sisnr":score,
                  "aligned_sisnri":score-float(base)}
 result={"source_dataset":"FSDD v1.0.10","source_files":{s:v[0]for s,v in clips.items()},
  "sample_rate":8000,"frames":T,"common_gain":gain,"silence_between_clips_samples":640,
  "mixture_sisnr":float(base),"gain_fit":coefficient.tolist(),
  "sum_residual_before":float(np.sqrt(np.mean((mix-est.sum(0))**2))),
  "sum_residual_after":float(np.max(np.abs(mix-corrected.sum(0)))),"results":results}
 np.savez_compressed(OUT/"external-example.npz",mixture=mix,reference=refs,raw=est,consistent=corrected)
 save_json(OUT/"external-example.json",result)
 return result

def make_report():
 import matplotlib
 matplotlib.use("Agg")
 import matplotlib.pyplot as plt
 from matplotlib.patches import FancyBboxPatch
 import librosa
 from PIL import Image
 plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,
                     "figure.facecolor":"white","axes.titleweight":"bold","savefig.facecolor":"white"})
 result=summarize();m=result["mechanisms"]
 figures=ROOT/"assets/experiments/separation-hw3-2020";figures.mkdir(parents=True,exist_ok=True)
 audio=ROOT/"assets/audio/separation-hw3-2020";audio.mkdir(parents=True,exist_ok=True)
 saved=[]
 def save(fig,name):
  path=figures/name;fig.savefig(path,dpi=160,bbox_inches="tight");plt.close(fig)
  with Image.open(path)as im:wh=im.size
  saved.append({"path":relative(path),"width":wh[0],"height":wh[1]})
 # 1: exact tensor dimensions of the official implementation.
 fig,ax=plt.subplots(figsize=(11,4.3));ax.set_xlim(0,10);ax.set_ylim(0,4);ax.axis("off")
 boxes=[(.2,2.2,2,1.0,"Waveform\n1 × 16,113"),
        (3,2.2,2,1.0,"Encoder\n1 × 64 × 804"),
        (6,2.2,3,1.0,"Masks\n1 × 2 × 64 × 804"),
        (6,.4,3,1.0,"Decoder\n1 × 2 × 16,100"),
        (.2,.4,3,1.0,"Right-pad 13 zeros\n1 × 2 × 16,113")]
 for x,y,w,h,label in boxes:
  ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.08",facecolor="#e9f2f6",edgecolor="#247b95"))
  ax.text(x+w/2,y+h/2,label,ha="center",va="center",fontsize=13)
 for a,b in [((2.25,2.7),(2.9,2.7)),((5.1,2.7),(5.9,2.7)),((7.5,2.1),(7.5,1.5)),((5.9,.9),(3.35,.9))]:
  ax.annotate("",xy=b,xytext=a,arrowprops=dict(arrowstyle="->",lw=2,color="#334e68"))
 ax.text(2.5,3.65,"L = 40 samples · hop = 20 samples · 8 kHz",fontsize=15)
 ax.text(3.8,.02,"The last 13 input samples never enter an encoder window.",ha="center",va="bottom",fontsize=11)
 save(fig,"01-waveform-shapes.png")
 # 2: same prefix, different future.
 fig,axes=plt.subplots(2,2,figsize=(9,5))
 for row,name in enumerate(["channelwise","global"]):
  for col,key in enumerate(["short","extended_prefix"]):
   a=np.array(m["normalization"][name][key])[0]
   im=axes[row,col].imshow(a,vmin=-1.5,vmax=1.5,cmap="coolwarm",aspect="auto")
   for i in range(2):
    for j in range(2):axes[row,col].text(j,i,f"{a[i,j]:.3f}",ha="center",va="center",fontsize=15)
   axes[row,col].set_xticks([0,1],["t = 1","t = 2"]);axes[row,col].set_yticks([0,1],["ch 1","ch 2"])
   axes[row,col].set_title(f"{name}: {'original two frames' if col==0 else 'after appending [100, 101]'}")
 fig.suptitle("Normalization can change the past when the future changes",y=1.02,fontsize=15)
 fig.tight_layout();save(fig,"02-normalization-future.png")
 # 3: four scores, two assignments.
 fig,axes=plt.subplots(1,2,figsize=(10,4))
 mat=np.array(m["pit_hand"]["pairwise_sisnr"])
 axes[0].imshow(mat,cmap="coolwarm",vmin=-13,vmax=13)
 axes[0].set_xticks([0,1],["reference 1","reference 2"]);axes[0].set_yticks([0,1],["output 1","output 2"])
 for i in range(2):
  for j in range(2):axes[0].text(j,i,f"{mat[i,j]:+.4f} dB",ha="center",va="center",fontsize=12)
 scores=[-m["pit_hand"][k]["loss"]for k in ["fixed","pit"]]
 axes[1].bar(["fixed pairing","best pairing"],scores,color=["#c76a45","#247b95"])
 axes[1].axhline(0,color="#556",lw=.8);axes[1].set_ylabel("Mean SI-SNR (dB)")
 for i,v in enumerate(scores):axes[1].text(i,v+(.5 if v>=0 else -.8),f"{v:+.4f}",ha="center")
 axes[1].set_ylim(-14,14);fig.tight_layout();save(fig,"03-two-pairings.png")
 # 4: four actual training routes.
 fig,axes=plt.subplots(1,2,figsize=(12,4.5),sharey=True)
 for ax,regime in zip(axes,["dependent","independent"]):
  for suffix,color in [("fixed","#c76a45"),("pit","#247b95")]:
   h=result["runs"][regime+"-"+suffix]["training"];epochs=np.arange(1,len(h["train_loss"])+1)
   ax.plot(epochs,h["train_loss"],color=color,label=suffix+" train")
   ax.plot(epochs,h["validation_loss"],color=color,ls="--",label=suffix+" validation")
  ax.set_title(regime+" speakers");ax.set_xlabel("Epoch");ax.grid(alpha=.2);ax.legend(fontsize=9)
 axes[0].set_ylabel("Negative SI-SNR loss (dB)");fig.tight_layout();save(fig,"04-loss-curves.png")
 # 5: separate the meaning of fixed-slot and aligned scores.
 names=list(RUNS);labels=["dep.\nfixed","dep.\nPIT","ind.\nfixed","ind.\nPIT","ind.\nN="+str(result["runs"]["independent-n128"]["training"]["config"]["N"]),"ind.\nX="+str(result["runs"]["independent-x6"]["training"]["config"]["X"])]
 fig,ax=plt.subplots(figsize=(11,4.5));x=np.arange(6);w=.34
 for offset,key,label,color in [(-w/2,"fixed_sisnri","fixed output order","#c76a45"),
                              (w/2,"aligned_sisnri","best utterance assignment","#247b95")]:
  vals=[result["runs"][n]["evaluation"]["means"][key]for n in names]
  bars=ax.bar(x+offset,vals,w,label=label,color=color)
  ax.bar_label(bars,fmt="%.2f",padding=3,fontsize=9)
 ax.set_xticks(x,labels);ax.set_ylabel("Mean test SI-SNR improvement (dB)");ax.axhline(0,color="#556",lw=.8)
 ax.legend();ax.margins(y=.18);fig.tight_layout();save(fig,"05-test-score-orders.png")
 # 6: same recordings, paired model scores.
 fig,axes=plt.subplots(1,2,figsize=(10,4.5))
 for ax,regime in zip(axes,["dependent","independent"]):
  a=[r["aligned_sisnri"]for r in result["runs"][regime+"-fixed"]["evaluation"]["items"]]
  b=[r["aligned_sisnri"]for r in result["runs"][regime+"-pit"]["evaluation"]["items"]]
  lo=min(a+b)-.5;hi=max(a+b)+.5
  ax.scatter(a,b,color="#247b95",s=36);ax.plot([lo,hi],[lo,hi],"--",color="#888")
  ax.set_xlim(lo,hi);ax.set_ylim(lo,hi);ax.set_title(regime+" · 24 test mixtures")
  ax.set_xlabel("Fixed-loss model: aligned SI-SNRi (dB)");ax.set_ylabel("PIT model: aligned SI-SNRi (dB)");ax.grid(alpha=.2)
 fig.tight_layout();save(fig,"06-paired-recordings.png")
 selected={};audio_records=[]
 def wav_asset(name,wave):
  peak=float(np.max(np.abs(wave)));scaled=wave/(peak if peak>0 else 1)*.95
  p=audio/(name+".wav");sf.write(p,scaled,8000,subtype="PCM_16")
  audio_records.append({"path":relative(p),"frames":len(wave),"sample_rate":8000,
     "seconds":len(wave)/8000,"display_peak_gain":.95/(peak if peak>0 else 1)})
  return relative(p)
 for regime in ["dependent","independent"]:
  ev=result["runs"][regime+"-pit"]["evaluation"]["items"]
  # Display the lower median of aligned PIT scores; selection rule is fixed and recorded.
  ix=sorted(range(len(ev)),key=lambda i:ev[i]["aligned_sisnri"])[(len(ev)-1)//2]
  e=result["datasets"][regime]["splits"]["tt"]["selected"][ix]
  mix=sf.read(ROOT/e["paths"]["mix"],dtype="float32")[0]
  refs=np.stack([sf.read(ROOT/e["paths"][c],dtype="float32")[0]for c in ("s1","s2")])
  selected[regime]={"index":ix,"name":e["name"],"selection":"lower median of PIT aligned SI-SNRi",
       "paths":{"mix":wav_asset(regime+"-mix",mix),
                "ref1":wav_asset(regime+"-ref1",refs[0]),"ref2":wav_asset(regime+"-ref2",refs[1])}}
  for suffix in ["fixed","pit"]:
   row=result["runs"][regime+"-"+suffix]["evaluation"]["items"][ix]
   raw=np.load(OUT/(regime+"-"+suffix)/"test-estimates.npz")[f"estimate_{ix:03}"]
   aligned=raw[row["permutation"]]
   for j in range(2):selected[regime]["paths"][suffix+str(j+1)]=wav_asset(regime+"-"+suffix+str(j+1),aligned[j])
   selected[regime][suffix+"_sisnri"]=row["aligned_sisnri"]
  if regime=="independent":
   pit=np.load(OUT/"independent-pit/test-estimates.npz")[f"estimate_{ix:03}"][ev[ix]["permutation"]]
   waves=[mix,*refs,*pit];titles=["Mixture","Reference 1","Reference 2","PIT output matched to reference 1","PIT output matched to reference 2"]
   fig,axes=plt.subplots(5,1,figsize=(11,9.5),sharex=True)
   for ax,wave,title in zip(axes,waves,titles):
    normalized=wave/max(float(np.max(np.abs(wave))),1e-8)
    stft=librosa.stft(normalized,n_fft=256,hop_length=64)
    db=librosa.amplitude_to_db(np.abs(stft),ref=np.max)
    im=ax.imshow(db,origin="lower",aspect="auto",extent=[0,len(wave)/8000,0,4000],vmin=-70,vmax=0,cmap="magma")
    ax.set_ylabel("Hz");ax.set_title(title,fontsize=11,loc="left")
   axes[-1].set_xlabel("Time (s)")
   fig.tight_layout(rect=[0,0,.92,1])
   cax=fig.add_axes([.935,.14,.018,.72])
   fig.colorbar(im,cax=cax).set_label("dB relative to each row's peak")
   save(fig,"07-heldout-spectrograms.png")
   model=ConvTasNet.load_model(str(OUT/"independent-pit/best.pth.tar")).eval()
   with torch.no_grad():
    enc=model.encoder(torch.from_numpy(mix)[None]);mask=model.separator(enc)
   np.savez_compressed(OUT/"selected-model-trace.npz",mixture=mix,encoder=enc.numpy(),masks=mask.numpy())
   fig,axes=plt.subplots(3,1,figsize=(11,6.5),sharex=True)
   matrices=[enc[0].numpy(),mask[0,0].numpy(),mask[0,1].numpy()]
   for ax,a,title in zip(axes,matrices,["Learned encoder activations","Mask from output head 1","Mask from output head 2"]):
    im=ax.imshow(a,origin="lower",aspect="auto",extent=[0,len(mix)/8000,0,64],cmap="viridis")
    ax.set_ylabel("Basis index");ax.set_title(title,loc="left",fontsize=11)
    fig.colorbar(im,ax=ax,fraction=.025,pad=.015)
   axes[-1].set_xlabel("Time (s)");fig.tight_layout();save(fig,"08-encoder-and-masks.png")
 # 9: the two required hyperparameter changes.
 fig,axes=plt.subplots(1,2,figsize=(10,4))
 nms=["independent-pit","independent-n128","independent-x6"]
 labs=["base","N: "+str(BASE["N"])+"→"+str(result["runs"]["independent-n128"]["training"]["config"]["N"]),"X: "+str(BASE["X"])+"→"+str(result["runs"]["independent-x6"]["training"]["config"]["X"])]
 values=[result["runs"][n]["training"]["parameters"]for n in nms]
 b=axes[0].bar(labs,values,color=["#247b95","#6a9b7b","#c76a45"]);axes[0].bar_label(b,fmt="%d",padding=3)
 axes[0].set_ylabel("Trainable parameters");axes[0].set_ylim(0,max(values)*1.18)
 scores=[result["runs"][n]["evaluation"]["means"]["aligned_sisnri"]for n in nms]
 b=axes[1].bar(labs,scores,color=["#247b95","#6a9b7b","#c76a45"]);axes[1].bar_label(b,fmt="%.3f",padding=3)
 axes[1].set_ylabel("Test SI-SNRi (dB)");axes[1].margins(y=.2)
 fig.tight_layout();save(fig,"09-two-hyperparameters.png")
 external=external_probe();a=np.load(OUT/"external-example.npz")
 ep={"mix":wav_asset("external-mix",a["mixture"])}
 for j in range(2):ep["ref"+str(j+1)]=wav_asset("external-ref"+str(j+1),a["reference"][j])
 for label in ["raw","consistent"]:
  perm=external["results"][label]["permutation"]
  for j in range(2):ep[label+str(j+1)]=wav_asset("external-"+label+str(j+1),a[label][perm[j]])
 external["audio"]=ep;save_json(OUT/"external-example.json",external)
 report={"figures":saved,"audio":audio_records,"selected_examples":selected,"external_example":external}
 save_json(OUT/"report.json",report)
 print("REPORT",len(saved),"figures",len(audio_records),"audio files",flush=True)
 return report


def main():
 parser=argparse.ArgumentParser()
 parser.add_argument("action",choices=["prepare","mechanisms","train","evaluate","export","run","summarize"])
 parser.add_argument("--regime",choices=["dependent","independent"],default="dependent")
 parser.add_argument("--name",choices=list(RUNS),default="dependent-fixed")
 parser.add_argument("--epochs",type=int,default=30)
 args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
 if args.action=="prepare":prepare(args.regime)
 elif args.action=="mechanisms":mechanisms()
 elif args.action=="train":train_run(args.name,args.epochs)
 elif args.action=="evaluate":evaluate_run(args.name)
 elif args.action=="export":export_run(args.name)
 elif args.action=="run":
  train_run(args.name,args.epochs);evaluate_run(args.name);export_run(args.name);summarize()
 else:summarize()
if __name__=="__main__":main()
