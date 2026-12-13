"""Worked arithmetic and figures for the original DLHLP 2020 HW1 workflow."""
from pathlib import Path
import copy, csv, io, itertools, json, math, subprocess, sys
import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import asr_hw1_2020 as hw
from src.audio import Delta, CMVN, Postprocess

def save_figure(fig, name):
    stream=io.BytesIO()
    fig.savefig(stream,format="png",dpi=150,bbox_inches="tight")
    plt.close(fig);stream.seek(0)
    im=Image.open(stream).convert("RGB")
    path=hw.FIG/(name+".webp");im.save(path,"WEBP",quality=94)
    return dict(path=path.relative_to(hw.ROOT).as_posix(),width=im.width,height=im.height)

def arithmetic():
    d=hw.bundle();row=d["rows"]["train"][0]
    wav,sr=torchaudio.load(str(hw.ROOT/row["path"]))
    static=torchaudio.compliance.kaldi.fbank(wav,sample_frequency=sr,num_mel_bins=40,
                 frame_length=25,frame_shift=10,dither=0)
    unnormalized=Delta(order=2,window_size=2)(static.T.unsqueeze(0))
    normalized=CMVN()(unnormalized)
    feature=Postprocess()(normalized)
    correct=torchaudio.functional.compute_deltas(static.T,win_length=5).T
    wrong=torchaudio.functional.compute_deltas(static,win_length=5)
    small=torch.arange(1,6,dtype=torch.float32)[:,None]*torch.tensor([[1.,10.,100.]])
    small_correct=torchaudio.functional.compute_deltas(small.T,win_length=5).T
    small_wrong=torchaudio.functional.compute_deltas(small,win_length=5)
    constant=torch.ones(1,1,5)
    edge_original=Delta(order=1,window_size=2)(constant)[1,0]
    edge_replicate=torchaudio.functional.compute_deltas(constant,win_length=5)[0,0]
    tok=hw.CharacterTextEncoder(d["vocab"]);a=tok.vocab_to_idx("ㄊ")
    collapse_example=[a,a,0,a,a,1]
    p=torch.tensor([[.8,.2],[.6,.4]],dtype=torch.float64)
    logits=p.log().requires_grad_()
    lp=logits.log_softmax(-1)
    loss=F.ctc_loss(lp[:,None,:],torch.tensor([[1]]),torch.tensor([2]),
                   torch.tensor([1]),blank=0,reduction="mean")
    loss.backward()
    paths=[]
    for seq in itertools.product([0,1],repeat=2):
        collapsed=[k for k,g in itertools.groupby(seq) if k!=0]
        paths.append(dict(path=list(seq),output=collapsed,
                          probability=float(p[0,seq[0]]*p[1,seq[1]])))
    target_probability=sum(r["probability"] for r in paths if r["output"]==[1])
    mean_example=hw.score([dict(id="short",truth="ab",hyp="a"),
                          dict(id="long",truth="abcdefghij",hyp="abcdefgh")])
    for filename,answer in [("metric-reference.csv","ㄅㄚ ㄇㄚ"),("metric-prediction.csv","ㄅㄚ")]:
        with (hw.OUT/filename).open("w",encoding="utf-8",newline="") as f:
            w=csv.writer(f);w.writerow(["id","answer"]);w.writerow([1,answer])
    original=hw.ROOT/"sources/code/dlhlp2020-hw1-speech-recognition"
    eval_outputs={}
    pairs=[("readme-reference-first","eval_wer.py","metric-reference.csv","metric-prediction.csv"),
           ("correct-reference-denominator","eval_wer.py","metric-prediction.csv","metric-reference.csv"),
           ("raw-levenshtein","eval_lev.py","metric-reference.csv","metric-prediction.csv")]
    for label,script,first,second in pairs:
        r=subprocess.run([sys.executable,"-X","utf8",str(original/script),str(hw.OUT/first),str(hw.OUT/second)],
                        capture_output=True,text=True,encoding="utf-8",check=True)
        (hw.OUT/("original-"+label+".txt")).write_text(r.stdout,encoding="utf-8")
        eval_outputs[label]=r.stdout
    model=hw.make_model("joint",len(d["vocab"])+3);model.eval()
    ids=np.random.default_rng(hw.CONFIG["seed"]+1).choice(len(d["rows"]["train"]),8,replace=False)
    mixed,ce,ctc,_=hw.losses(model,hw.batch(d["rows"]["train"],ids))
    params=list(model.encoder.parameters())
    ga=torch.cat([g.flatten() for g in torch.autograd.grad(ce,params,retain_graph=True)])
    gc=torch.cat([g.flatten() for g in torch.autograd.grad(ctc,params)])
    metrics=dict(reference="ㄅㄚ ㄇㄚ",prediction="ㄅㄚ",character_distance=3,
        reference_characters=5,predicted_characters=2,correct_cer=.6,readme_order_cer=1.5,
        reference_syllables=2,predicted_syllables=1,correct_ser=.5,readme_order_ser=1.0,
        actual_original_outputs=eval_outputs)
    result=dict(
      first_recording=dict(id=row["id"],sample_rate=sr,samples=wav.shape[-1],
        seconds=wav.shape[-1]/sr,frame_length_samples=1200,frame_shift_samples=480,
        source_slide_samples=116400,source_slide_frames=(116400-1200)//480+1,
        actual_frames=static.shape[0],static_shape=list(static.shape),final_shape=list(feature.shape),
        cached_max_difference=float((feature-row["features"]).abs().max()),
        max_abs_feature_time_mean=float(feature.mean(0).abs().max()),
        max_abs_feature_sample_std_minus1=float((feature.std(0)-1).abs().max())),
      delta=dict(small_input=small.tolist(),correct=small_correct.tolist(),wrong=small_wrong.tolist(),
        original_constant_edge=edge_original.tolist(),replicate_constant_edge=edge_replicate.tolist(),
        interior_original_vs_torchaudio_max=float((unnormalized[1].T[2:-2]-correct[2:-2]).abs().max()),
        boundary_original_vs_torchaudio_max=float((unnormalized[1].T-correct).abs().max()),
        wrong_axis_mean_abs_difference=float((wrong-correct).abs().mean())),
      tokens=dict(vocabulary_size=tok.vocab_size,space_index=tok.vocab_to_idx(" "),
        pad_or_blank=0,eos=1,unk=2,example_text="ㄐㄧㄣ ㄊㄧㄢ",
        example_ids=tok.encode("ㄐㄧㄣ ㄊㄧㄢ"),collapse_input=collapse_example,
        correct_collapse=tok.decode(collapse_example,ignore_repeat=True),
        slide_chinese_input="今今_天_天氣_好",
        slide_chinese_collapsed="".join(k for k,g in itertools.groupby("今今_天_天氣_好") if k!="_")),
      ctc=dict(probabilities=p.tolist(),paths=paths,greedy_output="",target_probability=target_probability,
        negative_log_probability=-math.log(target_probability),pytorch_loss=float(loss.detach()),
        logits_gradient=logits.grad.tolist(),
        minimum_frame_slack=min(r["encoder_frames"]-r["ctc_min_frames"] for rr in d["rows"].values() for r in rr)),
      metrics=metrics,mean_example=mean_example,
      first_joint_batch=dict(indices=ids.tolist(),attention_loss=float(ce.detach()),ctc_loss=float(ctc.detach()),
        mixed_loss=float(mixed.detach()),encoder_attention_gradient_norm=float(ga.norm()),
        encoder_ctc_gradient_norm=float(gc.norm()),
        encoder_gradient_cosine=float(torch.dot(ga,gc)/(ga.norm()*gc.norm()))),
      search=dict(vocab_size=tok.vocab_size,global_beam=50,per_node_branches=min(50,tok.vocab_size),
        source_example_feature_frames=241,original_vgg_encoder_frames=241//4,
        teaching_encoder_frames=241//2,max_output_len=math.ceil(241*.3),
        short_candidate=dict(token_probabilities=[.7,.7],product=.7**2,mean_log=math.log(.7)),
        long_candidate=dict(token_probabilities=[.75,.75,.75],product=.75**3,mean_log=math.log(.75)),
        lm_example=dict(acoustic=[.6,.4],lm=[.1,.9],weight=.3,
                        fused_unnormalized=[.6*.1**.3,.4*.9**.3])))
    try:torch.zeros(tok.vocab_size).topk(50)
    except RuntimeError as e:result["search"]["original_beam50_error"]=str(e)
    hw.save_json(hw.OUT/"arithmetic.json",result)
    np.savez(hw.OUT/"frontend-examples.npz",waveform=wav[0].numpy(),static=static.numpy(),
             normalized=feature.numpy(),original_delta=unnormalized[1].T.numpy(),
             torchaudio_delta=correct.numpy(),wrong_axis_delta=wrong.numpy())
    print("ARITHMETIC",json.dumps({k:result[k] for k in ["first_recording","first_joint_batch","search"]},ensure_ascii=False))
    return result

def initial_figures():
    r=json.loads((hw.OUT/"arithmetic.json").read_text("utf-8"))
    a=np.load(hw.OUT/"frontend-examples.npz");sr=r["first_recording"]["sample_rate"]
    figures=[]
    fig,axes=plt.subplots(3,1,figsize=(11,9),constrained_layout=True)
    axes[0].plot(np.arange(len(a["waveform"]))/sr,a["waveform"],lw=.7)
    axes[0].set(title="Assignment audio 000001: 127,680 samples at 48 kHz",ylabel="Amplitude")
    centers=np.arange(len(a["static"]))*.01+.0125
    axes[1].imshow(a["static"].T,origin="lower",aspect="auto",
                   extent=[centers[0],centers[-1],-.5,39.5],cmap="magma")
    axes[1].set(title="264 frames x 40 log-mel features",ylabel="Mel filter")
    im=axes[2].imshow(a["normalized"].T,origin="lower",aspect="auto",
                   extent=[centers[0],centers[-1],-.5,119.5],cmap="RdBu_r",vmin=-3,vmax=3)
    axes[2].axhline(39.5,color="black",lw=1);axes[2].axhline(79.5,color="black",lw=1)
    axes[2].set(title="Original Delta + utterance CMVN: 264 x 120",ylabel="Feature index",xlabel="Seconds")
    fig.colorbar(im,ax=axes[2],label="Normalized value",shrink=.8)
    figures.append(save_figure(fig,"01-real-assignment-front-end"))
    fig,axes=plt.subplots(1,2,figsize=(11,3.6),constrained_layout=True)
    x=np.arange(3);axes[0].bar(x-.18,r["delta"]["correct"][2],.36,label="Time axis")
    axes[0].bar(x+.18,r["delta"]["wrong"][2],.36,label="Feature axis")
    axes[0].set(xticks=x,xticklabels=["Feature 0","Feature 1","Feature 2"],
                title="Middle frame of a 5 x 3 example",ylabel="Computed delta");axes[0].legend()
    axes[1].plot(r["delta"]["original_constant_edge"],"o-",label="Original zero padding")
    axes[1].plot(r["delta"]["replicate_constant_edge"],"s--",label="Replicate boundary")
    axes[1].set(title="Constant input, different edge behavior",xlabel="Frame",ylabel="Delta")
    axes[1].legend();figures.append(save_figure(fig,"02-delta-axis-and-boundaries"))
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),constrained_layout=True)
    values=[z["probability"] for z in r["ctc"]["paths"]]
    axes[0].bar(["00 -> empty","0a -> a","a0 -> a","aa -> a"],values,color=["#999999"]+["#287f8e"]*3)
    for i,v in enumerate(values):axes[0].text(i,v+.015,f"{v:.2f}",ha="center")
    axes[0].set(title="Four paths from two frames",ylabel="Path probability",ylim=(0,.62))
    axes[1].bar(["Empty","a"],[.48,.52],color=["#999999","#287f8e"])
    axes[1].set(title="Sum paths with the same collapsed text",ylabel="Text probability",ylim=(0,.62))
    for i,v in enumerate([.48,.52]):axes[1].text(i,v+.015,f"{v:.2f}",ha="center")
    figures.append(save_figure(fig,"03-ctc-paths-and-text"))
    hw.save_json(hw.OUT/"initial-figures.json",figures)
    return figures

@torch.no_grad()
def model_trace():
    d=hw.bundle();row=d["rows"]["dev"][0];model=hw.load_model("joint")
    tok=hw.CharacterTextEncoder(d["vocab"])
    x=row["features"].unsqueeze(0);lens=torch.tensor([len(row["features"])])
    teacher=row["tokens"].unsqueeze(0)
    ctc,elens,att,align,_=model(x,lens,teacher.shape[1],tf_rate=1,teacher=teacher)
    _,_,auto,auto_align,_=model(x,lens,math.ceil(lens.item()*.3))
    short=min(d["rows"]["dev"],key=lambda z:z["feature_frames"])
    long=max(d["rows"]["dev"],key=lambda z:z["feature_frames"])
    enc_single,ls=model.encoder(short["features"].unsqueeze(0),torch.tensor([short["feature_frames"]]))
    pair=torch.nn.utils.rnn.pad_sequence([short["features"],long["features"]],batch_first=True)
    enc_pair,lp=model.encoder(pair,torch.tensor([short["feature_frames"],long["feature_frames"]]))
    valid=int(ls[0]);difference=(enc_single[0,:valid]-enc_pair[0,:valid]).abs()
    np.savez(hw.OUT/"model-trace.npz",attention_teacher=align[0,0].numpy(),
             attention_autoregressive=auto_align[0,0].numpy(),ctc_posterior=ctc[0].exp().numpy(),
             teacher_logits=att[0].numpy(),autoregressive_logits=auto[0].numpy(),
             encoder_single=enc_single[0,:valid].numpy(),encoder_in_padded_batch=enc_pair[0,:valid].numpy())
    result=dict(id=row["id"],truth=row["text"],feature_frames=int(lens[0]),
        encoder_tensor_frames=ctc.shape[1],encoder_valid_frames=int(elens[0]),
        teacher_argmax=tok.decode(att[0].argmax(-1).tolist()),
        autoregressive_argmax=tok.decode(auto[0].argmax(-1).tolist()),
        teacher_steps=teacher.shape[1],autoregressive_steps=auto.shape[1],
        padding_example=dict(short_id=short["id"],long_id=long["id"],
            short_feature_frames=short["feature_frames"],long_feature_frames=long["feature_frames"],
            single_encoder_tensor_frames=enc_single.shape[1],pair_encoder_tensor_frames=enc_pair.shape[1],
            short_encoder_valid_frames=valid,maximum_valid_state_difference=float(difference.max()),
            mean_valid_state_difference=float(difference.mean()),
            single_ctc=tok.decode(model.ctc_layer(enc_single)[0,:valid].argmax(-1).tolist(),ignore_repeat=True),
            padded_batch_ctc=tok.decode(model.ctc_layer(enc_pair)[0,:valid].argmax(-1).tolist(),ignore_repeat=True)))
    hw.save_json(hw.OUT/"model-trace.json",result)
    return result

def source_exports():
    path=hw.OUT/"joint-dev-ctc-greedy.json"
    dec=json.loads(path.read_text("utf-8"))
    ref=hw.OUT/"dev-reference.csv";pred=hw.OUT/"dev-joint-ctc.csv"
    with ref.open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f);w.writerow(["id","answer"]);w.writerows([[r["id"],r["truth"]] for r in dec["rows"]])
    original=hw.ROOT/"sources/code/dlhlp2020-hw1-speech-recognition"
    subprocess.run([sys.executable,"-X","utf8",str(original/"format.py"),
                    str(hw.OUT/"joint-dev-ctc-greedy.tsv"),str(pred)],check=True)
    commands=[("dev-levenshtein","eval_lev.py",ref,pred),
              ("dev-correct-denominator","eval_wer.py",pred,ref),
              ("dev-readme-order","eval_wer.py",ref,pred)]
    outputs={}
    for label,script,first,second in commands:
        r=subprocess.run([sys.executable,"-X","utf8",str(original/script),str(first),str(second)],
                          capture_output=True,text=True,encoding="utf-8",check=True)
        (hw.OUT/("original-"+label+".txt")).write_text(r.stdout,encoding="utf-8")
        outputs[label]=r.stdout
    hw.save_json(hw.OUT/"source-evaluation.json",dict(rows=len(dec["rows"]),
       original_format_csv=pred.relative_to(hw.ROOT).as_posix(),outputs=outputs))
    return outputs

def final_figures():
    figures=json.loads((hw.OUT/"initial-figures.json").read_text("utf-8"))
    ah=json.loads((hw.OUT/"attention-history.json").read_text("utf-8"))
    jh=json.loads((hw.OUT/"joint-history.json").read_text("utf-8"))
    fig,axes=plt.subplots(1,3,figsize=(13,3.5),constrained_layout=True)
    for hist,label in [(ah,"Attention only"),(jh,"Joint CTC + attention")]:
        axes[0].plot([r["step"] for r in hist],[r["attention_loss"] for r in hist],lw=.8,label=label)
        dev=[r for r in hist if "dev_teacher_forced" in r]
        axes[1].plot([r["step"] for r in dev],[r["dev_teacher_forced"][1] for r in dev],"o-",ms=3,label=label)
    dev=[r for r in jh if "dev_teacher_forced" in r]
    axes[2].plot([r["step"] for r in jh],[r["ctc_loss"] for r in jh],lw=.8,label="Train batch")
    axes[2].plot([r["step"] for r in dev],[r["dev_teacher_forced"][2] for r in dev],"o-",ms=3,label="Dev")
    for ax,title in zip(axes,["Training attention CE","Dev teacher-forced CE","Joint model: CTC loss"]):
        ax.set(title=title,xlabel="Adam update",ylabel="Loss");ax.legend(fontsize=8)
    figures.append(save_figure(fig,"04-real-training-curves"))
    names=["attention-dev-beam2-lm0","joint-dev-beam2-lm0","joint-dev-ctc-greedy","attention-dev-beam2-lm0.3"]
    modes=[json.loads((hw.OUT/(n+".json")).read_text("utf-8")) for n in names]
    labels=["Att / beam 2","Joint / Att beam 2","Joint / CTC greedy","Att + LM 0.3 / beam 2"]
    fig,axes=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
    for ax,key,title,mult in [(axes[0],"mean_cer","24 dev utterances: mean CER (%)",100),
                              (axes[1],"mean_edit_distance","24 dev utterances: mean character edits",1)]:
        values=[m["metrics"][key]*mult for m in modes]
        ax.barh(labels,values,color=["#487da1","#529b96","#dc9550","#8b74a8"]);ax.invert_yaxis()
        ax.set_title(title);ax.set_xlim(0,max(values)*1.18)
        for i,v in enumerate(values):ax.text(v+max(values)*.02,i,f"{v:.2f}",va="center")
    figures.append(save_figure(fig,"05-fixed-checkpoints-four-decoders"))
    sweeps=[json.loads((hw.OUT/f"attention-dev-beam{b}-lm0.3-n8.json").read_text("utf-8")) for b in hw.CONFIG["beam_sizes"]]
    plain=json.loads((hw.OUT/"attention-dev-beam2-lm0-n8.json").read_text("utf-8"))
    fig,axes=plt.subplots(1,2,figsize=(11,3.6),constrained_layout=True)
    bs=[r["beam"] for r in sweeps]
    axes[0].plot(bs,[100*r["metrics"]["mean_cer"] for r in sweeps],"o-",label="LM weight 0.3")
    axes[0].axhline(100*plain["metrics"]["mean_cer"],ls="--",color="#888888",label="Beam 2, no LM")
    axes[0].set(title="Same first 8 dev utterances",xlabel="Global beam width",ylabel="Mean CER (%)",xticks=bs);axes[0].legend()
    axes[1].plot(bs,[r["seconds"] for r in sweeps],"o-",color="#cf853f")
    axes[1].set(title="Measured decode time on this CPU",xlabel="Global beam width",ylabel="Seconds",xticks=bs)
    figures.append(save_figure(fig,"06-beam-width-and-error"))
    trace=json.loads((hw.OUT/"model-trace.json").read_text("utf-8"));a=np.load(hw.OUT/"model-trace.npz")
    fig,axes=plt.subplots(3,1,figsize=(11,10),constrained_layout=True)
    vmax=max(a["attention_teacher"].max(),a["attention_autoregressive"].max())
    for ax,key,title in [(axes[0],"attention_teacher","Joint model: reference prefix"),
                          (axes[1],"attention_autoregressive","Same model: its own previous output")]:
        im=ax.imshow(a[key],origin="lower",aspect="auto",cmap="magma",vmin=0,vmax=vmax)
        ax.set(title=title,xlabel="Encoder frame",ylabel="Output step")
    fig.colorbar(im,ax=axes[:2],label="Attention weight",shrink=.7)
    valid=trace["encoder_valid_frames"]
    axes[2].plot(a["ctc_posterior"][:valid,0],label="Blank posterior")
    axes[2].plot(a["ctc_posterior"][:valid,1:].max(1),label="Highest nonblank posterior")
    axes[2].set(title="CTC head on the same utterance",xlabel="Encoder frame",ylabel="Probability",ylim=(0,1.04));axes[2].legend()
    figures.append(save_figure(fig,"07-teacher-prefix-and-generated-prefix"))
    metric=json.loads((hw.OUT/"arithmetic.json").read_text("utf-8"))
    fig,axes=plt.subplots(1,2,figsize=(10,3.6),constrained_layout=True)
    axes[0].bar(["Reference chars = 5","Predicted chars = 2"],[.6,1.5],color=["#287f8e","#c87845"])
    axes[0].set(title="Same 3 edits, a different denominator",ylabel="Character error ratio",ylim=(0,1.7))
    axes[1].bar(["Mean of per-utterance CER","Corpus CER"],[.35,.25],color=["#287f8e","#5a83a0"])
    axes[1].set(title="Errors 1/2 and 2/10",ylabel="Character error ratio",ylim=(0,.42))
    figures.append(save_figure(fig,"08-read-the-metric-denominator"))
    hw.save_json(hw.OUT/"figures.json",figures)
    return figures

def collect_results():
    dataset=json.loads((hw.OUT/"dataset.json").read_text("utf-8"))
    models={}
    for kind in ["attention","joint","lm"]:
        ck=torch.load(hw.OUT/(kind+".pt"),map_location="cpu",weights_only=False)
        models[kind]=dict(steps=ck["step"],parameters=ck["parameters"],final_training=ck["history"][-1])
    names=["attention-dev-beam2-lm0","joint-dev-beam2-lm0","joint-dev-ctc-greedy","attention-dev-beam2-lm0.3"]
    modes={n:json.loads((hw.OUT/(n+".json")).read_text("utf-8")) for n in names}
    sweeps=[json.loads((hw.OUT/f"attention-dev-beam{b}-lm0.3-n8.json").read_text("utf-8")) for b in hw.CONFIG["beam_sizes"]]
    result=dict(config=hw.CONFIG,models=models,dataset=dataset,
      arithmetic=json.loads((hw.OUT/"arithmetic.json").read_text("utf-8")),
      model_trace=json.loads((hw.OUT/"model-trace.json").read_text("utf-8")),
      decoding=modes,beam_sweep=sweeps,
      beam_sweep_no_lm=json.loads((hw.OUT/"attention-dev-beam2-lm0-n8.json").read_text("utf-8")),
      full_test_export=json.loads((hw.OUT/"full-test-export.json").read_text("utf-8")),
      source_evaluation=json.loads((hw.OUT/"source-evaluation.json").read_text("utf-8")),
      figures=json.loads((hw.OUT/"figures.json").read_text("utf-8")))
    hw.save_json(hw.OUT/"results.json",result)
    return result

if __name__=="__main__":
    arithmetic()
    print("FIGURES",initial_figures())
