"""Read saved FSDD runs; compute interpretable examples without retraining."""
from pathlib import Path
import json,wave,shutil
import numpy as np
from dlhlp_course_guide2020 import ROOT,OUT,SEED,KNOWN,read_wave,dump,load
AUDIO=ROOT/"assets/audio/dlhlp-course-guide-2020"
def softmax(z):
    z=np.asarray(z,dtype=np.float64);z=z-z.max(axis=-1,keepdims=True)
    p=np.exp(z);return p/p.sum(axis=-1,keepdims=True)
def write_audio(path,x):
    path.parent.mkdir(parents=True,exist_ok=True)
    a=np.clip(np.rint(x*32768),-32768,32767).astype("<i2")
    with wave.open(str(path),"wb")as f:
        f.setnchannels(1);f.setsampwidth(2);f.setframerate(8000);f.writeframes(a.tobytes())
    return a.astype(np.float64)/32768
def levenshtein(reference,hypothesis):
    n,m=len(reference),len(hypothesis);d=np.zeros((n+1,m+1),dtype=int)
    d[:,0]=np.arange(n+1);d[0,:]=np.arange(m+1)
    for i in range(1,n+1):
        for j in range(1,m+1):
            d[i,j]=min(d[i-1,j]+1,d[i,j-1]+1,d[i-1,j-1]+(reference[i-1]!=hypothesis[j-1]))
    return dict(reference=reference,hypothesis=hypothesis,edits=int(d[n,m]),reference_tokens=n,wer=float(d[n,m]/n),matrix=d.tolist())
def run():
    rows=load("dataset.json")["rows"];features=np.load(OUT/"features.npz")
    digit=np.array([r["digit"]for r in rows]);speaker=np.array([r["speaker_index"]for r in rows])
    conditional={}
    for route,stem in [("initial","initial-known_test"),("digit","digit-best-known_test"),("speaker","speaker-best-known_test")]:
        a=np.load(OUT/(stem+".npz"));ids=a["indices"];h=a["embeddings"].astype(np.float64)
        h/=np.linalg.norm(h,axis=1,keepdims=True);sim=h@h.T;np.fill_diagonal(sim,-np.inf)
        dd=digit[ids];ss=speaker[ids];result={}
        for condition,allowed,label in [("different_speaker",ss[:,None]!=ss[None,:],dd),("different_digit",dd[:,None]!=dd[None,:],ss)]:
            score=np.where(allowed,sim,-np.inf);nearest=score.argmax(1);matched=label==label[nearest]
            result[condition]=dict(queries=len(ids),matched=int(matched.sum()),accuracy=float(matched.mean()),records=[dict(query=rows[int(ids[i])]["file"],nearest=rows[int(ids[j])]["file"],cosine=float(score[i,j]),match=bool(matched[i]))for i,j in enumerate(nearest)])
        conditional[route]=result
    dump("conditional-neighbors.json",conditional)
    kd=np.load(OUT/"digit-best-known_test.npz");ks=np.load(OUT/"speaker-best-known_test.npz");ids=kd["indices"]
    assert np.array_equal(ids,ks["indices"])
    dp=softmax(kd["digit_logits"]);sp=softmax(ks["speaker_logits"])
    candidates=np.flatnonzero((dp.argmax(1)==digit[ids])&(sp.argmax(1)==speaker[ids])&(digit[ids]==7))
    j=int(candidates[0]);gi=int(ids[j]);row=rows[gi];x=read_wave(ROOT/row["path"])
    same=dict(global_index=gi,**row,digit_probabilities=dp[j].tolist(),speaker_probabilities=sp[j].tolist(),
        digit_loss=float(-np.log(dp[j,row["digit"]])),speaker_loss=float(-np.log(sp[j,row["speaker_index"]])))
    same["digit_logits_gradient"]=(dp[j]-np.eye(10)[row["digit"]]).tolist()
    same["speaker_logits_gradient"]=(sp[j]-np.eye(4)[row["speaker_index"]]).tolist()
    AUDIO.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/row["path"],AUDIO/"same-recording.wav")
    same["audio"]=(AUDIO/"same-recording.wav").relative_to(ROOT).as_posix()
    all_neigh=load("embedding-neighbors.json")["digit"]["records"]
    misleading=next(r for r in all_neigh if not r["same_digit"]and r["same_speaker"])
    cross={condition:next(r for r in conditional["digit"][condition]["records"]if r["query"]==misleading["query"])for condition in["different_speaker","different_digit"]}
    example=dict(unrestricted=misleading,conditional=cross)
    unseen=np.load(OUT/"digit-best-unseen_test.npz");ui=unseen["indices"];up=softmax(unseen["digit_logits"])
    wrong=np.flatnonzero(up.argmax(1)!=digit[ui]);uj=int(wrong[np.argmax(up[wrong].max(1))]);ug=int(ui[uj]);ur=rows[ug]
    failure=dict(global_index=ug,**ur,predicted_digit=int(up[uj].argmax()),probabilities=up[uj].tolist())
    ux=read_wave(ROOT/ur["path"]);failure["playback_gain"]=.8/np.max(np.abs(ux));write_audio(AUDIO/"unseen-speaker-error.wav",ux*failure["playback_gain"]);failure["audio"]=(AUDIO/"unseen-speaker-error.wav").relative_to(ROOT).as_posix()
    noise=np.load(OUT/"digit-noise10-known_test.npz");ni=features["noisy_indices"][noise["indices"]]
    assert np.array_equal(ni,ids)
    npb=softmax(noise["digit_logits"]);changed=np.flatnonzero((dp.argmax(1)==digit[ids])&(npb.argmax(1)!=digit[ids]))
    nj=int(changed[np.argmax(npb[changed].max(1))]);ng=int(ids[nj]);nr=rows[ng];clean=read_wave(ROOT/nr["path"])
    rng=np.random.default_rng(SEED+10000+ng);epsilon=rng.normal(size=len(clean));epsilon*=np.sqrt(np.mean(clean**2)/(10*np.mean(epsilon**2)));noisy=clean+epsilon
    gain=min(1.,.99/max(np.max(np.abs(clean)),np.max(np.abs(noisy))))
    saved_clean=write_audio(AUDIO/"noise-probe-clean.wav",gain*clean);saved_noisy=write_audio(AUDIO/"noise-probe-10db.wav",gain*noisy)
    noise_example=dict(global_index=ng,**nr,clean_probabilities=dp[nj].tolist(),noisy_probabilities=npb[nj].tolist(),clean_prediction=int(dp[nj].argmax()),noisy_prediction=int(npb[nj].argmax()),
        snr_db=float(10*np.log10(np.mean(clean**2)/np.mean(epsilon**2))),playback_gain=gain,
        pcm_playback_snr_db=float(10*np.log10(np.mean(saved_clean**2)/np.mean((saved_noisy-saved_clean)**2))),
        clean_audio=(AUDIO/"noise-probe-clean.wav").relative_to(ROOT).as_posix(),noisy_audio=(AUDIO/"noise-probe-10db.wav").relative_to(ROOT).as_posix())
    quant=[]
    for bits in[4,8,16]:
        step=2./2**bits;q=np.clip(np.rint(x/step)*step,-1.,1.-step);mse=float(np.mean((x-q)**2))
        path=AUDIO/("quantized-"+str(bits)+"bit.wav");write_audio(path,q)
        quant.append(dict(bits=bits,levels=2**bits,step=step,mse=mse,snr_db=float(10*np.log10(np.mean(x*x)/mse))if mse else None,
            exact_original=(mse==0),audio=path.relative_to(ROOT).as_posix()))
    per_speaker={}
    for split,stem in[("known_test","digit-best-known_test"),("unseen_test","digit-best-unseen_test")]:
        a=np.load(OUT/(stem+".npz"));ii=a["indices"];pred=a["digit_logits"].argmax(1)
        for name in sorted({rows[int(i)]["speaker"]for i in ii}):
            use=np.array([rows[int(i)]["speaker"]==name for i in ii]);per_speaker[name]=dict(split=split,total=int(use.sum()),correct=int((pred[use]==digit[ii[use]]).sum()),accuracy=float((pred[use]==digit[ii[use]]).mean()))
    ce_logits=np.array([2.,1.,0.]);ce_prob=softmax(ce_logits)
    manual=dict(logits=ce_logits.tolist(),probabilities=ce_prob.tolist(),
       labels={str(k):dict(loss=float(-np.log(ce_prob[k])),gradient=(ce_prob-np.eye(3)[k]).tolist())for k in[0,2]},
       waveform=dict(file=row["file"],sample_rate=8000,samples=len(x),duration_seconds=len(x)/8000,pcm_bits=16,raw_bytes=len(x)*2),
       ten_second_raw_bytes={str(sr):{str(bits):int(sr*10*bits/8)for bits in[8,16]}for sr in[8000,16000]},
       wer_examples=[levenshtein("我 今天 想 喝 咖啡".split(),"我 今天 想 喝 茶".split()),levenshtein(["hello"],["please","say","hello","again"])])
    result=dict(same_recording=same,unseen_failure=failure,noise_example=noise_example,quantization=quant,manual=manual,per_speaker=per_speaker,
       neighbors={route:{condition:{k:v for k,v in value.items()if k!="records"}for condition,value in data.items()}for route,data in conditional.items()},neighbor_counterexample=example,
       audio_source=dict(url="https://github.com/Jakobovski/free-spoken-digit-dataset",license="CC BY-SA 4.0",modifications="Original copies; an explicitly recorded playback gain for the quiet unseen-speaker error; deterministic Gaussian10dB noise; uniform4/8bit quantization saved in16bit WAV containers."))
    dump("mechanisms.json",result);print(json.dumps(result,ensure_ascii=False,indent=2),flush=True);return result
if __name__=="__main__":run()
