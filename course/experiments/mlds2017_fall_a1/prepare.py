"""Prepare the licensed NLTK TIMIT sample with explicit frame conventions."""
from pathlib import Path
import argparse, collections, json, shutil, wave, zipfile, urllib.request
import numpy as np
from python_speech_features import mfcc, fbank, delta
from core import ROOT, read_maps, IGNORE

DEV={"dr2-faem0","dr6-mbma1"}
TEST={"dr3-madc0","dr7-fblv0"}

def features(signal):
    # Keep complete 25 ms windows only. This matches all 128 observed original label lengths.
    frame_count=1+(len(signal)-400)//160
    trimmed=signal[:400+(frame_count-1)*160].astype(np.float64)
    common=dict(samplerate=16000,winlen=.025,winstep=.01,nfilt=23,nfft=512,preemph=.97,winfunc=np.hamming)
    m=mfcc(trimmed,numcep=13,ceplifter=22,appendEnergy=True,**common)
    f=np.log(fbank(trimmed,**common)[0])
    def stack(a):
        d=delta(a,2)
        return np.concatenate([a,d,delta(d,2)],axis=1).astype(np.float32)
    return stack(m),stack(f)

def prepare(data_root,output):
    data_root=Path(data_root);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if not data_root.exists():
        archive=output/"timit-nltk-sample.zip"
        if not archive.exists():
            urllib.request.urlretrieve("https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/timit.zip",archive)
        with zipfile.ZipFile(archive) as z:z.extractall(output/"raw")
        data_root=output/"raw/timit"
    phones,reduction,char=read_maps(); index={p:i for i,p in enumerate(phones)}
    mapping={}
    for line in (ROOT/"maps/phones.60-48-39.map").read_text().splitlines():
        row=line.split()
        if row:mapping[row[0]]=row[1] if len(row)>1 else None
    arrays={};records=[];full_wavs=sorted(data_root.glob("*/*.wav"))
    for wav_path in full_wavs:
        if wav_path.stem in {"sa1","sa2"}:continue
        with wave.open(str(wav_path),"rb") as wav:
            assert (wav.getframerate(),wav.getnchannels(),wav.getsampwidth())==(16000,1,2)
            signal=np.frombuffer(wav.readframes(wav.getnframes()),dtype="<i2")
        m,f=features(signal)
        segments=[(int(a),int(b),p) for a,b,p in (line.split() for line in wav_path.with_suffix(".phn").read_text().splitlines())]
        ends=np.array([b for a,b,p in segments])
        centers=200+160*np.arange(len(m))
        segment_indices=np.searchsorted(ends,centers,side="right")
        raw=[segments[i][2] if i<len(segments) else None for i in segment_indices]
        y=np.array([index[mapping[p]] if p is not None and mapping[p] is not None else IGNORE for p in raw],dtype=np.int16)
        speaker=wav_path.parent.name
        split="dev" if speaker in DEV else "test" if speaker in TEST else "train"
        uid=speaker.split("-")[1]+"_"+wav_path.stem;key="u"+str(len(records)).zfill(3)
        sentence=" ".join(wav_path.with_suffix(".txt").read_text().strip().split()[2:])
        record={"id":uid,"key":key,"speaker":speaker,"split":split,"frames":len(m),
                "samples":len(signal),"scored_frames":int((y!=IGNORE).sum()),"q_frames":sum(p=="q" for p in raw),"unannotated_frames":sum(p is None for p in raw),"annotation_end":segments[-1][1],
                "sentence":sentence,"source_wav":wav_path.relative_to(data_root).as_posix()}
        arrays[key+"_mfcc"]=m; arrays[key+"_fbank"]=f;arrays[key+"_y"]=y;records.append(record)
    normalization={}
    for feature in ["mfcc","fbank"]:
        training=np.concatenate([arrays[r["key"]+"_"+feature] for r in records if r["split"]=="train"])
        normalization[feature]={"mean":training.mean(0,dtype=np.float64).astype(np.float32).tolist(),
                                "std":training.std(0,dtype=np.float64).clip(1e-6).astype(np.float32).tolist()}
    np.savez_compressed(output/"features.npz",**arrays)
    report={"source":"NLTK TIMIT Corpus Sample","source_url":"https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/timit.zip",
            "full_recordings":len(full_wavs),"excluded_sentences":["sa1","sa2"],
            "reason_excluded":"These two sentence texts are shared by all 16 speakers.",
            "feature_parameters":{"sample_rate":16000,"window_samples":400,"hop_samples":160,
                "window":"numpy.hamming","nfilt":23,"nfft":512,"preemph":.97,"mfcc_static":13,
                "mfcc_lifter":22,"replace_c0_with_log_energy":True,"delta_radius":2,
                "tail":"discard incomplete window","label":"phone interval containing frame center; q and centers beyond annotation end are ignored for frame loss/accuracy"},
            "split_counts":dict(collections.Counter(r["split"] for r in records)),
            "split_speakers":{s:sorted({r["speaker"] for r in records if r["split"]==s}) for s in ["train","dev","test"]},
            "split_frames":{s:sum(r["frames"] for r in records if r["split"]==s) for s in ["train","dev","test"]},
            "split_scored_frames":{s:sum(r["scored_frames"] for r in records if r["split"]==s) for s in ["train","dev","test"]},
            "records":records,"normalization":normalization}
    (output/"data.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    shutil.copy2(data_root/"README",output/"TIMIT-LICENSE-README.txt")
    print(json.dumps({k:report[k] for k in ["full_recordings","split_counts","split_speakers","split_frames","split_scored_frames"]}),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data-root",default=str(ROOT/"data/raw/timit"))
    parser.add_argument("--output",default=str(ROOT/"data"))
    args=parser.parse_args();prepare(args.data_root,args.output)
