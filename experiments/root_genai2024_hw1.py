"""Recompute GenAI 2024 HW1 from the forty official files.
The two metadata rules are deliberately specified after looking at this set.
Their scores are in-set descriptions, with actual format conversion below.
"""
from pathlib import Path
import argparse,csv,json,subprocess
import numpy as np
from PIL import Image,ImageOps

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"sources/data/root-genai2024-hw1"
DEFAULTS={"normalized_sample_rate":16000,"normalized_image_side":512,
          "sample_rate_threshold":20000,"ai_image_side":512,
          "constant_ai_probability":0.725,
          "ffmpeg":"D:/TOBI-Windows-Downloader/tools/ffmpeg.exe"}
GROUPS={"speech":list(range(1,7)),"singing":list(range(7,10)),
        "image":list(range(10,21)),"text":list(range(21,34)),
        "video":list(range(34,41))}

def load_questions():
    with (DATA/"HW1_ground_truth.csv").open(encoding="utf-8-sig",newline="") as f:
        raw=list(csv.reader(f))
    rows=[]
    for q,ratio,label in raw[1:]:
        number=int(q)
        rows.append({"question":number,"student_correct_ratio":float(ratio),
                     "ai":label=="是AI生成的","official_label":label,
                     "modality":next(k for k,v in GROUPS.items() if number in v)})
    return raw[0],rows

def classification(truth,pred):
    truth=np.asarray(truth,dtype=bool);pred=np.asarray(pred,dtype=bool)
    tp=int(np.sum(truth & pred));tn=int(np.sum(~truth & ~pred))
    fp=int(np.sum(~truth & pred));fn=int(np.sum(truth & ~pred))
    ai_recall=tp/(tp+fn) if tp+fn else None
    non_ai_recall=tn/(tn+fp) if tn+fp else None
    balanced=None if ai_recall is None or non_ai_recall is None else (ai_recall+non_ai_recall)/2
    return {"n":len(truth),"tp":tp,"tn":tn,"fp":fp,"fn":fn,
            "accuracy":float(np.mean(truth==pred)),"ai_recall":ai_recall,
            "non_ai_recall":non_ai_recall,"balanced_accuracy":balanced}

def probe(path,ffmpeg):
    exe=str(Path(ffmpeg).with_name("ffprobe.exe"))
    args=[exe,"-v","error","-show_entries",
          "format=duration:stream=codec_type,codec_name,width,height,sample_rate,channels",
          "-of","json",str(path)]
    return json.loads(subprocess.check_output(args))

def run(config=None,out_dir=None):
    cfg={**DEFAULTS,**(config or {})}
    out=Path(out_dir or ROOT/"experiments/output/root-genai2024-hw1")
    out.mkdir(parents=True,exist_ok=True)
    header,rows=load_questions()
    truth=[r["ai"] for r in rows]
    ai=[r["student_correct_ratio"] for r in rows if r["ai"]]
    non=[r["student_correct_ratio"] for r in rows if not r["ai"]]
    summary={"questions":len(rows),"ai":sum(truth),"non_ai":len(rows)-sum(truth),
             "equal_question_mean":float(np.mean([r["student_correct_ratio"] for r in rows])),
             "ai_item_mean":float(np.mean(ai)),"non_ai_item_mean":float(np.mean(non)),
             "equal_class_mean":float((np.mean(ai)+np.mean(non))/2)}
    modalities={}
    for name,ids in GROUPS.items():
        selected=[r for r in rows if r["question"] in ids]
        modalities[name]={"n":len(selected),"ai":sum(r["ai"] for r in selected),
                         "item_mean":float(np.mean([r["student_correct_ratio"] for r in selected]))}
    audio=[];images=[]
    norm=out/"normalized";norm.mkdir(exist_ok=True)
    for r in rows:
        q=r["question"]
        if q<=6:
            source=DATA/"questions"/f"Q{q}.mp3"
            original=probe(source,cfg["ffmpeg"])
            stream=next(s for s in original["streams"] if s["codec_type"]=="audio")
            rate=int(stream["sample_rate"])
            dest=norm/f"Q{q}-{cfg['normalized_sample_rate']}Hz.wav"
            subprocess.run([cfg["ffmpeg"],"-v","error","-y","-i",str(source),
                            "-ac","1","-ar",str(cfg["normalized_sample_rate"]),
                            "-c:a","pcm_s16le",str(dest)],check=True)
            converted=probe(dest,cfg["ffmpeg"])
            new_rate=int(converted["streams"][0]["sample_rate"])
            audio.append({"question":q,"ai":r["ai"],"original_rate":rate,
                          "normalized_rate":new_rate,"original_duration":float(original["format"]["duration"]),
                          "normalized_duration":float(converted["format"]["duration"]),
                          "original_prediction":rate>=cfg["sample_rate_threshold"],
                          "normalized_prediction":new_rate>=cfg["sample_rate_threshold"],
                          "normalized_path":dest.relative_to(ROOT).as_posix()})
        if 10<=q<=20:
            source=next((DATA/"questions").glob(f"Q{q}.*"))
            im=Image.open(source).convert("RGB");size=list(im.size)
            side=cfg["normalized_image_side"]
            padded=ImageOps.pad(im,(side,side),method=Image.Resampling.LANCZOS,color=(245,245,245))
            dest=norm/f"Q{q}-{side}px.png";padded.save(dest)
            new_size=list(Image.open(dest).size)
            images.append({"question":q,"ai":r["ai"],"original_size":size,
                           "normalized_size":new_size,
                           "original_prediction":size==[cfg["ai_image_side"]]*2,
                           "normalized_prediction":new_size==[cfg["ai_image_side"]]*2,
                           "source_path":source.relative_to(ROOT).as_posix(),
                           "normalized_path":dest.relative_to(ROOT).as_posix()})
    rules={}
    for name,items in [("audio",audio),("images",images)]:
        rules[name]={stage:classification([r["ai"] for r in items],
                                         [r[stage+"_prediction"] for r in items])
                     for stage in ["original","normalized"]}
    probabilities=[0,.25,.5,.51,.725,.99,1]
    probability_results=[{"p_ai":p,"brier":float(np.mean((p-np.asarray(truth,dtype=float))**2)),
                          "accuracy":classification(truth,[p>=.5]*len(truth))["accuracy"]}
                         for p in probabilities]
    p=cfg["constant_ai_probability"]
    own={"p_ai":p,"brier":float(np.mean((p-np.asarray(truth,dtype=float))**2)),
         "classification":classification(truth,[p>=.5]*len(truth))}
    result={"config":cfg,"original_csv_header":header,"rows":rows,"summary":summary,
            "modality_summary":modalities,"always_ai":classification(truth,[True]*len(truth)),
            "audio_files":audio,"image_files":images,"metadata_rules":rules,
            "constant_probability_examples":probability_results,"configured_probability":own}
    (out/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    with (out/"answers_template.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f);writer.writerow(["question","predicted_ai","p_ai","reason"])
        for r in rows:writer.writerow([r["question"],"","",""])
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",default=str(ROOT/"experiments/output/root-genai2024-hw1"))
    parser.add_argument("--sample-rate",type=int,default=16000)
    parser.add_argument("--image-side",type=int,default=512)
    parser.add_argument("--p-ai",type=float,default=.725)
    args=parser.parse_args()
    result=run({"normalized_sample_rate":args.sample_rate,"normalized_image_side":args.image_side,
                "constant_ai_probability":args.p_ai},args.out)
    print(json.dumps({k:result[k] for k in ["summary","always_ai","metadata_rules","configured_probability"]},ensure_ascii=False,indent=2))
