import json,time,wave
from pathlib import Path
import numpy as np
from faster_whisper import WhisperModel
ROOT=Path(__file__).resolve().parents[2]
source=json.loads((ROOT/"sources/transcripts/morning-imageclass2025-KdoksIDqYV8.asr.json").read_text(encoding="utf-8"))
with wave.open(str(ROOT/".qa/morning-imageclass2025-audio.wav"),"rb") as f:
 audio=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(np.float32)/32768
model=WhisperModel("small",device="cpu",compute_type="int8",cpu_threads=4,download_root=str(ROOT/".qa/asr-models"),local_files_only=True)
out=ROOT/"sources/transcripts/morning-imageclass2025-KdoksIDqYV8.reread.json"
result={"reason":"First-pass low-information or repeated-prompt segments; local audio reread with no initial prompt.","method":"faster-whisper small int8, unbatched, beam5, temperature0, condition_on_previous_text=False","clips":[],"complete":False}
started=time.perf_counter()
for i,c in enumerate(source["cues"]):
 if len(c["text"])>=100: continue
 a=max(0,c["start"]-2); b=min(len(audio)/16000,c["end"]+2)
 segs,_=model.transcribe(audio[int(a*16000):int(b*16000)],language="zh",beam_size=5,temperature=0,vad_filter=False,condition_on_previous_text=False)
 rows=[{"start":a+s.start,"end":a+s.end,"text":s.text} for s in segs]
 result["clips"].append({"original_cue":i,"start":a,"end":b,"cues":rows})
 out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
 print(json.dumps({"clip":i,"cues":len(rows),"characters":sum(len(x["text"]) for x in rows)}),flush=True)
result["complete"]=True
result["elapsed_seconds"]=time.perf_counter()-started
out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({"complete":True,"clips":len(result["clips"]),"seconds":result["elapsed_seconds"]}),flush=True)
