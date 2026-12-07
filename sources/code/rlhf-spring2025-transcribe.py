"""Transcribe the complete spring 2025 HW7 original video using the existing local small model."""
import json,subprocess,time,wave
from pathlib import Path
from importlib.metadata import version
import numpy as np
from faster_whisper import WhisperModel,BatchedInferencePipeline
ROOT=Path(__file__).resolve().parents[2]
VIDEO=ROOT/"sources/video/rlhf-spring2025-ZdqNmFW7ChM.mp4"
WAV=ROOT/".qa/rlhf-spring2025-audio.wav"
OUT=ROOT/"sources/transcripts/rlhf-spring2025-ZdqNmFW7ChM.asr.json"
if not WAV.exists():
    subprocess.run([r"D:\TOBI-Windows-Downloader\tools\ffmpeg.exe","-hide_banner","-loglevel","error","-y","-i",str(VIDEO),"-map","0:a:0","-ac","1","-ar","16000","-c:a","pcm_s16le",str(WAV)],check=True)
started=time.perf_counter()
with wave.open(str(WAV),"rb") as w:
    audio=np.frombuffer(w.readframes(w.getnframes()),dtype="<i2").astype(np.float32)/32768
model=WhisperModel("small",device="cpu",compute_type="int8",cpu_threads=4,download_root=str(ROOT/".qa/asr-models"),local_files_only=True)
segments,info=BatchedInferencePipeline(model=model).transcribe(audio,batch_size=8,beam_size=5,language="zh",vad_filter=True,initial_prompt=None)
d={"video_id":"ZdqNmFW7ChM","url":"https://www.youtube.com/watch?v=ZdqNmFW7ChM","source_media":str(VIDEO.relative_to(ROOT)).replace("\\","/"),"source_type":"local_asr","method":"faster-whisper","version":version("faster-whisper"),"model":"small","device":"cpu","compute_type":"int8","cpu_threads":4,"batch_size":8,"beam_size":5,"vad_filter":True,"initial_prompt":None,"duration":info.duration,"duration_after_vad":info.duration_after_vad,"complete":False,"reviewed":False,"cues":[]}
for s in segments:
    d["cues"].append({"start":float(s.start),"end":float(s.end),"text":s.text.strip()})
    if len(d["cues"])%10==0:
        OUT.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding="utf-8")
        print(json.dumps({"cues":len(d["cues"]),"through_seconds":s.end}),flush=True)
d["complete"]=True
d["cue_count"]=len(d["cues"])
d["elapsed_seconds"]=time.perf_counter()-started
OUT.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({"complete":True,"cues":d["cue_count"],"elapsed_seconds":d["elapsed_seconds"]}),flush=True)
