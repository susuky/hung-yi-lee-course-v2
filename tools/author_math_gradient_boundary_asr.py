"""Transcribe only audible boundaries around downloaded creator captions."""
from pathlib import Path as _CoursePath
import os as _course_os
if __name__ == '__main__':
    _course_os.chdir(_CoursePath(__file__).resolve().parents[1] / 'course')
import json, subprocess, wave
import numpy as np
from pathlib import Path
from faster_whisper import WhisperModel
ROOT=(Path(__file__).resolve().parents[1] / 'course')
FF=r"D:/TOBI-Windows-Downloader/tools/ffmpeg.exe"
RANGES=[("QW6uINn7uGk",0,28),("QW6uINn7uGk",2017,2024.617506),("zzbr1h9sF54",1838,1858.409070)]
model=WhisperModel("small",device="cpu",compute_type="int8",cpu_threads=2,download_root=str(ROOT.parent / ".qa/asr-models"))
for vid,start,end in RANGES:
    target=ROOT/"sources/transcripts/rechecks"/f"{vid}-boundary-{int(start):06d}-{int(end):06d}.json"
    if target.exists():
        print(json.dumps({"reused":str(target)},ensure_ascii=False),flush=True)
        continue
    wav=ROOT.parent / ".qa/asr-audio"/f"{vid}-boundary-{int(start)}.wav"
    wav.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run([FF,"-hide_banner","-loglevel","error","-ss",str(start),"-t",str(end-start),"-i",str(ROOT/"sources/video"/f"{vid}.mp4"),"-vn","-ar","16000","-ac","1","-y",str(wav)],check=True)
    with wave.open(str(wav), "rb") as f:
        audio=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(np.float32)/32768.0
    segs,info=model.transcribe(audio,language="zh",beam_size=5,condition_on_previous_text=False,vad_filter=False)
    cues=[{"start":start+s.start,"end":start+s.end,"text":s.text.strip(),"avg_logprob":s.avg_logprob,"no_speech_prob":s.no_speech_prob} for s in segs]
    result={"video_id":vid,"source_type":"local_asr_boundary_check","model":"small","compute_type":"int8","cpu_threads":2,"range":[start,end],"reviewed":False,"cues":cues}
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"path":target.relative_to(ROOT).as_posix(),"cues":cues},ensure_ascii=False),flush=True)
