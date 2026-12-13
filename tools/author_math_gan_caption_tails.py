"""Read GAN caption tails; keep exact audio coverage and supplementary ASR separate."""
from pathlib import Path as _CoursePath
import os as _course_os
if __name__ == '__main__':
    _course_os.chdir(_CoursePath(__file__).resolve().parents[1] / 'course')
import json, subprocess, wave, time
from pathlib import Path
import numpy as np
from faster_whisper import WhisperModel
root=Path(".")
ffmpeg=Path(r"D:\TOBI-Windows-Downloader\tools\ffmpeg.exe")
ranges=[("4OWp0wDu6Xw",2300.0,2348.025034),("jNY1WBb8l4U",2480.0,2799.978231)]
model=None
all_records=[]
for vid,start,end in ranges:
    out=Path("../.qa/asr-audio")/f"{vid}-tail.wav"
    out.parent.mkdir(parents=True,exist_ok=True)
    if not out.exists():
        subprocess.run([str(ffmpeg),"-v","error","-ss",str(start),"-i",str(Path("sources/video")/f"{vid}.mp4"),"-t",str(end-start),"-ac","1","-ar","16000","-c:a","pcm_s16le","-y",str(out)],check=True)
    with wave.open(str(out),"rb") as f:
        sr=f.getframerate()
        audio=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(np.float32)/32768.0
    blocks=[]
    for i in range(0,len(audio),2*sr):
        a=audio[i:i+2*sr]
        blocks.append({"start":start+i/sr,"end":start+(i+len(a))/sr,"rms":float(np.sqrt(np.mean(a*a))),"peak":float(np.max(np.abs(a)))})
    active=np.flatnonzero(np.abs(audio)>0.002)
    last_active=(int(active[-1])+1)/sr if len(active) else 0
    trim_end=min(len(audio)/sr,last_active+2)
    if model is None: model=WhisperModel("small",device="cpu",compute_type="int8",cpu_threads=2,download_root="../.qa/asr-models")
    segments,info=model.transcribe(audio[:int(trim_end*sr)],language="zh",beam_size=5,condition_on_previous_text=False,vad_filter=False)
    cues=[]
    for seg in segments:
        cues.append({"start":start+seg.start,"end":start+seg.end,"text":seg.text.strip(),"avg_logprob":seg.avg_logprob,"no_speech_prob":seg.no_speech_prob})
    record={"video_id":vid,"source_type":"local_asr_caption_tail_supplement","reviewed":False,"requested_range":[start,end],"audio_seconds":len(audio)/sr,"last_sample_over_0_002":start+last_active,"asr_range":[start,start+trim_end],"model":"small","compute_type":"int8","cpu_threads":2,"condition_on_previous_text":False,"vad_filter":False,"audio_path":out.as_posix(),"two_second_audio_blocks":blocks,"cues":cues}
    target=Path("sources/transcripts/rechecks")/f"{vid}-caption-tail.json"
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf-8")
    reading=Path("sources/notes")/f"author-math-gan-tail-{vid}.txt"
    reading.write_text("\n".join(f'{i+1:04d} [{c["start"]:.2f}-{c["end"]:.2f}] {c["text"]}' for i,c in enumerate(cues)),encoding="utf-8")
    brief={"video_id":vid,"path":target.as_posix(),"reading_path":reading.as_posix(),"cue_count":len(cues),"last_active":start+last_active,"actual_audio_end":start+len(audio)/sr,"last_cue":cues[-1] if cues else None}
    all_records.append(brief)
    print(json.dumps(brief,ensure_ascii=False),flush=True)
Path("sources/notes/author-math-gan-tail-acquisition.json").write_text(json.dumps(all_records,ensure_ascii=False,indent=2),encoding="utf-8")
