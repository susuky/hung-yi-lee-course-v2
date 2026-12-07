import json,time,wave
from pathlib import Path
import numpy as np
from faster_whisper import WhisperModel,BatchedInferencePipeline
ROOT=Path(__file__).resolve().parents[2]
OFFSET=12750.0
END=13010.4656875
OUT=ROOT/'sources/transcripts/llm-training-live2025-LJbmRPArBOg.medium-tail-12750.json'
with wave.open(str(ROOT/'.qa/llm-training-live2025-audio.wav'),'rb') as w:
    rate=w.getframerate()
    w.setpos(int(OFFSET*rate))
    audio=np.frombuffer(w.readframes(int((END-OFFSET)*rate)),dtype='<i2').astype(np.float32)/32768
audio=audio-audio.mean()
gain=min(6.0,0.9/max(float(np.max(np.abs(audio))),0.0001))
audio=audio*gain
started=time.perf_counter()
model=WhisperModel('medium',device='cpu',compute_type='int8',cpu_threads=4,download_root=str(ROOT/'.qa/asr-models'),local_files_only=True)
segments,info=BatchedInferencePipeline(model=model).transcribe(audio,batch_size=8,beam_size=5,language='zh',vad_filter=True,initial_prompt=None)
d={'video_id':'LJbmRPArBOg','source_media':'sources/video/llm-training-live2025-LJbmRPArBOg.mp4','source_start_seconds':OFFSET,'source_end_seconds':END,'method':'faster-whisper medium int8 CPU batch8 threads4','initial_prompt':None,'audio_gain':gain,'reason':'Review low-volume post-class discussion, especially closed-set eight-character versus other-category question.','complete':False,'cues':[]}
for s in segments:
    d['cues'].append({'start':OFFSET+float(s.start),'end':OFFSET+float(s.end),'text':s.text.strip()})
    if len(d['cues'])%5==0:
        OUT.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps({'cues':len(d['cues']),'through':OFFSET+s.end}),flush=True)
d['complete']=True
d['elapsed_seconds']=time.perf_counter()-started
OUT.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'complete':True,'cues':len(d['cues']),'elapsed_seconds':d['elapsed_seconds']}),flush=True)
