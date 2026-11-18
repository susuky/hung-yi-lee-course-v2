from pathlib import Path
import json,time,subprocess
import numpy as np
from faster_whisper import WhisperModel
ROOT=Path(__file__).resolve().parents[1]
AUDIO=ROOT/'assets/audio/morning-speechgen2025'
OUT=ROOT/'experiments/output/morning-speechgen2025/asr-results.json'
model=WhisperModel('small',device='cpu',compute_type='int8',cpu_threads=2,download_root=str(ROOT/'.qa/asr-models'),local_files_only=True)
files=[AUDIO/'Alice-original-24k.wav',AUDIO/'James-original-24k.wav']
files+=sorted(AUDIO.glob('mix-*.wav'))+sorted(AUDIO.glob('puzzle-*.wav'))
result={'model':'faster-whisper small','device':'cpu','compute_type':'int8','beam_size':5,'temperature':0.0,'audio':[]}
for path in files:
 start=time.perf_counter()
 raw=subprocess.check_output([r'D:\TOBI-Windows-Downloader\tools\ffmpeg.exe','-v','error','-i',str(path),'-ac','1','-ar','16000','-f','f32le','-'])
 audio=np.frombuffer(raw,dtype=np.float32).copy()
 segments,info=model.transcribe(audio,language='en',beam_size=5,temperature=0.0,vad_filter=True,condition_on_previous_text=False)
 cues=[{'start':s.start,'end':s.end,'text':s.text.strip(),'avg_logprob':s.avg_logprob,'no_speech_prob':s.no_speech_prob} for s in segments]
 row={'file':str(path.relative_to(ROOT)).replace('\\','/'),'text':' '.join(x['text'] for x in cues),'cues':cues,'elapsed_seconds':time.perf_counter()-start}
 result['audio'].append(row)
 OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
 print(path.stem,row['text'],flush=True)
