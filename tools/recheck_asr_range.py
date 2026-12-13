"""重聽ASR中的指定時間段；保留原始全文轉錄並另存修訂片段。"""
from pathlib import Path as _CoursePath
import os as _course_os
if __name__ == '__main__':
    _course_os.chdir(_CoursePath(__file__).resolve().parents[1] / 'course')
import argparse
import json
from pathlib import Path
import wave
import numpy as np
from faster_whisper import WhisperModel

parser = argparse.ArgumentParser()
parser.add_argument("video_id")
parser.add_argument("start", type=float)
parser.add_argument("end", type=float)
args = parser.parse_args()
if not (0 <= args.start < args.end):
    parser.error("需要 0 <= start < end")
path = Path("../.qa/asr-audio") / (args.video_id + ".wav")
with wave.open(str(path), "rb") as wav:
    rate = wav.getframerate()
    assert rate == 16000 and wav.getnchannels() == 1 and wav.getsampwidth() == 2
    wav.setpos(min(int(args.start * rate), wav.getnframes()))
    audio = np.frombuffer(wav.readframes(int((args.end-args.start)*rate)), dtype="<i2").astype(np.float32) / 32768.0
model = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=2, download_root="../.qa/asr-models")
segments, info = model.transcribe(audio, language="zh", beam_size=5, condition_on_previous_text=False, vad_filter=False)
cues = [
    {"start": args.start+s.start, "end": args.start+s.end, "text": s.text.strip(),
     "avg_logprob": s.avg_logprob, "no_speech_prob": s.no_speech_prob}
    for s in segments
]
result = {"video_id": args.video_id, "source_type": "local_asr_recheck",
          "range": [args.start, args.end], "model": "small", "cues": cues}
folder = Path("sources/transcripts/rechecks")
folder.mkdir(parents=True, exist_ok=True)
target = folder / f"{args.video_id}-{int(args.start):06d}-{int(args.end):06d}.json"
target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({"path": target.as_posix(), "cues": cues}, ensure_ascii=False, indent=2))
