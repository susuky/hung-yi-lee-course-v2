"""Read the complete HW6 lecture audio with the existing local Whisper model."""
import json
import subprocess
import time
import wave
import numpy as np
from importlib.metadata import version
from pathlib import Path
from faster_whisper import WhisperModel, BatchedInferencePipeline

ROOT = Path(__file__).resolve().parents[2]
VIDEO = ROOT / "sources/video/morning-imageclass2025-KdoksIDqYV8.mp4"
WAV = ROOT / ".qa/morning-imageclass2025-audio.wav"
OUTPUT = ROOT / "sources/transcripts/morning-imageclass2025-KdoksIDqYV8.asr.json"
if not WAV.exists():
    subprocess.run([
        r"D:\TOBI-Windows-Downloader\tools\ffmpeg.exe",
        "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(VIDEO), "-map", "0:a:0", "-ac", "1",
        "-ar", "16000", "-c:a", "pcm_s16le", str(WAV)
    ], check=True)
prompt = "PyTorch CNN image classification MyGO Ave Mujica JudgeBoi convolution pooling BatchNorm cross entropy train valid test augmentation checkpoint Anon Mutsumi Nyamuchi Rana Sakiko Soyo Taki Tomori Uika Umiri"
started = time.perf_counter()
model = WhisperModel(
    "small", device="cpu", compute_type="int8", cpu_threads=4,
    download_root=str(ROOT / ".qa/asr-models"), local_files_only=True
)
pipeline = BatchedInferencePipeline(model=model)
with wave.open(str(WAV), 'rb') as wav:
    audio = np.frombuffer(wav.readframes(wav.getnframes()), dtype='<i2').astype(np.float32) / 32768.0
segments, info = pipeline.transcribe(
    audio, batch_size=8, beam_size=5, language="zh",
    vad_filter=True, word_timestamps=False, initial_prompt=prompt
)
data = {
    "video_id": "KdoksIDqYV8",
    "url": "https://www.youtube.com/watch?v=KdoksIDqYV8",
    "source_type": "local_asr", "method": "faster-whisper",
    "version": version("faster-whisper"),
    "model": "small", "device": "cpu", "compute_type": "int8",
    "language": info.language, "duration": info.duration,
    "duration_after_vad": info.duration_after_vad,
    "initial_prompt": prompt,
    "source_media": str(VIDEO.relative_to(ROOT)).replace("\\", "/"),
    "complete": False, "reviewed": False, "cues": []
}
for segment in segments:
    data["cues"].append({"start": float(segment.start), "end": float(segment.end), "text": segment.text.strip()})
    if len(data["cues"]) % 25 == 0:
        OUTPUT.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"cues": len(data["cues"]), "through_seconds": segment.end}), flush=True)
data["complete"] = True
data["cue_count"] = len(data["cues"])
data["elapsed_seconds"] = time.perf_counter() - started
OUTPUT.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({"complete": True, "cues": data["cue_count"], "seconds": data["elapsed_seconds"]}), flush=True)
