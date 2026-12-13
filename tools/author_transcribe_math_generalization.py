"""為無公開字幕的課程保存本機ASR。完成後仍需人工通讀並對照原圖。
執行：.qa/asr-env/Scripts/python.exe scripts/author_transcribe_math_generalization.py VIDEO_ID ... --threads 2
"""
from pathlib import Path as _CoursePath
import os as _course_os
if __name__ == '__main__':
    _course_os.chdir(_CoursePath(__file__).resolve().parents[1] / 'course')
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import subprocess
import wave

import numpy as np

from faster_whisper import WhisperModel


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("videos", nargs="+")
    parser.add_argument("--model", default="small")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    print(json.dumps({"phase": "loading_model", "model": args.model}), flush=True)
    model = WhisperModel(
        args.model, device="cpu", compute_type="int8",
        cpu_threads=args.threads, download_root="../.qa/asr-models"
    )
    for video_id in args.videos:
        output = Path("sources/transcripts") / f"{video_id}.asr.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            previous = json.loads(output.read_text(encoding="utf-8"))
            if previous.get("complete"):
                print(json.dumps({"video_id": video_id, "phase": "already_complete", "cues": previous.get("cue_count")}), flush=True)
                continue
        paths = [
            Path(folder) / (video_id + extension)
            for folder in ["sources/audio", "sources/video"]
            for extension in [".m4a", ".webm", ".mp3", ".wav", ".mp4", ".mkv"]
        ]
        source = next((p for p in paths if p.exists()), None)
        if source is None:
            print(json.dumps({"video_id": video_id, "error": "no_local_media"}), flush=True)
            continue
        started = time.monotonic()
        print(json.dumps({"video_id": video_id, "phase": "transcribing", "path": source.as_posix()}), flush=True)
        audio_dir = Path("../.qa/asr-audio")
        audio_dir.mkdir(parents=True, exist_ok=True)
        wav_path = audio_dir / (video_id + ".wav")
        if not wav_path.exists():
            subprocess.run([
                r"D:\TOBI-Windows-Downloader\tools\ffmpeg.exe",
                "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(source), "-map", "0:a:0", "-ac", "1",
                "-ar", "16000", "-c:a", "pcm_s16le", str(wav_path),
            ], check=True, timeout=180)
        with wave.open(str(wav_path), "rb") as wav:
            assert wav.getnchannels() == 1 and wav.getframerate() == 16000
            assert wav.getsampwidth() == 2
            audio = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        segments, info = model.transcribe(
            audio, beam_size=5, language="zh",
            vad_filter=True, word_timestamps=False,
            initial_prompt=None, condition_on_previous_text=False
        )
        data = {
            "video_id": video_id,
            "url": f"https://www.youtube.com/watch?v={video_id}",
            "source_type": "local_asr",
            "method": "faster-whisper",
            "inference_mode": "unbatched",
            "initial_prompt": None,
            "condition_on_previous_text": False,
            "cpu_threads": args.threads,
            "model": args.model,
            "compute_type": "int8",
            "device": "cpu",
            "language": info.language,
            "language_probability": info.language_probability,
            "duration": info.duration,
            "duration_after_vad": info.duration_after_vad,
            "source_media": source.as_posix(),
            "complete": False,
            "reviewed": False,
            "cue_count": 0,
            "cues": [],
        }
        save(output, data)
        for segment in segments:
            data["cues"].append({
                "start": segment.start,
                "end": segment.end,
                "text": segment.text.strip(),
                "avg_logprob": segment.avg_logprob,
                "no_speech_prob": segment.no_speech_prob,
            })
            if len(data["cues"]) % 40 == 0:
                data["cue_count"] = len(data["cues"])
                save(output, data)
                print(json.dumps({
                    "video_id": video_id,
                    "cues": data["cue_count"],
                    "through_seconds": round(segment.end, 2),
                    "elapsed_seconds": round(time.monotonic() - started, 1),
                }), flush=True)
        data["cue_count"] = len(data["cues"])
        data["complete"] = True
        data["first_caption"] = data["cues"][0]["start"] if data["cues"] else None
        data["last_caption"] = data["cues"][-1]["end"] if data["cues"] else None
        data["completed_at"] = datetime.now(timezone.utc).isoformat()
        data["elapsed_seconds"] = round(time.monotonic() - started, 1)
        save(output, data)
        print(json.dumps({
            "video_id": video_id, "phase": "complete", "cues": data["cue_count"],
            "last_caption": data["last_caption"], "elapsed_seconds": data["elapsed_seconds"],
        }), flush=True)

    # Read the creator-caption gaps of the long lecture using the same model.
    vid = "WeHM2xpYQpw"
    media = Path("sources/video") / (vid + ".mp4")
    ranges = []
    for start, length in [(0, 26), (3070, 20)]:
        wav_path = Path("../.qa/asr-audio") / f"{vid}-boundary-{start}.wav"
        subprocess.run([
            r"D:\TOBI-Windows-Downloader\tools\ffmpeg.exe",
            "-hide_banner", "-loglevel", "error", "-y", "-ss", str(start),
            "-i", str(media), "-t", str(length), "-map", "0:a:0", "-ac", "1",
            "-ar", "16000", "-c:a", "pcm_s16le", str(wav_path)
        ], check=True, timeout=60)
        with wave.open(str(wav_path), "rb") as wav:
            actual = wav.getnframes() / wav.getframerate()
            audio = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        segments, info = model.transcribe(
            audio, beam_size=5, language="zh", vad_filter=True,
            initial_prompt=None, condition_on_previous_text=False
        )
        cues = [{"start": start+s.start, "end": start+s.end, "text": s.text.strip(),
                 "avg_logprob": s.avg_logprob, "no_speech_prob": s.no_speech_prob}
                for s in segments]
        ranges.append({"start": start, "actual_end": start+actual,
                       "rms": float(np.sqrt(np.mean(audio.astype(np.float64)**2))),
                       "cues": cues})
    record = {"video_id": vid, "source_type": "local_asr_excerpt",
              "method": "faster-whisper small int8 unbatched",
              "scope": "creator subtitle opening and ending gaps with overlap",
              "cpu_threads": args.threads, "initial_prompt": None,
              "condition_on_previous_text": False, "reviewed": False,
              "ranges": ranges}
    boundary_path = Path("sources/notes/author-math-generalization-boundary-asr.json")
    save(boundary_path, record)
    print(json.dumps({"phase": "boundary_complete", "path": boundary_path.as_posix(),
                      "ranges": ranges}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
