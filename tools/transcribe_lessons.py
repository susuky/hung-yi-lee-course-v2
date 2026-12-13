"""為無公開字幕的課程保存本機 ASR，預設使用 CUDA / float16。
執行：.qa/asr-env/Scripts/python.exe scripts/transcribe_lessons.py VIDEO_ID ...
未完成的字幕會從最後一筆 cue 的 end 接續。完成後需通讀並對照原圖。
Windows GPU 依賴：
.qa/asr-env/Scripts/python.exe -m pip install nvidia-cublas-cu12 nvidia-cuda-runtime-cu12 "nvidia-cudnn-cu12>=9,<10"
"""
from pathlib import Path as _CoursePath
import os as _course_os
if __name__ == '__main__':
    _course_os.chdir(_CoursePath(__file__).resolve().parents[1] / 'course')
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import subprocess
import wave

import numpy as np
from faster_whisper import WhisperModel, BatchedInferencePipeline


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def windows_cuda_libraries():
    """將本 Python 環境已安裝的 NVIDIA wheels 加入本程序 DLL 搜尋路徑。"""
    if os.name != "nt":
        return []
    root = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    directories = [root / package / "bin" for package in ("cublas", "cudnn", "cuda_runtime", "cuda_nvrtc")]
    directories = [directory for directory in directories if directory.is_dir()]
    if directories:
        os.environ["PATH"] = os.pathsep.join(map(str, directories)) + os.pathsep + os.environ.get("PATH", "")
    return [os.add_dll_directory(str(directory)) for directory in directories]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("videos", nargs="+")
    parser.add_argument("--model", default="medium")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--compute-type", default="float16")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--initial-prompt", default="")
    args = parser.parse_args()
    dll_handles = windows_cuda_libraries() if args.device == "cuda" else []
    print(json.dumps({
        "phase": "loading_model", "model": args.model,
        "device": args.device, "compute_type": args.compute_type
    }), flush=True)
    model = WhisperModel(
        args.model, device=args.device, compute_type=args.compute_type,
        cpu_threads=args.threads, download_root="../.qa/asr-models"
    )
    print(json.dumps({
        "phase": "model_loaded", "device": model.model.device,
        "compute_type": model.model.compute_type
    }), flush=True)
    pipeline = BatchedInferencePipeline(model=model)
    for video_id in args.videos:
        output = Path("sources/transcripts") / f"{video_id}.asr.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        previous = None
        if output.exists():
            previous = json.loads(output.read_text(encoding="utf-8"))
            if previous.get("complete"):
                print(json.dumps({
                    "video_id": video_id, "phase": "already_complete",
                    "cues": previous.get("cue_count")
                }), flush=True)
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
        duration = len(audio) / 16000
        data = previous or {
            "video_id": video_id,
            "url": f"https://www.youtube.com/watch?v={video_id}",
            "source_type": "local_asr",
            "method": "faster-whisper",
            "model": args.model,
            "source_media": source.as_posix(),
            "complete": False,
            "reviewed": False,
            "cue_count": 0,
            "cues": [],
        }
        prior_count = len(data["cues"])
        resume_seconds = data["cues"][-1]["end"] if prior_count else 0.0
        runs = data.setdefault("transcription_runs", [])
        if prior_count and not runs:
            runs.append({
                "model": data.get("model"),
                "device": data.get("device"),
                "compute_type": data.get("compute_type"),
                "start": 0.0,
                "end": resume_seconds,
                "first_cue": 1,
                "last_cue": prior_count,
                "status": "checkpoint_preserved",
            })
        run = {
            "model": args.model,
            "device": model.model.device,
            "compute_type": model.model.compute_type,
            "batch_size": args.batch_size,
            "start": resume_seconds,
            "end": resume_seconds,
            "first_cue": prior_count + 1,
            "last_cue": prior_count,
            "status": "running",
        }
        runs.append(run)
        devices = {item["device"] for item in runs}
        precisions = {item["compute_type"] for item in runs}
        data["device"] = next(iter(devices)) if len(devices) == 1 else "mixed"
        data["compute_type"] = next(iter(precisions)) if len(precisions) == 1 else "mixed"
        data["duration"] = duration
        data["complete"] = False
        data["reviewed"] = False
        print(json.dumps({
            "video_id": video_id, "phase": "transcribing",
            "path": source.as_posix(), "resume_seconds": resume_seconds,
            "preserved_cues": prior_count, "device": model.model.device,
            "compute_type": model.model.compute_type,
        }), flush=True)
        remaining_audio = audio[round(resume_seconds * 16000):]
        segments, info = pipeline.transcribe(
            remaining_audio, batch_size=args.batch_size, beam_size=5,
            vad_filter=True, word_timestamps=False,
            language=data.get("language"),
            initial_prompt=args.initial_prompt or None
        )
        data["language"] = info.language
        data["language_probability"] = info.language_probability
        run["duration_after_vad"] = info.duration_after_vad
        if not prior_count:
            data["duration_after_vad"] = info.duration_after_vad
        save(output, data)
        for segment in segments:
            end = round(resume_seconds + segment.end, 3)
            data["cues"].append({
                "start": round(resume_seconds + segment.start, 3),
                "end": end,
                "text": segment.text.strip(),
                "avg_logprob": segment.avg_logprob,
                "no_speech_prob": segment.no_speech_prob,
            })
            run["end"] = end
            run["last_cue"] = len(data["cues"])
            if len(data["cues"]) % 40 == 0:
                data["cue_count"] = len(data["cues"])
                run["elapsed_seconds"] = round(time.monotonic() - started, 1)
                save(output, data)
                print(json.dumps({
                    "video_id": video_id, "cues": data["cue_count"],
                    "through_seconds": end, "elapsed_seconds": run["elapsed_seconds"],
                    "device": model.model.device,
                }), flush=True)
        data["cue_count"] = len(data["cues"])
        data["complete"] = True
        data["first_caption"] = data["cues"][0]["start"] if data["cues"] else None
        data["last_caption"] = data["cues"][-1]["end"] if data["cues"] else None
        data["completed_at"] = datetime.now(timezone.utc).isoformat()
        data["elapsed_seconds"] = round(time.monotonic() - started, 1)
        data["elapsed_seconds_scope"] = "latest_run"
        run["elapsed_seconds"] = data["elapsed_seconds"]
        run["status"] = "complete"
        run["source_end"] = duration
        save(output, data)
        print(json.dumps({
            "video_id": video_id, "phase": "complete", "cues": data["cue_count"],
            "last_caption": data["last_caption"],
            "elapsed_seconds": data["elapsed_seconds"], "device": model.model.device,
        }), flush=True)


if __name__ == "__main__":
    main()
