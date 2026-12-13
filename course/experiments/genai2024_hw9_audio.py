"""使用原版 Whisper 前處理函式，計算指定演講開頭的真實音訊。"""
from pathlib import Path
import ast, json, os, re, subprocess, typing
from functools import lru_cache
import numpy as np
import torch
import torch.nn.functional as F
import genai2024_hw9_mechanics as mechanics
ROOT = mechanics.ROOT

def compute(output):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    source = ROOT / "sources/code/genai2024-hw9/whisper-audio.py"
    ns = dict(np=np, torch=torch, F=F, os=os, lru_cache=lru_cache,
              Optional=typing.Optional, Union=typing.Union,
              exact_div=lambda x,y:x//y, __file__=str(source))
    tree = ast.parse(source.read_text(encoding="utf-8"))
    selected = ast.Module(body=[n for n in tree.body if isinstance(n,(ast.Assign,ast.FunctionDef))],type_ignores=[])
    exec(compile(selected,str(source),"exec"),ns)
    audio_bytes = subprocess.run([
        "D:/TOBI-Windows-Downloader/tools/ffmpeg.exe","-v","error",
        "-i",str(mechanics.AUDIO),"-t","30","-f","s16le","-ac","1",
        "-acodec","pcm_s16le","-ar","16000","-"],capture_output=True,check=True).stdout
    wave = np.frombuffer(audio_bytes,np.int16).astype(np.float32)/32768.0
    wave = ns["pad_or_trim"](wave)
    mel = ns["log_mel_spectrogram"](wave,n_mels=80).numpy()
    np.savez_compressed(output/"audio-first30.npz",wave=wave,mel=mel)
    result = {"audio":mechanics.AUDIO.relative_to(ROOT).as_posix(),
              "source_start_seconds":6204,"clip_start_seconds":0,
              "duration_seconds":len(wave)/16000,"sample_rate":16000,
              "samples":len(wave),"mel_shape":list(mel.shape),
              "fft_samples":ns["N_FFT"],"hop_samples":ns["HOP_LENGTH"],
              "window_ms":1000*ns["N_FFT"]/16000,
              "hop_ms":1000*ns["HOP_LENGTH"]/16000,
              "encoder_time_positions_after_stride2":mel.shape[1]//2,
              "timestamp_step_ms":20,
              "wave_min":float(wave.min()),"wave_max":float(wave.max()),
              "mel_min":float(mel.min()),"mel_max":float(mel.max()),
              "scope":"Pinned official audio.py functions; original assignment first30s; no encoder/decoder weights run in this calculation."}
    (output/"audio-results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return result
