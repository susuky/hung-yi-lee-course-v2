"""2025 HW10: run the provided Mimi exercises on CPU; no CSM weight loading.
The audio and shuffled codes come from the official HW10 Colab.
Common 1790-utterance embeddings are reused from morning-spokenlm2026-full.
"""
from pathlib import Path
import argparse, itertools, json, math, subprocess, sys, time, wave
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".qa/morning-spokenlm2026-deps"))
import numpy as np
import torch
import transformers
from transformers import AutoFeatureExtractor, MimiModel

FFMPEG = r"D:\TOBI-Windows-Downloader\tools\ffmpeg.exe"
DATA = ROOT / "sources/data/morning-speechgen2025"
OUT = ROOT / "experiments/output/morning-speechgen2025"
AUDIO = ROOT / "assets/audio/morning-speechgen2025"
MODEL_CACHE = ROOT / ".qa/morning-spokenlm2026-models"

def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

def read_audio(path, sample_rate=24000, channels=1):
    command = [FFMPEG, "-hide_banner", "-loglevel", "error", "-i", str(path),
               "-vn", "-ac", str(channels), "-ar", str(sample_rate),
               "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"]
    raw = subprocess.run(command, check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype="<f4").copy()

def write_audio(path, array):
    array = np.asarray(array, dtype=np.float32).reshape(-1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
        w.writeframes(np.rint(np.clip(array, -1, 1) * 32767).astype("<i2").tobytes())

def codebook(model, layer):
    q = model.quantizer
    return (q.semantic_residual_vector_quantizer.layers[0].codebook.embed if layer == 0
            else q.acoustic_residual_vector_quantizer.layers[layer - 1].codebook.embed)

def encode(model, extractor, signal, layers):
    inputs = extractor(signal, sampling_rate=24000, return_tensors="pt")
    with torch.inference_mode():
        return model.encode(inputs["input_values"], num_quantizers=layers).audio_codes

def decode(model, tokens):
    with torch.inference_mode():
        return model.decode(tokens).audio_values.squeeze().cpu().numpy()

def audio_stats(signal):
    return {"samples": int(signal.size), "seconds": signal.size / 24000,
            "rms": float(np.sqrt(np.mean(signal.astype(np.float64) ** 2))),
            "peak": float(np.max(np.abs(signal)))}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    OUT.mkdir(parents=True, exist_ok=True); AUDIO.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    result = {"versions": {"torch": str(torch.__version__), "transformers": transformers.__version__,
              "numpy": np.__version__}, "device": "cpu", "threads": args.threads,
              "source_notebook": "sources/code/morning-speechgen2025-official.ipynb",
              "model": "kyutai/mimi", "model_cache_only": True,
              "sample_rate": 24000, "new_csm_generation": False}
    signals, inventory = {}, []
    for path in sorted((DATA / "audiofiles").glob("*.wav")):
        with wave.open(str(path)) as w:
            sr, channels = w.getframerate(), w.getnchannels()
            header_frames = w.getnframes()
        native = read_audio(path, sr, channels)
        signal = read_audio(path)
        signals[path.stem] = signal
        dest = AUDIO / (path.stem + "-original-24k.wav")
        write_audio(dest, signal)
        inventory.append({"file": str(path.relative_to(ROOT)), "native_rate": sr,
                          "native_channels": channels, "header_frames": header_frames,
                          "actual_native_frames": int(native.size // channels),
                          "actual_native_seconds": native.size / channels / sr,
                          "normalized": audio_stats(signal),
                          "playback": str(dest.relative_to(ROOT))})
    result["audio_inventory"] = inventory
    save_json(OUT / "audio-inventory.json", inventory)
    print("actual audio inventory saved", flush=True)
    model = MimiModel.from_pretrained("kyutai/mimi", cache_dir=str(MODEL_CACHE),
                                     local_files_only=True).eval()
    extractor = AutoFeatureExtractor.from_pretrained("kyutai/mimi", cache_dir=str(MODEL_CACHE),
                                                     local_files_only=True)
    result["codec"] = {"sample_rate": extractor.sampling_rate,
                       "frame_rate": model.config.frame_rate,
                       "codebook_size": model.config.codebook_size}
    shapes = []
    for seconds in [2, 4, 8]:
        tokens = encode(model, extractor, signals[f"{seconds}sAudio"], 32)
        np.save(OUT / f"tokens-{seconds}s.npy", tokens.numpy())
        shapes.append({"seconds": seconds, "samples": len(signals[f"{seconds}sAudio"]),
                       "shape": list(tokens.shape), "dtype": str(tokens.dtype),
                       "first_layer_first_10": tokens[0, 0, :10].tolist()})
    result["shapes"] = shapes
    result["embedding_2047"] = {str(layer): codebook(model, layer)[2047, :5].tolist()
                                 for layer in [0, 1, 6, 16, 31]}
    save_json(OUT / "results.json", result)
    reconstruction = []
    for name in ["English_speech", "Chinese_speech", "laughter", "music"]:
        tokens = encode(model, extractor, signals[name], 8)
        decoded = decode(model, tokens)
        dest = AUDIO / f"{name}-q8.wav"; write_audio(dest, decoded)
        np.save(OUT / f"{name}-q8-tokens.npy", tokens.numpy())
        reconstruction.append({"name": name, "token_shape": list(tokens.shape),
                               "input_samples": len(signals[name]), "decoded": audio_stats(decoded),
                               "tail_samples": len(decoded)-len(signals[name]),
                               "playback": str(dest.relative_to(ROOT))})
    result["reconstruction"] = reconstruction
    save_json(OUT / "results.json", result)
    alice = encode(model, extractor, signals["Alice"], 8)
    james = encode(model, extractor, signals["James"], 8)
    np.save(OUT / "Alice-q8-tokens.npy", alice.numpy())
    np.save(OUT / "James-q8-tokens.npy", james.numpy())
    original_shapes = {"Alice": list(alice.shape), "James": list(james.shape)}
    time_frames = max(alice.shape[-1], james.shape[-1])
    def repeat_last(tokens):
        return torch.cat([tokens, tokens[..., -1:].repeat(1, 1, time_frames-tokens.shape[-1])], dim=-1)
    alice, james = repeat_last(alice), repeat_last(james)
    mixed = []
    for split in range(9):
        tokens = torch.cat([alice[:, :split, :], james[:, split:, :]], dim=1)
        decoded = decode(model, tokens); dest = AUDIO / f"mix-{split}.wav"
        write_audio(dest, decoded); np.save(OUT / f"mix-{split}-tokens.npy", tokens.numpy())
        mixed.append({"split": split, "alice_layers": list(range(split)),
                      "james_layers": list(range(split, 8)), "shape": list(tokens.shape),
                      "decoded": audio_stats(decoded), "playback": str(dest.relative_to(ROOT))})
    result["mixing"] = {"source_shapes": original_shapes, "alignment": "repeat last frame if shorter",
                        "variants": mixed}
    save_json(OUT / "results.json", result)
    shuffled = torch.load(DATA / "audiofiles/audio_tokens_shuffled.pt",
                          map_location="cpu", weights_only=True)
    np.save(OUT / "puzzle-shuffled.npy", shuffled.numpy())
    puzzle = []
    for order in itertools.permutations(range(4)):
        tokens = shuffled.index_select(1, torch.tensor(order))
        decoded = decode(model, tokens); key = "".join(map(str, order))
        dest = AUDIO / f"puzzle-{key}.wav"; write_audio(dest, decoded)
        puzzle.append({"order": list(order), "decoded": audio_stats(decoded),
                       "playback": str(dest.relative_to(ROOT))})
        print("puzzle", key, flush=True)
    result["puzzle"] = {"shuffled_shape": list(shuffled.shape),
                        "first_ten_each_layer": shuffled[0, :, :10].tolist(),
                        "permutations": puzzle}
    save_json(OUT / "results.json", result)
    contexts = []
    for name, speaker in [("Emily", "0"), ("Jason", "1")]:
        tokens = encode(model, extractor, signals[name], 32)
        np.save(OUT / f"{name}-context-tokens.npy", tokens.numpy())
        contexts.append({"name": name, "speaker": speaker, "samples": len(signals[name]),
                         "seconds": len(signals[name])/24000, "shape": list(tokens.shape),
                         "frames_plus_audio_eos": tokens.shape[-1] + 1})
    result["csm_context_only"] = {"segments": contexts,
        "input_values_cutoffs": np.cumsum([x["samples"] for x in contexts]).tolist(),
        "pdf_p36_target": {"speaker": "0", "text": "Do you know that you were generated by AI?"},
        "downloaded_notebook_target": {"speaker": "1", "text": "You can test with any sentence here"},
        "note": "Only the context codec is run. CSM language model weights are not loaded."}
    old = ROOT / "experiments/output/morning-spokenlm2026-full"
    selection = json.loads((old / "emotion-selection.json").read_text(encoding="utf-8"))
    names = {str(p.relative_to(DATA / "emotion_audio")).replace("\\", "/")
             for p in (DATA / "emotion_audio").rglob("*.wav")}
    used = {x["file"] for x in selection["selected"]}
    result["reused_emotion_features"] = {"source": str(old.relative_to(ROOT)),
        "current_audio_files": len(names), "previous_selected": len(used),
        "current_names_missing_from_previous": sorted(names-used),
        "previous_names_missing_from_current": sorted(used-names),
        "plot_results": json.loads((old / "plot-results.json").read_text(encoding="utf-8"))}
    result["elapsed_seconds"] = time.perf_counter()-start
    save_json(OUT / "results.json", result)
    print(json.dumps({"elapsed_seconds": result["elapsed_seconds"],
                      "shapes": shapes, "embedding_2047_layer0": result["embedding_2047"]["0"],
                      "context": result["csm_context_only"],
                      "emotion_files": len(names)}, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
