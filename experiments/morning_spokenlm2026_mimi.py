"""Reproduce HW10 Mimi token lookup, utterance pooling and audio reconstruction.

Run from the project root with the project PyTorch interpreter.
The official emotion files and four supplied audio clips are the inputs.
"""
from pathlib import Path
import argparse
import json
import math
import random
import subprocess
import sys
import time
import wave

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".qa/morning-spokenlm2026-deps"))
import numpy as np
import torch
from transformers import AutoFeatureExtractor, MimiModel

LAYERS = [0, 6, 16, 31]
EMOTIONS = ["Amused", "Angry", "Disgusted", "Neutral", "Sleepy"]
FFMPEG = r"D:\TOBI-Windows-Downloader\tools\ffmpeg.exe"


def read_audio(path, sampling_rate=24000):
    result = subprocess.run(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-i", str(path),
         "-ac", "1", "-ar", str(sampling_rate), "-f", "f32le", "pipe:1"],
        check=True, capture_output=True,
    )
    return np.frombuffer(result.stdout, dtype="<f4").copy()


def write_audio(path, values, sampling_rate):
    values = np.clip(np.asarray(values), -1, 1)
    pcm = (values * 32767).round().astype("<i2")
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sampling_rate)
        output.writeframes(pcm.tobytes())


def codebook(model, layer):
    if layer == 0:
        return model.quantizer.semantic_residual_vector_quantizer.layers[0].codebook.embed
    return model.quantizer.acoustic_residual_vector_quantizer.layers[layer - 1].codebook.embed


def encode(model, extractor, waveform, quantizers):
    batch = extractor(raw_audio=waveform, sampling_rate=extractor.sampling_rate,
                      return_tensors="pt")
    with torch.inference_mode():
        return model.encode(batch["input_values"], num_quantizers=quantizers).audio_codes


def reconstruct(model, extractor, audio_dir, output, audio_assets):
    records = []
    for name in ["English_speech.wav", "Chinese_speech.wav", "laughter.wav", "music.wav"]:
        path = audio_dir / name
        waveform = read_audio(path, extractor.sampling_rate)
        codes = encode(model, extractor, waveform, 32)
        slug = Path(name).stem.lower()
        original_path = audio_assets / f"{slug}-original.wav"
        write_audio(original_path, waveform, extractor.sampling_rate)
        record = {
            "source_file": str(path.relative_to(ROOT)), "samples": len(waveform),
            "seconds": len(waveform) / extractor.sampling_rate,
            "tokens_shape": list(codes.shape), "token_min": int(codes.min()),
            "token_max": int(codes.max()),
            "original_asset": original_path.relative_to(ROOT).as_posix(),
            "decodes": [],
        }
        for count in [8, 32]:
            started = time.perf_counter()
            with torch.inference_mode():
                decoded = model.decode(codes[:, :count]).audio_values[0, 0].cpu().numpy()
            output_path = audio_assets / f"{slug}-q{count}.wav"
            write_audio(output_path, decoded[:len(waveform)], extractor.sampling_rate)
            record["decodes"].append({
                "quantizers": count, "raw_decoded_samples": len(decoded),
                "saved_samples": min(len(decoded), len(waveform)),
                "decode_seconds_cpu": time.perf_counter() - started,
                "nominal_bits_per_second": 12.5 * count * math.log2(model.config.codebook_size),
                "asset": output_path.relative_to(ROOT).as_posix(),
            })
        if name == "English_speech.wav":
            record["first_eight_indices"] = {
                str(layer): codes[0, layer, :8].tolist() for layer in LAYERS
            }
            np.save(output / "english-codes.npy", codes.cpu().numpy())
        records.append(record)
        print(json.dumps({"audio_done": name, "seconds": record["seconds"],
                          "shape": record["tokens_shape"]}), flush=True)
    return records


def emotion_embeddings(model, extractor, emotion_dir, per_emotion, output):
    rng = random.Random(42)
    selected = []
    counts = {}
    for emotion in EMOTIONS:
        paths = sorted((emotion_dir / f"jenie_{emotion}").glob("*.wav"))
        counts[emotion] = len(paths)
        if per_emotion and len(paths) > per_emotion:
            paths = sorted(rng.sample(paths, per_emotion))
        selected.extend((emotion, path) for path in paths)
    vectors = {str(layer): [] for layer in LAYERS}
    manifest = []
    start = time.perf_counter()
    for index, (emotion, path) in enumerate(selected, 1):
        waveform = read_audio(path, extractor.sampling_rate)
        tokens = encode(model, extractor, waveform, 32)
        row = {}
        with torch.inference_mode():
            for layer in LAYERS:
                embedding = codebook(model, layer)[tokens[:, layer]]
                assert embedding.ndim == 3 and embedding.shape[-1] == 256
                row[str(layer)] = embedding.mean(dim=1)[0].cpu().numpy()
        for layer in LAYERS:
            vectors[str(layer)].append(row[str(layer)])
        manifest.append({"emotion": emotion, "file": path.relative_to(emotion_dir).as_posix(),
                         "seconds": len(waveform) / extractor.sampling_rate,
                         "frames": tokens.shape[-1]})
        if index % 10 == 0 or index == len(selected):
            np.savez_compressed(output / "emotion-vectors.npz",
                                **{f"layer_{layer}": np.asarray(vectors[str(layer)]) for layer in LAYERS})
            (output / "emotion-selection.json").write_text(
                json.dumps({"available_counts": counts, "per_emotion": per_emotion,
                            "selection_seed": 42, "selected": manifest,
                            "complete": index == len(selected)}, ensure_ascii=False, indent=2),
                encoding="utf-8")
            print(json.dumps({"emotion_done": index, "total": len(selected),
                              "elapsed": round(time.perf_counter() - start, 1)}), flush=True)
    return {"available_counts": counts, "selected_count": len(manifest),
            "per_emotion": per_emotion, "elapsed_seconds": time.perf_counter() - start}


def numerical_examples():
    table = np.array([[1.0, 0.0], [0.0, 2.0], [-1.0, 0.0]])
    first, second = np.array([0, 2]), np.array([1, 1])
    assert first.mean() == second.mean()
    first_mean, second_mean = table[first].mean(0), table[second].mean(0)
    assert not np.array_equal(first_mean, second_mean)
    sample = np.array([2.2, -0.7])
    books = [np.array([[0., 0.], [2., 0.]]), np.array([[0., 0.], [0., -1.]])]
    residual = sample.copy()
    reconstruction = np.zeros(2)
    steps = []
    for book in books:
        index = int(((book - residual) ** 2).sum(1).argmin())
        reconstruction += book[index]
        residual = sample - reconstruction
        steps.append({"index": index, "reconstruction": reconstruction.tolist(),
                      "residual": residual.tolist(), "squared_error": float((residual ** 2).sum())})
    assert steps[1]["squared_error"] < steps[0]["squared_error"]
    return {
        "lookup_then_mean": {"codebook": table.tolist(), "first_ids": first.tolist(),
                             "second_ids": second.tolist(), "both_id_means": float(first.mean()),
                             "first_embedding_mean": first_mean.tolist(),
                             "second_embedding_mean": second_mean.tolist()},
        "rvq": {"input": sample.tolist(), "steps": steps},
        "frame_time_ms": 1000 / 12.5, "audio_samples_per_frame": 24000 / 12.5,
        "bitrate_8_codebooks": 12.5 * 8 * 11,
        "bitrate_32_codebooks": 12.5 * 32 * 11,
        "eight_seconds_shapes": {"samples_24k": 8 * 24000, "frames": 8 * 12.5,
                                 "indices_q8": 8 * 12.5 * 8, "indices_q32": 8 * 12.5 * 32},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--emotion-dir", default=".qa/morning-spokenlm2026-source/emotion_audio")
    parser.add_argument("--audio-dir", default=".qa/morning-spokenlm2026-source/audiofiles")
    parser.add_argument("--per-emotion", type=int, default=20, help="0 uses every supplied utterance")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", default="experiments/output/morning-spokenlm2026")
    args = parser.parse_args()
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    audio_assets = ROOT / "assets/audio/morning-spokenlm2026"
    audio_assets.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    cache = ROOT / ".qa/morning-spokenlm2026-models"
    model = MimiModel.from_pretrained("kyutai/mimi", cache_dir=cache).eval()
    extractor = AutoFeatureExtractor.from_pretrained("kyutai/mimi", cache_dir=cache)
    result = {"torch": torch.__version__, "device": "cpu", "sampling_rate": extractor.sampling_rate,
              "codebook_size": model.config.codebook_size, "quantizers": model.config.num_quantizers,
              "selected_codebook_shapes": {str(layer): list(codebook(model, layer).shape) for layer in LAYERS},
              "numerical_examples": numerical_examples()}
    result["audio_reconstruction"] = reconstruct(
        model, extractor, ROOT / args.audio_dir, output, audio_assets)
    (output / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    result["emotion_embeddings"] = emotion_embeddings(
        model, extractor, ROOT / args.emotion_dir, args.per_emotion, output)
    result["completed"] = True
    (output / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"completed": True, "results": str(output / "results.json")}), flush=True)


if __name__ == "__main__":
    main()
