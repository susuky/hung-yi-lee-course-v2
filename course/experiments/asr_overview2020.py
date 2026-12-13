# %% [markdown]
# # 語音辨識第一講：從一段錄音到三個可選答案
# 對照 DLHLP 2020 Speech Recognition (1/7) — Overview。
# 先計算 token 與音框，再用真實 FSDD 錄音做 logmel / MFCC，
# 訓練一個辨識 zero、one、two 的小網路。
# 數值與模型寫入 experiments/output/asr-overview2020；
# 圖片寫入 assets/diagrams/asr-overview-2020。
# 資料：FSDD v1.0.10，Jakobovski 與資料貢獻者，CC BY-SA 4.0。
# 本例自訂「說話者分離」切法：四人訓練、一人驗證、一人測試。
# 官方 README 的切法則是每位說話者 index 0–4 測試、5–49 訓練。
# %%
from pathlib import Path
from functools import lru_cache
from io import BytesIO
import copy, csv, json, math, platform, sys, time, wave
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path.cwd()
if not (ROOT / "content").exists():
    ROOT = ROOT.parent
DATA = ROOT / "sources/datasets/fsdd-v1.0.10/recordings"
OUT = ROOT / "experiments/output/asr-overview2020"
FIG = ROOT / "assets/diagrams/asr-overview-2020"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(1)
torch.manual_seed(2020)
np.set_printoptions(precision=6, suppress=True)
CONFIG = {
    "seed": 2020, "window_ms": 25, "hop_ms": 10,
    "frame_convention": "pad_hop", "mel_filters": 80,
    "cepstral_coefficients": 13, "delta_width": 2,
    "power_floor": 1e-12, "hidden_width": 32,
    "learning_rate": 0.01, "weight_decay": 1e-4, "updates": 500,
    "train_speakers": ["george", "jackson", "lucas", "nicolas"],
    "validation_speakers": ["theo"], "test_speakers": ["yweweler"],
    "digits": [0, 1, 2], "device": "cpu"
}
VERSIONS = {"python": platform.python_version(), "numpy": np.__version__,
            "torch": torch.__version__, "matplotlib": matplotlib.__version__}
START = time.monotonic()
print(VERSIONS)
print(CONFIG)

def save_plot(fig, name):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    buf.seek(0)
    Image.open(buf).convert("RGB").save(FIG / (name + ".webp"), quality=94)
    plt.close(fig)
    if "ipykernel" in sys.modules:
        from IPython.display import Image as NotebookImage, display
        display(NotebookImage(data=buf.getvalue(), format="png"))

# %% [markdown]
# ## 1. 一句話能有幾個 token？
# N 是這句話的 token 數；V 是整套字表可選的種類。
# 以下長度先計一般文字，不加 BOS、EOS 或 padding。
# 兩個英文空白也算 token；中文以單一漢字切開。
# %%
english = "one punch man"
chinese = "一拳超人"
phonemes = "W AH N P AH N CH M AE N".split()
token_examples = {
    "english": {"text": english, "words": english.split(),
                "characters": list(english), "utf8": list(english.encode("utf-8")),
                "word_N": len(english.split()), "character_N": len(english),
                "phoneme_N": len(phonemes), "byte_N": len(english.encode("utf-8"))},
    "chinese": {"text": chinese, "words": ["一拳", "超人"],
                "characters": list(chinese), "utf8": list(chinese.encode("utf-8")),
                "word_N": 2, "character_N": len(chinese),
                "byte_N": len(chinese.encode("utf-8"))},
    "phonemes": phonemes,
    "morphemes": {"unbreakable": ["un", "break", "able"],
                  "rekillable": ["re", "kill", "able"]},
    "拳": {"utf8_decimal": list("拳".encode("utf-8")),
          "utf8_hex": "拳".encode("utf-8").hex(" ")}
}
HIDDEN_FOR_OUTPUT = 128
output_heads = [
    {"unit": name, "V": v, "weight_and_bias": (HIDDEN_FOR_OUTPUT + 1) * v}
    for name, v in [("English lowercase + space", 27), ("UTF-8 bytes", 256),
                    ("Chinese character example", 4000), ("Word example", 100000)]
]
print(json.dumps(token_examples, ensure_ascii=False, indent=2))
print(output_heads)

# %% [markdown]
# ## 2. 一秒鐘究竟是 98、100 還是 101 框？
# valid 只保留完整音框；pad_hop 每隔 10 ms 開一框，尾端補 0；
# centered 把音框中心放在 0、10、20…ms，兩側補 0。
# 後續真實錄音統一使用 pad_hop，並保留原本的 8 kHz 取樣率。
# %%
def frame_signal(signal, sr, convention="pad_hop"):
    length = round(CONFIG["window_ms"] * sr / 1000)
    hop = round(CONFIG["hop_ms"] * sr / 1000)
    if convention == "valid":
        starts = np.arange(0, max(0, len(signal) - length + 1), hop)
    elif convention == "pad_hop":
        starts = np.arange(0, len(signal), hop)
    elif convention == "centered":
        starts = np.arange(0, len(signal) + 1, hop) - length // 2
    else:
        raise ValueError(convention)
    frames = np.zeros((len(starts), length), dtype=np.float64)
    for i, start in enumerate(starts):
        left = max(int(start), 0)
        right = min(int(start) + length, len(signal))
        frames[i, left-start:right-start] = signal[left:right]
    return frames, starts, length, hop

one_second = np.zeros(16000)
framing = {}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
colors = {"valid": "#2459a6", "pad_hop": "#d46524", "centered": "#16846d"}
for row, convention in enumerate(colors):
    frames, starts, length, hop = frame_signal(one_second, 16000, convention)
    framing[convention] = {
        "frames": len(starts), "window_samples": length, "hop_samples": hop,
        "first_start": int(starts[0]), "last_start": int(starts[-1]),
        "last_end_exclusive": int(starts[-1] + length),
        "right_padding_last": max(0, int(starts[-1] + length - len(one_second))),
        "left_padding_first": max(0, -int(starts[0]))
    }
    for ax, selected in zip(axes, [starts[:3], starts[-3:]]):
        for j, s in enumerate(selected):
            ax.broken_barh([(s / 16, length / 16)],
                           (row * 1.5 + j * 0.27, 0.22),
                           color=colors[convention])
        ax.set_yticks([0.36, 1.86, 3.36],
                     [f"{c}: {framing[c]['frames']}" if c in framing else c
                      for c in colors])
        ax.grid(axis="x", alpha=0.2)
axes[0].set_xlim(-15, 50)
axes[0].axvline(0, color="black", lw=1)
axes[0].set_title("First three windows")
axes[1].set_xlim(945, 1020)
axes[1].axvline(1000, color="black", lw=1)
axes[1].set_title("Last three windows")
for ax in axes:
    ax.set_xlabel("Time (ms); signal occupies 0–1000 ms")
    ax.set_ylim(-0.3, 4)
    ax.set_yticks([0.36, 1.86, 3.36],
                 [f"{c}: {framing[c]['frames']} frames" for c in colors])
save_plot(fig, "01-framing-conventions")
print(framing)

# %% [markdown]
# ## 3. 把每一步都寫出來
# 25 ms Hamming window → rFFT → 功率 → 80 個 Mel 三角濾波器 → 自然對數。
# Mel 軸採 HTK 公式；三角形以 Hz 內插，連續峰值為 1，不做面積正規化。
# FFT 長度取不小於音框長度的最小 2 次方。功率除以 FFT 長度，不把單邊頻譜再乘 2。
# DCT-II 使用正交正規化，保留 c0 至 c12；再接 delta 與 delta-delta，合計 39 維。
# 本例省略 pre-emphasis、lifter 與音框能量替換，所有設定都在這一格可讀到。
# %%
def hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)

def mel_to_hz(mel):
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)

@lru_cache(maxsize=None)
def feature_matrices(sr, n_fft, n_mels, n_ceps):
    freq = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    points = mel_to_hz(np.linspace(0, hz_to_mel(sr / 2), n_mels + 2))
    rising = (freq[:, None] - points[:-2]) / (points[1:-1] - points[:-2])
    falling = (points[2:] - freq[:, None]) / (points[2:] - points[1:-1])
    bank = np.maximum(0.0, np.minimum(rising, falling))
    m = np.arange(n_mels)[:, None]
    k = np.arange(n_ceps)[None, :]
    dct = np.cos(np.pi * (m + 0.5) * k / n_mels) * np.sqrt(2.0 / n_mels)
    dct[:, 0] = 1.0 / np.sqrt(n_mels)
    return freq, points, bank, dct

def delta_features(x, width=2):
    padded = np.pad(x, ((width, width), (0, 0)), mode="edge")
    result = np.zeros_like(x)
    for n in range(1, width + 1):
        result += n * (padded[width+n:width+n+len(x)] -
                       padded[width-n:width-n+len(x)])
    return result / (2 * sum(n*n for n in range(1, width + 1)))

def acoustic_features(signal, sr):
    frames, starts, length, hop = frame_signal(signal, sr, CONFIG["frame_convention"])
    n_fft = 1 << (length - 1).bit_length()
    window = np.hamming(length)
    power = np.abs(np.fft.rfft(frames * window, n=n_fft, axis=1)) ** 2 / n_fft
    freq, points, bank, dct = feature_matrices(
        sr, n_fft, CONFIG["mel_filters"], CONFIG["cepstral_coefficients"])
    energies = power @ bank
    logmel = np.log(np.maximum(energies, CONFIG["power_floor"]))
    cepstra = logmel @ dct
    delta = delta_features(cepstra, CONFIG["delta_width"])
    delta2 = delta_features(delta, CONFIG["delta_width"])
    mfcc = np.concatenate([cepstra, delta, delta2], axis=1)
    return {"frames": frames, "starts": starts, "window": window,
            "power": power, "energy": energies, "logmel": logmel,
            "cepstra": cepstra, "mfcc": mfcc, "frequencies": freq,
            "mel_points_hz": points, "bank": bank, "dct": dct,
            "length": length, "hop": hop, "n_fft": n_fft, "sr": sr}

def read_wav(path):
    with wave.open(str(path), "rb") as w:
        sr, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        if channels != 1 or width != 2:
            raise ValueError(f"Expected mono PCM16: {path}")
        signal = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float64)
    return signal / 32768.0, sr

# %% [markdown]
# ## 4. 同一個 zero，四個看法
# 圖的時間軸一致。聲譜圖把各頻率的功率排成一列；logmel 把相鄰頻率匯成 80 個數值。
# MFCC 的橫列改為倒頻譜係數，數值正負不再是某一個頻帶的能量。
# 下方可播放原始錄音；圖與實驗所用的是同一個檔案。
# %%
sample_path = DATA / "0_jackson_0.wav"
signal, sr = read_wav(sample_path)
sample = acoustic_features(signal, sr)
active_frame = int(np.argmax(np.mean(sample["frames"] ** 2, axis=1)))
duration = len(signal) / sr
sample_summary = {
    "file": sample_path.relative_to(ROOT).as_posix(), "sample_rate": sr,
    "sample_count": len(signal), "duration_seconds": duration,
    "frames": len(sample["starts"]), "window_samples": sample["length"],
    "hop_samples": sample["hop"], "n_fft": sample["n_fft"],
    "frequency_bins": len(sample["frequencies"]),
    "frequency_spacing_hz": sr / sample["n_fft"],
    "logmel_shape": list(sample["logmel"].shape),
    "mfcc_shape": list(sample["mfcc"].shape), "active_frame": active_frame,
    "active_start_seconds": float(sample["starts"][active_frame] / sr),
    "active_energy_first8": sample["energy"][active_frame, :8].tolist(),
    "active_logmel_first8": sample["logmel"][active_frame, :8].tolist(),
    "active_cepstra": sample["cepstra"][active_frame].tolist(),
    "nonzero_frequency_bins_per_filter": (sample["bank"] > 0).sum(axis=0).tolist()
}
print(json.dumps(sample_summary, indent=2))
fig, axes = plt.subplots(4, 1, figsize=(11, 9.4), sharex=True, layout="constrained")
axes[0].plot(np.arange(len(signal)) / sr, signal, color="#2459a6", lw=0.7)
axes[0].set_ylabel("Amplitude")
axes[0].set_title("One recording, four representations: 0_jackson_0.wav")
a = sample["starts"][active_frame] / sr
axes[0].axvspan(a, a + sample["length"] / sr, color="#e39235", alpha=0.3)
# 圖中每欄的時間位置對應 25 ms 音框的中心。
time_left = (sample["starts"][0] + sample["length"]/2 - sample["hop"]/2) / sr
time_right = (sample["starts"][-1] + sample["length"]/2 + sample["hop"]/2) / sr
df = sr / sample["n_fft"]
extent = [time_left, time_right, -df/2000, sr/2000 + df/2000]
im = axes[1].imshow(10 * np.log10(np.maximum(sample["power"].T, 1e-12)),
                    origin="lower", aspect="auto", extent=extent, cmap="magma")
axes[1].set_ylabel("Frequency (kHz)")
axes[1].set_ylim(0, sr/2000)
fig.colorbar(im, ax=axes[1], label="Power (dB)")
im = axes[2].imshow(sample["logmel"].T, origin="lower", aspect="auto",
                    extent=[extent[0], extent[1], -0.5, 79.5], cmap="magma")
axes[2].set_ylabel("Mel filter index")
fig.colorbar(im, ax=axes[2], label="ln energy")
im = axes[3].imshow(sample["cepstra"].T, origin="lower", aspect="auto",
                    extent=[extent[0], extent[1], -0.5, 12.5], cmap="coolwarm")
axes[3].set_ylabel("Cepstral index")
fig.colorbar(im, ax=axes[3], label="Coefficient")
axes[3].set_xlabel("Time / feature-window center (seconds)")
axes[3].set_xlim(0, max(duration, time_right))
save_plot(fig, "02-one-recording-front-end")
if "ipykernel" in sys.modules:
    from IPython.display import Audio, display
    display(Audio(filename=str(sample_path)))

# %% [markdown]
# ## 5. 把音量乘 2，追蹤數字怎麼走
# 振幅 ×2 → 功率 ×4 → ln 能量加 ln(4)。
# 對 80 個頻帶加同一個數，正交 DCT 會把這個位移集中在 c0：sqrt(80) × ln(4)。
# 選能量最大的音框，並記錄其最小頻帶能量，確認這次沒有碰到 log 的下限。
# %%
louder = acoustic_features(signal * 2, sr)
base_logmel = sample["logmel"][active_frame]
loud_logmel = louder["logmel"][active_frame]
c_diff = louder["cepstra"][active_frame] - sample["cepstra"][active_frame]
gain_result = {
    "amplitude_multiplier": 2, "power_multiplier": 4,
    "expected_logmel_shift": float(np.log(4)),
    "minimum_original_band_energy": float(sample["energy"][active_frame].min()),
    "logmel_shift_min": float((loud_logmel - base_logmel).min()),
    "logmel_shift_max": float((loud_logmel - base_logmel).max()),
    "max_logmel_shift_error": float(np.max(np.abs(loud_logmel-base_logmel-np.log(4)))),
    "expected_c0_shift": float(np.sqrt(CONFIG["mel_filters"]) * np.log(4)),
    "actual_c0_shift": float(c_diff[0]),
    "max_other_cepstral_shift": float(np.max(np.abs(c_diff[1:]))),
    "actual_cepstral_shifts": c_diff.tolist()
}
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
for idx in [0, 10, 25, 45, 65, 79]:
    axes[0].plot(sample["frequencies"], sample["bank"][:, idx], label=str(idx))
axes[0].set(title="Six of the 80 Mel filters", xlabel="Frequency (Hz)", ylabel="Weight")
axes[0].legend(title="Index", ncol=3, fontsize=8)
axes[1].plot(base_logmel, label="Original", color="#2459a6")
axes[1].plot(loud_logmel, label="Amplitude ×2", color="#d46524")
axes[1].set(title="ln energy shifts by ln(4)", xlabel="Mel filter index", ylabel="ln energy")
axes[1].legend(fontsize=8)
axes[2].bar(np.arange(len(c_diff)), c_diff, color="#16846d")
axes[2].set(title="The change lands in c0", xlabel="Cepstral index", ylabel="New − original")
axes[2].set_xticks(np.arange(0, 13, 2))
save_plot(fig, "03-gain-log-and-dct")
print(json.dumps(gain_result, indent=2))

# %% [markdown]
# ## 6. 波形換了樣子，頻率強度可以保留
# 用 512 點週期訊號做一個可精算的例子：500 Hz 加 1000 Hz，循環位移 7 點。
# 這裡直接對完整週期做 DFT；不另外乘窗。
# 位移改變複數頻譜的相位，所有頻率的振幅相同。
# %%
phase_sr = 16000
phase_n = 512
phase_time = np.arange(phase_n) / phase_sr
phase_original = np.sin(2*np.pi*500*phase_time) + 0.5*np.sin(2*np.pi*1000*phase_time)
phase_shifted = np.roll(phase_original, 7)
mag_a = np.abs(np.fft.rfft(phase_original))
mag_b = np.abs(np.fft.rfft(phase_shifted))
phase_result = {
    "samples": phase_n, "sample_rate": phase_sr, "circular_shift_samples": 7,
    "waveform_rms_difference": float(np.sqrt(np.mean((phase_original-phase_shifted)**2))),
    "max_magnitude_difference": float(np.max(np.abs(mag_a-mag_b))),
    "frequency_peaks_hz": [500, 1000],
    "peak_magnitudes": [float(mag_a[16]), float(mag_a[32])]
}
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), layout="constrained")
axes[0].plot(phase_time[:100]*1000, phase_original[:100], label="Original")
axes[0].plot(phase_time[:100]*1000, phase_shifted[:100], label="Shifted by 7 samples")
axes[0].set(xlabel="Time (ms)", ylabel="Amplitude", title="Waveform changes")
axes[0].legend(fontsize=8)
freq = np.fft.rfftfreq(phase_n, d=1/phase_sr)
axes[1].plot(freq, mag_a, label="Original", lw=2.4)
axes[1].plot(freq, mag_b, "--", label="Shifted", lw=1.2)
axes[1].set(xlim=(0, 1600), xlabel="Frequency (Hz)", ylabel="DFT magnitude",
            title="Magnitude spectra overlap")
axes[1].legend(fontsize=8)
save_plot(fig, "04-phase-and-magnitude")
print(phase_result)

# %% [markdown]
# ## 7. 讀取 900 個真實數字錄音
# 每段錄音算出 T×39，再沿時間取 mean 與 population standard deviation，得到 78 維。
# 標籤是整段錄音的 zero / one / two，因此本例每段只輸出一個 word token。
# 所有切分由檔名的 speaker 欄位決定，檔案長短保留原樣。
# %%
records, pooled = [], []
for path in sorted(DATA.glob("*.wav")):
    digit_text, speaker, index_text = path.stem.split("_")
    digit = int(digit_text)
    if digit not in CONFIG["digits"]:
        continue
    waveform, rate = read_wav(path)
    features = acoustic_features(waveform, rate)["mfcc"]
    pooled.append(np.concatenate([features.mean(axis=0), features.std(axis=0, ddof=0)]))
    records.append({"file": path.name, "digit": digit, "speaker": speaker,
                    "recording_index": int(index_text), "sample_rate": rate,
                    "samples": len(waveform), "duration_seconds": len(waveform)/rate,
                    "frames": len(features)})
X_raw = np.asarray(pooled, dtype=np.float64)
labels = np.asarray([CONFIG["digits"].index(r["digit"]) for r in records])
masks = {
    name: np.asarray([r["speaker"] in CONFIG[key] for r in records])
    for name, key in [("train", "train_speakers"),
                      ("validation", "validation_speakers"), ("test", "test_speakers")]
}
# 正規化統計只從 train 計算；驗證與測試沿用這組數字。
train_mean = X_raw[masks["train"]].mean(axis=0)
train_std = X_raw[masks["train"]].std(axis=0, ddof=0)
train_scale = np.maximum(train_std, 1e-6)
X = torch.tensor((X_raw - train_mean) / train_scale, dtype=torch.float32)
y = torch.tensor(labels, dtype=torch.long)
split_stats = {}
for name, mask in masks.items():
    rows = [r for r, keep in zip(records, mask) if keep]
    split_stats[name] = {
        "recordings": len(rows),
        "speakers": sorted({r["speaker"] for r in rows}),
        "class_counts": np.bincount(labels[mask], minlength=len(CONFIG["digits"])).tolist(),
        "duration_seconds": sum(r["duration_seconds"] for r in rows),
        "frames": sum(r["frames"] for r in rows)}
dataset_result = {
    "version": "v1.0.10", "license": "CC BY-SA 4.0",
    "url": "https://github.com/Jakobovski/free-spoken-digit-dataset/tree/v1.0.10",
    "recordings": len(records), "duration_seconds": sum(r["duration_seconds"] for r in records),
    "sample_rates": sorted({r["sample_rate"] for r in records}),
    "feature_shape": list(X.shape), "splits": split_stats,
    "normalization_source": "train only",
    "train_mean_first8": train_mean[:8].tolist(),
    "train_std_first8": train_std[:8].tolist()
}
print(json.dumps(dataset_result, indent=2))

# %% [markdown]
# ## 8. 真正訓練一個小網路
# 78 → 32 → 3，隱藏層用 ReLU，輸出 logits。
# 全部 600 筆訓練資料一次更新；共 500 次 Adam 更新。
# 每次更新後計算驗證集 cross-entropy，保留最低的一次。
# 測試集在訓練完成、選定權重後才計分。
# %%
model = nn.Sequential(nn.Linear(X.shape[1], CONFIG["hidden_width"]), nn.ReLU(),
                      nn.Linear(CONFIG["hidden_width"], len(CONFIG["digits"])))
optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"],
                             weight_decay=CONFIG["weight_decay"])
train_mask = torch.tensor(masks["train"])
val_mask = torch.tensor(masks["validation"])
history = []
best_validation = math.inf
best_update = None
best_state = None
with torch.no_grad():
    initial_train_loss = float(F.cross_entropy(model(X[train_mask]), y[train_mask]))
for update in range(1, CONFIG["updates"] + 1):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(X[train_mask]), y[train_mask])
    loss.backward()
    optimizer.step()
    model.eval()
    with torch.no_grad():
        train_logits = model(X[train_mask])
        val_logits = model(X[val_mask])
        train_loss = float(F.cross_entropy(train_logits, y[train_mask]))
        val_loss = float(F.cross_entropy(val_logits, y[val_mask]))
        train_accuracy = float((train_logits.argmax(1) == y[train_mask]).float().mean())
        val_accuracy = float((val_logits.argmax(1) == y[val_mask]).float().mean())
    history.append({"update": update, "train_loss": train_loss, "validation_loss": val_loss,
                    "train_accuracy": train_accuracy, "validation_accuracy": val_accuracy})
    if val_loss < best_validation:
        best_validation, best_update = val_loss, update
        best_state = copy.deepcopy(model.state_dict())
    if update == 1 or update % 100 == 0:
        print(history[-1])
model.load_state_dict(best_state)
model.eval()
parameter_count = sum(p.numel() for p in model.parameters())
print("Selected update:", best_update, "parameters:", parameter_count)

# %% [markdown]
# ## 9. 用沒進過訓練或選模的聲音計分
# 混淆矩陣的列是真實數字，欄是模型預測。每列各有 50 段測試錄音。
# results.json 留下每一筆機率與判定，方便回看出錯的錄音。
# %%
evaluation = {}
with torch.no_grad():
    probabilities = model(X).softmax(dim=1).numpy()
predictions = probabilities.argmax(axis=1)
for name, mask in masks.items():
    confusion = np.zeros((len(CONFIG["digits"]), len(CONFIG["digits"])), dtype=int)
    for truth, prediction in zip(labels[mask], predictions[mask]):
        confusion[truth, prediction] += 1
    evaluation[name] = {
        "correct": int(np.sum(labels[mask] == predictions[mask])),
        "total": int(mask.sum()), "accuracy": float(np.mean(labels[mask] == predictions[mask])),
        "confusion": confusion.tolist()}
test_predictions = [
    {**r, "predicted_digit": CONFIG["digits"][int(predictions[i])],
     "probabilities": probabilities[i].tolist(), "correct": bool(predictions[i] == labels[i])}
    for i, r in enumerate(records) if masks["test"][i]]
errors_by_confidence = sorted([r for r in test_predictions if not r["correct"]],
                             key=lambda r: max(r["probabilities"]), reverse=True)
model_result = {
    "architecture": [int(X.shape[1]), CONFIG["hidden_width"], len(CONFIG["digits"])],
    "parameters": parameter_count, "initial_train_loss": initial_train_loss,
    "selected_update": best_update, "selected_validation_loss": best_validation,
    "evaluation": evaluation, "history": history,
    "test_predictions": test_predictions,
    "test_errors_sorted_by_confidence": errors_by_confidence}
torch.save({
    "model_state_dict": model.state_dict(), "train_mean": torch.tensor(train_mean),
    "train_scale": torch.tensor(train_scale), "config": CONFIG,
    "selected_update": best_update, "architecture": model_result["architecture"]
}, OUT / "word-classifier.pt")
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
axes[0].plot([h["update"] for h in history], [h["train_loss"] for h in history], label="Train")
axes[0].plot([h["update"] for h in history], [h["validation_loss"] for h in history], label="Validation")
axes[0].axvline(best_update, color="#333333", ls="--", label=f"Selected: {best_update}")
axes[0].set(xlabel="Adam update", ylabel="Cross-entropy", title=f"{parameter_count:,} parameters")
axes[0].legend(fontsize=8)
matrix = np.asarray(evaluation["test"]["confusion"])
im = axes[1].imshow(matrix, cmap="Blues", vmin=0, vmax=50)
for i in range(len(matrix)):
    for j in range(len(matrix)):
        axes[1].text(j, i, str(matrix[i, j]), ha="center", va="center",
                     color="white" if matrix[i,j] > 25 else "black", fontsize=14)
axes[1].set(xticks=range(3), yticks=range(3), xticklabels=CONFIG["digits"],
            yticklabels=CONFIG["digits"], xlabel="Predicted digit", ylabel="True digit",
            title=f"Unseen speaker: {evaluation['test']['correct']}/{evaluation['test']['total']}")
fig.colorbar(im, ax=axes[1], label="Recordings")
save_plot(fig, "05-trained-word-recognizer")
print(json.dumps(evaluation, indent=2))
print("Most confident errors:", json.dumps(errors_by_confidence[:3], ensure_ascii=False, indent=2))

# %% [markdown]
# ## 10. 追一筆很有把握的錯誤
# 使用已選好的權重，對照訓練者的 zero、測試者的 zero，以及同一測試者的 one。
# 三張 logmel 使用相同色階，波形使用相同振幅與時間範圍。
# 固定權重後，再將同一段 zero 的振幅乘 0.25 至 12，觀察平均 c0 與機率。
# %%
diagnostic_files = ["0_jackson_0.wav", "0_yweweler_0.wav", "1_yweweler_0.wav"]
diagnostic_rows, diagnostic_signals, diagnostic_features = [], [], []
for name in diagnostic_files:
    i = next(i for i, r in enumerate(records) if r["file"] == name)
    wav, rate = read_wav(DATA / name)
    feat = acoustic_features(wav, rate)
    diagnostic_signals.append(wav)
    diagnostic_features.append(feat)
    with torch.no_grad():
        logits = model(X[i:i+1])[0].tolist()
    diagnostic_rows.append({
        **records[i], "predicted_digit": CONFIG["digits"][int(predictions[i])],
        "probabilities": probabilities[i].tolist(), "logits": logits,
        "rms_amplitude": float(np.sqrt(np.mean(wav*wav))),
        "pooled_first8": X_raw[i,:8].tolist(),
        "standardized_first8": X[i,:8].tolist()})
color_min, color_max = np.quantile(
    np.concatenate([f["logmel"].ravel() for f in diagnostic_features]), [0.002, 0.998])
max_duration = max(r["duration_seconds"] for r in diagnostic_rows) + 0.025
max_amp = max(float(np.abs(s).max()) for s in diagnostic_signals) * 1.05
fig, axes = plt.subplots(3, 2, figsize=(12, 8.2), layout="constrained")
for row, (record, wav, feat) in enumerate(zip(
        diagnostic_rows, diagnostic_signals, diagnostic_features)):
    rate = feat["sr"]
    axes[row,0].plot(np.arange(len(wav))/rate, wav, color="#2459a6", lw=0.6)
    axes[row,0].set(xlim=(0,max_duration), ylim=(-max_amp,max_amp), ylabel="Amplitude",
                    title=f"{record['file']}: true {record['digit']} → predicted {record['predicted_digit']}")
    left = (feat["starts"][0] + feat["length"]/2 - feat["hop"]/2) / rate
    right = (feat["starts"][-1] + feat["length"]/2 + feat["hop"]/2) / rate
    im = axes[row,1].imshow(feat["logmel"].T, origin="lower", aspect="auto",
                            extent=[left,right,-0.5,79.5], cmap="magma",
                            vmin=color_min,vmax=color_max)
    axes[row,1].set(xlim=(0,max_duration), ylabel="Mel filter index",
                    title="p(0), p(1), p(2) = " + ", ".join(f"{p:.6f}" for p in record["probabilities"]))
    fig.colorbar(im, ax=axes[row,1], label="ln energy")
for ax in axes[-1]:
    ax.set_xlabel("Time / feature-window center (seconds)")
save_plot(fig, "07-trace-a-confident-error")
# 固定權重與 train normalization，只改測試者這一段 zero 的振幅。
# 每個值都直接送進浮點前端，不做削波，不改已公布的測試集計分。
gain_probe_signal, gain_probe_rate = read_wav(DATA / "0_yweweler_0.wav")
gain_probe_rows = []
for gain_probe in [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0]:
    changed = gain_probe_signal * gain_probe
    changed_feat = acoustic_features(changed, gain_probe_rate)["mfcc"]
    changed_pool = np.concatenate([changed_feat.mean(axis=0),
                                   changed_feat.std(axis=0, ddof=0)])
    changed_x = torch.tensor((changed_pool-train_mean)/train_scale,
                             dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        changed_probs = model(changed_x).softmax(dim=1)[0].tolist()
    gain_probe_rows.append({
        "gain": gain_probe, "max_abs_amplitude": float(np.abs(changed).max()),
        "probabilities": changed_probs, "predicted_digit": int(np.argmax(changed_probs)),
        "mean_c0": float(changed_pool[0])})
diagnostic_result = {"examples": diagnostic_rows, "shared_logmel_color_limits": [float(color_min),float(color_max)],
                     "model_update": best_update, "analysis_after_final_evaluation": True,
                     "frozen_gain_probe": {"file": "0_yweweler_0.wav", "rows": gain_probe_rows,
                     "normalization": "same train mean and scale", "weights": "same selected checkpoint",
                     "clipping": False, "changes_original_evaluation": False}}
print(json.dumps(diagnostic_result, ensure_ascii=False, indent=2))

# %% [markdown]
# ## 11. 做成句子後，時間順序要留在哪裡？
# 分別算 zero、one 的特徵，再把兩個特徵區塊接成 zero→one 或 one→zero。
# 這是「特徵區塊重排」實驗。mean/std 的輸入只是同一批列交換順序，所以 78 維結果相同。
# 接下來若要輸出兩個 word token，就把完整 T×39 交給會保留時序的 encoder。
# %%
sig_one, sr_one = read_wav(DATA / "1_jackson_0.wav")
feat_zero = sample["mfcc"]
feat_one = acoustic_features(sig_one, sr_one)["mfcc"]
zero_then_one = np.concatenate([feat_zero, feat_one], axis=0)
one_then_zero = np.concatenate([feat_one, feat_zero], axis=0)
def pool_time(features):
    return np.concatenate([features.mean(axis=0), features.std(axis=0, ddof=0)])
pool_a, pool_b = pool_time(zero_then_one), pool_time(one_then_zero)
order_result = {
    "zero_frames": len(feat_zero), "one_frames": len(feat_one),
    "concatenated_frames": len(zero_then_one),
    "max_pooled_difference": float(np.max(np.abs(pool_a-pool_b))),
    "zero_one_first8": pool_a[:8].tolist(), "one_zero_first8": pool_b[:8].tolist(),
    "operation": "concatenate precomputed feature blocks in opposite order"}
fig, axes = plt.subplots(3, 1, figsize=(10, 7.2), layout="constrained")
low, high = np.quantile(np.concatenate([zero_then_one, one_then_zero]), [0.03, 0.97])
for ax, features, boundary, title in [
    (axes[0], zero_then_one, len(feat_zero), "zero → one"),
    (axes[1], one_then_zero, len(feat_one), "one → zero")]:
    ax.imshow(features.T, aspect="auto", origin="lower", cmap="coolwarm", vmin=low, vmax=high)
    ax.axvline(boundary-0.5, color="black", ls="--")
    ax.set(title=title, xlabel="Feature frame", ylabel="MFCC / delta index")
axes[2].plot(pool_a, label="Pool(zero → one)", lw=2.4)
axes[2].plot(pool_b, "--", label="Pool(one → zero)", lw=1.1)
axes[2].set(xlabel="Pooled feature index", ylabel="Value", title="The pooled vectors overlap")
axes[2].legend(fontsize=8)
save_plot(fig, "06-keep-the-time-order")
print(order_result)

# %% [markdown]
# ## 12. 文字錯誤怎麼數？
# 這格補一個可手算的 Levenshtein 例子：插入、刪除、替換各花 1。
# WER 用 reference 的單字數當分母；這裡的英文 CER 明確把空白也算字元。
# 評分前先固定分詞、空白與標點規則，才有一致的數字。
# %%
def edit_alignment(reference, hypothesis):
    n, m = len(reference), len(hypothesis)
    dp = np.zeros((n+1, m+1), dtype=int)
    dp[:, 0] = np.arange(n+1)
    dp[0, :] = np.arange(m+1)
    for i in range(1, n+1):
        for j in range(1, m+1):
            dp[i, j] = min(dp[i-1,j-1] + (reference[i-1] != hypothesis[j-1]),
                           dp[i-1,j] + 1, dp[i,j-1] + 1)
    i, j = n, m
    alignment = []
    while i or j:
        if i and j and dp[i,j] == dp[i-1,j-1] + (reference[i-1] != hypothesis[j-1]):
            alignment.append({"reference": reference[i-1], "hypothesis": hypothesis[j-1],
                              "operation": "C" if reference[i-1] == hypothesis[j-1] else "S"})
            i -= 1; j -= 1
        elif i and dp[i,j] == dp[i-1,j] + 1:
            alignment.append({"reference": reference[i-1], "hypothesis": "", "operation": "D"})
            i -= 1
        else:
            alignment.append({"reference": "", "hypothesis": hypothesis[j-1], "operation": "I"})
            j -= 1
    alignment.reverse()
    return {"distance": int(dp[n,m]), "reference_length": n,
            "error_rate": float(dp[n,m] / n),
            "counts": {op: sum(a["operation"] == op for a in alignment) for op in "CSDI"},
            "alignment": alignment}
scoring_result = {
    "word_substitution": edit_alignment("one punch man".split(), "one pan man".split()),
    "character_with_spaces": edit_alignment(list("one punch man"), list("one pan man")),
    "word_deletion": edit_alignment("one punch man".split(), "one man".split()),
    "word_insertion": edit_alignment("one punch man".split(), "one big punch man".split()),
    "chinese_character": edit_alignment(list("一拳超人"), list("一犬超人"))
}
corpus_scalar_counts = {
    "MNIST": {"scalars": 28*28*1*60000, "seconds_at_16k": 28*28*1*60000/16000},
    "CIFAR10": {"scalars": 32*32*3*50000, "seconds_at_16k": 32*32*3*50000/16000}
}
print(json.dumps(scoring_result, ensure_ascii=False, indent=2))
print(corpus_scalar_counts)

# %% [markdown]
# ## 13. 保存這次實跑
# results.json 收錄前端中間值、全部 500 次更新、每一筆測試預測與錯字對齊。
# word-classifier.pt 同時保存權重、訓練集正規化統計、字表及前端設定。
# 修改 hidden_width、updates 或說話者切法後，從第一格重跑，就會得到對應的新結果。
# %%
results = {
    "lesson": "asr-overview-2020", "source_video": "AIKu43goh-8",
    "versions": VERSIONS, "config": CONFIG, "token_examples": token_examples,
    "output_heads": output_heads, "framing": framing, "sample": sample_summary,
    "gain": gain_result, "phase": phase_result, "dataset": dataset_result,
    "model": model_result, "diagnostic": diagnostic_result, "order": order_result, "scoring": scoring_result,
    "corpus_scalar_counts": corpus_scalar_counts,
    "figures": [f"assets/diagrams/asr-overview-2020/{name}.webp" for name in [
        "01-framing-conventions", "02-one-recording-front-end", "03-gain-log-and-dct",
        "04-phase-and-magnitude", "05-trained-word-recognizer", "06-keep-the-time-order",
        "07-trace-a-confident-error"]],
    "elapsed_seconds": round(time.monotonic()-START, 3)
}
(OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
with (OUT / "test-predictions.csv").open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["file", "true_digit", "predicted_digit", "p_zero", "p_one", "p_two", "correct"])
    for row in test_predictions:
        writer.writerow([row["file"], row["digit"], row["predicted_digit"],
                         *row["probabilities"], row["correct"]])
print("Saved:", OUT.relative_to(ROOT).as_posix())
print("Figures:", FIG.relative_to(ROOT).as_posix())
print("Elapsed seconds:", results["elapsed_seconds"])
