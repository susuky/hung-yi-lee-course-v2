"""ML2020 TA follow-along: differential evolution, one pixel, and audio transforms.

Run: python adversarial_ta2020_follow_along.py --output adversarial-ta2020-output
All model training and experiments run locally. No account or network calls.
"""
from __future__ import annotations
import argparse
import json
import platform
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.fft import dct
from scipy.io import wavfile
import scipy
import sklearn
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 140, "savefig.dpi": 140})
BLUE, ORANGE, GREEN = "#2563a6", "#d46024", "#16816b"

def native(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [native(v) for v in value]
    return value

def save_figure(fig, out, name):
    fig.tight_layout()
    fig.savefig(Path(out) / name, facecolor="white", bbox_inches="tight")
    plt.close(fig)

def de_minimize(objective, bounds, *, seed=2020, popsize=40,
                generations=40, mutation=.8, crossover=.7):
    """Lecture-style DE/rand/1/bin in normalized coordinates.
    crossover=None removes the crossover step; this alone is not a full
    reproduction of the One Pixel paper's data/initialization/early stopping.
    Replacement is immediate, as in the lecture's linked tutorial.
    The returned best vector is read from the final population.
    """
    rng = np.random.default_rng(seed)
    bounds = np.asarray(bounds, dtype=float)
    low, high = bounds[:, 0], bounds[:, 1]
    dimensions = len(bounds)
    pop = rng.random((popsize, dimensions))
    to_real = lambda u: low + u * (high - low)
    fitness = np.array([objective(to_real(u)) for u in pop], dtype=float)
    queries = popsize
    history = [{"generation": 0, "queries": queries,
                "best": float(fitness.min()), "median": float(np.median(fitness))}]
    for generation in range(1, generations + 1):
        for j in range(popsize):
            eligible = np.delete(np.arange(popsize), j)
            ia, ib, ic = rng.choice(eligible, 3, replace=False)
            mutant = np.clip(pop[ia] + mutation * (pop[ib] - pop[ic]), 0, 1)
            if crossover is None:
                trial = mutant
            else:
                mask = rng.random(dimensions) < crossover
                if not mask.any():
                    mask[rng.integers(dimensions)] = True
                trial = np.where(mask, mutant, pop[j])
            score = float(objective(to_real(trial)))
            queries += 1
            if score < fitness[j]:
                pop[j], fitness[j] = trial, score
        history.append({"generation": generation, "queries": queries,
                        "best": float(fitness.min()), "median": float(np.median(fitness))})
    idx = int(np.argmin(fitness))
    return {"vector": to_real(pop[idx]), "score": float(fitness[idx]),
            "search_queries": queries, "history": history}

def hand_step():
    """Use the displayed two-decimal inputs as exact inputs for this exercise."""
    target = np.array([.09, .01, .40, .21])
    a = np.array([.04, .87, .52, .00])
    b = np.array([.80, .43, .06, .44])
    c = np.array([.41, .03, .89, .24])
    raw = a + .8 * (b - c)
    mutant = np.clip(raw, 0, 1)
    mask = np.array([False, True, False, True])
    trial = np.where(mask, mutant, target)
    to_real = lambda u: -5 + 10*u
    target_real, trial_real = to_real(target), to_real(trial)
    target_score, trial_score = np.mean(target_real**2), np.mean(trial_real**2)
    return native({"target": target, "a": a, "b": b, "c": c,
                   "raw_mutant": raw, "clipped_mutant": mutant,
                   "mask": mask, "trial": trial,
                   "target_real": target_real, "trial_real": trial_real,
                   "target_score": target_score, "trial_score": trial_score,
                   "accept": bool(trial_score < target_score),
                   "lecture_report": {"target_score": 12.3984504837,
                                      "trial_score": 13.425,
                                      "trial_display": [.09, 1, .4, .17]},
                   "note": "The displayed input values do not reproduce every reported intermediate value. "
                           "The independent exercise above treats its displayed input numbers as exact."})

def fit_digits():
    data = load_digits()
    # Quantize all inputs once, then use precisely these same values for training and querying.
    images = np.rint(data.images / 16 * 255).astype(np.uint8)
    x = images.reshape(len(images), -1) / 255
    ids = np.arange(len(images))
    train, test = train_test_split(ids, test_size=.25, stratify=data.target,
                                  random_state=2020)
    with threadpool_limits(limits=1):
        model = LogisticRegression(C=1, solver="lbfgs", max_iter=1000, tol=1e-8)
        model.fit(x[train], data.target[train])
        probs = model.predict_proba(x[test])
    pred = probs.argmax(axis=1)
    correct = np.flatnonzero(pred == data.target[test])
    margins = np.sort(probs, axis=1)[:, -1] - np.sort(probs, axis=1)[:, -2]
    weak_pos = correct[np.argmin(margins[correct])]
    strong_pos = correct[np.argmax(margins[correct])]
    # Attack code receives only this callable, which returns class probabilities.
    def oracle(rgb):
        gray = np.asarray(rgb, dtype=float).mean(axis=2).reshape(-1) / 255
        logits = model.coef_ @ gray + model.intercept_
        exp = np.exp(logits - logits.max())
        return exp / exp.sum()
    records = {}
    for name, pos in [("weak", weak_pos), ("strong", strong_pos)]:
        data_id = int(test[pos])
        rgb = np.repeat(images[data_id, :, :, None], 3, axis=2)
        records[name] = {"id": data_id, "truth": int(data.target[data_id]),
                         "rgb": rgb, "probabilities": oracle(rgb),
                         "margin": float(margins[pos])}
    return {"oracle": oracle, "cases": records,
            "training": {"dataset": "sklearn load_digits (UCI optical digits)",
                         "samples": len(ids), "train": len(train), "test": len(test),
                         "test_correct": int((pred == data.target[test]).sum()),
                         "test_accuracy": float((pred == data.target[test]).mean()),
                         "split_seed": 2020,
                         "selection": "Correctly classified test samples with smallest/largest "
                                      "top-two probability margin, selected before attack.",
                         "model": "10-class logistic regression / softmax; C=1",
                         "rgb_frontend": "Mean of R,G,B, then divide by 255.",
                         "train_ids": train, "test_ids": test}}

def apply_pixel(original, vector):
    """vector = (x column, y row, R, G, B), all rounded to integer values."""
    h, w = original.shape[:2]
    values = np.rint(vector).astype(int)
    x = int(np.clip(values[0], 0, w-1))
    y = int(np.clip(values[1], 0, h-1))
    rgb = np.clip(values[2:5], 0, 255).astype(np.uint8)
    attacked = original.copy()
    attacked[y, x] = rgb
    return attacked, [x, y, *map(int, rgb)]

def attack_pixel(oracle, case, *, targeted=False, seed=2020, popsize=40,
                 generations=40, mutation=.8, crossover=.7):
    original, truth = case["rgb"], case["truth"]
    initial = oracle(original)
    target = int(np.argsort(initial)[-2]) if targeted else None
    h, w = original.shape[:2]
    bounds = [(0, w-1), (0, h-1), (0, 255), (0, 255), (0, 255)]
    def objective(v):
        image, _ = apply_pixel(original, v)
        p = oracle(image)
        return -p[target] if targeted else p[truth]
    result = de_minimize(objective, bounds, seed=seed, popsize=popsize,
                         generations=generations, mutation=mutation, crossover=crossover)
    attacked, vector = apply_pixel(original, result["vector"])
    final = oracle(attacked)
    changed = np.any(attacked != original, axis=2)
    pred = int(final.argmax())
    return native({**result, "vector": vector,
                   "sample_id": case["id"], "truth": truth, "target": target,
                   "targeted": targeted, "original_probs": initial, "final_probs": final,
                   "prediction": pred,
                   "success": bool(pred == target if targeted else pred != truth),
                   "changed_pixels": int(changed.sum()),
                   "channel_l0": int(np.count_nonzero(attacked != original)),
                   "linf_255": int(np.abs(attacked.astype(int)-original.astype(int)).max()),
                   "original": original, "attacked": attacked,
                   "settings": {"seed": seed, "popsize": popsize, "generations": generations,
                                "mutation": mutation, "crossover": crossover},
                   "query_definition": "search_queries counts objective calls only; "
                                       "baseline/final probability reads are outside this count."})

def frame_reverse(x, length=96):
    y = np.asarray(x, dtype=float).copy()
    for start in range(0, len(y), length):
        y[start:start+length] = y[start:start+length][::-1]
    return y

def random_phase_blocks(x, length=960, seed=2020):
    rng = np.random.default_rng(seed)
    y = np.empty_like(x, dtype=float)
    for start in range(0, len(x), length):
        block = x[start:start+length]
        z = np.fft.rfft(block)
        phase = rng.uniform(-np.pi, np.pi, len(z))
        altered = np.abs(z) * np.exp(1j*phase)
        altered[0] = z[0].real
        if len(block) % 2 == 0:
            altered[-1] = z[-1].real
        y[start:start+length] = np.fft.irfft(altered, n=len(block))
    return y

def lowpass_fft(x, fs, cutoff=8000):
    z = np.fft.rfft(x)
    z[np.fft.rfftfreq(len(x), 1/fs) > cutoff] = 0
    return np.fft.irfft(z, n=len(x))

def spectrum(x, fs):
    n = len(x)
    a = np.abs(np.fft.rfft(x)) / n
    if n % 2 == 0:
        a[1:-1] *= 2
    else:
        a[1:] *= 2
    return np.fft.rfftfreq(n, 1/fs), a

def peak_hz(x, fs):
    f, a = spectrum(x, fs)
    return float(f[1:][np.argmax(a[1:])])

def relative_error(a, b):
    return float(np.linalg.norm(np.asarray(a)-np.asarray(b)) /
                 max(np.linalg.norm(a), np.finfo(float).eps))

def local_magnitude_error(x, y, length):
    a, b = [], []
    for start in range(0, len(x), length):
        a.append(np.abs(np.fft.rfft(x[start:start+length])))
        b.append(np.abs(np.fft.rfft(y[start:start+length])))
    return relative_error(np.concatenate(a), np.concatenate(b))

def mfcc(x, fs=48000, window=960, hop=480, bands=26, coefficients=13):
    """An explicit teaching frontend: 20 ms Hann frames, 10 ms hops by default."""
    frames = np.lib.stride_tricks.sliding_window_view(x, window)[::hop]
    transformed = np.fft.rfft(frames*np.hanning(window), axis=1)
    power = np.abs(transformed)**2 / window
    f = np.fft.rfftfreq(window, 1/fs)
    to_mel = lambda hz: 2595*np.log10(1+hz/700)
    from_mel = lambda m: 700*(10**(m/2595)-1)
    edges = from_mel(np.linspace(to_mel(0), to_mel(min(8000,fs/2)), bands+2))
    filters = np.zeros((bands, len(f)))
    for k in range(bands):
        left, center, right = edges[k:k+3]
        filters[k] = np.maximum(0, np.minimum((f-left)/(center-left),
                                             (right-f)/(right-center)))
    mel_power = power @ filters.T
    log_mel = np.log(np.maximum(mel_power, 1e-12))
    cepstra = dct(log_mel, type=2, axis=1, norm="ortho")[:, :coefficients]
    return {"frequency": f, "filters": filters, "magnitude": np.abs(transformed),
            "log_mel": log_mel, "mfcc": cepstra, "hop": hop, "window": window}

def make_audio(*, fs=48000, duration=1, tdi_window=96, hfa_hz=12000, ts_stride=2):
    t = np.arange(round(fs*duration))/fs
    x = (.25*np.sin(2*np.pi*440*t)+.12*np.sin(2*np.pi*880*t+.6)) * (
        .7+.3*np.cos(2*np.pi*3*t))
    tdi = frame_reverse(x, tdi_window)
    rpg = random_phase_blocks(x, 960)
    hfa = x + .3*np.sin(2*np.pi*hfa_hz*t)
    low_original, low_hfa = lowpass_fft(x,fs), lowpass_fft(hfa,fs)
    tone = .3*np.sin(2*np.pi*400*t)
    ts = tone[::ts_stride]
    frontend = mfcc(x,fs)
    tdi_frontend = mfcc(tdi,fs)
    rpg_frontend = mfcc(rpg,fs)
    alias_t = np.arange(16000)/16000
    alias = .3*np.sin(2*np.pi*12000*alias_t)
    stats = {
      "fs": fs, "duration": len(x)/fs, "samples": len(x),
      "tdi_window_samples": tdi_window, "tdi_window_ms": 1000*tdi_window/fs,
      "tdi_local_rectangular_magnitude_relative_error": local_magnitude_error(x,tdi,tdi_window),
      "tdi_global_magnitude_relative_error": relative_error(abs(np.fft.rfft(x)),abs(np.fft.rfft(tdi))),
      "tdi_mfcc_relative_error": relative_error(frontend["mfcc"],tdi_frontend["mfcc"]),
      "rpg_block_samples": 960,
      "rpg_local_rectangular_magnitude_relative_error": local_magnitude_error(x,rpg,960),
      "rpg_mfcc_relative_error": relative_error(frontend["mfcc"],rpg_frontend["mfcc"]),
      "hfa_hz": hfa_hz, "cutoff_hz": 8000,
      "hfa_lowpass_relative_error": relative_error(low_original,low_hfa),
      "hfa_lowpass_difference_rms": float(np.sqrt(np.mean((low_original-low_hfa)**2))),
      "alias_example": {"sampling_hz":16000, "requested_tone_hz":12000,
                        "observed_peak_hz":peak_hz(alias,16000)},
      "ts_stride": ts_stride, "ts_original_seconds": len(tone)/fs,
      "ts_output_seconds": len(ts)/fs, "ts_original_peak_hz":peak_hz(tone,fs),
      "ts_output_peak_hz":peak_hz(ts,fs),
      "frontend": {"window_samples":960, "window_ms":1000*960/fs, "hop_samples":480,
                   "hop_ms":1000*480/fs, "mel_bands":26,"retained_mfcc":13,
                   "frames":len(frontend["mfcc"])},
      "numeric_example": {"magnitude_3_plus_4i":5, "phase_radians":float(np.arctan2(4,3)),
                          "magnitude_0_plus_5i":5},
      "recognizer": "No ASR is used; these experiments measure waveform/spectrum/frontend changes."}
    return {"t":t,"x":x,"tdi":tdi,"rpg":rpg,"hfa":hfa,"low_hfa":low_hfa,
            "low_original":low_original,"tone":tone,"ts":ts,
            "frontend":frontend,"tdi_frontend":tdi_frontend,"rpg_frontend":rpg_frontend,
            "alias":alias,"stats":native(stats)}

def plot_de(out, hand, demo):
    names = ["target","raw_mutant","clipped_mutant","trial"]
    values = np.array([hand[k] for k in names])
    fig, ax = plt.subplots(figsize=(8,3))
    ax.imshow(values,cmap="Blues",vmin=-.2,vmax=1.2,aspect="auto")
    for i in range(4):
        for j in range(4):
            ax.text(j,i,f"{values[i,j]:.3f}",ha="center",va="center",
                    color="white" if values[i,j]>.65 else "#142b45")
    ax.set_xticks(range(4),["coordinate 1","coordinate 2","coordinate 3","coordinate 4"])
    ax.set_yticks(range(4),["Target","Before clipping","After clipping","Trial"])
    ax.set_title("A hand calculation using the displayed inputs as exact numbers")
    save_figure(fig,out,"01-de-hand-step.png")
    h=demo["history"]
    fig, ax=plt.subplots(figsize=(8,3.6))
    ax.semilogy([z["generation"] for z in h],[z["best"] for z in h],label="Best",color=BLUE)
    ax.semilogy([z["generation"] for z in h],[z["median"] for z in h],label="Population median",color=ORANGE)
    ax.set(xlabel="Generation",ylabel="Mean squared coordinates",
           title="DE minimizes the four-variable objective")
    ax.grid(alpha=.18);ax.legend()
    save_figure(fig,out,"02-de-progress.png")

def plot_attack(out, cases):
    chosen=cases["weak_untargeted"]
    fig, axes=plt.subplots(1,3,figsize=(10,3.4))
    orig=np.array(chosen["original"],dtype=np.uint8);adv=np.array(chosen["attacked"],dtype=np.uint8)
    x,y=chosen["vector"][:2]
    for ax,im,title in zip(axes,[orig,adv,np.max(np.abs(adv.astype(int)-orig.astype(int)),axis=2)],
            [f"Original: class {chosen['truth']}",f"After attack: class {chosen['prediction']}","Absolute change (max RGB)"]):
        ax.imshow(im,interpolation="nearest",cmap="magma",vmin=0,vmax=255)
        ax.add_patch(Rectangle((x-.5,y-.5),1,1,fill=False,edgecolor="#f43f5e",lw=2))
        ax.set_title(title);ax.set_xticks(range(8));ax.set_yticks(range(8))
        ax.set_xlabel("x = column");ax.set_ylabel("y = row")
    save_figure(fig,out,"03-one-pixel-images.png")
    fig, axes=plt.subplots(1,2,figsize=(11,3.7))
    xx=np.arange(10)
    axes[0].bar(xx-.18,chosen["original_probs"],width=.36,label="Original",color=BLUE)
    axes[0].bar(xx+.18,chosen["final_probs"],width=.36,label="One pixel",color=ORANGE)
    axes[0].set(xticks=xx,xlabel="Digit class",ylabel="Probability",ylim=(0,1))
    axes[0].legend()
    for name,label in [("weak_untargeted","Untargeted: lower original class"),
                        ("weak_targeted","Targeted: raise runner-up class"),
                        ("weak_no_crossover","No crossover: lower original class")]:
        c=cases[name];sign=-1 if c["targeted"] else 1
        axes[1].plot([h["queries"] for h in c["history"]],
                     [sign*h["best"] for h in c["history"]],label=label)
    axes[1].set(xlabel="Search score queries",ylabel="Objective class probability",ylim=(0,1))
    axes[1].legend(fontsize=8);axes[1].grid(alpha=.18)
    save_figure(fig,out,"04-one-pixel-probabilities.png")

def plot_audio(out, a):
    t,x=a["t"],a["x"];fs=a["stats"]["fs"]
    front=a["frontend"]
    fig,axes=plt.subplots(2,1,figsize=(9,5.7))
    for filt in front["filters"]:
        axes[0].plot(front["frequency"]/1000,filt,lw=.9)
    axes[0].set(xlim=(0,8),xlabel="Frequency (kHz)",ylabel="Mel filter weight",
                title="26 triangular filters, equally spaced on the Mel scale")
    im=axes[1].imshow(front["log_mel"].T,origin="lower",aspect="auto",
                     extent=(0,t[-1],1,26),cmap="viridis")
    axes[1].set(xlabel="Time (s)",ylabel="Mel band",title="Log Mel power before the DCT")
    fig.colorbar(im,ax=axes[1],label="Natural log power")
    save_figure(fig,out,"05-audio-frontend.png")
    for name,block,filename,title in [
        ("tdi",a["stats"]["tdi_window_samples"],"06-time-domain-reversal.png","Reverse sample order inside each short block"),
        ("rpg",960,"07-random-phase.png","Random phases; keep real DC and Nyquist coefficients")]:
        y=a[name];fig,axes=plt.subplots(2,2,figsize=(11,6))
        ms=np.arange(block)/fs*1000
        axes[0,0].plot(ms,x[:block],label="Original",color=BLUE)
        axes[0,0].plot(ms,y[:block],label=name.upper(),color=ORANGE,alpha=.8)
        axes[0,0].set(xlabel="Time in first block (ms)",ylabel="Amplitude");axes[0,0].legend()
        f,sp=spectrum(x[:block],fs);_,sq=spectrum(y[:block],fs)
        axes[0,1].plot(f/1000,sp,label="Original",color=BLUE,lw=2.5)
        axes[0,1].plot(f/1000,sq,"--",label=name.upper(),color=ORANGE)
        axes[0,1].set(xlim=(0,8),xlabel="Frequency (kHz)",ylabel="Magnitude");axes[0,1].legend()
        for ax,key,heading in [(axes[1,0],"frontend",f"Original: {1000*960/fs:g} ms overlapping frames"),
                                (axes[1,1],name+"_frontend",name.upper()+": same frontend")]:
            mag=a[key]["magnitude"]
            ax.imshow(20*np.log10(np.maximum(mag,1e-8)).T,origin="lower",
                      aspect="auto",extent=(0,len(x)/fs,0,fs/2000),vmin=-50,vmax=35,cmap="magma")
            ax.set(ylim=(0,8),xlabel="Time (s)",ylabel="Frequency (kHz)",title=heading,xticks=[0,len(x)/fs/2,len(x)/fs])
        fig.suptitle(title,fontsize=13)
        save_figure(fig,out,filename)
    fig,axes=plt.subplots(1,3,figsize=(12,3.6))
    for key,label,color in [("x","Original",BLUE),("hfa",f"Add {a['stats']['hfa_hz']/1000:g} kHz",ORANGE)]:
        f,sp=spectrum(a[key],fs);axes[0].plot(f/1000,sp,label=label,color=color)
    axes[0].axvline(8,color="gray",ls="--");axes[0].set(xlim=(0,16),title=f"{fs/1000:g} kHz sampling",xlabel="Frequency (kHz)",ylabel="Magnitude");axes[0].legend(fontsize=8)
    for key,label,color in [("low_original","Filtered original",BLUE),("low_hfa","Filtered added signal",ORANGE)]:
        f,sp=spectrum(a[key],fs);axes[1].plot(f/1000,sp,label=label,color=color,ls="--" if key=="low_hfa" else "-")
    axes[1].set(xlim=(0,16),title="Ideal 8 kHz low-pass",xlabel="Frequency (kHz)");axes[1].legend(fontsize=8)
    f,sp=spectrum(a["alias"],16000);axes[2].plot(f/1000,sp,color=ORANGE)
    axes[2].set(xlim=(0,8),title="12 kHz sampled at 16 kHz",xlabel="Observed frequency (kHz)")
    axes[2].annotate("4 kHz alias",xy=(4,.3),xytext=(4.8,.23),arrowprops={"arrowstyle":"->"})
    save_figure(fig,out,"08-high-frequency-and-aliasing.png")
    fig,axes=plt.subplots(2,2,figsize=(10,5.8))
    for row,key,label in [(0,"tone","Original 400 Hz"),(1,"ts",f"Stride {a['stats']['ts_stride']}; playback rate unchanged")]:
        sig=a[key];tt=np.arange(len(sig))/fs
        axes[row,0].plot(tt[:600]*1000,sig[:600],color=BLUE if row==0 else ORANGE)
        axes[row,0].set(xlabel="Time (ms)",ylabel="Amplitude",title=label)
        f,sp=spectrum(sig,fs);axes[row,1].plot(f,sp,color=BLUE if row==0 else ORANGE)
        axes[row,1].set(xlim=(0,max(1600,1.25*peak_hz(a["ts"],fs))),xlabel="Frequency (Hz)",ylabel="Magnitude",
                       title=f"Duration = {len(sig)/fs:.2f} s; peak = {peak_hz(sig,fs):.0f} Hz")
    save_figure(fig,out,"09-time-scaling.png")

def run_all(out="adversarial-ta2020-output"):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    hand=hand_step()
    demo=de_minimize(lambda v:np.mean(v*v),[(-5,5)]*4,seed=2020,popsize=40,generations=60)
    plot_de(out,hand,demo)
    trained=fit_digits();oracle=trained["oracle"];weak=trained["cases"]["weak"]
    cases={
      "weak_untargeted":attack_pixel(oracle,weak),
      "weak_targeted":attack_pixel(oracle,weak,targeted=True),
      "weak_no_crossover":attack_pixel(oracle,weak,mutation=.5,crossover=None),
      "strong_untargeted":attack_pixel(oracle,trained["cases"]["strong"])}
    plot_attack(out,cases)
    a=make_audio();plot_audio(out,a)
    # These three controlled changes demonstrate exactly which equality depends on which parameter.
    audio_variants={
      "tdi_480_samples":make_audio(tdi_window=480)["stats"],
      "hfa_6000_hz":make_audio(hfa_hz=6000)["stats"],
      "time_stride_4":make_audio(ts_stride=4)["stats"]}
    # Fixed gain for every playable synthetic waveform, with no per-file normalization.
    for name in ["x","tdi","rpg","hfa","tone","ts"]:
        pcm=np.rint(.5*a[name]*32767).astype(np.int16)
        wavfile.write(out/(name+".wav"),a["stats"]["fs"],pcm)
    result=native({
      "versions":{"python":platform.python_version(),"numpy":np.__version__,
                  "scipy":scipy.__version__,"scikit_learn":sklearn.__version__,
                  "matplotlib":matplotlib.__version__},
      "hand_step":hand,"de_objective":demo,"digits_training":trained["training"],
      "one_pixel":cases,"audio":a["stats"],"audio_variants":audio_variants,
      "brute_force":{"positions_224_squared":224**2,
                     "rgb_choices_256_cubed":256**3,"combinations":224**2*256**3},
      "norm_grid":{"left_l0":12,"left_linf":42,"right_l0":1,"right_linf":50},
      "outputs":{"figures":[p.name for p in sorted(out.glob("*.png"))],
                 "audio":[p.name for p in sorted(out.glob("*.wav"))]},
      "sources":{
        "lecture":"https://docs.google.com/presentation/d/1uK9WBUsZtmux-GH5GjqJx8vUKwAY-NrjLHMR0FkSV7Y/edit",
        "tutorial":"https://pablormier.github.io/2017/09/05/a-tutorial-on-differential-evolution-with-python/",
        "one_pixel_paper":"https://arxiv.org/abs/1710.08864v7",
        "hidden_voice_paper":"https://arxiv.org/abs/1904.05734v1",
        "digits":"https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html"}})
    (out/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"out":str(out),"de_best":demo["score"],
                      "one_pixel":{k:{q:v[q] for q in ["truth","target","prediction","success","changed_pixels","search_queries"]}
                                   for k,v in cases.items()},
                      "audio":a["stats"],"figures":len(result["outputs"]["figures"])},
                     ensure_ascii=False,indent=2))
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",default="adversarial-ta2020-output")
    args=parser.parse_args()
    run_all(args.output)
