"""Exact small examples for the 2024 generation-strategy lecture.

Run from the project root:
    .venv/Scripts/python.exe experiments/morning_generationstrategy2024_mechanics.py

The distributions and work schedules below are constructed examples. They are
enumerated, not fitted neural-network outputs. The audio configuration is an
explicit arithmetic example: 24 kHz, hop 320, 8 codebooks, 1024 entries each.
"""
from pathlib import Path
from itertools import product
from collections import Counter
import json
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "experiments/morning_generationstrategy2024"
DEFAULT_FIGURES = ROOT / "assets/experiments/morning-generationstrategy2024"
PATTERNS = np.array([[1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 0, 1]], dtype=int)
LABELS = ["A", "B", "C"]
plt.rcParams.update({
    "font.family": "Microsoft JhengHei", "font.size": 12,
    "axes.unicode_minus": False, "figure.dpi": 120,
    "axes.spines.top": False, "axes.spines.right": False,
})

def source_words():
    """The first two characters in the five rows shown on slide 18."""
    rows = ["演員", "演藝", "演過", "教授", "教授"]
    first = ["演", "教"]
    second = ["員", "藝", "過", "授"]
    n = len(rows)
    p1 = np.array([sum(s[0] == c for s in rows)/n for c in first])
    p2 = np.array([sum(s[1] == c for s in rows)/n for c in second])
    joint = np.array([[rows.count(a+b)/n for b in second] for a in first])
    independent = np.outer(p1, p2)
    conditional = joint / p1[:, None]
    greedy = first[int(p1.argmax())] + second[int(p2.argmax())]
    return {
        "rows": rows, "first": first, "second": second,
        "marginal_first": p1.tolist(), "marginal_second": p2.tolist(),
        "joint": joint.tolist(), "independent": independent.tolist(),
        "conditional_second_given_first": conditional.tolist(),
        "greedy": greedy,
        "greedy_probability_under_independent": float(independent.max()),
        "valid_probability_under_independent": float(independent[joint > 0].sum()),
        "ar_reconstruction": (p1[:, None] * conditional).tolist(),
    }

def pattern_distribution(weights=(.4, .35, .25), seed=20261112, samples=20000):
    weights = np.asarray(weights, dtype=float)
    states = np.array(list(product([0, 1], repeat=4)), dtype=int)
    target = np.array([sum(w for w, p in zip(weights, PATTERNS)
                           if np.array_equal(s, p)) for s in states])
    marginal = weights @ PATTERNS
    independent = np.prod(np.where(states == 1, marginal, 1-marginal), axis=1)
    # The shared latent is a categorical choice of A, B, or C.
    shared = np.array([sum(w * np.prod(s == p)
                          for w, p in zip(weights, PATTERNS)) for s in states])
    ar = []
    for s in states:
        mass = 1.0
        conditionals = []
        for i in range(4):
            prefix = np.all(states[:, :i] == s[:i], axis=1)
            denominator = target[prefix].sum()
            numerator = target[prefix & (states[:, i] == s[i])].sum()
            q = float(numerator/denominator) if denominator > 0 else 0.0
            conditionals.append(q)
            mass *= q
        ar.append({"state": "".join(map(str, s)), "conditionals": conditionals,
                   "product": mass})
    rng = np.random.default_rng(seed)
    latent = rng.choice(3, size=samples, p=weights)
    shared_samples = PATTERNS[latent]
    independent_samples = (rng.random((samples, 4)) < marginal).astype(int)
    state_keys = ["".join(map(str, s)) for s in states]
    def counts(a):
        c = Counter("".join(map(str, s)) for s in a)
        return {key: c.get(key, 0) for key in state_keys}
    greedy = (marginal > .5).astype(int)
    mean_loss = float(np.sum(weights * np.mean((PATTERNS-marginal)**2, axis=1)))
    template_losses = [float(np.sum(weights*np.mean((PATTERNS-p)**2, axis=1)))
                       for p in PATTERNS]
    return {
        "weights": weights.tolist(), "patterns": PATTERNS.tolist(),
        "states": state_keys, "target": target.tolist(),
        "marginal_one": marginal.tolist(), "independent": independent.tolist(),
        "shared_latent": shared.tolist(), "ar_reconstruction": ar,
        "valid_probability_independent": float(independent[target > 0].sum()),
        "valid_probability_shared": float(shared[target > 0].sum()),
        "shared_max_abs_error": float(np.max(np.abs(target-shared))),
        "ar_max_abs_error": float(np.max(np.abs(target-np.array([x["product"] for x in ar])))),
        "greedy": greedy.tolist(),
        "greedy_is_valid": bool(any(np.array_equal(greedy, p) for p in PATTERNS)),
        "conditional_mean_pixel_mse": mean_loss,
        "fixed_template_pixel_mse": template_losses,
        "greedy_pixel_mse": float(np.sum(weights*np.mean((PATTERNS-greedy)**2, axis=1))),
        "sample_count": samples, "seed": seed,
        "shared_sample_counts": counts(shared_samples),
        "independent_sample_counts": counts(independent_samples),
        "shared_first_16": shared_samples[:16].tolist(),
        "independent_first_16": independent_samples[:16].tolist(),
    }

def representation_budget(side=1024, stride=16, codebook=1024,
                          seconds=60, sample_rate=24000, hop=320,
                          audio_codebooks=8, audio_codebook=1024):
    image_positions = side*side
    latent_side = side//stride
    latent_positions = latent_side*latent_side
    code_bits = (codebook-1).bit_length()
    raw_bits = image_positions*24
    latent_bits = latent_positions*code_bits
    audio_samples = seconds*sample_rate
    audio_frames = audio_samples//hop
    audio_codes = audio_frames*audio_codebooks
    audio_code_bits = (audio_codebook-1).bit_length()
    return {
        "image": {
            "side": side, "pixels": image_positions,
            "rgb_channel_values": image_positions*3,
            "rgb_24_bit_colors": 2**24,
            "stride": stride, "latent_side": latent_side,
            "latent_positions": latent_positions, "codebook": codebook,
            "fixed_bits_per_code": code_bits,
            "position_ratio": image_positions/latent_positions,
            "raw_bits": raw_bits, "raw_bytes": raw_bits//8,
            "raw_MiB": raw_bits/8/(1024**2),
            "latent_bits": latent_bits, "latent_bytes": latent_bits/8,
            "latent_KiB": latent_bits/8/1024,
            "fixed_payload_ratio": raw_bits/latent_bits,
        },
        "audio": {
            "seconds": seconds, "sample_rate": sample_rate,
            "channels": 1, "bits_per_sample": 16, "hop": hop,
            "frames_per_second": sample_rate/hop,
            "codebooks": audio_codebooks, "codebook": audio_codebook,
            "fixed_bits_per_code": audio_code_bits,
            "samples": audio_samples, "frames": audio_frames, "codes": audio_codes,
            "raw_bits_per_second": sample_rate*16,
            "codec_bits_per_second": sample_rate/hop*audio_codebooks*audio_code_bits,
            "raw_bytes": audio_samples*16//8,
            "codec_bytes": audio_codes*audio_code_bits/8,
            "sample_to_code_ratio": audio_samples/audio_codes,
            "payload_ratio": (audio_samples*16)/(audio_codes*audio_code_bits),
            "serial_all_code_slots": audio_codes,
            "parallel_codebooks_per_frame_rounds": audio_frames,
        },
        "lecture_audio_22000_60_seconds_samples": 22000*60,
    }

def length_budget():
    lengths, probabilities, capacity = [2, 3, 4], [.2, .5, .3], 6
    rows = [{"content_length": n, "probability": p,
             "allocated_slots": capacity, "end_slots": 1,
             "discarded_after_end": capacity-n-1}
            for n, p in zip(lengths, probabilities)]
    example = ["今", "天", "晴", "<END>", "雨", "雲"]
    cut = example.index("<END>")
    return {
        "rows": rows, "capacity": capacity,
        "mean_content_length": sum(n*p for n,p in zip(lengths, probabilities)),
        "mean_discarded_after_end": sum(r["probability"]*r["discarded_after_end"] for r in rows),
        "example_slots": example, "kept_output": example[:cut],
        "end_position_one_based": cut+1,
    }

def work_schedules(side=1024, iterations=8, capacities=(1,4,16,64,256,1024,4096,16384,1048576)):
    n = side*side
    scales = []
    k = 4
    while k <= side:
        scales.append(k)
        k *= 2
    groups = {
        "逐像素 AR": {"group_sizes": [1], "repeats": n},
        "一次平行": {"group_sizes": [n], "repeats": 1},
        f"{iterations} 輪平行": {"group_sizes": [n], "repeats": iterations},
        "逐尺度": {"group_sizes": [k*k for k in scales], "repeats": 1},
    }
    rows = []
    for name, config in groups.items():
        sizes, repeats = config["group_sizes"], config["repeats"]
        rows.append({
            "name": name, **config,
            "rounds": len(sizes)*repeats,
            "output_slot_updates": sum(sizes)*repeats,
            "ticks": [sum(math.ceil(m/p) for m in sizes)*repeats for p in capacities],
        })
    return {"side": side, "scales": scales, "capacities": list(capacities),
            "rows": rows, "tick_definition": "One output-slot job per lane per tick; a barrier after each group; zero launch cost."}

def run(weights=(.4,.35,.25), seed=20261112, samples=20000,
        side=1024, stride=16, iterations=8, audio_codebooks=8):
    return {
        "source_words": source_words(),
        "patterns": pattern_distribution(weights, seed, samples),
        "representations": representation_budget(side=side, stride=stride,
                                                 audio_codebooks=audio_codebooks),
        "lengths": length_budget(),
        "work": work_schedules(side=side, iterations=iterations),
        "latent_schedule": {
            "ar_rounds": (side//stride)**2,
            "parallel_rounds": iterations,
            "parallel_output_slot_updates": iterations*(side//stride)**2,
            "final_decoder_calls": 1,
            "decoder_calls_with_preview_every_round": iterations,
        },
    }

def save_figure(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

def plot_all(results, figure_dir=DEFAULT_FIGURES):
    figure_dir = Path(figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    def finish(fig, name):
        p = figure_dir/(name+".png")
        save_figure(fig,p);paths.append(p)
    # Five training rows: first and second character probabilities.
    w = results["source_words"]
    fig, axes = plt.subplots(1,2,figsize=(10.5,3.8),layout="constrained")
    for ax, key, title in zip(axes,["joint","independent"],["原資料的配對","各位置獨立抽樣"]):
        arr=np.array(w[key]);ax.imshow(arr,vmin=0,vmax=.4,cmap="Blues")
        ax.set_xticks(range(4),w["second"]);ax.set_yticks(range(2),w["first"])
        ax.set_xlabel("第二個字");ax.set_ylabel("第一個字");ax.set_title(title)
        for i in range(2):
            for j in range(4):
                ax.text(j,i,f"{arr[i,j]:.2f}",ha="center",va="center",
                        color="white" if arr[i,j]>.25 else "#152236")
    axes[1].add_patch(Rectangle((2.5,-.5),1,1,fill=False,edgecolor="#b52c36",linewidth=3))
    finish(fig,"word-pairs")
    # Explicit length versus allocated slots.
    l=results["lengths"];fig,ax=plt.subplots(figsize=(10.5,3.5),layout="constrained")
    for row,r in enumerate(l["rows"]):
        n=r["content_length"]
        for col in range(l["capacity"]):
            kind="內容" if col<n else ("END" if col==n else "略去")
            color={"內容":"#81b8da","END":"#f2c869","略去":"#e7e9ed"}[kind]
            ax.add_patch(Rectangle((col,row),.94,.8,facecolor=color,edgecolor="white"))
            ax.text(col+.47,row+.4,kind,ha="center",va="center")
        ax.text(-.15,row+.4,f"L={n}，p={r['probability']:.1f}",ha="right",va="center")
    ax.set_xlim(-1.6,6);ax.set_ylim(3,-.15);ax.axis("off")
    ax.set_title(f"每列配置 {l['capacity']} 格；遇到 END 後留下前面的內容")
    finish(fig,"length-slots")
    # Three coherent patterns and their deterministic summaries.
    p=results["patterns"];patterns=np.array(p["patterns"])
    grids=list(patterns)+[np.array(p["marginal_one"]),np.array(p["greedy"]),np.array([1,1,1,0])]
    titles=[f"{name}：p={prob:.2f}" for name,prob in zip(LABELS,p["weights"])]
    titles += ["各格平均值","各格取最大機率","獨立抽樣可能出現"]
    fig,axes=plt.subplots(2,3,figsize=(9,6.5),layout="constrained")
    for ax,g,title in zip(axes.flat,grids,titles):
        g=np.asarray(g).reshape(2,2);ax.imshow(g,cmap="Blues",vmin=0,vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j,i,f"{g[i,j]:.2f}",ha="center",va="center",
                        color="white" if g[i,j]>.5 else "#152236")
        ax.set_title(title);ax.set_xticks([]);ax.set_yticks([])
    finish(fig,"shared-patterns")
    fig,ax=plt.subplots(figsize=(11,4.5),layout="constrained")
    keep=[i for i,s in enumerate(p["states"]) if s[0]=="1"]
    x=np.arange(len(keep))
    for offset,key,label,color in [(-.25,"target","目標","#247aa9"),(0,"independent","各格獨立","#d38b32"),(.25,"shared_latent","共享 Z","#498c64")]:
        ax.bar(x+offset,np.array(p[key])[keep],width=.24,label=label,color=color)
    ax.set_xticks(x,[p["states"][i] for i in keep])
    ax.set_ylim(0,max(max(p["target"]),max(p["independent"]))*1.3)
    ax.set_xlabel("四格依左上、右上、左下、右下排列");ax.set_ylabel("完整圖樣的機率")
    ax.set_title(f"資料內三種圖樣的合計機率：獨立 {p['valid_probability_independent']:.0%}，共享 Z {p['valid_probability_shared']:.0%}")
    ax.legend(ncol=3,loc="upper right")
    finish(fig,"joint-distribution")
    # Unit counts and fixed-width payloads.
    r=results["representations"];im,au=r["image"],r["audio"]
    fig,axes=plt.subplots(2,2,figsize=(11,8),layout="constrained")
    panels=[
        (axes[0,0],["像素位置","latent 位置"],[im["pixels"],im["latent_positions"]],"影像：位置數"),
        (axes[0,1],["取樣點","codec 時間格","所有碼本索引"],[au["samples"],au["frames"],au["codes"]],f"音訊：{au['seconds']} 秒的單位數"),
        (axes[1,0],["24-bit RGB","定長 latent 索引"],[im["raw_bytes"],im["latent_bytes"]],"影像：bytes"),
        (axes[1,1],["16-bit PCM","定長 codec 索引"],[au["raw_bytes"],au["codec_bytes"]],"音訊：bytes"),
    ]
    for ax,labels,values,title in panels:
        ax.bar(range(len(values)),values,color=["#497c9c","#62a489","#d6a254"][:len(values)])
        ax.set_xticks(range(len(values)),labels,fontsize=10);ax.set_yscale("log")
        ax.set_ylim(1,max(values)*4);ax.set_title(title)
        for i,v in enumerate(values):ax.text(i,v*1.15,f"{v:,.0f}",ha="center",fontsize=11)
    finish(fig,"representation-budget")
    work=results["work"];rows=work["rows"]
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    for ax,key,title in zip(axes,["rounds","output_slot_updates"],["相依的生成輪次","所有輸出位置的更新次數"]):
        vals=[r[key] for r in rows];ax.bar(range(len(rows)),vals,color=["#497c9c","#62a489","#d6a254","#9b78b4"])
        ax.set_xticks(range(len(rows)),[r["name"] for r in rows],rotation=15)
        ax.set_yscale("log");ax.set_ylim(.6,max(vals)*7);ax.set_title(title)
        for i,v in enumerate(vals):ax.text(i,v*1.3,f"{v:,}",ha="center",fontsize=10)
    fig.suptitle("像素空間的四種排程：每次更新一個輸出位置算一份工作")
    finish(fig,"rounds-and-work")
    fig,ax=plt.subplots(figsize=(10.5,5),layout="constrained")
    for r in rows:ax.loglog(work["capacities"],r["ticks"],marker="o",label=r["name"])
    ax.set_xlabel("可同時處理的輸出位置數 P");ax.set_ylabel("排程 tick（每位置一份工作）")
    ax.set_title("有限平行容量：每輪各位置分批完成，再進下一輪")
    ax.grid(alpha=.2,which="both");ax.legend()
    finish(fig,"finite-workers")
    return paths

def save_results(results, output_dir=DEFAULT_OUTPUT):
    output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=True)
    p=output_dir/"results.json"
    p.write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return p

if __name__=="__main__":
    results=run()
    result_path=save_results(results)
    figures=plot_all(results)
    print(json.dumps({"results":result_path.as_posix(),"figures":[p.as_posix() for p in figures],
                     "word_pair_valid":results["source_words"]["valid_probability_under_independent"],
                     "pattern_valid":results["patterns"]["valid_probability_independent"],
                     "mean_pixel_mse":results["patterns"]["conditional_mean_pixel_mse"]},
                    ensure_ascii=False))
