"""Recompute the 2023 lecture's speech positions and an explicit payload example."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

def speech_budget(seconds, vector_dim=80):
    waveform_samples = 16000 * seconds
    vectors = 100 * seconds
    return {
        "seconds": seconds,
        "waveform_samples": waveform_samples,
        "intermediate_vectors": vectors,
        "sequential_position_ratio": waveform_samples / vectors,
        "pcm_16bit_bytes": waveform_samples * 2,
        "vector_dimension": vector_dim,
        "float32_vector_bytes": vectors * vector_dim * 4,
    }

def run():
    rows = [speech_budget(seconds) for seconds in (1, 5, 60)]
    results = {
        "lecture_rates": {"waveform_samples_per_second":16000,"vectors_per_second":100},
        "teaching_assumptions": {
            "one_complete_vector_per_AR_step":True,
            "vector_dimensions":80,
            "vector_dtype_bits":32,
            "pcm_channels":1,
            "pcm_bits":16,
            "payload_only":True,
        },
        "rows":rows,
        "dimension_variants_60_seconds":[speech_budget(60,d) for d in (40,80,160)],
        "interpretation":"Count dependent time positions separately from the payload bits stored at each position."
    }
    out = ROOT / "experiments/output/ar-nar-2023"
    out.mkdir(parents=True, exist_ok=True)
    (out/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    fig, axes = plt.subplots(1,2,figsize=(12.8,5.4),layout="constrained")
    fig.patch.set_facecolor("#faf9f6")
    colors=["#bf6747","#326d78"]
    labels=["16 kHz waveform","100 Hz vectors"]
    row=rows[-1]
    counts=[row["waveform_samples"],row["intermediate_vectors"]]
    bars=axes[0].bar(labels,counts,color=colors,width=.55)
    axes[0].set_yscale("log"); axes[0].set_ylim(1000,3000000)
    axes[0].set_title("Dependent positions for 60 seconds",loc="left",fontweight="bold")
    axes[0].set_ylabel("Positions (log scale)")
    for bar,count in zip(bars,counts):
        axes[0].annotate(f"{count:,}",(bar.get_x()+bar.get_width()/2,count),xytext=(0,6),textcoords="offset points",ha="center",fontweight="bold")
    payloads=[row["pcm_16bit_bytes"],row["float32_vector_bytes"]]
    bars=axes[1].bar(["16-bit mono PCM","80 values x float32"],payloads,color=colors,width=.55)
    axes[1].set_ylim(0,2500000)
    axes[1].set_title("Payload under the stated formats",loc="left",fontweight="bold")
    axes[1].set_ylabel("Bytes")
    axes[1].ticklabel_format(axis="y",style="plain")
    for bar,count in zip(bars,payloads):
        axes[1].annotate(f"{count:,} bytes",(bar.get_x()+bar.get_width()/2,count),xytext=(0,6),textcoords="offset points",ha="center",fontweight="bold")
    for ax in axes:
        ax.set_facecolor("#faf9f6")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.17)
        ax.set_axisbelow(True)
    fig.suptitle("160x fewer sequential positions; equal payload in this 80-dimensional example",fontsize=13,fontweight="bold")
    dest=ROOT/"assets/figures/ar-nar-2023"
    dest.mkdir(parents=True,exist_ok=True)
    fig.savefig(dest/"speech-budget.webp",dpi=150,format="webp")
    plt.close(fig)
    return results

if __name__ == "__main__":
    print(json.dumps(run(),ensure_ascii=False,indent=2))
