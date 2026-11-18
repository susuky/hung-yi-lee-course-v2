"""Small arithmetic and signal examples for the visual-tokenization lesson."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/morning-visualtokens2026"
FIG=ROOT/"assets/diagrams/morning-visualtokens2026"
OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
n=np.arange(256)
wave=np.sin(2*np.pi*1000*n/16000)+.4*np.sin(2*np.pi*3000*n/16000)
circular=np.roll(wave,1)
zero=np.concatenate(([0.],wave[:-1]))
signals={}
for name,other in [("circular",circular),("zero_padding",zero)]:
 signals[name]={"sample_mse":float(np.mean((wave-other)**2)),
                "max_fft_magnitude_difference":float(np.max(np.abs(np.abs(np.fft.rfft(wave))-np.abs(np.fft.rfft(other)))))}
old_count=4.
old_sum=np.array([4.,4.])
batch=np.array([[1.2,.7],[1.6,.9]])
decay=.9
new_count=decay*old_count+(1-decay)*len(batch)
new_sum=decay*old_sum+(1-decay)*batch.sum(0)
orig=np.array([-1.,1.]);swapped=orig[::-1]
data={"waveform":{"definition":"sin(2*pi*1000*n/16000)+0.4*sin(2*pi*3000*n/16000)",
                  "samples":256,"sample_rate":16000,"shift_samples":1,
                  "shift_microseconds":62.5,"signals":signals},
      "ema":{"old_count":old_count,"old_sum":old_sum.tolist(),"batch":batch.tolist(),
             "decay":decay,"new_count":new_count,"new_sum":new_sum.tolist(),
             "new_embedding":(new_sum/new_count).tolist(),"batch_mean":batch.mean(0).tolist()},
      "paired_swap":{"input":orig.tolist(),"reconstruction":swapped.tolist(),
                     "paired_mse":float(np.mean((orig-swapped)**2)),
                     "absolute_feature_mse":float(np.mean((abs(orig)-abs(swapped))**2)),
                     "real_sorted":sorted(orig.tolist()),"reconstructed_sorted":sorted(swapped.tolist())},
      "budgets":{"rgb_uint8_bytes":256*256*3,"image_1024_tokens_k8192_bits":1024*13,
                 "image_1024_tokens_k8192_bytes":1024*13/8,"continuous_256x16_fp16_bytes":256*16*2,
                 "discrete_256_k8192_bytes":256*13/8,
                 "soundstream_75hz_8x1024_bps":75*8*10}}
(OUT/"mechanics-extra.json").write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
font_manager.fontManager.addfont("C:/Windows/Fonts/msjh.ttc")
plt.rcParams.update({"font.family":"Microsoft JhengHei","font.size":14,"axes.unicode_minus":False})
fig,axes=plt.subplots(2,1,figsize=(9,7),layout="constrained")
time=n[:48]/16.
axes[0].plot(time,wave[:48],label="原訊號",linewidth=2)
axes[0].plot(time,zero[:48],label="右移一點，前端補零",linestyle="--",linewidth=2)
axes[0].set(xlabel="時間（毫秒）",ylabel="振幅",title="一個取樣點 = 62.5 微秒")
axes[0].legend();axes[0].grid(alpha=.2)
freq=np.fft.rfftfreq(256,1/16000)
axes[1].plot(freq/1000,np.abs(np.fft.rfft(wave)),label="原訊號",linewidth=3)
axes[1].plot(freq/1000,np.abs(np.fft.rfft(circular)),label="循環右移一點",linestyle="--",linewidth=2)
axes[1].set(xlabel="頻率（kHz）",ylabel="DFT 幅度",title="循環平移保留每個頻率的幅度")
axes[1].legend();axes[1].grid(alpha=.2)
fig.savefig(FIG/"waveform-boundaries.png",dpi=150,bbox_inches="tight")
plt.close(fig)
print(json.dumps(data,ensure_ascii=False))
