from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

root=Path(__file__).resolve().parents[1]
d=json.loads((root/"experiments/output/morning-speaker-local-conv/results.json").read_text(encoding="utf-8"))
font=FontProperties(fname=r"C:\Windows\Fonts\msjh.ttc")
plt.rcParams.update({"font.family":font.get_name(),"axes.unicode_minus":False,"font.size":12})
fig,axes=plt.subplots(1,2,figsize=(13.2,5),gridspec_kw={"width_ratios":[1.65,1]})
fig.subplots_adjust(left=.075,right=.98,bottom=.19,top=.80,wspace=.30)
p=d["padding"];t=p["short_length"];x=np.arange(1,t+1)
axes[0].plot(x,p["unmasked_frame_max_difference"],color="#cf5540",lw=2.4,label="depthwise 前保留 padding 值")
axes[0].plot(x,p["masked_frame_max_difference"],color="#167f86",lw=2.4,label="depthwise 前把 padding 歸零")
axes[0].axvspan(t-7.5,t+.5,color="#e5a765",alpha=.17)
axes[0].set(xlim=(1,t+.5),xlabel="短句中的有效音框",ylabel="卷積分支輸出的最大絕對差")
axes[0].set_title("同一句：單獨處理 vs. 放進較長的 batch",fontproperties=font,pad=18)
axes[0].grid(axis="y",alpha=.22)
axes[0].legend(loc="upper left",prop=font,frameon=False,fontsize=10)
axes[0].text(t-3.5,axes[0].get_ylim()[1]*.91,"末 8 格",ha="center",fontproperties=font,fontsize=11,color="#815634")
vals=[d["padding_toy"]["alone"][-1],d["padding_toy"]["zero_before_pointwise_only"][-1],d["padding_toy"]["zero_after_gate"][-1]]
bars=axes[1].bar(np.arange(3),vals,color=["#516c85","#cf5540","#167f86"],width=.62)
axes[1].set_xticks(np.arange(3),["單獨處理","只在最初\n補零","GLU 後\n再歸零"],fontproperties=font)
axes[1].set(ylim=(0,3.6),ylabel="兩點算例：最後一格的卷積輸出")
axes[1].set_title("bias 會讓 padded zero 再變成非零",fontproperties=font,pad=18)
for bar,v in zip(bars,vals):axes[1].text(bar.get_x()+bar.get_width()/2,v+.07,f"{v:.1f}",ha="center",fontsize=14)
axes[1].grid(axis="y",alpha=.22);axes[1].set_axisbelow(True)
fig.suptitle("卷積會讀鄰居，所以 padding 要在時間卷積前歸零",fontproperties=font,fontsize=18,y=.97)
fig.text(.075,.035,"左：2022 真實特徵，裁成 96 與 128 frames；kernel=17、eval、CPU float32。右：本文可重算的兩點算例。",fontproperties=font,fontsize=11,color="#52626b")
out=root/"assets/experiments/morning-speaker-local-conv";out.mkdir(parents=True,exist_ok=True)
fig.savefig(out/"padding-before-depthwise.png",dpi=110,facecolor="white")
print(json.dumps({"path":(out/"padding-before-depthwise.png").relative_to(root).as_posix(),"width":1452,"height":550,"padding":{k:v for k,v in p.items() if "frame_" not in k}},ensure_ascii=False))
