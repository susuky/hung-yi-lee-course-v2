"""第 7 講：用可列舉的小模型算清 CE、policy gradient 與停止機率。"""
from pathlib import Path
import json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image

OUT = Path("experiments/morning_llmjourney2025")
ASSETS = Path("assets/experiments/morning-llmjourney2025")
OUT.mkdir(parents=True, exist_ok=True)
ASSETS.mkdir(parents=True, exist_ok=True)
font = FontProperties(fname="C:/Windows/Fonts/msjh.ttc")
plt.rcParams.update({"font.family": [font.get_name(), "DejaVu Sans"], "font.size": 13, "axes.spines.top":False, "axes.spines.right":False})

def softmax(z):
    e = np.exp(np.array(z, dtype=float) - np.max(z))
    return e / e.sum()

probs = np.array([0.6, 0.8, 0.5])
token_nll = -np.log(probs)
p = np.array([0.2, 0.3, 0.5])
reward = np.array([1., 0., -1.])
z = np.log(p)
expected = float(p @ reward)
advantage = reward - expected
gradient = p * advantage
eta = 1.0
p_after = softmax(z + eta * gradient)
eps = 1e-5
numerical = []
for k in range(3):
    delta = np.zeros(3)
    delta[k] = eps
    numerical.append(float((softmax(z+delta) @ reward - softmax(z-delta) @ reward)/(2*eps)))
shifted_gradient = p * ((reward + 5) - float(p @ (reward + 5)))
sft_gradient_ascent = np.array([1., 0., 0.]) - p
p_sft = softmax(z + eta*sft_gradient_ascent)
assert np.allclose(numerical, gradient, atol=1e-9)
assert np.allclose(shifted_gradient, gradient, atol=1e-12)
assert abs(gradient.sum()) < 1e-12
assert float(p_after @ reward) > expected
tokens = 15e12
pages = tokens / 1000
eos_values = [0.05, 0.2]
results = {
    "type":"exact_enumeration_and_arithmetic_not_language_model_training",
    "cross_entropy":{"conditional_probabilities":probs.tolist(),"token_nll":token_nll.tolist(),"sequence_probability":float(probs.prod()),"total_nll":float(token_nll.sum()),"mean_nll":float(token_nll.mean())},
    "policy_gradient":{"p_before":p.tolist(),"reward":reward.tolist(),"expected_before":expected,"advantage":advantage.tolist(),"logit_gradient":gradient.tolist(),"finite_difference":numerical,"learning_rate":eta,"p_after":p_after.tolist(),"expected_after":float(p_after@reward),"constant_reward_shift":5,"shifted_gradient":shifted_gradient.tolist(),"sft_target_A_logit_gradient_ascent":sft_gradient_ascent.tolist(),"sft_p_after":p_sft.tolist()},
    "data_scale":{"tokens":tokens,"tokens_per_page":1000,"pages":pages,"pages_per_cm":100,"stack_km":pages/100/100000,"seconds_per_page":10,"years_365_days":pages*10/(365*24*3600)},
    "fixed_compute":{"C_FLOPs":5.88e21,"examples":[{"parameters_B":n,"training_tokens_B":d,"D_per_N":d/n} for n,d in [(3.5,280),(7,140),(14,70)]]},
    "eos_geometric":[{"p_eos":q,"expected_non_eos_tokens":(1-q)/q} for q in eos_values],
    "checks":{"central_difference_max_abs_error":float(np.max(np.abs(np.array(numerical)-gradient))),"reward_shift_same_gradient":bool(np.allclose(shifted_gradient,gradient))},
}
fig,ax=plt.subplots(figsize=(10.5,4.2),layout="constrained")
x=np.arange(3)
bars=ax.bar(x,token_nll,color=["#22635a","#428b80","#7186aa"],width=.6)
ax.set_xticks(x,["玉｜問題","山｜問題＋玉","EOS｜問題＋玉山"])
ax.set_ylabel("−ln P（正確下一個 token）")
ax.set_title("同一句參考答案，三個固定前綴各算一次 loss",loc="left",pad=18)
ax.set_ylim(0,1.02)
for i,b in enumerate(bars):
 ax.text(b.get_x()+b.get_width()/2,b.get_height()+.025,f"P = {probs[i]:.1f}\nloss = {token_nll[i]:.4f}",ha="center",fontsize=12)
ax.text(.02,.94,f"序列機率 = 0.6 × 0.8 × 0.5 = 0.24\n總 loss = {token_nll.sum():.4f}；每 token 平均 = {token_nll.mean():.4f}",transform=ax.transAxes,va="top",fontsize=12)
fig.savefig(ASSETS/"cross_entropy.png",dpi=160);plt.close(fig)

fig,axs=plt.subplots(1,2,figsize=(12.6,4.5),layout="constrained",gridspec_kw={"width_ratios":[1.45,1]})
w=.34;x=np.arange(3)
axs[0].bar(x-w/2,p,w,label="更新前",color="#7186aa")
axs[0].bar(x+w/2,p_after,w,label="更新後",color="#22635a")
axs[0].set_xticks(x,["A：reward +1","B：reward 0","C：reward −1"])
axs[0].set_ylim(0,.61);axs[0].set_ylabel("回答被抽到的機率")
axs[0].set_title("三個答案完全列舉：一次 policy-gradient 更新",loc="left",pad=16)
axs[0].legend(frameon=False,loc="upper left")
for k in range(3):
 axs[0].text(k-w/2,p[k]+.015,f"{p[k]:.3f}",ha="center",fontsize=11)
 axs[0].text(k+w/2,p_after[k]+.015,f"{p_after[k]:.3f}",ha="center",fontsize=11)
axs[1].bar(["更新前","更新後"],[expected,float(p_after@reward)],color=["#7186aa","#22635a"],width=.5)
axs[1].axhline(0,color="#888",linewidth=.8);axs[1].set_ylim(-.36,.1)
axs[1].set_ylabel("期望報酬 J = Σ pᵢrᵢ")
axs[1].set_title("更新的是平均能拿到多少分",loc="left",pad=16)
for k,v in enumerate([expected,float(p_after@reward)]):
 axs[1].text(k,v-.025,f"{v:.4f}",ha="center",va="top")
fig.savefig(ASSETS/"policy_gradient.png",dpi=160);plt.close(fig)

fig,ax=plt.subplots(figsize=(10.5,4.2),layout="constrained")
q=np.linspace(.025,.5,250)
ax.plot(q,(1-q)/q,color="#22635a",linewidth=2.5)
for qe in eos_values:
 val=(1-qe)/qe;ax.scatter([qe],[val],s=70,color="#8d4b63",zorder=3)
 ax.annotate(f"P(EOS) = {qe:.2f} → 平均 {val:.0f} 個內容 token",(qe,val),xytext=(qe+.025,val+2.2),fontsize=12,arrowprops={"arrowstyle":"-","color":"#777"})
ax.set_xlabel("每一步固定的停止機率 P(EOS)");ax.set_ylabel("停止前的平均內容 token 數")
ax.set_title("固定停止機率的小模型：E[N] = (1−p) / p",loc="left",pad=16)
ax.set_xlim(.02,.5);ax.set_ylim(0,42)
fig.savefig(ASSETS/"eos_length.png",dpi=160);plt.close(fig)

results["figures"]=[{"path":p.as_posix(),"width":Image.open(p).width,"height":Image.open(p).height} for p in ASSETS.glob("*.png")]
(OUT/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(results,ensure_ascii=False,indent=2))
