"""Follow-up to the observed rare-state failures in seeds 29 and 43."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from policy_gradient_supplement2018 import train_run, SEEDS, save_plot

root=Path(__file__).resolve().parents[1]
out=root/"sources/experiments/policy-gradient-supplement-2018"
main=json.loads((out/"results.json").read_text(encoding="utf-8"))
runs=[]
for seed in SEEDS:
    r=train_run(seed,"on_policy_weighted",baseline=2.)
    np.savez_compressed(out/f"baseline2-seed{seed}.npz",**{k:v for k,v in r.items() if isinstance(v,np.ndarray)})
    runs.append(r)
    print(json.dumps({"seed":seed,"baseline":2.,"final_J":float(r["expected_returns"][-1]),"s0_best_action_probability":float(r["policies"][-1,0,0])}),flush=True)
figdir=root/"assets/diagrams/policy-gradient-supplement-2018"
fig,axes=plt.subplots(1,3,figsize=(10,3.7),sharey=True)
for seed,r,ax in zip(SEEDS,runs,axes):
    old=np.load(out/f"on_policy_weighted-seed{seed}.npz")
    ax.plot(old["expected_returns"],color="#b96035",label="Weight = reward")
    ax.plot(r["expected_returns"],color="#007c91",label="Weight = reward - 2")
    ax.axhline(3,color="#777777",linestyle="--")
    ax.set(title=f"Seed {seed}",xlabel="Optimizer updates",ylim=(1.95,3.04))
axes[0].set_ylabel("Exact expected reward");axes[0].legend(fontsize=8)
fig.tight_layout();save_plot(fig,figdir/"figure-11-baseline-followup.png")
fig,axes=plt.subplots(1,2,figsize=(9,4))
for seed,r,color in zip(SEEDS,runs,["#007c91","#7160a6","#b96035"]):
    old=np.load(out/f"on_policy_weighted-seed{seed}.npz")
    axes[0].plot(old["policies"][:,0,0],color=color,label=f"Seed {seed}")
    axes[1].plot(r["policies"][:,0,0],color=color,label=f"Seed {seed}")
for ax in axes:
    ax.set(xlabel="Optimizer updates",ylabel="P(best action A | rare state s0)",ylim=(0,1.03))
    ax.legend(fontsize=8)
axes[0].set_title("Positive reward weights")
axes[1].set_title("Centered weights: reward - 2")
fig.tight_layout();save_plot(fig,figdir/"figure-12-rare-state.png")
result=dict(reason="Follow-up after two of three original on-policy runs selected B, worth 2, in rare state s0 where A is worth 3.",
    protocol=dict(baseline=2.,same_actor_and_uniform_tapes=True,optimizer="SGD",learning_rate=.5,updates=300,batch_size=96,
        weights="reward minus a fixed action-independent baseline",other_changes=[]),
    counts=dict(runs=3,optimizer_updates=900,fresh_environment_interactions=86400,processed_training_rows=86400,parameter_snapshots=903),
    runs=[dict(seed=r["seed"],final_J=float(r["expected_returns"][-1]),final_policy=r["policies"][-1].tolist(),
        final_state_values=r["state_values"][-1].tolist(),final_loss=float(r["losses"][-1]),
        arrays=f"sources/experiments/policy-gradient-supplement-2018/baseline2-seed{r['seed']}.npz") for r in runs],
    figures=[f"assets/diagrams/policy-gradient-supplement-2018/figure-{name}.png" for name in ["11-baseline-followup","12-rare-state"]])
(out/"baseline-followup.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps(result["counts"]),flush=True)
