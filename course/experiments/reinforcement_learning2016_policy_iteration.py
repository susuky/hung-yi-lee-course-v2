from pathlib import Path
import numpy as np
import torch
from reinforcement_learning2016 import Actor, SEEDS, EYE, values_np, dump
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/output/reinforcement-learning-2016'
def show_table(headers, rows):
    print(headers)
    for row in rows: print(row)
iteration_policy=torch.softmax(Actor(SEEDS[0])(EYE),dim=-1).detach().numpy()
policy_iterations=[]
for iteration in range(3):
    pv,pq=values_np(iteration_policy)
    best_actions=np.argmax(pq,axis=1)
    policy_iterations.append({
        'iteration':iteration,'policy':iteration_policy.tolist(),
        'values':pv.tolist(),'q':pq.tolist(),'greedy_actions':best_actions.tolist()
    })
    iteration_policy=np.eye(2)[best_actions]
dump(OUT/'policy-improvement.json',policy_iterations)
show_table(['目前策略','入口 V','入口 Q(a=0)','入口 Q(a=1)','下一個 greedy actor'],[
    [r['iteration'],f"{r['values'][0]:.9f}",f"{r['q'][0][0]:.9f}",f"{r['q'][0][1]:.9f}",r['greedy_actions']]
    for r in policy_iterations])
