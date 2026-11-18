"""Small exact inverse-reward and adversarial-imitation calculations."""
from pathlib import Path
import json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/q-learning-2018"
def softmax(z):
    x=np.exp(z-np.max(z));return x/x.sum()
def js(p,q):
    m=(p+q)/2
    return .5*np.sum(p*np.log(p/m))+.5*np.sum(q*np.log(q/m))
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    f=np.array([[1.,0.],[0.,1.],[0.,0.]])
    expert=np.array([.7,.2,.1]);theta=np.zeros(2);history=[]
    for k in range(401):
        reward=f@theta;q=softmax(reward);gradient=f.T@(expert-q)
        history.append(dict(step=k,theta=theta.tolist(),reward=reward.tolist(),probabilities=q.tolist(),gradient=gradient.tolist(),cross_entropy=float(-expert@np.log(q)),feature_error=float(np.linalg.norm(f.T@(q-expert)))))
        theta+=.8*gradient
    final_theta=np.array(history[-1]["theta"])
    shifted=softmax(f@final_theta+8)
    ambiguity_f=np.array([[1.,0.],[0.,1.],[.4,.4]])
    weights=np.array([[2.,0.],[3.,1.],[1.,-3.]])
    scores=weights@ambiguity_f.T
    p=np.array([.6,.3,.1]);theta=np.log([.1,.2,.7]);adversarial=[]
    for k in range(501):
        q=softmax(theta)
        dagent=q/(p+q);dexpert=1-dagent
        reward=-np.log(dagent)
        gradient=q*(reward-q@reward)
        adversarial.append(dict(step=k,theta=theta.tolist(),learner=q.tolist(),D_agent=dagent.tolist(),D_expert=dexpert.tolist(),reward=reward.tolist(),gradient=gradient.tolist(),js=float(js(p,q)),tv=float(.5*np.abs(p-q).sum())))
        theta+=.2*gradient
    result=dict(maxent=dict(kind="three available one-step trajectories with uniform base measure",features=f.tolist(),expert=expert.tolist(),learning_rate=.8,updates=400,history=history,shifted_reward_probabilities=shifted.tolist(),constant_reward_shift=8),
       ambiguity=dict(features=ambiguity_f.tolist(),weights=weights.tolist(),scores=scores.tolist(),best_trajectory=scores.argmax(1).tolist()),
       adversarial=dict(kind="one-state three-action exact occupancy matching, optimal discriminator each round, plain gradient ascent, entropy coefficient zero",expert=p.tolist(),learning_rate=.2,updates=500,history=adversarial,discriminator_convention="D_agent=q/(p+q); D_expert=1-D_agent; actor reward=-log(D_agent); discriminator held fixed during actor step"),
       bc_distribution_shift=dict(per_step_error=.02,horizons=[1,10,30,50,100],probability_at_least_one_error=[1-.98**t for t in [1,10,30,50,100]],assumption="independent error events for this calculation; later state shift is a separate effect"))
    (OUT/"imitation-mechanisms.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"maxent_final":history[-1],"gail_final":adversarial[-1],"ambiguity":result["ambiguity"]},ensure_ascii=False),flush=True)
if __name__=="__main__":main()
