"""Run: python reinforcement.py. Five-state chain, 20% reversed action, terminal goal at 4."""
import json,random
GAMMA=0.95
SLIP=0.2
EPISODES=1200
def transitions(state,action):
    if state==4:return [(1.,4,0.)]
    out=[]
    for probability,direction in [(1-SLIP,action),(SLIP,-action)]:
        target=max(0,min(4,state+direction))
        reward=1. if target==4 else -0.02
        out.append((probability,target,reward))
    return out
def action_value(values,state,action):
    return sum(p*(reward+GAMMA*values[target]) for p,target,reward in transitions(state,action))
def oracle():
    values=[0.]*5
    for _ in range(10000):
        updated=[max(action_value(values,s,a) for a in [-1,1]) for s in range(4)]+[0.]
        difference=max(abs(a-b) for a,b in zip(values,updated));values=updated
        if difference<1e-12:break
    return values
def learn(seed):
    rng=random.Random(seed);q=[[0.,0.] for _ in range(5)]
    for episode in range(EPISODES):
        state=0
        for _ in range(100):
            action=rng.randrange(2) if rng.random()<0.15 else max(range(2),key=q[state].__getitem__)
            choices=transitions(state,[-1,1][action])
            _,target,reward=choices[0] if rng.random()<choices[0][0] else choices[1]
            alpha=0.15
            q[state][action]+=alpha*(reward+GAMMA*max(q[target])-q[state][action])
            state=target
            if state==4:break
    return {"seed":seed,"q":q,"policy":[[-1,1][max(range(2),key=q[s].__getitem__)] for s in range(4)]}
def run():
    values=oracle()
    return {"gamma":GAMMA,"slip":SLIP,"optimal_values":values,
            "bellman_residual":max(abs(values[s]-max(action_value(values,s,a) for a in [-1,1])) for s in range(4)),
            "runs":[learn(seed) for seed in [1,7,17]]}
if __name__=="__main__":print(json.dumps(run(),indent=2))
