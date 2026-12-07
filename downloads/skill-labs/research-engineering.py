"""Run: python research-engineering.py. Compare signal and shortcut features under distribution shift."""
import json,math,random,statistics
SEEDS=list(range(10))
EPOCHS=180
def sigmoid(x):return 1/(1+math.exp(-max(-40,min(40,x))))
def data(seed,polarity,count):
    rng=random.Random(seed);rows=[]
    for _ in range(count):
        y=rng.choice([-1,1]);signal=y+rng.gauss(0,1.2);shortcut=polarity*y+rng.gauss(0,0.1)
        rows.append((signal,shortcut,(y+1)/2))
    return rows
def fit(rows,use_shortcut):
    w=[0.,0.,0.]
    for _ in range(EPOCHS):
        grad=[0.,0.,0.]
        for signal,shortcut,y in rows:
            features=[1,signal,shortcut if use_shortcut else 0]
            error=sigmoid(sum(a*b for a,b in zip(w,features)))-y
            for j,x in enumerate(features):grad[j]+=error*x/len(rows)
        w=[a-0.15*g for a,g in zip(w,grad)]
    return w
def accuracy(rows,w,use_shortcut):
    return sum((sigmoid(w[0]+w[1]*signal+w[2]*(shortcut if use_shortcut else 0))>=0.5)==bool(y)
               for signal,shortcut,y in rows)/len(rows)
def run():
    rows=[]
    for seed in SEEDS:
        train=data(seed,1,180);iid=data(seed+100,1,60);shift=data(seed+200,-1,60)
        for use_shortcut in [True,False]:
            w=fit(train,use_shortcut)
            rows.append({"seed":seed,"model":"all_features" if use_shortcut else "signal_only",
                         "train":accuracy(train,w,use_shortcut),"iid":accuracy(iid,w,use_shortcut),
                         "shift":accuracy(shift,w,use_shortcut)})
    differences=[next(x["shift"] for x in rows if x["seed"]==s and x["model"]=="signal_only")-
                 next(x["shift"] for x in rows if x["seed"]==s and x["model"]=="all_features") for s in SEEDS]
    rng=random.Random(999);bootstrap=sorted(statistics.mean(rng.choices(differences,k=len(differences))) for _ in range(2000))
    return {"seeds":SEEDS,"runs":rows,"paired_shift_accuracy_gain":statistics.mean(differences),
            "seed_bootstrap_95_interval":[bootstrap[49],bootstrap[1949]]}
if __name__=="__main__":print(json.dumps(run(),indent=2))
