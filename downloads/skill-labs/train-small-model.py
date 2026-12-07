"""Run: python train-small-model.py. Fixed train/validation split, standard-library logistic regression."""
import json,math,random
SEED=17
EPOCHS=300
LEARNING_RATE=0.15
L2_VALUES=[0.0,0.01,1.0]
def sigmoid(x):return 1/(1+math.exp(-max(-40,min(40,x))))
def data():
    rng=random.Random(SEED);rows=[]
    for i in range(300):
        x1,x2=rng.gauss(0,1),rng.gauss(0,1)
        y=int(x1+0.7*x2+rng.gauss(0,0.4)>0)
        rows.append((x1,x2,y))
    return rows[:240],rows[240:]
def metrics(rows,w):
    probabilities=[sigmoid(w[0]+w[1]*x+w[2]*z) for x,z,y in rows]
    return {"accuracy":sum((p>=0.5)==y for p,(_,_,y) in zip(probabilities,rows))/len(rows),
            "log_loss":-sum(y*math.log(max(p,1e-12))+(1-y)*math.log(max(1-p,1e-12)) for p,(_,_,y) in zip(probabilities,rows))/len(rows)}
def fit(train,l2):
    w=[0.,0.,0.]
    for epoch in range(EPOCHS):
        grad=[0.,0.,0.]
        for x,z,y in train:
            error=sigmoid(w[0]+w[1]*x+w[2]*z)-y
            for j,f in enumerate([1,x,z]):grad[j]+=error*f/len(train)
        w=[a-LEARNING_RATE*(g+(l2*a if j else 0)) for j,(a,g) in enumerate(zip(w,grad))]
    return w
def run():
    train,valid=data()
    return {"seed":SEED,"train_count":len(train),"validation_count":len(valid),
            "runs":[{"l2":l2,"weights":(w:=fit(train,l2)),"train":metrics(train,w),"validation":metrics(valid,w)} for l2 in L2_VALUES]}
if __name__=="__main__":print(json.dumps(run(),indent=2))
