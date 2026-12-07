"""Run: python foundations.py. Edit LEARNING_RATES/EPOCHS and compare the held-out MSE."""
import json, math
LEARNING_RATES = [0.01, 0.05, 0.5]
EPOCHS = 200
DATA = [(i / 10, 2 * i / 10 + 1 + (0.08 if i % 2 else -0.08)) for i in range(-30, 31)]
TRAIN = [row for i, row in enumerate(DATA) if i % 5]
TEST = [row for i, row in enumerate(DATA) if not i % 5]
def mse(rows, w, b):
    return sum((w*x+b-y)**2 for x,y in rows) / len(rows)
def gradient(rows, w, b):
    return (2*sum((w*x+b-y)*x for x,y in rows)/len(rows),
            2*sum(w*x+b-y for x,y in rows)/len(rows))
def train(lr):
    w=b=0.0
    history=[]
    for epoch in range(EPOCHS):
        dw,db=gradient(TRAIN,w,b)
        w,b=w-lr*dw,b-lr*db
        loss=mse(TRAIN,w,b)
        if epoch in (0,9,49,EPOCHS-1): history.append([epoch+1,loss])
        if not math.isfinite(loss) or loss>1e100:
            return {"lr":lr,"diverged_at":epoch+1}
    return {"lr":lr,"w":w,"b":b,"train_mse":mse(TRAIN,w,b),"test_mse":mse(TEST,w,b),"history":history}
def run():
    eps=1e-6; w,b=0.7,-0.2
    dw,db=gradient(TRAIN,w,b)
    numerical=[(mse(TRAIN,w+eps,b)-mse(TRAIN,w-eps,b))/(2*eps),
               (mse(TRAIN,w,b+eps)-mse(TRAIN,w,b-eps))/(2*eps)]
    return {"train_count":len(TRAIN),"test_count":len(TEST),
            "gradient_max_error":max(abs(dw-numerical[0]),abs(db-numerical[1])),
            "runs":[train(lr) for lr in LEARNING_RATES]}
if __name__=="__main__": print(json.dumps(run(),indent=2))
