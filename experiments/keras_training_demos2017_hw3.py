"""2017 Fall HW3: current Keras CSV -> model -> submission workflow."""
from pathlib import Path
import os
os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse,csv,json
import numpy as np
import torch
torch.set_num_threads(1)
import keras

def load_csv(path,labeled):
 with open(path,encoding="utf-8",newline="") as f: rows=list(csv.DictReader(f))
 x=np.stack([np.fromstring(r["feature"],sep=" ",dtype=np.float32) for r in rows]).reshape(-1,48,48,1)/255.
 if labeled:return x,np.array([int(r["label"]) for r in rows],dtype=np.int64)
 return x,[r.get("id",str(i)) for i,r in enumerate(rows)]

def architecture(kind):
 if kind=="cnn":
  return keras.Sequential([
   keras.Input((48,48,1)),
   keras.layers.Conv2D(32,3,padding="same",activation="relu"),
   keras.layers.MaxPooling2D(2),
   keras.layers.Conv2D(64,3,padding="same",activation="relu"),
   keras.layers.MaxPooling2D(2),
   keras.layers.Flatten(),
   keras.layers.Dense(64,activation="relu"),
   keras.layers.Dense(7,activation="softmax")
  ])
 return keras.Sequential([
  keras.Input((48,48,1)),keras.layers.Flatten(),
  keras.layers.Dense(263,activation="relu"),
  keras.layers.Dense(7,activation="softmax")
 ])

def train(args):
 keras.utils.set_random_seed(args.seed)
 x,y=load_csv(args.csv,True)
 order=np.random.default_rng(args.seed).permutation(len(x));cut=int(.9*len(x))
 tr,va=order[:cut],order[cut:]
 model=architecture(args.architecture)
 model.compile(optimizer=keras.optimizers.Adam(learning_rate=.001),
               loss="sparse_categorical_crossentropy",metrics=["accuracy"])
 target=Path(args.model);target.parent.mkdir(parents=True,exist_ok=True)
 print("Architecture:",args.architecture,"parameters:",model.count_params())
 history=model.fit(x[tr],y[tr],validation_data=(x[va],y[va]),
                   batch_size=args.batch_size,epochs=args.epochs,
                   callbacks=[keras.callbacks.ModelCheckpoint(str(target),monitor="val_loss",save_best_only=True)],
                   verbose=2)
 Path(str(target)+".history.json").write_text(json.dumps({"seed":args.seed,"architecture":args.architecture,
  "training_examples":len(tr),"validation_examples":len(va),"parameters":model.count_params(),
  "history":history.history},ensure_ascii=False,indent=2),encoding="utf-8")

def predict(args):
 x,ids=load_csv(args.csv,False)
 model=keras.saving.load_model(args.model,compile=False)
 pred=model.predict(x,batch_size=args.batch_size,verbose=0).argmax(axis=1)
 with open(args.output,"w",encoding="utf-8",newline="") as f:
  w=csv.writer(f);w.writerow(["id","label"]);w.writerows(zip(ids,pred.tolist()))

def main():
 p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="command",required=True)
 q=sub.add_parser("train");q.add_argument("csv");q.add_argument("model")
 q.add_argument("--architecture",choices=["cnn","dnn"],default="cnn")
 q.add_argument("--epochs",type=int,default=20);q.add_argument("--batch-size",type=int,default=128);q.add_argument("--seed",type=int,default=17)
 q.set_defaults(func=train)
 q=sub.add_parser("predict");q.add_argument("csv");q.add_argument("model");q.add_argument("output")
 q.add_argument("--batch-size",type=int,default=128);q.set_defaults(func=predict)
 args=p.parse_args();args.func(args)
if __name__=="__main__":main()
