"""Build the two HW3 architecture examples and record actual Keras parameter counts."""
import os
os.environ["KERAS_BACKEND"]="torch"
os.environ["OMP_NUM_THREADS"]="1"
import json
from pathlib import Path
import torch,keras
torch.set_num_threads(1)
ROOT=Path(__file__).resolve().parents[1]
cnn=keras.Sequential([
 keras.Input(shape=(48,48,1)),
 keras.layers.Conv2D(32,3,padding="same",activation="relu",name="conv1"),
 keras.layers.MaxPooling2D(2,name="pool1"),
 keras.layers.Conv2D(64,3,padding="same",activation="relu",name="conv2"),
 keras.layers.MaxPooling2D(2,name="pool2"),
 keras.layers.Flatten(name="flatten"),
 keras.layers.Dense(64,activation="relu",name="hidden"),
 keras.layers.Dense(7,activation="softmax",name="class"),
],name="hw3_cnn_example")
dnn=keras.Sequential([
 keras.Input(shape=(48,48,1)),
 keras.layers.Flatten(name="flatten"),
 keras.layers.Dense(263,activation="relu",name="hidden"),
 keras.layers.Dense(7,activation="softmax",name="class"),
],name="hw3_dnn_example")
d={"keras":keras.__version__,"backend":keras.backend.backend(),"scope":"architecture construction and parameter counting; no face-dataset training",
   "cnn":{"parameters":cnn.count_params(),"layers":[{"name":x.name,"parameters":x.count_params(),"output_shape":list(x.output.shape)} for x in cnn.layers]},
   "dnn":{"parameters":dnn.count_params(),"layers":[{"name":x.name,"parameters":x.count_params(),"output_shape":list(x.output.shape)}for x in dnn.layers]},
   "difference":cnn.count_params()-dnn.count_params(),"relative_difference_to_cnn":(cnn.count_params()-dnn.count_params())/cnn.count_params()}
out=ROOT/"experiments/output/keras-training-demos-2017/hw3-architecture-counts.json"
out.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(d,ensure_ascii=False))
