from pathlib import Path
import json
import numpy as np
import caffe
from google.protobuf import text_format
from caffe.proto import caffe_pb2

LAB = Path(__file__).resolve().parent
OUT = LAB / "runtime-smoke"
OUT.mkdir(exist_ok=True)
caffe.set_mode_cpu()
proto = """
name: "first_caffe_forward"
force_backward: true
input: "data"
input_shape { dim: 2 dim: 2 }
input: "label"
input_shape { dim: 2 }
layer {
  name: "scores" type: "InnerProduct" bottom: "data" top: "scores"
  inner_product_param { num_output: 2 }
}
layer {
  name: "loss" type: "SoftmaxWithLoss"
  bottom: "scores" bottom: "label" top: "loss"
}
layer { name: "prob" type: "Softmax" bottom: "scores" top: "prob" }
"""
p = OUT/"network.prototxt"
p.write_text(proto)
net = caffe.Net(str(p), caffe.TRAIN)
net.params["scores"][0].data[...] = [[.2,-.3],[.5,.1]]
net.params["scores"][1].data[...] = [.05,-.1]
x = np.array([[1,2],[-1,.5]],dtype=np.float32)
y = np.array([0,1],dtype=np.float32)
outputs = net.forward(data=x,label=y)
before = {k:v.copy().tolist() for k,v in outputs.items()}
net.backward()
result = {"runtime":"Caffe source 2015-12-14 CPU; Python 3 compatibility wrapper",
          "inputs":{"x":x.tolist(),"labels":y.tolist(),"W":[[.2,-.3],[.5,.1]],"b":[.05,-.1]},
          "outputs":before,
          "scores":net.blobs["scores"].data.tolist(),
          "weight_gradient":net.params["scores"][0].diff.tolist(),
          "bias_gradient":net.params["scores"][1].diff.tolist(),
          "input_gradient":net.blobs["data"].diff.tolist(),
          "parameter_shapes":{k:[list(b.data.shape) for b in v] for k,v in net.params.items()}}
(OUT/"result.json").write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2),flush=True)
