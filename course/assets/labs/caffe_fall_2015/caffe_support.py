"""Small network builders for the December 2015 Caffe source."""
from pathlib import Path
import json
import numpy as np

def save_json(path, value):
    def convert(x):
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.generic): return x.item()
        if isinstance(x, Path): return str(x)
        raise TypeError(type(x).__name__)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=convert)+"\n", encoding="utf-8")

def inputs(shapes):
    return "\n".join('input: "%s"\ninput_shape { %s }' % (name, " ".join("dim: %d"%d for d in shape)) for name,shape in shapes.items())

def layer(name, kind, bottoms, tops, params=""):
    return 'layer {\nname: "%s"\ntype: "%s"\n%s\n%s\n%s\n}\n' % (
        name,kind,"\n".join('bottom: "%s"'%x for x in bottoms),
        "\n".join('top: "%s"'%x for x in tops),params)

def ip(name, bottom, top, n, weight_lr=1, bias_lr=1, decay=1, bias_decay=0, shared=None):
    ps = 'param { %s lr_mult: %.10g decay_mult: %.10g }\nparam { %s lr_mult: %.10g decay_mult: %.10g }\n'%(
        ('name: "%s"'%shared[0]) if shared else '',weight_lr,decay,
        ('name: "%s"'%shared[1]) if shared else '',bias_lr,bias_decay)
    return layer(name,'InnerProduct',[bottom],[top],ps+
        'inner_product_param { num_output: %d weight_filler { type: "xavier" } bias_filler { type: "constant" value: 0 } }'%n)

def ce(name,scores,labels,weight=1,extra="",prob=None):
    text=layer(name,"SoftmaxWithLoss",[scores,labels],[name],
        'loss_weight: %.10g\n%s'%(weight,extra))
    if prob:
        text+=layer(name+"_prob","Softmax",[scores],[prob])
    return text

def lenet_text(batch=64, widths=(20,50,500), head="ip2", classes=10, frozen=False, memory=True):
    c1,c2,h=widths
    if memory:
        text=layer("mnist","MemoryData",[],["data","label"],
            "memory_data_param { batch_size: %d channels: 1 height: 28 width: 28 }"%batch)
    else:
        text=inputs({"data":[batch,1,28,28],"label":[batch]})
    for n,b,t,c in [("conv1","data","conv1",c1),("conv2","pool1","conv2",c2)]:
        rate=0 if frozen else 1
        text+=layer(n,"Convolution",[b],[t],
            'param { lr_mult: %d decay_mult: 1 } param { lr_mult: %d decay_mult: 1 } convolution_param { num_output: %d kernel_size: 5 stride: 1 weight_filler { type: "xavier" } bias_filler { type: "constant" } }'%(rate,rate*2,c))
        text+=layer("pool"+n[-1],"Pooling",[t],["pool"+n[-1]],"pooling_param { pool: MAX kernel_size: 2 stride: 2 }")
    text+=ip("ip1","pool2","ip1",h,0 if frozen else 1,0 if frozen else 2,1,1)
    text+=layer("relu1","ReLU",["ip1"],["ip1"])
    text+=ip(head,"ip1","scores",classes,1,2,1,1)
    text+=ce("loss","scores","label",prob="prob")
    text+=layer("accuracy","Accuracy",["scores","label"],["accuracy"])
    return 'name: "LeNet2015"\n'+text

def params_dict(net, diff=False):
    return {name+"."+str(i):(b.diff if diff else b.data).copy() for name,bs in net.params.items() for i,b in enumerate(bs)}

def load_params(net, values):
    for name,bs in net.params.items():
        for i,b in enumerate(bs):
            key=name+"."+str(i)
            if key in values: b.data[...] = values[key]

def clear_diffs(net):
    for bs in net.params.values():
        for b in bs: b.diff[...] = 0
