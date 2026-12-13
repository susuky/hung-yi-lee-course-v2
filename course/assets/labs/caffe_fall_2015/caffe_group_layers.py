"""Groups 1--20: blobs, layers, shared losses and input data."""
from pathlib import Path
import numpy as np
import caffe
from caffe_example_tools import *
from caffe_support import lenet_text

def run_layers(d,out):
    results={}
    q=d["preprocess"];im=f(q["image_hwc"])
    t=caffe.io.Transformer({"data":(1,3,2,2)})
    t.set_transpose("data",(2,0,1));t.set_channel_swap("data",q["channel_order"])
    t.set_raw_scale("data",q["raw_scale"]);t.set_mean("data",f(q["mean_bgr"]));t.set_input_scale("data",q["input_scale"])
    z=t.preprocess("data",im)
    offsets=[{"n":0,"c":c,"h":h,"w":w,"offset":(c*2+h)*2+w,"value":float(z[c,h,w])} for c in range(3) for h in range(2) for w in range(2)]
    results[1]=group(1,"nchw-preprocessing",q,{"prepared_chw":z,"roundtrip_hwc":t.deprocess("data",z),"offsets":offsets})
    q=d["reshape"];x=f(q["x"])
    text=layer("reshape","Reshape",["x"],["reshaped"],"reshape_param { shape { "+" ".join("dim: %d"%v for v in q["shape"])+" } }")+layer("flatten","Flatten",["x"],["flat"],"flatten_param { axis: %d }"%q["flatten_axis"])
    n,p=make_net(out/"02","reshape",{"x":x.shape},text)
    r=execute(n,{"x":x},backward=False);r["shared_data"]=[np.shares_memory(n.blobs["x"].data,n.blobs[k].data) for k in ("reshaped","flat")]
    results[2]=group(2,"reshape-and-flatten",q,r,[p])
    n,p=make_net(out/"03","lenet",{},lenet_text(2,memory=False).replace('name: "LeNet2015"\n','',1),force=False)
    shapes={k:list(b.data.shape) for k,b in n.blobs.items() if "_split_" not in k}
    paramrows=[];macs=0
    for name,bs in n.params.items():
        w=bs[0].data;bias=bs[1].data
        positions=np.prod(n.blobs[name if name!="ip2" else "scores"].data.shape[2:]) if name.startswith("conv") else 1
        mm=int(w.size*positions);macs+=mm
        paramrows.append({"layer":name,"weight_shape":list(w.shape),"weights":w.size,"bias":bias.size,"total":w.size+bias.size,"mac_per_image":mm})
    results[3]=group(3,"original-lenet-shapes",{"batch":2,"architecture":[20,50,500,10]},{"blobs":shapes,"parameters":paramrows,"total_parameters":sum(x["total"] for x in paramrows),"mac_per_image":macs},[p])
    q=d["linear"];text=ip("linear","x","scores",2)+ce("loss","scores","label",prob="prob")
    n,p=make_net(out/"04","linear",{"x":np.shape(q["x"]),"label":[2]},text)
    r=execute(n,{"x":q["x"],"label":q["labels"]},{"linear.0":q["w"],"linear.1":q["bias"]},blob_names=["x","scores","prob","loss"])
    results[4]=group(4,"linear-softmax-gradient",q,r,[p])
    q=d["conv"];text=layer("conv","Convolution",["x"],["y"],"convolution_param { num_output: 2 kernel_size: 2 stride: %d pad: %d }"%(q["stride"],q["pad"]))
    n,p=make_net(out/"05","convolution",{"x":np.shape(q["x"])},text)
    r=execute(n,{"x":q["x"]},{"conv.0":q["w"],"conv.1":q["bias"]},{"y":q["dy"]})
    results[5]=group(5,"convolution-all-gradients",q,r,[p])
    for num,key,method in [(6,"maxpool","MAX"),(7,"avgpool","AVE")]:
        q=d[key];text=layer("pool","Pooling",["x"],["y"],"pooling_param { pool: %s kernel_size: %d stride: %d pad: %d }"%(method,q["kernel"],q["stride"],q["pad"]))
        n,p=make_net(out/("%02d"%num),key,{"x":np.shape(q["x"])},text)
        r=execute(n,{"x":q["x"]},top_grad={"y":q["dy"]})
        results[num]=group(num,key+"-ceil-boundary",q,r,[p])
    q=d["activations"];r={}
    for typ in ("ReLU","BNLL","Sigmoid","TanH"):
        spec="relu_param { negative_slope: %.17g }"%q["negative_slope"] if typ=="ReLU" else ""
        n,p=make_net(out/"08",typ.lower(),{"x":np.shape(q["x"])},layer("activation",typ,["x"],["y"],spec))
        r[typ]=execute(n,{"x":q["x"]},top_grad={"y":q["dy"]})
    results[8]=group(8,"activation-values-and-derivatives",q,r)
    q=d["batchnorm"];text=layer("bn","BatchNorm",["x"],["y"],"param { lr_mult: 0 } param { lr_mult: 0 } param { lr_mult: 0 } batch_norm_param { moving_average_fraction: %.17g eps: %.17g }"%(q["rho"],q["eps"]))
    n,p=make_net(out/"09","batchnorm-train",{"x":np.shape(q["x1"])},text)
    a=execute(n,{"x":q["x1"]},top_grad={"y":q["dy"]});b=execute(n,{"x":q["x2"]},top_grad={"y":q["dy"]})
    test,pt=make_net(out/"09","batchnorm-test",{"x":np.shape(q["x1"])},text,phase=caffe.TEST)
    c=execute(test,{"x":q["x1"]},params_dict(n),{"y":q["dy"]})
    results[9]=group(9,"batchnorm-running-statistics",q,{"train_batch1":a,"train_batch2":b,"test":c},[p,pt])
    q=d["slice"];text=layer("slice","Slice",["x"],["s0","s1","s2"],"slice_param { axis: 1 slice_point: 1 slice_point: 2 }")+layer("concat","Concat",["s"+str(i) for i in q["order"]],["y"],"concat_param { axis: 1 }")
    n,p=make_net(out/"10","slice-concat",{"x":np.shape(q["x"])},text)
    r=execute(n,{"x":q["x"]},top_grad={"y":q["dy"]})
    results[10]=group(10,"slice-concat-reordered-gradient",q,r,[p])
    return results
