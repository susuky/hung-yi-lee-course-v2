"""Shared execution utilities; every network here runs through pycaffe."""
from pathlib import Path
import os
import numpy as np
import caffe
from caffe.proto import caffe_pb2
from caffe_support import inputs,layer,ip,ce,clear_diffs,params_dict,load_params,save_json
LAB=Path(__file__).resolve().parent

def f(x): return np.asarray(x,dtype=np.float32)
def rel(p): return os.path.relpath(Path(p).resolve(),LAB)
def group(number,key,input_values,output_values,files=()):
    return {"number":number,"key":key,"inputs":input_values,"outputs":output_values,
            "artifacts":[rel(x) for x in files],"runtime":"Caffe 2015-12-14 CPU float32"}

def make_net(folder,name,feed_shapes,text,phase=caffe.TRAIN,force=True,legacy=False):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    p=folder/(name+".prototxt")
    p.write_text('name: "%s"\nforce_backward: %s\n%s\n%s'%(name,str(force).lower(),inputs(feed_shapes),text),encoding="utf-8")
    return caffe.Net(str(p),phase),p

def execute(net,feeds,values=None,top_grad=None,backward=True,blob_names=None):
    if values is not None: load_params(net,values)
    for k,v in feeds.items():net.blobs[k].data[...] = f(v).reshape(net.blobs[k].data.shape)
    net.forward()
    if backward:
        clear_diffs(net)
        if top_grad is not None:
            for b in net.blobs.values(): b.diff[...] = 0
            for k,v in top_grad.items():net.blobs[k].diff[...] = f(v).reshape(net.blobs[k].diff.shape)
        net.backward()
    names=blob_names if blob_names is not None else list(net.blobs)
    return {"blobs":{k:net.blobs[k].data.copy() for k in names},
            "blob_gradients":{k:net.blobs[k].diff.copy() for k in names} if backward else {},
            "parameters":params_dict(net),"parameter_gradients":params_dict(net,True) if backward else {},
            "blob_shapes":{k:list(net.blobs[k].data.shape) for k in names},
            "layer_names":list(net._layer_names)}

def regression_text(batch=2,weight_lr=1,bias_lr=1,decay=1):
    return layer("memory","MemoryData",[],["x","target"],"memory_data_param { batch_size: %d channels: 2 height: 1 width: 1 }"%batch)+ip("linear","x","prediction",1,weight_lr,bias_lr,decay,decay)+layer("loss","EuclideanLoss",["prediction","target"],["loss"])

def build_solver(folder,text,options,tag="solver"):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    npth=folder/(tag+"-network.prototxt");npth.write_text(text,encoding="utf-8")
    prefix=folder/(tag+"-state")
    opts={"type":"SGD","base_lr":.05,"lr_policy":"fixed","max_iter":20,"display":0,
          "snapshot":0,"snapshot_prefix":rel(prefix),"solver_mode":"CPU","random_seed":771}
    opts.update(options)
    enum={"solver_mode","regularization_type"}
    lines=['net: "%s"'%rel(npth)]
    for k,v in opts.items():
        vals=v if isinstance(v,list) else [v]
        for vv in vals:
            if isinstance(vv,str):s=vv if k=="solver_mode" else '"'+vv+'"'
            elif isinstance(vv,bool):s=str(vv).lower()
            else:s=repr(vv)
            lines.append(k+": "+s)
    sp=folder/(tag+".prototxt");sp.write_text("\n".join(lines)+"\n",encoding="utf-8")
    return caffe.get_solver(str(sp)),sp,prefix

def set_regression_inputs(net,x,y):
    xx=np.ascontiguousarray(f(x).reshape(-1,2,1,1));yy=np.ascontiguousarray(f(y).reshape(-1))
    net.set_input_arrays(xx,yy)
    return xx,yy

def snapshot_info(solver,prefix):
    solver.snapshot();p=Path(str(prefix)+"_iter_"+str(solver.iter)+".solverstate")
    state=caffe_pb2.SolverState();state.ParseFromString(p.read_bytes())
    history=[]
    for b in state.history:
        shape=list(b.shape.dim) if b.shape.dim else [b.num,b.channels,b.height,b.width]
        history.append(np.asarray(b.data,dtype=np.float32).reshape(shape))
    return {"iter":state.iter,"current_step":state.current_step,"learned_net":state.learned_net,
            "history":history,"solverstate":rel(p),"caffemodel":state.learned_net}

def regression_trace(folder,d,method="SGD",steps=None,options=None,tag="solver"):
    opts={"type":method,"base_lr":d["lr"],"momentum":d["momentum"] if method not in ("AdaGrad","RMSProp") else 0,
          "momentum2":d["momentum2"],"rms_decay":d["rms_decay"],"delta":d["delta"],"weight_decay":d["weight_decay"]}
    opts.update(options or {})
    solver,sp,prefix=build_solver(folder,regression_text(),opts,tag)
    load_params(solver.net,{"linear.0":d["w"],"linear.1":d["bias"]})
    keep=set_regression_inputs(solver.net,d["x"],d["targets"])
    trace=[]
    for i in range(steps or d["steps"]):
        before=params_dict(solver.net);clear_diffs(solver.net);solver.net.forward();solver.net.backward()
        grad=params_dict(solver.net,True);loss=float(solver.net.blobs["loss"].data)
        solver.step(1)
        trace.append({"step":solver.iter,"before":before,"loss_before":loss,"raw_gradient":grad,
                      "actual_update":params_dict(solver.net,True),"after":params_dict(solver.net),
                      "state":snapshot_info(solver,prefix)})
    return solver,trace,sp,prefix,keep
