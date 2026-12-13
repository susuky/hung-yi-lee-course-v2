"""Groups 21--30: exact 2015 optimizer and solver behavior."""
from caffe_example_tools import *

def run_solvers(d,out):
    results={}
    methods=["SGD","Nesterov","AdaGrad","RMSProp","AdaDelta","Adam"]
    for num,method in enumerate(methods,21):
        solver,trace,sp,prefix,keep=regression_trace(out/str(num),d["optimizer"],method)
        results[num]=group(num,"optimizer-"+method.lower(),dict(d["optimizer"],method=method,momentum=d["optimizer"]["momentum"] if method not in ("AdaGrad","RMSProp") else 0),{"trace":trace},[sp])
    q=d["lr_policies"];policies=["fixed","step","exp","inv","multistep","poly","sigmoid"];r={}
    text=inputs({"x":[1,1]})+layer("weight","InnerProduct",["x"],["y"],"inner_product_param { num_output: 1 bias_term: false }")+layer("loss","Reduction",["y"],["loss"],"loss_weight: 1 reduction_param { operation: SUM }")
    for policy in policies:
        opts={"type":"SGD","base_lr":q["base_lr"],"lr_policy":policy,"gamma":q["gamma"],"power":q["power"],"stepsize":q["stepsize"],"max_iter":q["max_iter"],"momentum":0,"weight_decay":0}
        if policy=="multistep":opts["stepvalue"]=q["stepvalues"]
        s,sp,prefix=build_solver(out/"27",text,opts,policy)
        s.net.blobs["x"].data[...] = 1;s.net.params["weight"][0].data[...] = 2
        trace=[]
        for i in range(q["steps"]):
            before=float(s.net.params["weight"][0].data[0,0]);s.step(1)
            trace.append({"iter_used":i,"weight_before":before,"update":float(s.net.params["weight"][0].diff[0,0]),"weight_after":float(s.net.params["weight"][0].data[0,0])})
        r[policy]=trace
    results[27]=group(27,"seven-learning-rate-policies",q,r)
    q=d["accumulation"];r={}
    for regularizer in ("L1","L2"):
        s,sp,prefix=build_solver(out/"28"/regularizer,regression_text(2),{"base_lr":q["lr"],"momentum":q["momentum"],"weight_decay":q["weight_decay"],"iter_size":q["iter_size"],"clip_gradients":q["clip"],"regularization_type":regularizer})
        load_params(s.net,{"linear.0":q["w"],"linear.1":q["bias"]});keep=set_regression_inputs(s.net,q["x"],q["targets"])
        before=params_dict(s.net);micro=[]
        for i in range(q["iter_size"]):
            clear_diffs(s.net);s.net.forward();s.net.backward();micro.append({"loss":float(s.net.blobs["loss"].data),"gradient":params_dict(s.net,True)})
        summed={k:sum(z["gradient"][k] for z in micro) for k in before}
        norm=float(np.sqrt(sum(np.sum(x.astype(np.float64)**2) for x in summed.values())))
        clip_factor=min(1.,q["clip"]/norm)
        clipped={k:v*clip_factor for k,v in summed.items()};normalized={k:v/q["iter_size"] for k,v in clipped.items()}
        penalty={k:q["weight_decay"]*(np.sign(v) if regularizer=="L1" else v) for k,v in before.items()}
        effective={k:normalized[k]+penalty[k] for k in before}
        s.step(1)
        r[regularizer]={"microbatches":micro,"summed_raw":summed,"summed_norm":norm,"clip_factor":clip_factor,"after_clip":clipped,"after_normalize":normalized,"regularizer_gradient":penalty,"effective_gradient":effective,"before":before,"after":params_dict(s.net),"actual_update":params_dict(s.net,True),"state":snapshot_info(s,prefix)}
    results[28]=group(28,"accumulate-clip-normalize-regularize",q,r)
    q=d["accumulation"];r={}
    for tag,batch,iters in (("full",4,1),("micro",2,2)):
        s,sp,prefix=build_solver(out/"29"/tag,regression_text(batch),{"base_lr":q["lr"],"momentum":q["momentum"],"weight_decay":0,"iter_size":iters})
        load_params(s.net,{"linear.0":q["w"],"linear.1":q["bias"]});keep=set_regression_inputs(s.net,q["x"],q["targets"])
        before=params_dict(s.net);s.step(1)
        r[tag]={"batch":batch,"iter_size":iters,"before":before,"after":params_dict(s.net),"actual_update":params_dict(s.net,True)}
    results[29]=group(29,"full-batch-and-microbatch-equivalence",{**{k:q[k] for k in ("x","targets","w","bias","lr","momentum")},"weight_decay":0,"clip_gradients":-1,"cases":{"full":{"batch":4,"iter_size":1},"micro":{"batch":2,"iter_size":2}}},r)
    q=dict(d["optimizer"]);s,trace,sp,prefix,keep=regression_trace(out/"30"/"uninterrupted",q,steps=d["snapshot"]["steps_before"])
    state=trace[-1]["state"];at_snapshot=params_dict(s.net)
    uninterrupted=[]
    for _ in range(d["snapshot"]["steps_after"]):
        s.step(1);uninterrupted.append({"iter":s.iter,"weights":params_dict(s.net),"update":params_dict(s.net,True)})
    opts={"base_lr":q["lr"],"momentum":q["momentum"],"weight_decay":q["weight_decay"]}
    r={"before_snapshot":trace,"at_snapshot":at_snapshot,"uninterrupted":uninterrupted}
    for tag,restore in (("restored_solverstate",True),("weights_only",False)):
        ns,nsp,nprefix=build_solver(out/"30"/tag,regression_text(),opts)
        if restore:ns.restore(state["solverstate"])
        else:ns.net.copy_from(state["caffemodel"])
        keep2=set_regression_inputs(ns.net,q["x"],q["targets"])
        rr=[]
        for _ in range(d["snapshot"]["steps_after"]):
            ns.step(1);rr.append({"iter":ns.iter,"weights":params_dict(ns.net),"update":params_dict(ns.net,True)})
        r[tag]=rr
    results[30]=group(30,"snapshot-restores-optimizer-state",dict(q,**d["snapshot"]),r,[sp])
    return results
