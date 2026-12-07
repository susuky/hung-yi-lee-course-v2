"""Groups 31--40: freezing, deployment, normalization and source architectures."""
from caffe_example_tools import *

def run_deployment(d,out):
    results={}
    q=d["optimizer"]
    s,trace,sp,prefix,keep=regression_trace(out/"31"/"pretrain",q,steps=2)
    state=trace[-1]["state"];before=params_dict(s.net);r={}
    opts={"base_lr":q["lr"],"momentum":q["momentum"],"weight_decay":q["weight_decay"]}
    for tag,restore in (("fresh_frozen_solver",False),("restored_momentum_frozen_solver",True)):
        ns,nsp,nprefix=build_solver(out/"31"/tag,regression_text(weight_lr=0,bias_lr=0),opts)
        if restore:ns.restore(state["solverstate"])
        else:ns.net.copy_from(state["caffemodel"])
        keep2=set_regression_inputs(ns.net,q["x"],q["targets"]);ns.step(1)
        r[tag]={"before":before,"after":params_dict(ns.net),"actual_update":params_dict(ns.net,True),"state":snapshot_info(ns,nprefix)}
    r["pretraining"]=trace
    results[31]=group(31,"freeze-and-resumed-momentum",q,r)
    q=d["linear"];oldtext=ip("feature","x","feature",2)+ip("old_head","feature","score",2)
    old,p=make_net(out/"32","pretrained",{"x":[2,2]},oldtext)
    weights={"feature.0":q["w"],"feature.1":q["bias"],"old_head.0":[[.3,.1],[-.2,.4]],"old_head.1":[.1,-.1]}
    execute(old,{"x":q["x"]},weights,backward=False)
    model=out/"32"/"pretrained.caffemodel";old.save(str(model))
    newtext=ip("feature","x","feature",2)+ip("new_head","feature","score",3)
    new,pp=make_net(out/"32","new-head",{"x":[2,2]},newtext)
    fresh={"feature.0":[[9,9],[9,9]],"feature.1":[9,9],"new_head.0":[[.1,-.2],[.3,.4],[-.5,.2]],"new_head.1":[.1,0,-.1]}
    load_params(new,fresh);new.copy_from(str(model))
    r=execute(new,{"x":q["x"]},backward=False)
    r["saved_old_parameters"]=weights;r["new_parameters_before_loading"]=fresh
    results[32]=group(32,"replace-a-classification-head-by-name",q,r,[p,pp,model])
    q=d["phase"]
    phase_layers=layer("train_only","Power",["x"],["train_only"],'include { phase: TRAIN } power_param { scale: 2 }')+layer("test_only","Power",["x"],["test_only"],'include { phase: TEST } power_param { scale: 3 }')
    drop=layer("drop","Dropout",["x"],["y"],"dropout_param { dropout_ratio: %.17g }"%q["dropout_ratio"])
    s,sp,prefix=build_solver(out/"33","force_backward: true\n"+inputs({"x":np.shape(q["x"])})+phase_layers+drop,{"random_seed":q["seed"]})
    train=execute(s.net,{"x":q["x"]},top_grad={"y":q["dy"]})
    n,p=make_net(out/"33","test",{"x":np.shape(q["x"])},phase_layers+drop,phase=caffe.TEST)
    test=execute(n,{"x":q["x"]},top_grad={"y":q["dy"]})
    train["mask"]=(train["blobs"]["y"]!=0).astype(int)
    results[33]=group(33,"phase-filtering-and-inverted-dropout",q,{"train":train,"test":test},[sp,p])
    q=d["linear"];text=ip("linear","x","features",2)+layer("prob","Softmax",["features"],["prob"])
    n,p=make_net(out/"34","deploy",{"x":[2,2]},text,phase=caffe.TEST,force=False)
    a=execute(n,{"x":q["x"]},{"linear.0":q["w"],"linear.1":q["bias"]},backward=False)
    newx=np.vstack([f(q["x"]),f([[0,0],[.3,-.7],[2,1]])])
    n.blobs["x"].reshape(len(newx),2);n.reshape()
    b=execute(n,{"x":newx},backward=False)
    results[34]=group(34,"deploy-batch-reshape-and-feature-readout",dict(q,second_batch=newx),{"batch2":a,"batch5":b},[p])
    q=d["siamese"];x=np.vstack([q["a"],q["b"]]);text=ip("embedding","x","z",2)
    n,p=make_net(out/"35","embedding",{"x":x.shape},text,phase=caffe.TEST,force=False)
    r=execute(n,{"x":x},{"embedding.0":q["w"],"embedding.1":q["bias"]},backward=False)
    z=r["blobs"]["z"].astype(np.float64);dist=np.linalg.norm(z[:,None,:]-z[None,:,:],axis=2)
    search=dist.copy();np.fill_diagonal(search,np.inf)
    norms=np.linalg.norm(z,axis=1);unit=z/norms[:,None]
    r.update({"pairwise_euclidean":dist,"nearest_other":np.argmin(search,axis=1),"unit_features":unit,"cosine_similarity":unit@unit.T})
    results[35]=group(35,"features-and-nearest-neighbors",{"x":x,"w":q["w"],"bias":q["bias"]},r,[p])
    q=d["softmax_axis"];r={}
    for mode in ("FULL","VALID","BATCH_SIZE","NONE"):
        extra='loss_param { ignore_label: %d normalization: %s } softmax_param { axis: %d }'%(q["ignore_label"],mode,q["axis"])
        text=ce("loss","score","label",extra=extra)+layer("prob","Softmax",["score"],["prob"],"softmax_param { axis: %d }"%q["axis"])
        n,p=make_net(out/"36",mode.lower(),{"score":np.shape(q["scores"]),"label":np.shape(q["labels"])},text)
        r[mode]=execute(n,{"score":q["scores"],"label":q["labels"]})
    r["all_ignored"]=execute(n,{"score":q["scores"],"label":np.full_like(q["labels"],q["ignore_label"])})
    results[36]=group(36,"softmax-axis-and-loss-normalizers",q,r)
    q=d["fillers"];r={}
    modes=[("gaussian",'type: "gaussian" std: %.17g'%q["gaussian_std"],"gaussian",q["input_dim"])]
    for typ in ("xavier","msra"):
        for mode,fan in [("FAN_IN",q["input_dim"]),("FAN_OUT",q["output_dim"]),("AVERAGE",(q["input_dim"]+q["output_dim"])/2)]:
            modes.append((typ+"-"+mode.lower(),'type: "%s" variance_norm: %s'%(typ,mode),typ,fan))
    for tag,spec,typ,fan in modes:
        text=inputs({"x":[1,q["input_dim"]]})+layer("weights","InnerProduct",["x"],["y"],'inner_product_param { num_output: %d bias_term: false weight_filler { %s } }'%(q["output_dim"],spec))
        s,sp,prefix=build_solver(out/"37",text,{"random_seed":q["seed"]},tag)
        w=s.net.params["weights"][0].data.copy()
        expected=q["gaussian_std"]**2 if typ=="gaussian" else (1 if typ=="xavier" else 2)/fan
        r[tag]={"shape":list(w.shape),"values":w,"mean":float(w.mean(dtype=np.float64)),"population_variance":float(w.var(dtype=np.float64)),"theoretical_variance":expected,"uniform_bound":np.sqrt(3/fan) if typ=="xavier" else None}
    results[37]=group(37,"filler-fan-in-fan-out",q,r)
    q=d["source_architectures"];c=q["googlenet_input_channels"];red=q["googlenet_3x3_reduction"];outs=q["googlenet_branches"]
    conv=lambda name,bottom,top,n,k,pad=0:layer(name,"Convolution",[bottom],[top],"convolution_param { num_output: %d kernel_size: %d pad: %d }"%(n,k,pad))
    text=conv("branch1","x","b1",outs[0],1)+conv("reduce3","x","r3",red,1)+conv("branch3","r3","b3",outs[1],3,1)+conv("reduce5","x","r5",16,1)+conv("branch5","r5","b5",outs[2],5,2)+layer("pool","Pooling",["x"],["pooled"],"pooling_param { pool: MAX kernel_size: 3 stride: 1 pad: 1 }")+conv("projection","pooled","bp",outs[3],1)+layer("concat","Concat",["b1","b3","b5","bp"],["joined"],"concat_param { axis: 1 }")
    n,p=make_net(out/"38","inception3a",{"x":[1,c,3,3]},text,phase=caffe.TEST,force=False)
    branch_counts={name:{"weights":bs[0].data.size,"bias":bs[1].data.size,"total":sum(b.data.size for b in bs)} for name,bs in n.params.items()}
    first=q["first_conv"];text=layer("conv","Convolution",["x"],["y"],"convolution_param { num_output: 64 kernel_size: 7 stride: 2 pad: 3 }")
    firstnet,pp=make_net(out/"38","first-conv",{"x":[1,3,224,224]},text,phase=caffe.TEST,force=False)
    firstw=firstnet.params["conv"][0].data.size;firstb=firstnet.params["conv"][1].data.size
    dims=[q["mfcc_dim"]*q["mat_context_frames"]+q["ivector_dim"]]+q["trunk"]
    mat=[{"input":a,"output":b,"weights":a*b,"bias":b,"total":a*b+b} for a,b in zip(dims[:-1],dims[1:])]
    heads=[{"m":m,"n":nc,"weights":q["trunk"][-1]*nc,"bias":nc,"total":(q["trunk"][-1]+1)*nc} for m in q["paper_head_m"] for nc in q["paper_head_n"]]
    r={"inception_blob_shapes":{k:list(b.data.shape) for k,b in n.blobs.items() if "_split_" not in k},"inception_parameters":branch_counts,
       "inception_total":sum(v["total"] for v in branch_counts.values()),"direct_3x3_weights":c*outs[1]*9,"reduced_3x3_weights":c*red+red*outs[1]*9,
       "first_conv":{"shape":list(firstnet.blobs["y"].data.shape),"weights":firstw,"bias":firstb,"total":firstw+firstb,"mac_per_image":firstw*first["height"]*first["width"],"original_table_params":2700,"original_table_ops":34000000},
       "mat_trunk":mat,"mat_paper_heads":heads,"mat_paper_total":sum(v["total"] for v in mat+heads)}
    results[38]=group(38,"source-network-shapes-and-counts",q,r,[p,pp])
    q=d["accuracy_ties"];text=""
    for k in (1,2):text+=layer("accuracy"+str(k),"Accuracy",["score","label"],["accuracy"+str(k),"per_class"+str(k)],"accuracy_param { top_k: %d }"%k)
    text+=layer("argmax","ArgMax",["score"],["argmax"],"argmax_param { top_k: 1 axis: 1 }")
    n,p=make_net(out/"39","ties",{"score":np.shape(q["scores"]),"label":[len(q["labels"])]},text,phase=caffe.TEST,force=False)
    r=execute(n,{"score":q["scores"],"label":q["labels"]},backward=False)
    r["numpy_first_index_argmax"]=np.argmax(q["scores"],axis=1)
    results[39]=group(39,"accuracy-exact-tie-order",q,r,[p])
    q=d["original_solver"];rates=[{"iteration":i,"learning_rate":q["base_lr"]*(1+q["gamma"]*i)**(-q["power"])} for i in [0,500,5000,9999]]
    times=list(range(0,q["max_iter"]+1,q["test_interval"]))
    r={"training_presentations":q["train_batch"]*q["max_iter"],"test_calls_with_initial_and_final_Solve":times,
       "examples_per_test":q["test_batch"]*q["test_iter"],"all_test_presentations":len(times)*q["test_batch"]*q["test_iter"],
       "snapshot_steps":list(range(q["snapshot"],q["max_iter"]+1,q["snapshot"])),"learning_rates":rates,
       "phase_enum":{"TRAIN":caffe_pb2.TRAIN,"TEST":caffe_pb2.TEST},"default_normalization":caffe_pb2.LossParameter().normalization,
       "default_delta":caffe_pb2.SolverParameter().delta,"default_test_initialization":caffe_pb2.SolverParameter().test_initialization}
    results[40]=group(40,"original-solver-workload-and-schema",q,r)
    return results
