from caffe_group_layers import *

def run_layers_more(d,out):
    import h5py,lmdb,shutil
    results={}
    q=d["branches"];text=layer("a","Power",["x"],["a"],"power_param { power: 1 scale: %.17g }"%q["scale_a"])+layer("b","Power",["x"],["b"],"power_param { power: 1 scale: %.17g }"%q["scale_b"])+layer("sum","Eltwise",["a","b"],["sum"],"eltwise_param { operation: SUM "+" ".join("coeff: %.17g"%v for v in q["coefficients"])+" }")+layer("product","Eltwise",["a","b"],["product"],"eltwise_param { operation: PROD }")
    n,p=make_net(out/"11","fanout",{"x":np.shape(q["x"])},text)
    r=execute(n,{"x":q["x"]},top_grad={"sum":q["dy_sum"],"product":q["dy_product"]})
    results[11]=group(11,"fanout-and-gradient-sum",q,r,[p])
    q=d["multihead"];r={}
    for tag,weights in [("both",q["weights"]),("head_a_only",[q["weights"][0],0]),("head_b_only",[0,q["weights"][1]])]:
        text=ip("trunk","x","h",3)+ip("head_a","h","score_a",2)+ip("head_b","h","score_b",3)+ce("loss_a","score_a","ya",weights[0],prob="prob_a")+ce("loss_b","score_b","yb",weights[1],prob="prob_b")
        n,p=make_net(out/"12",tag,{"x":np.shape(q["x"]),"ya":[2],"yb":[2]},text)
        vals={name+"."+str(i):q[key] for name,keys in [("trunk",("trunk_w","trunk_b")),("head_a",("head_a_w","head_a_b")),("head_b",("head_b_w","head_b_b"))] for i,key in enumerate(keys)}
        r[tag]=execute(n,{"x":q["x"],"ya":q["labels_a"],"yb":q["labels_b"]},vals)
        r[tag]["weighted_loss"]=sum(float(r[tag]["blobs"]["loss_"+letter])*weight for letter,weight in zip(("a","b"),weights))
    results[12]=group(12,"shared-trunk-two-heads",q,r)
    q=d["mixed_losses"];text=ip("linear","x","score",2)+ce("ce","score","label",q["ce_weight"],prob="prob")+layer("euclidean","EuclideanLoss",["score","target"],["euclidean"],"loss_weight: %.17g"%q["euclidean_weight"])
    n,p=make_net(out/"13","mixed",{"x":np.shape(q["x"]),"label":[2],"target":[2,2]},text)
    r=execute(n,{"x":q["x"],"label":q["labels"],"target":q["target"]},{"linear.0":q["w"],"linear.1":q["bias"]})
    r["weighted_loss"]=q["ce_weight"]*float(r["blobs"]["ce"])+q["euclidean_weight"]*float(r["blobs"]["euclidean"])
    results[13]=group(13,"crossentropy-plus-euclidean",q,r,[p])
    q=d["contrastive"];r={}
    for legacy in (False,True):
        text=layer("loss","ContrastiveLoss",["a","b","label"],["loss"],"contrastive_loss_param { margin: %.17g legacy_version: %s }"%(q["margin"],str(legacy).lower()))
        n,p=make_net(out/"14","legacy-"+str(legacy).lower(),{"a":[3,2,1,1],"b":[3,2,1,1],"label":[3,1,1,1]},text)
        r[str(legacy).lower()]=execute(n,{"a":q["a"],"b":q["b"],"label":q["labels"]})
    delta=np.asarray(q["a"],float)-np.asarray(q["b"],float);distance=np.linalg.norm(delta,axis=1);y=np.asarray(q["labels"])
    exact=np.zeros_like(delta)
    for i in range(len(y)):
        if y[i]==1:exact[i]=delta[i]/len(y)
        elif distance[i]<q["margin"]:exact[i]=-(q["margin"]-distance[i])/distance[i]*delta[i]/len(y)
    r["distance"]=distance;r["mathematical_gradient_without_stabilizer"]=exact;r["caffe_backward_denominator_epsilon"]=1e-4
    results[14]=group(14,"contrastive-labels-and-distance",q,r)
    q=d["siamese"];text=ip("left","a","za",2,shared=("embedding_w","embedding_b"))+ip("right","b","zb",2,shared=("embedding_w","embedding_b"))+layer("loss","ContrastiveLoss",["za","zb","label"],["loss"],"contrastive_loss_param { margin: %.17g }"%q["margin"])
    n,p=make_net(out/"15","siamese",{"a":[2,3],"b":[2,3],"label":[2]},text)
    r=execute(n,{"a":q["a"],"b":q["b"],"label":q["labels"]},{"left.0":q["w"],"left.1":q["bias"]})
    r["shared_weight_storage"]=bool(np.shares_memory(n.params["left"][0].data,n.params["right"][0].data))
    r["shared_gradient_storage"]=bool(np.shares_memory(n.params["left"][0].diff,n.params["right"][0].diff))
    results[15]=group(15,"siamese-shared-parameter-gradient",q,r,[p])
    q=d["permissive"];text=layer("first","InnerProduct",["a"],["ya"],'param { name: "shared" } inner_product_param { num_output: 2 bias_term: false }')+layer("second","InnerProduct",["b"],["yb"],'param { name: "shared" share_mode: PERMISSIVE } inner_product_param { num_output: 3 bias_term: false }')
    n,p=make_net(out/"16","permissive",{"a":[1,3],"b":[1,2]},text)
    r=execute(n,{"a":q["a"],"b":q["b"]},{"first.0":f(q["w_flat"]).reshape(2,3)},{"ya":q["da"],"yb":q["db"]})
    r["same_flat_storage"]=bool(np.shares_memory(n.params["first"][0].data,n.params["second"][0].data))
    results[16]=group(16,"permissive-sharing-keeps-flat-order",q,r,[p])
    q=d["linear"];text='layers { name: "linear" type: INNER_PRODUCT bottom: "x" top: "scores" blobs_lr: 1 blobs_lr: 2 weight_decay: 1 weight_decay: 0 inner_product_param { num_output: 2 } }\nlayers { name: "loss" type: SOFTMAX_LOSS bottom: "scores" bottom: "label" top: "loss" }'
    n,p=make_net(out/"17","v1-proto",{"x":[2,2],"label":[2]},text)
    r=execute(n,{"x":q["x"],"label":q["labels"]},{"linear.0":q["w"],"linear.1":q["bias"]})
    results[17]=group(17,"v1-prototxt-upgrade",q,r,[p])
    q=d["memory"];text=layer("memory","MemoryData",[],["x","label"],"memory_data_param { batch_size: %d channels: 2 height: 1 width: 1 } transform_param { scale: %.17g mean_value: %.17g }"%(q["batch"],q["declared_scale"],q["declared_mean"]))
    n,p=make_net(out/"18","memory-reset",{},text,force=False)
    xx=np.ascontiguousarray(f(q["x"]));yy=np.ascontiguousarray(f(q["labels"]));n.set_input_arrays(xx,yy)
    trace=[]
    for step in range(3):
        n.forward();trace.append({"batch":step,"x":n.blobs["x"].data.copy(),"label":n.blobs["label"].data.copy()})
    results[18]=group(18,"memory-reset-bypasses-transform",q,{"batches":trace},[p])
    def create_db(path,x,y):
        if path.exists():shutil.rmtree(path)
        env=lmdb.open(str(path),map_size=1<<22)
        with env.begin(write=True) as txn:
            for i,(xx,yy) in enumerate(zip(x,y)):
                datum=caffe.io.array_to_datum(f(xx),int(yy));txn.put(("%08d"%i).encode(),datum.SerializeToString())
        env.close()
    q=d["databases"];folder=out/"19";folder.mkdir(parents=True,exist_ok=True);db=folder/"samples.lmdb"
    create_db(db,q["x"],q["labels"])
    transformed=(f(q["x"])-np.float32(q["mean"]))*np.float32(q["scale"])
    hp=folder/"samples.h5"
    with h5py.File(hp,"w") as h: h["x"]=transformed;h["label"]=f(q["labels"])
    lst=folder/"files.txt";lst.write_text(rel(hp)+"\n",encoding="utf-8")
    texts={
      "lmdb":layer("db","Data",[],["x","label"],'data_param { source: "%s" backend: LMDB batch_size: %d prefetch: 1 } transform_param { scale: %.17g mean_value: %.17g }'%(rel(db),q["batch"],q["scale"],q["mean"])),
      "hdf5":layer("hdf5","HDF5Data",[],["x","label"],'hdf5_data_param { source: "%s" batch_size: %d shuffle: false }'%(rel(lst),q["batch"]))}
    r={}
    for typ,text in texts.items():
        n,p=make_net(folder,typ,{},text,phase=caffe.TEST,force=False);seq=[]
        for i in range(3):
            n.forward();seq.append({"batch":i,"x":n.blobs["x"].data.copy(),"label":n.blobs["label"].data.copy()})
        r[typ]=seq
    r["expected_preprocessed"]=transformed
    results[19]=group(19,"lmdb-hdf5-input-equivalence",q,r,[hp,lst])
    q=d["eval_wrap"];folder=out/"20";folder.mkdir(parents=True,exist_ok=True);db=folder/"three.lmdb"
    create_db(db,f(q["scores"]).reshape(3,2,1,1),q["labels"])
    text=layer("db","Data",[],["scores","label"],'data_param { source: "%s" backend: LMDB batch_size: %d prefetch: 1 }'%(rel(db),q["batch"]))+layer("accuracy","Accuracy",["scores","label"],["accuracy"])
    n,p=make_net(folder,"test-wrap",{},text,phase=caffe.TEST,force=False);seq=[]
    for i in range(q["test_iter"]):
        n.forward();seq.append({"scores":n.blobs["scores"].data.copy(),"labels":n.blobs["label"].data.copy(),"accuracy":float(n.blobs["accuracy"].data)})
    results[20]=group(20,"test-iteration-repeated-samples",q,{"batches":seq,"mean_of_batch_accuracy":float(np.mean([x["accuracy"] for x in seq])),"distinct_three_accuracy":float(np.mean(np.argmax(q["scores"],axis=1)==np.array(q["labels"])))},[p])
    return results
