"""Small, fully exposed calculations for the Fall 2015 NLP additions.
All example coordinates and parameters are teaching choices. Source tables retain
their published values. NumPy implements the derivatives explicitly.
"""
from pathlib import Path
import importlib.util
import json
import numpy as np

LAB=Path(__file__).resolve().parent
ROOT=LAB.parents[2]

def serial(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,dict): return {k:serial(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [serial(v) for v in x]
    return x

def sigmoid(x): return 1/(1+np.exp(-np.asarray(x,dtype=float)))

def softmax(x):
    z=np.asarray(x,dtype=float);z=z-z.max()
    p=np.exp(z);return p/p.sum()

def zeros(P): return {k:np.zeros_like(v,dtype=float) for k,v in P.items()}

def add(G,H):
    for k in G: G[k]+=H[k]

def step(P,G,eta): return {k:np.asarray(P[k])-eta*G[k] for k in P}

def parameter_rows(P,G,after):
    rows=[]
    for k,a in P.items():
        a=np.asarray(a)
        for idx in np.ndindex(a.shape):
            rows.append({"parameter":k+"["+(",".join(map(str,idx)))+"]",
                         "before":float(a[idx]),"gradient":float(np.asarray(G[k])[idx]),
                         "after":float(np.asarray(after[k])[idx])})
    return rows

def fall_lookup(eta=.1):
    p=ROOT/"assets/labs/nlp2015/nlp2015_examples.py"
    spec=importlib.util.spec_from_file_location("nlp2015_existing",p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    r=m.lookup_trio(eta)
    r["origin"]="Fall PDF p6/p9 tokens; reuses the already published 25-parameter teaching example."
    r["tokens"]=["哈密瓜","有","一種","哈","味"]
    r["window_words"]=[{"context":[r["tokens"][j] for j in w["context"]],
                       "target":r["tokens"][w["target"]]} for w in r["windows"]]
    return r

def projection_example(eta=.05,delta=.09):
    X=np.array([[1.,2.],[1.,3.],[1.,4.],[2.,1.],[3.,1.],[4.,1.]])
    Y=np.array([[2.,2.],[2.,3.],[2.,4.],[2.,3.],[3.,3.],[4.,3.]])
    offsets=Y-X
    centroids=offsets[[0,3]].copy()
    iterations=[]
    for iteration in range(4):
        ds=((offsets[:,None,:]-centroids[None,:,:])**2).sum(2)
        labels=ds.argmin(1)
        updated=np.array([offsets[labels==k].mean(0) for k in range(2)])
        iterations.append({"iteration":iteration,"centroids":centroids.copy(),
                           "squared_distances":ds,"labels":labels.copy(),
                           "updated_centroids":updated.copy()})
        if np.array_equal(updated,centroids):
            centroids=updated;break
        centroids=updated
    fit=lambda xx,yy:np.linalg.lstsq(xx,yy,rcond=None)[0].T
    uniform=fit(X,Y)
    maps=np.array([fit(X[labels==k],Y[labels==k]) for k in range(2)])
    pred=X@uniform.T
    regional=np.array([maps[k]@x for k,x in zip(labels,X)])
    Phi=np.eye(2)
    residual=X@Phi.T-Y
    grad=2*residual.T@X/len(X)
    after=Phi-eta*grad
    queries=[
        ("forward",np.array([1.,2.5]),np.array([2.1,2.4])),
        ("reverse",np.array([2.1,2.4]),np.array([1.,2.5])),
        ("far_candidate",np.array([1.,2.5]),np.array([3.,3.])),
    ]
    qs=[]
    for name,x,y in queries:
        offset=y-x;dist=((centroids-offset)**2).sum(1);k=int(dist.argmin())
        yh=maps[k]@x;squared=float(((yh-y)**2).sum())
        qs.append({"name":name,"x":x,"candidate":y,"offset":offset,
                   "centroid_squared_distances":dist,"cluster":k,
                   "prediction":yh,"residual":yh-y,"squared_error":squared,
                   "threshold":delta,"accepted":squared<delta})
    return {"X":X,"Y":Y,"offsets":offsets,"kmeans_iterations":iterations,
            "centroids":centroids,"labels":labels,"uniform_map":uniform,
            "uniform_predictions":pred,"uniform_squared_errors":((pred-Y)**2).sum(1),
            "uniform_mse":float(((pred-Y)**2).sum(1).mean()),
            "piecewise_maps":maps,"piecewise_predictions":regional,
            "piecewise_mse":float(((regional-Y)**2).sum(1).mean()),
            "initial_map":Phi,"initial_predictions":X@Phi.T,
            "initial_mse":float((residual**2).sum(1).mean()),"gradient":grad,
            "eta":eta,"updated_map":after,
            "updated_mse":float(((X@after.T-Y)**2).sum(1).mean()),
            "queries":qs,"squared_distance_threshold":delta,"ball_radius":float(np.sqrt(delta))}

def hierarchy_example():
    names=["dragonfly","insect","animal"]
    direct=[["dragonfly","insect"],["insect","animal"]]
    reach={(a,b) for a,b in direct}
    for k in names:
        for i in names:
            for j in names:
                if (i,k) in reach and (k,j) in reach:reach.add((i,j))
    return {"nodes":names,"direct":direct,"closure":sorted([list(x) for x in reach]),
            "two_cycle":[{"edge":["x","y"],"squared_error":.01},
                         {"edge":["y","x"],"squared_error":.16}],
            "two_cycle_kept":[["x","y"]],
            "three_cycle":[{"edge":["x","z"],"squared_error":.02},
                           {"edge":["z","y"],"squared_error":.03},
                           {"edge":["y","x"],"squared_error":.20}],
            "three_cycle_after_reversing_weakest":[["x","z"],["z","y"],["x","y"]],
            "direct_vs_indirect":{"direct":["dragonfly","insect"],
                                  "indirect":["dragonfly","animal"]}}

def child_node(P,x,hs,cs):
    x=np.asarray(x,dtype=float)
    d=P["bi"].size
    hs=np.asarray(hs,dtype=float).reshape(-1,d)
    cs=np.asarray(cs,dtype=float).reshape(-1,d)
    hsum=hs.sum(0)
    z={g:P["W"+g]@x+P["U"+g]@hsum+P["b"+g] for g in ["i","o","u"]}
    i=sigmoid(z["i"]);o=sigmoid(z["o"]);u=np.tanh(z["u"])
    zf=hs@P["Uf"].T+(P["Wf"]@x+P["bf"])[None,:]
    f=sigmoid(zf)
    terms=f*cs
    c=i*u+terms.sum(0);h=o*np.tanh(c)
    cache={"x":x,"hs":hs,"cs":cs,"hsum":hsum,"preactivations":z,
           "forget_preactivations":zf,"i":i,"o":o,"u":u,"f":f,
           "write":i*u,"retained_children":terms,"c":c,"h":h}
    return h,c,cache

def child_backward(P,q,dh,dc=None):
    dh=np.asarray(dh,dtype=float)
    dc=np.zeros_like(dh) if dc is None else np.asarray(dc,dtype=float)
    total_dc=dc+dh*q["o"]*(1-np.tanh(q["c"])**2)
    dz={"i":total_dc*q["u"]*q["i"]*(1-q["i"]),
        "o":dh*np.tanh(q["c"])*q["o"]*(1-q["o"]),
        "u":total_dc*q["i"]*(1-q["u"]**2)}
    dzf=total_dc[None,:]*q["cs"]*q["f"]*(1-q["f"])
    G=zeros(P);dx=np.zeros_like(q["x"]);dhsum=np.zeros_like(dh)
    for g in ["i","o","u"]:
        G["W"+g]=np.outer(dz[g],q["x"])
        G["U"+g]=np.outer(dz[g],q["hsum"])
        G["b"+g]=dz[g].copy()
        dx+=P["W"+g].T@dz[g]
        dhsum+=P["U"+g].T@dz[g]
    G["Wf"]=np.outer(dzf.sum(0),q["x"])
    G["Uf"]=dzf.T@q["hs"];G["bf"]=dzf.sum(0)
    dx+=P["Wf"].T@dzf.sum(0)
    dhs=np.tile(dhsum,(len(q["hs"]),1))+dzf@P["Uf"]
    dcs=q["f"]*total_dc[None,:]
    trace={"incoming_h":dh,"incoming_c":dc,"total_c":total_dc,
           "gate_preactivation_gradients":dz,"forget_preactivation_gradients":dzf,
           "summed_hidden_gradient":dhsum,"input_gradient":dx,
           "child_hidden_gradients":dhs,"child_cell_gradients":dcs}
    return G,dx,dhs,dcs,trace

def scalar_child_parameters():
    vals={"i":(.5,.3,-.1),"f":(.2,-.4,.05),"o":(-.3,.2,.1),"u":(.7,.5,-.05)}
    P={}
    for g,(w,u,b) in vals.items():
        P["W"+g]=np.array([[w]]);P["U"+g]=np.array([[u]]);P["b"+g]=np.array([b])
    return P

def child_sum_example(eta=.1,target=.25):
    P=scalar_child_parameters();x=np.array([.4])
    hs=np.array([[.2],[-.1]]);cs=np.array([[.7],[-.3]])
    h,c,q=child_node(P,x,hs,cs);loss=.5*float(((h-target)**2).sum())
    G,dx,dhs,dcs,b=child_backward(P,q,h-target)
    after=step(P,G,eta);h2,c2,q2=child_node(after,x,hs,cs)
    swapped=child_node(P,x,hs[::-1],cs[::-1])[0]
    return {"parameters":P,"target":target,"eta":eta,"forward":q,"loss":loss,
            "backward":b,"gradients":G,"updated_parameters":after,
            "updated_forward":q2,"updated_loss":.5*float(((h2-target)**2).sum()),
            "swapped_children_hidden":swapped,"parameter_rows":parameter_rows(P,G,after)}

def binary_parameters():
    return {"Wi":np.array(.5),"Ui":np.array([.3,-.2]),"bi":np.array(-.1),
            "Wo":np.array(-.3),"Uo":np.array([.2,.4]),"bo":np.array(.1),
            "Wu":np.array(.7),"Uu":np.array([.5,-.6]),"bu":np.array(-.05),
            "Wf":np.array(.2),"Uf":np.array([[-.4,.2],[.3,-.1]]),"bf":np.array(.05)}

def binary_run(P,x,hs,cs,target):
    hs=np.asarray(hs);cs=np.asarray(cs)
    z={g:float(P["W"+g]*x+P["U"+g]@hs+P["b"+g]) for g in ["i","o","u"]}
    i=float(sigmoid(z["i"]));o=float(sigmoid(z["o"]));u=float(np.tanh(z["u"]))
    zf=P["Wf"]*x+P["Uf"]@hs+P["bf"];f=sigmoid(zf)
    c=i*u+f@cs;h=o*np.tanh(c);loss=.5*(h-target)**2
    dh=h-target;dc=dh*o*(1-np.tanh(c)**2)
    dz={"i":dc*u*i*(1-i),"o":dh*np.tanh(c)*o*(1-o),"u":dc*i*(1-u*u)}
    dzf=dc*cs*f*(1-f);G=zeros(P)
    dx=0.;dhs=np.zeros(2)
    for g in ["i","o","u"]:
        G["W"+g]=np.array(dz[g]*x);G["U"+g]=dz[g]*hs;G["b"+g]=np.array(dz[g])
        dx+=float(P["W"+g])*dz[g];dhs+=P["U"+g]*dz[g]
    G["Wf"]=np.array(dzf.sum()*x);G["Uf"]=np.outer(dzf,hs);G["bf"]=np.array(dzf.sum())
    dx+=float(P["Wf"])*dzf.sum();dhs+=P["Uf"].T@dzf
    trace={"x":x,"hs":hs,"cs":cs,"preactivations":z,"forget_preactivations":zf,
           "i":i,"o":o,"u":u,"f":f,"write":i*u,"retained_children":f*cs,"c":c,"h":h}
    back={"hidden_gradient":dh,"cell_gradient":dc,"gate_preactivation_gradients":dz,
          "forget_preactivation_gradients":dzf,"input_gradient":dx,
          "child_hidden_gradients":dhs,"child_cell_gradients":dc*f}
    return float(loss),G,trace,back

def binary_example(eta=.1,target=.25):
    P=binary_parameters();x=0.;hs=np.array([.2,-.1]);cs=np.array([.7,-.3])
    loss,G,q,b=binary_run(P,x,hs,cs,target);after=step(P,G,eta)
    loss2,_,q2,_=binary_run(after,x,hs,cs,target)
    _,_,swapped,_=binary_run(P,x,hs[::-1],cs[::-1],target)
    return {"parameters":P,"target":target,"eta":eta,"forward":q,"loss":loss,
            "backward":b,"gradients":G,"updated_parameters":after,
            "updated_forward":q2,"updated_loss":loss2,
            "swapped_children_forward":swapped,"parameter_rows":parameter_rows(P,G,after)}

def ordinal_target(y,K=5):
    p=np.zeros(K);lo=int(np.floor(y))
    p[lo-1]=lo+1-y
    if lo<K:p[lo]=y-lo
    return p

def head_parameters():
    return {"Wx":np.array([[.3,-.2],[.1,.4]]),
            "Wd":np.array([[-.4,.2],[.3,-.1]]),"bh":np.array([.05,-.03]),
            "Wp":np.array([[.2,-.1],[-.2,.3],[.1,.2],[.3,-.2],[-.1,.4]]),
            "bp":np.array([.01,-.02,0,.03,-.01])}

def relatedness_run(P,left,right,gold):
    left=np.asarray(left);right=np.asarray(right)
    cross=left*right;diff=np.abs(left-right)
    z=P["Wx"]@cross+P["Wd"]@diff+P["bh"];hidden=sigmoid(z)
    logits=P["Wp"]@hidden+P["bp"];p=softmax(logits);target=ordinal_target(gold,len(p))
    logp=logits-np.max(logits)-np.log(np.exp(logits-np.max(logits)).sum())
    ce=-float(target@logp);nz=target>0
    kl=float((target[nz]*(np.log(target[nz])-logp[nz])).sum())
    dzout=p-target;dh=P["Wp"].T@dzout;dz=dh*hidden*(1-hidden)
    G={"Wx":np.outer(dz,cross),"Wd":np.outer(dz,diff),"bh":dz,
       "Wp":np.outer(dzout,hidden),"bp":dzout}
    dcross=P["Wx"].T@dz;ddiff=P["Wd"].T@dz;sgn=np.sign(left-right)
    dl=dcross*right+ddiff*sgn;dr=dcross*left-ddiff*sgn
    trace={"left":left,"right":right,"product":cross,"absolute_difference":diff,
           "hidden_preactivation":z,"hidden":hidden,"logits":logits,"probabilities":p,
           "target":target,"gold":gold,"predicted_rating":float(np.arange(1,len(p)+1)@p),
           "cross_entropy":ce,"kl":kl,"logit_gradient":dzout,"hidden_gradient":dh,
           "hidden_preactivation_gradient":dz,"product_gradient":dcross,
           "absolute_difference_gradient":ddiff,"left_gradient":dl,"right_gradient":dr}
    return kl,G,dl,dr,trace

def relatedness_example(eta=.1,gold=4.7):
    P=head_parameters();left=np.array([.2,-.3]);right=np.array([-.1,.4])
    loss,G,dl,dr,q=relatedness_run(P,left,right,gold);after=step(P,G,eta)
    loss2,_,_,_,q2=relatedness_run(after,left,right,gold)
    return {"parameters":P,"eta":eta,"forward_backward":q,"gradients":G,
            "updated_parameters":after,"updated_forward":q2,
            "parameter_rows":parameter_rows(P,G,after),
            "ordinal_examples":[{"rating":v,"target":ordinal_target(v),
                "target_expectation":float(np.arange(1,6)@ordinal_target(v))} for v in [1.,2.2,4.7,5.]]}

def tree_parameters(seed=31,d=2,input_dim=1):
    rng=np.random.default_rng(seed);P={}
    for g in ["i","f","o","u"]:
        P["W"+g]=rng.normal(0,.25,(d,input_dim))
        P["U"+g]=rng.normal(0,.25,(d,d))
        P["b"+g]=rng.normal(0,.1,d)
    return P

def tree_forward(P,nodes):
    traces=[]
    for node in nodes:
        child=node["children"]
        h,c,q=child_node(P,np.asarray(node["x"]),
                        [traces[k]["h"] for k in child],
                        [traces[k]["c"] for k in child])
        q["name"]=node["name"];q["children"]=child;traces.append(q)
    return traces[-1]["h"],traces

def tree_backward(P,traces,root_grad):
    G=zeros(P);dh=[np.zeros_like(t["h"]) for t in traces]
    dc=[np.zeros_like(t["c"]) for t in traces];dh[-1]=root_grad.copy()
    dx=[None]*len(traces);back=[None]*len(traces)
    for j in range(len(traces)-1,-1,-1):
        g,dx[j],gh,gc,back[j]=child_backward(P,traces[j],dh[j],dc[j]);add(G,g)
        for pos,k in enumerate(traces[j]["children"]):
            dh[k]+=gh[pos];dc[k]+=gc[pos]
    return G,dx,back

def pair_nodes():
    return [
        [{"name":"L-leaf-a","x":[.2],"children":[]},
         {"name":"L-leaf-b","x":[-.4],"children":[]},
         {"name":"L-root","x":[.1],"children":[0,1]}],
        [{"name":"R-leaf-a","x":[.5],"children":[]},
         {"name":"R-leaf-b","x":[.25],"children":[]},
         {"name":"R-root","x":[-.15],"children":[0,1]}]
    ]

def tree_pair_run(P,H,nodes,gold):
    hL,trL=tree_forward(P,nodes[0]);hR,trR=tree_forward(P,nodes[1])
    loss,Gh,dL,dR,head=relatedness_run(H,hL,hR,gold)
    gL,xL,bL=tree_backward(P,trL,dL);gR,xR,bR=tree_backward(P,trR,dR)
    G={k:gL[k]+gR[k] for k in P}
    return loss,G,Gh,{"trees":[trL,trR],"head":head,
         "tree_backward":[bL,bR],"input_gradients":[xL,xR],
         "left_parameter_contribution":gL,"right_parameter_contribution":gR}

def tree_pair_example(seed=31,eta=.1,gold=4.7):
    P=tree_parameters(seed);H=head_parameters();nodes=pair_nodes()
    loss,G,Gh,q=tree_pair_run(P,H,nodes,gold);P2=step(P,G,eta);H2=step(H,Gh,eta)
    after,_,_,q2=tree_pair_run(P2,H2,nodes,gold)
    return {"seed":seed,"eta":eta,"gold":gold,"nodes":nodes,"tree_parameters":P,
            "head_parameters":H,"forward_backward":q,"loss":loss,
            "tree_gradients":G,"head_gradients":Gh,
            "updated_tree_parameters":P2,"updated_head_parameters":H2,
            "updated_loss":after,"updated_forward":q2,
            "tree_parameter_rows":parameter_rows(P,G,P2),
            "head_parameter_rows":parameter_rows(H,Gh,H2)}

def published_tables():
    return {
      "fu2014_table3":[
        ["Wikipedia+CilinE",92.41,60.61,73.20],["Embedding",80.54,67.99,73.74],
        ["Embedding+CilinE",80.59,72.42,76.29],["Embedding+Wikipedia+CilinE",79.78,80.81,80.29]],
      "tai2015_table4_potatoes":[
        ["a woman is cutting potatoes",4.82],
        ["potatoes are being sliced by a woman",4.70],
        ["tofu is being sliced by a woman",4.39]],
      "tai2015_table3":[["LSTM",.8528,.7911,.2831],
        ["Constituency Tree-LSTM",.8582,.7966,.2734],
        ["Dependency Tree-LSTM",.8676,.8083,.2532]],
      "li2015_table3":[["Standard","Hotel Review",.241,.571,.302,1.92],
        ["Hierarchical","Hotel Review",.267,.590,.330,1.71],
        ["Hierarchical+Attention","Hotel Review",.285,.624,.355,1.57],
        ["Standard","Wikipedia",.178,.502,.228,2.75],
        ["Hierarchical","Wikipedia",.202,.529,.250,2.30],
        ["Hierarchical+Attention","Wikipedia",.220,.544,.291,2.04]]
    }

def evaluate(eta=.1,projection_eta=.05,delta=.09,seed=31,gold=4.7):
    return {"W01_fall_lookup":fall_lookup(eta),
            "W02_projection":projection_example(projection_eta,delta),
            "W03_hierarchy":hierarchy_example(),
            "T01_child_sum":child_sum_example(eta),
            "T02_ordered_binary":binary_example(eta),
            "T03_relatedness_head":relatedness_example(eta,gold),
            "T04_shared_tree_pair":tree_pair_example(seed,eta,gold),
            "P01_published_tables":published_tables()}

if __name__=="__main__":
    result=serial(evaluate())
    (LAB/"math-results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"groups":len(result),"output":str(LAB/"math-results.json")},ensure_ascii=False))
