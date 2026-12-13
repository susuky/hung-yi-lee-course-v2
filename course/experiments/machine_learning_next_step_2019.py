"""Small, executable examples accompanying The Next Step for Machine Learning (2019)."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/results/machine-learning-next-step-2019"
FIG=ROOT/"assets/experiments/machine-learning-next-step-2019"
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"white"})
COLORS=["#3261a8","#ce6129","#26907a"]

def savefig(fig,name):
    FIG.mkdir(parents=True,exist_ok=True)
    fig.savefig(FIG/f"{name}.png",dpi=160,bbox_inches="tight")
    plt.close(fig)

def confidence_example():
    centers=np.array([[-1.,0.],[1.,0.]])
    points=np.array([[-.9,.1],[0.,10.],[100.,100.]])
    d2=((points[:,None]-centers[None])**2).sum(-1)
    logits=-d2
    ex=np.exp(logits-logits.max(1,keepdims=True))
    probabilities=ex/ex.sum(1,keepdims=True)
    nearest=np.sqrt(d2.min(1))
    rows=[{"input":x.tolist(),"probabilities":p.tolist(),"confidence":float(p.max()),
           "nearest_distance":float(d),"accept_with_radius_1_5":bool(d<=1.5)}
          for x,p,d in zip(points,probabilities,nearest)]
    gx,gy=np.meshgrid(np.linspace(-4,4,241),np.linspace(-3,3,181))
    grid=np.stack([gx,gy],-1)
    gd2=((grid[:,:,None]-centers[None,None])**2).sum(-1)
    ge=np.exp(-gd2+gd2.min(-1,keepdims=True))
    confidence=(ge/ge.sum(-1,keepdims=True)).max(-1)
    distance=np.sqrt(gd2.min(-1))
    fig,axes=plt.subplots(1,2,figsize=(11,4.2))
    im=axes[0].imshow(confidence,extent=[-4,4,-3,3],origin="lower",vmin=.5,vmax=1,cmap="Blues",aspect="auto")
    fig.colorbar(im,ax=axes[0],label="Max probability")
    axes[1].contourf(gx,gy,distance,levels=[0,1.5,8],colors=["#c9e9db","#f5e2d5"])
    axes[1].contour(gx,gy,distance,levels=[1.5],colors=["#23856d"])
    for ax in axes:
        ax.scatter(centers[:,0],centers[:,1],s=80,c=COLORS[:2],edgecolor="black",label="Known centers")
        ax.set(xlabel="Feature 1",ylabel="Feature 2")
    axes[0].set_title("Relative preference over two known classes")
    axes[1].set_title("Distance to the closest known center")
    savefig(fig,"confidence-and-distance")
    return {"definition":"Two fixed prototypes; logits are negative squared distance; radius 1.5 is chosen for this toy example.","centers":centers.tolist(),"rows":rows}

def shortcut_example():
    y=np.array([0]*5+[1]*5)
    shape=y.copy();shape[[1,8]]=1-shape[[1,8]]
    watermark=y.copy();watermark[[2,7]]=1-watermark[[2,7]]
    conditions={"source":(shape,watermark),"watermark flipped":(shape,1-watermark),"shape flipped":(1-shape,watermark)}
    results={k:{"shape_rule_accuracy":float(np.mean(a==y)),"watermark_rule_accuracy":float(np.mean(b==y))}
             for k,(a,b) in conditions.items()}
    matrix=np.array([[r["shape_rule_accuracy"],r["watermark_rule_accuracy"]] for r in results.values()]).T
    fig,ax=plt.subplots(figsize=(9,3.8))
    ax.imshow(matrix,vmin=0,vmax=1,cmap="Blues",aspect="auto")
    ax.set_xticks(range(3),list(results));ax.set_yticks(range(2),["Use shape","Use watermark"])
    for i in range(2):
        for j in range(3):ax.text(j,i,f"{matrix[i,j]:.0%}",ha="center",va="center",fontsize=20,color="white" if matrix[i,j]>.5 else "#182b45")
    ax.set_title("Ten toy examples, two fixed decision rules")
    savefig(fig,"same-score-different-evidence")
    rows=[{"label":int(a),"shape_feature":int(b),"watermark_feature":int(c)} for a,b,c in zip(y,shape,watermark)]
    return {"definition":"Predictions copy one binary feature; no model training is used in this toy example.","rows":rows,"conditions":results}

def forgetting_example():
    steps=20;alpha=.25
    naive=[-2.];replay=[-2.]
    for _ in range(steps):
        naive.append(naive[-1]-alpha*(naive[-1]-2))
        replay.append(replay[-1]-alpha*((replay[-1]-2)+(replay[-1]+2)))
    naive=np.array(naive);replay=np.array(replay)
    def losses(theta):return {"theta":float(theta),"loss_A":float(.5*(theta+2)**2),"loss_B":float(.5*(theta-2)**2)}
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    axes[0].plot(naive,label="Update on B only",color=COLORS[1]);axes[0].plot(replay,label="B + old A loss",color=COLORS[0])
    axes[0].axhline(-2,color="#888",ls=":",label="A optimum");axes[0].axhline(2,color="#888",ls="--",label="B optimum")
    axes[0].set(xlabel="Update step",ylabel="Parameter",title="One shared parameter");axes[0].legend(fontsize=9)
    axes[1].plot(.5*(naive+2)**2,label="A loss after B-only updates",color=COLORS[1])
    axes[1].plot(.5*(naive-2)**2,label="B loss after B-only updates",color=COLORS[2])
    axes[1].plot(.5*(replay+2)**2,label="A loss with old-task term",color=COLORS[0],ls="--")
    axes[1].set(xlabel="Update step",ylabel="Loss",title="Track both tasks after every update");axes[1].legend(fontsize=9)
    savefig(fig,"forgetting-two-tasks")
    return {"definition":"L_A=0.5(theta+2)^2; L_B=0.5(theta-2)^2; the old-task condition optimizes L_A+L_B.","alpha":alpha,"steps":steps,"naive_final":losses(naive[-1]),"old_task_term_final":losses(replay[-1]),"exact_optima":{"A":losses(-2),"B":losses(2),"sum":losses(0)},"naive_trace":naive.tolist(),"old_task_term_trace":replay.tolist()}

def meta_example():
    targets=np.array([1.,2.,3.]);alpha=.5
    theta=float(targets.mean())
    def adapt(start,a):return start-alpha*(start-a)
    def query(start,a):return .5*(adapt(start,a)-a)**2
    grid=np.linspace(-1,5,241)
    outer=np.array([np.mean(query(t,targets)) for t in grid])
    test=2.5
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    axes[0].plot(grid,outer,color=COLORS[0]);axes[0].scatter([0,theta],[np.mean(query(0,targets)),np.mean(query(theta,targets))],c=COLORS[:2],s=70)
    axes[0].set(xlabel="Shared initialization",ylabel="Mean loss after one update",title="Training task optima: 1, 2, 3")
    for i,start in enumerate([0.,theta]):
        after=adapt(start,test);axes[1].plot([0,1],[start,after],"o-",color=COLORS[i],label=f"Start at {start:g}")
    axes[1].axhline(test,color=COLORS[2],ls="--",label="New task optimum 2.5")
    axes[1].set_xticks([0,1],["Before update","After one update"]);axes[1].set(ylabel="Parameter",title="Use the learned start on a new task");axes[1].legend()
    savefig(fig,"learning-an-initialization")
    return {"definition":"Each task is a known scalar quadratic 0.5(theta-a)^2; optimize a shared start for one alpha=0.5 update.","training_optima":targets.tolist(),"learned_start":theta,"alpha":alpha,
            "training_after_one_step":{"start_0":float(np.mean(query(0,targets))),"start_2":float(np.mean(query(theta,targets)))},
            "new_task":{"optimum":test,"from_0":{"adapted":float(adapt(0,test)),"loss":float(query(0,test))},"from_2":{"adapted":float(adapt(theta,test)),"loss":float(query(theta,test))}}}

def few_zero_example():
    support=np.array([[[0.,1.],[1.,0.]],[[3.,3.],[4.,2.]]])
    prototypes=support.mean(1);query=np.array([1.,.5])
    distances=np.linalg.norm(prototypes-query,axis=1)
    attributes=np.array([[1.,1.,0.],[0.,0.,1.],[1.,0.,0.]])
    attr_query=np.array([.9,.85,.1]);attr_dist=np.linalg.norm(attributes-attr_query,axis=1)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for i,points in enumerate(support):
        axes[0].scatter(points[:,0],points[:,1],color=COLORS[i],s=60,label=f"Class {i} support")
        axes[0].scatter(*prototypes[i],color=COLORS[i],marker="X",s=180,edgecolor="black")
    axes[0].scatter(*query,color="#171e29",marker="*",s=160,label="Query")
    axes[0].set(xlabel="Feature 1",ylabel="Feature 2",title="2-way 2-shot: average each class");axes[0].legend(fontsize=9)
    axes[1].barh(["Tapir","Alpaca","Black bear"],attr_dist,color=COLORS);axes[1].invert_yaxis()
    axes[1].set(xlabel="Distance from query attributes",title="Zero-shot: match a supplied description")
    savefig(fig,"few-shot-and-description")
    return {"definition":"Synthetic feature vectors; the zero-shot image attributes are supplied, so this example isolates matching rather than training a visual encoder.","support":support.tolist(),"prototypes":prototypes.tolist(),"query":query.tolist(),"distances":distances.tolist(),"prediction":int(distances.argmin()),
            "zero_shot":{"feature_names":["black body","white belt","long neck"],"classes":["tapir","alpaca","black bear"],"class_attributes":attributes.tolist(),"query_attributes":attr_query.tolist(),"distances":attr_dist.tolist(),"prediction":"tapir"}}

def storage_example():
    n=1_000_000
    dense=np.ones(n,dtype=np.float32)
    dense_zero=dense.copy();dense_zero[100_000:]=0
    index=np.flatnonzero(dense_zero).astype(np.uint32)
    values=dense_zero[index]
    binary_float=np.where(np.arange(n)%2,1,-1).astype(np.float32)
    binary_bool=(binary_float>0)
    packed=np.packbits(binary_bool)
    records=[
        ("Dense float32",dense.nbytes),
        ("90% zero, dense float32",dense_zero.nbytes),
        ("10% values + uint32 indices",values.nbytes+index.nbytes),
        ("Binary values, float32",binary_float.nbytes),
        ("Binary values, bool",binary_bool.nbytes),
        ("Binary values, packed bits",packed.nbytes)]
    fig,ax=plt.subplots(figsize=(10,4.3))
    bars=ax.barh([a for a,b in records],[b/1_000_000 for a,b in records],color=[COLORS[0],COLORS[0],COLORS[2],COLORS[1],COLORS[1],COLORS[1]])
    ax.invert_yaxis();ax.set(xlabel="Payload size (decimal MB)",title="1,000,000 weights: measure actual array bytes",xlim=(0,4.8))
    for bar,(_,num) in zip(bars,records):ax.text(bar.get_width()+.05,bar.get_y()+bar.get_height()/2,f"{num:,} B",va="center")
    savefig(fig,"weight-storage")
    return {"definition":"NumPy array payload bytes; sparse case counts nonzero values plus 32-bit flat indices. Plot measures storage only.","weights":n,"rows":[{"representation":a,"bytes":int(b),"ratio_to_dense":float(dense.nbytes/b)} for a,b in records],"packed_roundtrip_equal":bool(np.array_equal(np.unpackbits(packed)[:n],binary_bool))}

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    results={"confidence":confidence_example(),"shortcuts":shortcut_example(),"forgetting":forgetting_example(),"meta_initialization":meta_example(),"few_zero":few_zero_example(),"storage":storage_example()}
    (OUT/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return results

if __name__=="__main__":
    result=run()
    print(json.dumps({k:v for k,v in result.items() if k not in ["shortcuts","forgetting"]},ensure_ascii=False,indent=2))
    print(json.dumps({"shortcut_conditions":result["shortcuts"]["conditions"],"forgetting_final":{k:v for k,v in result["forgetting"].items() if k.endswith("final")}},ensure_ascii=False,indent=2))
