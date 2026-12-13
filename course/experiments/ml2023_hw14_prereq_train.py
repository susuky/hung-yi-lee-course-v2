"""Role-question continual learning: one network, controlled update order."""
from pathlib import Path
import copy,itertools,json,time,platform
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

NAMES=["Mary","Fred","Bill","Jeff","Sandra","Daniel"]
OBJECTS=["cake","book","milk","key"]
TASKS=["giver","receiver"]

def build_data(people=6):
    names=NAMES[:people];rows=[]
    for a,b,o,q in itertools.product(range(people),range(people),range(4),range(2)):
        if a==b:continue
        y=a if q==0 else b
        rows.append({"giver":a,"receiver":b,"object":o,"task":q,
          "story":f"{names[a]} gave the {OBJECTS[o]} to {names[b]}.",
          "question":f"Who gave the {OBJECTS[o]} to {names[b]}?" if q==0 else f"Who did {names[a]} give the {OBJECTS[o]} to?",
          "answer":names[y],"label":y,"split":"train" if o<2 else "test"})
    width=2*people+6
    def pack(split,q):
        sel=[r for r in rows if r["split"]==split and r["task"]==q]
        x=torch.zeros(len(sel),width)
        for i,r in enumerate(sel):
            x[i,r["giver"]]=1;x[i,people+r["receiver"]]=1
            x[i,2*people+r["object"]]=1;x[i,2*people+4+q]=1
        return x,torch.tensor([r["label"] for r in sel]),sel
    return rows,[pack("train",q) for q in range(2)],[pack("test",q) for q in range(2)]

def make_model(people=6,hidden=32):
    return nn.Sequential(nn.Linear(2*people+6,hidden),nn.ReLU(),nn.Linear(hidden,people))

@torch.no_grad()
def evaluate(model,sets):
    out=[]
    for x,y,rows in sets:
        z=model(x);p=z.softmax(1);pred=z.argmax(1)
        out.append({"accuracy":int((pred==y).sum())/len(y),
          "correct":int((pred==y).sum()),"count":len(y),
          "loss":float(F.cross_entropy(z,y)),
          "mean_correct_probability":float(p[torch.arange(len(y)),y].mean()),
          "predictions":pred.tolist(),"probe_probabilities":p[0].tolist(),"probe_row":rows[0]})
    return out

def snapshot(model,sets,step,seen):
    return {"step":step,"seen":list(seen),"tasks":evaluate(model,sets)}

def compact(s):
    return {"step":s["step"],"seen":s["seen"],"tasks":[{k:v for k,v in t.items() if k not in ["predictions","probe_probabilities","probe_row"]} for t in s["tasks"]]}

def one_new_step(model,train,test,learning_rate):
    probe=copy.deepcopy(model);params=list(probe.parameters())
    xa,ya,_=train[0];xb,yb,_=train[1]
    la=F.cross_entropy(probe(xa),ya);lb=F.cross_entropy(probe(xb),yb)
    ga=torch.autograd.grad(la,params);gb=torch.autograd.grad(lb,params)
    dot=sum(float((a*b).sum()) for a,b in zip(ga,gb))
    na=sum(float((a*a).sum()) for a in ga)**.5
    nb=sum(float((b*b).sum()) for b in gb)**.5
    before=evaluate(probe,train);test_before=evaluate(probe,test)
    with torch.no_grad():
        for p,g in zip(params,gb):p.add_(g,alpha=-learning_rate)
    after=evaluate(probe,train);test_after=evaluate(probe,test)
    return {"batch":"all receiver training rows","learning_rate":learning_rate,
      "old_grad_norm":na,"new_grad_norm":nb,"dot":dot,
      "cosine":dot/(na*nb) if na*nb else None,
      "old_first_order_loss_change":-learning_rate*dot,
      "new_first_order_loss_change":-learning_rate*nb*nb,
      "before":before,"after":after,
      "old_actual_loss_change":after[0]["loss"]-before[0]["loss"],
      "new_actual_loss_change":after[1]["loss"]-before[1]["loss"],
      "test_before":test_before,"test_after":test_after}

def sequential_metrics(matrix,order):
    r=np.asarray(matrix,dtype=float)[:,order]
    return {"order":[TASKS[q] for q in order],"ordered_matrix":r.tolist(),
      "final_mean":float(r[-1].mean()),
      "bwt":float(r[2,0]-r[1,0]),"fwt":float(r[1,1]-r[0,1])}

def run_study(output,seed=2023,steps=500,learning_rate=.1,hidden=32,people=6,batch_size=32):
    started=time.perf_counter();out=Path(output);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);torch.manual_seed(seed)
    rows,train,test=build_data(people);model=make_model(people,hidden)
    initial=copy.deepcopy(model.state_dict())
    batches=[torch.randint(len(train[q][1]),(steps,batch_size),generator=torch.Generator().manual_seed(seed+101+q)) for q in range(2)]
    init=snapshot(model,test,0,[0,0]);results={};checkpoints={}
    for arm in ["AB","BA","interleaved","freeze_A"]:
        model.load_state_dict(initial);opt=torch.optim.SGD(model.parameters(),lr=learning_rate)
        schedule=([0]*steps+[1]*steps if arm=="AB" else [1]*steps+[0]*steps if arm=="BA" else [q for _ in range(steps) for q in [0,1]] if arm=="interleaved" else [0]*steps)
        used=[0,0];seen=[0,0];history=[compact(init)];stage=[init];saved=[]
        for step,q in enumerate(schedule,1):
            x,y,_=train[q];idx=batches[q][used[q]];used[q]+=1
            opt.zero_grad();loss=F.cross_entropy(model(x[idx]),y[idx]);loss.backward();opt.step();seen[q]+=len(idx)
            if step%25==0 or step in [1,5,10,steps,steps+1,steps+5,steps+10,len(schedule)]:
                history.append(compact(snapshot(model,test,step,seen)))
            if step in [steps,len(schedule)]:
                stage.append(snapshot(model,test,step,seen));saved.append(copy.deepcopy(model.state_dict()))
            if arm=="AB" and step==steps:gradient=one_new_step(model,train,test,learning_rate)
        if arm=="freeze_A":
            stage.append(snapshot(model,test,steps,seen));saved.append(copy.deepcopy(model.state_dict()))
        matrix=[[a["accuracy"] for a in s["tasks"]] for s in stage]
        metrics=sequential_metrics(matrix,[0,1] if arm=="AB" else [1,0]) if arm in ["AB","BA"] else None
        results[arm]={"history":history,"stages":stage,"matrix":matrix,"metrics":metrics,
          "updates":len(schedule),"examples_seen":seen,"final_train":evaluate(model,train),
          "old_query_answers_as_receiver":sum(p==r["receiver"] for p,r in zip(stage[-1]["tasks"][0]["predictions"],test[0][2]))/len(test[0][2]),
          "new_query_answers_as_giver":sum(p==r["giver"] for p,r in zip(stage[-1]["tasks"][1]["predictions"],test[1][2]))/len(test[1][2])}
        checkpoints[arm]=saved
        print(json.dumps({"arm":arm,"matrix":matrix,"updates":len(schedule),"examples_seen":seen}),flush=True)
    feature_names=[f"giver:{n}" for n in NAMES[:people]]+[f"receiver:{n}" for n in NAMES[:people]]+[f"object:{o}" for o in OBJECTS]+["ask:giver","ask:receiver"]
    record={"config":{"seed":seed,"steps_per_task":steps,"learning_rate":learning_rate,"hidden":hidden,
      "people":people,"batch_size":batch_size,"device":"cpu","dtype":"float32","threads":4},
      "runtime":{"python":platform.python_version(),"torch":torch.__version__,"numpy":np.__version__},
      "parameter_count":sum(p.numel() for p in model.parameters()),
      "data":{"names":NAMES[:people],"objects":OBJECTS,"feature_names":feature_names,
        "train_per_task":len(train[0][1]),"test_per_task":len(test[0][1]),
        "training_objects":OBJECTS[:2],"testing_objects":OBJECTS[2:],
        "ordered_person_pairs":people*(people-1),"same_person_pairs_across_splits":True},
      "arms":results,"gradient":gradient,"elapsed_seconds":time.perf_counter()-started}
    (out/"results.json").write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf-8")
    (out/"questions.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf-8")
    torch.save({"initial":initial,"stages":checkpoints,"config":record["config"]},out/"checkpoints.pt")
    np.savez(out/"data.npz",train_x=torch.cat([a[0] for a in train]).numpy(),train_y=torch.cat([a[1] for a in train]).numpy(),test_x=torch.cat([a[0] for a in test]).numpy(),test_y=torch.cat([a[1] for a in test]).numpy(),batches_a=batches[0].numpy(),batches_b=batches[1].numpy())
    return record

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--output",default="experiments/output/ml2023-hw14-prereq/default")
    p.add_argument("--seed",type=int,default=2023);p.add_argument("--steps",type=int,default=500)
    p.add_argument("--learning-rate",type=float,default=.1);p.add_argument("--hidden",type=int,default=32)
    p.add_argument("--people",type=int,default=6);p.add_argument("--batch-size",type=int,default=32)
    a=p.parse_args();run_study(**vars(a))
