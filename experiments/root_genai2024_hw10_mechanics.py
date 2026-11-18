"""Execute the original HW10 optimizer/loss blocks and transparent numerical examples."""
from pathlib import Path
import sys,ast,json,math,textwrap,argparse
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/".qa/root-hw10-441site"),str(ROOT/".qa/root-hw5-438site")]
sys.path.append(str(ROOT/".qa/finetuning-deps"))
import torch,numpy as np
import torch.nn.functional as F
from types import SimpleNamespace
from transformers import CLIPTokenizer
from diffusers.optimization import get_scheduler
from diffusers import DDPMScheduler
DATA=ROOT/"sources/data/root-genai2024-hw10"
def original_functions():
    nb=json.loads((ROOT/"sources/notebooks/root-genai2024-hw10-official.ipynb").read_text(encoding="utf-8"))
    setup="".join(nb["cells"][6]["source"]);training="".join(nb["cells"][10]["source"])
    env={"torch":torch,"F":F}
    snr_src=(ROOT/"sources/code/root-genai2024-hw10/diffusers/training_utils.py").read_text(encoding="utf-8")
    n=next(n for n in ast.parse(snr_src).body if isinstance(n,ast.FunctionDef) and n.name=="compute_snr")
    exec(compile(ast.Module(body=[n],type_ignores=[]),str(ROOT/"sources/code/root-genai2024-hw10/diffusers/training_utils.py"),"exec"),env)
    n=next(n for n in ast.parse(setup).body if isinstance(n,ast.FunctionDef) and n.name=="prepare_optimizer")
    exec(compile(ast.Module(body=[n],type_ignores=[]),"official-hw10-cell6","exec"),env)
    loss_node=next(n for n in ast.walk(ast.parse(training)) if isinstance(n,ast.If) and ast.unparse(n.test)=="not snr_gamma")
    function="def original_loss(model_pred,target,noise_scheduler,timesteps,snr_gamma):\n"+textwrap.indent(ast.unparse(loss_node),"    ")+"\n    return loss\n"
    exec(function,env)
    return env,nb
def grade(face,clip,missing):
    if clip<=22 or missing>5:return 0
    for upper,points in [(1.2,10),(1.22,8),(1.25,6),(1.28,4),(1.3,2)]:
        if face<=upper:return points
    return 0
def run(out=None,steps=200,ratio=1.0,gamma=5.0):
    out=Path(out or ROOT/"experiments/root_genai2024_hw10/mechanics-default");out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);env,nb=original_functions()
    scheduler=SimpleNamespace(alphas_cumprod=torch.tensor([.9,.5,.1]))
    t=torch.tensor([0,1,2]);snr=env["compute_snr"](scheduler,t)
    cases=[]
    for kind in ["epsilon","v_prediction"]:
        scheduler.config=SimpleNamespace(prediction_type=kind)
        pred=torch.tensor([[1.],[2.],[3.]],requires_grad=True)
        loss=env["original_loss"](pred,torch.zeros_like(pred),scheduler,t,gamma);loss.backward()
        weights=(torch.ones_like(snr) if not gamma else
                 torch.minimum(snr,torch.full_like(snr,gamma))/(snr if kind=="epsilon" else snr+1))
        cases.append({"prediction_type":kind,"snr":snr.tolist(),"weights":weights.tolist(),"loss":loss.item(),"gradient":pred.grad.squeeze(-1).tolist()})
    scalar=torch.nn.Linear(1,1,bias=False);other=torch.nn.Linear(1,1,bias=False)
    optimizer=env["prepare_optimizer"](scalar,other,1e-4,1e-4)
    schedule=get_scheduler("cosine_with_restarts",optimizer=optimizer,num_warmup_steps=100,num_training_steps=steps,num_cycles=3)
    lrs=[]
    for step in range(steps):
        lrs.append({"step":step+1,"lr_used":optimizer.param_groups[0]["lr"]})
        optimizer.step();schedule.step()
    validation_step=int(steps*ratio)
    try:validations=[i for i in range(1,steps+1) if i%validation_step==0 or i==steps];ratio_error=None
    except ZeroDivisionError:validations=[];ratio_error="ZeroDivisionError"
    captions=sorted((DATA/"Datasets/Brad").glob("*.txt"));images=sorted((DATA/"Datasets/Brad").glob("*.jpg"))
    pairs=[{"index":i,"image":p.name,"caption_file":q.name,"caption":q.read_text(encoding="utf-8").splitlines()[0]} for i,(p,q) in enumerate(zip(images,captions))]
    tok=CLIPTokenizer.from_pretrained(ROOT/"sources/models/root-genai2024-hw10-clip",local_files_only=True)
    tokens=tok([p["caption"] for p in pairs],padding="max_length",max_length=tok.model_max_length,truncation=True,return_tensors="pt")
    lengths=[len(tok(p["caption"]).input_ids) for p in pairs]
    all_source="\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"]=="code")
    tree=ast.parse("\n".join(line for line in all_source.splitlines() if not line.lstrip().startswith(("!","%"))))
    identifiers={}
    for name in ["lora_rank","lora_alpha","seed"]:
        identifiers[name]=[{"line":n.lineno,"context":type(n.ctx).__name__} for n in ast.walk(tree) if isinstance(n,ast.Name) and n.id==name]
    checkpoint_cases=[{"step":100,"face":1.24,"clip":30.0,"missing":0},{"step":200,"face":1.19,"clip":21.0,"missing":0},{"step":300,"face":0.0,"clip":0.0,"missing":3},{"step":400,"face":1.21,"clip":31.0,"missing":0}]
    best=float("inf")
    for row in checkpoint_cases:
        row["selected_as_best"]=row["face"]<best
        if row["selected_as_best"]:best=row["face"]
        row["rubric_points"]=grade(row["face"],row["clip"],row["missing"])
    boundaries=[(1.2,22,0),(1.2,22.0001,0),(1.22,23,5),(1.22,23,6),(1.250001,30,0),(1.300001,30,0),(1.2155983448028564,30.146756172180176,1)]
    grade_cases=[{"face":a,"clip":b,"missing":c,"points":grade(a,b,c)} for a,b,c in boundaries]
    result={"parameters":{"steps":steps,"validation_ratio":ratio,"snr_gamma":gamma},"data_pairs":pairs,"caption_tokens":{"shape":list(tokens.input_ids.shape),"min":min(lengths),"max":max(lengths),"first":tokens.input_ids[0].tolist(),"first_tokens":tok.convert_ids_to_tokens(tokens.input_ids[0].tolist())},
        "identifier_uses":identifiers,"snr_cases":cases,"learning_rates":lrs,"optimizer_defaults":{k:v for k,v in optimizer.defaults.items() if isinstance(v,(str,int,float,bool,type(None),tuple))},"validation":{"step_interval":validation_step,"steps":validations,"image_folders":[f"checkpoint-{s+1000}" for s in validations],"error":ratio_error},
        "sample_exposures":steps*2,"epochs":math.ceil(steps/50),"complete_epochs":steps//50,"equivalent_passes":steps/50,"batches_per_epoch":50,"grade_cases":grade_cases,"constructed_checkpoint_selection":checkpoint_cases,
        "original_saved_output":{"validation":{"prompts":3,"face":1.1819632053375244,"clip":30.577381134033203,"missing":0},"test":{"prompts":25,"face":1.2155983448028564,"clip":30.146756172180176,"missing":1,"points":8}}}
    (out/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"out":str(out),"snr":cases,"validation":result["validation"],"caption_tokens":{k:result["caption_tokens"][k] for k in ["shape","min","max"]}},ensure_ascii=False))
    return result
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path);p.add_argument("--steps",type=int,default=200);p.add_argument("--ratio",type=float,default=1);p.add_argument("--gamma",type=float,default=5)
    a=p.parse_args();run(a.out,a.steps,a.ratio,a.gamma)
