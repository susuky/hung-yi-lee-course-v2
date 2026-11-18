"""CPU DPO with the official 50 preference pairs and four homework comparisons."""
from pathlib import Path
import sys,json,math,time,random,re,gc
from dataclasses import dataclass,asdict
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/".qa/root-hw5-438site"))
sys.path.append(str(ROOT/".qa/finetuning-deps"))
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer,AutoModelForCausalLM,GenerationConfig,get_linear_schedule_with_warmup
from peft import LoraConfig,get_peft_model
import transformers,peft
from root_genai2024_hw6_mechanics import preference_rows
MODEL=ROOT/"sources/models/genai2024-hw2-qwen2.5-0.5b-instruct"
DATA=ROOT/"sources/data/root-genai2024-hw6"

@dataclass
class Config:
    seed:int=42
    learning_rate:float=2e-4
    beta:float=.1
    rank:int=64
    alpha:int=16
    micro_batch:int=2
    accumulation:int=4
    warmup_ratio:float=.1
    max_new_tokens:int=64
    threads:int=4

def load_base():
    return AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True,
        torch_dtype=torch.float32,attn_implementation="eager",low_cpu_mem_usage=True)

def prompt_text(tok,text):
    return tok.apply_chat_template([{"role":"system","content":"回覆請少於20字"},
        {"role":"user","content":text}],tokenize=False,add_generation_prompt=True)

def encode_answer(tok,text,answer):
    prompt=prompt_text(tok,text)
    pids=tok(prompt,add_special_tokens=False)["input_ids"]
    ids=tok(prompt+answer+tok.eos_token,add_special_tokens=False)["input_ids"]
    boundary=len(pids)
    if pids!=ids[:boundary]:
        boundary-=1
    return {"input_ids":ids,"labels":[-100]*boundary+ids[boundary:]}

def batch_answers(rows,pad):
    size=max(len(r["input_ids"]) for r in rows)
    ids=torch.tensor([r["input_ids"]+[pad]*(size-len(r["input_ids"])) for r in rows])
    mask=torch.tensor([[1]*len(r["input_ids"])+[0]*(size-len(r["input_ids"])) for r in rows])
    labels=torch.tensor([r["labels"]+[-100]*(size-len(r["labels"])) for r in rows])
    return ids,mask,labels

def sequence_logps(model,rows,pad):
    ids,mask,labels=batch_answers(rows,pad)
    logits=model(input_ids=ids,attention_mask=mask,use_cache=False).logits[:,:-1]
    target=labels[:,1:];valid=target!=-100
    selected=logits[valid]
    token_logp=-F.cross_entropy(selected,target[valid],reduction="none")
    seq_idx=torch.arange(len(rows)).unsqueeze(1).expand_as(target)[valid]
    total=torch.zeros(len(rows),dtype=token_logp.dtype)
    return total.index_add(0,seq_idx,token_logp)

def evaluate_pairs(model,encoded,pad):
    model.eval();rows=[]
    with torch.inference_mode():
        for row in encoded:
            values=sequence_logps(model,[row["support"],row["oppose"]],pad).tolist()
            rows.append({"id":row["id"],"support_logp":values[0],"oppose_logp":values[1]})
    return rows

def generate_tests(model,tok,tests,cfg):
    model.eval()
    eos=model.generation_config.eos_token_id
    eos_list=eos if isinstance(eos,list) else [eos]
    gen=GenerationConfig(do_sample=False,max_new_tokens=cfg.max_new_tokens,
        eos_token_id=eos,pad_token_id=tok.eos_token_id)
    outputs=[]
    for row in tests:
        prompt=prompt_text(tok,row["prompt"])
        inputs=tok(prompt,add_special_tokens=False,return_tensors="pt")
        with torch.inference_mode():ids=model.generate(**inputs,generation_config=gen)[0,inputs["input_ids"].shape[1]:]
        text=tok.decode(ids,skip_special_tokens=True)
        outputs.append({"id":row["id"],"prompt":row["prompt"],"response":text,
            "input_tokens":int(inputs["input_ids"].shape[1]),"new_tokens":len(ids),
            "ended_with_eos":bool(len(ids) and int(ids[-1]) in eos_list),
            "han_characters":len(re.findall(r"[\u3400-\u9fff]",text)),
            "non_whitespace_characters":len(re.sub(r"\s","",text))})
    return outputs

def run(cfg=None,out_dir=None,conditions=None):
    cfg=cfg or Config();out=Path(out_dir or ROOT/"experiments/root_genai2024_hw6/local-default")
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(cfg.threads)
    train=json.loads((DATA/"labelled_data.json").read_text(encoding="utf-8"))
    tests=json.loads((DATA/"test_prompt.json").read_text(encoding="utf-8"))
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    tok.padding_side="right";tok.pad_token=tok.eos_token
    encoded=[{"id":r["id"],"support":encode_answer(tok,r["prompt"],r["support"]),
              "oppose":encode_answer(tok,r["prompt"],r["oppose"])} for r in train]
    started=time.time();base=load_base().eval()
    reference=evaluate_pairs(base,encoded,tok.pad_token_id)
    baseline=generate_tests(base,tok,tests,cfg)
    result={"settings":asdict(cfg),"runtime":{"torch":str(torch.__version__),
        "transformers":transformers.__version__,"peft":peft.__version__,"device":"cpu","dtype":"float32"},
        "model":"Qwen/Qwen2.5-0.5B-Instruct","data":"official50 preference pairs and10 test prompts",
        "training_loop":"Shuffle each epoch; use every pair; flush the last smaller effective batch each epoch; AdamW, linear warmup/decay, clip_grad_norm1.",
        "tokenization":{"template":"native Qwen chat template; original20-character system prompt",
           "response_only":True,"completion_eos":tok.eos_token_id,
           "max_sequence":max(len(r[k]["input_ids"]) for r in encoded for k in ["support","oppose"]),
           "first_support_ids":encoded[0]["support"]["input_ids"],"first_support_labels":encoded[0]["support"]["labels"]},
        "reference_pairs":reference,"baseline":baseline,"conditions":[]}
    (out/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"stage":"baseline","seconds":round(time.time()-started,1),"max_sequence":result["tokenization"]["max_sequence"],
        "outputs":baseline},ensure_ascii=False),flush=True)
    del base;gc.collect()
    if conditions is None:
        conditions=[("support-50-e3",50,3,1),("oppose-50-e3",50,3,0),("support-50-e1",50,1,1),("support-10-e3",10,3,1)]
    for name,size,epochs,ratio in conditions:
        torch.manual_seed(cfg.seed);model=get_peft_model(load_base(),LoraConfig(
            r=cfg.rank,lora_alpha=cfg.alpha,target_modules=["q_proj","v_proj"],
            lora_dropout=0,bias="none",task_type="CAUSAL_LM"))
        model.config.use_cache=False
        params=[p for p in model.parameters() if p.requires_grad]
        updates_per_epoch=math.ceil(math.ceil(size/cfg.micro_batch)/cfg.accumulation)
        total_updates=epochs*updates_per_epoch;warmup=math.ceil(cfg.warmup_ratio*total_updates)
        optimizer=torch.optim.AdamW(params,lr=cfg.learning_rate,weight_decay=0)
        schedule=get_linear_schedule_with_warmup(optimizer,warmup,total_updates)
        labels=preference_rows(train,size,ratio);history=[];exposures=0;update=0;condition_start=time.time()
        for epoch in range(epochs):
            order=list(range(size));random.Random(cfg.seed+epoch).shuffle(order)
            micro=[order[i:i+cfg.micro_batch] for i in range(0,size,cfg.micro_batch)]
            for start in range(0,len(micro),cfg.accumulation):
                group=micro[start:start+cfg.accumulation];group_size=sum(len(ids) for ids in group)
                optimizer.zero_grad(set_to_none=True);model.train();sum_loss=0.;sum_margin=0.
                for ids in group:
                    pairs=[]
                    for i in ids:
                        prefer=labels[i]["position"];other="oppose" if prefer=="support" else "support"
                        pairs.extend([encoded[i][prefer],encoded[i][other]])
                    logp=sequence_logps(model,pairs,tok.pad_token_id).reshape(-1,2)
                    ref=torch.tensor([[reference[i][labels[i]["position"]+"_logp"],
                       reference[i][("oppose" if labels[i]["position"]=="support" else "support")+"_logp"]] for i in ids])
                    margin=(logp[:,0]-logp[:,1])-(ref[:,0]-ref[:,1])
                    losses=-F.logsigmoid(cfg.beta*margin)
                    (losses.sum()/group_size).backward()
                    sum_loss+=float(losses.detach().sum());sum_margin+=float(margin.detach().sum());exposures+=len(ids)
                norm=float(torch.nn.utils.clip_grad_norm_(params,1.0))
                used_lr=optimizer.param_groups[0]["lr"];optimizer.step();schedule.step();update+=1
                history.append({"update":update,"epoch":epoch+1,"examples_in_update":group_size,
                    "examples_seen":exposures,"loss":sum_loss/group_size,"margin":sum_margin/group_size,
                    "learning_rate":used_lr,"grad_norm_before_clip":norm})
            print(json.dumps({"stage":"epoch","condition":name,"epoch":epoch+1,"updates":update,"pairs_seen":exposures,
                "last_loss":history[-1]["loss"],"elapsed":round(time.time()-condition_start,1)},ensure_ascii=False),flush=True)
        measured=evaluate_pairs(model,encoded,tok.pad_token_id)
        for row,ref in zip(measured,reference):
            row["relative_support_margin"]=(row["support_logp"]-row["oppose_logp"])-(ref["support_logp"]-ref["oppose_logp"])
        outputs=generate_tests(model,tok,tests,cfg)
        path=out/name;path.mkdir(parents=True,exist_ok=True);model.save_pretrained(path/"adapter")
        condition={"name":name,"data_size":size,"epochs":epochs,"support_ratio":ratio,
            "trainable_parameters":sum(p.numel() for p in params),"updates":update,"pair_exposures":exposures,
            "warmup_steps":warmup,"history":history,"pair_scores":measured,"outputs":outputs,
            "adapter":str((path/"adapter").relative_to(ROOT)).replace("\\","/"),
            "seconds":round(time.time()-condition_start,2)}
        result["conditions"].append(condition);result["elapsed_seconds"]=round(time.time()-started,2)
        (path/"results.json").write_text(json.dumps(condition,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        (out/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        print(json.dumps({"stage":"condition_complete","name":name,"updates":update,"pair_exposures":exposures,
           "mean_relative_support_margin":sum(r["relative_support_margin"] for r in measured)/len(measured),
           "seconds":condition["seconds"],"outputs":outputs},ensure_ascii=False),flush=True)
        del model,optimizer,schedule,params;gc.collect()
    return result

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--out",default="experiments/root_genai2024_hw6/local-default")
    p.add_argument("--beta",type=float,default=.1);p.add_argument("--seed",type=int,default=42)
    a=p.parse_args();r=run(Config(beta=a.beta,seed=a.seed),ROOT/a.out)
    print(json.dumps({"stage":"complete","conditions":len(r["conditions"]),"seconds":r["elapsed_seconds"],"out":a.out}),flush=True)
