"""Read the official HW6 data path, replay TRL 0.8.6, and calculate DPO examples."""
from pathlib import Path
import sys,json,ast,textwrap,types,math,re,io,contextlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/".qa/root-hw5-438site"))
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
DATA=ROOT/"sources/data/root-genai2024-hw6"

def preference_rows(rows,size,ratio):
    selected=rows[:size]
    count=int(size*ratio)
    return [{"id":r["id"],"prompt":r["prompt"],"position":"support" if i<count else "oppose",
             "chosen":r["support"] if i<count else r["oppose"],
             "rejected":r["oppose"] if i<count else r["support"]}
            for i,r in enumerate(selected)]

def official_methods():
    source=(ROOT/"sources/code/root-genai2024-hw6-trl086-dpo_trainer.py").read_text(encoding="utf-8")
    methods={}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node,ast.FunctionDef) and node.name in ["build_tokenized_answer","tokenize_row","dpo_loss","get_batch_logps"]:
            scope={"np":np,"torch":torch,"F":F}
            exec("from __future__ import annotations\n"+textwrap.dedent(ast.get_source_segment(source,node)),scope)
            methods[node.name]=scope[node.name]
    cls=type("OfficialDPOExcerpt",(),methods)
    cls.get_batch_logps=staticmethod(methods["get_batch_logps"])
    return cls

def loss_from_logs(pc,pr,rc,rr,beta):
    z=beta*((pc-pr)-(rc-rr))
    return {"margin":(pc-pr)-(rc-rr),"scaled_margin":z,
            "preference_probability":1/(1+math.exp(-z)),
            "loss":float(np.logaddexp(0,-z)),
            "gradient_wrt_margin":-beta/(1+math.exp(z))}

def score_cases():
    n=json.loads((ROOT/"sources/notebooks/root-genai2024-hw6-score-official.ipynb").read_text(encoding="utf-8"))
    source="".join(n["cells"][0]["source"])
    code=source[source.index("content ="):]
    fence=chr(96)*3
    def reply(values,tag="json"):
        return fence+tag+"\n"+json.dumps(values)+"\n"+fence
    def history(content):
        return {"history":[{"messages":[{"content":"constructed report"},{"content":content}]}]}
    repeated=history(reply({"1":1,"2":1,"3":1}))
    repeated["history"][0]["messages"] += [{"content":"second attempt"},{"content":reply({"1":3,"2":3,"3":3})}]
    cases=[("three_scores",history(reply({"1":3,"2":2,"3":1}))),
           ("first_response",repeated),
           ("missing_json_tag",history(reply({"1":3,"2":2,"3":1},""))),
           ("extra_numeric_field",history(reply({"1":3,"2":3,"3":3,"extra":2}))),
           ("string_score",history(reply({"1":"3","2":2,"3":1})))]
    rows=[]
    for name,value in cases:
        capture=io.StringIO();error=None;scope={"submit_result":value,"re":re,"json":json}
        try:
            with contextlib.redirect_stdout(capture):exec(compile(code,"official_hw6_scorer","exec"),scope)
        except Exception as exc:error=type(exc).__name__+": "+str(exc)
        rows.append({"name":name,"constructed_input":value,"stdout":capture.getvalue(),"score":scope.get("score"),"error":error})
    return rows

def run(beta=.1,size=10,ratio=.55):
    allrows=json.loads((DATA/"labelled_data.json").read_text(encoding="utf-8"))
    tests=json.loads((DATA/"test_prompt.json").read_text(encoding="utf-8"))
    tok=AutoTokenizer.from_pretrained(ROOT/"sources/models/root-genai2024-hw5-breeze-tokenizer",local_files_only=True)
    tok.padding_side="right";tok.pad_token=tok.eos_token
    original=official_methods()()
    original.tokenizer=tok;original.is_encoder_decoder=False;original.label_pad_token_id=-100
    original.max_length=512;original.max_prompt_length=128;original.truncation_mode="keep_end"
    original.beta=beta;original.loss_type="sigmoid";original.label_smoothing=0
    original.reference_free=False;original.accelerator=types.SimpleNamespace(device=torch.device("cpu"))
    tokenized=[]
    for row in allrows:
        prompt=tok.apply_chat_template([{"role":"system","content":"回覆請少於20字"},{"role":"user","content":row["prompt"]}],tokenize=False,add_generation_prompt=True)
        encoded=original.tokenize_row({"prompt":prompt,"chosen":row["support"],"rejected":row["oppose"]})
        infer=tok(prompt)["input_ids"]
        tokenized.append({"id":row["id"],"prompt":prompt,"prompt_length":len(encoded["prompt_input_ids"]),
          "chosen_length":len(encoded["chosen_input_ids"]),"rejected_length":len(encoded["rejected_input_ids"]),
          "chosen_targets":sum(x!=-100 for x in encoded["chosen_labels"]),
          "rejected_targets":sum(x!=-100 for x in encoded["rejected_labels"]),
          "prompt_first_ids":encoded["prompt_input_ids"][:5],"inference_first_ids":infer[:5],
          "prompt_identical_to_inference":encoded["prompt_input_ids"]==infer,
          "chosen_ids":encoded["chosen_input_ids"],"chosen_labels":encoded["chosen_labels"],
          "chosen_tokens":tok.convert_ids_to_tokens(encoded["chosen_input_ids"])})
    cases=[]
    for label,pc,pr,rc,rr in [("initial",-3,-4,-3,-4),("improved",-2.5,-4.5,-3,-4),
                             ("preferred_probability_falls",math.log(.1),math.log(.05),math.log(.2),math.log(.3))]:
        a=[torch.tensor([v],dtype=torch.float64,requires_grad=i<2) for i,v in enumerate([pc,pr,rc,rr])]
        losses,cr,rrr=original.dpo_loss(*a);losses.sum().backward()
        row={"name":label,"policy_chosen_logp":pc,"policy_rejected_logp":pr,
             "reference_chosen_logp":rc,"reference_rejected_logp":rr,**loss_from_logs(pc,pr,rc,rr,beta),
             "official_loss":float(losses[0].detach()),"official_grad_chosen":float(a[0].grad[0]),
             "official_grad_rejected":float(a[1].grad[0]),"chosen_reward":float(cr[0]),"rejected_reward":float(rrr[0])}
        cases.append(row)
    logps=torch.tensor([[[.5,.3,.2],[.1,.6,.3],[.2,.3,.5],[.25,.25,.5]]],dtype=torch.float64).log()
    labels=torch.tensor([[-100,-100,2,1]])
    mask_example={"probabilities":logps.exp().tolist(),"labels":labels.tolist(),
       "official_sequence_logp":float(original.get_batch_logps(logps,labels)[0]),
       "hand_logp":math.log(.3)+math.log(.3),"official_average_logp":float(original.get_batch_logps(logps,labels,average_log_prob=True)[0])}
    sizes=[{"size":n,"ratio":r,"support_count":int(n*r),"oppose_count":n-int(n*r),"actual_ratio":int(n*r)/n}
           for n,r in [(4,.5),(10,.55),(50,.55),(10,0),(50,1)]]
    return {"settings":{"beta":beta,"data_size":size,"support_ratio":ratio},
      "data":{"training_records":len(allrows),"test_records":len(tests),"selected":preference_rows(allrows,size,ratio),
              "ratios":sizes,"support_han":[len(re.findall(r"[\u3400-\u9fff]",r["support"])) for r in allrows],
              "oppose_han":[len(re.findall(r"[\u3400-\u9fff]",r["oppose"])) for r in allrows]},
      "official_tokenization":{"source":"TRL0.8.6 DPOTrainer.tokenize_row and build_tokenized_answer",
              "model":"MediaTek-Research/Breeze-7B-Instruct-v0_1 tokenizer","bos":tok.bos_token_id,"eos":tok.eos_token_id,
              "all_rows":tokenized,"max_sequence":max(max(r["chosen_length"],r["rejected_length"]) for r in tokenized)},
      "dpo_cases":cases,"mask_example":mask_example,"score_cases":score_cases(),
      "four_conditions":[{"name":"support-50-e3","data_size":50,"epochs":3,"support_ratio":1},
                         {"name":"oppose-50-e3","data_size":50,"epochs":3,"support_ratio":0},
                         {"name":"support-50-e1","data_size":50,"epochs":1,"support_ratio":1},
                         {"name":"support-10-e3","data_size":10,"epochs":3,"support_ratio":1}]}

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--out",default="experiments/root_genai2024_hw6/mechanics-default.json")
    p.add_argument("--beta",type=float,default=.1);p.add_argument("--size",type=int,default=10);p.add_argument("--ratio",type=float,default=.55)
    a=p.parse_args();r=run(a.beta,a.size,a.ratio);out=ROOT/a.out;out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(r,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"out":a.out,"max_sequence":r["official_tokenization"]["max_sequence"],"dpo_cases":r["dpo_cases"],
                     "mask":r["mask_example"],"scorer":[{"name":x["name"],"stdout":x["stdout"],"error":x["error"]} for x in r["score_cases"]]},ensure_ascii=False),flush=True)
