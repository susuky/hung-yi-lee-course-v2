"""Actual CPU Qwen/MiniLM inference for the 2023 planning lesson."""
from __future__ import annotations
import copy, json, re, time
from collections import deque
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel,AutoModelForCausalLM,AutoTokenizer
import ml2023_llm_plan_mechanics as mech
ROOT=Path(__file__).resolve().parents[1]
QWEN=ROOT/"sources/models/genai2024-hw2-qwen2.5-0.5b-instruct"
MINILM=ROOT/"sources/models/ml2023-llm-plan-all-MiniLM-L6-v2"
DEFAULT={"seed":20230520,"threads":4,"beta":.3,"cutoff":0.0,"planner_steps":8,
 "planner_candidates":4,"planner_temperature":.7,"top_p":.9,"story_age":22,
 "extension":".rb","bridge":False,"durations":[2,1,1,3,2,1],"rci_steps":6}
VARIANT={**DEFAULT,"beta":1.0,"story_age":32,"extension":".py",
 "bridge":True,"durations":[2,1,1,6,2,1]}
class Runtime:
    def __init__(self,config):
        self.config=dict(config);torch.set_num_threads(config["threads"])
        self.tokenizer=AutoTokenizer.from_pretrained(QWEN,local_files_only=True)
        self.model=AutoModelForCausalLM.from_pretrained(QWEN,dtype=torch.float32,
          local_files_only=True,attn_implementation="eager").eval()
        self.embed_tokenizer=AutoTokenizer.from_pretrained(MINILM,local_files_only=True)
        self.embed_model=AutoModel.from_pretrained(MINILM,local_files_only=True).eval()
        self.calls=[]
        self.metadata={"torch":torch.__version__,"model":"Qwen/Qwen2.5-0.5B-Instruct",
         "embedding":"sentence-transformers/all-MiniLM-L6-v2","dtype":"float32",
         "device":"CPU","threads":config["threads"],
         "qwen_parameters":sum(p.numel() for p in self.model.parameters()),
         "embedding_parameters":sum(p.numel() for p in self.embed_model.parameters())}
    @torch.inference_mode()
    def embed(self,texts):
        batch=self.embed_tokenizer(texts,padding=True,truncation=True,max_length=256,return_tensors="pt")
        h=self.embed_model(**batch).last_hidden_state
        mask=batch["attention_mask"].unsqueeze(-1).to(h.dtype)
        pooled=(h*mask).sum(1)/mask.sum(1)
        return torch.nn.functional.normalize(pooled,p=2,dim=1).cpu().numpy()
    @torch.inference_mode()
    def generate(self,prompt,tag,max_new=96,count=1,sample=False,seed=None):
        torch.manual_seed(self.config["seed"] if seed is None else seed)
        messages=[{"role":"system","content":"You are a concise assistant. Follow the requested output format."},
                  {"role":"user","content":prompt}]
        ids=self.tokenizer.apply_chat_template(messages,add_generation_prompt=True,return_tensors="pt")
        kwargs={"max_new_tokens":max_new,"num_return_sequences":count,"do_sample":sample,
          "pad_token_id":self.tokenizer.eos_token_id,"eos_token_id":self.tokenizer.eos_token_id,
          "return_dict_in_generate":True,"output_scores":True,"output_logits":True}
        if sample:kwargs.update(temperature=self.config["planner_temperature"],top_p=self.config["top_p"])
        else:kwargs.update(temperature=1.0,top_p=1.0)
        started=time.perf_counter()
        out=self.model.generate(ids,attention_mask=torch.ones_like(ids),**kwargs)
        tail=out.sequences[:,ids.shape[1]:]
        raw=torch.stack(out.logits,dim=1).float().log_softmax(-1)
        processed=torch.stack(out.scores,dim=1).float().log_softmax(-1)
        raw_lp=raw.gather(2,tail.unsqueeze(-1)).squeeze(-1)
        processed_lp=processed.gather(2,tail.unsqueeze(-1)).squeeze(-1)
        rows=[]
        for k,t in enumerate(tail.tolist()):
            eos_index=t.index(self.tokenizer.eos_token_id) if self.tokenizer.eos_token_id in t else len(t)
            n,first=mech.complete_prefix_tokens(self.tokenizer,t)
            rows.append({"text":self.tokenizer.decode(t[:eos_index],skip_special_tokens=True),
              "token_ids":t[:eos_index],"first_line":first.strip().lower(),"first_tokens":n,
              "raw_token_logp":raw_lp[k,:eos_index].tolist(),
              "processed_token_logp":processed_lp[k,:eos_index].tolist(),
              "mean_raw_first":float(raw_lp[k,:n].mean()) if n else None,
              "mean_processed_first":float(processed_lp[k,:n].mean()) if n else None,
              "eos_reached":eos_index<len(t)})
        call={"tag":tag,"prompt":prompt,"settings":{k:v for k,v in kwargs.items() if k not in ["return_dict_in_generate","output_scores","output_logits"]},
          "seed":self.config["seed"] if seed is None else seed,"input_tokens":int(ids.shape[1]),
          "elapsed_seconds":time.perf_counter()-started,"responses":rows}
        self.calls.append(call)
        print(json.dumps({"tag":tag,"responses":len(rows),"generated_tokens":sum(len(x["token_ids"]) for x in rows)},ensure_ascii=False),flush=True)
        return rows

def story_experiment(rt):
    age=rt.config["story_age"]
    parts={
      "relevant_context":f"Liza Turner is a {age}-year-old new lawyer. Peyton Turner is Liza's older sister. Setting: a small American town.",
      "previous_outline":"Liza graduated from law school.",
      "recent_summary":"Liza returned to her hometown, feeling uncertain about starting her career.",
      "current_outline":"Liza asks Peyton for help before her first day at the town courthouse.",
      "recent_verbatim":"Liza unlocked the car and carried her suitcase to the back door. She hoped Peyton was home."}
    prompt="Write a third-person story continuation of 2 sentences. Use the established facts.\n"+"\n".join(k+": "+v for k,v in parts.items())+"\nReturn only the story continuation."
    candidates=rt.generate(prompt,"re3-draft",max_new=96,count=3,sample=True,seed=rt.config["seed"]+100)
    texts=[x["text"] for x in candidates]
    vectors=rt.embed([parts["current_outline"],parts["recent_verbatim"]]+texts)
    relevance=vectors[2:]@vectors[0];continuity=vectors[2:]@vectors[1]
    score=(relevance+continuity)/2
    rows=[{"text":s,"outline_similarity":float(a),"previous_similarity":float(b),"mean_similarity":float(c)}
          for s,a,b,c in zip(texts,relevance,continuity,score)]
    chosen=int(np.argmax(score))
    flawed=f"Liza, a {age+8}-year-old lawyer, thanked her younger sister Peyton for the key."
    edit_prompt=f"Established facts: Liza is {age} years old. Peyton is Liza's older sister.\nSentence: {flawed}\nCorrect the age and sister relationship. Keep the other events. Use numerals for the age. Return only one corrected sentence."
    edited=rt.generate(edit_prompt,"re3-edit",max_new=72)[0]["text"]
    return {"scope":"Qwen drafts and edits; MiniLM mean cosine is this lesson's transparent reranker",
      "prompt_parts":parts,"candidates":rows,"chosen_index":chosen,"chosen":texts[chosen],
      "supplied_inconsistent_sentence":flawed,"edited_sentence":edited,
      "literal_age_present":bool(re.search(r"\b"+str(age)+r"\b",edited)),
      "literal_older_present":"older" in edited.lower()}

def planner_experiment(rt):
    official=json.loads((mech.SOURCE/"language-planner/src/available_actions.json").read_text(encoding="utf-8"))
    assert all(a in official for a in mech.ACTION_NAMES)
    examples=json.loads((mech.SOURCE/"language-planner/src/available_examples.json").read_text(encoding="utf-8"))
    indices=[2,10,117];pool=[examples[i] for i in indices]
    task="Get milk from the fridge and leave the fridge closed."
    titles=[x.splitlines()[0] for x in pool]
    v=rt.embed([task]+titles);similarities=v[1:]@v[0]
    ex_i=int(np.argmax(similarities))
    base=("Plan a household task one atomic action at a time. Return only the next step as a short action phrase, with no numbering or explanation. "
          "When all requested work is done, return an empty line.\n\n"+pool[ex_i]+"\n\nTask: "+task)
    action_vectors=rt.embed(mech.ACTION_NAMES)
    prompt=base;chosen=[];raw_chosen=[];steps=[];stop_reason="step_budget"
    for step in range(rt.config["planner_steps"]):
        samples=rt.generate(prompt+f"\nStep {step+1}:","planner-"+str(step+1),max_new=24,
          count=rt.config["planner_candidates"],sample=True,seed=rt.config["seed"]+200+step)
        phrases=[x["first_line"] for x in samples]
        stop=mech.paper_stop(phrases)
        vec=rt.embed(phrases);cosines=vec@action_vectors.T
        scores=np.full_like(cosines,-np.inf)
        for j,x in enumerate(samples):
            if x["mean_raw_first"] is not None:
                scores[j]=cosines[j]+rt.config["beta"]*x["mean_raw_first"]
        if chosen:scores[:,mech.ACTION_NAMES.index(chosen[-1])]-=.5
        best=np.unravel_index(int(np.argmax(scores)),scores.shape)
        best_score=float(scores[best])
        record={"step":step+1,"samples":samples,"cosines":cosines.tolist(),
          "scores":[[None if not np.isfinite(y) else float(y) for y in row] for row in scores],
          "empty_count":sum(not s for s in phrases),"best_pair":[int(x) for x in best],
          "best_score":best_score if np.isfinite(best_score) else None,
          "selected_action":mech.ACTION_NAMES[best[1]],"selected_phrase":phrases[best[0]]}
        steps.append(record)
        if stop:stop_reason="more_than_half_empty";record["appended"]=False;break
        if not np.isfinite(best_score) or best_score<rt.config["cutoff"]:
            stop_reason="score_cutoff";record["appended"]=False;break
        a=mech.ACTION_NAMES[best[1]]
        chosen.append(a);raw_chosen.append(phrases[best[0]])
        prompt+=f"\nStep {step+1}: {a[0].upper()+a[1:]}"
        record["appended"]=True
    return {"task":task,"official_actions_total":len(official),"action_subset":mech.ACTION_NAMES,
      "example_indices":indices,"example_titles":titles,"example_similarities":similarities.tolist(),
      "selected_example_index":indices[ex_i],"selected_example":pool[ex_i],
      "initial_prompt":base,"final_prompt":prompt,"steps":steps,"stop_reason":stop_reason,
      "mapped_plan":chosen,"selected_raw_plan":raw_chosen,
      "mapped_execution":mech.execute_kitchen(chosen),"raw_execution":mech.execute_kitchen(raw_chosen),
      "near_fridge_diagnostic":mech.execute_kitchen(chosen,{"room":"kitchen","near":"fridge"}),
      "stop_rule":"all-candidate majority emptiness from paper; check before append as saved Notebook",
      "environment_feedback_during_generation":False}

def count_components(mask):
    seen=set();components=[]
    for r,c in zip(*np.where(mask)):
        r=int(r);c=int(c)
        if (r,c) in seen:continue
        q=deque([(r,c)]);seen.add((r,c));component=[]
        while q:
            y,x=q.popleft();component.append([y,x])
            for yy,xx in [(y-1,x),(y+1,x),(y,x-1),(y,x+1)]:
                if 0<=yy<mask.shape[0] and 0<=xx<mask.shape[1] and mask[yy,xx] and (yy,xx) not in seen:
                    seen.add((yy,xx));q.append((yy,xx))
        components.append(component)
    return components

def parse_json_reply(raw):
    text=raw.strip();route="strict"
    if text.startswith(chr(96)*3):
        text="\n".join(text.splitlines()[1:-1]);route="one_fence_removed"
    try:return json.loads(text),route
    except json.JSONDecodeError:return None,"parse_failed"

def dependency_experiment(rt,outdir):
    root=Path(outdir)/"resources";root.mkdir(parents=True,exist_ok=True)
    arr=np.zeros((10,14),dtype=np.int64)
    arr[1:3,1:4]=1;arr[1:4,8:10]=2;arr[6:9,3:6]=1
    if rt.config["bridge"]:arr[2,4:8]=1
    np.save(root/"input.npy",arr)
    # This probe uses actual model selection; the reference DAG below has fixed,
    # named image-computation functions so its data dependencies can be inspected.
    selection_prompt=('Task: count separate objects in a binary foreground mask. Select one model card. '
      'Cards: [{"id":"pixel_count","description":"Count all foreground pixels"},'
      '{"id":"components4","description":"Count separate groups of foreground pixels connected up/down/left/right"},'
      '{"id":"mean_intensity","description":"Return the average pixel intensity"}]. '
      'Return only JSON with keys id and reason.')
    selected_raw=rt.generate(selection_prompt,"hugging-model-selection",max_new=96)[0]["text"]
    selected,route=parse_json_reply(selected_raw)
    probe=None
    if isinstance(selected,dict):
        if selected.get("id")=="components4":probe=len(count_components(arr>0))
        elif selected.get("id")=="pixel_count":probe=int((arr>0).sum())
        elif selected.get("id")=="mean_intensity":probe=float(arr.mean())
    results={};events=[]
    plan=mech.dependency_fixture(rt.config["durations"])["tasks"]
    def task_run(t):
        k=t["id"];start=time.perf_counter()
        if k==0:
            a=np.load(root/"input.npy");np.save(root/"mask.npy",a>0)
            output={"mask":(root/"mask.npy").as_posix()}
        elif k==1:
            cs=count_components(np.load(results[0]["mask"]))
            output={"objects":len(cs),"sizes":[len(x) for x in cs],"components":cs}
            (root/"components.json").write_text(json.dumps(output),encoding="utf-8")
        elif k==2:
            a=np.load(root/"input.npy")
            output={"red_pixels":int((a==1).sum()),"blue_pixels":int((a==2).sum()),"background_pixels":int((a==0).sum())}
            (root/"colors.json").write_text(json.dumps(output),encoding="utf-8")
        elif k==3:
            text=f'{results[1]["objects"]} connected components; {results[2]["red_pixels"]} red pixels and {results[2]["blue_pixels"]} blue pixels.'
            (root/"description.txt").write_text(text,encoding="utf-8");output={"text":text}
        elif k==4:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig,ax=plt.subplots(figsize=(4,3))
            ax.bar(["red","blue"],[results[2]["red_pixels"],results[2]["blue_pixels"]],color=["#b64b42","#3c75a4"])
            ax.set_ylabel("Pixels");fig.tight_layout();fig.savefig(root/"colors.png",dpi=120);plt.close(fig)
            output={"image":(root/"colors.png").as_posix()}
        else:
            output={"description":results[3]["text"],"image":results[4]["image"]}
            (root/"report.json").write_text(json.dumps(output,indent=2),encoding="utf-8")
        return output,{"task":k,"dep":t["dep"],"elapsed_seconds":time.perf_counter()-start}
    from concurrent.futures import ThreadPoolExecutor
    pending=plan[:];waves=[]
    while pending:
        ready=[t for t in pending if all(d in results for d in t["dep"])]
        waves.append([t["id"] for t in ready])
        with ThreadPoolExecutor(max_workers=2) as ex:
            jobs=[(t,ex.submit(task_run,t)) for t in ready]
            for t,future in jobs:
                output,event=future.result();results[t["id"]]=output;events.append(event);pending.remove(t)
    final_prompt="Explain these actual local image-tool results in two sentences, including object count and the output image path. Results: "+json.dumps(results[5])
    response=rt.generate(final_prompt,"hugging-response",max_new=128)[0]["text"]
    return {"scope":"fixed reference DAG with actual NumPy image computations; a separate Qwen selection probe",
      "input_array":arr.tolist(),"bridge":rt.config["bridge"],"model_selection_raw":selected_raw,
      "model_selection":selected,"parse_route":route,"selected_function_output":probe,
      "waves":waves,"tasks":plan,"results":results,"events":events,"response":response}

def rci_experiment(rt):
    env=mech.Terminal(rt.config["extension"])
    initial_html=env.html()
    task=f"Use the webpage terminal to delete the file ending with {rt.config['extension']}."
    rules=('This is a simulated webpage terminal. The input is focused. '
      'Allowed actions: type TEXT, press enter, press backspace, clickxpath //input[@id="command"]. '
      'Typing changes only the input field; press enter executes it. The terminal understands ls and rm FILENAME. '
      'Use the current HTML to read command output.')
    base=rules+"\nTask: "+task+"\nHTML: "+initial_html
    plan=rt.generate(base+"\nGive a short numbered plan.","rci-plan",max_new=128)[0]["text"]
    critique=rt.generate(base+"\nPlan: "+plan+"\nFind problems with this plan for the task. Give one concise critique.","rci-critique",max_new=96)[0]["text"]
    improved=rt.generate(base+"\nPlan: "+plan+"\nCritique: "+critique+"\nWrite the improved numbered plan.","rci-improved",max_new=128)[0]["text"]
    process=mech.official_function(mech.SOURCE/"rci-agent/llm_agent.py","process_instruction",{"re":re})
    obj=None;trace=[]
    pattern=r'^(type\s.+|press\s(enter|backspace)|clickxpath\s.+)$'
    for k in range(rt.config["rci_steps"]):
        p=rules+"\nTask: "+task+"\nPlan: "+improved+"\nCurrent HTML: "+env.html()+"\nExecuted actions: "+json.dumps([r["action"] for r in env.history])
        raw=rt.generate(p+"\nReturn only the next single action as plain text.","rci-action-"+str(k+1),max_new=48)[0]["text"]
        grounded=rt.generate(p+"\nProposed action: "+raw+"\nConsidering the current HTML and the current input value, return the single action to execute now. Plain text only.","rci-state-"+str(k+1),max_new=48)[0]["text"]
        action=process(obj,grounded);repairs=[]
        for j in range(3):
            if re.fullmatch(pattern,action):break
            repaired=rt.generate(p+"\nProposed action: "+action+"\nThis does not match the allowed action format. Return one matching instruction with no explanation.","rci-format-"+str(k+1)+"-"+str(j+1),max_new=48)[0]["text"]
            repairs.append(repaired);action=process(obj,repaired)
        if not re.fullmatch(pattern,action):
            trace.append({"step":k+1,"proposal":raw,"grounded":grounded,"repairs":repairs,"action":action,"format_valid":False});break
        event=env.step(action)
        trace.append({"step":k+1,"proposal":raw,"grounded":grounded,"repairs":repairs,"action":action,"format_valid":True,"event":event})
        if event["error"] or env.goal():break
    return {"task":task,"initial_html":initial_html,"plan":plan,"critique":critique,"improved_plan":improved,
      "trace":trace,"goal":env.goal(),"files_remaining":env.files,"final_html":env.html(),
      "scope":"actual Qwen prompting on an in-memory webpage-terminal fixture"}

def run_all(config,outdir):
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    rt=Runtime(config)
    mechanics=mech.run(rt.tokenizer,config)
    (outdir/"mechanics.json").write_text(json.dumps(mechanics,ensure_ascii=False,indent=2),encoding="utf-8")
    result={"settings":dict(config),"runtime":rt.metadata}
    for name,fn in [("story",lambda:story_experiment(rt)),("planner",lambda:planner_experiment(rt)),
                    ("dag",lambda:dependency_experiment(rt,outdir)),("rci",lambda:rci_experiment(rt))]:
        result[name]=fn()
        (outdir/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
        (outdir/"model-calls.json").write_text(json.dumps(rt.calls,ensure_ascii=False,indent=2),encoding="utf-8")
    result["call_batches"]=len(rt.calls)
    result["generated_responses"]=sum(len(c["responses"]) for c in rt.calls)
    (outdir/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    return mechanics,result
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--outdir",required=True);parser.add_argument("--variant",action="store_true")
    a=parser.parse_args();run_all(VARIANT if a.variant else DEFAULT,a.outdir)
