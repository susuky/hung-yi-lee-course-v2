"""Numerical mechanics for the 2023 LLM planning lesson."""
from __future__ import annotations
import ast, copy, json, re
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/"sources/code/ml2023-llm-plan"
ACTION_NAMES=["walk to kitchen","walk to fridge","find fridge","turn to fridge",
 "open fridge","find milk","grab milk","close fridge","walk to table",
 "put milk on table","drink milk","walk to bedroom","switch on light"]
def official_function(path,name,namespace=None):
    """Compile one unchanged author function, avoiding unrelated API setup."""
    tree=ast.parse(Path(path).read_text(encoding="utf-8"))
    node=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==name)
    scope={} if namespace is None else dict(namespace)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),"exec"),scope)
    return scope[name]
def notebook_stop(samples,log_probs,fraction=.5):
    ids=np.argsort(log_probs)[-int(fraction*len(samples)):]
    return bool(all(len(samples[i])==0 for i in ids)),ids.tolist()
def paper_stop(samples):
    return sum(len(s)==0 for s in samples)>len(samples)/2
def stop_fixtures():
    fixtures=[
      {"name":"exactly_half_empty_high_score","samples":["","","walk to kitchen","open fridge"],"log_probs":[-.1,-.2,-1.,-2.]},
      {"name":"majority_empty_one_nonempty_high_score","samples":["","","","open fridge"],"log_probs":[-1.,-2.,-3.,-.1]}]
    for f in fixtures:
        f["paper_stop"]=paper_stop(f["samples"])
        f["notebook_stop"],f["top_half_indices"]=notebook_stop(f["samples"],f["log_probs"])
        f["empty_fraction"]=sum(not s for s in f["samples"])/len(f["samples"])
        f["matching_scores"]=[.9 if s else None for s in f["samples"]]
        valid=[i for i,s in enumerate(f["samples"]) if s]
        best=max(valid,key=lambda i: .9+.3*f["log_probs"][i])
        f["best_nonempty_action"]=f["samples"][best]
        f["paper_appended_action"]=f["best_nonempty_action"]
        f["paper_continues"]=not f["paper_stop"]
        f["notebook_appended_action"]=None if f["notebook_stop"] else f["best_nonempty_action"]
        f["notebook_continues"]=not f["notebook_stop"]
        f["check_order"]="Paper Algorithm 1 appends before its stop test; saved Notebook checks before append."
    return fixtures
def complete_prefix_tokens(tokenizer,ids):
    """Keep whole tokens strictly before the first newline/EOS token."""
    end=len(ids)
    for i,t in enumerate(ids):
        if t==tokenizer.eos_token_id or "\n" in tokenizer.decode(ids[:i+1],skip_special_tokens=False):
            end=i;break
    return end,tokenizer.decode(ids[:end],skip_special_tokens=True)
def token_index_fixture(tokenizer,beta=.3):
    # Log-probabilities below are GIVEN test inputs; token boundaries are real.
    examples=[("open fridge\nthen carefully take the milk and close the door",.95,-.1,-2.),
              ("walk to kitchen\nthen open the fridge",.87,-.6,-.6)]
    rows=[]
    for text,cos,head_lp,tail_lp in examples:
        ids=tokenizer.encode(text,add_special_tokens=False)
        n,prefix=complete_prefix_tokens(tokenizer,ids)
        token_lp=[head_lp]*n+[tail_lp]*(len(ids)-n)
        char_cut=text.index("\n")
        old=float(np.mean(token_lp[:char_cut]));fixed=float(np.mean(token_lp[:n]))
        rows.append({"text":text,"action":prefix.strip(),"ids":ids,
          "pieces":[tokenizer.decode([v]) for v in ids],"newline_char_index":char_cut,
          "prefix_token_count":n,"original_tokens_kept":min(char_cut,len(ids)),
          "token_log_probs":token_lp,"cosine":cos,"original_mean_logp":old,
          "fixed_mean_logp":fixed,"original_score":cos+beta*old,"fixed_score":cos+beta*fixed})
    return {"scope":"hand-set log-probabilities with actual Qwen token boundaries",
      "beta":beta,"rows":rows,
      "original_choice":rows[int(np.argmax([x["original_score"] for x in rows]))]["action"],
      "fixed_choice":rows[int(np.argmax([x["fixed_score"] for x in rows]))]["action"]}
def score_fixture(beta=.3,repeat_penalty=.5):
    cos=np.array([[.95,.20,.10],[.70,.91,.12],[.15,.25,.99]])
    mean_lp=np.array([-.1,-.2,-1.2])
    score=cos+beta*mean_lp[:,None]
    repeat=score.copy();repeat[:,0]-=repeat_penalty
    best=np.unravel_index(int(np.argmax(score)),score.shape)
    best_repeat=np.unravel_index(int(np.argmax(repeat)),repeat.shape)
    return {"proposals":["open the refrigerator","walk into the kitchen","take a carton of milk"],
      "actions":["open fridge","walk to kitchen","grab milk"],"cosines":cos.tolist(),
      "mean_logp":mean_lp.tolist(),"beta":beta,"scores":score.tolist(),
      "previous_action":"open fridge","repeat_penalty":repeat_penalty,
      "scores_after_repeat":repeat.tolist(),"best_pair":[int(x) for x in best],"repeat_best_pair":[int(x) for x in best_repeat]}
def execute_kitchen(actions,initial_state=None):
    """Teaching preconditions, separate from the full VirtualHome simulator."""
    state={"room":"hall","near":None,"fridge_open":False,"holding_milk":False,"milk_on_table":False,"drank":False}
    if initial_state is not None:state.update(initial_state)
    initial=copy.deepcopy(state)
    trace=[];executable=True
    for i,a in enumerate(actions):
        before=copy.deepcopy(state);why=""
        if a not in ACTION_NAMES:why="unknown action string"
        elif a=="walk to kitchen":state.update(room="kitchen",near=None)
        elif a=="walk to bedroom":state.update(room="bedroom",near=None)
        elif a in ["walk to fridge","find fridge","turn to fridge"]:
            if state["room"]!="kitchen":why="must be in kitchen"
            elif a=="walk to fridge":state["near"]="fridge"
        elif a in ["open fridge","close fridge"]:
            if state["near"]!="fridge":why="must be near fridge"
            elif a=="open fridge" and state["fridge_open"]:why="fridge already open"
            elif a=="close fridge" and not state["fridge_open"]:why="fridge already closed"
            else:state["fridge_open"]=(a=="open fridge")
        elif a in ["find milk","grab milk"]:
            if not state["fridge_open"] or state["near"]!="fridge":why="milk requires nearby open fridge"
            elif a=="grab milk":
                if state["holding_milk"]:why="milk already held"
                else:state["holding_milk"]=True
        elif a=="walk to table":
            if state["room"]!="kitchen":why="must be in kitchen"
            else:state["near"]="table"
        elif a=="put milk on table":
            if not state["holding_milk"] or state["near"]!="table":why="need milk and nearby table"
            else:state.update(holding_milk=False,milk_on_table=True)
        elif a=="drink milk":
            if not state["holding_milk"]:why="need milk in hand"
            else:state.update(holding_milk=False,drank=True)
        elif a=="switch on light":
            if state["room"]!="bedroom":why="light is in bedroom"
        trace.append({"step":i+1,"action":a,"before":before,"after":copy.deepcopy(state),"executed":not bool(why),"reason":why})
        if why:executable=False;break
    return {"actions":actions,"initial_state":initial,"parseable":all(a in ACTION_NAMES for a in actions),"executable":executable,
      "goal":executable and state["holding_milk"] and not state["fridge_open"],"final_state":state,"trace":trace}
def kernel_examples():
    plans={"goal_met":["walk to kitchen","walk to fridge","open fridge","grab milk","close fridge"],
     "missing_precondition":["walk to kitchen","walk to fridge","grab milk","close fridge"],
     "legal_but_other_goal":["walk to bedroom","switch on light"],
     "unsupported_words":["go get the milk from the fridge"]}
    return {k:execute_kitchen(v) for k,v in plans.items()}
def official_rci_checks():
    path=SOURCE/"rci-agent/llm_agent.py"
    obj=SimpleNamespace(prompt=SimpleNamespace(
     davinci_type_regex=r"^type\s.{1,}$",chatgpt_type_regex=r'^type\s[^"]{1,}$',
     press_regex=r"^press\s(enter|arrowleft|arrowright|arrowup|arrowdown|backspace)$",
     clickxpath_regex=r"^clickxpath\s.{1,}$",clickoption_regex=r"^clickoption\s.{1,}$",
     movemouse_regex=r"^movemouse\s.{1,}$"))
    check=official_function(path,"check_regex",{"re":re})
    process=official_function(path,"process_instruction",{"re":re})
    samples=["rm code.rb","type rm code.rb","press enter","press space",
      'clickxpath //input[@id="command"]',"clickxpath //missing","type ls"+chr(96)+" explanatory words"]
    return [{"input":s,"processed":process(obj,s),"accepted":not check(obj,process(obj,s))} for s in samples]
class Terminal:
    """Browser-terminal fixture; file names are strings held in this object."""
    def __init__(self,extension=".rb"):
        self.extension=extension;self.target="code"+extension
        self.files=["alloy.jpg",self.target,"file.gpg","navigator.txt","skynet.html"]
        self.buffer="";self.output="Welcome. Type ls to list files.";self.focused=True;self.history=[]
    def html(self):
        import html
        return '<pre id="terminal">'+html.escape(self.output)+'</pre><input id="command" value="'+html.escape(self.buffer,quote=True)+'">'
    def step(self,action):
        before={"files":self.files[:],"buffer":self.buffer,"output":self.output};error=""
        if action.startswith("type "):
            if self.focused:self.buffer+=action[5:]
            else:error="command input is not focused"
        elif action=="press enter":
            command=self.buffer.strip();self.buffer=""
            if command=="ls":self.output=" ".join(self.files)
            elif command.startswith("rm "):
                name=command[3:]
                if name in self.files:self.files.remove(name);self.output="removed "+name
                else:self.output="no such file: "+name
            else:self.output="unknown command: "+command
        elif action=="press backspace":self.buffer=self.buffer[:-1]
        elif action=='clickxpath //input[@id="command"]':self.focused=True
        else:error="unsupported fixture action"
        row={"action":action,"before":before,"after":{"files":self.files[:],"buffer":self.buffer,"output":self.output},"error":error}
        self.history.append(row);return row
    def goal(self):return self.target not in self.files
def terminal_typing_fixture(extension=".rb"):
    t=Terminal(extension)
    rows=[t.step("type ls"),t.step("press enter"),t.step("type rm "+t.target)]
    before=t.goal();rows.append(t.step("press enter"))
    return {"extension":extension,"target":t.target,"trace":rows,
       "goal_after_typing_only":before,"goal_after_enter":t.goal()}
def dependency_fixture(durations=None):
    tasks=[{"id":0,"name":"mask","dep":[]},{"id":1,"name":"components","dep":[0]},
      {"id":2,"name":"colors","dep":[]},{"id":3,"name":"description","dep":[1,2]},
      {"id":4,"name":"chart","dep":[1,2]},{"id":5,"name":"report","dep":[3,4]}]
    d=[2,1,1,3,2,1] if durations is None else list(durations);finish={}
    for t,w in zip(tasks,d):
        t["duration"]=w;t["start"]=max((finish[i] for i in t["dep"]),default=0)
        t["finish"]=t["start"]+w;finish[t["id"]]=t["finish"]
    return {"scope":"given duration units, unlimited workers; not wall-clock measurements",
      "tasks":tasks,"serial":sum(d),"parallel":max(finish.values())}
def official_dependency_replay():
    fix=official_function(SOURCE/"jarvis/hugginggpt/server/awesome_chat.py","fix_dep")
    task=[{"id":0,"task":"mask","dep":[99],"args":{"image":"input.png"}},
      {"id":1,"task":"components","dep":[-1],"args":{"image":"<GENERATED>-0"}},
      {"id":2,"task":"report","dep":[0],"args":{"text":"<GENERATED>-1","image":"<GENERATED>-0"}}]
    return {"before":copy.deepcopy(task),"after":fix(task)}
def paper_numbers():
    return {"re3":{"call_names":["GPT3-175B","GPT3-Instruct-175B","GPT3 Edit API","GPT3-Instruct-13B"],
      "calls":[12.,70.2,7.,362.6],"total_calls":sum([12.,70.2,7.,362.6]),
      "tokens":[34510.,25558.,19425.2,48401.8],
      "rolling":{"coherent":45.7,"relevant":44.0},"re3":{"coherent":60.0,"relevant":64.0},
      "coherent_pp":60.0-45.7,"relevant_pp":64.0-44.0},
      "planners":{"models":["GPT-3","Translated GPT-3","Codex","Translated Codex","Human"],
       "executability":[7.79,73.05,18.07,78.57,100.0],"correctness":[77.86,66.13,64.87,54.88,70.05],
       "joint":[6.82,35.23,4.55,27.27,65.91],"exec_conditions":88*7,"human_raters":10,"correct_joint_votes":7}}
def run(tokenizer,config):
    return {"settings":dict(config),"token_index":token_index_fixture(tokenizer,config["beta"]),
      "score":score_fixture(config["beta"]),"stops":stop_fixtures(),"kitchen":kernel_examples(),
      "regex":official_rci_checks(),"terminal":terminal_typing_fixture(config["extension"]),
      "dag":dependency_fixture(config["durations"]),"official_dep":official_dependency_replay(),"paper_numbers":paper_numbers()}
