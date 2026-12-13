"""Small calculations used in the continual-learning introductory lesson."""
from collections import Counter,defaultdict
import json
from pathlib import Path

def role_collision(rows):
    groups=defaultdict(Counter)
    for row in rows:
        key=(tuple(sorted([row["giver"],row["receiver"]])),row["object"],row["task"])
        groups[key][row["label"]]+=1
    correct=sum(max(c.values()) for c in groups.values())
    first=next(iter(groups))
    examples=[r for r in rows if (tuple(sorted([r["giver"],r["receiver"]])),r["object"],r["task"])==first]
    return {"rows":len(rows),"feature_groups":len(groups),
      "ambiguous_groups":sum(len(c)>1 for c in groups.values()),
      "best_possible_correct":correct,"best_possible_accuracy":correct/len(rows),
      "example_rows":examples,
      "encoding":"add giver and receiver one-hot vectors; preserve object and question-type fields"}

def possible_answers(possible_places,queried):
    truths=[place==queried for place in possible_places]
    return {"possible_places":list(possible_places),"query":queried,"world_truths":truths,
      "answer":"yes" if all(truths) else "no" if not any(truths) else "maybe"}

def online_cost(tasks=1000,new_examples=1000,old_buffer=200,bytes_per_example=1024,parameters=806,bytes_per_parameter=4):
    rows=[];buffer_cumulative=0
    for t in range(1,tasks+1):
        old=min(old_buffer,(t-1)*new_examples)
        buffer_cumulative+=new_examples+old
        rows.append({"task":t,
          "new_only_this_round":new_examples,
          "all_data_this_round":t*new_examples,
          "buffer_this_round":new_examples+old,
          "all_data_cumulative":new_examples*t*(t+1)//2,
          "new_only_cumulative":new_examples*t,
          "buffer_cumulative":buffer_cumulative,
          "all_examples_stored":t*new_examples,
          "buffer_old_examples":old,
          "all_data_bytes":t*new_examples*bytes_per_example,
          "buffer_old_bytes":old*bytes_per_example,
          "independent_model_bytes":t*parameters*bytes_per_parameter,
          "shared_model_bytes":parameters*bytes_per_parameter})
    last=rows[-1]
    return {"config":{"tasks":tasks,"new_examples":new_examples,"old_buffer":old_buffer,
       "bytes_per_example":bytes_per_example,"parameters":parameters,"bytes_per_parameter":bytes_per_parameter},
       "by_task":rows,"final":last,
       "all_vs_new_exposure_ratio":last["all_data_cumulative"]/last["new_only_cumulative"],
       "buffer_vs_new_exposure_ratio":last["buffer_cumulative"]/last["new_only_cumulative"],
       "one_example_per_old_task_needed":tasks-1}

def weighted_report(study,giver_share=.05):
    rows=[]
    for arm,r in study["arms"].items():
        a,b=r["matrix"][-1]
        rows.append({"arm":arm,"giver":a,"receiver":b,"equal_task_mean":(a+b)/2,
           "usage_weighted_accuracy":giver_share*a+(1-giver_share)*b,"giver_share":giver_share})
    return rows

def calculate(study,questions,tasks=1000,new_examples=1000,old_buffer=200,giver_share=.05):
    return {"collision":role_collision(questions),
      "possible_worlds":[possible_answers(["classroom","playground"],q) for q in ["classroom","office"]],
      "cost":online_cost(tasks,new_examples,old_buffer,parameters=study["parameter_count"]),
      "weighted_report":weighted_report(study,giver_share),
      "original_image_example":{"after_noisy":{"noisy":.90,"clean":.96},
          "after_clean":{"noisy":.80,"clean":.97},"joint":{"noisy":.89,"clean":.98},
          "old_accuracy_change_pp":-10.0,"new_accuracy_change_pp":1.0,
          "old_relative_accuracy_decline":(.90-.80)/.90,
          "old_error_rate_before":.10,"old_error_rate_after":.20},
      "budget":{"batch_size":study["config"]["batch_size"],
        "by_arm":{arm:{"updates":r["updates"],"question_exposures":r["examples_seen"],
          "total_exposures":sum(r["examples_seen"])} for arm,r in study["arms"].items()}}}

def save_calculations(study_path,output=None,**kwargs):
    p=Path(study_path);d=json.loads(p.read_text(encoding="utf-8"))
    qs=json.loads((p.parent/"questions.json").read_text(encoding="utf-8"))
    results=calculate(d,qs,**kwargs)
    out=Path(output) if output else p.parent/"mechanics.json"
    out.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
    return results

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("study",nargs="?",default="experiments/output/ml2023-hw14-prereq/default/results.json")
    p.add_argument("--tasks",type=int,default=1000);p.add_argument("--new-examples",type=int,default=1000)
    p.add_argument("--old-buffer",type=int,default=200);p.add_argument("--giver-share",type=float,default=.05)
    a=p.parse_args();path=a.study;args=vars(a);args.pop("study");r=save_calculations(path,**args)
    print(json.dumps({k:v for k,v in r.items() if k!="cost"},ensure_ascii=False,indent=2))
    print(json.dumps({"final_cost":r["cost"]["final"],"ratio":r["cost"]["all_vs_new_exposure_ratio"]},indent=2))
