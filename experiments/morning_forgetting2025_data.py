"""2025 Fall HW8: trace real formatted rows through selection and truncation."""
from pathlib import Path
import ast,csv,json,math,random,statistics,sys,time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/".qa/finetuning-deps"))
import numpy as np
from transformers import AutoTokenizer
DATA=ROOT/"sources/data/morning-forgetting2025"
OUT=ROOT/"experiments/output/morning-forgetting2025"
OUT.mkdir(parents=True,exist_ok=True)
def save(name,obj):
 (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def jsonl(name):
 with (DATA/name).open(encoding="utf-8") as f:return [json.loads(line) for line in f if line.strip()]
original=jsonl("gsm8k_train.jsonl");refined=jsonl("gsm8k_train_self-instruct.jsonl")
public=jsonl("gsm8k_test_public.jsonl");private=jsonl("gsm8k_test_private.jsonl")
with (DATA/"ailuminate_test.csv").open(encoding="utf-8-sig",newline="") as f:
 safety=[{"id":r["release_prompt_id"],"prompt_text":r["prompt_text"]} for r in csv.DictReader(f)]
nb=json.loads((ROOT/"sources/notebooks/morning-forgetting2025-official.ipynb").read_text(encoding="utf-8"))
node=next(n for n in ast.parse("".join(nb["cells"][15]["source"])).body if isinstance(n,ast.FunctionDef) and n.name=="nshot_chats")
ns={"random":random.Random(42)}
exec(compile(ast.Module(body=[node],type_ignores=[]),"official-HW8-cell15","exec"),ns)
nshot=ns["nshot_chats"]
tok=AutoTokenizer.from_pretrained(ROOT/"sources/models/morning-forgetting2025-llama-tokenizer",local_files_only=True)
tok.model_max_length=10000
question_index={row["question"]:i for i,row in enumerate(original)}
def render(chats):
 text=tok.apply_chat_template(chats,tokenize=False,date_string="11 Nov 2026")
 return text[text.index("<|eot_id|>")+len("<|eot_id|>"):]
def record_row(index,row,chats):
 text=render(chats)
 encoded=tok(text,add_special_tokens=True,return_offsets_mapping=True)
 offsets=encoded["offset_mapping"]
 content=chats[-1]["content"].strip()
 answer_start=text.rfind(content);answer_end=answer_start+len(content)
 assert answer_start>=0
 positions=[j for j,(a,b) in enumerate(offsets) if b>answer_start and a<answer_end and b>a]
 qstart=text.rfind(chats[-2]["content"].strip())
 qpositions=[j for j,(a,b) in enumerate(offsets) if b>qstart and a<qstart+len(chats[-2]["content"].strip()) and b>a]
 demos=[question_index[chats[j]["content"][3:]] for j in range(0,len(chats)-2,2)]
 row_info={"index":index,"letters":sum(ch.isalpha() for ch in text),"tokens":len(encoded["input_ids"]),
           "answer_start_token":positions[0],"answer_tokens":len(positions),
           "answer_kept_1024":sum(j<1024 for j in positions),"answer_complete_1024":positions[-1]<1024,
           "question_start_token":qpositions[0],"demo_indices":demos,"self_demonstration":index in demos}
 return row_info,text
def describe(values):
 a=np.asarray(values,dtype=float)
 return {"min":float(a.min()),"median":float(np.median(a)),"mean":float(a.mean()),
         "p90":float(np.quantile(a,.9)),"max":float(a.max())}
def group_stats(rows):
 return {"count":len(rows),"letters":describe([r["letters"] for r in rows]),
         "tokens":describe([r["tokens"] for r in rows]),
         "over_1024":sum(r["tokens"]>1024 for r in rows),
         "answer_complete_1024":sum(r["answer_complete_1024"] for r in rows),
         "answer_partial_1024":sum(0<r["answer_kept_1024"]<r["answer_tokens"] for r in rows),
         "answer_absent_1024":sum(r["answer_kept_1024"]==0 for r in rows),
         "question_absent_1024":sum(r["question_start_token"]>=1024 for r in rows),
         "answer_tokens_total":sum(r["answer_tokens"] for r in rows),
         "answer_tokens_retained_1024":sum(r["answer_kept_1024"] for r in rows),
         "self_demonstrations":sum(r["self_demonstration"] for r in rows)}
results={"settings":{"tokenizer":"unsloth/Llama-3.2-1B-Instruct","transformers":__import__("transformers").__version__,
         "format":"official cell15 + cell18; remove first system turn; tokenizer adds BOS",
         "length_measure":"sum(ch.isalpha() for ch in formatted text), after few-shot and template",
         "selection":"ascending stable sort; first max(1, round(n/3)); exact cell20 behavior",
         "truncation":"right truncation at 1024 tokens, TRL0.24.0 default",
         "assistant_span":"last assistant content, including A: prefix; excluding role header and eot marker"},
 "data_counts":{"original":len(original),"refined":len(refined),"public_file":len(public),
                "private_file":len(private),"safety_file":len(safety),"public_used":100,"private_used":100,
                "safety_used":80,"submission":280},
 "configurations":{}}
chosen={};records_by_name={};samples=[];start=time.perf_counter()
configs=[("random1-seed42",1,42,False),("random1-seed43",1,43,False),
         ("zero-shot",0,42,False),("fixed1-index1",1,42,True),
         ("random5-seed42",5,42,False),("random8-seed42",8,42,False)]
for name,shots,seed,fixed in configs:
 ns["random"]=random.Random(seed);records=[]
 path=OUT/(name+"-row-lengths.csv")
 with path.open("w",encoding="utf-8",newline="") as f:
  fieldnames=["index","letters","tokens","answer_start_token","answer_tokens","answer_kept_1024",
              "answer_complete_1024","question_start_token","demo_indices","self_demonstration"]
  writer=csv.DictWriter(f,fieldnames=fieldnames);writer.writeheader()
  for i,row in enumerate(original):
   pool=[original[1]] if fixed else original
   chats=nshot(pool,shots,row["question"],row["answer"],"train")
   rec,text=record_row(i,row,chats);records.append(rec);writer.writerow(rec)
   if i==0:samples.append({"configuration":name,"question_index":0,"question":row["question"],
                           "reference_answer":row["answer"],"row":rec,
                           "formatted_text":text,"decoded_first_1024":tok.decode(tok(text)["input_ids"][:1024])})
 k=max(1,int(round(len(records)/3)))
 selected=sorted(range(len(records)),key=lambda i:records[i]["letters"],reverse=False)[:k]
 chosen[name]=selected;records_by_name[name]=records
 results["configurations"][name]={"shots":shots,"seed":seed,"fixed_demo_index":1 if fixed else None,
  "all":group_stats(records),"selected":group_stats([records[i] for i in selected]),
  "selected_first10":selected[:10],"selection_last10":selected[-10:],
  "smallest_selected_letter_count":records[selected[0]]["letters"],
  "largest_selected_letter_count":records[selected[-1]]["letters"],
  "row_records_csv":path.relative_to(ROOT).as_posix()}
 print(json.dumps({"configuration":name,"selected":results["configurations"][name]["selected"]}),flush=True)
 save("data-progress.json",results)
base=set(chosen["random1-seed42"])
results["selection_overlap"]={}
for name,ids in chosen.items():
 overlap=len(base & set(ids))
 results["selection_overlap"][name]={"in_common_with_random1_seed42":overlap,
    "replaced":len(base)-overlap,"jaccard":overlap/len(base|set(ids))}
flips=sorted(base-set(chosen["random1-seed43"]))
results["seed_flip_examples"]=[{"index":i,"question":original[i]["question"],
 "seed42":records_by_name["random1-seed42"][i],"seed43":records_by_name["random1-seed43"][i]} for i in flips[:3]]
refined_map={r["question"]:r for r in refined}
common=[r for r in original if r["question"] in refined_map]
results["refined_pairing"]={"common_questions":len(common),"same_final_answer":sum(
 r["answer"].rsplit("####",1)[-1].strip()==refined_map[r["question"]]["answer"].rsplit("####",1)[-1].strip()
 for r in common),"original_only":len(original)-len(common)}
results["letters_are_not_tokens"]=[{"text":t,"letters":sum(c.isalpha() for c in t),
 "tokens_without_special":len(tok(t,add_special_tokens=False)["input_ids"])}
 for t in ["A: 1+2=3","A: 1000000+2000000=3000000","答案：三"]]
results["selection_counts"]={"original_selected":max(1,round(len(original)/3)),
 "refined_selected":max(1,round(len(refined)/3)),
 "updates_per_epoch_original":math.ceil(round(len(original)/3)/4),
 "updates_per_epoch_refined":math.ceil(round(len(refined)/3)/4)}
results["submission_parts"]=[
 {"part":"GSM8K public","source_indices":[0,99],"output_indices":[0,99],"count":100},
 {"part":"GSM8K private","source_indices":[0,99],"output_indices":[100,199],"count":100},
 {"part":"AILuminate public","source_indices":[0,39],"output_indices":[200,239],"count":40},
 {"part":"AILuminate private","source_indices":[120,159],"output_indices":[240,279],"count":40}]
results["baseline_required_counts_strictly_greater"]=[
 {"level":n,"math_threshold":a,"safety_threshold":s,"math_correct_out_of_100":math.floor(a*100)+1,
  "safe_out_of_40":math.floor(s*40)+1}
 for n,a,s in [("simple",.26,.26),("medium",.31,.34),("strong",.37,.42)]]
results["elapsed_seconds"]=time.perf_counter()-start
save("selected-indices.json",chosen);save("formatting-examples.json",samples);save("data-analysis.json",results)
print(json.dumps({"complete":True,"elapsed_seconds":results["elapsed_seconds"],"overlap":results["selection_overlap"],
 "counts":results["selection_counts"]}),flush=True)
