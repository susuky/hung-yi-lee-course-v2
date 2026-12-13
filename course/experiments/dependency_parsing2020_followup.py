"""Run the lesson's 300-update follow-up with the same data and model."""
from pathlib import Path
import importlib.util,json
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("dependency_followup_lab",Path(__file__).with_name("dependency_parsing2020.py"))
lab=importlib.util.module_from_spec(spec);spec.loader.exec_module(lab)
OUT=ROOT/"experiments/output/dependency-parsing-2020-300"
OUT.mkdir(parents=True,exist_ok=True)
lab.OUT=OUT;lab.mech.OUT=OUT
lab.CONFIG["checkpoint_policy"]="fixed 300 updates; dev monitored every 100; test first evaluated after training"
result=lab.run(steps=300)
result["mechanism_file"]="experiments/output/dependency-parsing-2020-300/mechanisms.json"
lab.write_json(OUT/"results.json",result)
original=json.loads((ROOT/"experiments/output/dependency-parsing-2020/results.json").read_text(encoding="utf-8"))
cases=json.loads((OUT/"cases.json").read_text(encoding="utf-8"))
comparison=[]
for steps,res in [(600,original),(300,result)]:
 for split in ["dev","test"]:
  e=res["evaluation"]["final"][split]
  comparison.append({"updates":steps,"split":split,
    "greedy_uas":e["greedy"]["without_punct"]["uas"],
    "greedy_las":e["greedy"]["without_punct"]["las"],
    "single_root_uas":e["single_root"]["without_punct"]["uas"],
    "single_root_las":e["single_root"]["without_punct"]["las"],
    "greedy_cycles":e["greedy"]["cyclic_sentences"],
    "greedy_valid_single_root":e["greedy"]["valid_single_root_trees"],
    "single_root_valid":e["single_root"]["valid_single_root_trees"],
    "greedy_head_correct":e["greedy"]["without_punct"]["head_correct"],
    "single_root_head_correct":e["single_root"]["without_punct"]["head_correct"],
    "words":e["greedy"]["without_punct"]["words"]})
summary={"updates":300,"same_data_and_architecture":True,
 "output_directory":OUT.relative_to(ROOT).as_posix(),
 "comparison":comparison,"new_case_indices":result["case_indices"],
 "cases":[{"kind":kind,"index":c["test_index"],"text":c["data"]["text"],
 "head_correct_gain":c["head_correct_gain"]} for kind,c in cases["cases"].items()]}
lab.write_json(OUT/"followup-comparison.json",summary)
print("FOLLOWUP_COMPLETE",json.dumps(summary,ensure_ascii=False),flush=True)
