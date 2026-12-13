import itertools
import json
from pathlib import Path

def original_branch(hellknight, demon):
    actions = []
    if hellknight:
        actions.append("attack")
    if not demon:
        actions.append("moveRight")
    else:
        actions.append("attack")
    return actions

def synthesized_branch(hellknight, demon):
    actions = []
    if hellknight:
        actions.append("attack")
    if demon:
        actions.append("attack")
    else:
        actions.append("moveRight")
    return actions

truth_table = [
    {"hellknight": h, "demon": d,
     "original": original_branch(h, d),
     "synthesized": synthesized_branch(h, d)}
    for h, d in itertools.product([False, True], repeat=2)
]
assert all(row["original"] == row["synthesized"] for row in truth_table)
# A small teaching example: only the branch after reaching an obstacle is modeled.
branch_examples = []
for marker_present in [False, True]:
    correct = ["turnLeft", "move"] if marker_present else ["turnRight"]
    omitted_branch = ["turnRight"]
    branch_examples.append({"marker_present": marker_present, "correct": correct,
                            "omitted_branch": omitted_branch,
                            "same": correct == omitted_branch})
# Original-paper aliasing example, expanded into primitive action traces.
repeat_four = ["turnLeft"] * 3 * 4
repeat_twelve = ["turnLeft"] * 12
assert repeat_four == repeat_twelve
# A declared toy relation function g(a,b)=a+2b, not a trained network.
def pool(values):
    pairs = [{"a":a,"b":b,"g":a+2*b} for a in values for b in values]
    return {"pairs":pairs,"mean":sum(p["g"] for p in pairs)/len(pairs)}
p = pool([1,3])
permuted = pool([3,1])
assert p["mean"] == permuted["mean"] == 6
assessment_matches = [True] * 9 + [False]
results = {
    "origin":"Source figure 6 predicates; toy symbolic cases hold booleans fixed during the short trace.",
    "figure6_truth_table":truth_table,
    "missing_branch_toy":branch_examples,
    "aliasing_actions":repeat_four,
    "relation_pooling_toy":{"function":"g(a,b)=a+2b","forward":p,"reversed":permuted},
    "all_vs_average_toy":{"per_demo":sum(assessment_matches)/10,
                          "per_program_all":int(all(assessment_matches))},
    "table2_improvement_percentage_points":[round(a-b,1) for a,b in zip([60.6,63.1,68.6],[58.5,60.1,64.1])]
}
Path(__file__).with_name("results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(results,ensure_ascii=False,indent=2))
