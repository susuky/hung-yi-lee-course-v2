"""可重跑的課堂算例；合成機率只用來拆解公式，不是模型實測。"""
import json, math
from pathlib import Path

def transform_integer(x):
    return x / 4 if x % 2 == 0 else 4 * x + 2

def word_subset_sum_original(w, l):
    s = []
    trace = []
    for i in range(len(w)):
        before = list(s)
        decision = len(s) + 1 < l
        if decision:
            s.append(w[i])
        trace.append({"i": i, "candidate": w[i], "before": before,
                      "guard": decision, "after": list(s)})
    return s, trace

def sigmoid(d):
    return 1 / (1 + math.exp(-d))

def pair_loss(d):
    return math.log1p(math.exp(-d))

def soft_loss(d, q):
    # Stable at the moderate worked-example gaps below.
    return q * math.log1p(math.exp(-d)) + (1-q) * math.log1p(math.exp(d))

def preference_example(d):
    s = sigmoid(d)
    return {"gap": d, "probability_good": s, "hard_pair_loss": pair_loss(d),
            "hard_pair_derivative": s - 1}

def soft_target(q):
    optimum = math.log(q / (1-q))
    return {"q":q,"optimal_gap":optimum,"probability_at_optimum":sigmoid(optimum),
            "loss_at_optimum":soft_loss(optimum,q),
            "derivative_at_optimum":sigmoid(optimum)-q}

p_teacher = [.6, .3, .1]
p_student = [.4, .4, .2]
entropy = -sum(p*math.log(p) for p in p_teacher)
cross_entropy = -sum(p*math.log(q) for p,q in zip(p_teacher,p_student))
kl = sum(p*math.log(p/q) for p,q in zip(p_teacher,p_student))
subset, trace = word_subset_sum_original(["ant","bee","cat"], 2)
candidate_probabilities = [
    {"answer":"A","p_given_question":.06,"p_unconditional":.003},
    {"answer":"B","p_given_question":.10,"p_unconditional":.02}
]
for row in candidate_probabilities:
    row.update({"conditional_log_score":math.log(row["p_given_question"]),
                "empirical_mi":math.log(row["p_given_question"]/row["p_unconditional"])})
elo = []
for gap in [0,100,400]:
    d = math.log(10)*gap/400
    elo.append({"elo_A_minus_B":gap,"logistic_gap":d,
                "p_A_preferred":1/(1+10**(-gap/400))})
flan = [{"model":"8B","no_finetuning":6.4,"tasks_282":20.5,"tasks_1836":21.9},
        {"model":"62B","no_finetuning":28.4,"tasks_282":37.9,"tasks_1836":38.8},
        {"model":"540B","no_finetuning":49.1,"tasks_282":57.5,"tasks_1836":58.5}]
for row in flan:
    row["gain_0_to_1836_percentage_points"] = round(row["tasks_1836"]-row["no_finetuning"],1)
    row["gain_282_to_1836_percentage_points"] = round(row["tasks_1836"]-row["tasks_282"],1)
result = {
    "scope":"原課算例與明標的教學合成機率；自然對數單位 nats。",
    "integer_original":{"input":[5,8,9,3,7],"output":[transform_integer(x) for x in [5,8,9,3,7]]},
    "integer_boundary_supplement":{"input":[0,2,-2,-3],"output":[transform_integer(x) for x in [0,2,-2,-3]]},
    "hello":{"length":len("hello"),"vowels":sum(c in "aeiou" for c in "hello")},
    "self_instruct_original_bug":{"input":["ant","bee","cat"],"l":2,"output":subset,"trace":trace,
        "interpretation":"程式對正整數 l 最多取 l-1 項；題文若按取子集意圖解讀，仍另有集合限制衝突。"},
    "quality_rates":{"valid_instruction":.92,"valid_input":.79,"valid_output":.58,"all_valid":.54,
        "scope":"200個抽樣指令各抽1個instance，前三者為各自邊際有效率，最後為聯合有效率。"},
    "conditional_vs_empirical_mi_supplement":candidate_probabilities,
    "context_distillation_supplement":{"teacher":p_teacher,"student":p_student,
        "teacher_entropy":entropy,"cross_entropy":cross_entropy,"kl_teacher_student":kl,
        "cross_entropy_minus_entropy":cross_entropy-entropy,
        "perfect_student_kl":sum(p*math.log(p/p) for p in p_teacher)},
    "pair_preference_supplement":[preference_example(x) for x in [-2,0,2]],
    "soft_feedback_supplement":{"unclipped":soft_target(.8),"clip_04_06":soft_target(.6)},
    "elo_400_scale_supplement":elo,
    "elo_points_per_logistic_unit":400/math.log(10),
    "stackexchange_original_pmp":{"A_votes":16,"A_accepted":True,
        "A_transformed_score":round(math.log2(17))+1,"B_votes":3,
        "B_accepted":False,"B_transformed_score":round(math.log2(4)),
        "scope":"16/3沿用2023原投影片的歷史票數；採Askell附錄C.1公式。"},
    "flan_v1_table3":flan,
    "benchmark_normalization_supplement":[
        {"random_baseline":.5,"raw":s,"normalized":(s-.5)/(.5)} for s in [.45,.55]],
    "cai_source_counts":{
        "red_team_prompts":42496+140335,
        "all_four_revisions":4*(42496+140335),
        "helpfulness_responses":2*135296,
        "sl_examples_if_counting_each_revision_and_response":4*(42496+140335)+2*135296,
        "pm_human_helpfulness_pairs":135296,"pm_ai_harmlessness_pairs":182831}
}
if __name__ == "__main__":
    out=Path(__file__).with_name("results.json")
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))
