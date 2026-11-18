"""Harness teaching examples: authored candidates, no LLM calls."""
import json, math, re
from datetime import datetime, timedelta, timezone
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/harness-feedback"
FIG = ROOT / "assets/diagrams/harness-feedback"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
CASES = [
    {"name":"plain","text":"Write to alice@example.org.","expected":["alice@example.org"]},
    {"name":"hyphen","text":"Write to team-lead@example.org.","expected":["team-lead@example.org"]},
    {"name":"underscore","text":"Write to data_team@example.org.","expected":["data_team@example.org"]},
    {"name":"mixed","text":"Write to a_b-c@example.org.","expected":["a_b-c@example.org"]},
    {"name":"dot","text":"Write to first.last@example.org.","expected":["first.last@example.org"]},
    {"name":"none","text":"No email address here.","expected":[]},
]
PATTERNS = {
    "v0":r"[A-Za-z0-9.]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    "v1":r"[A-Za-z0-9.-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    "v2":r"[A-Za-z0-9._-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
}
runs = []
for version, pattern in PATTERNS.items():
    rows = []
    for case in CASES:
        actual = re.findall(pattern,case["text"])
        rows.append({**case,"actual":actual,"passed":actual==case["expected"]})
    runs.append({"version":version,"pattern":pattern,"passed":sum(r["passed"] for r in rows),"total":len(rows),"cases":rows})
stamp = datetime.fromisoformat("2026-01-01T16:30:00+00:00")
local = stamp.astimezone(timezone(timedelta(hours=8)))
date_case = {"input":stamp.isoformat(),"utc_date":stamp.date().isoformat(),"local_datetime":local.isoformat(),"local_date":local.date().isoformat()}
# One token position, two possible outcomes; fixed teacher q.
p,q,rate = 0.2,0.8,0.5
def reverse_kl(prob,target):
    return prob*math.log(prob/target)+(1-prob)*math.log((1-prob)/(1-target))
z = math.log(p/(1-p))
gradient = p*(1-p)*math.log(p*(1-q)/(q*(1-p)))
z_next = z-rate*gradient
p_next = 1/(1+math.exp(-z_next))
kl_case = {"student_formal_before":p,"teacher_formal":q,"learning_rate":rate,
    "formal_log_ratio":math.log(q/p),"casual_log_ratio":math.log((1-q)/(1-p)),
    "logit_before":z,"reverse_kl_before":reverse_kl(p,q),"gradient_wrt_logit":gradient,
    "logit_after":z_next,"student_formal_after":p_next,"reverse_kl_after":reverse_kl(p_next,q)}
results = {"purpose":"Authored, deterministic teaching examples; no LLM calls.",
    "parser_scope":"Six listed examples; local part letters, digits, dot, underscore, hyphen.",
    "parser":runs,"local_date":date_case,"feedback_distillation":kl_case}
(OUT/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
workshop = OUT/"workshop"
workshop.mkdir(exist_ok=True)
for version,pattern in PATTERNS.items():
    source = "import re\n\n\ndef extract_emails(text):\n    return re.findall("+repr(pattern)+", text)\n"
    (workshop/("parser_"+version+".py")).write_text(source,encoding="utf-8")
(workshop/"cases.json").write_text(json.dumps(CASES,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
(workshop/"run_cases.py").write_text(
    "import importlib\nimport json\nimport sys\nfrom pathlib import Path\n\n"
    "parser=importlib.import_module(sys.argv[1] if len(sys.argv)>1 else 'parser_v0')\n"
    "cases=json.loads(Path(__file__).with_name('cases.json').read_text(encoding='utf-8'))\n"
    "passed=0\n"
    "for case in cases:\n"
    "    actual=parser.extract_emails(case['text'])\n"
    "    ok=actual==case['expected']\n"
    "    passed+=ok\n"
    "    print(json.dumps({'case':case['name'],'expected':case['expected'],'actual':actual,'passed':ok}))\n"
    "print(f'{passed}/{len(cases)} cases passed')\n"
    "sys.exit(0 if passed==len(cases) else 1)\n",encoding="utf-8")
plt.rcParams.update({"font.size":12,"axes.spines.top":False,"axes.spines.right":False})
fig,ax=plt.subplots(figsize=(9,4.8),constrained_layout=True)
bars=ax.bar(["v0: letters/digits/dot","v1: add hyphen","v2: add underscore"],
    [r["passed"] for r in runs],color=["#a7b5c6","#5096a2","#256d66"],width=.58)
ax.set_ylim(0,6.8)
ax.set_yticks(range(7))
ax.set_ylabel("Passed cases (out of 6)")
ax.set_title("Authored parser candidates, the same six cases")
for bar,run in zip(bars,runs):
    ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.12,f'{run["passed"]}/6',ha="center",fontweight="bold")
ax.grid(axis="y",alpha=.15)
ax.set_axisbelow(True)
fig.savefig(FIG/"parser-feedback.png",dpi=160)
plt.close(fig)
probs=[i/1000 for i in range(1,1000)]
fig,ax=plt.subplots(figsize=(9,5),constrained_layout=True)
ax.plot(probs,[reverse_kl(v,q) for v in probs],color="#256d66",lw=2.4)
ax.axvline(q,color="#8092aa",ls="--",label="Fixed teacher q = 0.8")
ax.scatter([p,p_next],[reverse_kl(p,q),reverse_kl(p_next,q)],c=["#c05a54","#326b9b"],s=70,zorder=4)
ax.annotate(f"Before: p = {p:.3f}",(p,reverse_kl(p,q)),xytext=(.04,1.3),
    arrowprops={"arrowstyle":"->","color":"#c05a54"},color="#a74742")
ax.annotate(f"After one step: p = {p_next:.3f}",(p_next,reverse_kl(p_next,q)),xytext=(.40,.95),
    arrowprops={"arrowstyle":"->","color":"#326b9b"},color="#326b9b")
ax.set(xlabel="Student probability of the formal token",ylabel="KL(student || teacher), nats",
    title="One exact reverse-KL gradient step in a two-outcome example",xlim=(0,1),ylim=(0,1.65))
ax.legend(loc="upper right")
ax.grid(alpha=.15)
fig.savefig(FIG/"feedback-distillation.png",dpi=160)
plt.close(fig)
print(json.dumps({"parser_passed":[r["passed"] for r in runs],"date":date_case,"distillation":kl_case,
    "output":str(OUT.relative_to(ROOT)),"figures":["parser-feedback.png","feedback-distillation.png"]},ensure_ascii=False))
