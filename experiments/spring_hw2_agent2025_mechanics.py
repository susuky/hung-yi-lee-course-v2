"""Run the official HW2 evaluation and search methods on short, explicit fixtures.
The evaluation replies are handwritten; no language model is loaded.
"""
from pathlib import Path
from dataclasses import dataclass,field
from types import SimpleNamespace
import ast,copy,json,traceback,random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

ROOT=Path(__file__).resolve().parents[1]
NB=ROOT/"sources/notebooks/spring-hw2-agent2025-official.ipynb"
OUT=ROOT/"experiments/output/spring-hw2-agent2025"
FIG=ROOT/"assets/figures/spring-hw2-agent2025"
OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(parents=True,exist_ok=True)
FONT=FontProperties(fname="C:/Windows/Fonts/msjh.ttc")
notebook=json.loads(NB.read_text(encoding="utf-8"))
regression=json.loads((OUT/"regression-results.json").read_text(encoding="utf-8"))
mse={r["id"]:r["validation_mse"] for r in regression["scores"]}
DATA=ROOT/regression["dataset"]
test=pd.read_csv(DATA/"test.csv")
error=None
try:
    test.drop(columns=["id","tested_positive_day3"])
except KeyError as exc:
    error={"type":type(exc).__name__,"message":str(exc),"traceback":traceback.format_exc()}

@dataclass(eq=False)
class FixtureNode:
    name:str
    code:str
    parent:object=None
    children:list=field(default_factory=list)
    metric:float|None=None
    is_buggy:bool|None=None
    analysis:str|None=None
    _term_out:list=field(default_factory=list)
    exc_type:str|None=None
    debug_depth:int=0
    @property
    def term_out(self):return "".join(self._term_out)
    @property
    def is_leaf(self):return not self.children

captured=[]
reply_queue=[]
def response_stub(model,_messages):
    captured.append(copy.deepcopy(_messages))
    return json.dumps(reply_queue.pop(0),ensure_ascii=False)

namespace={"__name__":__name__,"dataclass":dataclass,"field":field,"Node":FixtureNode,
           "generate_response":response_stub,"myModel":None,"random":random}
def compile_item(cell_index,name,method=None,remove_bases=False):
    tree=ast.parse("".join(notebook["cells"][cell_index]["source"]))
    node=next(n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name==name)
    if method:node=next(n for n in node.body if isinstance(n,ast.FunctionDef) and n.name==method)
    node=copy.deepcopy(node)
    if remove_bases:node.bases=[]
    module=ast.Module(body=[ast.ImportFrom(module="__future__",names=[ast.alias(name="annotations")],level=0),node],type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module,f"official-notebook-cell-{cell_index}","exec"),namespace)
    return namespace[node.name]

FixtureNode.absorb_exec_result=compile_item(13,"Node","absorb_exec_result")
namespace["wrap_code"]=compile_item(19,"wrap_code")
Journal=compile_item(15,"Journal",remove_bases=True)
Agent=compile_item(17,"Agent")
cfg=SimpleNamespace(task_goal="Predict tested_positive_day3 and report validation MSE.",
                    agent=SimpleNamespace(search=SimpleNamespace(num_drafts=3,debug_prob=.5)))

cases=[
 {"name":"A：測試檔刪除目標欄","code":"test.drop(columns=['id', 'tested_positive_day3'])",
  "error":error["type"],"output":error["traceback"],"metric":None},
 {"name":"B：沿用第 2 天","code":"prediction = validation['tested_positive_day2']",
  "error":None,"output":json.dumps({"validation_mse":mse["day2_copy"]})+"\n","metric":mse["day2_copy"]},
 {"name":"C：全部 87 欄線性回歸","code":"prediction = fitted_linear_model.predict(validation_features)",
  "error":None,"output":json.dumps({"validation_mse":mse["ols_all"]})+"\n","metric":mse["ols_all"]}
]
journal=Journal()
agent=Agent(cfg,journal)
original_rows=[]
for case in cases:
    n=FixtureNode(name=case["name"],code=case["code"])
    execution=SimpleNamespace(term_out=[case["output"]],exec_time=0.0,exc_type=case["error"],exc_info=None,exc_stack=None)
    reply_queue.append({"summary":"handwritten fixture","is_buggy":case["error"] is not None,"metric":case["metric"]})
    agent.parse_exec_result(n,execution)
    journal.append(n)
    original_rows.append({"name":n.name,"exc_type":n.exc_type,"is_buggy":n.is_buggy,"metric":n.metric,"analysis":n.analysis})
original_best=journal.get_best_node()
original_best_all=journal.get_best_node(only_good=False)

# A small evaluation adapter for these exact execution-result fixtures.
# Failed execution has no validation metric; successful code prints a JSON metric.
fixed_journal=Journal()
fixed_rows=[]
for case in cases:
    n=FixtureNode(name=case["name"],code=case["code"])
    execution=SimpleNamespace(term_out=[case["output"]],exec_time=0.0,exc_type=case["error"],exc_info=None,exc_stack=None)
    n.absorb_exec_result(execution)
    n.is_buggy=n.exc_type is not None
    n.metric=None if n.is_buggy else json.loads(n.term_out)["validation_mse"]
    fixed_journal.append(n)
    fixed_rows.append({"name":n.name,"exc_type":n.exc_type,"is_buggy":n.is_buggy,"metric":n.metric})
fixed_best=fixed_journal.get_best_node()
save_run=compile_item(9,"save_run")
fixed_original_save_error=None
try:
    save_run(cfg,fixed_journal)
except TypeError as exc:
    fixed_original_save_error={"type":type(exc).__name__,"message":str(exc)}
empty_good=Journal(nodes=[fixed_journal.nodes[0]]).get_best_node(only_good=True)

class ChoiceFixture:
    def __init__(self,value):self.value=value
    def random(self):return self.value
    def choice(self,items):return items[0]
def policy_case(name,nodes,num_drafts,draw):
    j=Journal(nodes=nodes)
    local_cfg=SimpleNamespace(agent=SimpleNamespace(search=SimpleNamespace(num_drafts=num_drafts,debug_prob=.5)))
    namespace["random"]=ChoiceFixture(draw)
    chosen=Agent(local_cfg,j).search_policy()
    action="draft" if chosen is None else ("debug" if chosen.is_buggy else "improve")
    return {"case":name,"draft_count":len(j.draft_nodes),"draft_quota":num_drafts,"random_draw":draw,
            "action":action,"selected":None if chosen is None else chosen.name}
good=FixtureNode(name="good",code="",metric=.86,is_buggy=False)
bad=FixtureNode(name="bad leaf",code="",metric=None,is_buggy=True,debug_depth=99)
nonleaf=FixtureNode(name="bad non-leaf",code="",metric=None,is_buggy=True,children=["existing child"])
policies=[
 policy_case("draft quota not met",[good],3,.1),
 policy_case("debug branch and buggy leaf",[good,bad],2,.2),
 policy_case("improve branch",[good,bad],2,.8),
 policy_case("no good node, debug branch skipped",[bad],1,.8),
 policy_case("only buggy non-leaf plus a good node",[good,nonleaf],2,.2),
 policy_case("debug_depth=99 is not checked by this function",[bad],1,.2)
]
namespace["random"]=random
logits=np.array([2.,1.,0.])
temperature=[]
for t in [.5,1.,2.]:
    scaled=logits/t
    probs=np.exp(scaled-scaled.max());probs/=probs.sum()
    temperature.append({"temperature":t,"logits":logits.tolist(),"probabilities":probs.tolist()})
result={
 "scope":"Official Notebook methods on explicit fixtures; generated evaluation replies are handwritten.",
 "notebook":str(NB.relative_to(ROOT)).replace("\\","/"),
 "source_methods":{"Node.absorb_exec_result":13,"Journal":15,"Agent.parse_exec_result":17,
                   "Agent.search_policy":17,"save_run":9,"wrap_code":19},
 "execution_adaptations":["Journal DataClassJsonMixin base removed; dataclass and all Journal methods kept.",
                         "FixtureNode provides the fields used by the selected methods and the original absorb_exec_result.",
                         "generate_response replaced by a recorder returning handwritten evaluation replies.",
                         "Short terminal text is used; no truncation changes these fixtures."],
 "actual_dataframe_error":error,"original_rows":original_rows,
 "original_best_only_good":original_best.name,"original_best_all_nodes":original_best_all.name,
 "fixed_rows":fixed_rows,"fixed_best_only_good":fixed_best.name,
 "original_save_run_after_metric_fix_error":fixed_original_save_error,
 "only_buggy_nodes_best_only_good":empty_good,
 "context_budget_example":{"n_ctx":8192,"formatted_prompt_tokens":6000,"requested_max_tokens":4096,"effective_max_new_tokens":min(4096,8192-6000)},
 "captured_evaluation_prompt_excerpt":captured[0][1]["content"][:250],
 "string_join_example":{"source":"MSE","space_joined":" ".join("MSE")},
 "policy_cases":policies,"temperature":temperature,
 "versions":{"pandas":pd.__version__,"numpy":np.__version__,"matplotlib":matplotlib.__version__}
}
(OUT/"mechanics-results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
fig,ax=plt.subplots(figsize=(13,6.3),dpi=160)
ax.axis("off")
cols=["執行結果","原模板記錄","把執行結果寫回節點"]
table_rows=[]
for case,old,new in zip(cases,original_rows,fixed_rows):
    actual="KeyError\n目標欄不在 test.csv" if case["error"] else f"驗證 MSE\n{case['metric']:.6f}"
    old_text=f"is_buggy = {old['is_buggy']}\nmetric = {old['metric']}"
    new_text=f"is_buggy = {new['is_buggy']}\nmetric = "+("None" if new["metric"] is None else f"{new['metric']:.6f}")
    table_rows.append([case["name"]+"\n"+actual,old_text,new_text])
tab=ax.table(cellText=table_rows,colLabels=cols,cellLoc="center",bbox=[0,.16,1,.72],colWidths=[.36,.30,.34])
tab.auto_set_font_size(False);tab.set_fontsize(13)
for (r,c),cell in tab.get_celld().items():
    cell.set_edgecolor("#ffffff");cell.set_linewidth(3)
    cell.set_text_props(fontproperties=FONT,fontsize=13)
    cell.set_facecolor("#dce8ee" if r==0 else ("#f6e9e6" if r==1 and c==1 else "#edf2f1"))
    if r>0 and c==2 and cases[r-1]["name"]==fixed_best.name:cell.set_facecolor("#c9e1ce")
ax.set_title("分數全留在 0，min() 會先拿到第一個節點",fontproperties=FONT,fontsize=20,pad=16)
ax.text(.5,.04,f"原模板選 {original_best.name.split('：')[0]}；回填後只比較成功節點，選 {fixed_best.name.split('：')[0]}。",ha="center",fontproperties=FONT,fontsize=16,transform=ax.transAxes)
fig.subplots_adjust(left=.025,right=.975,top=.88,bottom=.06)
fig.savefig(FIG/"evaluation-placeholder.png");plt.close(fig)
print(json.dumps({"actual_error":error["type"],"original_rows":original_rows,"original_best":original_best.name,
                  "fixed_best":fixed_best.name,"policy_cases":policies,"temperature":temperature},ensure_ascii=False,indent=2))
