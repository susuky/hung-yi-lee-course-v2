# %%
from pathlib import Path
from itertools import product
import json
import numpy as np
from scipy.optimize import minimize, LinearConstraint
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
OUT = ROOT / "experiments/output/structured-svm-2016"
FIG = ROOT / "assets/experiments/structured-svm-2016"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
results = {}
np.set_printoptions(precision=6, suppress=True)

# %%
def box_iou(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0., right-left) * max(0., bottom-top)
    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])
    return intersection / (area_a + area_b - intersection)

boxes = np.array([[0.,0.,4.,4.], [0.,0.,5.,4.], [6.,0.,10.,4.]])
gold = 0
names = ["A: gold", "B: close", "C: far"]
delta = np.array([1-box_iou(boxes[gold], b) for b in boxes])
results["box_loss"] = {"boxes": boxes.tolist(), "iou": (1-delta).tolist(), "delta": delta.tolist()}
print("IoU =", 1-delta)
print("Delta =", delta)

# %%
phi = np.array([[3.,0.], [2.8,.2], [2.4,1.6]])
w = np.array([1.,0.])
scores = phi @ w
predicted = int(np.argmax(scores))
worst = int(np.argmax(scores + delta))
hinge = float(np.max(scores + delta) - scores[gold])
gradient_loss = phi[worst] - phi[gold]
results["candidate_scores"] = {"phi": phi.tolist(), "w": w.tolist(),
    "scores": scores.tolist(), "augmented_scores": (scores+delta).tolist(),
    "prediction": predicted, "loss_augmented": worst, "hinge": hinge,
    "loss_subgradient": gradient_loss.tolist()}
for name, score, error, augmented in zip(names, scores, delta, scores+delta):
    print(f"{name:10s}: score={score:.4f}, Delta={error:.4f}, augmented={augmented:.4f}")
print("一般預測：", names[predicted])
print("訓練挑出的候選：", names[worst], "hinge =", hinge)

# %%
C = 1.
learning_rate = .1
gradient = w + C * gradient_loss
new_w = w - learning_rate * gradient
new_scores = phi @ new_w
new_hinge = float(np.max(new_scores + delta) - new_scores[gold])
old_objective = float(.5 * (w @ w) + C * hinge)
new_objective = float(.5 * (new_w @ new_w) + C * new_hinge)
results["one_step"] = {"C":C, "learning_rate":learning_rate,
    "gradient":gradient.tolist(),"new_w":new_w.tolist(),
    "new_scores":new_scores.tolist(),"new_hinge":new_hinge,
    "old_objective":old_objective,"new_objective":new_objective}
print("完整梯度 =", gradient)
print("更新後 w =", new_w)
print("hinge：", hinge, "→", new_hinge)
print("J：", old_objective, "→", new_objective)

# %%
comparison_scores = np.array([0.,1.,.1])
comparison_delta = np.array([0.,.2,1.])
margin_terms = comparison_delta + comparison_scores - comparison_scores[0]
slack_terms = comparison_delta * (1 + comparison_scores - comparison_scores[0])
results["rescaling"] = {"scores":comparison_scores.tolist(),
    "delta":comparison_delta.tolist(),"margin_terms":margin_terms.tolist(),
    "slack_terms":slack_terms.tolist(),
    "margin_worst":int(np.argmax(margin_terms)),
    "slack_worst":int(np.argmax(slack_terms))}
print("Margin terms =", margin_terms, "挑候選", int(np.argmax(margin_terms)))
print("Slack terms  =", slack_terms, "挑候選", int(np.argmax(slack_terms)))

# %%
zero_scores = np.zeros((2,2))
gold_indices = np.array([0,1])
zero_predictions = np.argmax(zero_scores, axis=1)
unaugmented = np.max(zero_scores,axis=1) - zero_scores[np.arange(2),gold_indices]
zero_accuracy = float(np.mean(zero_predictions == gold_indices))
violations = np.array([.2,.7])
results["zero_and_slack"] = {"predictions":zero_predictions.tolist(),
    "unaugmented_loss":unaugmented.tolist(),"accuracy":zero_accuracy,
    "shared_slack":float(np.max(violations)),
    "separate_slack_sum":float(np.sum(violations))}
print("未加 margin 的 loss =", unaugmented, "正確率 =", zero_accuracy)
print("一筆資料的共用 slack =", np.max(violations))
print("逐個候選分開後相加 =", np.sum(violations))

# %%
def prepare_example(features, gold_index, errors):
    return {"phi":np.asarray(features,dtype=float), "gold":int(gold_index),
            "delta":np.asarray(errors,dtype=float)}

def loss_augmented(example, weight):
    scores = example["phi"] @ weight
    augmented = scores + example["delta"]
    index = int(np.argmax(augmented))
    hinge_value = float(augmented[index] - scores[example["gold"]])
    return index, hinge_value, scores

def solve_working_qp(examples, working, C):
    n = len(examples)
    dim = examples[0]["phi"].shape[1]
    rows, lower = [], []
    for i, (example, candidates) in enumerate(zip(examples,working)):
        for candidate in sorted(candidates):
            row = np.zeros(dim+n)
            row[:dim] = example["phi"][example["gold"]] - example["phi"][candidate]
            row[dim+i] = 1.
            rows.append(row)
            lower.append(example["delta"][candidate])
    def objective(z):
        return .5 * (z[:dim] @ z[:dim]) + C/n * np.sum(z[dim:])
    def gradient(z):
        return np.r_[z[:dim], np.full(n,C/n)]
    constraints = []
    if rows:
        constraints.append(LinearConstraint(np.asarray(rows),np.asarray(lower),np.inf))
    solved = minimize(objective,np.zeros(dim+n),jac=gradient,
                      bounds=[(None,None)]*dim+[(0.,None)]*n,
                      constraints=constraints,method="SLSQP",
                      options={"ftol":1e-11,"maxiter":500})
    if not solved.success:
        raise RuntimeError(solved.message)
    return solved.x[:dim], solved.x[dim:], float(solved.fun)

def cutting_plane(examples, C=1., tolerance=1e-7):
    working = [set() for _ in examples]
    trace = []
    for iteration in range(1+sum(len(e["phi"]) for e in examples)):
        weight, slack, restricted = solve_working_qp(examples,working,C)
        proposed, violation, true_hinges = [], [], []
        for i, example in enumerate(examples):
            candidate, hinge_value, _ = loss_augmented(example,weight)
            proposed.append(candidate)
            true_hinges.append(hinge_value)
            violation.append(hinge_value-slack[i])
        trace.append({"iteration":iteration,"w":weight.tolist(),"slack":slack.tolist(),
            "working_sets":[sorted(s) for s in working],"most_violated":proposed,
            "violations":violation,"restricted_objective":restricted,
            "full_objective":float(.5*(weight@weight)+C*np.mean(true_hinges))})
        if max(violation) <= tolerance:
            return weight, slack, trace
        for i, candidate in enumerate(proposed):
            if violation[i] > tolerance:
                working[i].add(candidate)
    raise RuntimeError("此例未在有限候選輪數內結束")

# %%
one_dimensional = prepare_example([[0.],[-1.],[-2.]],0,[0.,.8,1.])
cp_w, cp_slack, cp_trace = cutting_plane([one_dimensional],C=1.)
full_w, full_slack, full_value = solve_working_qp([one_dimensional],[{1,2}],C=1.)
results["cutting_plane_1d"] = {"trace":cp_trace, "full_qp_w":full_w.tolist(),
    "full_qp_slack":full_slack.tolist(),"full_qp_objective":full_value}
for row in cp_trace:
    print(f"輪 {row['iteration']}: A={row['working_sets'][0]}, "
          f"w={row['w'][0]:.6f}, xi={row['slack'][0]:.6f}, "
          f"最大違反={max(row['violations']):.6f}, "
          f"小QP={row['restricted_objective']:.6f}, 完整J={row['full_objective']:.6f}")
print("一次放進全部限制：", full_w, full_slack, full_value)

# %%
c_sweep=[]
for C_value in [.05,.2,1.]:
    weight, slack, trace = cutting_plane([one_dimensional],C=C_value)
    row={"C":C_value,"w":float(weight[0]),"slack":float(slack[0]),
         "objective":trace[-1]["full_objective"],"rounds":len(trace)}
    c_sweep.append(row)
    print(row)
epsilon = .31
eps_w, eps_slack, eps_trace = cutting_plane([one_dimensional],C=1.,tolerance=epsilon)
results["C_sweep"]=c_sweep
results["epsilon_stop"]={"epsilon":epsilon,"trace":eps_trace,
    "lower_bound":eps_trace[-1]["restricted_objective"],
    "full_value":eps_trace[-1]["full_objective"],
    "exact_optimum":full_value,"gap_bound":epsilon}
print("epsilon =",epsilon,"停在",eps_w,"最大違反 =",max(eps_trace[-1]["violations"]))

# %%
sequences = np.array(list(product([-1,1],repeat=3)))
teacher = np.array([1.,.8])
train_x = np.array([[2.,-.4,1.7],[-2.,.3,-1.8],[2.,-2.,2.],
                    [-2.,2.,-2.],[1.5,1.2,-1.5],[-1.4,-1.1,1.6]])
dev_x = np.array([[1.,-.4,1.],[1.,-1.,1.],[-.8,.2,-1.1],[1.,.4,-1.5]])
test_x = np.array([[1.8,-.6,1.2],[1.2,-1.6,1.1],[-1.1,.3,-1.3],[-1.2,-.5,1.4]])

def sequence_features(x):
    return np.column_stack([sequences @ x,np.sum(sequences[:,1:]==sequences[:,:-1],axis=1)])

def sequence_example(x):
    features = sequence_features(x)
    gold_index = int(np.argmax(features @ teacher))
    errors = np.sum(sequences != sequences[gold_index],axis=1).astype(float)
    return prepare_example(features,gold_index,errors)

train_examples = [sequence_example(x) for x in train_x]
dev_examples = [sequence_example(x) for x in dev_x]
test_examples = [sequence_example(x) for x in test_x]

def metrics(examples, weight):
    golds=np.array([e["gold"] for e in examples])
    predictions=np.array([np.argmax(e["phi"]@weight) for e in examples])
    hinges=np.array([loss_augmented(e,weight)[1] for e in examples])
    token_accuracy=float(np.mean(sequences[predictions]==sequences[golds]))
    return {"sequence_accuracy":float(np.mean(predictions==golds)),
            "token_accuracy":token_accuracy,"mean_hinge":float(np.mean(hinges)),
            "predictions":sequences[predictions].tolist(),"gold":sequences[golds].tolist()}

models=[]
for C_value in [.1,1.,10.]:
    weight, slack, trace=cutting_plane(train_examples,C=C_value)
    entry={"C":C_value,"w":weight.tolist(),"slack":slack.tolist(),"trace":trace,
           "train":metrics(train_examples,weight),"dev":metrics(dev_examples,weight)}
    models.append(entry)
    print("C =",C_value,"w =",weight,"dev sequence =",entry["dev"]["sequence_accuracy"])
selected=max(models,key=lambda m:(m["dev"]["sequence_accuracy"],-m["C"]))
selected_w=np.array(selected["w"])
results["sequence_training"]={"teacher":teacher.tolist(),"train_x":train_x.tolist(),
    "dev_x":dev_x.tolist(),"test_x":test_x.tolist(),"models":models,
    "selection_rule":"驗證整串正確率最高；同分選較小C。選定後保留原六筆訓練模型。",
    "selected_C":selected["C"],"test":metrics(test_examples,selected_w)}
print("選定 C =",selected["C"],"test =",results["sequence_training"]["test"])

# %%
def viterbi(x, weight, gold_sequence=None):
    labels=np.array([-1,1])
    unary=np.asarray(x)[:,None]*labels[None,:]*weight[0]
    if gold_sequence is not None:
        unary=unary+(labels[None,:]!=np.asarray(gold_sequence)[:,None])
    transition=weight[1]*(labels[:,None]==labels[None,:])
    score=unary[0].copy()
    back=[]
    for t in range(1,len(x)):
        candidate=score[:,None]+transition
        pointer=np.argmax(candidate,axis=0)
        score=unary[t]+candidate[pointer,np.arange(2)]
        back.append(pointer)
    current=int(np.argmax(score))
    best=float(score[current])
    path=[current]
    for pointer in reversed(back):
        current=int(pointer[current]);path.append(current)
    return labels[np.array(path[::-1])],best

probe_x=np.array([1.,-.4,1.])
probe=sequence_example(probe_x)
probe_gold=sequences[probe["gold"]]
probe_scores=probe["phi"]@selected_w
probe_aug=probe_scores+probe["delta"]
plain_path,plain_value=viterbi(probe_x,selected_w)
aug_path,aug_value=viterbi(probe_x,selected_w,probe_gold)
results["viterbi"]={"x":probe_x.tolist(),"w":selected_w.tolist(),"gold":probe_gold.tolist(),
    "sequences":sequences.tolist(),"scores":probe_scores.tolist(),"augmented_scores":probe_aug.tolist(),
    "plain_path":plain_path.tolist(),"plain_value":plain_value,
    "augmented_path":aug_path.tolist(),"augmented_value":aug_value,
    "enumerated_plain_max":float(np.max(probe_scores)),
    "enumerated_augmented_max":float(np.max(probe_aug))}
print("路徑 / score / score+Hamming")
for path,score,aug in zip(sequences,probe_scores,probe_aug):
    print(path,f"{score:.6f}",f"{aug:.6f}")
print("Viterbi 一般：",plain_path,plain_value)
print("Viterbi 加 loss：",aug_path,aug_value)

# %%
x_class=np.array([2.,-1.])
class_weights=np.array([[1.,0.],[0.,1.],[-1.,-1.]])
block_features=np.array([np.kron(np.eye(3)[k],x_class) for k in range(3)])
class_scores=block_features@class_weights.reshape(-1)
u=np.array([2.,-1.])
minimum_two_weight_regularizer=.5*(np.sum((u/2)**2)+np.sum((-u/2)**2))
results["multiclass_binary"]={"x":x_class.tolist(),"weights":class_weights.tolist(),
    "block_features":block_features.tolist(),"scores":class_scores.tolist(),
    "u":u.tolist(),"two_weight_regularizer":minimum_two_weight_regularizer,
    "u_norm_squared_over_four":float((u@u)/4)}
print("block feature分數 =",class_scores)
print("兩組權重最小正則項 =",minimum_two_weight_regularizer,"= ||u||²/4")

# %%
theta=np.array([.8,.7])
candidate_z=np.array([.2,1.,-.6])
nonlinear_gold=1
nonlinear_delta=np.array([1.,0.,1.])
def nonlinear_scores(parameters):
    return parameters[0]*np.tanh(parameters[1]*candidate_z)
def nonlinear_hinge(parameters):
    values=nonlinear_scores(parameters)
    return float(np.max(values+nonlinear_delta)-values[nonlinear_gold])
values=nonlinear_scores(theta)
active=int(np.argmax(values+nonlinear_delta))
def score_gradient(z):
    activation=np.tanh(theta[1]*z)
    return np.array([activation,theta[0]*z*(1-activation**2)])
analytic=score_gradient(candidate_z[active])-score_gradient(candidate_z[nonlinear_gold])
step=1e-6
numerical=np.array([(nonlinear_hinge(theta+step*np.eye(2)[j])-nonlinear_hinge(theta-step*np.eye(2)[j]))/(2*step) for j in range(2)])
updated_theta=theta-.1*analytic
results["nonlinear"]={"theta":theta.tolist(),"z":candidate_z.tolist(),"scores":values.tolist(),
    "active":active,"hinge":nonlinear_hinge(theta),"analytic_gradient":analytic.tolist(),
    "finite_difference":numerical.tolist(),"updated_theta":updated_theta.tolist(),
    "updated_hinge":nonlinear_hinge(updated_theta)}
print("目前候選 =",active,"hinge =",nonlinear_hinge(theta))
print("解析梯度 =",analytic,"中央差分 =",numerical)
print("更新後 theta =",updated_theta,"hinge =",nonlinear_hinge(updated_theta))

# %%
plt.rcParams.update({"font.size":12,"axes.spines.top":False,"axes.spines.right":False})
fig,axes=plt.subplots(1,3,figsize=(12,4),layout="constrained")
for i,ax in enumerate(axes):
    for box,color,style,label in [(boxes[0],"#3459a7","-","Gold"),(boxes[i],"#db792f","--","Candidate")]:
        ax.add_patch(Rectangle(box[:2],box[2]-box[0],box[3]-box[1],
                               fill=False,edgecolor=color,linestyle=style,linewidth=2.5,label=label))
    ax.set(xlim=(-.5,10.5),ylim=(-.5,5),aspect="equal",title=f"{names[i]}\nIoU={1-delta[i]:.1f}, Delta={delta[i]:.1f}")
    ax.legend(fontsize=9)
fig.savefig(FIG/"candidate-boxes.png",dpi=160);plt.close(fig)

grid=np.linspace(-.05,1.25,600)
line_a=.8-grid
line_b=1-2*grid
hinge_curve=np.maximum.reduce([np.zeros_like(grid),line_a,line_b])
objective_curve=.5*grid**2+hinge_curve
fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
axes[0].plot(grid,line_a,label="A: 0.8-w",color="#3459a7")
axes[0].plot(grid,line_b,label="B: 1-2w",color="#db792f")
axes[0].plot(grid,hinge_curve,label="Full hinge",color="#222222",linewidth=2.5)
axes[0].axhline(0,color="#999999",linewidth=.7)
axes[0].set(xlabel="w",ylabel="Violation / slack",title="The largest violation sets xi")
axes[0].legend()
axes[1].plot(grid,objective_curve,color="#3459a7",label="Full J(w), C=1")
for row in cp_trace:
    weight=row["w"][0]
    axes[1].scatter(weight,row["full_objective"],color="#db792f",zorder=4)
    axes[1].annotate(f"round {row['iteration']}: w={weight:.2f}",
                     (weight,row["full_objective"]),xytext=(5,8),textcoords="offset points",fontsize=10)
axes[1].set(xlabel="w",ylabel="Objective",title="0 -> 0.5 -> 0.8")
axes[1].legend()
fig.savefig(FIG/"cutting-plane-objective.png",dpi=160);plt.close(fig)

results["figures"]=["assets/experiments/structured-svm-2016/candidate-boxes.png",
                    "assets/experiments/structured-svm-2016/cutting-plane-objective.png"]
(OUT/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print("結果：",OUT/"results.json")
print("圖片：",*results["figures"],sep="\n")
