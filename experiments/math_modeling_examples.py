"""Reproducible examples for ml-problem / neural-network-modeling.
Lecture numbers are explicitly separated from newly constructed data.
Run: .qa/torch-env/Scripts/python.exe experiments/math_modeling_examples.py
"""
from pathlib import Path
import hashlib
import json
import math
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/math-modeling"
FIG = ROOT / "assets/diagrams/math-modeling"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)
np.set_printoptions(precision=12, suppress=True)
CHECKS = []
GROUPS = {}

def plain(x):
    if isinstance(x, torch.Tensor): return x.detach().cpu().tolist()
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, dict): return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [plain(v) for v in x]
    return x

def check(name, condition, detail=None):
    entry = {"name": name, "passed": bool(condition)}
    if detail is not None: entry["detail"] = plain(detail)
    CHECKS.append(entry)
    if not condition: raise AssertionError(name + ": " + str(detail))

def close(name, actual, expected, atol=1e-10, rtol=1e-10):
    a, e = np.asarray(plain(actual)), np.asarray(plain(expected))
    check(name, np.allclose(a, e, atol=atol, rtol=rtol),
          {"actual": a, "expected": e, "max_abs_error": float(np.max(np.abs(a-e)))})

def put(name, value): GROUPS[name] = plain(value)

def fd(fun, theta, eps=1e-6):
    theta = np.array(theta, dtype=float)
    result = np.zeros_like(theta)
    for i in range(theta.size):
        shift = np.zeros_like(theta); shift.flat[i] = eps
        result.flat[i] = (fun(theta+shift)-fun(theta-shift))/(2*eps)
    return result

def sigmoid(x): return 1/(1+np.exp(-np.asarray(x)))
def relu(x): return np.maximum(0, x)

# 1. The 4.8k / 4.9k / 7.5k numbers are expressly illustrative in the lecture.
x, y = np.array([4.8, 4.9]), np.array([4.9, 7.5])
pred = x + .5
error = pred-y
mae, mse = np.mean(abs(error)), np.mean(error**2)
close("source-demo predictions", pred, [5.3, 5.4])
close("source-demo MAE / MSE", [mae, mse], [1.25, 2.285])
close("unit conversion MAE", np.mean(abs(1000*error)), 1000*mae)
close("unit conversion MSE", np.mean((1000*error)**2), 1e6*mse)
put("lecture_loss_demo", {"provenance": "lecture illustrative values, not raw channel measurements",
    "unit": "thousand views", "x": x, "target": y, "prediction": pred,
    "signed_error": error, "mae": mae, "mse": mse})

# 2. The loss chooses a statistic, even for a model with one constant output.
targets = np.array([1., 2., 9.])
mean, median = targets.mean(), np.median(targets)
constant_rows = [{"prediction": c, "mae": np.mean(abs(c-targets)),
                  "mse": np.mean((c-targets)**2)} for c in [2., 4.]]
close("constant MSE optimum", 2*np.mean(mean-targets), 0)
close("constant risks at median / mean", [[r["mae"],r["mse"]] for r in constant_rows],
      [[8/3,50/3],[10/3,38/3]])
put("constant_loss_choice", {"targets": targets, "mean": mean, "median": median,
    "rows": constant_rows, "outlier_changed_targets": [1,2,90], "changed_mean": 31,
    "changed_median": 2})

# 3-5. Preserve and extend the original two-point update.
x, y = np.array([1.,2.]), np.array([3.,5.])
def linear_loss(theta):
    w,b=theta
    return np.mean((w*x+b-y)**2)
theta = np.array([1.,0.])
e=theta[0]*x+theta[1]-y
grad=np.array([2*np.mean(e*x),2*np.mean(e)])
tp=torch.tensor(theta, requires_grad=True)
tl=((tp[0]*torch.tensor(x)+tp[1]-torch.tensor(y))**2).mean()
tg=torch.autograd.grad(tl,tp)[0]
new=theta-.1*grad
close("two-point initial loss", linear_loss(theta),6.5)
close("two-point gradient manual / torch",grad,tg)
close("two-point gradient FD",grad,fd(linear_loss,theta),atol=2e-9)
close("two-point one update",new,[1.8,.5])
close("two-point new loss",linear_loss(new),.65)
trace=[]
trained=theta.copy()
for step in range(2001):
    if step in [0,1,10,100,500,2000]:
        trace.append({"step":step,"w":trained[0],"b":trained[1],"mse":linear_loss(trained)})
    if step<2000:
        err=trained[0]*x+trained[1]-y
        trained-=.1*np.array([2*np.mean(err*x),2*np.mean(err)])
close("two-point final parameters",trained,[2,1],atol=1e-10)
put("two_point_training", {"x":x,"target":y,"initial":theta,"gradient":grad,
    "new":new,"new_prediction":new[0]*x+new[1],"initial_loss":linear_loss(theta),
    "new_loss":linear_loss(new),"final":trained,"trace":trace})
shifted_fd=fd(lambda t:linear_loss(t)-100,theta)
close("constant-shift gradient",shifted_fd,grad,atol=2e-8)
put("constant_loss_shift",{"original_loss":linear_loss(theta),
    "shifted_loss":linear_loss(theta)-100,"gradient":grad,"shifted_gradient_fd":shifted_fd})
wnew=1.8
later_bgrad=2*np.mean(wnew*x-y)
sequential=np.array([wnew,-.1*later_bgrad])
close("recomputed bias gradient",later_bgrad,-2.6)
close("sequential different state",sequential,[1.8,.26])
close("sequential MSE",linear_loss(sequential),1.0916)
put("simultaneous_parameters",{"same_old_state_gradient":grad,"simultaneous":new,
    "simultaneous_loss":linear_loss(new),"recomputed_bias_gradient":later_bgrad,
    "sequential":sequential,"sequential_loss":linear_loss(sequential)})

# 6. Target time determines the split; all feature indices are strictly earlier.
series=np.array([10.,12.,11.,15.,14.,18.,17.,20.,16.,19.])
lag_rows=[]
for t in range(3,len(series)):
    idx=np.arange(t-1,t-4,-1)
    part="train" if t<=6 else "validation" if t<=8 else "test"
    lag_rows.append({"target_index":t,"feature_indices":idx,"x":series[idx],
                     "target":series[t],"split":part})
check("all lag times precede target",all(max(r["feature_indices"])<r["target_index"] for r in lag_rows))
close("first lag row",lag_rows[0]["x"],[11,12,10])
check("target-time partition sizes",[sum(r["split"]==s for r in lag_rows) for s in
      ["train","validation","test"]]==[4,2,1])
put("lag_rows",{"series":series,"lookback":3,"rows":lag_rows})

# 7-8. Reported lecture parameters/results, followed by a new arithmetic example.
weights=np.array([.79,-.31,.12,-.01,-.10,.30,.18])
features=np.array([6.,5.,4.,3.,2.,1.,7.])
forecast=.05+weights@features
altered=features.copy();altered[1]+=1
close("lecture weights arithmetic",forecast,5.05)
close("holding other lags fixed",.05+weights@altered,4.74)
put("seven_lag_arithmetic",{"weights":weights,"bias":.05,
    "new_teaching_features":features,"prediction":forecast,"lag2_plus_one":.05+weights@altered,
    "one_lag_prediction":.1+.97*features[0]})
put("reported_lecture_results",{
    "provenance":"reported lecture MAE in thousand views; not reproduced from raw channel data",
    "lookback":{"days":[1,7,28,56],"train":[.48,.38,.33,.32],"year2021":[.58,.49,.46,.46]},
    "width":{"hidden_width":[0,10,100,1000],"train":[.32,.32,.28,.27],"year2021":[.46,.45,.43,.43]},
    "depth":{"hidden_layers":[1,2,3,4],"train":[.28,.18,.14,.10],"year2021":[.43,.39,.38,.44]},
    "end_of_video":{"last_observed":"2/24","first_target":"2/25","first_forecast":5250,
                    "second_target":"2/26","second_forecast":3960,"future_targets_shown":False}
})

# 9. A first-day shock propagates when forecasts become the next inputs.
truth=np.array([10.,12.,10.6,9.48])
one_step=.8*truth[:-1]+1
recursive=[]; current=truth[0]
for _ in range(3):
    current=.8*current+1
    recursive.append(current)
recursive=np.array(recursive)
one_err=one_step-truth[1:];rec_err=recursive-truth[1:]
close("one-step forecast",one_step,[9,10.6,9.48])
close("recursive forecast",recursive,[9,8.2,7.56])
close("recursive propagation",rec_err[1:],.8*rec_err[:-1])
close("one-step / recursive MAE",[np.mean(abs(one_err)),np.mean(abs(rec_err))],[1,2.44])
put("recursive_forecast",{"model":{"w":.8,"b":1},"observed_initial":truth[0],
    "future_truth":truth[1:],"one_step_inputs":truth[:-1],
    "recursive_inputs":np.r_[truth[0],recursive[:-1]],"one_step":one_step,"recursive":recursive,
    "one_step_errors":one_err,"recursive_errors":rec_err,
    "one_step_mae":np.mean(abs(one_err)),"recursive_mae":np.mean(abs(rec_err))})

# 10. A small network already makes Cartesian grid search huge.
put("parameter_grid",{"d":2,"h":3,"parameters":13,"choices_each":20,
    "two_parameter_evaluations":20**2,"thirteen_parameter_evaluations":20**13,
    "years_at_one_million_per_second":20**13/1e6/(365.25*24*3600)})
check("grid dimension count",2*3+3+3+1==13)

# 11. Classification: logits -> probabilities, and the derivative of each loss.
z=torch.tensor([3.,1.,-3.],requires_grad=True)
p=torch.softmax(z,dim=0)
ce=torch.nn.functional.cross_entropy(z[None,:],torch.tensor([0]))
cegrad=torch.autograd.grad(ce,z)[0]
close("softmax stable shift",p,torch.softmax(z.detach()+1000,dim=0))
close("CE gradient",cegrad,p.detach()-torch.tensor([1.,0.,0.]))
wrong=torch.tensor([-20.,0.,0.],requires_grad=True)
wp=torch.softmax(wrong,dim=0)
onehot=torch.tensor([1.,0.,0.])
half_mse=.5*((wp-onehot)**2).sum()
msegrad=torch.autograd.grad(half_mse,wrong,retain_graph=True)[0]
wrongce=-torch.log(wp[0])
wrongcegrad=torch.autograd.grad(wrongce,wrong)[0]
pv=wp.detach().numpy();J=np.diag(pv)-np.outer(pv,pv)
close("probability MSE gradient",msegrad,J@(pv-np.array([1.,0.,0.])))
close("confident wrong CE gradient",wrongcegrad,pv-np.array([1.,0.,0.]))
check("confident wrong probability-MSE gradient tiny",float(torch.linalg.vector_norm(msegrad))<1e-8)
put("classification",{"logits":z,"probabilities":p,"ce":ce,"ce_gradient":cegrad,
    "correct_probability_losses":{"p_0.1":-math.log(.1),"p_0.8":-math.log(.8)},
    "wrong_logits":wrong,"wrong_probabilities":wp,"wrong_ce":wrongce,
    "wrong_half_probability_mse":half_mse,"wrong_ce_gradient":wrongcegrad,
    "wrong_half_probability_mse_gradient":msegrad})

# 12. Count samples, batches and updates explicitly.
sizes=[4,4,2];means=[1.,2.,10.]
weighted=np.dot(sizes,means)/sum(sizes)
close("incomplete-batch weighted metric",weighted,3.2)
put("epoch_counts",{"lecture_examples":[{"N":10000,"B":10,"updates":1000},
    {"N":1000,"B":100,"updates":10}],"N":10,"B":4,"batch_sizes":sizes,
    "updates":math.ceil(10/4),"drop_last_updates":10//4,"drop_last_samples":8,
    "batch_mean_losses":means,"sample_weighted_loss":weighted,"mean_of_batch_means":np.mean(means)})

# 13. A complete deterministic time-series experiment with a frozen final test.
days=np.arange(84)
base=np.array([10.,11.,12.,13.,14.,8.,7.])
holiday=np.isin(days,[12,33,72]).astype(float)
values=base[days%7]+.1*days-4*holiday
t=np.arange(7,84)
features_by_model={
    "lag1":np.c_[values[t-1]],
    "lag7":np.c_[values[t-7]],
    "lag7_calendar":np.c_[values[t-7],holiday[t],holiday[t-7]]
}
split_masks={"train":t<=55,"validation":(t>=56)&(t<=69),"test":t>=70}
models={}
for name,features in features_by_model.items():
    design=np.c_[np.ones(len(t)),features]
    coeff=np.linalg.lstsq(design[split_masks["train"]],values[t][split_masks["train"]],rcond=None)[0]
    predictions=design@coeff
    metrics={}
    for label,mask in split_masks.items():
        err=predictions[mask]-values[t][mask]
        metrics[label]={"n":int(mask.sum()),"mse":np.mean(err**2),"mae":np.mean(abs(err))}
    models[name]={"coefficients_intercept_first":coeff,"metrics":metrics,
                  "all_target_predictions":predictions,"test_predictions":predictions[split_masks["test"]]}
chosen=min(models,key=lambda name:models[name]["metrics"]["validation"]["mae"])
close("known data-generating coefficients",models["lag7_calendar"]["coefficients_intercept_first"],[.7,1,-4,4],atol=1e-11)
check("chronological sizes",[int(m.sum()) for m in split_masks.values()]==[49,14,14])
check("validation selects calendar model",chosen=="lag7_calendar")
check("calendar model test MAE",models["lag7_calendar"]["metrics"]["test"]["mae"]<1e-10)
put("chronological_experiment",{"provenance":"new synthetic daily series; unrelated to actual channel raw data",
    "formula":"weekday_base[t%7] + .1*t - 4*holiday[t]","weekday_base":base,
    "holiday_indices":[12,33,72],"days":days,"values":values,"target_indices":t,
    "split_target_ranges":{"train":[7,55],"validation":[56,69],"test":[70,83]},
    "models":models,"selected_by_validation_mae":chosen,"test_target":values[t][split_masks["test"]]})

# 14-15. Build piecewise-linear shapes, rather than merely drawing a network.
def hard_ramp(x,a,b): return np.clip((np.asarray(x)-a)/(b-a),0,1)
def shape_fun(x): return 1+2*hard_ramp(x,0,1)-hard_ramp(x,1,2)+2*hard_ramp(x,2,3)
def shape_relu(x): return 1+2*relu(x)-3*relu(np.asarray(x)-1)+3*relu(np.asarray(x)-2)-2*relu(np.asarray(x)-3)
grid=np.linspace(-.5,3.5,801);probe=np.array([-.5,.5,1.5,2.5,3.5])
close("hard ramps equal hinge expansion",shape_fun(grid),shape_relu(grid))
close("hard ramp probe",shape_fun(probe),[1,2,2.5,3,4])
put("piecewise_construction",{"nodes":[[0,1],[1,3],[2,2],[3,4]],"segment_slopes":[2,-1,2],
    "ramp_coefficients":[2,-1,2],"hinge_knots":[0,1,2,3],"hinge_coefficients":[2,-3,3,-2],
    "probe_x":probe,"probe_y":shape_fun(probe),"constant_tails":[1,4]})
square_rows=[]
for n in [2,4,8]:
    knots=np.linspace(0,2,n+1);dense=np.linspace(0,2,1601)
    approx=np.interp(dense,knots,knots**2)
    maxerr=np.max(approx-dense**2); bound=(2/n)**2/4
    close(f"square chord max error n={n}",maxerr,bound)
    square_rows.append({"segments":n,"spacing":2/n,"max_error":maxerr,"h_squared_over_four":bound})
put("piecewise_approximation",{"target":"x^2 on [0,2]","rows":square_rows})

# 16. Changing w with fixed b also moves the midpoint when b != 0.
c,w,b=4.,2.,-4.
xx=np.array([1.,2.,3.]);yy=c*sigmoid(w*xx+b)
close("sigmoid midpoint",c*sigmoid(w*2+b),2)
close("sigmoid midpoint slope",c*w*sigmoid(0)*(1-sigmoid(0)),2)
close("sigmoid steepening fixed center", -(-8)/4,2)
put("sigmoid_geometry",{"c":c,"w":w,"b":b,"center":-b/w,"midpoint_value":c/2,
    "midpoint_slope":c*w/4,"probe_x":xx,"probe_y":yy,
    "fixed_b_new_w":4,"fixed_b_new_center":1,"fixed_center_new_b":-8})

# 17. Full 2 -> 3 -> 1 forward/backward, with W[out,in].
X=np.array([[1.,2.],[2.,1.]])
W=np.array([[1.,-1.],[.5,1.],[-1.,2.]])
b=np.array([0.,-.5,-3.]);c=np.array([2.,-1.,1.]);beta=.5
R=X@W.T+b;A=sigmoid(R);Y=A@c+beta
theta=np.r_[W.ravel(),b,c,beta]
def unpack(th): return th[:6].reshape(3,2),th[6:9],th[9:12],th[12]
def dense_loss(th):
    w0,b0,c0,be=unpack(th)
    yp=sigmoid(w0@X[0]+b0)@c0+be
    return .5*(yp-1)**2
err=Y[0]-1
dr=err*c*A[0]*(1-A[0])
manual=np.r_[np.outer(dr,X[0]).ravel(),dr,err*A[0],err]
th=torch.tensor(theta,requires_grad=True)
wt,bt,ct,bet=th[:6].reshape(3,2),th[6:9],th[9:12],th[12]
ty=torch.sigmoid(torch.tensor(X)@wt.T+bt)@ct+bet
loss=.5*(ty[0]-1)**2
autograd=torch.autograd.grad(loss,th)[0]
close("dense preactivation rows",R,[[-1,2,0],[1,1.5,-3]])
close("dense scalar and row-batch output",Y,ty)
close("dense manual vs autograd gradients",manual,autograd)
close("dense finite difference all 13 parameters",manual,fd(dense_loss,theta),atol=1e-9)
updated=theta-.1*manual
check("dense one step decreases loss",dense_loss(updated)<dense_loss(theta))
put("dense_forward_backward",{"X":X,"W_out_in":W,"b":b,"c":c,"beta":beta,"R":R,"A":A,"Y":Y,
    "target_first":1,"first_error":err,"first_half_squared_loss":dense_loss(theta),
    "dR_first":dr,"dW":manual[:6].reshape(3,2),"db":manual[6:9],"dc":manual[9:12],
    "dbeta":manual[12],"parameter_vector":theta,"gradient_vector":manual,
    "updated_parameters":updated,"updated_loss":dense_loss(updated),"step_size":.1})

# 18. Compare widths and depths with explicit parameter counts.
def network(d,h,layers):
    modules=[nn.Linear(d,h),nn.ReLU()]
    for _ in range(layers-1): modules.extend([nn.Linear(h,h),nn.ReLU()])
    modules.append(nn.Linear(h,1))
    return nn.Sequential(*modules)
width_counts={str(h):sum(p.numel() for p in network(56,h,1).parameters()) for h in [10,100,1000]}
depth_counts={str(k):sum(p.numel() for p in network(56,100,k).parameters()) for k in [1,2,3,4]}
for h in [10,100,1000]: close(f"parameter count width {h}",width_counts[str(h)],58*h+1)
for k in [1,2,3,4]: close(f"parameter count depth {k}",depth_counts[str(k)],5801+(k-1)*10100)
put("architecture_counts",{"input_features":56,"linear":57,"one_hidden_layer":width_counts,
    "hidden_width_100":depth_counts,"small_2_3_1":13,"source_diagram_3_3_1":16})

# 19. A constructive depth example; all claims are on x in [0,1].
def tent(x): return 2*relu(x)-4*relu(np.asarray(x)-.5)
depth_rows=[]
for depth in [1,2,3,6]:
    xx=np.linspace(0,1,2**depth+1);v=xx.copy()
    for _ in range(depth): v=tent(v)
    slopes=np.diff(v)/np.diff(xx)
    close(f"tent depth {depth} alternating slopes",slopes,2**depth*(-1.)**np.arange(2**depth))
    model=network(1,2,depth)
    with torch.no_grad():
        linears=[m for m in model if isinstance(m,nn.Linear)]
        linears[0].weight.copy_(torch.tensor([[1.],[1.]]));linears[0].bias.copy_(torch.tensor([0.,-.5]))
        for layer in linears[1:-1]:
            layer.weight.copy_(torch.tensor([[2.,-4.],[2.,-4.]]))
            layer.bias.copy_(torch.tensor([0.,-.5]))
        linears[-1].weight.copy_(torch.tensor([[2.,-4.]]));linears[-1].bias.zero_()
    dense=np.linspace(0,1,1025);expected=dense.copy()
    for _ in range(depth): expected=tent(expected)
    close(f"tent network construction depth {depth}",model(torch.tensor(dense[:,None])).flatten(),expected)
    params=sum(p.numel() for p in model.parameters())
    close(f"tent parameter count depth {depth}",params,6*depth+1)
    depth_rows.append({"depth":depth,"segments":2**depth,"peaks":2**(depth-1),
        "parameters":params,"interior_knots":2**depth-1,
        "single_hidden_layer_units_lower_bound":2**depth-1,
        "single_hidden_layer_generic_parameter_lower_bound":3*(2**depth-1)+1})
put("depth_composition",{"domain":[0,1],"tent":"2 ReLU(x) - 4 ReLU(x-.5)",
    "rows":depth_rows,"claim":"constructive representation comparison, not a claim about learned generalization"})

# 20. Train an actual tiny MLP on the explicitly specified piecewise-linear target.
torch.manual_seed(271)
mlp=nn.Sequential(nn.Linear(1,12),nn.ReLU(),nn.Linear(12,1))
xt=torch.linspace(0,3,61)[:,None]
yt=torch.tensor(shape_fun(xt.numpy()))
xh=(torch.arange(60,dtype=torch.float64)*.05+.025)[:,None]
yh=torch.tensor(shape_fun(xh.numpy()))
optimizer=torch.optim.Adam(mlp.parameters(),lr=.01)
training_trace=[]
for step in range(2001):
    if step%100==0:
        with torch.no_grad():
            training_trace.append({"step":step,"train_mse":((mlp(xt)-yt)**2).mean().item()})
    if step<2000:
        optimizer.zero_grad()
        train_loss=((mlp(xt)-yt)**2).mean()
        train_loss.backward()
        optimizer.step()
mlp.eval()
with torch.no_grad():
    final_train=((mlp(xt)-yt)**2).mean().item()
    final_heldout=((mlp(xh)-yh)**2).mean().item()
    dense=np.linspace(0,3,601)[:,None]
    dense_pred=mlp(torch.tensor(dense)).numpy()
    state={k:v.detach().clone() for k,v in mlp.state_dict().items()}
    manual_pred=relu(dense@state["0.weight"].numpy().T+state["0.bias"].numpy())@state["2.weight"].numpy().T+state["2.bias"].numpy()
close("trained MLP manual forward",dense_pred,manual_pred)
check("trained MLP loss decreases at least 100-fold",final_train<training_trace[0]["train_mse"]/100)
check("trained MLP finite heldout loss",math.isfinite(final_heldout))
check("trained MLP parameter count",sum(p.numel() for p in mlp.parameters())==37)
put("trained_mlp",{"seed":271,"dtype":"float64","device":"cpu","architecture":[1,12,1],
    "activation":"ReLU","parameters":37,"optimizer":"Adam","learning_rate":.01,"updates":2000,
    "train_count":61,"heldout_count":60,"train_x":xt.flatten(),"train_y":yt.flatten(),
    "heldout_x":xh.flatten(),"heldout_y":yh.flatten(),"heldout_prediction":mlp(xh).flatten(),
    "train_trace":training_trace,"initial_train_mse":training_trace[0]["train_mse"],
    "final_train_mse":final_train,"final_heldout_mse":final_heldout,
    "dense_x":dense.flatten(),"dense_prediction":dense_pred.flatten(),"state_dict":state,
    "protocol":"All settings fixed before evaluation; midpoint heldout set evaluated only after final update."})

# 21. A shape mismatch can change the objective while still producing a scalar.
p=torch.tensor([[1.],[2.]],requires_grad=True)
target=torch.tensor([3.,5.])
wrong_loss=((p-target)**2).mean()
wrong_grad=torch.autograd.grad(wrong_loss,p)[0]
correct_loss=((p-target[:,None])**2).mean()
correct_grad=torch.autograd.grad(correct_loss,p)[0]
close("broadcast losses",[wrong_loss.detach(),correct_loss.detach()],[7.5,6.5])
close("broadcast model gradients",[float((wrong_grad*torch.tensor([[1.],[2.]])).sum()),float(wrong_grad.sum())],[-7,-5])
close("matched model gradients",[float((correct_grad*torch.tensor([[1.],[2.]])).sum()),float(correct_grad.sum())],[-8,-5])
put("broadcast_shape",{"prediction_shape":[2,1],"wrong_target_shape":[2],
    "wrong_error_shape":[2,2],"wrong_mse":wrong_loss,"correct_target_shape":[2,1],
    "correct_error_shape":[2,1],"correct_mse":correct_loss,
    "wrong_prediction_gradient":wrong_grad,"correct_prediction_gradient":correct_grad})

# Figures use the already computed records. English axes keep embedded fonts portable.
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,
                     "svg.fonttype":"none","figure.dpi":140})
def savefig(fig,name):
    fig.tight_layout()
    fig.savefig(FIG/(name+".svg"),bbox_inches="tight")
    fig.savefig(FIG/(name+".png"),bbox_inches="tight",dpi=150)
    plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4.5))
r=GROUPS["recursive_forecast"]
ax.plot([0,1,2,3],[10]+r["future_truth"],"o-",label="Observed values",color="#1f2937")
ax.plot([1,2,3],r["one_step"],"s--",label="One-step: observed previous day",color="#2563eb")
ax.plot([1,2,3],r["recursive"],"D--",label="Recursive: previous forecast",color="#dc2626")
ax.set(xticks=[0,1,2,3],xlabel="Day",ylabel="Value",title="One shock, two forecasting protocols")
ax.legend();ax.grid(alpha=.2);savefig(fig,"recursive-forecast")
fig,ax=plt.subplots(figsize=(9,4.5))
mask=split_masks["test"];test_days=t[mask]
ax.plot(test_days,values[test_days],"o-",color="#111827",label="Heldout observations")
for name,color in [("lag1","#dc2626"),("lag7","#d97706"),("lag7_calendar","#2563eb")]:
    ax.plot(test_days,models[name]["test_predictions"],".--",color=color,label=name)
ax.axvspan(71.7,72.3,alpha=.12,color="#7c3aed",label="Known calendar event")
ax.set(xlabel="Day index (final test: 70–83)",ylabel="Synthetic daily value",title="A seven-day rhythm and a known calendar event")
ax.legend(loc="upper center",bbox_to_anchor=(.5,-.24),ncol=3,fontsize=9);ax.grid(alpha=.2);savefig(fig,"chronological-models")
fig,axs=plt.subplots(1,2,figsize=(11,4.2))
xx=np.linspace(-.4,3.4,501)
axs[0].plot(xx,shape_fun(xx),color="#dc2626",lw=2.5,label="1 + 2H01 − H12 + 2H23")
axs[0].scatter([0,1,2,3],[1,3,2,4],color="#111827",zorder=3)
axs[0].set(xlabel="x",ylabel="Output",title="Three ramps make a broken line");axs[0].legend(fontsize=9)
xx=np.linspace(0,2,401)
axs[1].plot(xx,xx**2,color="#111827",label="x squared")
for n,color in [(2,"#d97706"),(4,"#2563eb")]:
    knots=np.linspace(0,2,n+1)
    axs[1].plot(xx,np.interp(xx,knots,knots**2),"--",color=color,label=f"{n} segments")
axs[1].set(xlabel="x",ylabel="Output",title="Halve spacing, quarter the max error");axs[1].legend()
for ax in axs:ax.grid(alpha=.2)
savefig(fig,"piecewise-construction")
fig,axs=plt.subplots(3,1,figsize=(8,7),sharex=True)
xx=np.linspace(0,1,1025)
for ax,k in zip(axs,[1,2,3]):
    val=xx.copy()
    for _ in range(k):val=tent(val)
    ax.plot(xx,val,color="#2563eb")
    ax.set(ylabel="Output",title=f"Depth {k}: {2**k} segments, {2**(k-1)} peaks",ylim=(-.05,1.12))
    ax.grid(alpha=.2)
axs[-1].set_xlabel("x in [0, 1]")
savefig(fig,"depth-composition")
fig,axs=plt.subplots(1,2,figsize=(11,4.2))
rec=GROUPS["trained_mlp"]
axs[0].plot(rec["dense_x"],shape_fun(np.array(rec["dense_x"])),color="#111827",label="Target")
axs[0].plot(rec["dense_x"],rec["dense_prediction"],"--",color="#2563eb",label="Trained 1→12→1 ReLU")
axs[0].scatter(rec["train_x"],rec["train_y"],s=8,color="#111827",alpha=.5,label="61 training points")
axs[0].set(xlabel="x",ylabel="Output",title="The network learns the bends");axs[0].legend(fontsize=9)
axs[1].semilogy([r["step"] for r in training_trace],[r["train_mse"] for r in training_trace],color="#2563eb")
axs[1].set(xlabel="Parameter updates",ylabel="Training MSE",title="Fixed seed 271, Adam learning rate 0.01")
for ax in axs:ax.grid(alpha=.2)
savefig(fig,"trained-small-network")

result={"script":"experiments/math_modeling_examples.py",
    "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "runtime":{"python":"see acquisition runner","torch":torch.__version__,"numpy":np.__version__,
               "dtype":"float64","torch_threads":torch.get_num_threads()},
    "groups":GROUPS,"checks":CHECKS,"summary":{"groups":len(GROUPS),"checks":len(CHECKS),
    "passed":sum(c["passed"] for c in CHECKS),"failed":sum(not c["passed"] for c in CHECKS)},
    "figures":[str(p.relative_to(ROOT)).replace("\\","/") for p in sorted(FIG.glob("*.svg"))]}
path=OUT/"results.json"
path.write_text(json.dumps(plain(result),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps({"summary":result["summary"],"result":str(path.relative_to(ROOT)),
    "result_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"script_sha256":result["script_sha256"],
    "chronological_metrics":{k:v["metrics"] for k,v in models.items()},
    "dense_Y":plain(Y),"dense_gradient":plain(manual),
    "trained_mlp":{"initial":rec["initial_train_mse"],"final":final_train,"heldout":final_heldout},
    "figures":result["figures"]},ensure_ascii=False),flush=True)
