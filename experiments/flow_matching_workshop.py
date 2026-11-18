"""Flow-matching lesson: exact Gaussian calculations plus the official 2025 two-Gaussian example.
Run: .qa/torch-env/Scripts/python.exe experiments/flow_matching_workshop.py
"""
from pathlib import Path
import ast
import hashlib
import json
import math
import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/output/flow-matching"
FIG = ROOT / "assets/experiments/flow-matching"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)
SEED = 20261110
torch.manual_seed(SEED)
np.random.seed(SEED)
checks = []

def check(name, actual, expected, atol=1e-9):
    ok = bool(np.allclose(actual, expected, atol=atol, rtol=1e-9))
    checks.append({"name": name, "passed": ok})
    if not ok:
        raise AssertionError(f"{name}: {actual} != {expected}")

def gaussian_variance(t, sigma):
    return (1-t)**2 + (t*sigma)**2

def gaussian_velocity(x, t, mu=0., sigma=1.):
    variance = gaussian_variance(t, sigma)
    coefficient = t*sigma*sigma - (1-t)
    return mu + coefficient/variance * (x-t*mu)

# Independent normal endpoints; population-optimal velocity is conditional mean.
gaussian_rows = []
for t in [0., .25, .5, .75, 1.]:
    variance = gaussian_variance(t, 1.)
    gaussian_rows.append({
        "t": t, "mean": 0., "variance": variance,
        "velocity_at_x1": float(gaussian_velocity(1., t)),
        "irreducible_conditional_squared_error": 1 / variance,
        "path_from_x0_1": math.sqrt(variance)
    })
check("midpoint_variance", gaussian_rows[2]["variance"], .5)
check("midpoint_velocity_zero", gaussian_rows[2]["velocity_at_x1"], 0)
check("midpoint_irreducible_mse", gaussian_rows[2]["irreducible_conditional_squared_error"], 2)

# Gauss-Hermite quadrature integrates polynomial moments exactly here.
nodes, weights = np.polynomial.hermite.hermgauss(16)
xx0, xx1 = np.meshgrid(math.sqrt(2)*nodes, math.sqrt(2)*nodes, indexing="ij")
qw = weights[:, None] * weights[None, :] / math.pi
mu, sigma, t = 2., .5, .35
xx1 = mu + sigma*xx1
xt = (1-t)*xx0 + t*xx1
target_u = xx1 - xx0
vstar = gaussian_velocity(xt, t, mu, sigma)
vtest = .4*xt - .3
cfm = float(np.sum(qw * (vtest-target_u)**2))
fm = float(np.sum(qw * (vtest-vstar)**2))
irreducible = sigma*sigma / gaussian_variance(t, sigma)
cross = float(np.sum(qw * (vtest-vstar)*(vstar-target_u)))
check("cfm_loss_decomposition", cfm, fm+irreducible)
check("cross_term_zero", cross, 0)
check("population_irreducible", np.sum(qw*(vstar-target_u)**2), irreducible)
# For v=a*x+b, both objectives give the same parameter gradients.
g_cfm = np.array([2*np.sum(qw*(vtest-target_u)*xt), 2*np.sum(qw*(vtest-target_u))])
g_fm = np.array([2*np.sum(qw*(vtest-vstar)*xt), 2*np.sum(qw*(vtest-vstar))])
check("cfm_fm_parameter_gradients", g_cfm, g_fm)
# The exact ODE transports a sample by t*mu + sqrt(A(t))*x0.
for tcheck in [.1, .35, .8]:
    x0 = 1.3
    path = lambda s: s*mu + math.sqrt(gaussian_variance(s,sigma))*x0
    eps = 1e-6
    derivative = (path(tcheck+eps)-path(tcheck-eps))/(2*eps)
    check(f"exact_gaussian_path_{tcheck}", derivative, gaussian_velocity(path(tcheck),tcheck,mu,sigma), atol=1e-8)

# Verify every setting exposed by the existing quarter-circle Euler lab.
lab_rows = []
omega = math.pi/2
for steps in [2,4,8,16,32,64]:
    x,y = 1.,0.
    for _ in range(steps):
        x,y = x-omega*y/steps, y+omega*x/steps
    closed = (1+1j*omega/steps)**steps
    check(f"quarter_circle_closed_{steps}", [x,y], [closed.real,closed.imag])
    lab_rows.append({"steps":steps,"nfe":steps,"endpoint":[x,y],
                     "distance_error":math.hypot(x,y-1),
                     "radius":math.hypot(x,y),
                     "angle_radians":math.atan2(y,x)})
check("quarter_circle_euler_radius_greater_one", all(r["radius"]>1 for r in lab_rows),True)

# Load the actual definitions used by the lecture's official notebook.
notebook_path = ROOT/"sources/code/ml2025-flow-matching.ipynb"
notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
namespace = {"torch":torch,"nn":nn}
for cell in [2,4,10,13]:
    source = "".join(notebook["cells"][cell]["source"])
    tree = ast.parse(source, filename=f"official-flow-cell-{cell}")
    assert all(isinstance(node,(ast.FunctionDef,ast.ClassDef)) for node in tree.body)
    exec(compile(tree,f"official-flow-cell-{cell}","exec"),namespace)
sample_source = namespace["sample_source_distribution"]
sample_target = namespace["sample_target_distribution"]
get_training_data = namespace["get_training_data"]
Model = namespace["FlowMatchingNet"]
inp, lab = get_training_data(torch.tensor([[0.,0.]]), torch.tensor([[2.,4.]]), torch.tensor([[.25]]))
check("official_training_pair_input",inp.numpy(),[[.5,1.,.25]])
check("official_training_pair_target",lab.numpy(),[[2.,4.]])

means = torch.tensor([[5.,5.],[5.,-5.]])
stds = torch.tensor([2.,.4])
mix_weights = torch.tensor([.3,.7])
def oracle_velocity(points,t):
    # Xt|component k ~ N(t*mu_k, A_k(t) I); average velocities with posterior weights.
    variance = (1-t)**2 + t*t*stds*stds
    delta = points[:,None,:]-t*means[None,:,:]
    logits = mix_weights.log()[None,:]-variance.log()[None,:]-.5*(delta*delta).sum(-1)/variance[None,:]
    posterior = torch.softmax(logits,dim=1)
    coef = (t*stds*stds-(1-t))/variance
    conditional = means[None,:,:]+coef[None,:,None]*delta
    return (posterior[:,:,None]*conditional).sum(dim=1)

model = Model()
optimizer = torch.optim.Adam(model.parameters(),lr=1e-3)
check("official_network_parameter_count",sum(p.numel() for p in model.parameters()),4546)
# Freeze validation examples before training; do not use them in optimizer steps.
torch.manual_seed(SEED+1)
held_n = sample_source(8192)
held_x = sample_target(8192)
held_t = torch.rand(8192,1)
held_input, held_target = get_training_data(held_n,held_x,held_t)
# Vectorize the exact mixture field for varying per-sample times.
def oracle_varying_t(points,times):
    ts = times[:,None,:]
    variance = (1-ts)**2+ts*ts*stds[None,:,None]**2
    delta = points[:,None,:]-ts*means[None,:,:]
    logits = mix_weights.log()[None,:]-variance[:,:,0].log()-.5*(delta*delta).sum(-1)/variance[:,:,0]
    posterior = torch.softmax(logits,dim=1)
    coef = (ts*stds[None,:,None]**2-(1-ts))/variance
    conditional = means[None,:,:]+coef*delta
    return (posterior[:,:,None]*conditional).sum(dim=1)
with torch.no_grad():
    held_oracle = oracle_varying_t(held_input[:,:2],held_t)
oracle_cfm_mse = float(((held_oracle-held_target)**2).mean())
def evaluate():
    with torch.no_grad():
        v=model(held_input)
        return {"heldout_cfm_mse_per_coordinate":float(((v-held_target)**2).mean()),
                "heldout_field_mse_to_exact_marginal":float(((v-held_oracle)**2).mean())}
training = [{"step":0,**evaluate()}]
torch.manual_seed(SEED+2)
started = time.perf_counter()
for step in range(1,3001):
    n=sample_source(256)
    target=sample_target(256)
    t_batch=torch.rand(256,1)
    batch,label=get_training_data(n,target,t_batch)
    pred=model(batch)
    loss=((pred-label)**2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step in [100,500,1000,2000,3000]:
        row={"step":step,"last_train_batch_mse_per_coordinate":float(loss.detach()),**evaluate()}
        training.append(row)
        print(json.dumps(row),flush=True)
elapsed=time.perf_counter()-started
model.eval()
torch.save({"state_dict":model.state_dict(),"seed":SEED,"steps":3000,
            "source_notebook":str(notebook_path.relative_to(ROOT)),
            "architecture":"3-64-ReLU-64-ReLU-2"},OUT/"model.pt")

@torch.no_grad()
def field(points,t):
    return model(torch.cat([points,torch.full((len(points),1),t)],dim=1))

@torch.no_grad()
def integrate(fn,initial,steps,method="euler",retain=False):
    points=initial.clone()
    history=[points.clone()] if retain else None
    dt=1/steps
    for i in range(steps):
        t=i*dt
        v=fn(points,t)
        if method=="euler":
            points=points+dt*v
        elif method=="heun":
            provisional=points+dt*v
            points=points+dt*.5*(v+fn(provisional,(i+1)*dt))
        else:
            raise ValueError(method)
        if retain:history.append(points.clone())
    return (points,torch.stack(history)) if retain else points

torch.manual_seed(SEED+3)
initial=sample_source(4096)
reference_target=sample_target(4096)
directions=np.stack([np.cos(np.linspace(0,math.pi,32,endpoint=False)),
                     np.sin(np.linspace(0,math.pi,32,endpoint=False))],axis=1)
reference_projections=np.sort(reference_target.numpy()@directions.T,axis=0)
def sample_metrics(points):
    a=points.numpy()
    projections=np.sort(a@directions.T,axis=0)
    return {"mean":a.mean(0).tolist(),"covariance_population":np.cov(a,rowvar=False,bias=True).tolist(),
            "fraction_y_positive":float((a[:,1]>0).mean()),
            "sliced_w2_to_fixed_target":float(np.sqrt(np.mean((projections-reference_projections)**2)))}

solver_rows=[]
generated={}
for method,steps in [("euler",1),("euler",4),("euler",16),("euler",64),("heun",8),("heun",32)]:
    points=integrate(field,initial,steps,method)
    key=f"{method}-{steps}"
    generated[key]=points
    solver_rows.append({"field":"learned","method":method,"steps":steps,
                        "nfe":steps*(2 if method=="heun" else 1),**sample_metrics(points)})
oracle_points=integrate(oracle_velocity,initial,64,"heun")
solver_rows.append({"field":"analytic mixture marginal","method":"heun","steps":64,
                    "nfe":128,**sample_metrics(oracle_points)})
# Numerical error for a frozen learned field: reference uses 256 Heun steps.
learned_reference=integrate(field,initial,256,"heun")
for row in solver_rows:
    if row["field"]=="learned":
        row["rms_distance_to_512nfe_same_field"]=float(
            ((generated[f'{row["method"]}-{row["steps"]}']-learned_reference)**2).mean().sqrt())
_,trajectories=integrate(field,initial[:48],64,"heun",retain=True)
check("learned_sampling_all_finite",bool(torch.isfinite(learned_reference).all()),True)
check("training_reduces_field_error",training[-1]["heldout_field_mse_to_exact_marginal"] < training[0]["heldout_field_mse_to_exact_marginal"],True)

plt.rcParams.update({"font.size":10})
fig,axes=plt.subplots(1,3,figsize=(12.5,4),constrained_layout=True)
for ax,key,title in zip(axes,["euler-1","euler-16","heun-32"],["Euler: 1 evaluation","Euler: 16 evaluations","Heun: 64 evaluations"]):
    a=generated[key].numpy()
    ax.scatter(reference_target[:900,0],reference_target[:900,1],s=3,color="#b5b8bd",alpha=.45,label="fixed target sample")
    ax.scatter(a[:900,0],a[:900,1],s=3,color="#4754aa",alpha=.5,label="generated")
    ax.set(xlim=(-3,12),ylim=(-10,12),xlabel="x",ylabel="y",title=title)
    ax.set_aspect("equal")
axes[0].legend(markerscale=2,fontsize=8)
fig.savefig(FIG/"official-two-gaussians.png",dpi=145)
plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(10.5,4.3),constrained_layout=True)
tr=trajectories.numpy()
for i in range(tr.shape[1]):
    axes[0].plot(tr[:,i,0],tr[:,i,1],lw=.8,alpha=.6)
axes[0].scatter(tr[0,:,0],tr[0,:,1],s=12,color="black",label="source")
axes[0].scatter(tr[-1,:,0],tr[-1,:,1],s=12,color="#a2743f",label="endpoint")
axes[0].set(xlabel="x",ylabel="y",title="Learned field: 48 fixed source points")
axes[0].legend(fontsize=8)
ts=np.linspace(0,1,201)
for x0 in [-2,-1,1,2]:
    axes[1].plot(ts,np.sqrt((1-ts)**2+ts**2)*x0,label=f"x0={x0}")
axes[1].set(xlabel="t",ylabel="position",title="N(0,1) to N(0,1): contract, then expand")
axes[1].legend(ncol=2,fontsize=8)
fig.savefig(FIG/"flow-trajectories.png",dpi=150)
plt.close(fig)

target_mean=np.array([5.,-2.])
target_cov=np.diag([1.312,22.312])
results={
    "seed":SEED,"threads":2,"source_notebook":str(notebook_path.relative_to(ROOT)),
    "source_sha256":hashlib.sha256(notebook_path.read_bytes()).hexdigest(),
    "source_cells_executed":[2,4,10,13],
    "adaptation":"Official target sampler, network, training pair unchanged. Independent seed, fixed heldout set, 3000 optimizer steps; no spiral training in this experiment.",
    "exact_gaussian_rows":gaussian_rows,
    "loss_decomposition":{"mu":mu,"sigma":sigma,"t":t,"test_field":".4*x-.3",
                          "cfm":cfm,"fm":fm,"irreducible":irreducible,"cross_term":cross,
                          "gradient_cfm_a_b":g_cfm.tolist(),"gradient_fm_a_b":g_fm.tolist()},
    "quarter_circle_lab":{"source":"assets/ui/generative-labs.js","source_sha256":hashlib.sha256((ROOT/"assets/ui/generative-labs.js").read_bytes()).hexdigest(),"rows":lab_rows},
    "training":{"architecture":[3,64,64,2],"activation":"ReLU","parameters":4546,"optimizer":"Adam","learning_rate":.001,"batch_size":256,"steps":3000,"seconds":elapsed,"heldout_samples":8192,"oracle_heldout_cfm_mse_per_coordinate":oracle_cfm_mse,"checkpoints":training},
    "target":{"weights":[.3,.7],"means":[[5,5],[5,-5]],"isotropic_std":[2,.4],"population_mean":target_mean.tolist(),"population_covariance":target_cov.tolist(),"population_y_positive":.3*.5*(1+math.erf(5/(2*math.sqrt(2))))+.7*.5*(1+math.erf(-5/(.4*math.sqrt(2))))},
    "sampling":{"seed":SEED+3,"fixed_source_count":4096,"fixed_target_count":4096,"sliced_w2_projection_count":32,"target_sample_metrics":sample_metrics(reference_target),"rows":solver_rows},
    "checks":checks,"all_checks_passed":all(c["passed"] for c in checks),
    "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
}
(OUT/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps({"output":str(OUT/"results.json"),"checks":len(checks),"passed":results["all_checks_passed"],"seconds":elapsed}),flush=True)
