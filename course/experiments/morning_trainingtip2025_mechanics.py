"""第六講的可重跑算例。執行：python experiments/morning_trainingtip2025_mechanics.py"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/morning_trainingtip2025"
FIG = ROOT / "assets/experiments/morning-trainingtip2025"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": ["Microsoft JhengHei", "DejaVu Sans"], "axes.unicode_minus": False,
                     "font.size": 11, "mathtext.fontset": "dejavusans", "mathtext.fallback": "stix", "axes.spines.top": False, "axes.spines.right": False})
COLORS = ["#16607b", "#c95c22", "#6c4491", "#a33246", "#579454"]

PAGES = np.array([61,29,16,21,19,9,35,43,14,60,95,67,38,39,42,16,64,34,37,57], dtype=float)
DURATION = np.array([109,51,34,31,38,19,56,74,31,93,160,99,49,76,72,35,165,68,86,78], dtype=float)
PAGES24 = np.array([27,22,27,50,49,16,24,37,33,27,36,27,36,30,16,41,62,34], dtype=float)
WORDS24 = np.array([2236,1457,1309,3404,2513,764,1448,2327,2006,1224,1121,1042,1040,1029,1048,1946,2631,1846], dtype=float)
DURATION24 = np.array([35,30,26,35,47,25,35,38,37,25,38,45,46,32,15,45,87,38], dtype=float)
X24 = np.vstack([PAGES24, WORDS24/PAGES24])
Y24 = DURATION24[None,:]

def line_loss(t):
    return float(np.mean((PAGES*t[0] + t[1] - DURATION)**2))
def line_grad(t):
    e = PAGES*t[0]+t[1]-DURATION
    return np.array([2*np.mean(e*PAGES), 2*np.mean(e)])
def banana_loss(t):
    w,b = t
    return float((1-w)**2+100*(b-w*w)**2)
def banana_grad(t):
    w,b = t
    return np.array([-2*(1-w)-400*w*(b-w*w), 200*(b-w*w)])
def rastrigin_loss(t):
    return float(np.sum(t*t-10*np.cos(2*np.pi*t)+10))
def rastrigin_grad(t):
    return 2*t+20*np.pi*np.sin(2*np.pi*t)

def optimize(loss, grad, start, method, lr, steps, alpha=.9, beta=.9):
    theta = np.array(start, dtype=float)
    sq = np.zeros_like(theta)
    mean = np.zeros_like(theta)
    path = [theta.copy()]
    losses = [loss(theta)]
    for t in range(1,steps+1):
        g = grad(theta)
        if method == "gd":
            delta = g
        elif method == "adagrad":
            sq += g*g
            delta = g/(np.sqrt(sq)+1e-8)
        elif method == "rms":
            sq = alpha*sq+(1-alpha)*g*g
            delta = g/(np.sqrt(sq)+1e-8)
        elif method == "momentum":
            mean = beta*mean+(1-beta)*g
            delta = mean
        elif method in ("adam_lesson", "adam"):
            mean = beta*mean+(1-beta)*g
            sq = alpha*sq+(1-alpha)*g*g
            if method == "adam":
                delta = (mean/(1-beta**t))/(np.sqrt(sq/(1-alpha**t))+1e-8)
            else:
                delta = mean/(np.sqrt(sq)+1e-8)
        else:
            raise ValueError(method)
        theta -= lr*delta
        path.append(theta.copy())
        losses.append(loss(theta))
    return {"path": np.array(path), "loss": np.array(losses),
            "config": {"method":method,"lr":lr,"steps":steps,"start":list(start),"alpha":alpha,"beta":beta}}

def summarize(run):
    losses=run["loss"]; j=int(np.argmin(losses))
    return {**run["config"],"initial_loss":float(losses[0]),"final_loss":float(losses[-1]),
            "best_loss":float(losses[j]),"best_step":j,
            "last_parameters":run["path"][-1].tolist(),
            "best_parameters":run["path"][j].tolist()}

def neural_run(seed, output_scale, steps=10000, lr=.01):
    # Same draw in both arms: only the output weight gets multiplied by output_scale.
    rng=np.random.RandomState(seed)
    params=[rng.randn(100,2),rng.randn(100,1),rng.randn(1,100),rng.randn(1,1)]
    params[2] *= output_scale
    ms=[np.zeros_like(p) for p in params]; vs=[np.zeros_like(p) for p in params]
    def predict():
        z=params[0]@X24+params[1]
        a=np.maximum(z,0)
        return z,a,params[2]@a+params[3]
    z,a,pred=predict()
    initial={"loss":float(np.mean((pred-Y24)**2)),"prediction_std":float(np.std(pred)),
             "first_layer_std":float(np.std(params[0])),"output_layer_std":float(np.std(params[2]))}
    losses=[initial["loss"]]
    for step in range(1,steps+1):
        dy=2*(pred-Y24)/Y24.shape[1]
        dw2=dy@a.T
        db2=np.sum(dy,axis=1,keepdims=True)
        dz=(params[2].T@dy)*(z>0)
        dw1=dz@X24.T
        db1=np.sum(dz,axis=1,keepdims=True)
        gs=[dw1,db1,dw2,db2]
        for k,g in enumerate(gs):
            ms[k]=.9*ms[k]+.1*g
            vs[k]=.999*vs[k]+.001*g*g
            mh=ms[k]/(1-.9**step); vh=vs[k]/(1-.999**step)
            params[k]-=lr*mh/(np.sqrt(vh)+1e-8)
        z,a,pred=predict()
        losses.append(float(np.mean((pred-Y24)**2)))
    return {"seed":seed,"output_scale":output_scale,"initial":initial,
            "final_loss":losses[-1],"best_loss":min(losses),"best_step":int(np.argmin(losses)),
            "loss_history":losses}

def savefig(fig, name):
    for ax in fig.axes:
        if ax.get_yscale() == "log":
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y, pos: f"{y:.0e}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
    fig.tight_layout()
    fig.savefig(FIG/f"{name}.png",dpi=145,bbox_inches="tight",facecolor="white")
    plt.close(fig)

def main():
    result={"versions":{"numpy":np.__version__,"matplotlib":matplotlib.__version__},
            "data":{"linear_examples":20,"neural_training_examples":18,"neural_parameters":401}}
    A=np.column_stack([PAGES,np.ones(len(PAGES))])
    h=2*A.T@A/len(A)
    eig=np.linalg.eigvalsh(h)
    ols=np.linalg.lstsq(A,DURATION,rcond=None)[0]
    line={
      "GD 0.001":optimize(line_loss,line_grad,[1,15],"gd",.001,100),
      "GD 0.0001":optimize(line_loss,line_grad,[1,15],"gd",.0001,100),
      "Adagrad 1":optimize(line_loss,line_grad,[1,15],"adagrad",1,100)}
    result["linear"]={"hessian":h.tolist(),"eigenvalues":eig.tolist(),"condition_number":float(eig[-1]/eig[0]),
                      "stable_constant_gd_lr_below":float(2/eig[-1]),"ols_parameters":ols.tolist(),"ols_loss":line_loss(ols),
                      "runs":{k:summarize(v) for k,v in line.items()}}
    fig,axs=plt.subplots(1,2,figsize=(12,4.5))
    for (label,r),color in zip(line.items(),COLORS):
        axs[0].semilogy(r["loss"],label=label,color=color)
    axs[0].set(xlabel="更新次數",ylabel="訓練 MSE（對數刻度）",title="相同起點 (w,b)=(1,15)")
    axs[0].legend()
    for (label,r),color in zip(list(line.items())[1:],COLORS[1:]):
        axs[1].plot(r["path"][:,0],r["path"][:,1],label=label,color=color)
    axs[1].scatter(*ols,marker="*",s=120,color="#222",label="最小平方法")
    axs[1].scatter(1,15,color="#777",s=25)
    axs[1].set(xlabel="w",ylabel="b",title="縮小步長後，b 的進度仍慢")
    axs[1].legend()
    savefig(fig,"linear_learning")

    banana={
      "Adagrad 1":optimize(banana_loss,banana_grad,[-2,2.5],"adagrad",1,1000),
      "RMSprop 0.01":optimize(banana_loss,banana_grad,[-2,2.5],"rms",.01,1000),
      "課堂 Adam 0.01":optimize(banana_loss,banana_grad,[-2,2.5],"adam_lesson",.01,1000),
      "RMSprop 1":optimize(banana_loss,banana_grad,[-2,2.5],"rms",1,1000)}
    result["rosenbrock"]={k:summarize(v) for k,v in banana.items()}
    fig,axs=plt.subplots(1,2,figsize=(12,4.5))
    w,b=np.meshgrid(np.linspace(-2.2,1.5,240),np.linspace(-.6,3,240))
    z=(1-w)**2+100*(b-w*w)**2
    axs[0].contour(w,b,z,levels=[.01,.1,1,3,10,30,100,300,1000],colors="#d6dce0",linewidths=.7)
    for (label,r),color in zip(banana.items(),COLORS):
        axs[1].semilogy(np.maximum(r["loss"],1e-12),label=label,color=color,alpha=.85)
        if label!="RMSprop 1":
            axs[0].plot(r["path"][:,0],r["path"][:,1],color=color,label=label,lw=1.4)
            axs[0].scatter(*r["path"][-1],color=color,s=25)
    axs[0].scatter(1,1,marker="*",s=130,color="#222")
    axs[0].set(xlabel="w",ylabel="b",title="同一起點 (-2,2.5)，走同一條彎谷",xlim=(-2.2,1.5),ylim=(-.6,3))
    axs[0].legend(fontsize=9)
    axs[1].set(xlabel="更新次數",ylabel="Loss（對數刻度）",title="先看設定，再比最後的結果")
    axs[1].legend(fontsize=9)
    savefig(fig,"rosenbrock")

    rast={
      "RMSprop":optimize(rastrigin_loss,rastrigin_grad,[-2.5,2.5],"rms",.01,1000),
      "Momentum EMA":optimize(rastrigin_loss,rastrigin_grad,[-2.5,2.5],"momentum",.01,1000,beta=.995)}
    result["rastrigin"]={k:summarize(v) for k,v in rast.items()}
    fig,axs=plt.subplots(1,2,figsize=(12,4.5))
    for (label,r),color in zip(rast.items(),COLORS):
        axs[0].plot(r["path"][:,0],r["path"][:,1],label=label,color=color,lw=1,alpha=.9)
        axs[1].semilogy(np.maximum(r["loss"],1e-12),label=label,color=color,alpha=.85)
    mom=rast["Momentum EMA"];j=int(np.argmin(mom["loss"]))
    axs[1].scatter(j,mom["loss"][j],marker="*",s=140,color="#222",zorder=5,label=f"途中最佳：第 {j} 步")
    axs[0].scatter(0,0,marker="*",s=130,color="#222")
    axs[0].set(xlabel="w",ylabel="b",title="相同起點 (-2.5,2.5) 的路徑")
    axs[1].set(xlabel="更新次數",ylabel="Loss（對數刻度）",title="Momentum 經過谷底後仍會擺動")
    for ax in axs: ax.legend(fontsize=9)
    savefig(fig,"momentum_last_best")

    runs=[neural_run(seed,scale) for seed in range(5) for scale in [1.,.1]]
    result["initialization"]={"seeds":list(range(5)),"steps":10000,"lr":.01,"beta1":.9,"beta2":.999,
      "comparison":"Each seed reuses identical random draws; first-layer multiplier sqrt(2/2)=1; output multiplier 1 vs .1; biases unchanged.",
      "runs":[{k:v for k,v in r.items() if k!="loss_history"} for r in runs]}
    fig,axs=plt.subplots(1,2,figsize=(12,4.5))
    for r in runs:
        c=COLORS[0] if r["output_scale"]==1 else COLORS[1]
        axs[0].semilogy(r["loss_history"],color=c,alpha=.32,lw=1,
                       label=("輸出權重 ×1" if r["output_scale"]==1 else "輸出權重 ×0.1") if r["seed"]==0 else None)
    for seed in range(5):
        pair=[r for r in runs if r["seed"]==seed]
        axs[1].plot([0,1],[r["final_loss"] for r in pair],marker="o",label=f"seed {seed}")
    axs[0].set(xlabel="更新次數",ylabel="18 筆訓練資料的 MSE",title="五組相同亂數起點，各跑兩種輸出尺度")
    axs[0].legend()
    axs[1].set(xticks=[0,1],xticklabels=["輸出權重 ×1","輸出權重 ×0.1"],ylabel="第 10,000 步 MSE",title="每條線連接同一組亂數")
    axs[1].set_yscale("log");axs[1].legend(fontsize=9)
    savefig(fig,"paired_initialization")

    logits=np.array([2.,1.]); p=np.exp(logits-logits.max());p/=p.sum()
    grad=p-np.array([0.,1.])
    ce=lambda z:float(np.logaddexp.reduce(z)-z[1])
    eps=1e-5
    fd=np.array([(ce(logits+eps*np.eye(2)[i])-ce(logits-eps*np.eye(2)[i]))/(2*eps) for i in range(2)])
    result["cross_entropy"]={"logits":logits.tolist(),"target_index":1,"probabilities":p.tolist(),"loss":ce(logits),
      "analytic_gradient":grad.tolist(),"finite_difference":fd.tolist(),"max_difference":float(np.max(np.abs(fd-grad))),
      "loss_after_target_logit_plus_.01":ce(logits+[0,.01]),
      "checkpoint_A":{"p_correct":[.51,.51],"accuracy":1.,"cross_entropy":float(-np.log([.51,.51]).mean())},
      "checkpoint_B":{"p_correct":[.99,.49],"accuracy":.5,"cross_entropy":float(-np.log([.99,.49]).mean())}}
    z=np.linspace(-2,5,500); ce_values=np.logaddexp(2,z)-z
    fig,axs=plt.subplots(1,2,figsize=(12,4.3))
    axs[0].plot(z,(z<2).astype(float),color=COLORS[0]);axs[0].set(xlabel="正確類別的 logit",ylabel="1 − accuracy",title="答錯時，往對的方向挪一點仍是答錯",ylim=(-.05,1.1))
    axs[1].plot(z,ce_values,color=COLORS[1]);axs[1].scatter(1,ce(logits),color="#222")
    axs[1].set(xlabel="正確類別的 logit",ylabel="Cross entropy",title="正確類別機率提高，loss 就下降")
    for ax in axs: ax.axvline(2,color="#999",ls="--",lw=1)
    savefig(fig,"accuracy_cross_entropy")

    g=np.array([[500,.4],[432,-.3],[-211,.2],[139,.1]])
    result["adagrad_example"]={"gradients":g.tolist(),"sum_squares":np.sum(g*g,axis=0).tolist(),
       "denominator":np.sqrt(np.sum(g*g,axis=0)).tolist(),
       "fourth_update_eta_1":(-g[-1]/np.sqrt(np.sum(g*g,axis=0))).tolist()}
    old_sq=10000.
    result["rms_memory"]={"old_square":old_sq,"new_gradient":1.,"alpha":.9,
      "after_10_small_gradients":float(.9**10*old_sq+(1-.9**10)*1),
      "after_50_small_gradients":float(.9**50*old_sq+(1-.9**50)*1),
      "adagrad_sum_after_50":10050.}
    result["adam_first_step"]={"gradient":4.,"beta1":.9,"beta2":.999,"m":.4,"v":.016,
      "corrected_m":4.,"corrected_v":16.,"lr":.1,
      "uncorrected_delta":float(.1*.4/(np.sqrt(.016)+1e-8)),
      "corrected_delta":float(.1*4/(4+1e-8))}
    result["mixup"]={"lambda":.3,"target":[.3,.7],"predicted":[.4,.6],
      "cross_entropy":float(-np.dot([.3,.7],np.log([.4,.6])))}
    result["entropy"]={"[.5,.5]":float(-np.dot([.5,.5],np.log([.5,.5]))),
                       "[.9,.1]":float(-np.dot([.9,.1],np.log([.9,.1])))}
    result["cnn"]={"full_1000x1000_rgb_to_1000_weights":1000*1000*3*1000,
       "local_2x2_rgb_to_1000_weights":2*2*3*1000,
       "3x3_rgb_64_filters_parameters":(3*3*3+1)*64,
       "output_1000_stride2_pad1":[500,500,64],"activation_count":500*500*64,
       "activation_float32_mib":500*500*64*4/1024**2}
    (OUT/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"linear":result["linear"],"rosenbrock":result["rosenbrock"],"rastrigin":result["rastrigin"],
       "initialization":result["initialization"],"cross_entropy":result["cross_entropy"]},ensure_ascii=False))
if __name__=="__main__":
    main()
