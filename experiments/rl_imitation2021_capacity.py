"""Finite-capacity behavior cloning and a one-rule reward in a small maze."""
from pathlib import Path
import argparse, json, math
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
plt.rcParams["font.family"]=["Microsoft JhengHei","DejaVu Sans"]
plt.rcParams["axes.unicode_minus"]=False
plt.rcParams["mathtext.fontset"]="dejavusans"
DEFAULT=dict(style_scale=3.0,style_weight=0.05,seed=2021,steps=1200,
             learning_rate=0.03,gamma=0.9,gap_row=4)
def capacity(config):
    c=dict(config);torch.set_num_threads(2)
    X=torch.tensor([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]],dtype=torch.float64)
    Y=X*torch.tensor([1.,c["style_scale"]],dtype=torch.float64)
    runs={}
    for name,rank,weight in [("plain",1,1.),("task_priority",1,c["style_weight"]),("full",2,1.)]:
        torch.manual_seed(c["seed"])
        if rank==1:
            U=torch.nn.Parameter(torch.randn(2,1,dtype=torch.float64)*.1)
            V=torch.nn.Parameter(torch.randn(1,2,dtype=torch.float64)*.1)
            parameters=[U,V]
            def matrix():return U@V
        else:
            W=torch.nn.Parameter(torch.randn(2,2,dtype=torch.float64)*.1)
            parameters=[W]
            def matrix():return W
        opt=torch.optim.Adam(parameters,lr=c["learning_rate"])
        history=[]
        for step in range(c["steps"]+1):
            prediction=X@matrix().T
            per_output=((prediction-Y)**2).mean(dim=0)
            loss=per_output[0]+weight*per_output[1]
            if step%10==0 or step==c["steps"]:
                history.append(dict(step=step,loss=float(loss.detach()),
                    task_mse=float(per_output[0].detach()),style_mse=float(per_output[1].detach())))
            if step<c["steps"]:
                opt.zero_grad();loss.backward();opt.step()
        w=matrix().detach()
        if rank==2:optimum=np.diag([1.,c["style_scale"]]);minimum=0.
        elif weight*c["style_scale"]**2>1:
            optimum=np.diag([0.,c["style_scale"]]);minimum=1.
        else:
            optimum=np.diag([1.,0.]);minimum=weight*c["style_scale"]**2
        runs[name]=dict(rank_limit=rank,style_weight=weight,
            parameter_count=sum(p.numel() for p in parameters),
            matrix=w.tolist(),predictions=(X@w.T).tolist(),
            singular_values=torch.linalg.svdvals(w).tolist(),history=history,
            analytic_optimum=optimum.tolist(),analytic_loss=minimum,
            max_weight_error_to_chosen_optimum=float(np.abs(w.numpy()-optimum).max()),
            final=history[-1])
    weights=np.geomspace(.001,10.,241)
    sweep=[]
    for weight in weights:
        learned="style" if weight*c["style_scale"]**2>1 else "task"
        sweep.append(dict(weight=float(weight),retained=learned,
                          task_mse=1. if learned=="style" else 0.,
                          style_mse=0. if learned=="style" else c["style_scale"]**2,
                          loss=min(1.,weight*c["style_scale"]**2)))
    return dict(config=c,inputs=X.tolist(),targets=Y.tolist(),
                covariance=(X.T@X/len(X)).tolist(),
                runs=runs,sweep=sweep,threshold=1/c["style_scale"]**2,
                loss_definition="mean over the4examples of task_squared_error + weight*style_squared_error; sum over outputs",
                architecture="Rank1: two linear maps with one shared scalar and no bias,4trainableparameters. Full:2x2matrix,also4parameters.")
def maze(config):
    c=dict(config);gamma=c["gamma"];size=5
    start=(0,1);goal=(0,3)
    walls={(r,2) for r in range(size) if r!=c["gap_row"]}
    states=[(r,col) for r in range(size) for col in range(size) if (r,col) not in walls]
    actions=[("down",(1,0)),("right",(0,1)),("up",(-1,0)),("left",(0,-1))]
    def transition(s,a):
        if s==goal:return goal,0.,True
        nxt=(s[0]+a[0],s[1]+a[1])
        if nxt not in states:nxt=s
        return nxt,float(nxt==goal),nxt==goal
    values={s:0. for s in states};history=[]
    for iteration in range(100):
        history.append(dict(iteration=iteration,start_value=values[start],
                            values=[values[s] for s in states]))
        new={}
        for s in states:
            new[s]=0. if s==goal else max(reward+(0. if done else gamma*values[nxt])
                for _,a in actions for nxt,reward,done in [transition(s,a)])
        delta=max(abs(new[s]-values[s]) for s in states)
        if delta<1e-13:break
        values=new
    q={s:[reward+(0. if done else gamma*values[nxt])
           for _,a in actions for nxt,reward,done in [transition(s,a)]]
       for s in states if s!=goal}
    policy={s:actions[int(np.argmax(q[s]))][0] for s in q}
    path=[start];records=[];state=start
    while state!=goal:
        action=policy[state];a=next(a for name,a in actions if name==action)
        nxt,reward,done=transition(state,a)
        records.append(dict(state=list(state),action=action,next_state=list(nxt),
            reward=reward,done=done,value=values[state],
            distance_to_goal=abs(state[0]-goal[0])+abs(state[1]-goal[1])))
        path.append(nxt);state=nxt
    actual_return=sum(gamma**t*row["reward"] for t,row in enumerate(records))
    return dict(config=c,size=size,start=list(start),goal=list(goal),walls=sorted(map(list,walls)),
                states=list(map(list,states)),values=[values[s] for s in states],
                q=[dict(state=list(s),actions=dict(zip([a[0] for a in actions],q[s]))) for s in q],
                policy=[dict(state=list(s),action=policy[s]) for s in policy],path=list(map(list,path)),
                rollout=records,steps=len(records),discounted_return=actual_return,
                predicted_value=values[start],history=history,final_bellman_residual=delta,
                direct_manhattan_distance=abs(start[0]-goal[0])+abs(start[1]-goal[1]),
                terminal_value=values[goal],
                reward_definition="1 on transition into goal, otherwise0; goal terminates; invalid moves stay.")

def save_figure(fig,directory,name):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    path=directory/(name+".png");fig.savefig(path,dpi=130);plt.close(fig)
    return path.as_posix()
def capacity_plots(result,directory):
    paths=[];colors={"plain":"#167da1","task_priority":"#d58535","full":"#4c8055"}
    labels={"plain":"單一隱藏特徵；兩輸出等權","task_priority":f"單一隱藏特徵；附帶動作權重{result['config']['style_weight']:g}","full":"完整2×2線性映射"}
    fig,ax=plt.subplots(1,2,figsize=(13,4.8),constrained_layout=True)
    for name,run in result["runs"].items():
        for axis,key,title in [(ax[0],"task_mse","任務輸出的平均平方誤差"),(ax[1],"style_mse","附帶動作的平均平方誤差")]:
            axis.semilogy([r["step"] for r in run["history"]],
                [max(r[key],1e-16) for r in run["history"]],label=labels[name],color=colors[name])
            axis.set(xlabel="實際Adam更新次數",ylabel="MSE（圖上最低顯示至1e−16）",title=title)
            axis.yaxis.set_major_formatter(FuncFormatter(lambda value, position: f"{value:.0e}"))
            axis.grid(alpha=.2)
    ax[0].legend(fontsize=9);fig.suptitle(f"同一份4筆示範；附帶動作尺度 k={result['config']['style_scale']:g}")
    paths.append(save_figure(fig,directory,"01-capacity-training"))
    fig,ax=plt.subplots(1,4,figsize=(14,4.4),constrained_layout=True)
    matrices=[np.diag([1.,result["config"]["style_scale"]])]+[np.array(result["runs"][n]["matrix"]) for n in ["plain","task_priority","full"]]
    titles=["專家映射"]+[labels[n] for n in ["plain","task_priority","full"]]
    scale=max(1.,result["config"]["style_scale"])
    for axis,w,title in zip(ax,matrices,titles):
        axis.imshow(w,vmin=-scale,vmax=scale,cmap="RdBu_r")
        for (row,col),value in np.ndenumerate(w):
            axis.text(col,row,f"{value:.3f}",ha="center",va="center",fontsize=13,color="white" if abs(value)>.65*scale else "black")
        axis.set_xticks([0,1],["任務訊號","習慣訊號"]);axis.set_yticks([0,1],["任務輸出","附帶動作"])
        axis.set_title(title,fontsize=11)
    fig.suptitle(f"最佳方向的交界：附帶動作權重 × {result['config']['style_scale']:g}² = 1")
    paths.append(save_figure(fig,directory,"02-learned-matrices"))
    return paths
def maze_plots(result,directory):
    paths=[];n=result["size"];wallset={tuple(x) for x in result["walls"]}
    values={tuple(s):v for s,v in zip(result["states"],result["values"])}
    start,goal=tuple(result["start"]),tuple(result["goal"])
    fig,ax=plt.subplots(1,2,figsize=(11,5.6),constrained_layout=True)
    for axis in ax:
        axis.set(xlim=(-.5,n-.5),ylim=(n-.5,-.5),aspect="equal")
        axis.set_xticks(range(n));axis.set_yticks(range(n));axis.set_xlabel("欄");axis.set_ylabel("列")
        for r in range(n):
            for col in range(n):
                face="#555555" if (r,col) in wallset else "#f5f1e8"
                axis.add_patch(plt.Rectangle((col-.5,r-.5),1,1,facecolor=face,edgecolor="white"))
    for s in result["states"]:
        t=tuple(s)
        if t==goal:text="G\n進入得1"
        elif t==start:text="S\n其他轉移0"
        else:text="0"
        ax[0].text(s[1],s[0],text,ha="center",va="center",fontsize=10)
    moves={"down":(0,.24),"up":(0,-.24),"left":(-.24,0),"right":(.24,0)}
    for row in result["policy"]:
        r,col=row["state"];dx,dy=moves[row["action"]]
        ax[1].arrow(col,r-.1,dx,dy,head_width=.12,width=.025,color="#167da1",length_includes_head=True)
        ax[1].text(col,r+.29,f"{values[(r,col)]:.3f}",ha="center",va="center",fontsize=9)
    ax[1].text(goal[1],goal[0],"G\nV=0",ha="center",va="center",fontsize=11)
    path=np.array(result["path"]);ax[1].plot(path[:,1],path[:,0],color="#d58535",linewidth=2,alpha=.6)
    ax[0].set_title("獎勵規則：進入G才得1，隨即結束")
    ax[1].set_title(f"Bellman算出的策略：起點需{result['steps']}步")
    fig.suptitle(f"同一條獎勵規則；牆在第2欄，通道在第{result['config']['gap_row']}列")
    paths.append(save_figure(fig,directory,"03-one-rule-maze"))
    fig,ax=plt.subplots(1,2,figsize=(12,4.7),constrained_layout=True)
    ax[0].plot([r["iteration"] for r in result["history"]],[r["start_value"] for r in result["history"]],"o-",color="#167da1")
    ax[0].set(xlabel="同步Bellman更新次數",ylabel="起點價值",title=f"到目標{result['steps']}步；V(S)={result['predicted_value']:.6f}")
    distances=[r["distance_to_goal"] for r in result["rollout"]]+[0]
    ax[1].plot(range(len(distances)),distances,"o-",color="#d58535")
    ax[1].set(xlabel="已走步數",ylabel="與目標的直角距離",title="所選路徑上，與目標的直角距離")
    ax[1].set_xticks(range(len(distances)))
    for axis in ax:axis.grid(alpha=.2)
    paths.append(save_figure(fig,directory,"04-planning-and-detour"))
    return paths
def save(result,output):
    p=Path(output);p.mkdir(parents=True,exist_ok=True)
    (p/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",default="experiments/output/rl-imitation2021/default")
    parser.add_argument("--figures",default="assets/experiments/rl-imitation2021")
    parser.add_argument("--style-scale",type=float,default=DEFAULT["style_scale"])
    parser.add_argument("--gap-row",type=int,default=DEFAULT["gap_row"])
    parser.add_argument("--seed",type=int,default=DEFAULT["seed"])
    args=parser.parse_args();config=dict(DEFAULT);config.update(style_scale=args.style_scale,gap_row=args.gap_row,seed=args.seed)
    result=dict(capacity=capacity(config),maze=maze(config));save(result,args.output)
    figures=capacity_plots(result["capacity"],args.figures)+maze_plots(result["maze"],args.figures)
    print(json.dumps(dict(config=config,learners={n:r["final"] for n,r in result["capacity"]["runs"].items()},maze={k:result["maze"][k] for k in ["steps","predicted_value","discounted_return","final_bellman_residual"]},figures=figures),ensure_ascii=False))
if __name__=="__main__":main()
