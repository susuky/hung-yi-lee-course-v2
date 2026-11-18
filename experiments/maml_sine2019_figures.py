"""Read saved MAML runs and produce lesson figures; no optimizer steps."""
from pathlib import Path
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from maml_sine2019 import forward,tensor,OUT,METHODS,ADAPT_STEPS
ROOT=Path(__file__).resolve().parents[1]
FIG=ROOT/"assets/experiments/maml-2019"
F=FontProperties(fname="C:/Windows/Fonts/msjh.ttc")
plt.rcParams.update({"font.family":["DejaVu Sans",F.get_name()],"mathtext.fontset":"dejavusans","font.size":12,"axes.unicode_minus":False,
 "figure.dpi":140,"savefig.dpi":140,"axes.spines.top":False,"axes.spines.right":False})
COLORS={"maml":"#1f6f8b","fomaml":"#e29b24","reptile2":"#ad4d60","pooled":"#607b55"}
LABELS={"maml":"完整 MAML","fomaml":"FOMAML","reptile2":"兩步 Reptile","pooled":"共同訓練"}
STYLES={17:"-",29:"--",43:":"}
def save(fig,name):
 FIG.mkdir(parents=True,exist_ok=True)
 fig.savefig(FIG/(name+".png"),bbox_inches="tight")
 plt.close(fig)
def grid(ax,xlabel="",ylabel=""):
 ax.set_xlabel(xlabel);ax.set_ylabel(ylabel);ax.grid(alpha=.18)
def render_task_examples(dd, evaluations):
 """Render the three saved test tasks with one unobstructed shared legend."""
 for ti in range(3):
  true=dd["test_query_y"][ti,:,0];xx=dd["test_query_x"][ti,:,0]
  sx=dd["test_support_x"][ti,:,0];sy=dd["test_support_y"][ti,:,0]
  fig,axs=plt.subplots(2,2,figsize=(12,8.7),sharex=True,sharey=True)
  for ax,m in zip(axs.flat,METHODS):
   ee=evaluations[m]
   ax.plot(xx,true,"k",lw=2,label="真實曲線")
   ax.scatter(sx,sy,c="black",marker="x",s=35,label="支援點",zorder=5)
   for ii,col,style in [(0,"#999999",":"),(1,"#1f6f8b","-"),(2,"#e29b24","--"),(4,"#ad4d60","-.")]:
    ax.plot(xx,ee["predictions"][ii,ti],color=col,ls=style,label=f"{ADAPT_STEPS[ii]} 步",lw=1.6)
   ax.set_title(LABELS[m]);grid(ax,"x","y")
  handles,labels=axs[0,0].get_legend_handles_labels()
  fig.suptitle(f"固定測試任務 {ti}：a={dd['test_amplitude'][ti]:.2f}，b={dd['test_phase'][ti]:.2f}",fontsize=18,y=.99)
  fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.5,.948),ncol=6,fontsize=10,frameon=False)
  fig.subplots_adjust(left=.075,right=.99,bottom=.07,top=.84,hspace=.34,wspace=.12)
  save(fig,f"{8+ti:02}-example-task{ti}")

def main():
 runs=json.loads((OUT/"results.json").read_text(encoding="utf8"))
 mech=np.load(OUT/"mechanisms.npz")
 data={s:np.load(OUT/f"seed-{s}/evaluation-tasks.npz") for s in (17,29,43)}
 ev={(s,m,k):np.load(OUT/f"seed-{s}/{m}-selected-{k}.npz") for s in data for m in METHODS for k in ("dev","test")}
 hist={(s,m):np.load(OUT/f"seed-{s}/{m}-training.npz") for s in data for m in METHODS}
 tape=np.load(OUT/"seed-17/training-tape.npz")
 report={"training_updates":0,"source_runs":12,"examples":"first three test tasks of seed17, fixed by index"}
 arrays={}
 # Task family.
 x=np.linspace(-5,5,201);fig,ax=plt.subplots(figsize=(10,5))
 for i in range(8):
  ax.plot(x,tape["amplitude"][0,i]*np.sin(x+tape["phase"][0,i]),lw=1.6,label=f"任務 {i+1}")
 ax.set_title("每次換任務，振幅和相位一起換");grid(ax,"x","y");ax.legend(ncol=4,fontsize=10)
 save(fig,"01-task-family")
 # One task's actual training episode.
 a=tape["amplitude"][0,0];b=tape["phase"][0,0]
 sx=tape["support_x"][0,0,:,0];qx=tape["query_x"][0,0,:,0]
 fig,ax=plt.subplots(figsize=(10,5));ax.plot(x,a*np.sin(x+b),color="black",lw=1.5,label="這個任務的真實曲線")
 ax.scatter(sx,a*np.sin(sx+b),s=60,marker="o",color="#1f6f8b",label="10 個支援點：內層更新")
 ax.scatter(qx,a*np.sin(qx+b),s=65,marker="x",color="#ad4d60",label="10 個查詢點：外層評分")
 ax.set_title("同一條曲線，兩組各自抽出的點");grid(ax,"x","y");ax.legend()
 save(fig,"02-support-query")
 # Source phase conventions and population mean.
 fig,ax=plt.subplots(figsize=(10,5))
 ax.plot(mech["phase_grid_x"],mech["phase_half_minus_analytic"],label="Finn 原始碼：sin(x−b), b∈[0,π]",color="#ad4d60")
 ax.plot(mech["phase_grid_x"],mech["phase_half_plus_analytic"],label="改用 sin(x+b), b∈[0,π]",color="#e29b24",ls="--")
 ax.plot(mech["phase_grid_x"],mech["phase_full_analytic"],label="本實驗：完整週期 b∈[0,2π]",color="#1f6f8b",lw=2.5)
 ax.set_title("把任務混在一起，模型學到的平均曲線會受相位範圍影響")
 grid(ax,"x","跨任務平均 y");ax.legend(fontsize=10)
 save(fig,"03-phase-means")
 # Learning curves.
 fig,ax=plt.subplots(figsize=(10,6))
 for m in METHODS:
  curves=[]
  for s in data:
   h=hist[s,m];curves.append(h["dev_mse"])
   ax.plot(h["checkpoint_steps"],h["dev_mse"],color=COLORS[m],ls=STYLES[s],alpha=.3,lw=1)
  ax.plot(h["checkpoint_steps"],np.mean(curves,axis=0),color=COLORS[m],lw=2.8,label=LABELS[m])
 ax.set_title("外層訓練的目標：新任務更新一步後，整條曲線能否變好？")
 grid(ax,"外層 Adam 更新次數","驗證集一步後 MSE");ax.legend()
 save(fig,"04-learning-curves")
 # Test adaptation means and individual seeds.
 fig,ax=plt.subplots(figsize=(10,6));pos=np.arange(5)
 for m in METHODS:
  ys=np.array([ev[s,m,"test"]["mse"].mean(1) for s in data])
  for j,s in enumerate(data):ax.plot(pos,ys[j],color=COLORS[m],ls=STYLES[s],alpha=.32,lw=1)
  ax.errorbar(pos,ys.mean(0),yerr=ys.std(0,ddof=1),color=COLORS[m],marker="o",capsize=4,lw=2.5,label=LABELS[m])
 ax.set_xticks(pos,[str(t) for t in ADAPT_STEPS]);ax.set_title("固定同一批 10 個支援點，繼續更新會怎樣？")
 grid(ax,"適應步數","測試任務整條曲線 MSE");ax.legend()
 save(fig,"05-adaptation")
 # Selection versus final.
 fig,ax=plt.subplots(figsize=(10,6));wid=.34
 selected=[];final=[]
 for m in METHODS:
  selected.append([ev[s,m,"test"]["mse"][1].mean() for s in data])
  final.append([np.load(OUT/f"seed-{s}/{m}-final-test.npz")["mse"][1].mean() for s in data])
 selected=np.asarray(selected);final=np.asarray(final)
 ax.bar(np.arange(4)-wid/2,selected.mean(1),wid,color="#1f6f8b",label="依驗證集選的停點")
 ax.bar(np.arange(4)+wid/2,final.mean(1),wid,color="#b18f59",label="最後第 3,000 次更新")
 for j in range(4):
  ax.scatter(np.full(3,j-wid/2),selected[j],color="black",s=18,zorder=4)
  ax.scatter(np.full(3,j+wid/2),final[j],color="black",s=18,zorder=4)
 ax.set_xticks(range(4),[LABELS[m] for m in METHODS]);grid(ax,"","測試一步後 MSE")
 ax.set_title("以適應能力選模：共同訓練的較早停點表現較好");ax.legend()
 save(fig,"06-selected-final")
 # Support vs query losses through adaptation.
 fig,axs=plt.subplots(2,2,figsize=(12,8),sharex=True)
 for ax,m in zip(axs.flat,METHODS):
  support=np.array([ev[s,m,"test"]["support_mse"].mean(1) for s in data])
  query=np.array([ev[s,m,"test"]["mse"].mean(1) for s in data])
  ax.plot(pos,support.mean(0),marker="o",color=COLORS[m],label="支援點 MSE")
  ax.plot(pos,query.mean(0),marker="s",color=COLORS[m],ls="--",label="整條曲線 MSE")
  ax.set_title(LABELS[m]);ax.set_xticks(pos,[str(t) for t in ADAPT_STEPS]);grid(ax,"適應步數","MSE");ax.legend(fontsize=10)
 fig.suptitle("支援點誤差下降時，一起追蹤整條曲線",fontsize=18);fig.tight_layout()
 save(fig,"07-support-query-curves")
 # Fixed first three tasks.
 render_task_examples(data[17], {m:ev[17,m,"test"] for m in METHODS})
 # Paired per-task errors.
 fig,ax=plt.subplots(figsize=(7,7));paired=[]
 for s in data:
  px=ev[s,"pooled","test"]["mse"][1];my=ev[s,"maml","test"]["mse"][1]
  ax.scatter(px,my,s=13,alpha=.5,label=f"seed {s}")
  paired.append({"seed":s,"tasks":len(px),"maml_better_count":int(np.sum(my<px)),"median_ratio":float(np.median(my/px))})
 vals=np.concatenate([ev[s,m,"test"]["mse"][1] for s in data for m in ("pooled","maml")])
 lo=float(vals.min())*.75;hi=float(vals.max())*1.3
 ax.plot([lo,hi],[lo,hi],"k--",lw=1);ax.set_xscale("log");ax.set_yscale("log")
 ax.set_xlim(lo,hi);ax.set_ylim(lo,hi);ax.set_aspect("equal")
 grid(ax,"共同訓練：一步後 MSE","完整 MAML：一步後 MSE");ax.set_title("每個點都來自同一個新任務");ax.legend()
 save(fig,"11-paired-errors");report["paired_one_step"]=paired
 # Actual high-dimensional first chain rule.
 ff=np.load(OUT/"seed-17/maml-first-step.npz")
 gq=ff["query_gradient_at_adapted"];hv=ff["support_hvp_query"]
 gm=ff["full_meta_gradient"];gf=ff["first_order_meta_gradient"]
 fig,axs=plt.subplots(1,2,figsize=(12,5))
 axs[0].bar(np.arange(8)-.18,np.linalg.norm(gq,axis=1),.36,label="查詢梯度",color="#e29b24")
 axs[0].bar(np.arange(8)+.18,np.linalg.norm(.01*hv,axis=1),.36,label="α × 支援 Hessian–向量積",color="#1f6f8b")
 axs[0].set_xticks(range(8),[str(i+1) for i in range(8)]);grid(axs[0],"第一批的任務編號","向量 L2 norm");axs[0].legend(fontsize=9)
 axs[1].bar(["完整 MAML","FOMAML","兩者差"],[np.linalg.norm(gm),np.linalg.norm(gf),np.linalg.norm(gm-gf)],color=["#1f6f8b","#e29b24","#ad4d60"])
 grid(axs[1],"","8 任務平均梯度 L2 norm")
 fig.suptitle("實際 1,761 參數網路的第一步",fontsize=18);fig.tight_layout()
 save(fig,"12-gradient-chain")
 report["first_meta_gradient_cosine"]=float(gm@gf/(np.linalg.norm(gm)*np.linalg.norm(gf)))
 # Taylor remainder.
 fig,ax=plt.subplots(figsize=(9,6))
 for j,m in enumerate(("maml","fomaml","reptile2")):
  ax.loglog(mech["alpha"],mech["taylor_error_norm"][:,j],"o-",color=COLORS[m],label=LABELS[m])
 ax.loglog(mech["alpha"],mech["alpha"]**2,ls="--",color="black",label="α² 參考斜率")
 ax.set_title("縮小內層步長，兩步展開的剩餘誤差按二次速度下降")
 grid(ax,"內層步長 α","梯度向量誤差 L2 norm");ax.legend()
 save(fig,"13-taylor-errors")
 # Adagrad gradient comparison.
 fig,ax=plt.subplots(figsize=(11,5));ix=np.arange(10)
 for delta,key,label,col in [(-.25,"full","完整計算圖","#1f6f8b"),(0,"first_order","只保留參數直通路徑","#e29b24"),(.25,"stop_accumulator","切斷累積平方梯度","#ad4d60")]:
  ax.bar(ix+delta,mech["adagrad_"+key+"_gradient"],.25,label=label,color=col)
 ax.set_xticks(ix);grid(ax,"小型網路參數索引","查詢損失對初始參數的梯度")
 ax.set_title("五步 Adagrad：累積平方梯度也影響外層導數");ax.legend(fontsize=10)
 save(fig,"14-adagrad-gradient")
 fig,axs=plt.subplots(1,2,figsize=(12,5))
 for j in [0,3,6,9]:
  axs[0].plot(range(6),mech["adagrad_full_accumulator"][:,j],"o-",label=f"參數 {j}")
 axs[1].plot(range(1,6),mech["adagrad_full_query_loss"],"o-",color="#1f6f8b")
 grid(axs[0],"內層步數","累積梯度平方");axs[0].legend();grid(axs[1],"內層步數","查詢 MSE")
 fig.suptitle("同一條更新路徑：分母持續累積，查詢答案逐步改變",fontsize=18);fig.tight_layout()
 save(fig,"15-adagrad-accumulator")
 # MSL and explicit ReLU Hessian.
 fig,axs=plt.subplots(1,2,figsize=(12,5))
 axs[0].plot(range(6),mech["msl_query_loss"],"o-",color="#1f6f8b");grid(axs[0],"內層步數（0 表示尚未更新）","查詢 MSE")
 axs[1].bar(ix-.18,mech["msl_gradient"],.36,label="六個停點平均",color="#1f6f8b")
 axs[1].bar(ix+.18,mech["final_only_gradient"],.36,label="只計最後停點",color="#e29b24")
 grid(axs[1],"參數索引","外層梯度");axs[1].legend()
 fig.suptitle("Multi-step loss 把沿途的答案也放進目標",fontsize=18);fig.tight_layout()
 save(fig,"16-multi-step-loss")
 fig,ax=plt.subplots(figsize=(6,5));im=ax.imshow(mech["relu_hessian"],cmap="Blues",vmin=0,vmax=2)
 for i in range(2):
  for j in range(2):ax.text(j,i,f"{mech['relu_hessian'][i,j]:g}",ha="center",va="center",fontsize=28,color="white" if mech["relu_hessian"][i,j]>1.2 else "black")
 ax.set_xticks([0,1],["w₁","w₂"]);ax.set_yticks([0,1],["w₁","w₂"]);ax.set_title("½[w₂ ReLU(w₁)]² 在 (1,1) 的 Hessian")
 fig.colorbar(im,ax=ax,fraction=.046);save(fig,"17-relu-hessian")
 # Validation before/after one update for pooled checkpoints.
 fig,axs=plt.subplots(1,3,figsize=(14,4.5),sharey=True)
 for ax,s in zip(axs,data):
  dd=data[s];hh=hist[s,"pooled"];xx=tensor(dd["dev_query_x"]);yy=tensor(dd["dev_query_y"])
  zeros=[]
  for ww in hh["checkpoint_weights"]:
   with torch.no_grad():pp=forward(tensor(ww)[None,:].repeat(len(xx),1),xx);zeros.append(float(((pp-yy)**2).mean()))
  arrays[f"pooled_s{s}_dev_before"]=np.asarray(zeros)
  ax.plot(hh["checkpoint_steps"],zeros,label="尚未適應",color="#607b55")
  ax.plot(hh["checkpoint_steps"],hh["dev_mse"],label="適應一步",color="#ad4d60")
  chosen=int(hh["checkpoint_steps"][np.argmin(hh["dev_mse"])])
  ax.axvline(chosen,ls=":",color="black",label=f"選定 {chosen} 次")
  ax.set_title(f"seed {s}");grid(ax,"外層更新次數","驗證 MSE");ax.legend(fontsize=9)
 fig.suptitle("共同訓練：直接預測與快速適應使用不同的評分目標",fontsize=17);fig.tight_layout()
 save(fig,"18-pooled-selection")
 np.savez_compressed(OUT/"analysis.npz",**arrays)
 (OUT/"analysis.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
 index=[]
 from PIL import Image
 for p in sorted(FIG.glob("*.png")):
  im=Image.open(p);index.append({"path":str(p.relative_to(ROOT)).replace(chr(92),"/"),"width":im.width,"height":im.height})
 (OUT/"figure-index.json").write_text(json.dumps(index,ensure_ascii=False,indent=2),encoding="utf8")
 print(json.dumps({"figures":len(index),"analysis":report}),flush=True)
if __name__=="__main__":main()
