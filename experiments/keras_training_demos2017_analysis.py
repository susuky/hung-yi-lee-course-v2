"""Read fixed Keras demo runs, calculate diagnostics, and draw the lesson's figures."""
import os
os.environ["KERAS_BACKEND"]="torch"
os.environ["OMP_NUM_THREADS"]="1";os.environ["MKL_NUM_THREADS"]="1"
from pathlib import Path
import json,sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import torch,keras
sys.path.insert(0,str(Path(__file__).resolve().parent))
import keras_training_demos2017 as m
torch.set_num_threads(1)
OUT=m.OUT;ASSET=m.ROOT/"assets/diagrams/keras-training-demos-2017"
ASSET.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({"font.family":["Microsoft JhengHei","DejaVu Sans"],"mathtext.fontset":"dejavusans","mathtext.default":"it","mathtext.fallback":"cm","axes.unicode_minus":False,"font.size":12,"axes.titlesize":15,"axes.labelsize":12,"figure.facecolor":"white","axes.spines.top":False,"axes.spines.right":False,"savefig.facecolor":"white"})
COLORS=["#2573a6","#d45b20","#238366","#8454a5","#b83f67","#6c737a"]
manifest=[]
def read(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def save(fig,name,caption):
 from matplotlib.ticker import FuncFormatter, NullFormatter
 for axis in fig.axes:
  if axis.get_yscale()=="log":
   axis.yaxis.set_major_formatter(FuncFormatter(lambda value,pos: f"{value:.2g}"))
   axis.yaxis.set_minor_formatter(NullFormatter())
  if axis.get_xscale()=="log":
   axis.xaxis.set_major_formatter(FuncFormatter(lambda value,pos: f"{value:.2g}"))
   axis.xaxis.set_minor_formatter(NullFormatter())
 fig.savefig(ASSET/(name+".png"),dpi=120,bbox_inches="tight")
 from PIL import Image
 w,h=Image.open(ASSET/(name+".png")).size
 manifest.append({"id":name,"path":str((ASSET/(name+".png")).relative_to(m.ROOT)).replace("\\","/"),"width":w,"height":h,"caption":caption})
 plt.close(fig)
def axes(n=2,figsize=(12,5.2)):
 fig,axs=plt.subplots(1,n,figsize=figsize,layout="constrained")
 return fig,np.atleast_1d(axs)
def acc(x):return 100*x["accuracy"] if x["accuracy"] is not None else np.nan
def curve(r,split="train",field="ce"):return np.array([v[split][field] if v[split][field] is not None else np.nan for v in r["history"]])
def epoch(r):return np.arange(1,len(r["history"])+1)
def softmax(z):
 zz=z.astype("float64");zz-=zz.max(-1,keepdims=True);a=np.exp(zz);return a/a.sum(-1,keepdims=True)
def aggregate(ax,ids,label,color,split,field,mult=1):
 rr=[R[k] for k in ids];v=np.stack([curve(r,split,field)*mult for r in rr]);x=epoch(rr[0])
 for y in v:ax.plot(x,y,color=color,alpha=.2,lw=1)
 ax.plot(x,v.mean(0),color=color,label=label,lw=2.5)
 ax.fill_between(x,v.min(0),v.max(0),color=color,alpha=.10)
def main():
 global R
 mn=read(OUT/"mnist-results.json");fz=read(OUT/"fizz-results.json");fu=read(OUT/"followup/results.json")
 if len(mn["runs"])!=22:raise RuntimeError("Wait for the original 22-run MNIST process to finish.")
 R={r["config"]["id"]:r for r in mn["runs"]+fz["runs"]+fu["runs"]}
 with np.load(m.MNIST) as raw:
  train_img=raw["x_train"][:10000].copy();train_labels=raw["y_train"][:10000].copy();test_img=raw["x_test"].copy();test_labels=raw["y_test"].copy()
 X=train_img.reshape(-1,784).astype("float32")/255.;Y=np.eye(10,dtype="float32")[train_labels]
 XE=test_img.reshape(-1,784).astype("float32")/255.;YE=np.eye(10,dtype="float32")[test_labels]
 noise=np.load(OUT/"mnist-inputs.npz")["noise"]
 diagnostic={"environment":m.ENV,"models":[],"roundtrip":[],"clipping":{}}
 for rid,r in R.items():
  q=m.ROOT/r["array_file"]
  with np.load(q) as a:
   layer=[]
   for i in range(len(r["config"]["hidden"])+1):
    key=f"first_dense_{i}_preactivation"
    if key not in a:continue
    z=a[key];g=a[f"first_grad_p{2*i}"];w=a[f"initial_p{2*i}"];ww=a[f"first_after_p{2*i}"]
    layer.append({"layer":i+1,"shape":list(w.shape),"gradient_norm":float(np.linalg.norm(g.astype("float64"))),"weight_norm":float(np.linalg.norm(w.astype("float64"))),"update_norm":float(np.linalg.norm((ww-w).astype("float64"))),"preactivation_min":float(z.min()),"preactivation_max":float(z.max()),"preactivation_rms":float(np.sqrt(np.mean(z.astype("float64")**2))),"sigmoid_abs_gt5_fraction":float((np.abs(z)>5).mean()),"relu_nonpositive_fraction":float((z<=0).mean())})
   rec={"id":rid,"parameter_count":r["parameter_count"],"updates":r["updates"],"first_layers":layer}
   if "final_test_logits" in a:
    z=a["final_test_logits"];p=softmax(z) if np.isfinite(z).all() else z
    rec["test_confusion"]=np.bincount(test_labels*10+z.argmax(1),minlength=100).reshape(10,10).tolist() if z.shape==(10000,10) and np.isfinite(z).all() else None
    rec["target_probability_below_epsilon"]=int((p[np.arange(len(z)),test_labels]<1e-7).sum()) if z.shape==(10000,10) and np.isfinite(z).all() else None
    if rid.startswith("fizz"):
     target=np.load(OUT/"fizz-inputs.npz")["test_y"].argmax(1);pred=z.argmax(1);nums=np.arange(1,101)
     rec["test_wrong_numbers"]=nums[pred!=target].tolist()
     rec["test_confusion"]=np.bincount(target*4+pred,minlength=16).reshape(4,4).tolist()
     rec["test_predictions"]=pred.tolist()
   diagnostic["models"].append(rec)
 # Reload real .keras models; compare the same examples against the retained final logits.
 for rid in ["sigmoid689-mse-s17","sigmoid689-ce-s17","relu689-adam-s17","relu689-adam-drop07-s17","fizz-h100-s17","fizz-h1000-s17"]:
  r=R[rid];model=keras.models.load_model(m.ROOT/r["model_file"])
  xx=XE[:200] if not rid.startswith("fizz") else np.load(OUT/"fizz-inputs.npz")["test_x"]
  with torch.no_grad():p=m.nparr(model(xx,training=False))
  with np.load(m.ROOT/r["array_file"]) as a:expect=softmax(a["final_test_logits"][:len(xx)])
  diagnostic["roundtrip"].append({"id":rid,"examples":len(xx),"max_probability_difference":float(np.max(np.abs(p-expect))),"same_predictions":bool(np.array_equal(p.argmax(1),expect.argmax(1))),"optimizer_iterations":int(m.nparr(model.optimizer.iterations)),"saved_updates":r["updates"]})
 # Current installed API: softmax probabilities are clipped before the logarithm.
 clipping_rows=[]
 for v in [-50.,-25.,-20.,-15.,-10.,0.,10.]:
  z=torch.tensor([[v]+[0.]*9],dtype=torch.float64,requires_grad=True);y=torch.tensor([[1.]+[0.]*9],dtype=torch.float64)
  p=torch.softmax(z,-1)
  lc=keras.losses.CategoricalCrossentropy(dtype="float64")(y,p)
  gc=torch.autograd.grad(lc,z,retain_graph=True)[0]
  ls=keras.losses.CategoricalCrossentropy(from_logits=True,dtype="float64")(y,z)
  gs=torch.autograd.grad(ls,z)[0]
  clipping_rows.append({"target_logit":v,"target_probability":float(p[0,0].detach()),"probability_api_loss":float(lc.detach()),"stable_logit_loss":float(ls.detach()),"probability_gradient":gc.detach().numpy().tolist()[0],"stable_gradient":gs.detach().numpy().tolist()[0]})
 diagnostic["clipping"]["toy"]=clipping_rows
 for rid in ["sigmoid689-ce-b1-s17","relu689-d13-raw-s17"]:
  r=R[rid]
  if r["status"]!="completed":continue
  model=keras.models.load_model(m.ROOT/r["model_file"]);xx=X[:100]*(255 if r["config"].get("raw") else 1)
  h=torch.tensor(xx)
  for lay in model.layers[:-1]:h=lay(h,training=False)
  last=model.layers[-1];z=h@last.kernel.value+last.bias.value;p=torch.softmax(z,-1);y=torch.tensor(Y[:100])
  lp=keras.losses.CategoricalCrossentropy()(y,p);ls=keras.losses.CategoricalCrossentropy(from_logits=True)(y,z)
  gp=torch.autograd.grad(lp,z,retain_graph=True)[0];gs=torch.autograd.grad(ls,z)[0]
  diagnostic["clipping"][rid]={"sample":"first 100 training images","probability_api_ce":float(lp.detach()),"stable_logit_ce":float(ls.detach()),"probability_logit_gradient_norm":float(torch.linalg.vector_norm(gp)),"stable_logit_gradient_norm":float(torch.linalg.vector_norm(gs)),"targets_below_epsilon":int((p[torch.arange(100),torch.tensor(train_labels[:100],dtype=torch.long)]<1e-7).sum()),"n":100}
 m.write_json(OUT/"diagnostics.json",diagnostic)
 D={v["id"]:v for v in diagnostic["models"]}
 mech=read(OUT/"followup/mechanisms.json");ma=np.load(OUT/"followup/mechanisms.npz")
 # 01: arrays
 fig,ax=plt.subplots(2,5,figsize=(12,5),layout="constrained")
 for j,k in enumerate([0,1,2,3,4]):
  ax[0,j].imshow(train_img[k],cmap="gray",vmin=0,vmax=255);ax[0,j].set_title(f"標籤 {train_labels[k]} · 28×28");ax[0,j].axis("off")
  ax[1,j].imshow(X[k].reshape(28,28),cmap="gray",vmin=0,vmax=1);ax[1,j].set_title(f"÷255：[{X[k].min():.0f}, {X[k].max():.3f}]");ax[1,j].axis("off")
 fig.suptitle("同一張影像：換數值尺度，像素排列保留")
 save(fig,"01-mnist-arrays","MNIST 前五張訓練影像；上排 uint8 像素、下排除以255後的float32，顯示各自對應色階。")
 fig,ax=axes(1)
 ids=["sigmoid633-mse-s17","sigmoid689-mse-s17","sigmoid689-d13-mse-s17"]
 labels=["633 × 3 個隱藏層","689 × 3 個隱藏層","689 × 13 個隱藏層"]
 vals=[R[i]["parameter_count"] for i in ids];ax[0].barh(labels,vals,color=COLORS[:3])
 for j,v in enumerate(vals):ax[0].text(v,j,f"  {v:,}",va="center")
 ax[0].set_xlim(0,max(vals)*1.25);ax[0].set_xlabel("可訓練參數（包含每層 bias）");ax[0].set_title("加寬與加深各增加了多少參數？")
 save(fig,"02-parameter-counts","由實際 Keras 模型 count_params 計得；十三層來自原先三層加上迴圈十層。")
 fig,ax=axes()
 v=ma["loss_curve"];ax[0].plot(v[:,0],np.abs(v[:,4]),label="交叉熵",color=COLORS[0]);ax[0].plot(v[:,0],np.abs(v[:,5]),label="平均 MSE",color=COLORS[1]);ax[0].set_yscale("log");ax[0].set_xlabel("正確類別 logit；其他九類固定 0");ax[0].set_ylabel("|對正確 logit 的導數|");ax[0].legend()
 x=np.arange(10);ax[1].bar(x-.18,ma["uniform_ce_gradient"],.36,label="CE");ax[1].bar(x+.18,ma["uniform_mse_gradient"],.36,label="平均 MSE");ax[1].set_xticks(x);ax[1].set_xlabel("類別（正解為 0）");ax[1].set_ylabel("導數");ax[1].set_title("全部機率 0.1 時：MSE梯度 = CE梯度 ÷ 50");ax[1].legend()
 save(fig,"03-loss-gradients","直接以 softmax Jacobian 計算兩個目標的導數。MSE 對十個類別取平均；圖中的 CE 使用未裁切的精確 logit 公式。")
 fig,ax=axes()
 for name,label,col in [("sigmoid689-mse","平均 MSE",COLORS[1]),("sigmoid689-ce","交叉熵",COLORS[0])]:
  ids=[f"{name}-s{s}" for s in [17,31,59]]
  aggregate(ax[0],ids,label,col,"train","ce");aggregate(ax[1],ids,label,col,"validation","accuracy",100)
 for aa in ax:aa.set_xlabel("完整訓練輪數");aa.legend();aa.grid(alpha=.15)
 ax[0].set_ylabel("同一尺度重算的訓練 CE");ax[1].set_ylabel("乾淨驗證集正確率（%）")
 save(fig,"04-mse-versus-ce","三個seed各有相同初始化與資料順序的MSE／CE配對；粗線為三組平均，淡線與陰影表示實際三組及最小至最大範圍。")
 fig,ax=axes()
 ids=["sigmoid689-mse-s17","sigmoid689-ce-s17","sigmoid689-mse-lr5-s17"];labels=["MSE · lr 0.1","CE · lr 0.1","MSE · lr 5"]
 for rid,label,col in zip(ids,labels,COLORS):ax[0].plot(epoch(R[rid]),curve(R[rid]),label=label,color=col)
 ax[0].set_yscale("log");ax[0].set_xlabel("輪數");ax[0].set_ylabel("訓練 CE（對數軸）");ax[0].legend()
 vals=[acc(R[i]["evaluations"]["final_test"]) for i in ids];ax[1].bar(labels,vals,color=COLORS[:3])
 for i,v in enumerate(vals):ax[1].text(i,v+1,f"{v:.2f}%",ha="center")
 ax[1].set_ylim(0,105);ax[1].set_ylabel("固定第20輪測試正確率（%）")
 save(fig,"05-loss-scale-followup","預先固定的 lr×50 追問仍使用原始初始化／批次；本次 MSE lr5 走向高度飽和的分類器，並未重現CE軌跡。")
 fig,ax=axes()
 ids=["sigmoid689-ce-s17","sigmoid689-ce-b10000-s17","sigmoid689-ce-b1-s17","sigmoid689-ce-b100-budget20-s17"]
 labels=["b100\n20輪","b10000\n20輪","b1\n1輪","b100\n20次更新"]
 updates=[R[i]["updates"] for i in ids];vals=[acc(R[i]["evaluations"].get("final_test",R[i]["evaluations"].get("test"))) for i in ids]
 ax[0].bar(labels,updates,color=COLORS[:4]);ax[0].set_yscale("log");ax[0].set_ylabel("實際 optimizer 更新數（對數軸）")
 for i,v in enumerate(updates):ax[0].text(i,v*1.12,f"{v:,}",ha="center")
 ax[0].set_ylim(10,20000);ax[1].bar(labels,vals,color=COLORS[:4]);ax[1].set_ylim(0,105);ax[1].set_ylabel("測試正確率（%）")
 for i,v in enumerate(vals):ax[1].text(i,v+1,f"{v:.2f}",ha="center")
 save(fig,"06-batch-budgets","學習率均0.1。前三組重現影片中的不同batch操作；第四組固定20次更新，和b10000的20次一起檢視更新預算。")
 fig,ax=axes()
 ids=["sigmoid689-ce-s17","sigmoid689-d13-ce-s17","relu689-d13-ce-s17"];labels=["3層 sigmoid","13層 sigmoid","13層 ReLU"]
 for rid,label,col in zip(ids,labels,COLORS):
  ax[0].plot(epoch(R[rid]),curve(R[rid]),label=label,color=col);ax[1].plot(epoch(R[rid]),100*curve(R[rid],"validation","accuracy"),label=label,color=col)
 for aa in ax:aa.set_xlabel("輪數");aa.legend()
 ax[0].set_ylabel("訓練 CE");ax[1].set_ylabel("乾淨驗證正確率（%）")
 save(fig,"07-depth-and-activation","seed17，三組都用CE與SGD0.1；十三層sigmoid和十三層ReLU的尺寸、初始化、批次相同。")
 fig,ax=axes()
 for rid,label,col in zip(ids,labels,COLORS):
  g=D[rid]["first_layers"];xx=np.arange(1,len(g)+1)
  ax[0].plot(xx,[v["gradient_norm"] for v in g],"o-",label=label,color=col)
  ax[1].plot(xx,[v["preactivation_rms"] for v in g],"o-",label=label,color=col)
 ax[0].set_yscale("log");ax[1].set_yscale("log")
 for aa in ax:aa.set_xlabel("Dense層（包含最後分類層）");aa.legend()
 ax[0].set_ylabel("第一批 kernel 梯度的 Frobenius norm");ax[1].set_ylabel("第一批 preactivation RMS")
 save(fig,"08-first-layer-gradients","所有數字取自真正第一批前向與反向傳播，沒有重訓；梯度圖將各層kernel分開，不含bias。")
 fig,ax=axes()
 for rid,label,col in [("relu689-d13-ce-s17","÷255",COLORS[0]),("relu689-d13-raw-s17","原始0–255",COLORS[1])]:
  ax[0].plot(epoch(R[rid]),curve(R[rid]),"o-",label=label,color=col)
  gg=D[rid]["first_layers"];ax[1].plot(np.arange(1,len(gg)+1),[g["gradient_norm"] for g in gg],"o-",label=label,color=col)
 ax[0].set_yscale("symlog",linthresh=1);ax[0].set_xlabel("觀察到的輪次");ax[0].set_ylabel("訓練CE（symlog）")
 ax[1].set_yscale("log");ax[1].set_xlabel("Dense層");ax[1].set_ylabel("第一批 kernel 梯度 norm")
 for aa in ax:aa.legend()
 save(fig,"09-raw-input-scale","只更動輸入是否除以255；原始像素組以實際保留的訓練終點及非有限狀態為準。")
 fig,ax=axes()
 sc=mech["input_scaling"]
 for j,(vv,title,ys) in enumerate([([1,255],"權重座標的梯度","相對於正規化座標"),([1,65025],"同一學習率的一次函數改變","相對於正規化座標")]):
  ax[j].bar(["x, W","255x, W/255"],vv,color=COLORS[:2]);ax[j].set_yscale("log");ax[j].set_title(title);ax[j].set_ylabel(ys)
  for k,v in enumerate(vv):ax[j].text(k,v*1.15,f"{v:,}×",ha="center")
  ax[j].set_ylim(.7,max(vv)*3)
 save(fig,"10-input-coordinate-example","固定線性層的精確算例：同一初始函數以兩種輸入／權重座標表示；權重梯度放大255倍，同學習率的輸出變化放大255²倍。")
 fig,ax=axes()
 for name,label,col in [("relu689-sgd","SGD0.1",COLORS[0]),("relu689-adam","Adam0.001",COLORS[1])]:
  ii=[f"{name}-s{s}" for s in [17,31,59]]
  aggregate(ax[0],ii,label,col,"train","ce");aggregate(ax[1],ii,label,col,"validation","accuracy",100)
 for aa in ax:aa.set_xlabel("輪數");aa.legend()
 ax[0].set_ylabel("訓練CE");ax[1].set_ylabel("乾淨驗證正確率（%）")
 save(fig,"11-sgd-and-adam","三個seed的3×689 ReLU配對；這個比較同時包含影片採用的SGD0.1與Adam0.001設定。")
 fig,ax=axes()
 for rid,label,col in [("relu689-sgd-s17","SGD0.1",COLORS[0]),("relu689-adam-s17","Adam0.001",COLORS[1])]:
  gg=D[rid]["first_layers"];x=np.arange(1,len(gg)+1)
  ax[0].plot(x,[g["gradient_norm"] for g in gg],"o-",label=label,color=col);ax[1].plot(x,[g["update_norm"] for g in gg],"o-",label=label,color=col)
 from matplotlib.ticker import FixedLocator
 for aa in ax:aa.set_yscale("log");aa.set_xlabel("Dense層");aa.legend()
 ax[0].yaxis.set_major_locator(FixedLocator([.35,.4,.45,.5,.55,.6,.65]))
 ax[1].yaxis.set_major_locator(FixedLocator([.02,.05,.1,.2,.5,1]))
 ax[0].set_ylabel("第一批kernel梯度norm");ax[1].set_ylabel("第一步kernel實際位移norm")
 save(fig,"12-adam-first-update","配對模型的第一批梯度相同；保存的權重位移顯示兩個optimizer如何使用同一梯度。")
 fig,ax=plt.subplots(4,5,figsize=(11.5,8),layout="constrained")
 for i,sigma in enumerate([0,.25,.5,1.]):
  for j in range(5):
   x=(XE[j]+sigma*noise[j]).reshape(28,28);ax[i,j].imshow(x,cmap="gray",vmin=0,vmax=1);ax[i,j].set_xticks([]);ax[i,j].set_yticks([])
   ax[i,j].set_title(f"{x.min():.2f}～{x.max():.2f}",fontsize=10)
   if j==0:ax[i,j].set_ylabel(f"σ = {sigma}",fontsize=14)
 fig.suptitle("顯示色階固定0–1；模型輸入保留超出範圍的值")
 save(fig,"13-noise-examples","同一組測試影像／同一組標準常態雜訊，依列乘以不同sigma；圖片顯示黑白端點飽和，實際送模型的數字沒有clip。")
 fig,ax=axes(1)
 for name,label,col in [("relu689-sgd","SGD",COLORS[0]),("relu689-adam","Adam",COLORS[1]),("relu689-adam-drop07","Adam＋Dropout0.7",COLORS[2])]:
  yy=[]
  for seed in [17,31,59]:
   r=R[f"{name}-s{seed}"];yy.append([acc(r["evaluations"]["final_test"])]+[acc(r["noise_evaluations"][str(v)]) for v in [.25,.5,1.]])
  yy=np.array(yy);xx=[0,.25,.5,1.]
  ax[0].plot(xx,yy.mean(0),"o-",lw=2.5,label=label,color=col);ax[0].fill_between(xx,yy.min(0),yy.max(0),color=col,alpha=.13)
 ax[0].set_xlabel("測試加入的高斯雜訊σ（除以255之後）");ax[0].set_ylabel("測試正確率（%）");ax[0].set_ylim(0,101);ax[0].legend()
 save(fig,"14-noise-accuracy","固定第20輪權重；每種設定的三個seed取平均與min–max，乾淨測試點σ=0和雜訊測試使用同一萬張影像。")
 fig,ax=axes()
 r=R["relu689-adam-drop07-s17"];x=epoch(r)
 ax[0].plot(x,[100*h["online_accuracy"] for h in r["history"]],label="訓練中累積（Dropout開啟）",color=COLORS[0]);ax[0].plot(x,100*curve(r,"train","accuracy"),label="輪末固定權重（Dropout關閉）",color=COLORS[1]);ax[0].plot(x,100*curve(r,"validation","accuracy"),label="輪末乾淨驗證（關閉）",color=COLORS[2]);ax[0].legend(loc="lower right");ax[0].set_xlabel("輪數");ax[0].set_ylabel("正確率（%）")
 ax[1].imshow(ma["dropout_training"][:20],cmap="Blues",vmin=0,vmax=1/.3,aspect="auto");ax[1].set_xlabel("5個輸入單元");ax[1].set_ylabel("20次獨立遮罩");ax[1].set_title("輸入全為1：留下來的值=3.333")
 save(fig,"15-dropout-modes","左邊同一個模型的三種評估狀態；右邊是實際Keras Dropout(.7)呼叫的前20個遮罩，trainable=False時training=True依然會抽遮罩。")
 fig,ax=axes()
 dr=mech["dropout"];labels=["00","01","10","11"]
 ax[0].bar(labels,dr["mass"],color=COLORS[0]);ax[0].set_ylim(0,.6);ax[0].set_ylabel("兩個保留mask的機率");ax[0].set_xlabel("兩單元保留狀態")
 vals=[dr["mean_probability"],dr["inference_probability"]];ax[1].bar(["四個遮罩機率加權","關掉Dropout一次前向"],vals,color=COLORS[1:3]);ax[1].set_ylim(0,1);ax[1].set_ylabel("sigmoid輸出")
 for i,v in enumerate(vals):ax[1].text(i,v+.025,f"{v:.6f}",ha="center")
 save(fig,"16-dropout-averaging","精確列舉兩單元的四個遮罩。平均activation與未遮罩activation相等；穿過sigmoid後，機率加權平均和單次前向分別約.558861、.668188。")
 fig,ax=axes()
 ids=[f"{s}-s17" for s in ["sigmoid689-mse","sigmoid689-ce","relu689-sgd","relu689-adam","relu689-adam-drop07"]];labels=["MSE","CE","ReLU SGD","ReLU Adam","Adam Dropout"]
 ax[0].bar(labels,[R[i]["selection"]["epoch"] for i in ids],color=COLORS[:5]);ax[0].set_ylabel("最小乾淨驗證CE的輪數");ax[0].set_ylim(0,21);ax[0].tick_params(axis="x",rotation=20)
 xx=np.arange(len(ids));ax[1].bar(xx-.18,[acc(R[i]["evaluations"]["final_test"]) for i in ids],.36,label="第20輪");ax[1].bar(xx+.18,[acc(R[i]["evaluations"]["selected_test"]) for i in ids],.36,label="驗證選定輪");ax[1].set_xticks(xx,labels,rotation=20);ax[1].set_ylabel("測試正確率（%）");ax[1].set_ylim(0,101);ax[1].legend()
 save(fig,"17-validation-selection","seed17，先由乾淨驗證CE挑輪數，再列兩種固定規則的測試結果；選定輪與固定第20輪分開保存。")
 fig,ax=plt.subplots(1,3,figsize=(13,4.5),layout="constrained")
 for aa,rid,title in zip(ax,["sigmoid689-mse-s17","sigmoid689-ce-s17","relu689-adam-s17"],["MSE","CE","ReLU＋Adam"]):
  cm=np.array(D[rid]["test_confusion"]);im=aa.imshow(cm,cmap="Blues",vmin=0,vmax=1200);aa.set_xticks(range(10));aa.set_yticks(range(10));aa.set_xlabel("預測");aa.set_ylabel("正解");aa.set_title(title)
 fig.colorbar(im,ax=list(ax),label="影像數")
 save(fig,"18-mnist-confusions","一萬張官方測試影像，固定第20輪；每列正解、每欄預測，三圖使用相同色階。")
 with np.load(m.ROOT/R["relu689-adam-s17"]["array_file"]) as a:p=softmax(a["final_test_logits"]);pred=p.argmax(1)
 bad=np.flatnonzero(pred!=test_labels)[:8]
 fig,ax=plt.subplots(2,4,figsize=(11,6),layout="constrained")
 for aa,i in zip(ax.flat,bad):aa.imshow(test_img[i],cmap="gray");aa.axis("off");aa.set_title(f"index {i}：{test_labels[i]}→{pred[i]}\n預測機率 {p[i,pred[i]]:.3f}",fontsize=12)
 save(fig,"19-mnist-wrong-examples","ReLU＋Adam seed17固定第20輪，按測試原始index取前八個錯例；每圖直接列正解、預測與預測類別機率。")
 nums=np.array([1,3,5,15,101,1023,1025]);bits=(nums[:,None]>>np.arange(10))&1
 fig,ax=axes(1,figsize=(12,4.8));ax[0].imshow(bits,cmap="Blues",vmin=0,vmax=1,aspect="auto");ax[0].set_xticks(range(10),[f"2^{i}" for i in range(10)]);ax[0].set_yticks(range(len(nums)),[str(v) for v in nums]);ax[0].set_xlabel("低位放左邊的10-bit編碼")
 for i in range(len(nums)):
  for j in range(10):ax[0].text(j,i,str(bits[i,j]),ha="center",va="center",color="white" if bits[i,j] else "#18364c")
 save(fig,"20-fizz-binary","直接由位移與AND運算產生；101=1+4+32+64，1與1025在只保留10個低位時輸入相同。")
 fig,ax=axes()
 for h,col in [(100,COLORS[0]),(1000,COLORS[1])]:
  ids=[f"fizz-h{h}-s{s}" for s in [17,31,59]]
  aggregate(ax[0],ids,f"{h}個隱藏單元",col,"train","ce");aggregate(ax[1],ids,f"{h}個隱藏單元",col,"train","accuracy",100)
 for aa in ax:aa.set_xlabel("輪數（每輪45次更新）");aa.legend()
 ax[0].set_ylabel("訓練CE");ax[1].set_ylabel("訓練正確率（%）")
 save(fig,"21-fizz-training","900個訓練整數、batch20、100輪，三個seed；粗線平均，陰影min–max，每組均4500次更新。")
 fig,ax=axes()
 for j,(split,title) in enumerate([("final_test","1–100：100個數"),("final_extension","1001–1023：23個數")]):
  xx=np.arange(3)
  for k,h in enumerate([100,1000]):
   vv=[acc(R[f"fizz-h{h}-s{s}"]["evaluations"][split]) for s in [17,31,59]]
   ax[j].bar(xx+(k-.5)*.35,vv,.35,label=f"隱藏{h}",color=COLORS[k])
   for x,v in zip(xx+(k-.5)*.35,vv):ax[j].text(x,v+1,f"{v:.1f}",ha="center",fontsize=10)
  ax[j].set_xticks(xx,["seed17","seed31","seed59"]);ax[j].set_ylim(0,110);ax[j].set_title(title);ax[j].set_ylabel("正確率（%）");ax[j].legend(loc="lower right")
 save(fig,"22-fizz-heldout","所有組固定訓練100輪，測試數字不拿來挑epoch；延伸23數仍在10-bit可表示範圍內。")
 target=np.load(OUT/"fizz-inputs.npz")["test_y"].argmax(1);pr=np.array(D["fizz-h100-s17"]["test_predictions"]);err=(pr!=target).reshape(10,10)
 fig,ax=axes(1,figsize=(8,7));ax[0].imshow(err,cmap=matplotlib.colors.ListedColormap(["#d9eadf","#f3b8a8"]),vmin=0,vmax=1)
 for i in range(100):ax[0].text(i%10,i//10,str(i+1),ha="center",va="center",fontsize=12)
 ax[0].set_xticks([]);ax[0].set_yticks([]);ax[0].set_title("隱藏100、seed17：綠=對，橘=錯（固定100輪）")
 save(fig,"23-fizz-error-grid","依整數1至100排列全部測試結果，顏色由保存的argmax與算術標籤逐一比較。")
 fig,ax=axes()
 names=["數字","Fizz","Buzz","FizzBuzz"]
 for aa,h in zip(ax,[100,1000]):
  cm=np.array(D[f"fizz-h{h}-s17"]["test_confusion"]);aa.imshow(cm,cmap="Blues",vmin=0,vmax=53);aa.set_xticks(range(4),names,rotation=25);aa.set_yticks(range(4),names);aa.set_xlabel("預測");aa.set_ylabel("正解");aa.set_title(f"隱藏{h}")
  for i in range(4):
   for j in range(4):aa.text(j,i,str(cm[i,j]),ha="center",va="center",color="white" if cm[i,j]>30 else "#18364c")
 save(fig,"24-fizz-confusion","seed17固定100輪；100個測試數含53個普通數字、27個Fizz、14個Buzz、6個FizzBuzz。")
 fig,ax=axes();tt=diagnostic["clipping"]["toy"];xx=[t["target_logit"] for t in tt]
 ax[0].plot(xx,[t["stable_logit_loss"] for t in tt],"o-",label="直接從logits計CE");ax[0].plot(xx,[t["probability_api_loss"] for t in tt],"o-",label="先softmax再走機率API");ax[0].set_ylabel("CE")
 ax[1].plot(xx,[np.linalg.norm(t["stable_gradient"]) for t in tt],"o-",label="logits CE");ax[1].plot(xx,[np.linalg.norm(t["probability_gradient"]) for t in tt],"o-",label="機率裁切CE");ax[1].set_ylabel("對10個logits的梯度norm")
 for aa in ax:aa.set_xlabel("正確類別logit；其他九類=0");aa.legend()
 save(fig,"25-probability-clipping","實際呼叫本次Keras3.15.1 Torch backend的兩個CE介面；probability模式裁切至epsilon，低於門檻時對正確類別的梯度消失。")
 m.write_json(OUT/"figure-manifest.json",manifest)
 m.write_json(OUT/"summary.json",{"environment":m.ENV,"main_mnist_models":len(mn["runs"]),"fizz_models":len(fz["runs"]),"followup_models":len(fu["runs"]),"updates":sum(r["updates"] for r in R.values()),"figure_count":len(manifest),"models":[{"id":k,"status":r.get("status","completed"),"parameter_count":r["parameter_count"],"updates":r["updates"],"selection":r.get("selection"),"evaluations":r["evaluations"],"noise_evaluations":r.get("noise_evaluations")} for k,r in R.items()]})
 print("ANALYSIS_FINISHED",len(R),"models",len(manifest),"figures",flush=True)
if __name__=="__main__":main()
