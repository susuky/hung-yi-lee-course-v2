"""2016 Lecture 6: original forward pass and a 15-parameter classifier."""

# 準備運算
from pathlib import Path
import json, math
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
torch.set_default_dtype(torch.float64)
RESULTS = {}
print("PyTorch", torch.__version__, "| CPU float64")

# 同一個六神經元網路，換一個輸入
Ws = [np.array([[1.,-2.],[-1.,1.]]),
      np.array([[2.,-1.],[-2.,-1.]]),
      np.array([[3.,-1.],[-1.,4.]])]
bs = [np.array([1.,0.]), np.array([0.,0.]), np.array([-2.,2.])]
original=[]
for x0 in [[1.,-1.],[0.,0.]]:
    a=np.array(x0)
    row={"input":x0,"layers":[]}
    for W,b in zip(Ws,bs):
        z=W@a+b
        a=1/(1+np.exp(-z))
        row["layers"].append({"z":z.tolist(),"a":a.tolist()})
    original.append(row)
    print("input",x0)
    for i, layer in enumerate(row["layers"],1):
        print(i, "z",np.round(layer["z"],6),"a",np.round(layer["a"],6))
RESULTS["original_six_neurons"]={"parameters":18,"examples":original}

# 固定輸入順序與類別順序
image=np.zeros((16,16))
image[0,0]=1
image[0,1]=1
image[15,15]=1
x_pixels=image.reshape(-1)
classes10=["1","2","3","4","5","6","7","8","9","0"]
classes=["1","2","0"]
label_to_index={label:i for i,label in enumerate(classes)}
print("image / vector:", image.shape,x_pixels.shape)
print("ink indices:",np.flatnonzero(x_pixels).tolist())
print("ten-class digit 0 index:", classes10.index("0"))
print("three-class map:",label_to_index)
RESULTS["encoding"]={"image_shape":[16,16],"vector_shape":[256],
 "ink_indices":np.flatnonzero(x_pixels).tolist(),"classes10":classes10,"classes3":classes}

# 15 個參數的分類器
x=torch.tensor([1.,2.])
W1=torch.tensor([[1.,0.],[0.,1.]],requires_grad=True)
b1=torch.tensor([0.,0.],requires_grad=True)
W2=torch.tensor([[.5,-.25],[-.5,1.],[1.,-.5]],requires_grad=True)
b2=torch.tensor([0.,.5,-1.],requires_grad=True)
params={"W1":W1,"b1":b1,"W2":W2,"b2":b2}
initial={name:p.detach().clone() for name,p in params.items()}
h=torch.relu(W1@x+b1)
z=W2@h+b2
target=torch.tensor(label_to_index["1"],dtype=torch.long)
p=torch.softmax(z,dim=0)
loss=F.cross_entropy(z,target)
print("parameters:",sum(p.numel() for p in params.values()))
print("h:",h.detach().tolist())
print("logits:",z.detach().tolist())
print("p:",p.detach().numpy())
print("target index:",target.item(),"loss:",loss.item())
RESULTS["classifier"]={"parameters":15,"classes":classes,"x":x.tolist(),
 "target_label":"1","target_index":0,"initial":{n:v.tolist() for n,v in initial.items()},
 "h":h.detach().tolist(),"z":z.detach().tolist(),"p":p.detach().tolist(),"loss":loss.item()}

# softmax 的共同位移與交叉熵
shifted_prob=torch.softmax(z.detach()+1000,dim=0)
stable_loss=torch.logsumexp(z,dim=0)-z[target]
confidence=[.1,.7,.99]
confidence_losses=[-math.log(v) for v in confidence]
print("z+1000 probabilities:",shifted_prob.numpy())
print("logsumexp - selected logit:",stable_loss.item())
print("true-class probability / CE:",list(zip(confidence,confidence_losses)))
RESULTS["softmax"]={"shift":1000,"shifted_p":shifted_prob.tolist(),
 "logsumexp_loss":stable_loss.item(),"confidence":confidence,"losses":confidence_losses}

# 把誤差送回輸出層和特徵
onehot=F.one_hot(target,num_classes=3).to(torch.float64)
dz=p.detach()-onehot
dh=initial["W2"].T@dz
manual={"W2":torch.outer(dz,h.detach()),"b2":dz,
        "W1":torch.outer(dh,x),"b1":dh}
loss.backward()
autograd={name:v.grad.detach().clone() for name,v in params.items()}
print("dL/dz:",dz.numpy())
print("dL/dh:",dh.numpy())
for name in ["W2","b2","W1","b1"]:
    print(name,"gradient:",autograd[name].numpy())
max_difference=max((manual[n]-autograd[n]).abs().max().item() for n in manual)
print("manual/autograd max difference:",max_difference)
RESULTS["classifier"]["gradient"]={n:v.tolist() for n,v in autograd.items()}
RESULTS["classifier"]["dz"]=dz.tolist()
RESULTS["classifier"]["dh"]=dh.tolist()
RESULTS["classifier"]["manual_autograd_max_difference"]=max_difference

# 只調輸出層，或連特徵一起調
def forward_values(values,x):
    hidden=torch.relu(values["W1"]@x+values["b1"])
    logits=values["W2"]@hidden+values["b2"]
    probs=torch.softmax(logits,dim=0)
    return {"h":hidden.tolist(),"z":logits.tolist(),"p":probs.tolist(),
            "loss":F.cross_entropy(logits,target).item(),
            "prediction":classes[probs.argmax().item()]}
updates={}
eta=.1
for mode,changed in [("head_only",["W2","b2"]),("all",["W1","b1","W2","b2"])]:
    values={n:v.clone() for n,v in initial.items()}
    for name in changed:
        values[name]=values[name]-eta*autograd[name]
    row=forward_values(values,x)
    row["parameters"]={n:v.tolist() for n,v in values.items()}
    updates[mode]=row
    print(mode,"h",np.round(row["h"],6),"z",np.round(row["z"],6),
          "p",np.round(row["p"],6),"CE",round(row["loss"],6),"predict",row["prediction"])
RESULTS["classifier"]["eta"]=eta
RESULTS["classifier"]["updates"]=updates

# 兩筆資料共用一組參數
X=torch.tensor([[1.,2.],[2.,1.]])
Y=torch.tensor([label_to_index["1"],label_to_index["2"]],dtype=torch.long)
H=torch.relu(X@initial["W1"].T+initial["b1"])
Z=H@initial["W2"].T+initial["b2"]
per_item=F.cross_entropy(Z,Y,reduction="none")
print("batch logits:",Z.numpy())
print("per item:",per_item.numpy())
print("sum:",per_item.sum().item(),"mean:",per_item.mean().item())
RESULTS["batch"]={"X":X.tolist(),"target_indices":Y.tolist(),"logits":Z.tolist(),
 "losses":per_item.tolist(),"sum":per_item.sum().item(),"mean":per_item.mean().item()}

# 換類別順序時，一起換三件事
perm=torch.tensor([2,0,1])
new_classes=[classes[i] for i in perm]
new_z=z.detach()[perm]
new_target=torch.tensor(new_classes.index("1"),dtype=torch.long)
right=F.cross_entropy(new_z,new_target)
old_index_loss=F.cross_entropy(new_z,torch.tensor(0,dtype=torch.long))
print("new classes:",new_classes,"new logits:",new_z.tolist(),"target:",new_target.item())
print("same example CE:",right.item())
print("if target index stays 0, it selects digit",new_classes[0],"CE:",old_index_loss.item())
RESULTS["permutation"]={"classes":new_classes,"z":new_z.tolist(),"target":new_target.item(),
 "correct_loss":right.item(),"old_index_selects":new_classes[0],"old_index_loss":old_index_loss.item()}

# 參數預算與 Seide 2011 的同規模比較
def dense_parameters(widths):
    return sum((a+1)*b for a,b in zip(widths,widths[1:]))
digit_specs=[[256,32,10],[256,32,32,10],[256,2000,10],[256,2000,2000,10]]
digit_counts=[{"widths":v,"parameters":dense_parameters(v)} for v in digit_specs]
speech_specs={"1x4634":[429,4634,9304],"7x2048":[429]+[2048]*7+[9304],
              "5x2048":[429]+[2048]*5+[9304],"1x3772":[429,3772,9304],
              "1x16384":[429,16384,9304]}
speech_counts={name:dense_parameters(v) for name,v in speech_specs.items()}
print("digit parameter budgets:",digit_counts)
print("speech parameter counts (including biases):",speech_counts)
print("22.4 -> 17.1: percentage points",22.4-17.1,
      "relative reduction",(22.4-17.1)/22.4*100)
RESULTS["parameters"]={"digit":digit_counts,"speech":speech_counts}
RESULTS["seide2011"]={"source":"Table 2 / Table 3, p4","test":"Hub5'00 SWB",
 "training":"309h Switchboard; Table 2 DBN pre-training then BP",
 "hidden_layers":[1,2,3,4,5,7,9],"width":2048,
 "dbn_wer":[24.2,20.4,18.4,17.8,17.2,17.1,17.0],
 "bp_wer":[24.3,22.2,20.0,18.7,18.2,17.4,None],
 "wide":[{"width":3772,"wer":22.5},{"width":4634,"wer":22.4},{"width":16384,"wer":22.1}],
 "matched":{"shallow_wer":22.4,"deep_wer":17.1,"reported_parameters_million":45.1,
 "difference_percentage_points":22.4-17.1,"relative_error_reduction_percent":(22.4-17.1)/22.4*100}}

# 把結果畫出來
asset_dir=Path("assets/experiments/deep2016")
out_dir=Path("experiments/output/deep2016-classification")
asset_dir.mkdir(parents=True,exist_ok=True)
out_dir.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({"font.size":12,"axes.spines.top":False,"axes.spines.right":False})
prob_cases=[("Before",RESULTS["classifier"]["p"],RESULTS["classifier"]["loss"]),
 ("Head only",updates["head_only"]["p"],updates["head_only"]["loss"]),
 ("All parameters",updates["all"]["p"],updates["all"]["loss"])]
fig,axes=plt.subplots(1,3,figsize=(12.3,4.5),sharey=True,layout="constrained")
for ax,(title,probs,ce) in zip(axes,prob_cases):
    bars=ax.bar(classes,probs,color=["#1f756b","#cb6935","#74859c"],width=.65)
    ax.set_ylim(0,1.02)
    ax.set_xlabel("Class label")
    ax.set_title(f"{title}\nCE = {ce:.4f}")
    for bar,v in zip(bars,probs):
        ax.text(bar.get_x()+bar.get_width()/2,v+.025,f"{v:.4f}",ha="center")
axes[0].set_ylabel("Predicted probability")
fig.suptitle("One example, true class = 1; one update with learning rate 0.1",fontsize=14)
fig.savefig(asset_dir/"classification-update.png",dpi=140)
plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout="constrained")
layers=RESULTS["seide2011"]["hidden_layers"]
wer=RESULTS["seide2011"]["dbn_wer"]
axes[0].plot(layers,wer,"o-",color="#1f756b")
for a,b in zip(layers,wer): axes[0].annotate(f"{b:.1f}",(a,b),xytext=(0,7),textcoords="offset points",ha="center",fontsize=10)
axes[0].set_ylim(15.5,26)
axes[0].set_xticks(layers)
axes[0].set_xlabel("Hidden layers (2048 nodes each)")
axes[0].set_ylabel("Word error rate (%)")
axes[0].set_title("Depth series, Table 2")
bars=axes[1].bar(["1 x 4634","7 x 2048"],[22.4,17.1],color=["#cb6935","#1f756b"],width=.55)
for bar,val in zip(bars,[22.4,17.1]):axes[1].text(bar.get_x()+bar.get_width()/2,val+.5,f"{val:.1f}%",ha="center")
axes[1].set_ylim(0,27)
axes[1].set_ylabel("Word error rate (%)")
axes[1].set_xlabel("Hidden-layer structure")
axes[1].set_title("About 45.1M parameters each, Table 3")
fig.suptitle("Seide et al. (2011): Hub5'00 SWB, DBN pre-training + BP",fontsize=14)
fig.savefig(asset_dir/"speech-depth-width.png",dpi=140)
plt.close(fig)
RESULTS["runtime"]={"torch":torch.__version__,"device":"cpu","dtype":"float64"}
RESULTS["figures"]=["assets/experiments/deep2016/classification-update.png","assets/experiments/deep2016/speech-depth-width.png"]
(out_dir/"results.json").write_text(json.dumps(RESULTS,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print("Saved two figures and results.json")
