"""Knowledge Distillation TA 2020: executed teaching cells and notebook."""
from pathlib import Path
import os, io, json, textwrap, time, contextlib, base64, platform

CELLS = [
("同一組輸入，實算不同的蒸餾目標", r'''
from pathlib import Path
import copy, itertools, json, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
import matplotlib.pyplot as plt
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
torch.manual_seed(20200518)
np.random.seed(20200518)
ROOT = Path.cwd()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
OUT = ROOT / "experiments/output/knowledge-distillation-ta-2020"
FIG = ROOT / "assets/figures/knowledge-distillation-ta-2020"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
PLOTS = []
RESULTS = {"seed":20200518, "torch":torch.__version__, "dtype":"float64", "device":"cpu"}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,
                     "axes.spines.top":False,"axes.spines.right":False})
COLORS = ["#176e72","#dc7046","#627aaf","#a67f40"]
def js(x):
    return x.detach().cpu().tolist() if torch.is_tensor(x) else x
def save_plot(fig, name):
    path = FIG/name
    fig.savefig(path,dpi=150,bbox_inches="tight",facecolor="white")
    PLOTS.append(path)
    if "agg" not in matplotlib.get_backend().lower():
        plt.show()
    plt.close(fig)
def soft_kl(student_logits, teacher_probability):
    return F.kl_div(F.log_softmax(student_logits,dim=-1),
                    teacher_probability.detach(),reduction="batchmean")
def entropy(p):
    return -(p*p.log()).sum(dim=-1)
print({"torch":torch.__version__,"device":"cpu","seed":RESULTS["seed"]})
'''),
("溫度改的是分布；T²讓梯度的尺度比較穩定", r'''
zt = torch.tensor([[4.,2.,0.]])
zs0 = torch.tensor([[.3,.1,-.2]])
temp_rows = []
for T in [1.,2.,4.]:
    zs = zs0.clone().requires_grad_()
    pt = F.softmax(zt/T,dim=-1)
    ps = F.softmax(zs/T,dim=-1)
    raw = F.kl_div(ps.log(),pt,reduction="batchmean")
    grad_raw = torch.autograd.grad(raw,zs,retain_graph=True)[0]
    grad_scaled = torch.autograd.grad(T*T*raw,zs)[0]
    temp_rows.append({"T":T,"teacher":js(pt[0]),"student":js(ps[0]),
                      "raw_KL":raw.item(),"scaled_KL":(T*T*raw).item(),
                      "gradient_raw":js(grad_raw[0]),"gradient_scaled":js(grad_scaled[0])})
RESULTS["temperature"] = temp_rows
print(json.dumps(temp_rows,indent=2))
'''),
("裁到球之後，重新算這張 crop 的 soft label", r'''
q = torch.tensor([.1,.8,.1])
hard = torch.tensor([1.,0.,0.])
whole_teacher = torch.tensor([.7,.2,.1])
crop_teacher = torch.tensor([.05,.9,.05])
crop = {"classes":["cat","ball","jeans"],"student":js(q),
        "hard_target":js(hard),"whole_image_teacher":js(whole_teacher),
        "crop_teacher":js(crop_teacher),
        "gradient_hard":js(q-hard),"gradient_crop":js(q-crop_teacher)}
RESULTS["crop_label"] = crop
fig,axes=plt.subplots(1,2,figsize=(10,4.6),layout="constrained")
x=np.arange(3)
for i,row in enumerate(temp_rows):
    axes[0].bar(x+(i-1)*.23,row["teacher"],width=.23,label=f'T={row["T"]:g}',color=COLORS[i])
axes[0].set_xticks(x,["Class 0","Class 1","Class 2"])
axes[0].set_ylim(0,1);axes[0].set_ylabel("Teacher probability")
axes[0].set_title("Same logits: [4, 2, 0]");axes[0].legend()
axes[1].bar(x-.18,js(q-hard),width=.36,label="Hard cat label",color=COLORS[1])
axes[1].bar(x+.18,js(q-crop_teacher),width=.36,label="Teacher sees crop",color=COLORS[0])
axes[1].axhline(0,color="#56605d",lw=.7)
axes[1].set_xticks(x,crop["classes"]);axes[1].set_ylabel("Gradient wrt student logit")
axes[1].set_title("A crop containing the ball");axes[1].legend()
save_plot(fig,"01-temperature-and-crop.png")
print(json.dumps(crop,indent=2))
'''),
("DML：更新第一個模型後，重新算它給第二個模型的目標", r'''
p1 = torch.tensor([[.6,.3,.1]])
p2 = torch.tensor([[.2,.5,.3]])
z1 = p1.log().clone().requires_grad_()
z2 = p2.log().clone().requires_grad_()
y = torch.tensor([0],dtype=torch.long)
loss1 = F.cross_entropy(z1,y)+soft_kl(z1,p2)
g1 = torch.autograd.grad(loss1,z1)[0]
eta = .1
z1_new = (z1-eta*g1).detach()
p1_new = z1_new.softmax(-1)
loss2 = F.cross_entropy(z2,y)+soft_kl(z2,p1_new)
g2 = torch.autograd.grad(loss2,z2)[0]
p2_new = (z2-eta*g2).detach().softmax(-1)
dml_step={"p1_before":js(p1[0]),"p2_before":js(p2[0]),
          "loss1":loss1.item(),"gradient1":js(g1[0]),"learning_rate":eta,
          "p1_after":js(p1_new[0]),"loss2_after_refresh":loss2.item(),
          "gradient2_after_refresh":js(g2[0]),"p2_after":js(p2_new[0])}
RESULTS["dml_step"]=dml_step
fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout="constrained")
for ax,before,after,title in [(axes[0],p1[0],p1_new[0],"Network 1"),
                              (axes[1],p2[0],p2_new[0],"Network 2")]:
    ax.bar(x-.18,js(before),width=.36,color=COLORS[2],label="Before")
    ax.bar(x+.18,js(after),width=.36,color=COLORS[0],label="After one step")
    ax.set_xticks(x,["Correct class","Class 1","Class 2"]);ax.set_ylim(0,.75)
    ax.set_title(title);ax.legend()
save_plot(fig,"02-dml-one-step.png")
print(json.dumps(dml_step,indent=2))
'''),
("KL 方向、多人互學與固定目標的等價式", r'''
z = torch.tensor([[.2,.1,-.2]],requires_grad=True)
peers = torch.tensor([[.6,.3,.1],[.1,.2,.7],[.3,.6,.1]])
q = z.softmax(-1)
forward = (peers[0]*(peers[0].log()-q[0].log())).sum()
reverse = (q[0]*(q[0].log()-peers[0].log())).sum()
gf = torch.autograd.grad(forward,z,retain_graph=True)[0]
gr = torch.autograd.grad(reverse,z,retain_graph=True)[0]
mean_kl = torch.stack([(p*(p.log()-q[0].log())).sum() for p in peers]).mean()
avg = peers.mean(0)
kl_mean = (avg*(avg.log()-q[0].log())).sum()
gm = torch.autograd.grad(mean_kl,z,retain_graph=True)[0]
ga = torch.autograd.grad(kl_mean,z)[0]
cohort={"forward_KL":forward.item(),"reverse_KL":reverse.item(),
        "forward_gradient":js(gf[0]),"reverse_gradient":js(gr[0]),
        "peer_average":js(avg),"mean_individual_KL":mean_kl.item(),
        "KL_of_mean":kl_mean.item(),"loss_constant_difference":(mean_kl-kl_mean).item(),
        "mean_individual_gradient":js(gm[0]),"mean_target_gradient":js(ga[0]),
        "gradient_max_difference":(gm-ga).abs().max().item(),
        "mean_peer_entropy":entropy(peers).mean().item(),"mean_target_entropy":entropy(avg).item()}
RESULTS["kl_and_cohort"]=cohort
print(json.dumps(cohort,indent=2))
'''),
("同一個分類器，可以有不同的神經元排列", r'''
features = torch.tensor([[1.,0.],[1.,1.],[0.,1.]])
head = torch.tensor([[2.,-1.,0.],[-1.,0.,2.]])
permutation = [1,0]
f_perm=features[:,permutation]
head_perm=head[permutation,:]
RESULTS["feature_permutation"]={
    "teacher_features":js(features),"student_features":js(f_perm),
    "feature_MSE":F.mse_loss(f_perm,features).item(),
    "logit_max_difference":((features@head)-(f_perm@head_perm)).abs().max().item(),
    "teacher_logits":js(features@head),"student_logits":js(f_perm@head_perm)}
print(json.dumps(RESULTS["feature_permutation"],indent=2))
'''),
("FitNet 的 adapter：把兩個通道接到三個通道", r'''
fs = torch.tensor([[1.,0.],[0.,1.],[1.,1.],[2.,-1.]])
true_map = torch.tensor([[1.,2.,-1.],[.5,-1.,2.]])
ft = fs@true_map
adapter=nn.Linear(2,3,bias=False)
with torch.no_grad():adapter.weight.zero_()
opt=torch.optim.Adam(adapter.parameters(),lr=.1)
curve=[]
for step in range(201):
    loss=F.mse_loss(adapter(fs),ft)
    curve.append(loss.item())
    if step<200:
        opt.zero_grad();loss.backward();opt.step()
fa=adapter(fs).detach()
RESULTS["fitnet_adapter"]={"student_shape":list(fs.shape),"teacher_shape":list(ft.shape),
    "adapter_parameters":sum(p.numel() for p in adapter.parameters()),
    "initial_MSE":curve[0],"final_MSE":curve[-1],"learned_weight":js(adapter.weight),
    "target":js(ft),"prediction":js(fa),"steps":200}
fig,axes=plt.subplots(1,3,figsize=(11,3.9),layout="constrained")
axes[0].semilogy(curve,color=COLORS[0]);axes[0].set_xlabel("Update");axes[0].set_ylabel("Feature MSE")
axes[0].set_title("Learn the 2-to-3 adapter")
for ax,arr,title in [(axes[1],ft,"Teacher features"),(axes[2],fa,"Adapted student features")]:
    im=ax.imshow(js(arr),cmap="RdBu_r",vmin=-float(ft.abs().max()),vmax=float(ft.abs().max()));ax.set_title(title)
    ax.set_xlabel("Feature channel");ax.set_ylabel("Example")
    ax.set_xticks(range(3));ax.set_yticks(range(4))
fig.colorbar(im,ax=axes[1:],shrink=.8)
save_plot(fig,"03-fitnet-adapter.png")
print(json.dumps(RESULTS["fitnet_adapter"],indent=2))
'''),
("Attention Transfer：通道平方相加，再正規化", r'''
at=torch.tensor([[[1.,2.],[0.,1.]],[[0.,1.],[2.,0.]]])
ast=torch.ones((1,2,2))
def attention(a):
    energy=a.square().sum(dim=0)
    return energy,energy/torch.linalg.vector_norm(energy)
et,nt=attention(at);es,ns=attention(ast)
att={"teacher_channels":js(at),"student_channels":js(ast),"teacher_energy":js(et),
     "teacher_energy_norm":torch.linalg.vector_norm(et).item(),
     "teacher_normalized":js(nt),"student_normalized":js(ns),
     "L2_distance":torch.linalg.vector_norm(nt-ns).item(),
     "squared_L2":(nt-ns).square().sum().item(),
     "scale_invariance_max_difference":(attention(3*at)[1]-nt).abs().max().item(),
     "channel_permutation_max_difference":(attention(at[[1,0]])[1]-nt).abs().max().item()}
RESULTS["attention"]=att
fig,axes=plt.subplots(1,3,figsize=(10,3.5),layout="constrained")
for ax,a,title in [(axes[0],et,"Teacher: sum of squares"),
                   (axes[1],nt,"Teacher: L2 normalized"),
                   (axes[2],ns,"Student: L2 normalized")]:
    ax.imshow(js(a),cmap="YlGnBu");ax.set_title(title)
    for i,j in itertools.product(range(2),repeat=2):
        ax.text(j,i,f"{a[i,j]:.3f}",ha="center",va="center",color="black",
                bbox={"facecolor":"white","alpha":.8,"edgecolor":"none","pad":2})
    ax.set_xticks([0,1]);ax.set_yticks([0,1])
save_plot(fig,"04-attention-maps.png")
print(json.dumps(att,indent=2))
'''),
("RKD：三張圖的距離與角度都能手算", r'''
Tpoints=features.clone()
pairs=list(itertools.combinations(range(3),2))
triples=[(i,j,k) for j in range(3) for i in range(3) for k in range(i+1,3) if i!=j and k!=j]
def distance_vector(v):
    return torch.stack([torch.linalg.vector_norm(v[i]-v[j]) for i,j in pairs])
def normalized_distance(v):
    d=distance_vector(v);return d/d.mean()
def angle_vector(v):
    return torch.stack([F.cosine_similarity((v[i]-v[j])[None],(v[k]-v[j])[None],dim=-1)[0]
                        for i,j,k in triples])
td=distance_vector(Tpoints);tn=normalized_distance(Tpoints);ta=angle_vector(Tpoints)
RESULTS["relation_geometry"]={"points":js(Tpoints),"pairs":pairs,"distances":js(td),
    "mean_distance":td.mean().item(),"normalized_distances":js(tn),
    "triples":triples,"angle_cosines":js(ta),
    "pair_count_B32":32*31//2,"distinct_middle_angle_count_B32":32*31*30//2}
print(json.dumps(RESULTS["relation_geometry"],indent=2))
'''),
("平移、旋轉、放大之後，RKD 比較什麼", r'''
R=torch.tensor([[0.,-1.],[1.,0.]])
Sp=2*Tpoints@R+torch.tensor([3.,-2.])
Sd=Sp.clone();Sd[1]+=torch.tensor([.8,.3])
def relation_loss(a,b):
    return {"distance":F.smooth_l1_loss(normalized_distance(a),normalized_distance(b)).item(),
            "angle":F.smooth_l1_loss(angle_vector(a),angle_vector(b)).item()}
inv={"transformed_points":js(Sp),"distorted_points":js(Sd),
     "point_MSE_transformed":F.mse_loss(Sp,Tpoints).item(),
     "similarity_transform_RKD":relation_loss(Sp,Tpoints),"distorted_RKD":relation_loss(Sd,Tpoints)}
RESULTS["relation_invariance"]=inv
fig,axes=plt.subplots(1,3,figsize=(11,4),layout="constrained")
for ax,p,title in [(axes[0],Tpoints,"Teacher"),(axes[1],Sp,"Rotate + scale + translate"),
                  (axes[2],Sd,"Move one point")]:
    a=p.numpy();ax.plot(a[[0,1,2,0],0],a[[0,1,2,0],1],color=COLORS[0])
    ax.scatter(a[:,0],a[:,1],s=70,color=COLORS[1])
    for i in range(3):ax.annotate(["0","9","1"][i],a[i],xytext=(7,7),textcoords="offset points")
    ax.set_aspect("equal",adjustable="datalim");ax.margins(.35);ax.set_title(title)
    ax.set_xlabel("Feature axis 1");ax.set_ylabel("Feature axis 2")
save_plot(fig,"05-relational-geometry.png")
print(json.dumps(inv,indent=2))
'''),
("Cosine table 與逐列正規化 Gram matrix", r'''
def cosine_table(q):
    qn=F.normalize(q,p=2,dim=1)
    return qn@qn.T
def sp_gram(q):
    g=q@q.T
    return F.normalize(g,p=2,dim=1)
cos=cosine_table(features);gram=features@features.T;sp=sp_gram(features)
sp_info={"features":js(features),"cosine_table":js(cos),"raw_gram":js(gram),
         "row_normalized_gram":js(sp),
         "diagonal_cosine":js(cos.diag()),"diagonal_SP":js(sp.diag()),
         "SP_transpose_max_difference":(sp-sp.T).abs().max().item(),
         "SP_global_scale_rotation_max_difference":(sp_gram(2*features@R)-sp).abs().max().item(),
         "SP_translation_MSE":F.mse_loss(sp_gram(features+torch.tensor([3.,-2.])),sp).item(),
         "SP_permutation_MSE":F.mse_loss(sp_gram(f_perm),sp).item()}
RESULTS["similarity_preserving"]=sp_info
fig,axes=plt.subplots(1,3,figsize=(11,3.9),layout="constrained")
for ax,a,title in [(axes[0],cos,"Cosine similarity"),(axes[1],gram,"Raw Gram"),
                  (axes[2],sp,"Row-normalized Gram (SP)")]:
    ax.imshow(js(a),cmap="YlGnBu",vmin=0,vmax=2 if title=="Raw Gram" else 1)
    for i,j in itertools.product(range(3),repeat=2):
        ax.text(j,i,f"{a[i,j]:.3f}",ha="center",va="center",color="black",
                bbox={"facecolor":"white","alpha":.8,"edgecolor":"none","pad":2})
    ax.set_xticks(range(3),["0","9","1"]);ax.set_yticks(range(3),["0","9","1"])
    ax.set_title(title)
save_plot(fig,"06-cosine-vs-sp.png")
print(json.dumps(sp_info,indent=2))
'''),
("一個三分類練習：資料、標籤雜訊與模型尺寸", r'''
STUDENT_WIDTH = 6
gen=torch.Generator().manual_seed(20200518)
centers=torch.tensor([[-1.5,0.],[1.5,0.],[0.,1.8]])
xtrain=torch.cat([c+.75*torch.randn((100,2),generator=gen) for c in centers])
yclean=torch.arange(3).repeat_interleave(100)
ytrain=yclean.clone()
corrupt=torch.randperm(300,generator=gen)[:30]
ytrain[corrupt]=(ytrain[corrupt]+torch.randint(1,3,(30,),generator=gen))%3
xtest=torch.cat([c+.75*torch.randn((200,2),generator=gen) for c in centers])
ytest=torch.arange(3).repeat_interleave(200)
class TinyNet(nn.Module):
    def __init__(self,widths,seed):
        super().__init__()
        torch.manual_seed(seed)
        layers=[];n=2
        for h in widths:
            layers.extend([nn.Linear(n,h),nn.ReLU()]);n=h
        self.features=nn.Sequential(*layers)
        self.head=nn.Linear(n,3)
    def forward(self,x):
        return self.head(self.features(x))
def evaluate(model):
    with torch.no_grad():
        test_logits=model(xtest);train_logits=model(xtrain)
        return {"test_accuracy":(test_logits.argmax(-1)==ytest).double().mean().item(),
                "test_CE":F.cross_entropy(test_logits,ytest).item(),
                "training_accuracy_noisy":(train_logits.argmax(-1)==ytrain).double().mean().item(),
                "training_accuracy_clean":(train_logits.argmax(-1)==yclean).double().mean().item(),
                "test_entropy":entropy(test_logits.softmax(-1)).mean().item(),
                "parameters":sum(p.numel() for p in model.parameters())}
def kd_loss(logits,teacher_logits,T=2.,alpha=.5):
    return ((1-alpha)*F.cross_entropy(logits,ytrain)
            +alpha*T*T*F.kl_div(F.log_softmax(logits/T,dim=-1),
                               F.softmax(teacher_logits/T,dim=-1).detach(),reduction="batchmean"))
def train_model(model,epochs=120,teacher=None,soft_only=False,T=2.):
    opt=torch.optim.Adam(model.parameters(),lr=.03)
    history=[]
    if teacher is not None:
        teacher.eval()
        with torch.no_grad():teacher_logits=teacher(xtrain)
    for step in range(epochs+1):
        if step%20==0 or step==epochs:
            history.append({"step":step,**evaluate(model)})
        if step==epochs:break
        logits=model(xtrain)
        if teacher is None:
            loss=F.cross_entropy(logits,ytrain)
        elif soft_only:
            loss=-(teacher_logits.softmax(-1).detach()*logits.log_softmax(-1)).sum(-1).mean()
        else:
            loss=kd_loss(logits,teacher_logits,T)
        opt.zero_grad();loss.backward();opt.step()
    return history
RESULTS["toy_setup"]={"training_examples":300,"test_examples":600,"classes":3,
    "centers":js(centers),"gaussian_std":.75,"corrupted_training_labels":len(corrupt),
    "teacher_widths":[24,24],"assistant_widths":[12],"student_widths":[STUDENT_WIDTH],
    "teacher_epochs":180,"student_epochs":120,"learning_rate":.03,
    "batch_size":300,"temperature":2.,"KD_alpha":.5,"teacher_seed":101,
    "student_seed":201,"peer_seed":202,"assistant_seed":301,"BAN_seed":401}
print(json.dumps(RESULTS["toy_setup"],indent=2))
'''),
("大教師與只看標籤的小模型", r'''
teacher=TinyNet([24,24],101)
teacher_history=train_model(teacher,epochs=180)
baseline=TinyNet([STUDENT_WIDTH],201)
base_history=train_model(baseline)
models={"Teacher":teacher,"Labels only":baseline}
histories={"Teacher":teacher_history,"Labels only":base_history}
print(json.dumps({name:evaluate(m) for name,m in models.items()},indent=2))
'''),
("同一個學生，分別跟教師、助教與前一代學生學", r'''
direct=TinyNet([STUDENT_WIDTH],201);direct_history=train_model(direct,teacher=teacher)
assistant=TinyNet([12],301);assistant_history=train_model(assistant,teacher=teacher)
takd=TinyNet([STUDENT_WIDTH],201);takd_history=train_model(takd,teacher=assistant)
ban=TinyNet([STUDENT_WIDTH],401);ban_history=train_model(ban,teacher=baseline,soft_only=True)
models.update({"Direct KD":direct,"Assistant":assistant,"TAKD":takd,"BAN generation 1":ban})
histories.update({"Direct KD":direct_history,"Assistant":assistant_history,"TAKD":takd_history,
                  "BAN generation 1":ban_history})
with torch.no_grad():
    ensemble=(baseline(xtest).softmax(-1)+ban(xtest).softmax(-1))/2
    RESULTS["BAN_ensemble"]={"generations":2,"test_accuracy":(ensemble.argmax(-1)==ytest).double().mean().item(),
                            "test_NLL":F.nll_loss(ensemble.log(),ytest).item(),
                            "deployed_parameters":evaluate(baseline)["parameters"]+evaluate(ban)["parameters"]}
print(json.dumps({name:evaluate(models[name]) for name in ["Direct KD","Assistant","TAKD","BAN generation 1"]},indent=2))
print("BAN ensemble",RESULTS["BAN_ensemble"])
'''),
("DML 實際訓練：兩個模型輪流更新", r'''
d1=TinyNet([STUDENT_WIDTH],201);d2=TinyNet([STUDENT_WIDTH],202)
o1=torch.optim.Adam(d1.parameters(),lr=.03);o2=torch.optim.Adam(d2.parameters(),lr=.03)
h1=[];h2=[]
for step in range(121):
    if step%20==0:
        h1.append({"step":step,**evaluate(d1)});h2.append({"step":step,**evaluate(d2)})
    if step==120:break
    with torch.no_grad():peer2=d2(xtrain).softmax(-1)
    z1=d1(xtrain)
    loss1=F.cross_entropy(z1,ytrain)+soft_kl(z1,peer2)
    o1.zero_grad();loss1.backward();o1.step()
    with torch.no_grad():peer1=d1(xtrain).softmax(-1)
    z2=d2(xtrain)
    loss2=F.cross_entropy(z2,ytrain)+soft_kl(z2,peer1)
    o2.zero_grad();loss2.backward();o2.step()
models.update({"DML 1":d1,"DML 2":d2});histories.update({"DML 1":h1,"DML 2":h2})
print(json.dumps({"DML 1":evaluate(d1),"DML 2":evaluate(d2)},indent=2))
'''),
("FitNet 先練前半，再讓整個學生學分類", r'''
fitnet=TinyNet([STUDENT_WIDTH],201)
torch.manual_seed(501);regressor=nn.Linear(STUDENT_WIDTH,teacher.head.in_features)
hint_optimizer=torch.optim.Adam(list(fitnet.features.parameters())+list(regressor.parameters()),lr=.03)
with torch.no_grad():teacher_hint=teacher.features(xtrain)
hint_history=[]
for step in range(81):
    hint_loss=F.mse_loss(regressor(fitnet.features(xtrain)),teacher_hint)
    if step%20==0:hint_history.append({"step":step,"hint_MSE":hint_loss.item()})
    if step==80:break
    hint_optimizer.zero_grad();hint_loss.backward();hint_optimizer.step()
fitnet_history=train_model(fitnet,teacher=teacher)
models["FitNet"]=fitnet;histories["FitNet"]=fitnet_history
RESULTS["fitnet_training"]={"hint_steps":80,"classification_steps":120,
    "adapter_parameters":sum(p.numel() for p in regressor.parameters()),
    "student_deployed_parameters":sum(p.numel() for p in fitnet.parameters()),
    "hint_history":hint_history,"final":evaluate(fitnet)}
print(json.dumps(RESULTS["fitnet_training"],indent=2))
'''),
("讀這次實驗：同樣的學生尺寸，結果由訓練路徑決定", r'''
metrics={name:evaluate(m) for name,m in models.items()}
RESULTS["toy_training"]={"metrics":metrics,"histories":histories}
names=["Labels only","Direct KD","TAKD","BAN generation 1","DML 1","DML 2","FitNet"]
fig,axes=plt.subplots(1,2,figsize=(12,5.1),layout="constrained")
values=[100*metrics[name]["test_accuracy"] for name in names]
bars=axes[0].barh(range(len(names)),values,color=[COLORS[i%4] for i in range(len(names))])
axes[0].set_yticks(range(len(names)),["Labels only","Direct KD","TAKD","BAN 1","DML 1","DML 2","FitNet"])
axes[0].invert_yaxis();axes[0].set_xlim(0,100);axes[0].set_xlabel("Test accuracy (%)")
axes[0].bar_label(bars,fmt="%.2f",padding=3);axes[0].set_title(f"All deployed students: {metrics['Labels only']['parameters']} parameters")
for i,name in enumerate(["Labels only","Direct KD","DML 1","DML 2"]):
    h=histories[name]
    axes[1].plot([r["step"] for r in h],[r["test_CE"] for r in h],label=name,color=COLORS[i])
axes[1].set_xlabel("Updates per student");axes[1].set_ylabel("Test cross-entropy")
axes[1].set_title("Fixed dataset, different training routes");axes[1].legend()
save_plot(fig,"07-small-model-training.png")
print(json.dumps(metrics,indent=2))
print("Different training budgets: TAKD has an extra assistant; FitNet has 80 hint updates.")
'''),
("保存完整數值與圖", r'''
RESULTS["figures"]=[p.relative_to(ROOT).as_posix() for p in PLOTS]
(OUT/"results.json").write_text(json.dumps(RESULTS,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print("Saved",str((OUT/"results.json").relative_to(ROOT)))
print("Figures",len(PLOTS))
print("Student parameters",RESULTS["toy_training"]["metrics"]["Labels only"]["parameters"])
''')
]

def main():
    os.environ["MPLBACKEND"]="Agg"
    root=Path.cwd()
    ns={"__name__":"__lesson__"}
    cells=[{"cell_type":"markdown","metadata":{},"source":[
        "# 知識蒸餾助教課：機率、特徵與關係\n",
        "\n用可手算的向量讀懂 loss，再實際訓練可調 hidden width 的小模型。\n",
        "\n資料為程式產生的三分類練習；來源影片、論文與對應講義收在 sources/notes/20261114-fifth-kd-ta2020.lesson.json。\n"]}]
    timings=[]
    for number,(title,source) in enumerate(CELLS,1):
        source=textwrap.dedent(source).strip()+"\n"
        cells.append({"cell_type":"markdown","metadata":{},"source":[f"## {number}. {title}\n"]})
        output=io.StringIO();before=len(ns.get("PLOTS",[]));started=time.perf_counter()
        with contextlib.redirect_stdout(output):
            exec(compile(source,f"<kd-ta2020-cell-{number}>","exec"),ns)
        outputs=[]
        if output.getvalue():outputs.append({"output_type":"stream","name":"stdout","text":output.getvalue().splitlines(keepends=True)})
        for path in ns.get("PLOTS",[])[before:]:
            outputs.append({"output_type":"display_data","metadata":{},"data":{
                "image/png":base64.b64encode(path.read_bytes()).decode("ascii"),"text/plain":[path.name]}})
        cells.append({"cell_type":"code","metadata":{},"source":source.splitlines(keepends=True),
                      "execution_count":number,"outputs":outputs})
        timings.append({"cell":number,"title":title,"seconds":round(time.perf_counter()-started,4),
                        "outputs":len(outputs),"errors":0})
    notebook={"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
              "language_info":{"name":"python","version":platform.python_version()}},"nbformat":4,"nbformat_minor":4}
    destination=root/"notebooks/20261114-knowledge-distillation-ta2020.ipynb"
    destination.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+"\n",encoding="utf-8")
    record={"status":"executed","notebook":destination.relative_to(root).as_posix(),
            "script":"experiments/knowledge_distillation_ta_2020.py","code_cells":len(CELLS),
            "error_count":0,"plots":len(ns["PLOTS"]),"cells":timings}
    (root/"sources/notes/20261114-fifth-kd-ta2020-execution.json").write_text(
        json.dumps(record,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(record,ensure_ascii=False))
    print(json.dumps(ns["RESULTS"]["toy_training"]["metrics"],ensure_ascii=False))
if __name__=="__main__":
    main()
