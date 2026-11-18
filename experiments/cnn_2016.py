# %% [markdown]
# # CNN 2016：從原課的卷積，走到「改輸入」的實驗
# 原課：[ML Lecture 10](https://www.youtube.com/watch?v=FrKWiRv254g)；[2016 投影片](https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2016/Lecture/CNN%20(v2).pdf)。
# 前五段對照原課的矩陣與 25→50 filters 網路；後面用小到可以手算的自製資料，追 activation maximization、L1、DeepDream 與 style loss。
# Style 公式取自 [Gatys et al. 2015](https://arxiv.org/abs/1508.06576)，式 (1)、(3)、(4)、(7)。
# 每格都印出結果。先預測數字，再往下執行。
# %%
from pathlib import Path
import json, platform, math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as TF
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path.cwd()
if not (ROOT / "content/lessons/cnn.json").exists():
    ROOT = ROOT.parent
OUT = ROOT / "experiments/output/cnn-2016"
FIG = ROOT / "assets/figures/cnn-2016"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)
torch.manual_seed(2016)
np.set_printoptions(precision=6, suppress=True)
results = {"python": platform.python_version(), "torch": torch.__version__,
           "dtype": "float64", "device": "cpu", "seed": 2016}
print("Python", platform.python_version(), "| PyTorch", torch.__version__, "| float64 / CPU")

# %% [markdown]
# ## 1. 原課兩個 filters：走一步與走兩步
# 用 6×6 圖片、3×3 權重、bias=0，照原課逐項相乘加總。Pool 直接接這組帶正負號的輸出。
# %%
x = torch.tensor([[1,0,0,0,0,1],[0,1,0,0,1,0],[0,0,1,1,0,0],
                  [1,0,0,0,1,0],[0,1,0,0,1,0],[0,0,1,0,1,0]])
k = torch.tensor([[[1,-1,-1],[-1,1,-1],[-1,-1,1]],
                  [[-1,1,-1],[-1,1,-1],[-1,1,-1]]])
x = x.to(torch.float64)
k = k.to(torch.float64)
y = TF.conv2d(x[None,None], k[:,None])[0]
expected = torch.tensor([[[3,-1,-3,-1],[-3,1,0,-3],[-3,-3,0,1],[3,-2,-2,-1]],
                         [[-1,-1,-1,-1],[-1,-1,-2,1],[-1,-1,-2,1],[-1,0,-4,3]]])
assert torch.equal(y, expected)
pool = TF.max_pool2d(y[None], 2)[0]
stride2 = TF.conv2d(x[None,None], k[:1,None], stride=2)[0,0]
print("filter 1:\n", y[0].numpy(), "\nfilter 2:\n", y[1].numpy())
print("max pool:\n", pool.numpy(), "\nstride=2, filter 1:\n", stride2.numpy())
print("row-major flatten:", pool.flatten().tolist())
results["original_convolution"] = {"input": x.tolist(), "kernels": k.tolist(),
 "outputs": y.tolist(), "pool": pool.tolist(), "stride2": stride2.tolist(),
 "flatten": pool.flatten().tolist()}

# %% [markdown]
# ## 2. 把卷積寫成 16×36 的大矩陣
# 每一列是一個輸出位置，只有九個輸入有連線。權重的位置會變，九個權重的身分跟著視窗一起移動。
# %%
M = torch.zeros(16,36)
for row in range(4):
    for col in range(4):
        for dr in range(3):
            for dc in range(3):
                M[4*row+col, 6*(row+dr)+col+dc] = k[0,dr,dc]
assert torch.equal((M @ x.flatten()).reshape(4,4), y[0])
indices = [(torch.nonzero(M[i]).flatten()+1).tolist() for i in range(2)]
print("first two receptive fields, 1-based:", indices)
print("matrix entries:", M.numel(), "; nonzero connections:", int((M!=0).sum()),
      "; shared filter coefficients:", k[0].numel())
results["sparse_matrix"] = {"shape": list(M.shape), "first_two_input_indices": indices,
 "nonzero_connections": int((M!=0).sum()), "shared_coefficients": 9}

# %% [markdown]
# ## 3. Shared gradient：先決定 loss 是加總還是平均
# 兩個位置共用 w=1，輸入分別為 1 與 2，目標皆為 0。比較同一個 learning rate，與換算過的 learning rate。
# %%
w = torch.tensor(1., requires_grad=True)
inputs = torch.tensor([1.,2.])
per_location = 0.5*(w*inputs)**2
g_sum = torch.autograd.grad(per_location.sum(), w, retain_graph=True)[0]
g_mean = torch.autograd.grad(per_location.mean(), w)[0]
updates = {"sum_eta_0.1": float(w.detach()-0.1*g_sum),
           "mean_eta_0.1": float(w.detach()-0.1*g_mean),
           "mean_eta_0.2": float(w.detach()-0.2*g_mean)}
assert g_sum.item()==5 and g_mean.item()==2.5
assert updates["sum_eta_0.1"]==updates["mean_eta_0.2"]
print("sum gradient:", g_sum.item(), "| mean gradient:", g_mean.item())
print(updates)
results["shared_gradient"]={"sum":g_sum.item(),"mean":g_mean.item(),"updates":updates}

# %% [markdown]
# ## 4. 跑過原課的 25→50 filters 網路
# 依 2016 PDF 第 24–26 頁顯示的層次建立：Conv25、Pool、Conv50、Pool、Flatten、Dense100、ReLU、Dense10、Softmax。輸入另加 batch 維度。
# %%
model = nn.Sequential(
    nn.Conv2d(1,25,3), nn.MaxPool2d(2),
    nn.Conv2d(25,50,3), nn.MaxPool2d(2),
    nn.Flatten(), nn.Linear(1250,100), nn.ReLU(),
    nn.Linear(100,10), nn.Softmax(dim=1))
z = torch.zeros(2,1,28,28)
shapes = []
with torch.no_grad():
    for layer in model:
        z = layer(z)
        nparam = sum(p.numel() for p in layer.parameters())
        shapes.append({"layer":type(layer).__name__,"output":list(z.shape),"parameters":nparam})
        print(f"{type(layer).__name__:12s} {str(list(z.shape)):18s} {nparam:7d}")
total = sum(p.numel() for p in model.parameters())
assert total == 137660
assert torch.allclose(z.sum(dim=1), torch.ones(2))
macs={"conv1":25*26*26*1*3*3,"conv2":50*11*11*25*3*3,
      "dense100":1250*100,"dense10":100*10}
print("total parameters:", total, "| multiply-accumulate pairs:", sum(macs.values()))
print("MACs:", macs, "| dense parameter share:", 126110/total)
results["original_network"]={"shapes":shapes,"parameters":total,"macs":macs,
                            "dense_parameter_share":126110/total}

# %% [markdown]
# ## 5. Activation maximization：這次更新 x，固定 filter
# 自製 3×3 輸入與 2×2 filter。先把四個位置的回應加總，再比較只選左上角一個位置時，梯度會落在哪裡。
# %%
fixed_k = torch.tensor([[1.,-1.],[-1.,1.]])[None,None]
saved_k = fixed_k.clone()
img = torch.zeros(1,1,3,3, requires_grad=True)
responses = TF.conv2d(img,fixed_k)
score = responses.sum()
grad_sum = torch.autograd.grad(score,img,retain_graph=True)[0]
grad_one = torch.autograd.grad(responses[0,0,0,0],img)[0]
eta = 0.1
changed_img = img.detach()+eta*grad_sum
new_score = TF.conv2d(changed_img,fixed_k).sum().item()
assert torch.equal(saved_k,fixed_k)
assert abs(new_score-0.4)<1e-12
print("gradient of summed responses:\n",grad_sum[0,0].numpy())
print("gradient of one location:\n",grad_one[0,0].numpy())
print("image after one ascent step:\n",changed_img[0,0].numpy())
print("score:",score.item(),"->",new_score)
results["activation_max"]={"sum_gradient":grad_sum[0,0].tolist(),
 "one_gradient":grad_one[0,0].tolist(),"new_input":changed_img[0,0].tolist(),
 "score_before":score.item(),"score_after":new_score,"filter_unchanged":True}

# %% [markdown]
# ## 6. −L1 讓較弱的正分數像素也退場
# 把三個像素限制在 [0,1]，分數為 2x₁+0.4x₂−x₃。自己選 λ=0.5，逐步上升 score−λ‖x‖₁。
# %%
weights = torch.tensor([2.,0.4,-1.])
def sparse_ascent(lam):
    pixels = torch.full((3,),0.5)
    history=[pixels.clone()]
    for _ in range(30):
        # On [0,1], ||x||_1 = sum(x); projection handles the endpoints.
        pixels = (pixels+0.2*(weights-lam)).clamp(0,1)
        history.append(pixels.clone())
    return pixels, torch.stack(history)
plain, _ = sparse_ascent(0.)
sparse, sparse_history = sparse_ascent(0.5)
assert torch.equal(plain,torch.tensor([1.,1.,0.]))
assert torch.equal(sparse,torch.tensor([1.,0.,0.]))
print("lambda=0 :",plain.tolist(),"score",float(weights@plain))
print("lambda=.5:",sparse.tolist(),"score",float(weights@sparse),
      "objective",float(weights@sparse-.5*sparse.abs().sum()))
results["l1"]={"weights":weights.tolist(),"lambda":0.5,
 "plain_pixels":plain.tolist(),"penalized_pixels":sparse.tolist(),
 "plain_score":float(weights@plain),"penalized_score":float(weights@sparse),
 "penalized_objective":float(weights@sparse-.5*sparse.abs().sum())}

# %% [markdown]
# ## 7. DeepDream：沿用原片的 [3.9, −1.5, 2.3]
# 用自製的固定線性特徵 h(x)=Ax，讓 x₀=[1,2] 正好產生原片那三個值。把固定目標設成 1.2h(x₀)，做一步梯度下降。
# %%
A_dream = torch.tensor([[1.9,1.],[.5,-1.],[.3,1.]])
x_dream = torch.tensor([1.,2.],requires_grad=True)
h0 = A_dream @ x_dream
target = (1.2*h0).detach()
dream_loss = 0.5*((h0-target)**2).sum()
dream_grad = torch.autograd.grad(dream_loss,x_dream)[0]
x_next = x_dream.detach()-0.1*dream_grad
h_next = A_dream @ x_next
loss_next = 0.5*((h_next-target)**2).sum()
assert torch.allclose(h0,torch.tensor([3.9,-1.5,2.3]))
assert loss_next < dream_loss
print("h0:",h0.detach().tolist(),"; fixed target:",target.tolist())
print("dL/dx:",dream_grad.tolist(),"; updated x:",x_next.tolist())
print("new h:",h_next.tolist(),"; loss:",dream_loss.item(),"->",loss_next.item())
results["deepdream"]={"A":A_dream.tolist(),"x_initial":x_dream.detach().tolist(),
 "h_initial":h0.detach().tolist(),"target":target.tolist(),"gradient":dream_grad.tolist(),
 "x_next":x_next.tolist(),"h_next":h_next.tolist(),
 "loss_before":dream_loss.item(),"loss_after":loss_next.item()}

# %% [markdown]
# ## 8. Style 的 Gram matrix：位置換了，哪些數字仍相同？
# 兩個 channels、每個 channel 三個位置。把整個位置欄一起重排，觀察 FFᵀ 與逐位置的 content loss。
# %%
features = torch.tensor([[1.,2.,0.],[0.,1.,3.]])
permuted = features[:,[2,0,1]]
gram = features @ features.T
gram_permuted = permuted @ permuted.T
content_loss_permutation = 0.5*((features-permuted)**2).sum()
assert torch.equal(gram,torch.tensor([[5.,2.],[2.,10.]]))
assert torch.equal(gram,gram_permuted)
assert content_loss_permutation.item()==10.
print("F:\n",features.numpy(),"\npermuted F:\n",permuted.numpy())
print("Gram for both:\n",gram.numpy(),"\ncontent loss:",content_loss_permutation.item())
results["gram"]={"features":features.tolist(),"permuted":permuted.tolist(),
 "gram":gram.tolist(),"content_loss_permutation":content_loss_permutation.item()}

# %% [markdown]
# ## 9. 原論文 style loss 的分母也一起算
# 取風格目標 S=[[1,0,1],[0,2,1]]，A=SSᵀ。使用 E=‖FFᵀ−A‖²/(4N²M²)，N=2、M=3。
# %%
style_features = torch.tensor([[1.,0.,1.],[0.,2.,1.]])
style_target = style_features @ style_features.T
N,Mpos = features.shape
f_var = features.clone().requires_grad_(True)
g_var = f_var @ f_var.T
style_loss = ((g_var-style_target)**2).sum()/(4*N*N*Mpos*Mpos)
grad_auto = torch.autograd.grad(style_loss,f_var)[0]
grad_manual = ((gram-style_target) @ features)/(N*N*Mpos*Mpos)
assert torch.allclose(grad_auto,grad_manual,atol=1e-12)
f_step = f_var.detach()-grad_auto
style_after = ((f_step@f_step.T-style_target)**2).sum()/(4*N*N*Mpos*Mpos)
assert style_after < style_loss
print("style target Gram:\n",style_target.numpy())
print("E =",style_loss.item(),"; dE/dF:\n",grad_auto.numpy())
print("F after eta=1:\n",f_step.numpy(),"; E =",style_after.item())
results["style_gradient"]={"style_features":style_features.tolist(),
 "target_gram":style_target.tolist(),"loss_before":style_loss.item(),
 "gradient":grad_auto.tolist(),"features_after":f_step.tolist(),"loss_after":style_after.item(),
 "manual_autograd_max_difference":float((grad_auto-grad_manual).abs().max())}

# %% [markdown]
# ## 10. 讓 content 與 style 同時拉動同一份輸入
# 這個可手算版本把特徵抽取設成恆等映射，直接更新 2×3 的 F。固定 P、A，分別取 α=0.01 與 α=1；β=1。每次下降後把 F 投影到非負範圍。
# %%
def optimize_mix(alpha, steps=1500):
    current = features.clone()
    history=[]
    for step in range(steps+1):
        current = current.detach().requires_grad_(True)
        lc = 0.5*((current-features)**2).sum()
        ls = ((current@current.T-style_target)**2).sum()/(4*N*N*Mpos*Mpos)
        total_loss = alpha*lc+ls
        history.append([step,lc.item(),ls.item(),total_loss.item()])
        if step==steps:
            break
        g = torch.autograd.grad(total_loss,current)[0]
        current = (current-0.1*g).clamp_min(0)
    return current.detach(),np.array(history)
mixed = {}
histories = {}
for alpha in [0.01,1.]:
    final, history = optimize_mix(alpha)
    mixed[str(alpha)]={"features":final.tolist(),"content_loss":float(history[-1,1]),
                      "style_loss":float(history[-1,2]),"total_loss":float(history[-1,3])}
    histories[alpha]=history
    assert history[-1,3] < history[0,3]
    print("alpha =",alpha,":",mixed[str(alpha)])
results["content_style_tradeoff"]={"beta":1,"steps":1500,"learning_rate":0.1,"runs":mixed,
                                 "feature_map":"identity"}

# %% [markdown]
# ## 11. 2017 補充：局部梯度與遮住像素，各算一次
# 自製分數 s(x)=x₁²+3x₂，x=[0.5,1]。Saliency 算目前位置的微分；遮擋把選定像素直接換成 0，再量分數下降。
# %%
sample = torch.tensor([0.5,1.],requires_grad=True)
s = sample[0]**2+3*sample[1]
saliency = torch.autograd.grad(s,sample)[0].abs()
drops=[]
for i in range(2):
    removed=sample.detach().clone()
    removed[i]=0
    drops.append(float(s.detach()-(removed[0]**2+3*removed[1])))
print("score",s.item(),"; absolute derivative:",saliency.tolist(),"; zero-occlusion drop:",drops)
assert saliency.tolist()==[1.,3.] and drops==[.25,3.]
results["saliency_occlusion"]={"input":sample.detach().tolist(),"score":s.item(),
 "saliency":saliency.tolist(),"zero_occlusion_drop":drops}

# %% [markdown]
# ## 12. Pooling 會把兩個不同盤面合併
# 兩個 2×2 盤面只有白棋位置不同，對整塊取 max 後都剩 1。試著換成平均，再比較結果。
# %%
board_a = torch.tensor([[1.,0.],[0.,-1.]])
board_b = torch.tensor([[1.,-1.],[0.,0.]])
print("board A:\n",board_a.numpy(),"\nboard B:\n",board_b.numpy())
print("max:",board_a.max().item(),board_b.max().item(),
      "; mean:",board_a.mean().item(),board_b.mean().item())
assert not torch.equal(board_a,board_b) and board_a.max()==board_b.max()
results["board_pooling"]={"a":board_a.tolist(),"b":board_b.tolist(),
 "max":[board_a.max().item(),board_b.max().item()],
 "mean":[board_a.mean().item(),board_b.mean().item()]}

# %% [markdown]
# ## 13. 把剛才實算的數字畫出來
# 下列四張圖直接使用前面 cells 的矩陣與最佳化紀錄；PNG 與結果 JSON 同時存入專案。
# %%
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":12,
 "axes.spines.top":False,"axes.spines.right":False,"figure.facecolor":"#faf8f4",
 "axes.facecolor":"#faf8f4","savefig.facecolor":"#faf8f4"})
def heat(ax,data,title,cmap="RdBu_r",vmin=None,vmax=None,numbers=True):
    arr=np.asarray(data)
    im=ax.imshow(arr,cmap=cmap,vmin=vmin,vmax=vmax,aspect="equal")
    ax.set_title(title,pad=12)
    ax.set_xticks(range(arr.shape[1]));ax.set_yticks(range(arr.shape[0]))
    if numbers:
        for r in range(arr.shape[0]):
            for c in range(arr.shape[1]):
                ax.text(c,r,f"{arr[r,c]:.2g}",ha="center",va="center",fontsize=13,
                        color="#17212d",bbox={"facecolor":"white","alpha":.72,"edgecolor":"none","pad":1})
    return im
fig,ax=plt.subplots(figsize=(12,5))
ax.imshow(M.numpy(),cmap="RdBu_r",vmin=-1,vmax=1,aspect="auto")
ax.set(title="One shared 3 x 3 filter becomes a 16 x 36 matrix",
       xlabel="Flattened input position (1...36)",ylabel="Output position (1...16)")
ax.set_xticks(np.arange(0,36,3),np.arange(1,37,3));ax.set_yticks(np.arange(0,16,2),np.arange(1,17,2))
fig.tight_layout();fig.savefig(FIG/"01-sparse-matrix.png",dpi=150);plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(12,4))
heat(axs[0],grad_sum[0,0],"Gradient: sum all locations",vmin=-1,vmax=1)
heat(axs[1],grad_one[0,0],"Gradient: one location",vmin=-1,vmax=1)
heat(axs[2],changed_img[0,0],"Input after one ascent step",vmin=-.1,vmax=.1)
fig.tight_layout();fig.savefig(FIG/"02-input-gradient.png",dpi=150,bbox_inches="tight",pad_inches=.12);plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(12,4))
heat(axs[0],features,"F: original positions",cmap="Blues",vmin=0,vmax=3)
heat(axs[1],permuted,"F: reordered positions",cmap="Blues",vmin=0,vmax=3)
heat(axs[2],gram,"Same Gram matrix",cmap="YlOrBr",vmin=0,vmax=10)
fig.tight_layout();fig.savefig(FIG/"03-gram-permutation.png",dpi=150,bbox_inches="tight",pad_inches=.12);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(11,4.2))
for alpha,history in histories.items():
    axs[0].plot(history[:,0],history[:,1],label=f"alpha = {alpha:g}")
    axs[1].plot(history[:,0],history[:,2],label=f"alpha = {alpha:g}")
for ax,title in zip(axs,["Content loss","Style loss"]):
    ax.set(title=title,xlabel="Gradient step");ax.grid(alpha=.2);ax.legend()
fig.tight_layout();fig.savefig(FIG/"04-content-style-tradeoff.png",dpi=150);plt.close(fig)
results["figures"]=["assets/figures/cnn-2016/"+p.name for p in sorted(FIG.glob("*.png"))]
(OUT/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
print("wrote",len(results["figures"]),"figures and experiments/output/cnn-2016/results.json")
print("All numerical sections executed.")

# %% [markdown]
# ## 接著改哪裡？
# - 把 stride 改成 2，再預測矩陣 M 的列數。
# - 把 λ 改成 0.3，看看第二個像素是否留下來。
# - 把 Dream 的放大倍率改成 1.5，固定 target 後比較兩次更新。
# - 同時重排 F 的欄與 P 的欄，重新檢查 content loss；再只重排 F。
# - 把 style 權重 β 改成 2，觀察最後兩張曲線怎麼走。
# 
# 原影片的手寫數字合成圖與照片變形結果在講義中逐張對照；這份跟做本保留可以逐數重算的小型實驗。
