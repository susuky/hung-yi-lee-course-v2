# -*- coding: utf-8 -*-
"""Fall 2017 Word Representation + Sequence Modeling: reproducible calculations."""

from pathlib import Path
import json, sys
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
if ROOT.name == "notebooks" and (ROOT.parent / "content").exists():
    ROOT = ROOT.parent
ASSET_DIR = ROOT / "assets/experiments/word-representation-sequence-2017-fall"
RESULT_DIR = ROOT / "experiments/results/word-representation-sequence-2017-fall"
ASSET_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)
np.set_printoptions(precision=6, suppress=True)
plt.rcParams.update({"font.size": 11, "figure.dpi": 120, "savefig.dpi": 160})

def save_plot(fig, name):
    path = ASSET_DIR / name
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    if "get_ipython" in globals():
        from IPython.display import display, Image
        display(Image(filename=str(path)))
    return path

def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

def cosine_matrix(E):
    Z = E / np.linalg.norm(E, axis=1, keepdims=True)
    return Z @ Z.T

def show_matrix(ax, M, labels, title, vmin=None, vmax=None, cmap="Blues", fmt=".2f"):
    im = ax.imshow(M, vmin=vmin, vmax=vmax, cmap=cmap)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_title(title, pad=12)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            normed = im.norm(M[i, j])
            text_color = "white" if normed > .73 or (cmap == "RdBu_r" and normed < .15) else "#16212b"
            ax.text(j, i, format(M[i, j], fmt), ha="center", va="center",
                    fontsize=9, color=text_color)
    return im

results = {"python":sys.version.split()[0], "numpy":np.__version__, "matplotlib":matplotlib.__version__}

sentences = [["I","love","NTU"], ["I","love","deep","learning"], ["I","enjoy","learning"]]
vocab = ["I","love","enjoy","NTU","deep","learning"]
idx = {w:i for i,w in enumerate(vocab)}

def count_neighbors(corpus, vocabulary, radius=1):
    ids = {w:i for i,w in enumerate(vocabulary)}
    M = np.zeros((len(vocabulary), len(vocabulary)), dtype=float)
    pairs = []
    for words in corpus:
        for t, center in enumerate(words):
            for j in range(max(0,t-radius), min(len(words),t+radius+1)):
                if j != t:
                    outside = words[j]
                    M[ids[center],ids[outside]] += 1
                    pairs.append((center,outside))
    return M,pairs

X,pairs = count_neighbors(sentences,vocab)
expected = np.array([[0,2,1,0,0,0], [2,0,0,1,1,0], [1,0,0,0,0,1],
                     [0,1,0,0,0,0], [0,1,0,0,0,1], [0,0,1,0,1,0]],dtype=float)
np.testing.assert_array_equal(X,expected)
print("詞表",vocab)
print(X.astype(int))
print("有方向的訓練詞對數 =",len(pairs),"; 矩陣總和 =",int(X.sum()))
print("中心 love 的訓練詞對：",[p for p in pairs if p[0]=="love"])
print("各中心詞的鄰居總次數 =",X.sum(axis=1).astype(int))
results.update({"vocab":vocab,"sentences":sentences,"X":X.tolist(),"pairs":pairs})

love,enjoy = idx["love"],idx["enjoy"]
raw_cos = cosine(X[love],X[enjoy])
onehot = np.eye(len(vocab))
print("love/enjoy 直接共現 =",X[love,enjoy])
print("共現列內積 =",float(X[love] @ X[enjoy]))
print("共現 cosine =",raw_cos)
print("one-hot cosine =",cosine(onehot[love],onehot[enjoy]))
print("one-hot 距離 =",np.linalg.norm(onehot[love]-onehot[enjoy]))
results["raw_cosine_love_enjoy"] = raw_cos

U,s,Vt = np.linalg.svd(X,full_matrices=False)
# 同時翻轉 U 的一欄與 Vt 的對應一列，讓表格方向固定；乘積不變。
for j in range(len(s)):
    pivot = np.argmax(np.abs(U[:,j]))
    if U[pivot,j] < 0:
        U[:,j] *= -1
        Vt[j,:] *= -1
k=3
Uk,Sk,Vk = U[:,:k],s[:k],Vt[:k,:].T
E = Uk * Sk
Xk = E @ Vk.T
np.testing.assert_allclose((U*s) @ Vt,X,atol=1e-12)
rank_rows=[]
for rank in range(1,len(s)+1):
    Xr=(U[:,:rank]*s[:rank]) @ Vt[:rank,:]
    error=float(np.linalg.norm(X-Xr))
    predicted=float(np.sqrt(np.sum(s[rank:]**2)))
    np.testing.assert_allclose(error,predicted,atol=1e-12)
    rank_rows.append({"rank":rank,"frobenius_error":error,
                      "retained_squared_energy":float(np.sum(s[:rank]**2)/np.sum(s**2))})
print("奇異值 =",s)
print("X、U3、Sigma3、V3.T、X3 的形狀 =",X.shape,Uk.shape,np.diag(Sk).shape,Vk.T.shape,Xk.shape)
for row in rank_rows: print(row)
print("rank-3 近似：\n",Xk)
results.update({"singular_values":s.tolist(),"Uk":Uk.tolist(),"UkSigma":E.tolist(),
                "Vk":Vk.tolist(),"Xk":Xk.tolist(),"rank_results":rank_rows})
fig,axes=plt.subplots(1,2,figsize=(11.5,5))
show_matrix(axes[0],X,vocab,"Observed counts",vmin=0,vmax=2,fmt=".0f")
im=show_matrix(axes[1],Xk,vocab,"Rank-3 reconstruction",vmin=-2,vmax=2,cmap="RdBu_r")
fig.colorbar(im,ax=axes[1],shrink=.75,label="Reconstructed value")
fig.subplots_adjust(wspace=.38,bottom=.20)
_ = save_plot(fig,"cooccurrence-and-rank3.png")

fig,axes=plt.subplots(1,2,figsize=(10.8,4.3))
ranks=np.arange(1,len(s)+1)
axes[0].bar(ranks,s,color="#126b87")
axes[0].set(xlabel="Component",ylabel="Singular value",xticks=ranks,title="Six singular values")
axes[1].plot(ranks,[r["frobenius_error"] for r in rank_rows],"o-",color="#b34431")
axes[1].set(xlabel="Retained rank",ylabel="Frobenius error",xticks=ranks,title="What truncation costs")
axes[1].grid(alpha=.2)
fig.tight_layout()
_ = save_plot(fig,"singular-values-and-error.png")

print("每列依序為",vocab)
print("U3 =\n",Uk)
print("U3 Sigma3 =\n",E)
cos_u=cosine(Uk[love],Uk[enjoy])
cos_us=cosine(E[love],E[enjoy])
print("love/enjoy：原共現、U3、U3Sigma3 cosine =",raw_cos,cos_u,cos_us)
np.testing.assert_allclose(X @ Vk,E,atol=1e-12)
np.testing.assert_allclose((X @ Vk)/Sk,Uk,atol=1e-12)
results["geometry"]={"raw_cosine":raw_cos,"Uk_cosine":cos_u,"UkSigma_cosine":cos_us}
fig,axes=plt.subplots(1,3,figsize=(15,4.7))
for ax,M,title in zip(axes,[cosine_matrix(X),cosine_matrix(Uk),cosine_matrix(E)],
                       ["Raw count vectors","U3 coordinates","U3 Sigma3 coordinates"]):
    show_matrix(ax,M,vocab,title,vmin=-1,vmax=1,cmap="RdBu_r")
fig.subplots_adjust(wspace=.37,bottom=.22)
_ = save_plot(fig,"coordinate-geometry.png")

q=np.array([[1,0,0,0,0,1]],dtype=float)
q_us=q @ Vk
q_u=q_us/Sk
q_hat=q_us @ Vk.T
np.testing.assert_allclose(q_u[0],Uk[enjoy],atol=1e-12)
np.testing.assert_allclose(q_us[0],E[enjoy],atol=1e-12)
vocab_new=vocab+["prefer"]
Xnew,pairs_new=count_neighbors(sentences+[["I","prefer","learning"]],vocab_new)
_,snew,_=np.linalg.svd(Xnew,full_matrices=False)
print("q、V3、Sigma3^-1 的形狀 =",q.shape,Vk.shape,np.diag(1/Sk).shape)
print("prefer 的 U3 座標 =",q_u)
print("prefer 的 U3Sigma3 座標 =",q_us)
print("舊空間中的重建 =",q_hat)
print("新詞列投影誤差 =",np.linalg.norm(q-q_hat))
print("擴充詞表後的完整矩陣：\n",Xnew.astype(int))
print("重新分解的前 3 個奇異值 =",snew[:3])
results["fold_in"]={"q":q.tolist(),"Uk_coordinates":q_u.tolist(),"UkSigma_coordinates":q_us.tolist(),
                    "reconstruction":q_hat.tolist(),"error":float(np.linalg.norm(q-q_hat)),
                    "expanded_X":Xnew.tolist(),"refitted_singular_values":snew.tolist()}

Vcenter=Uk*np.sqrt(Sk)
Uoutside=Vk*np.sqrt(Sk)
Vinitial=Vcenter.copy()
Uinitial=Uoutside.copy()
counts=X.sum(axis=1)
Npairs=float(X.sum())

def softmax_and_logp(scores):
    shifted=scores-scores.max(axis=1,keepdims=True)
    logp=shifted-np.log(np.exp(shifted).sum(axis=1,keepdims=True))
    return np.exp(logp),logp

def objective_and_grads(Vc,Uo):
    P,logp=softmax_and_logp(Vc @ Uo.T)
    loss=float(-np.sum(X*logp)/Npairs)
    G=(counts[:,None]*P-X)/Npairs
    return loss,G @ Uo,G.T @ Vc,P

initial_loss,dV,dU,Pinitial=objective_and_grads(Vcenter,Uoutside)
scores=Vcenter @ Uoutside.T
np.testing.assert_allclose(scores,Xk,atol=1e-12)
target_love=X[love]/counts[love]
print("中心 love：詞、內積分數、初始機率、觀測比例")
for w,z,p,t in zip(vocab,scores[love],Pinitial[love],target_love):
    print(w,round(float(z),6),round(float(p),6),round(float(t),6))
print("love 四個鄰居的負 log 機率總和 =",float(-(X[love]*np.log(Pinitial[love])).sum()))
print("全部 14 詞對的平均 loss =",initial_loss)
results["skipgram_initial"]={"scores_love":scores[love].tolist(),
                            "probability_love":Pinitial[love].tolist(),
                            "target_love":target_love.tolist(),"mean_pair_loss":initial_loss}

eps=1e-5
plus=Vcenter.copy();minus=Vcenter.copy()
plus[love,0]+=eps;minus[love,0]-=eps
finite=(objective_and_grads(plus,Uoutside)[0]-objective_and_grads(minus,Uoutside)[0])/(2*eps)
analytic=float(dV[love,0])
print("解析梯度 =",analytic,"; 中央差分 =",finite,"; 絕對差 =",abs(analytic-finite))
np.testing.assert_allclose(analytic,finite,atol=1e-9,rtol=1e-6)

history=[]
lr=.7
steps=1500
for step in range(steps+1):
    loss,dV,dU,P=objective_and_grads(Vcenter,Uoutside)
    if step%50==0:history.append([step,loss])
    if step<steps:
        Vcenter-=lr*dV
        Uoutside-=lr*dU
final_loss,_,_,Pfinal=objective_and_grads(Vcenter,Uoutside)
empirical=X/counts[:,None]
positive=X>0
entropy_floor=float(-np.sum(X[positive]*np.log(empirical[positive]))/Npairs)
print("初始、最後 loss =",initial_loss,final_loss)
print("若每列分布都能自由設定，觀測熵的最佳平均 loss =",entropy_floor)
print("最後中心 love 的機率 =",Pfinal[love])
print("每列機率總和 =",Pfinal.sum(axis=1))
np.testing.assert_allclose(Pfinal.sum(axis=1),np.ones(len(vocab)),atol=1e-12)
assert final_loss<initial_loss
results["skipgram_training"]={"steps":steps,"learning_rate":lr,
                              "initial_loss":initial_loss,"final_loss":final_loss,
                              "empirical_entropy_floor":entropy_floor,"history":history,
                              "probability_love":Pfinal[love].tolist(),
                              "Vcenter":Vcenter.tolist(),"Uoutside":Uoutside.tolist(),
                              "gradient_check":{"analytic":analytic,"finite_difference":finite,
                                                "absolute_error":abs(analytic-finite)}}
fig,axes=plt.subplots(1,2,figsize=(12,4.7))
axes[0].plot(*np.array(history).T,color="#126b87",label="3-dimensional model")
axes[0].axhline(entropy_floor,ls="--",color="#b34431",label="Empirical entropy")
axes[0].set(xlabel="Update",ylabel="Mean pair negative log likelihood",title="Full-softmax Skip-gram")
axes[0].legend(fontsize=9);axes[0].grid(alpha=.2)
positions=np.arange(len(vocab));width=.25
for shift,values,label,color in [(-width,Pinitial[love],"Initial","#a6cedb"),(0,Pfinal[love],"After updates","#126b87"),(width,target_love,"Observed","#b34431")]:
    axes[1].bar(positions+shift,values,width,label=label,color=color)
axes[1].set(xticks=positions,xticklabels=vocab,ylabel="Probability",title="Outside word given love")
axes[1].tick_params(axis="x",rotation=45);axes[1].legend(fontsize=9)
fig.tight_layout()
_ = save_plot(fig,"skipgram-learning.png")

catdog=np.array([[1.,0.],[1.,0.]])
head=np.array([0.,1.])
p=1/(1+np.exp(-(catdog @ head)))
same=catdog-.4*(p-np.array([1.,1.]))[:,None]*head
different=catdog-.4*(p-np.array([0.,1.]))[:,None]*head
print("同標籤 cat、dog =",same,"; cosine =",cosine(*same))
print("異標籤 cat、dog =",different,"; cosine =",cosine(*different))
results["task_finetune"]={"same_labels":same.tolist(),"different_labels":different.tolist(),
                         "same_cosine":cosine(*same),"different_cosine":cosine(*different)}

words=["這","規格","有","誠意"]
A=np.array([[.2,.6,.3,.4],[.9,.8,.1,.1],[.1,.3,.1,.7],[.5,.0,.6,.4]])
perm=[0,3,2,1]
B=A[perm]
print("原順序 =",words)
print("換位後 =",[words[i] for i in perm])
print("sum =",A.sum(axis=0),"; mean =",A.mean(axis=0))
print("兩句 sum 相同：",np.allclose(A.sum(axis=0),B.sum(axis=0)))
print("兩句 concat 距離 =",np.linalg.norm(A.ravel()-B.ravel()))
np.testing.assert_allclose(A.sum(axis=0),[1.7,1.7,1.1,1.6])
np.testing.assert_allclose(A.mean(axis=0),[.425,.425,.275,.4])
results["sequence"]={"words":words,"vectors":A.tolist(),"permutation":perm,
                     "sum":A.sum(axis=0).tolist(),"mean":A.mean(axis=0).tolist(),
                     "concat_distance":float(np.linalg.norm(A.ravel()-B.ravel()))}

def linear_recurrence(inputs):
    h=np.zeros(inputs.shape[1]);states=[h.copy()]
    for x in inputs:
        h=.5*h+x
        states.append(h.copy())
    return np.array(states)

HA,HB=linear_recurrence(A),linear_recurrence(B)
weights=np.array([.125,.25,.5,1.])
np.testing.assert_allclose(HA[-1],weights @ A)
print("原順序的各步狀態：\n",HA)
print("換位後的各步狀態：\n",HB)
print("最後狀態距離 =",np.linalg.norm(HA[-1]-HB[-1]))
results["sequence"].update({"rnn_states_original":HA.tolist(),"rnn_states_permuted":HB.tolist(),
                            "rnn_final_distance":float(np.linalg.norm(HA[-1]-HB[-1]))})
fig,ax=plt.subplots(figsize=(8.4,4.5))
ax.plot(range(5),HA[:,0],"o-",lw=2,color="#126b87",label="this / specification / have / sincerity")
ax.plot(range(5),HB[:,0],"s--",lw=2,color="#b34431",label="this / sincerity / have / specification")
ax.set(xticks=range(5),xlabel="Words read",ylabel="First coordinate of h",title="Order changes the recurrent state")
ax.legend(fontsize=9);ax.grid(alpha=.2)
fig.tight_layout()
_ = save_plot(fig,"order-and-state.png")

def combine(a,b):return a+2*b
def local_windows(inputs):
    windows=np.array([combine(inputs[i],inputs[i+1]) for i in range(len(inputs)-1)])
    return windows,windows.max(axis=0)
WA,PA=local_windows(A)
WB,PB=local_windows(B)
balanced=combine(combine(A[0],A[1]),combine(A[2],A[3]))
left_branch=combine(combine(combine(A[0],A[1]),A[2]),A[3])
print("原順序的相鄰窗口：\n",WA)
print("換位後的相鄰窗口：\n",WB)
print("max pooling 原順序／換位 =",PA,PB)
print("((這 規格) (有 誠意)) =",balanced)
print("(((這 規格) 有) 誠意) =",left_branch)
results["sequence"].update({"local_windows_original":WA.tolist(),"local_windows_permuted":WB.tolist(),
                            "max_pool_original":PA.tolist(),"max_pool_permuted":PB.tolist(),
                            "balanced_tree":balanced.tolist(),"left_branch_tree":left_branch.tolist()})

Xradius2,_=count_neighbors(sentences,vocab,2)
print("半徑 2 的 love→learning =",Xradius2[love,idx["learning"]])
print("兩種樹形差 =",balanced-left_branch,"; 2*誠意 =",2*A[3])
np.testing.assert_allclose(balanced-left_branch,2*A[3])
results["exercise_results"]={"radius2_love_learning":float(Xradius2[love,idx["learning"]]),
                             "tree_difference":(balanced-left_branch).tolist()}
out=RESULT_DIR/"results.json"
out.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
print("結果已寫入",out.relative_to(ROOT).as_posix())

