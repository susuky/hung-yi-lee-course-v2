"""2019 More about Auto-encoder: small, executable calculations.
Run from the project root:
.qa\\torch-env\\Scripts\\python.exe experiments\\more_autoencoder_2019.py
"""
from pathlib import Path
import io
import json
import contextlib
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/results/more_autoencoder_2019.json"
FIG = ROOT / "assets/figures/more-autoencoder-2019"
torch.set_default_dtype(torch.float64)

def plain(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().tolist()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x

def calculations():
    r = {}
    p = torch.tensor([0.9, 0.8, 0.2, 0.1])
    y = torch.tensor([1., 1., 0., 0.])
    a = torch.logit(p).requires_grad_()
    bce = torch.nn.functional.binary_cross_entropy_with_logits(a, y)
    bce.backward()
    r["matching"] = dict(probabilities=plain(p), labels=plain(y),
        mean_bce=bce.item(), collapsed_bce=float(np.log(2)),
        logit_gradients=plain(a.grad))

    scores = torch.tensor([2., 1., 0., -1.], requires_grad=True)
    nce = torch.nn.functional.cross_entropy(scores[None, :], torch.tensor([0]))
    nce.backward()
    r["contrastive"] = dict(scores=plain(scores), probabilities=plain(scores.softmax(0)),
        loss=nce.item(), gradient=plain(scores.grad), random_loss=float(np.log(4)),
        log_n_minus_loss=float(np.log(4)-nce.item()),
        context=[1., 0.], future_vectors=[[2.,0.],[1.,1.],[0.,2.],[-1.,0.]])

    x = np.array([1.,3.,5.,7.])
    x2 = 2*x+10
    mu, std = x.mean(), x.std()
    normalized = (x-mu)/std
    shifted = (x2-x2.mean())/x2.std()
    adain = 2*normalized+10
    r["normalization"] = dict(x=plain(x), affine_x=plain(x2), mean=mu,
        std=std, normalized=plain(normalized), affine_normalized=plain(shifted),
        gamma=2., beta=10., adain=plain(adain), adain_mean=adain.mean(),
        adain_std=adain.std(), epsilon_for_hand_calculation=0.)

    pi = np.array([0.6,0.3,0.1])
    u = np.array([0.2,0.8,0.5])
    noise = -np.log(-np.log(u))
    perturbed = np.log(pi)+noise
    relaxed = {}
    for temp in [2.,1.,0.5,0.1]:
        q = np.exp((perturbed-perturbed.max())/temp)
        relaxed[str(temp)] = plain(q/q.sum())
    r["gumbel"] = dict(pi=plain(pi), uniform=plain(u), noise=plain(noise),
        perturbed_logits=plain(perturbed), selected_index=int(perturbed.argmax()),
        temperatures=relaxed)

    z = torch.tensor([0.8,0.2], requires_grad=True)
    book = torch.tensor([[0.,0.],[1.,0.],[0.,1.],[1.,1.]], requires_grad=True)
    dist = ((book-z)**2).sum(1)
    selected = int(dist.argmin())
    e = book[selected]
    # Forward value = e; backward reconstruction gradient goes to z.
    z_st = z + (e-z).detach()
    target = torch.tensor([1.,1.])
    reconstruction = ((z_st-target)**2).sum()
    codebook = ((z.detach()-e)**2).sum()
    beta = 0.25
    commitment = beta*((z-e.detach())**2).sum()
    loss = reconstruction+codebook+commitment
    loss.backward()
    step = 0.1
    r["vq"] = dict(encoder=plain(z), codebook=plain(book), distances=plain(dist),
        selected_index=selected, selected_vector=plain(e),
        decoder_target=plain(target), reconstruction=reconstruction.item(),
        codebook_loss=codebook.item(), commitment_loss=commitment.item(), beta=beta,
        total_loss=loss.item(), encoder_gradient=plain(z.grad),
        codebook_gradient=plain(book.grad), step=step,
        next_encoder=plain(z-step*z.grad), next_codebook=plain(book-step*book.grad))

    logits = torch.tensor([np.log(0.6),np.log(0.4)], requires_grad=True)
    rewards = torch.tensor([2.,0.])
    probs = logits.softmax(0)
    expected = (probs*rewards).sum()
    expected.backward()
    baseline = expected.detach()
    advantage = rewards-baseline
    pg = sum(probs[i].detach()*advantage[i]*
             (torch.eye(2)[i]-probs.detach()) for i in range(2))
    r["policy_gradient"] = dict(probabilities=plain(probs), rewards=plain(rewards),
        expected_reward=expected.item(), baseline=baseline.item(),
        advantages=plain(advantage), reward_gradient=plain(logits.grad),
        score_function_gradient=plain(pg), loss_gradient=plain(-logits.grad),
        prefix_scores=[0.2,0.5,0.1],
        prefix_rewards=[0.2,0.3,-0.4], discount=0.9,
        discounted_returns=[0.146,-0.06,-0.4])

    r["capacity"] = dict(one_hot_categories=1024, binary_bits=10,
        binary_patterns=2**10, tokens_per_second=50, bits_per_token=10,
        nominal_bits_per_second=500)
    return r

def figures(r):
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size":12, "axes.spines.top":False,
                         "axes.spines.right":False, "figure.facecolor":"#faf8f4",
                         "axes.facecolor":"#faf8f4"})
    colors=["#186b75","#d18c47","#9c5570","#5869a4"]
    fig, ax = plt.subplots(figsize=(9,4.8), constrained_layout=True)
    vals=[r["matching"]["mean_bce"],r["matching"]["collapsed_bce"]]
    bars=ax.bar(["Distinct, matched codes","One constant code"],vals,
                color=[colors[0],colors[1]],width=.55)
    ax.bar_label(bars,labels=[f"{v:.6f}" for v in vals],padding=6)
    ax.set(ylim=(0,.82),ylabel="Mean binary cross-entropy (nats)",
           title="Four balanced image-code pairs")
    fig.savefig(FIG/"matching-loss.png",dpi=160);plt.close(fig)

    fig, (a,b)=plt.subplots(1,2,figsize=(10,4.8),constrained_layout=True)
    q=np.array(r["contrastive"]["probabilities"]);grad=np.array(r["contrastive"]["gradient"])
    labs=["True","Negative 1","Negative 2","Negative 3"]
    bars=a.bar(labs,q,color=colors);a.bar_label(bars,fmt="%.3f",padding=4)
    a.set(ylim=(0,.78),ylabel="Candidate probability",title="Scores: 2, 1, 0, -1")
    b.axhline(0,color="#777777",linewidth=.8)
    bars=b.bar(labs,grad,color=colors);b.bar_label(bars,fmt="%.3f",padding=4)
    b.set(ylim=(-.46,.36),ylabel="d loss / d score",title="Gradient descent raises the true score")
    for axis in [a,b]:axis.tick_params(axis="x",rotation=25)
    fig.savefig(FIG/"contrastive-step.png",dpi=160);plt.close(fig)

    fig, axes=plt.subplots(1,3,figsize=(12,4.4),constrained_layout=True)
    n=r["normalization"];t=np.arange(1,5)
    axes[0].plot(t,n["x"],"o-",color=colors[0],label="x")
    axes[0].plot(t,n["affine_x"],"s--",color=colors[1],label="2x + 10")
    axes[0].set(title="Two channel sequences");axes[0].legend()
    axes[1].plot(t,n["normalized"],"o-",color=colors[0],label="IN(x)")
    axes[1].plot(t,n["affine_normalized"],"x--",color=colors[1],label="IN(2x + 10)")
    axes[1].set(title="Same normalized pattern");axes[1].legend()
    axes[2].plot(t,n["adain"],"o-",color=colors[2])
    axes[2].axhline(10,color="#777777",ls=":",label="mean = 10")
    axes[2].set(title="AdaIN: scale 2, shift 10");axes[2].legend()
    for axis in axes:axis.set(xlabel="Time position",xticks=t)
    fig.savefig(FIG/"in-adain.png",dpi=160);plt.close(fig)

    fig, ax=plt.subplots(figsize=(7,5.5),constrained_layout=True)
    v=r["vq"];book=np.array(v["codebook"]);z=np.array(v["encoder"])
    after=np.array(v["next_encoder"]);enext=np.array(v["next_codebook"])[v["selected_index"]]
    ax.scatter(book[:,0],book[:,1],s=130,color=colors[0],label="Codebook")
    for i,p in enumerate(book):ax.annotate(f"e{i+1}",p,xytext=(8,7),textcoords="offset points")
    ax.scatter(*z,s=140,marker="*",color=colors[2],label="Encoder z")
    ax.plot([z[0],1],[z[1],0],color="#777777",ls=":",label="Nearest entry")
    ax.annotate("",xy=after,xytext=z,arrowprops=dict(arrowstyle="->",lw=2,color=colors[2]))
    ax.annotate("",xy=enext,xytext=(1,0),arrowprops=dict(arrowstyle="->",lw=2,color=colors[1]))
    ax.annotate("encoder update",after,xytext=(-80,16),textcoords="offset points",color=colors[2])
    ax.annotate("codebook update",enext,xytext=(12,20),textcoords="offset points",color=colors[1])
    ax.set(xlim=(-.2,1.45),ylim=(-.2,1.2),xlabel="Coordinate 1",ylabel="Coordinate 2",
           title="VQ: assignment first, two separate updates")
    ax.set_aspect("equal");ax.legend(loc="upper left",bbox_to_anchor=(1.02,1),fontsize=10)
    fig.savefig(FIG/"vq-step.png",dpi=160);plt.close(fig)

def notebook(r):
    sections = [
      ("# More about Auto-encoder：六個可以直接改數字的練習\n\n配合 more-autoencoder-2019 講義。每一格先預測，再執行。以下都是講義另設的算例；每格的輸入值可直接改。", None),
      ("## 準備\n\n需要 NumPy 與 PyTorch；本檔已保留執行輸出。",
       "import json\nimport numpy as np\nimport torch\ntorch.set_default_dtype(torch.float64)\nprint('NumPy / PyTorch ready')"),
      ("## 1. 配對 BCE\n\n試著把 p 全部改為 0.5，或交換兩個負例的機率。",
       "p = torch.tensor([0.9, 0.8, 0.2, 0.1])\ny = torch.tensor([1., 1., 0., 0.])\nlogits = torch.logit(p).requires_grad_()\nloss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)\nloss.backward()\nprint('mean BCE:', loss.item())\nprint('d loss / d logits:', logits.grad.tolist())\nprint('balanced constant-code baseline:', np.log(2))"),
      ("## 2. 候選分類 / InfoNCE\n\n第一個是真候選。把 scores 全部改為 0，應得到每類 0.25、loss=log(4)。",
       "scores = torch.tensor([2., 1., 0., -1.], requires_grad=True)\ntrue_index = 0\nloss = torch.nn.functional.cross_entropy(scores[None,:], torch.tensor([true_index]))\nloss.backward()\nprint('probabilities:', scores.softmax(0).detach().tolist())\nprint('loss:', loss.item())\nprint('d loss / d scores:', scores.grad.tolist())\nprint('uniform-choice baseline:', np.log(len(scores)))"),
      ("## 3. IN / AdaIN\n\n這組非零變異的手算例取 epsilon=0。把 affine_x 改成 -2*x+10，觀察 IN 結果反號。",
       "x = np.array([1.,3.,5.,7.])\naffine_x = 2*x+10\nepsilon = 0.\ngamma, beta = 2., 10.\ndef instance_norm(a):\n    return (a-a.mean()) / np.sqrt(a.var()+epsilon)\nnormalized = instance_norm(x)\nadain = gamma*normalized+beta\nprint('mean / std:', x.mean(), x.std())\nprint('IN(x):', normalized.tolist())\nprint('IN(affine_x):', instance_norm(affine_x).tolist())\nprint('AdaIN:', adain.tolist())\nprint('AdaIN mean / std:', adain.mean(), adain.std())"),
      ("## 4. Gumbel-Softmax\n\n固定同一組噪聲再改溫度，才看得清溫度本身的作用。",
       "pi = np.array([0.6,0.3,0.1])\nu = np.array([0.2,0.8,0.5])\ng = -np.log(-np.log(u))\na = np.log(pi)+g\nprint('perturbed logits:', a.tolist())\nprint('selected class (1-based):', int(a.argmax()+1))\nfor tau in [2.,1.,0.5,0.1]:\n    y = np.exp((a-a.max())/tau)\n    y /= y.sum()\n    print('tau =', tau, 'sample =', y.tolist())"),
      ("## 5. VQ 的一次更新\n\n先猜最近哪個 code，再猜重建梯度與 commitment 會怎樣合起來。把 beta 改為 0，觀察 encoder 與 codebook 的更新分別如何改變。",
       "z = torch.tensor([0.8,0.2], requires_grad=True)\nbook = torch.tensor([[0.,0.],[1.,0.],[0.,1.],[1.,1.]], requires_grad=True)\ntarget = torch.tensor([1.,1.])\nbeta, eta = 0.25, 0.1\ndistances = ((book-z)**2).sum(1)\nk = int(distances.argmin())\ne = book[k]\nz_st = z + (e-z).detach()\nreconstruction = ((z_st-target)**2).sum()\ncodebook_loss = ((z.detach()-e)**2).sum()\ncommitment = beta*((z-e.detach())**2).sum()\nloss = reconstruction+codebook_loss+commitment\nloss.backward()\nprint('squared distances:', distances.detach().tolist())\nprint('selected entry (1-based):', k+1)\nprint('loss terms:', reconstruction.item(), codebook_loss.item(), commitment.item())\nprint('total:', loss.item())\nprint('encoder gradient:', z.grad.tolist())\nprint('selected-entry gradient:', book.grad[k].tolist())\nprint('next encoder:', (z-eta*z.grad).detach().tolist())\nprint('next entry:', (e-eta*book.grad[k]).detach().tolist())"),
      ("## 6. 兩個文字候選的 policy gradient\n\n將 rewards 改成 [2,2]；兩個候選同樣好時，期望獎勵不再隨 logits 改變。",
       "logits = torch.tensor([np.log(0.6),np.log(0.4)], requires_grad=True)\nrewards = torch.tensor([2.,0.])\np = logits.softmax(0)\nexpected = (p*rewards).sum()\nexpected.backward()\nbaseline = expected.detach()\nadvantage = rewards-baseline\nscore_function = sum(p[i].detach()*advantage[i]*(torch.eye(2)[i]-p.detach()) for i in range(2))\nprint('expected reward:', expected.item())\nprint('advantages:', advantage.tolist())\nprint('direct reward gradient:', logits.grad.tolist())\nprint('score-function expected gradient:', score_function.tolist())\nprint('negative-reward loss gradient:', (-logits.grad).tolist())"),
      ("## 7. 每個前綴的回饋\n\n修改 prefix_scores 或 discount，追蹤最後一步的變化如何影響前面的 return。",
       "prefix_scores = np.array([0.2,0.5,0.1])\ndiscount = 0.9\nincrements = np.diff(np.r_[0.,prefix_scores])\nreturns = np.array([sum(discount**(j-i)*increments[j] for j in range(i,len(increments))) for i in range(len(increments))])\nprint('prefix increments:', increments.tolist())\nprint('discounted returns:', returns.tolist())"),
      ("## 8. 索引容量\n\n改變代碼率或 codebook 大小。log2(K) 是理想的每 token 索引容量；固定長度的 bits 數取 ceil(log2(K))。",
       "K = 1024\ntokens_per_second = 50\nbits_per_token = int(np.ceil(np.log2(K)))\nprint('bits per token:', bits_per_token)\nprint('fixed-length nominal bits/s:', tokens_per_second*bits_per_token)"),
      ("## 對照解答\n\n1. 配對全部設 0.5：BCE = 0.693147。\n2. 四候選全部同分：每類 0.25，loss = 1.386294。\n3. 負縮放：IN 結果反號。\n4. VQ beta=0：encoder 更新到 [0.8,0.4]，entry 仍更新到 [0.96,0.04]。\n5. 兩個摘要同樣得到 2：期望獎勵對 logits 的梯度為 [0,0]。\n\n逐項說出讓結果改變的是哪一個 loss 或哪一個導數。", None)
    ]
    cells=[]; env={"__name__":"__notebook__"}; count=0
    for md, code in sections:
        cells.append({"cell_type":"markdown","metadata":{},"source":md.splitlines(True)})
        if code:
            count+=1; buf=io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(code, env)
            cells.append({"cell_type":"code","metadata":{},"source":code.splitlines(True),
                "execution_count":count,
                "outputs":[{"output_type":"stream","name":"stdout","text":buf.getvalue().splitlines(True)}]})
    data={"nbformat":4,"nbformat_minor":4,
          "metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
                      "language_info":{"name":"python","version":"3"}},
          "cells":cells}
    (ROOT/"experiments/more_autoencoder_2019_follow_along.ipynb").write_text(
        json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")

if __name__=="__main__":
    result=calculations()
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    figures(result)
    notebook(result)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    print("Saved:",OUT)
