"""Numerical companion to spring 2025 HW3. All text samples are declared fixtures."""
from pathlib import Path
import sys, json, ast, warnings, argparse
ROOT = Path(__file__).resolve().parents[1]
PINNED = ROOT / ".qa/spring-hw3-transformer2025-packages"
if PINNED.exists():
    sys.path.insert(0, str(PINNED))
import numpy as np, torch, transformers, nltk
from transformers.generation.logits_process import TopKLogitsWarper, TopPLogitsWarper
from nltk.translate.bleu_score import sentence_bleu
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
torch.set_num_threads(2)
FONT=Path("C:/Windows/Fonts/msjh.ttc")
if FONT.exists():
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(FONT)).get_name()
plt.rcParams.update({"axes.unicode_minus":False,"font.size":12})

def official_self_bleu():
    nb=json.loads((ROOT/"sources/notebooks/spring-hw3-transformer2025-official.ipynb").read_text(encoding="utf-8"))
    tree=ast.parse("".join(nb["cells"][23]["source"]))
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="compute_self_bleu")
    env={"sentence_bleu":sentence_bleu}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),"<official cell 23>","exec"),env)
    return env["compute_self_bleu"]

def run(top_p=.6, output_dir=None, asset_dir=None):
    output_dir=Path(output_dir or ROOT/"experiments/output/spring-hw3-transformer2025")
    asset_dir=Path(asset_dir or ROOT/"assets/notes/spring-hw3-transformer2025")
    output_dir.mkdir(parents=True,exist_ok=True);asset_dir.mkdir(parents=True,exist_ok=True)
    probs=torch.tensor([[.4,.25,.15,.1,.06,.04]],dtype=torch.float64)
    scores=probs.log()
    ids=torch.tensor([[1]])
    k2=TopKLogitsWarper(2)(ids,scores)
    variants={
        "原始分布":scores,
        "只設 top_k=2":k2,
        f"只設 top_p={top_p:g}":TopPLogitsWarper(top_p)(ids,scores),
        f"k=2 後再套 p={top_p:g}":TopPLogitsWarper(top_p)(ids,k2)}
    sampling={}
    for name,s in variants.items():
        sampling[name]={"probabilities":s.softmax(-1)[0].tolist(),
                        "kept_ids":torch.isfinite(s[0]).nonzero().flatten().tolist()}
    sampling["k1"]={"probabilities":TopKLogitsWarper(1)(ids,scores).softmax(-1)[0].tolist()}
    sampling["p0"]={"probabilities":TopPLogitsWarper(0)(ids,scores).softmax(-1)[0].tolist()}
    tied=torch.tensor([[2.,2.,1.]])
    sampling["k1_tied"]={"probabilities":TopKLogitsWarper(1)(ids,tied).softmax(-1)[0].tolist()}
    fig,axes=plt.subplots(2,2,figsize=(11,7.5),layout="constrained")
    for ax,(name,v) in zip(axes.flat,list(sampling.items())[:4]):
        ps=v["probabilities"];ax.bar(list("ABCDEF"),ps,color="#007c91")
        ax.set_ylim(0,1.12);ax.set_title(name);ax.set_ylabel("抽樣機率")
        for i,value in enumerate(ps):
            if value:ax.text(i,value+.025,f"{value:.3f}",ha="center",fontsize=11)
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("同一組 logits，兩個濾網依序改變抽樣機率",fontsize=16)
    fig.savefig(asset_dir/"sampling-filters.png",dpi=150);plt.close(fig)

    templates=[
        "the small red boat is near the quiet harbor",
        "the small blue boat is near the quiet harbor",
        "a fast green train moves across the wide valley",
        "a bright yellow bird sings above the old garden",
        "the patient teacher explains four steps to the class"]
    sentences=[s for s in templates for _ in range(4)]
    n=len(sentences);matrix=np.full((n,n),np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",UserWarning)
        for i,h in enumerate(sentences):
            for j,r in enumerate(sentences):
                if i!=j:matrix[i,j]=sentence_bleu([r.split()],h.split())
        pairwise=float(np.nanmean(matrix))
        official=float(official_self_bleu()(sentences))
        multi=float(np.mean([sentence_bleu([r.split() for j,r in enumerate(sentences) if j!=i],h.split()) for i,h in enumerate(sentences)]))
        short=float(sentence_bleu([["red","boat"]],["red","boat"]))
    bleu={"sentences":sentences,"num_sentences":n,"pairwise_calls":n*(n-1),
          "pairwise_score":pairwise,"official_function_score":official,
          "multi_reference_calls":n,"multi_reference_score":multi,
          "short_identical_two_word_default_bleu4":short,
          "matrix":[[None if np.isnan(v) else float(v) for v in row] for row in matrix]}
    fig,axes=plt.subplots(1,2,figsize=(11.5,5.7),layout="constrained",gridspec_kw={"width_ratios":[1.2,1]})
    im=axes[0].imshow(np.ma.masked_invalid(matrix),vmin=0,vmax=1,cmap="viridis")
    axes[0].set_xlabel("參考句編號");axes[0].set_ylabel("待評句編號")
    axes[0].set_title(f"原作業：{n*(n-1)} 次單參考比較")
    fig.colorbar(im,ax=axes[0],shrink=.75,label="BLEU-4")
    axes[1].bar(["逐對計算\n再平均","每句一次使用\n其餘 19 句"],[pairwise,multi],color=["#007c91","#d55e00"])
    axes[1].set_ylim(0,1.15);axes[1].set_ylabel("平均 BLEU-4")
    for i,v in enumerate([pairwise,multi]):axes[1].text(i,v+.025,f"{v:.4f}",ha="center")
    axes[1].set_title("相同 20 句，參考組合改變分數")
    axes[1].spines[["top","right"]].set_visible(False)
    fig.suptitle("5 種自訂句子各重複 4 次；白色對角線排除自比",fontsize=15)
    fig.savefig(asset_dir/"self-bleu-denominator.png",dpi=150);plt.close(fig)

    h=np.array([[2.,0.],[0.,2.],[9.,9.],[9.,9.]])
    mask=np.array([1,1,0,0])
    plain=h.mean(axis=0);masked=(h*mask[:,None]).sum(axis=0)/mask.sum()
    x=np.array([[.2,0.],[.6,0.]])
    encoder=np.array([1.,-1.]);bias=.1;theta=.5
    z=x@encoder+bias
    feature=z*(z>theta)
    representation={"pooling":{"states":h.tolist(),"mask":mask.tolist(),"plain":plain.tolist(),"masked":masked.tolist()},
                    "jump_relu":{"inputs":x.tolist(),"encoder":encoder.tolist(),"bias":bias,"threshold":theta,"preactivations":z.tolist(),"features":feature.tolist(),"input_cosine":float(x[0]@x[1]/(np.linalg.norm(x[0])*np.linalg.norm(x[1]))) }}
    fig,axes=plt.subplots(1,2,figsize=(11.6,5.3),layout="constrained")
    valid = mask.astype(bool)
    axes[0].scatter(h[valid,0],h[valid,1],s=90,color="#007c91",label="有效位置")
    axes[0].scatter(h[~valid,0],h[~valid,1],s=110,color="#888888",marker="x",label=f"{int((~valid).sum())} 個補齊位置")
    axes[0].scatter([plain[0]],[plain[1]],s=150,color="#d55e00",marker="*",label=f"全位置平均 ({plain[0]:g},{plain[1]:g})")
    axes[0].scatter([masked[0]],[masked[1]],s=120,color="#009e73",marker="D",label=f"遮罩平均 ({masked[0]:g},{masked[1]:g})")
    lower = min(-.5, float(h.min())-.5)
    upper = max(10., float(h.max())+1.)
    axes[0].set(xlim=(lower,upper),ylim=(lower,upper),xlabel="第 1 維",ylabel="第 2 維",title="平均前先決定哪些位置算進去")
    axes[0].legend(fontsize=10,loc="upper left")
    axes[1].bar(["x=(0.2,0)","3x=(0.6,0)"],z,color="#007c91",alpha=.65,label="線性輸出 z")
    axes[1].axhline(theta,color="#d55e00",ls="--",label=f"門檻 θ={theta}")
    axes[1].scatter([0,1],feature,color="#111111",s=80,zorder=5,label="JumpReLU 啟動")
    for i,v in enumerate(feature):axes[1].annotate(f"f={v:.1f}",(i,v),xytext=(15,8),textcoords="offset points")
    axes[1].set(ylim=(-.08,.95),ylabel="數值",title="同方向、不同長度，也會跨過 SAE 門檻")
    axes[1].legend(fontsize=10,loc="upper left")
    for ax in axes:ax.spines[["top","right"]].set_visible(False)
    fig.savefig(asset_dir/"pooling-and-sae-scale.png",dpi=150);plt.close(fig)

    a=np.array([.5,.3,.2]);b=np.array([.2,.3,.5]);lam=.8
    signed=a-lam*b;values=np.array([[2.,0.],[0.,1.],[1.,3.]])
    differential={"map1":a.tolist(),"map2":b.tolist(),"lambda":lam,
                  "difference":signed.tolist(),"row_sum":float(signed.sum()),
                  "values":values.tolist(),"output":(signed@values).tolist(),
                  "lambda1_difference":(a-b).tolist(),"lambda1_output":((a-b)@values).tolist(),
                  "lambda_init_layers_1_2_12":[float(.8-.6*np.exp(-.3*(l-1))) for l in [1,2,12]]}
    fig,axes=plt.subplots(1,3,figsize=(11.5,4.6),layout="constrained")
    for ax,ys,title in zip(axes,[a,b,signed],["第一張權重 A1","第二張權重 A2",f"A1 - {lam} A2"]):
        ax.bar(["位置 1","位置 2","位置 3"],ys,color=["#007c91" if v>=0 else "#d55e00" for v in ys])
        ax.axhline(0,color="#333333",lw=.8);ax.set_ylim(-.3,.65);ax.set_title(title)
        for i,v in enumerate(ys):ax.text(i,v+(.025 if v>=0 else -.025),f"{v:.2f}",ha="center",va="bottom" if v>=0 else "top")
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("對 value 的係數")
    fig.suptitle(f"差分係數總和 = 1 - {lam} = {1-lam:.1f}",fontsize=16)
    fig.savefig(asset_dir/"differential-attention.png",dpi=150);plt.close(fig)

    M=14
    exchange=[{"R":r,"inference_multiplier":M+3*(M-1)/r} for r in [.16,.79,22.]]
    candidates=[{"answer":"A","score":.4},{"answer":"A","score":.35},{"answer":"B","score":.6}]
    sums={}
    for c in candidates:sums[c["answer"]]=sums.get(c["answer"],0)+c["score"]
    result={"transformers":transformers.__version__,"nltk":nltk.__version__,"top_p":top_p,
            "sampling":sampling,"self_bleu":bleu,"representation":representation,
            "differential":differential,
            "test_time":{"model_size_multiplier":M,"R_definition":"inference_tokens / training_tokens","exchange":exchange,
                         "candidates":candidates,"weighted_answer_scores":sums,
                         "max_single_answer":max(candidates,key=lambda c:c["score"])["answer"],
                         "weighted_answer":max(sums,key=sums.get)}}
    (output_dir/"mechanics-results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--top-p",type=float,default=.6)
    p.add_argument("--output-dir");p.add_argument("--asset-dir");a=p.parse_args()
    r=run(a.top_p,a.output_dir,a.asset_dir)
    print(json.dumps({k:v for k,v in r.items() if k!="self_bleu"},ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in r["self_bleu"].items() if k not in ["sentences","matrix"]},ensure_ascii=False,indent=2))
