"""Fixed numerical examples accompanying Meta-learning speech applications (2021)."""
from pathlib import Path
from itertools import permutations
import json
import numpy as np

def cer_table():
    languages = ["Vietnamese", "Swahili", "Tamil", "Kurmanji"]
    random = [71.8, 47.5, 69.9, 64.3]
    multitask = [59.7, 48.8, 65.6, 62.6]
    meta = [50.1, 42.9, 58.9, 57.6]
    rows = []
    for language, r, m, a in zip(languages, random, multitask, meta):
        rows.append({"language": language, "random_cer_percent": r,
                     "multitask_cer_percent": m, "meta_cer_percent": a,
                     "meta_vs_multitask_percentage_points": m-a,
                     "meta_vs_multitask_relative_reduction_percent": 100*(m-a)/m})
    return {"setting":"MetaASR paper Table 1, 6 source languages, FLP",
            "rows":rows, "macro_multitask":float(np.mean(multitask)),
            "macro_meta":float(np.mean(meta)),
            "macro_difference_percentage_points":float(np.mean(multitask)-np.mean(meta))}

def verification():
    enroll = np.array([[1.,0.],[.8,.6]])
    centroid = enroll.mean(axis=0)
    queries = np.array([[.8,.6],[0.,1.]])
    scores = queries @ centroid / (np.linalg.norm(queries,axis=1)*np.linalg.norm(centroid))
    labels = np.array([True, False])
    decisions=[]
    for threshold in [.3,.8,.96]:
        accept=scores > threshold
        decisions.append({"threshold":threshold,"accept":accept.tolist(),
                          "false_accept_rate":float(accept[~labels].mean()),
                          "false_reject_rate":float((~accept[labels]).mean())})
    return {"enrollment_embeddings":enroll.tolist(),"centroid":centroid.tolist(),
            "queries":queries.tolist(),"same_speaker_labels":labels.tolist(),
            "cosine_scores":scores.tolist(),"threshold_examples":decisions}

def separation_episode():
    support=(1,1)
    pairs=[(a,b) for a in range(1,4) for b in range(1,4)]
    query=[(a,b) for a,b in pairs if a != support[0] and b != support[1]]
    excluded=[(a,b) for a,b in pairs if (a,b)!=support and (a,b) not in query]
    return {"support":list(support),"all_mixtures":[list(x) for x in pairs],
            "query":[list(x) for x in query],"excluded_shared_source":[list(x) for x in excluded],
            "train_speaker_pairs":101*100//2,"fourteen_test_speaker_pairs":14*13//2}

def si_snr(estimate, reference):
    estimate=estimate-estimate.mean()
    reference=reference-reference.mean()
    projection=np.dot(estimate,reference)/np.dot(reference,reference)*reference
    residual=estimate-projection
    return float(10*np.log10(np.dot(projection,projection)/np.dot(residual,residual)))

def permutation_pairing():
    clean=np.array([[1.,0.,-1.,0.],[0.,1.,0.,-1.]])
    estimate=np.array([[.1,.9,0.,-1.],[.9,0.,-1.1,.1]])
    rows=[]
    for order in permutations(range(2)):
        mse=float(np.mean((estimate-clean[list(order)])**2))
        scores=[si_snr(estimate[i],clean[order[i]]) for i in range(2)]
        rows.append({"reference_order_for_outputs":list(order),"mse":mse,
                     "si_snr_per_output_db":scores,"mean_si_snr_db":float(np.mean(scores))})
    return {"clean":clean.tolist(),"estimated":estimate.tolist(),"permutations":rows}

def attentional_similarity():
    query=np.array([[1.,0.,0.],[0.,1.,1.]])
    same=np.array([[0.,1.,0.],[1.,0.,1.]])
    background=np.array([[0.,0.,0.],[1.,1.,1.]])
    uniform=np.ones(3)/3
    aq=np.array([.8,.1,.1])
    support_attention=np.array([.1,.8,.1])
    matrix=query.T @ same
    return {
        "query_features":query.tolist(),"same_event_features":same.tolist(),
        "background_features":background.tolist(),"query_attention":aq.tolist(),
        "support_attention":support_attention.tolist(),"pairwise_similarity":matrix.tolist(),
        "uniform_pair_weights":np.outer(uniform,uniform).tolist(),
        "attention_pair_weights":np.outer(aq,support_attention).tolist(),
        "uniform_same":float((query@uniform)@(same@uniform)),
        "uniform_background":float((query@uniform)@(background@uniform)),
        "attention_same":float(aq@matrix@support_attention),
        "attention_pooled_same":float((query@aq)@(same@support_attention)),
        "attention_background":float((query@aq)@(background@uniform)),
    }

def rare_word_reranking():
    hypotheses=["nautier was near the bed","natier was near the bed",
                "nartier was near the bed","noirtier was near the bed"]
    detected="noirtier"
    # Preserve the ASR's original ranking within each group.
    ranked=sorted(hypotheses,key=lambda h:detected not in h.split())
    no_match="prometheus"
    unchanged=sorted(hypotheses,key=lambda h:no_match not in h.split())
    return {"original":hypotheses,"detected_keyword":detected,"reranked":ranked,
            "keyword_absent_from_candidates":no_match,"absent_case":unchanged}

def run_all():
    return {"cer":cer_table(),"verification":verification(),"separation_episode":separation_episode(),
            "permutation_pairing":permutation_pairing(),"attention":attentional_similarity(),
            "rare_word_reranking":rare_word_reranking()}

def draw_figures(results, root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    out=root/"assets"/"diagrams"
    out.mkdir(parents=True,exist_ok=True)
    attention=results["attention"]
    fig,axes=plt.subplots(1,3,figsize=(12,4.2),constrained_layout=True)
    matrices=[attention["pairwise_similarity"],attention["uniform_pair_weights"],attention["attention_pair_weights"]]
    titles=["Pairwise dot products", "Uniform pair weights", "Attention pair weights"]
    for ax,values,title in zip(axes,matrices,titles):
        values=np.array(values)
        ax.imshow(values,cmap="Blues",vmin=0,vmax=1)
        ax.set_xticks(range(3),["S: background","S: event","S: background"],rotation=25,ha="right")
        ax.set_yticks(range(3),["Q: event","Q: background","Q: background"])
        ax.set_title(title)
        for i in range(3):
            for j in range(3):
                ax.text(j,i,f"{values[i,j]:.3f}",ha="center",va="center",
                        color="white" if values[i,j]>.5 else "#172534")
    fig.suptitle("One event, two background frames in each clip",fontsize=14)
    fig.savefig(out/"meta2021-speech-attention.png",dpi=160)
    plt.close(fig)
    grid=np.zeros((3,3))
    grid[0,0]=1
    grid[1:,1:]=2
    fig,ax=plt.subplots(figsize=(6.5,5.2),constrained_layout=True)
    ax.imshow(grid,cmap=ListedColormap(["#eceff1","#f7b84a","#9cd3ee"]),vmin=0,vmax=2)
    ax.set_xticks(range(3),["Speaker B: clip 1","Speaker B: clip 2","Speaker B: clip 3"])
    ax.set_yticks(range(3),["Speaker A: clip 1","Speaker A: clip 2","Speaker A: clip 3"])
    for a in range(3):
        for b in range(3):
            text="Support" if a==0 and b==0 else ("Query" if a>0 and b>0 else "Shared clip:\nexcluded")
            ax.text(b,a,text,ha="center",va="center",fontsize=11,color="#172534")
    ax.set_title("One speaker-pair task: 1 support + 4 query mixtures",pad=15)
    fig.savefig(out/"meta2021-speech-separation-grid.png",dpi=160)
    plt.close(fig)

if __name__=="__main__":
    root=Path(__file__).resolve().parents[1]
    results=run_all()
    output=root/"experiments"/"output"/"meta2021-speech"
    output.mkdir(parents=True,exist_ok=True)
    (output/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    draw_figures(results,root)
    print(json.dumps(results,ensure_ascii=False,indent=2))
