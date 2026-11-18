"""以保存的 Arena 2024 Notebook 函式重播教學票表。"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
for folder in [ROOT/".qa/morning-transformer2026-python-deps",ROOT/".venv/Lib/site-packages"]:
    if folder.exists():sys.path.append(str(folder))
import ast, json, math, argparse
import numpy as np
import pandas as pd
import sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from eval_pitfalls2025_mechanics import Config, style_example, style_table, sigmoid, save

def functions_from_notebook():
    path=ROOT/"sources/notebooks/eval-pitfalls2025-style-official.ipynb"
    nb=json.loads(path.read_text(encoding="utf-8"))
    namespace={"pd":pd,"np":np,"math":math}
    exec("".join(nb["cells"][16]["source"]),namespace)
    names={"compute_bt","fit_bt","construct_style_matrices"}
    adopted=[]
    for cell_index in [8,17]:
        tree=ast.parse("".join(nb["cells"][cell_index]["source"]))
        for node in tree.body:
            if isinstance(node,ast.FunctionDef) and node.name in names:
                exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),"exec"),namespace)
                adopted.append({"cell_zero_based":cell_index,"function":node.name})
    return namespace,adopted

def battle_table(cfg):
    rows=[]; representatives=[]
    for group,(n,w) in enumerate(zip(cfg.counts,cfg.wins)):
        if n%2 or w%2:raise ValueError("左右各半的重播需要各組票數與 A 勝票為偶數。")
        la,lb=cfg.lengths if group<2 else tuple(reversed(cfg.lengths))
        ha,hb=(2,0) if group%2==0 else (0,2)
        for sign in [1,-1]:
            left="A" if sign==1 else "B";right="B" if sign==1 else "A"
            lleft,lright=(la,lb) if sign==1 else (lb,la)
            hleft,hright=(ha,hb) if sign==1 else (hb,ha)
            metadata={"sum_assistant_a_tokens":lleft,"sum_assistant_b_tokens":lright,
                      "header_count_a":{"h1":hleft},"header_count_b":{"h1":hright}}
            left_wins=w//2 if sign==1 else (n-w)//2
            representatives.append({"group":group+1,"left":left,"index":len(rows)})
            for k in range(n//2):
                rows.append({"model_a":left,"model_b":right,
                             "winner":"model_a" if k<left_wins else "model_b",
                             "conv_metadata":metadata})
    return pd.DataFrame(rows),representatives

def replay(cfg=None,outdir=None,figdir=None):
    cfg=cfg or Config()
    outdir=Path(outdir or ROOT/"experiments/eval_pitfalls2025")
    figdir=Path(figdir or ROOT/"assets/experiments/eval-pitfalls2025")
    ns,adopted=functions_from_notebook()
    df,representatives=battle_table(cfg)
    style_elements=["sum_assistant_a_tokens","header_count_a",
                    "sum_assistant_b_tokens","header_count_b"]
    X,Y,models=ns["construct_style_matrices"](df,apply_ratio=[1,1],style_elements=style_elements)
    scores,coefs=ns["fit_bt"](X,Y,models)
    raw_scores=ns["compute_bt"](df)
    delta=float(scores["A"]-scores["B"])
    p=float(sigmoid(math.log(10)*delta/400))
    # 四種結果各一筆，查看原函式如何處理平手。
    probe=df.iloc[[representatives[i]["index"] for i in [0,1,2,3]]].copy().reset_index(drop=True)
    probe["winner"]=["model_a","model_b","tie","tie (bothbad)"]
    tieX,tieY,_=ns["construct_style_matrices"](probe,apply_ratio=[1,1],style_elements=style_elements)
    selected=[r["index"] for r in representatives]
    matrix=X[selected]
    fig,ax=plt.subplots(figsize=(8.5,5.2))
    im=ax.imshow(matrix,cmap="RdBu_r",vmin=-math.log(10),vmax=math.log(10),aspect="auto")
    ax.set_xticks(range(4),["模型 A","模型 B","標準化長度差","標準化標題差"])
    ax.set_yticks(range(8),[f"組 {r['group']}，{r['left']} 在左" for r in representatives])
    for (i,j),v in np.ndenumerate(matrix):
        ax.text(j,i,f"{v:.3f}",ha="center",va="center",color="white" if abs(v)>1.8 else "black")
    ax.set_title("官方 construct_style_matrices：代表的 8 列")
    fig.colorbar(im,ax=ax,shrink=.7);fig.tight_layout();save(fig,figdir,"official-design")
    result={"versions":{"numpy":np.__version__,"pandas":pd.__version__,"scikit_learn":sklearn.__version__},
            "adopted":adopted,"input_battles":len(df),"design_shape":list(X.shape),
            "replay_parameters":{"apply_ratio":[1,1],"style_elements":style_elements,"add_one":True,
                                 "SCALE":400,"BASE":10,"fit_bt":"official default LogisticRegression"},
            "model_index":models.to_dict(),"representative_rows":representatives,
            "representative_X":matrix.tolist(),"style_mean_after_standardize":X[:,-2:].mean(0).tolist(),
            "style_std_after_standardize":X[:,-2:].std(0).tolist(),
            "raw_scores":raw_scores.to_dict(),"style_scores":scores.to_dict(),
            "style_coefficients":coefs.tolist(),"style_elo_delta_A_B":delta,
            "equal_style_A_probability":p,"tie_probe_input":probe["winner"].tolist(),
            "tie_probe_Y":tieY.tolist(),"tie_probe_shape":list(tieX.shape),
            "scope":f"{len(df):,} authored votes; balanced display positions; two selected style features"}
    outdir.mkdir(parents=True,exist_ok=True)
    (outdir/"official-results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--outdir");p.add_argument("--figdir");p.add_argument("--variant",action="store_true")
    a=p.parse_args()
    cfg=Config(rule_count=5,counts=(400,400,400,400),wins=(300,200,100,40),lengths=(500,100),
               error_cell=(0,1),seed=31,bootstrap_rounds=200) if a.variant else Config()
    print(json.dumps(replay(cfg,a.outdir,a.figdir),ensure_ascii=False))
