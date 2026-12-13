"""Reproduce the publicly preserved 2020 Fall LA programs.
Run from the project root: python experiments/la2020_public_archive.py
Every input's year and origin are written into the output results.json.
"""
from pathlib import Path
import contextlib, io, json, os, runpy, shutil, sys, warnings
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.sparse import SparseEfficiencyWarning

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "sources/code/la2020-leah1225-public"
OUT = ROOT / "assets/labs/la2020-public-archive"
OUT.mkdir(parents=True, exist_ok=True)
warnings.simplefilter("ignore", SparseEfficiencyWarning)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11})
results = {"source_repository":"https://github.com/leah1225/2020-Fall-LA",
           "source_kind":"public student-preserved completed programs",
           "course_year":2020,"experiment_date":"2026-11-24"}

def save(name, obj):
    (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def run_pagerank():
    folder=OUT/"hw4"; folder.mkdir(exist_ok=True)
    for name in ["pageRank.py","summary.json"]:
        shutil.copy2(SRC/"hw4"/name, folder/name)
    shutil.copy2(SRC/"hw4/answer.json", folder/"saved-answer.json")
    old=Path.cwd(); log=io.StringIO()
    try:
        os.chdir(folder)
        with contextlib.redirect_stdout(log):
            ns=runpy.run_path(str(folder/"pageRank.py"),run_name="__main__")
    finally:
        os.chdir(old)
    (folder/"run.txt").write_text(log.getvalue(),encoding="utf-8")
    links=json.loads((folder/"summary.json").read_text())
    saved=json.loads((folder/"saved-answer.json").read_text())
    actual=json.loads((folder/"answer.json").read_text())
    n=len(links); A=np.zeros((n,n))
    for i,row in enumerate(links): A[i,row]=1
    degrees=A.sum(axis=0)
    P=ns["original_transition"]; d=.85
    direct=np.linalg.solve(np.eye(n)-d*P,np.full(n,(1-d)/n))
    scores=np.asarray(ns["R"])
    v=np.full(n,1/n); G=d*P+(1-d)/n
    trace=[]
    for k in range(51):
        trace.append({"iteration":k,"sum":float(v.sum()),
                      "l1_to_direct":float(np.abs(v-direct).sum()),
                      "page0":float(v[0]),"page247":float(v[247])})
        v=G@v
    ranking=np.argsort(scores)[::-1]
    info={"input_origin":"2020 preserved hw4/summary.json",
          "nodes":n,"input_entries":sum(map(len,links)),"distinct_edges":int(A.sum()),
          "dangling_sources":np.flatnonzero(degrees==0).tolist(),
          "outdegree_min":int(degrees.min()),"outdegree_max":int(degrees.max()),
          "source_iterations":50,"d":d,"saved_ranking_matches":sum(a==b for a,b in zip(actual,saved)),
          "ranking_length":len(actual),"score_sum":float(scores.sum()),
          "l1_to_direct":float(np.abs(scores-direct).sum()),
          "max_abs_to_direct":float(np.max(np.abs(scores-direct))),
          "residual_l1":float(np.abs(G@scores-scores).sum()),
          "page0_incoming":links[0],"page0_source_outdegrees":[int(degrees[j]) for j in links[0]],
          "page0_first_iteration":trace[1]["page0"],
          "first20":[{"rank":j+1,"id":int(i),"score":float(scores[i]),
                       "incoming":int(A[i].sum()),"outgoing":int(degrees[i])}
                      for j,i in enumerate(ranking[:20])],
          "trace":trace}
    np.savetxt(folder/"scores.csv",np.c_[np.arange(n),scores,direct],delimiter=",",
               header="page_id,after_50,direct_solution",comments="")
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),layout="constrained")
    ids=ranking[:10]
    axes[0].barh([str(i) for i in ids][::-1],scores[ids][::-1],color="#276b83")
    axes[0].set(xlabel="PageRank after 50 updates",ylabel="Page ID",title="2020 preserved network: top 10")
    axes[1].semilogy([x["iteration"] for x in trace],
                    [max(x["l1_to_direct"],1e-18) for x in trace],color="#d97936")
    axes[1].set(xlabel="Update count",ylabel="L1 distance to direct solution",title="Same 300-page input")
    axes[1].grid(alpha=.25)
    fig.savefig(OUT/"pagerank-results.png",dpi=150);plt.close(fig)
    return info

def incidence(edges,n):
    M=np.zeros((len(edges),n),dtype=int)
    for i,(a,b) in enumerate(edges): M[i,a]=-1; M[i,b]=1
    return M

def traced_p1(M,limit=None):
    rows=[row.copy() for row in M]; trace=[]; step=0
    while rows and (limit is None or step<limit):
        first=rows[0]; added=[]; found=False
        for row in rows[1:]:
            s=first+row
            if not np.any(s):
                found=True;break
            if np.sum(s==1)==1 and np.sum(s==-1)==1 and np.flatnonzero(first==-1)[0]==np.flatnonzero(s==-1)[0]:
                added.append(s.copy())
        rows=rows[1:]+added
        step+=1
        trace.append({"step":step,"first":first.tolist(),"added":[x.tolist() for x in added],
                      "remaining":[x.tolist() for x in rows],"zero_found":found})
        if found:return True,trace
    return False,trace

def run_cycle():
    f=runpy.run_path(str(SRC/"hw1/p1.py"))["p1_has_cycle"]
    g=runpy.run_path(str(SRC/"hw1/p2.py"))["p2_has_cycle"]
    examples=[("four_cycle_scrambled",4,[(0,1),(2,3),(1,2),(3,0)]),
              ("same_cycle_in_order",4,[(0,1),(1,2),(2,3),(3,0)]),
              ("acyclic_triangle",3,[(0,1),(1,2),(0,2)]),
              ("two_cycle",2,[(0,1),(1,0)])]
    records=[]
    for name,n,edges in examples:
        M=incidence(edges,n); A=np.zeros((n,n),dtype=int)
        for a,b in edges:A[a,b]=1
        fixed,trace=traced_p1(M)
        limited,limited_trace=traced_p1(M,len(edges))
        records.append({"name":name,"edges":edges,"incidence":M.tolist(),
                        "adjacency":A.tolist(),"original_p1":bool(f(M)),
                        "original_p2":bool(g(A)),"fixed_p1":fixed,
                        "limited_trace":limited_trace,"fixed_trace":trace})
    folder=OUT/"hw1";folder.mkdir(exist_ok=True)
    for name in ["p1.py","p2.py"]:shutil.copy2(SRC/"hw1"/name,folder/name)
    fixed_code='''import numpy as np\n\ndef p1_has_cycle(sets):\n    rows = [np.asarray(row, dtype=int) for row in sets]\n    while rows:\n        first = rows.pop(0)\n        if not np.any(first):\n            return True\n        source = np.flatnonzero(first == -1)[0]\n        additions = []\n        for row in rows:\n            combined = first + row\n            if not np.any(combined):\n                return True\n            if (np.sum(combined == 1) == 1\n                    and np.sum(combined == -1) == 1\n                    and np.flatnonzero(combined == -1)[0] == source):\n                additions.append(combined)\n        rows.extend(additions)\n    return False\n'''
    (folder/"p1_completed.py").write_text(fixed_code,encoding="utf-8")
    h=runpy.run_path(str(folder/"p1_completed.py"))["p1_has_cycle"]
    for r in records:r["downloadable_fixed_p1"]=bool(h(r["incidence"]))
    fig,ax=plt.subplots(figsize=(6,4.8),layout="constrained")
    xy={0:(0,1),1:(1,1),2:(1,0),3:(0,0)}
    for num,(a,b) in enumerate(examples[0][2],1):
        x,y=xy[a];u,v=xy[b]
        ax.annotate("",xy=(.9*u+.1*x,.9*v+.1*y),xytext=(.9*x+.1*u,.9*y+.1*v),
                    arrowprops={"arrowstyle":"->","lw":2.5,"color":"#276b83"})
        ax.text((x+u)/2,(y+v)/2,f"row {num}",ha="center",va="center",
                bbox={"facecolor":"white","edgecolor":"none","pad":2})
    for i,(x,y) in xy.items():
        ax.scatter(x,y,s=900,c="#edf3f6",edgecolors="#276b83",zorder=3)
        ax.text(x,y,str(i),ha="center",va="center",fontsize=18,zorder=4)
    ax.set(xlim=(-.3,1.3),ylim=(-.2,1.2),title="Same directed cycle, row order 1, 3, 2, 4")
    ax.axis("off");fig.savefig(OUT/"cycle-counterexample.png",dpi=150);plt.close(fig)
    return {"cases":records,"p1_change":"Process derived rows until a zero row is found or the queue is empty.",
            "p2_source_powers":"The first checked power is A^2; the cap allows through A^(n^2+2)."}

def run_hill():
    folder=OUT/"hw2";folder.mkdir(exist_ok=True)
    for name in ["p1.py","p2.py"]:shutil.copy2(SRC/"hw2"/name,folder/name)
    utility=ROOT/"sources/code/linearalgebralee-official/HW2-master/util.py"
    shutil.copy2(utility,folder/"util_2019_original.py")
    utility_text=utility.read_text(encoding="utf-8")
    (folder/"util.py").write_text(utility_text.replace("np.mod(det ** 29, 31)", "pow(det, 29, 31)"),encoding="utf-8")
    sys.path.insert(0,str(folder))
    try:
        decode=runpy.run_path(str(folder/"p1.py"))["decode"]
        get_key=runpy.run_path(str(folder/"p2.py"))["get_key"]
        mod_inv=runpy.run_path(str(folder/"util.py"))["mod_inv"]
    finally:sys.path.pop(0)
    letters="ABCDEFGHIJKLMNOPQRSTUVWXYZ_.,?!"
    K=np.array([[26,9,13],[21,22,29],[12,27,11]],dtype=int)
    key=" ".join(map(str,K.ravel()))
    def encrypt(text):
        P=np.array([letters.index(c) for c in text]).reshape(-1,3).T
        return "".join(letters[int(x)] for x in ((K@P)%31).T.ravel())
    plain="HOW_WILL_"; cipher=encrypt(plain)
    known="BAAABAAAB"; known_cipher=encrypt(known)
    recovered=get_key(known_cipher,known)
    inverse=mod_inv(K)
    det=int(K[0,0]*(K[1,1]*K[2,2]-K[1,2]*K[2,1])
           -K[0,1]*(K[1,0]*K[2,2]-K[1,2]*K[2,0])
           +K[0,2]*(K[1,0]*K[2,1]-K[1,1]*K[2,0]))
    adj=np.zeros((3,3),dtype=int)
    for i in range(3):
        for j in range(3):
            m=np.delete(np.delete(K,j,axis=0),i,axis=1)
            adj[i,j]=(-1)**(i+j)*int(m[0,0]*m[1,1]-m[0,1]*m[1,0])
    exact_inverse=(adj*pow(det,-1,31))%31
    return {"input_origin":"New explicit examples using the key preserved in 2020 ans; original ciphertext absent.",
            "utility_origin":"2019 official LinearAlgebraLee/HW2/util.py; one NumPy 2 compatibility change: pow(det,29,31).",
            "original_utility_error":"OverflowError: int too big to convert at np.mod(det ** 29, 31)",
            "key":K.tolist(),"determinant":det,"det_mod31":det%31,
            "inverse":inverse.tolist(),"integer_inverse":exact_inverse.tolist(),
            "inverse_product_mod31":((K@exact_inverse)%31).tolist(),
            "plain":plain,"new_cipher":cipher,"decoded":decode(cipher,key),
            "known_plain":known,"known_cipher":known_cipher,"recovered_key":recovered,
            "recovered_key_numbers":[int(x) for x in recovered.split()],
            "has_trailing_space":recovered.endswith(" ")}

def run_dct():
    ns=runpy.run_path(str(SRC/"hw3/hw3.py"))
    n=1000; q=np.arange(n)[:,None]; k=np.arange(n)[None,:]
    B=np.sqrt(2/n)*np.cos((q+.5)*k*np.pi/n);B[:,0]=1/np.sqrt(n)
    coefficients=np.zeros(n)
    indices=np.array([7,21,65,123,305]);values=np.array([9.,-12.,5.,3.,7.])
    coefficients[indices]=values
    signal=B@coefficients
    folder=OUT/"hw3";folder.mkdir(exist_ok=True)
    shutil.copy2(SRC/"hw3/hw3.py",folder/"hw3.py")
    np.savetxt(folder/"teaching-signal.txt",signal)
    original_basis=ns["gen_basis"](n)
    recovered=ns["CosineTrans"](signal,original_basis)
    rebuilt=ns["InvCosineTrans"](recovered,original_basis)
    top=np.argsort(np.abs(recovered))[-5:][::-1]
    mask1=np.zeros(n);mask1[top[0]]=1
    mask3=np.zeros(n);mask3[top[2]]=1
    f1=ns["InvCosineTrans"](recovered*mask1,original_basis)
    f3=ns["InvCosineTrans"](recovered*mask3,original_basis)
    for name,arr in [("signal",signal),("coefficients",recovered),("f1",f1),("f3",f3)]:
        np.savetxt(folder/(name+".csv"),arr,delimiter=",")
    old_args=sys.argv[:]
    try:
        sys.argv=[str(folder/"hw3.py"),str(folder/"teaching-signal.txt"),str(folder)]
        runpy.run_path(str(folder/"hw3.py"),run_name="__main__")
    finally:sys.argv=old_args
    try:
        ns["gen_basis"](8)
        n8_error=None
    except Exception as e:n8_error=type(e).__name__+": "+str(e)
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout="constrained")
    axes[0,0].plot(signal[:160],color="#276b83");axes[0,0].set(title="Known five-component input",xlabel="sample n")
    axes[0,1].stem(indices,np.abs(recovered[indices]));axes[0,1].set(title="Magnitude selects 21, 7, 305, 65, 123",xlabel="frequency index k")
    axes[1,0].plot(f1[:160],color="#d97936");axes[1,0].set(title="Saved program f1: k=21, coefficient=-12",xlabel="sample n")
    axes[1,1].plot(f3[:160],color="#477d50");axes[1,1].set(title="Saved program f3: k=305, coefficient=7",xlabel="sample n")
    fig.savefig(OUT/"dct-components.png",dpi=150);plt.close(fig)
    return {"input_origin":"Explicit teaching signal, N=1000; original 2020 signal is not in the preserved repository.",
            "indices":indices.tolist(),"coefficients":values.tolist(),
            "magnitude_order":top.tolist(),"recovered_top":[float(recovered[x]) for x in top],
            "basis_max_abs_difference":float(np.max(np.abs(B-original_basis))),
            "orthogonality_max_abs":float(np.max(np.abs(original_basis.T@original_basis-np.eye(n)))),
            "coefficient_max_abs_error":float(np.max(np.abs(recovered-coefficients))),
            "roundtrip_max_abs_error":float(np.max(np.abs(rebuilt-signal))),
            "original_N8_error":n8_error,
            "original_cli_outputs":["hw3/freq.png","hw3/f1.png","hw3/f3.png"]}

def run_regression():
    ns=runpy.run_path(str(SRC/"hw5/lg.py"))
    data=ROOT/"sources/code/la2023-hw5-public/data"
    arrays={}
    for name in ["train","validation","test"]:
        with (data/(name+".csv")).open(encoding="utf-8") as f:
            arrays[name]=(ns["read_train_csv"](f,4) if name=="train"
                          else ns["read_test_csv"](f,4,name=="validation"))
    model=ns["Linear_Regression"]();model.train(*arrays["train"])
    sets={}
    for name,(X,Y) in arrays.items():
        prediction=model.predict(X)
        sets[name]={"X_shape":list(X.shape),"Y_shape":list(Y.shape),
                    "mse":float(ns["MSE"](prediction,Y)),
                    "first_target":float(Y[0]),"first_prediction":float(prediction[0])}
    saved=(SRC/"hw5/ans.txt").read_text().split()
    folder=OUT/"hw5";folder.mkdir(exist_ok=True)
    shutil.copy2(SRC/"hw5/lg.py",folder/"lg.py")
    shutil.copy2(SRC/"hw5/result.png",folder/"saved-result.png")
    shutil.copy2(SRC/"hw5/ans.txt",folder/"saved-ans.txt")
    np.savetxt(folder/"weights.csv",model.W,delimiter=",")
    return {"input_origin":"Three CSVs from the public 2023 HW5 repository cyho2212/LA2023-HW5.",
            "program_origin":"2020 preserved hw5/lg.py, executed without source changes; UTF-8 streams supplied.",
            "N":4,"saved_N":int(saved[0]),"saved_test_mse":float(saved[1]),
            "test_mse_difference_from_saved":sets["test"]["mse"]-float(saved[1]),
            "sets":sets,"feature_order":"time-major: each hour's 18 attributes, then bias 1",
            "saved_curve_label":"The preserved red curve is labelled test; the original main.py and CSV files are absent."}

def run_svd():
    original=runpy.run_path(str(SRC/"hw6/todo.py"))["svd_compress"]
    folder=OUT/"hw6";folder.mkdir(exist_ok=True)
    shutil.copy2(SRC/"hw6/todo.py",folder/"todo.py")
    shutil.copy2(SRC/"hw6/curve.png",folder/"saved-curve.png")
    entries=[]; displays=[]
    for name in ["4_1.png","4_2.png"]:
        shutil.copy2(SRC/"hw6"/name,folder/name)
        a=np.asarray(Image.open(SRC/"hw6"/name).convert("RGB"))
        b=original(a,K=5)
        Image.fromarray(b).save(folder/(Path(name).stem+"-k5.png"))
        error=a.astype(float)-b.astype(float)
        tail=0.;energy=0.;sums=[]
        for ch in range(3):
            s=np.linalg.svd(a[:,:,ch].astype(float),compute_uv=False)
            tail+=float(np.square(s[5:]).sum());energy+=float(np.square(s).sum())
            sums.append(float(np.square(s[:5]).sum()/np.square(s).sum()))
        rmse=float(np.sqrt(np.mean(error**2)))
        entries.append({"input":name,"shape":list(a.shape),"K":5,
                        "rmse":rmse,"normalized_rmse":rmse/255,
                        "raw_rank5_normalized_rmse":float(np.sqrt(tail/a.size)/255),
                        "rank5_energy_fraction":1-tail/energy,
                        "channel_energy_fractions":sums})
        displays.append((a,b))
    fig,axes=plt.subplots(2,2,figsize=(8,9),layout="constrained")
    for i,(a,b) in enumerate(displays):
        axes[i,0].imshow(a);axes[i,0].set_title(entries[i]["input"]+" original")
        axes[i,1].imshow(b);axes[i,1].set_title("K=5; error="+format(entries[i]["normalized_rmse"],".6f"))
        for ax in axes[i]:ax.axis("off")
    fig.savefig(OUT/"svd-two-images.png",dpi=150);plt.close(fig)
    return {"input_origin":"The two PNG images preserved in the 2020 repository.",
            "function_origin":"Unmodified preserved todo.py; three full SVDs, top K, clip, uint8.",
            "error_definition":"RMSE across all H*W*3 values divided by 255",
            "images":entries,
            "saved_answers":["4.885558204423728","Norway"],
            "saved_curve_origin":"Preserved curve.png; original main input not included."}

selected=set(sys.argv[1:])
if selected:
    results=json.loads((OUT/"results.json").read_text(encoding="utf-8"))
for name,func in [("hw4",run_pagerank),("hw1",run_cycle),("hw2",run_hill),
                  ("hw3",run_dct),("hw5",run_regression),("hw6",run_svd)]:
    if selected and name not in selected:
        continue
    print("Running",name,flush=True)
    results[name]=func()
    save("results.json",results)
    print("Saved",name,flush=True)
print(json.dumps({name:("done" if name in results else "missing")
                  for name in ["hw1","hw2","hw3","hw4","hw5","hw6"]}),flush=True)
