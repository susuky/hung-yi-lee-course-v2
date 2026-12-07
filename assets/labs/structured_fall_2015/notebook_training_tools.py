"""Executable training notebook companion for the eight structured models."""
from pathlib import Path
import copy,csv,html,json,os,sys
from urllib.parse import quote
import numpy as np
import pandas as pd
pd.set_option("display.max_colwidth",None)
from IPython.display import display,HTML,Image,Markdown
LAB=Path(__file__).resolve().parent
ROOT=LAB.parents[2]
sys.path.insert(0,str(LAB))
import train_experiments
from notebook_training_figures import load_run,make_figures,read_json

def path_text(x):return " ".join(map(str,x))
def href(path):return quote(os.path.relpath(Path(path),Path.cwd()).replace("\\","/"),safe="/:.")
def file_link(path,label=None):
    path=Path(path);return '<a href="'+href(path)+'">'+html.escape(label or path.name)+'</a>'
def save_index(b):
    pd.DataFrame(b["csv"].values()).to_csv(b["out"]/"csv-index.csv",index=False)
def put(b,scope,name,rows):
    frame=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    out=b["out"]/"csv"/scope;out.mkdir(parents=True,exist_ok=True);p=out/(name+".csv")
    frame.to_csv(p,index=False,float_format="%.17g")
    key=scope+"/"+name;b["tables"][key]=frame
    b["csv"][key]={"scope":scope,"name":name,"rows":len(frame),"columns":len(frame.columns),"path":p.relative_to(ROOT).as_posix()}
    return key
def prepare(config):
    out=LAB/"runs"/config["run_name"];out.mkdir(parents=True,exist_ok=True)
    train_experiments.run_experiment(out/"training",copy.deepcopy(config["training"]))
    b=assemble(config)
    for scope in ["original","new"]:export_tables(b,scope)
    original_manifest=LAB/"figures/training/manifest.json"
    b["figures"]["original"]=read_json(original_manifest) if original_manifest.exists() else make_figures(b["runs"]["original"],LAB/"figures/training")
    b["figures"]["new"]=make_figures(b["runs"]["new"],out/"figures")
    (out/"config.json").write_text(json.dumps(config,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (out/"figures/index.json").write_text(json.dumps(b["figures"],ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    save_index(b);return b
def assemble(config):
    out=LAB/"runs"/config["run_name"]
    return {"out":out,"config":config,"runs":{"original":load_run(LAB/"training"),"new":load_run(out/"training")},"tables":{},"csv":{},"figures":{}}
def restore(config):
    b=assemble(config)
    records=list(csv.DictReader((b["out"]/"csv-index.csv").open(encoding="utf-8",newline="")))
    for e in records:
        key=e["scope"]+"/"+e["name"];b["csv"][key]=e
        b["tables"][key]=pd.DataFrame(list(csv.DictReader((ROOT/e["path"]).open(encoding="utf-8",newline=""))))
    b["figures"]=read_json(b["out"]/"figures/index.json");return b

def export_tables(b,scope):
    run=b["runs"][scope];r=run["results"];names=r["parameter_names"];models=r["models"];data=run["data"]
    put(b,scope,"config",[{"key":k,"value":json.dumps(v,ensure_ascii=False)} for k,v in r["config"].items()])
    put(b,scope,"splits",[{"split":s,"examples":len(v),"tokens":sum(len(e["gold"]) for e in v),"teacher_seed":r["datasets"][s]["seed"],**r["majority_baseline"][s]} for s,v in data.items()])
    rows=[];tokens=[];features=[];teacher=[]
    initial=run["models"][models[0]["id"]]["predictions"]
    for split,examples in data.items():
        for e,d in zip(examples,initial[("initial",split)]["details"]):
            rows.append({"split":split,"id":e["id"],"length":len(e["gold"]),"gold":path_text(e["gold"]),"teacher_MAP":path_text(d["labels"][e["teacher_map_index"]]),"teacher_uniform":e["teacher_uniform"],"teacher_gold_probability":e["teacher_gold_probability"],"teacher_logZ":e["teacher_logZ"],"teacher_sample_index":e["teacher_sample_index"]})
            for t,x in enumerate(e["X"]):tokens.append({"split":split,"id":e["id"],"time":t,"gold":e["gold"][t],**{"x"+str(j):v for j,v in enumerate(x)}})
            for pi,(path,phi) in enumerate(zip(d["labels"],d["features"])):
                common={"split":split,"id":e["id"],"candidate":pi,"path":path_text(path),"is_gold":pi==d["gold_index"]}
                features.append({**common,**dict(zip(names,phi))})
                teacher.append({**common,"teacher_score":e["teacher_scores"][pi],"teacher_probability":e["teacher_probabilities"][pi]})
    for key,values in [("data-sequences",rows),("data-tokens",tokens),("candidate-features",features),("teacher-candidates",teacher)]:put(b,scope,key,values)
    orders=np.load(run["base"]/"data/orders.npy")
    put(b,scope,"presentation-orders",[{"epoch":ep+1,"position":j,"training_id":int(i),"step":ep*orders.shape[1]+j+1} for ep,row in enumerate(orders) for j,i in enumerate(row)])
    summaries=[];evaluations=[];checkpoints=[];histories=[];updates=[];predictions=[];candidates=[];nodes=[];edges=[];firstpaths=[];firstfeatures=[];arrayindex=[]
    for m in models:
        mid=m["id"];record=run["models"][mid];u=record["updates"];nsteps=len(u["step"])
        summaries.append({"model":mid,"family":m["family"],"C_n":m.get("C_n",np.nan),"L2":m.get("l2",np.nan),"parameters":m["parameter_count"],"updates":m["updates"],"sequence_presentations":m["sequence_presentations"],"best_step":m["best_step"],"selected_model":mid==r["selected_model"],**{s+"_"+k:v for s,x in m["selected"]["best"].items() for k,v in x.items()}})
        for stage,splits in m["selected"].items():
            for split,metrics in splits.items():evaluations.append({"model":mid,"stage":stage,"split":split,**metrics})
        for cp in record["checkpoints"]:
            checkpoints.append({"model":mid,"step":cp["step"],"epoch":cp["epoch"],"objective":cp["objective"],"data_term":cp["data_term"],"penalty":cp["penalty"],**{s+"_"+k:v for s in ["train","valid"] for k,v in cp[s].items()},**{"theta_"+n:v for n,v in zip(names,cp["theta"])},**{"live_"+n:v for n,v in zip(names,cp["live_theta"])}})
        h=record["history"].copy();h.insert(0,"model",mid);histories.append(h)
        for step in range(nsteps):
            for k,name in enumerate(names):
                row={"model":mid,"step":int(u["step"][step]),"parameter":name,"flat_index":k,"theta_before":u["theta_before"][step,k],"gradient":u["gradient"][step,k],"change":u["change"][step,k],"theta_after":u["theta_after"][step,k],"active_theta":u["active_theta"][step,k]}
                for field in ["accumulator_before","accumulator_after","average_sum"]:row[field]=u[field][step,k] if field in u else np.nan
                updates.append(row)
        for field,a in u.items():arrayindex.append({"model":mid,"file":(run["base"]/m["path"]/"updates.npz").relative_to(ROOT).as_posix(),"array":field,"shape":" x ".join(map(str,a.shape)),"values":a.size})
        for (stage,split),p in record["predictions"].items():
            for e,d in zip(p["examples"],p["details"]):
                predictions.append({"model":mid,"stage":stage,"split":split,"id":e["id"],"length":e["length"],"gold":path_text(e["gold"]),"prediction":path_text(e["prediction"]),"wrong_tokens":e["wrong_tokens"],"hamming_fraction":e["hamming_fraction"],"nll":d["nll"],"logZ":d["logZ"],"hinge":d["hinge"]})
                for pi,path in enumerate(d["labels"]):
                    candidates.append({"model":mid,"stage":stage,"split":split,"id":e["id"],"candidate":pi,"path":path_text(path),"is_gold":pi==d["gold_index"],"is_prediction":pi==d["predicted_index"],"is_oracle":pi==d["oracle_index"],"score":d["scores"][pi],"probability":d["probabilities"][pi],"hamming_fraction":d["hamming_fraction"][pi],"loss_augmented_score":d["loss_augmented_scores"][pi]})
                if stage=="best" and split=="test":
                    for t in range(e["length"]):
                        for k in range(r["config"]["classes"]):
                            nodes.append({"model":mid,"id":e["id"],"time":t,"state":k,"unary":d["unary"][t][k],"delta":d["dp"][t][k],"log_forward":d["log_forward"][t][k],"log_backward":d["log_backward"][t][k],"node_marginal":d["node_marginals"][t][k]})
                    for t,a in enumerate(d["edge_marginals"]):
                        for i,row in enumerate(a):
                            for j,v in enumerate(row):edges.append({"model":mid,"id":e["id"],"time_from":t,"time_to":t+1,"from":i,"to":j,"edge_marginal":v})
        if m["family"]!="perceptron":
            for i,d in enumerate(record["predictions"][("initial","train")]["details"]):
                for pi,path in enumerate(d["labels"]):
                    firstpaths.append({"model":mid,"training_id":d["id"],"candidate":pi,"path":path_text(path),"is_gold":pi==d["gold_index"],"is_oracle":pi==int(u["oracle_indices"][0,i]),"score":u["candidate_scores_before"][0,i,pi],"probability":u["candidate_probabilities_before"][0,i,pi],"loss_augmented_score":u["loss_augmented_scores_before"][0,i,pi]})
                for k,name in enumerate(names):
                    raw=u["hinge_gradient_per_sequence"][0,i,k] if m["family"]=="ssvm" else u["nll_gradient_per_sequence"][0,i,k]
                    scale=m["C_n"] if m["family"]=="ssvm" else 1/len(data["train"])
                    firstfeatures.append({"model":mid,"training_id":d["id"],"parameter":name,"expected_feature":u["expected_features"][0,i,k],"gold_feature":u["gold_features"][0,i,k],"hinge_gradient":u["hinge_gradient_per_sequence"][0,i,k],"nll_gradient":u["nll_gradient_per_sequence"][0,i,k],"objective_scale":scale,"objective_data_gradient":raw*scale})
    for key,values in [("models",summaries),("evaluations",evaluations),("checkpoints",checkpoints),("update-summary",pd.concat(histories,ignore_index=True)),("parameter-updates",updates),("predictions",predictions),("path-predictions",candidates),("best-test-nodes",nodes),("best-test-edges",edges),("first-batch-paths",firstpaths),("first-batch-features",firstfeatures),("complete-array-index",arrayindex)]:put(b,scope,key,values)

def full_table(frame,label):
    frame=frame.map(lambda v: np.nan if v is None else v)
    body=frame.to_html(index=False,max_rows=None,max_cols=None,float_format=lambda x:format(x,".17g"),na_rep="—",escape=True)
    display(HTML("<details><summary>"+html.escape(label)+" · "+format(len(frame),",")+" 列 × "+str(len(frame.columns))+' 欄</summary><div style="max-height:70vh;overflow:auto">'+body+"</div></details>"))
def table(b,scope,name,preview=8):
    key=scope+"/"+name;f=b["tables"][key];e=b["csv"][key]
    display(HTML("<h4>"+html.escape(scope+" / "+name)+"</h4>"+file_link(ROOT/e["path"],"CSV")))
    if len(f)>preview:display(HTML(f.head(preview).to_html(index=False,max_cols=None,float_format=lambda x:format(x,".17g"),na_rep="—")))
    full_table(f,scope+" / "+name)
def tables(b,scope,names):
    for name in names:table(b,scope,name)
def figure(b,scope,key):
    entry=next(e for e in b["figures"][scope]["figures"] if e["key"]==key)
    display(Markdown("### "+entry["title"]+"\n\n"+entry["caption"]))
    display(Image(filename=str(ROOT/entry["path"])))
def figures(b,scope,keys):
    for key in keys:figure(b,scope,key)

def get_update(b,scope,model,step):
    run=b["runs"][scope];record=run["models"][model];m=record["meta"];u=record["updates"];j=int(step)-1;names=run["results"]["parameter_names"]
    if j<0 or j>=len(u["step"]):raise ValueError("step must be between 1 and "+str(len(u["step"])))
    parameters={"parameter":names,"theta_before":u["theta_before"][j],"gradient":u["gradient"][j],"change":u["change"][j],"theta_after":u["theta_after"][j],"active_theta":u["active_theta"][j]}
    for key in ["accumulator_before","accumulator_after","average_sum"]:
        if key in u:parameters[key]=u[key][j]
    if m["family"]!="perceptron":
        cfg=run["results"]["config"];parameters["denominator"]=np.sqrt(u["accumulator_after"][j])+cfg["epsilon"]
        parameters["effective_eta"]=cfg["learning_rate"]/parameters["denominator"]
    result={"parameters":pd.DataFrame(parameters)};paths=[];contributions=[];samples=[]
    indices=[int(u["sample_index"][j])] if m["family"]=="perceptron" else list(range(len(run["data"]["train"])))
    static=record["predictions"][("initial","train")]["details"]
    for i in indices:
        d=static[i];scores=u["candidate_scores_before"][j] if m["family"]=="perceptron" else u["candidate_scores_before"][j,i]
        samples.append({"training_id":d["id"],"gold":path_text(d["gold"]),"gold_index":d["gold_index"],"predicted_index":int(u["predicted_index"][j]) if m["family"]=="perceptron" else int(u["predicted_indices"][j,i]),"oracle_index":None if m["family"]=="perceptron" else int(u["oracle_indices"][j,i])})
        for pi,path in enumerate(d["labels"]):
            row={"training_id":d["id"],"candidate":pi,"path":path_text(path),"is_gold":pi==d["gold_index"],"score_before":scores[pi],**{n:v for n,v in zip(names,d["features"][pi])}}
            if m["family"]!="perceptron":row.update(probability_before=u["candidate_probabilities_before"][j,i,pi],loss_augmented_score_before=u["loss_augmented_scores_before"][j,i,pi])
            paths.append(row)
        for k,name in enumerate(names):
            if m["family"]=="perceptron":
                pred=int(u["predicted_index"][j]);g=d["features"][pred][k]-d["gold_features"][k]
                contributions.append({"training_id":d["id"],"parameter":name,"gold_feature":d["gold_features"][k],"prediction_feature":d["features"][pred][k],"data_gradient":g})
            else:
                scale=m["C_n"] if m["family"]=="ssvm" else 1/len(indices)
                raw=u["hinge_gradient_per_sequence"][j,i,k] if m["family"]=="ssvm" else u["nll_gradient_per_sequence"][j,i,k]
                contributions.append({"training_id":d["id"],"parameter":name,"gold_feature":u["gold_features"][j,i,k],"expected_feature":u["expected_features"][j,i,k],"hinge_gradient":u["hinge_gradient_per_sequence"][j,i,k],"nll_gradient":u["nll_gradient_per_sequence"][j,i,k],"objective_scale":scale,"data_gradient":raw*scale})
    result.update(samples=pd.DataFrame(samples),paths=pd.DataFrame(paths),contributions=pd.DataFrame(contributions))
    if m["family"]!="perceptron":
        reg=u["theta_before"][j] if m["family"]=="ssvm" else m["l2"]*u["theta_before"][j]
        result["gradient-sum"]=pd.DataFrame({"parameter":names,"data_gradient":u["gradient"][j]-reg,"regularization_gradient":reg,"total_gradient":u["gradient"][j]})
    prefix="update-"+model+"-"+str(step).zfill(5)
    return persist_detail(b,scope,prefix,result)

def get_probe(b,scope,model,split,index,stage="best"):
    run=b["runs"][scope];record=run["models"][model];p=record["predictions"][(stage,split)];d=p["details"][index];names=run["results"]["parameter_names"];K=run["results"]["config"]["classes"];T=len(d["gold"]);theta=np.array(p["theta"])
    result={"summary":pd.DataFrame([{"model":model,"stage":stage,"split":split,"id":d["id"],"gold":path_text(d["gold"]),"prediction":path_text(d["prediction"]),"oracle":path_text(d["oracle_path"]),"gold_score":d["gold_score"],"logZ":d["logZ"],"nll":d["nll"],"hinge":d["hinge"],"gold_index":d["gold_index"],"predicted_index":d["predicted_index"],"oracle_index":d["oracle_index"]}])}
    result["input"]=pd.DataFrame([{"time":t,"gold":d["gold"][t],"prediction":d["prediction"][t],**{"x"+str(j):v for j,v in enumerate(row)}} for t,row in enumerate(d["X"])])
    result["parameters"]=pd.DataFrame({"parameter":names,"theta":theta,"expected_feature":d["expected_features"],"gold_feature":d["gold_features"],"nll_gradient":d["nll_gradient"],"hinge_gradient":d["hinge_gradient"]})
    result["paths"]=pd.DataFrame([{"candidate":i,"path":path_text(path),"is_gold":i==d["gold_index"],"is_prediction":i==d["predicted_index"],"is_oracle":i==d["oracle_index"],"score":d["scores"][i],"probability":d["probabilities"][i],"hamming_fraction":d["hamming_fraction"][i],"loss_augmented_score":d["loss_augmented_scores"][i],**dict(zip(names,d["features"][i]))} for i,path in enumerate(d["labels"])])
    result["score-contributions"]=pd.DataFrame([{"candidate":i,"path":path_text(path),**{n:theta[k]*d["features"][i][k] for k,n in enumerate(names)}} for i,path in enumerate(d["labels"])])
    result["expected-feature-contributions"]=pd.DataFrame([{"candidate":i,"path":path_text(path),**{n:d["probabilities"][i]*d["features"][i][k] for k,n in enumerate(names)}} for i,path in enumerate(d["labels"])])
    result["messages"]=pd.DataFrame([{"time":t,"state":k,"unary":d["unary"][t][k],"start":d["start"][k] if t==0 else np.nan,"end":d["end"][k] if t==T-1 else np.nan,"delta":d["dp"][t][k],"log_forward":d["log_forward"][t][k],"log_backward":d["log_backward"][t][k],"node_marginal":d["node_marginals"][t][k]} for t in range(T) for k in range(K)])
    result["transitions"]=pd.DataFrame([{"from":i,"to":j,"score":d["transitions"][i][j]} for i in range(K) for j in range(K)])
    result["edges"]=pd.DataFrame([{"time_from":t,"time_to":t+1,"from":i,"to":j,"probability":v} for t,a in enumerate(d["edge_marginals"]) for i,row in enumerate(a) for j,v in enumerate(row)])
    result["viterbi-terms"]=pd.DataFrame([{"time":q["time"],"state":q["state"],"from":i,"candidate_score":v,"chosen_predecessor":q["predecessor"],"chosen_prefix":path_text(q["prefix"])} for q in d["dp_trace"] for i,v in enumerate(q["terms"])])
    for key in ["forward_terms","backward_terms"]:result[key.replace("_","-")]=pd.DataFrame([{"time":q["time"],"from":i,"to":j,"candidate_log_term":v} for q in d[key] for i,row in enumerate(q["terms"]) for j,v in enumerate(row)])
    result["terminal"]=pd.DataFrame({"state":np.arange(K),"end":d["end"],"viterbi_terminal":d["terminal_scores"],"forward_terminal":np.asarray(d["log_forward"])[-1]+np.asarray(d["end"])})
    hess=pd.DataFrame(d["nll_hessian"],columns=names);hess.insert(0,"parameter",names);result["nll-hessian"]=hess
    prefix="probe-"+model+"-"+stage+"-"+split+"-"+str(d["id"]).zfill(4)
    return persist_detail(b,scope,prefix,result)

def persist_detail(b,scope,prefix,result):
    keys=[]
    for name,frame in result.items():keys.append(put(b,scope,prefix+"-"+name,frame))
    save_index(b);return {"scope":scope,"prefix":prefix,"keys":keys,"tables":result}
def show_detail(b,detail):
    for key in detail["keys"]:
        scope,name=key.split("/",1);table(b,scope,name,preview=5)
def show_index(b):
    save_index(b);records=list(b["csv"].values())
    frame=pd.DataFrame(records);full_table(frame,"全部 CSV")
    display(HTML(file_link(b["out"]/"csv-index.csv","下載完整 CSV 索引")))
    links=[]
    for scope,run in b["runs"].items():
        links.extend([file_link(run["base"]/"results.json",scope+" / results.json"),file_link(run["base"]/"config.json",scope+" / config.json")])
        for mid,record in run["models"].items():
            base=run["base"]/record["meta"]["path"]
            for filename in ["weights.npz","updates.npz","checkpoints.json"]:links.append(file_link(base/filename,scope+" / "+mid+" / "+filename))
            for stage in ["initial","best","last"]:
                for split in ["train","valid","test"]:links.append(file_link(base/"predictions"/(stage+"-"+split+".json"),scope+" / "+mid+" / "+stage+"-"+split+".json"))
    display(HTML("<details><summary>參數、逐步更新與完整解碼記錄</summary><p>"+"</p><p>".join(links)+"</p></details>"))
    display(HTML("<details><summary>每份 CSV 的連結</summary><p>"+"</p><p>".join(file_link(ROOT/e["path"],e["scope"]+" / "+e["name"]) for e in records)+"</p></details>"))
