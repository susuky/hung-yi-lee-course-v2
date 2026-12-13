"""Readable inference tables and figures for the spring 2015 MLN lesson."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import display,Markdown,HTML
import notebook_tools as nt
from mln_core import lecture_model,lecture_features,bits
COLORS=nt.COLORS
ATOM_NAMES=["F_AB","H_A","H_B","R_A","R_B"]
def js(x):return json.dumps(x,ensure_ascii=False,separators=(",",":"),default=lambda a:a.tolist())
def bit(x):return "".join(str(int(v)) for v in x)
def matrix(a,labels,row="from"):
 d=pd.DataFrame(a,columns=[str(x) for x in labels]);d.insert(0,row,[str(x) for x in labels]);return d
def show(name,df,out):
 path=Path(out)/"csv"/(name+".csv")
 df.to_csv(path,index=False,float_format="%.17g")
 display(Markdown("#### "+name.replace("_"," ")))
 if len(df)>40:
  display(HTML("<details><summary>展開全部 "+str(len(df))+" 列</summary>"+df.to_html(index=False,float_format=lambda x:f"{x:.9g}",escape=True)+"</details>"))
 else:display(df)
 return df
def summaries(p,summary,labels):
 return pd.DataFrame([{"world":lab,"target_p":p[i],"pK":summary["piK"][i],"row_sum":summary["row_sums"][i]} for i,lab in enumerate(labels)])
def subsets(kernel,states):
 rows=[]
 for origin in kernel["subset_terms"]:
  for t in origin["subsets"]:
   rows.append({"from_index":origin["from"],"from_world":bit(states[origin["from"]]),
     "satisfied_factors":js(origin["satisfied_factors"]),"selected_factors":js(t["selected"]),
     "selection_probability":t["selection_probability"],"SAT_count":len(t["satisfying_states"]),
     "SAT_indices":js(t["satisfying_states"]),"uniform_each":t["uniform_each"]})
 return pd.DataFrame(rows)
def inference_tables(G):
 g={int(k[:2]):v for k,v in G.items()}
 a,b,c,d,e,f,h,i,j,k=[g[n] for n in range(7,17)]
 T={}
 full=lecture_model(a["inputs"]["weights"]);cond=lecture_model(a["inputs"]["weights"],True)
 worlds=full["states"];full_labels=[bit(s) for s in worlds]
 query_labels=[bit(np.array(s)[[3,2,4]]) for s in a["states"]]
 counts=full["counts"]
 T["07_fixed_sweep"]=pd.DataFrame([{"coordinate":r["coordinate"],"before":bit(r["before"]),
  "score_0":r["scores0_1"][0],"score_1":r["scores0_1"][1],"p_0":r["p0_1"][0],"p_1":r["p0_1"][1],
  "uniform":r["uniform"],"after":bit(r["after"])} for r in a["sweep"]])
 T["07_all_local_conditionals"]=pd.DataFrame([{"from_index":r["from"],"query":query_labels[r["from"]],
  "coordinate":ATOM_NAMES[r["coordinate"]],"destination_0":query_labels[r["destinations"][0]],
  "destination_1":query_labels[r["destinations"][1]],"p_0":r["probabilities"][0],"p_1":r["probabilities"][1]} for r in a["local_conditionals"]])
 T["07_random_scan_kernel"]=matrix(a["kernel"],query_labels)
 T["07_stationary_distribution"]=summaries(a["p"],a["summary"],query_labels)
 T["07_detailed_balance_flows"]=matrix(np.array(a["p"])[:,None]*np.array(a["kernel"]),query_labels)
 T["08_all_worlds"]=pd.DataFrame([{"index":r,"world":full_labels[r],"truth_Anna":full["ground_truth"][r,0],
  "truth_Bob":full["ground_truth"][r,1],"truth_friend":full["ground_truth"][r,2],
  "count_1":counts[r,0],"count_2":counts[r,1],"score":full["scores"][r],"p":full["p"][r]} for r in range(32)])
 T["08_factor_selection"]=pd.DataFrame([{"factor_index":r,"formula":b["factor_order"][r],
  "weight":b["factor_weights"][r],"current_truth":b["original_current_truth"][r],
  "retain_if_true":b["full"]["retention_probabilities"][r],"uniform":b["inputs"]["mcsat_uniforms"][r],
  "selected":int(r in b["selected_factors"])} for r in range(3)])
 T["08_selected_SAT_worlds"]=pd.DataFrame([{"list_position":n+1,"full_index":r,"world":full_labels[r],
  "uniform_each":1/b["selected_sat_count"],"chosen":int(r==b["next_index"])} for n,r in enumerate(b["selected_sat_indices"])])
 cur=next(n for n,s in enumerate(worlds) if list(s)==b["inputs"]["mcsat_original_world"])
 current_terms=b["full"]["subset_terms"][cur]["subsets"]
 T["08_current_all_subsets"]=pd.DataFrame([{"selected":js(t["selected"]),"probability":t["selection_probability"],
  "SAT_count":len(t["satisfying_states"]),"next_world_in_SAT":int(b["next_index"] in t["satisfying_states"]),
  "contribution_to_next":t["selection_probability"]*t["uniform_each"]*int(b["next_index"] in t["satisfying_states"])} for t in current_terms])
 T["08_selected_update"]=pd.DataFrame([{"current_world":bit(b["inputs"]["mcsat_original_world"]),
  "selected_factors":js(b["selected_factors"]),"SAT_count":b["selected_sat_count"],
  "next_uniform":b["inputs"]["mcsat_next_uniform"],"list_index_from_zero":int(b["inputs"]["mcsat_next_uniform"]*b["selected_sat_count"]),
  "next_full_index":b["next_index"],"next_world":bit(b["next_world"])}])
 T["08_full_kernel"]=matrix(b["full"]["kernel"],full_labels)
 T["08_conditional_kernel"]=matrix(b["conditioned"]["kernel"],query_labels)
 T["08_full_stationarity"]=summaries(full["p"],b["full_summary"],full_labels)
 T["08_conditional_stationarity"]=summaries(a["p"],b["conditional_summary"],query_labels)
 T["08_full_subset_terms"]=subsets(b["full"],worlds)
 T["08_conditional_subset_terms"]=subsets(b["conditioned"],a["states"])
 labels=[bit(s) for s in c["inputs"]["states"]]
 T["09_equality_worlds"]=pd.DataFrame([{"world":lab,"equality":c["inputs"]["equality"][n],
  "score":c["inputs"]["weight"]*c["inputs"]["equality"][n],"p":c["p"][n]} for n,lab in enumerate(labels)])
 T["09_gibbs_kernel"]=matrix(c["gibbs"],labels)
 T["09_mcsat_kernel"]=matrix(c["mcsat"],labels)
 T["09_total_variation"]=pd.DataFrame([{q:r[q] for q in ["steps","gibbs_TV","mcsat_TV"]} for r in c["trajectories"]])
 T["09_full_distributions"]=pd.DataFrame([{"steps":r["steps"],"method":method,**dict(zip(labels,r[method]))}
  for r in c["trajectories"] for method in ["gibbs","mcsat"]])
 T["09_spectral_gaps"]=pd.DataFrame([{"method":"Gibbs","gap":c["gibbs_gap"]},{"method":"MC-SAT","gap":c["mcsat_gap"]}])
 T["09_hard_single_site"]=matrix(c["hard_single_site_kernel"],[bit(x) for x in c["hard_states"]])
 T["09_hard_joint"]=matrix(c["hard_joint_kernel"],[bit(x) for x in c["hard_states"]])
 T["10_slice_heights"]=pd.DataFrame([{"state":n,"score":d["inputs"]["scores"][n],"height":d["heights"][n],"p":d["p"][n]} for n in range(3)])
 T["10_height_intervals"]=pd.DataFrame([{"from":r["from"],"low":r["interval"][0],"high":r["interval"][1],
  "available_states":js(r["states"]),"interval_probability":r["interval_probability"],
  "per_destination_contribution":r["interval_probability"]/len(r["states"])} for r in d["intervals"]])
 T["10_slice_kernel"]=matrix(d["kernel"],range(3))
 T["10_slice_stationarity"]=summaries(d["p"],d["summary"],range(3))
 labels=[bit(s) for s in e["inputs"]["states"]]
 T["11_negative_worlds"]=pd.DataFrame([{"world":lab,"original_clause":e["original_clause"][n],
  "negated_whole":e["negated_conjunction"][n],"whole_target":e["target"][n],
  "two_literal_target":e["incorrect_target"][n],"whole_target_times_two_literal_kernel":e["wrong_target_stationarity"][n]} for n,lab in enumerate(labels)])
 T["11_whole_factor_kernel"]=matrix(e["correct_kernel"]["kernel"],labels)
 T["11_two_literal_kernel"]=matrix(e["independent_literal_kernel"]["kernel"],labels)
 T["11_whole_factor_subsets"]=subsets(e["correct_kernel"],e["inputs"]["states"])
 T["11_two_literal_subsets"]=subsets(e["independent_literal_kernel"],e["inputs"]["states"])
 T["11_whole_factor_stationarity"]=summaries(e["target"],e["correct_summary"],labels)
 update_rows=[]
 for mode in ["complete","conditional"]:
  r=f[mode];mean=f["model_mean"] if mode=="complete" else i["conditional_mean"]
  for n in range(2):update_rows.append({"objective":mode,"parameter":n+1,"observed_count":f["counts"][n],
   "model_mean":mean[n],"gradient":r["gradient"][n],"finite_difference":r["finite_difference"][n],
   "before":f["weights"][n],"eta":r["eta"],"after":r["weights_after"][n]})
  T["12_"+mode+"_hessian"]=matrix(r["hessian"],["w1","w2"],"parameter")
 T["12_likelihood_updates"]=pd.DataFrame(update_rows)
 T["12_likelihood_before_after"]=pd.DataFrame([{"objective":mode,"before":f[mode]["log_likelihood"],
  "after":f[mode]["log_likelihood_after"],"change":f[mode]["log_likelihood_after"]-f[mode]["log_likelihood"]} for mode in ["complete","conditional"]])
 T["12_model_count_covariance"]=matrix(f["model_covariance"],["n1","n2"],"count")
 local={}
 for mode in ["PL","WPLL"]:
  rows=[]
  for r in h[mode]["local_terms"]:
   pair=r["pair_indices"];scale=r["empirical_probability"]*r["coefficient"]
   rows.append({"world_index":r["state"],"world":full_labels[r["state"]],"atom":ATOM_NAMES[r["atom"]],
    "world_0":full_labels[pair[0]],"world_1":full_labels[pair[1]],
    "count1_at_0":counts[pair[0],0],"count2_at_0":counts[pair[0],1],
    "count1_at_1":counts[pair[1],0],"count2_at_1":counts[pair[1],1],
    "score_0":r["scores"][0],"score_1":r["scores"][1],"p_0":r["p0_p1"][0],"p_1":r["p0_p1"][1],
    "log_conditional":r["log_conditional"],"local_gradient_1":r["gradient"][0],"local_gradient_2":r["gradient"][1],
    "empirical_probability":r["empirical_probability"],"coefficient":r["coefficient"],
    "weighted_gradient_1":scale*r["gradient"][0],"weighted_gradient_2":scale*r["gradient"][1]})
  local[mode]=pd.DataFrame(rows)
  T["13_"+mode+"_observed_terms"]=local[mode].loc[local[mode].empirical_probability>0].reset_index(drop=True)
  T["13_"+mode+"_all_local_terms"]=local[mode]
  T["13_"+mode+"_hessian"]=matrix(h[mode]["hessian"],["w1","w2"],"parameter")
 T["13_objectives_and_gradients"]=pd.DataFrame([{"objective":mode,"value":h[mode]["objective"],
  "gradient_1":h[mode]["gradient"][0],"gradient_2":h[mode]["gradient"][1]} for mode in ["PL","WPLL"]])
 T["13_PL_gradient_difference"]=pd.DataFrame([{"parameter":n+1,"gradient":h["PL"]["gradient"][n],
  "finite_difference":h["PL_gradient_FD"][n]} for n in range(2)])
 lookup={tuple(s):n for n,s in enumerate(worlds)}
 T["14_eight_completions"]=pd.DataFrame([{"query":query_labels[n],"full_world":bit(s),
  "joint_p":full["p"][lookup[tuple(s)]],"conditional_p":cond["p"][n],
  "count_1":cond["counts"][n,0],"count_2":cond["counts"][n,1],
  "positive_contribution_1":cond["p"][n]*cond["counts"][n,0],
  "positive_contribution_2":cond["p"][n]*cond["counts"][n,1]} for n,s in enumerate(cond["states"])])
 T["14_positive_and_negative_phases"]=pd.DataFrame([{"parameter":n+1,
  "conditional_positive":i["conditional_mean"][n],"unconditional_negative":i["unconditional_mean"][n],
  "gradient":i["partial"]["gradient"][n],"missing_normalizer_positive":i["printed_missing_denominator_positive"][n],
  "missing_normalizer_gradient":i["printed_missing_denominator_gradient"][n]} for n in range(2)])
 for key in ["conditional_covariance","unconditional_covariance"]:
  T["14_"+key]=matrix(i[key],["n1","n2"],"count")
 T["14_hidden_hessian"]=matrix(i["partial"]["hessian"],["w1","w2"],"parameter")
 T["14_hidden_update"]=pd.DataFrame([{"parameter":n+1,"before":i["inputs"]["weights"][n],
  "gradient":i["partial"]["gradient"][n],"finite_difference":i["partial"]["finite_difference"][n],
  "eta":i["partial"]["eta"],"after":i["partial"]["weights_after"][n]} for n in range(2)])
 T["14_evidence_probability"]=pd.DataFrame([{"before_P_X":i["P_evidence"],
  "before_log_P_X":i["partial"]["log_likelihood"],"after_log_P_X":i["partial"]["log_likelihood_after"],
  "after_P_X":np.exp(i["partial"]["log_likelihood_after"])}])
 # Every saved transition and retained running mean is included in a teaching table.
 empirical=[]
 burn=j["inputs"]["burn"];kept=j["inputs"]["kept"]
 mask=(worlds[:,0]==1)&(worlds[:,1]==1)
 for method,r in j["chains"].items():
  indices=np.array(r["state_indices"],int);previous=np.r_[31,indices[:-1]]
  T["15_"+method+"_full_trace"]=pd.DataFrame([{"step":t+1,"phase":"burn" if t<burn else "retained",
   "uniform":j["uniforms"][t],"from_index":int(previous[t]),"to_index":int(v),
   "from_world":full_labels[previous[t]],"to_world":full_labels[v],
   "count_1":counts[v,0],"count_2":counts[v,1]} for t,v in enumerate(indices)])
  retain=np.array(r["retained_indices"],int);ns=counts[retain];cum=ns.cumsum(axis=0)
  T["15_"+method+"_running_means"]=pd.DataFrame([{"retained_step":t+1,"world_index":int(v),"world":full_labels[v],
   "count_1":ns[t,0],"count_2":ns[t,1],"cumulative_1":cum[t,0],"cumulative_2":cum[t,1],
   "mean_1":r["running_feature_mean"][t][0],"mean_2":r["running_feature_mean"][t][1]} for t,v in enumerate(retain)])
  empirical.append({"method":method,"E_count1":r["feature_mean"][0],"E_count2":r["feature_mean"][1],
   "P_evidence":float(np.array(r["world_frequencies"])[mask].sum()),
   "estimated_gradient1":2-r["feature_mean"][0],"estimated_gradient2":1-r["feature_mean"][1]})
 T["15_expectation_estimates"]=pd.DataFrame([{"method":"exact","E_count1":j["exact_mean"][0],"E_count2":j["exact_mean"][1],
  "P_evidence":i["P_evidence"],"estimated_gradient1":2-j["exact_mean"][0],"estimated_gradient2":1-j["exact_mean"][1]}]+empirical)
 T["15_world_histograms"]=pd.DataFrame([{"index":n,"world":lab,"count1":counts[n,0],"count2":counts[n,1],"exact_p":j["exact_p"][n],
  "gibbs_count":int(np.sum(np.array(j["chains"]["gibbs"]["retained_indices"])==n)),
  "mcsat_count":int(np.sum(np.array(j["chains"]["mcsat"]["retained_indices"])==n)),
  "gibbs_frequency":j["chains"]["gibbs"]["world_frequencies"][n],"mcsat_frequency":j["chains"]["mcsat"]["world_frequencies"][n]} for n,lab in enumerate(full_labels)])
 T["16_single_formula_fit"]=pd.DataFrame([{"world":bit(s),"count":k["inputs"]["counts"][n],
  "empirical_frequency":k["inputs"]["counts"][n]/sum(k["inputs"]["counts"]),
  "satisfies":int(not s[0] or s[1]),"fitted_p":k["fitted_p"][n]} for n,s in enumerate(k["inputs"]["worlds"])])
 T["16_fitted_summary"]=pd.DataFrame([{key:k[key] for key in ["satisfied_fraction","uniform_satisfied_fraction","optimal_weight","fitted_satisfied_mass","sample_log_likelihood","gradient"]}])
 return T


def heat(ax,values,labels,title,annotate=True):
 a=np.asarray(values,float);im=ax.imshow(a,vmin=0,vmax=1.0,cmap="Blues",aspect="equal")
 n=len(a);ticks=list(range(n)) if n<=8 else [0,4,8,12,16,20,24,28,31]
 ticklabels=[labels[t] if n<=8 else str(t) for t in ticks]
 ax.set(xticks=ticks,yticks=ticks,xticklabels=ticklabels,yticklabels=ticklabels,xlabel="To",ylabel="From",title=title)
 ax.tick_params(axis="x",rotation=45 if n<=8 else 0,labelsize=8)
 ax.tick_params(axis="y",labelsize=8)
 if annotate and n<=8:
  for r in range(n):
   for c in range(n):
    ax.text(c,r,f"{a[r,c]:.3f}",ha="center",va="center",fontsize=7 if n>4 else 9,
      color="white" if a[r,c]>.55 else "#172b36")
 ax.figure.colorbar(im,ax=ax,shrink=.8)
 return im
def inference_figures(G,out):
 g={int(k[:2]):v for k,v in G.items()};manifest=[]
 a,b,c,d,e,f,h,i,j,k=[g[n] for n in range(7,17)]
 qlabels=[bit(np.array(s)[[3,2,4]]) for s in a["states"]]
 fig,ax=plt.subplots(figsize=(7.2,5.8),layout="constrained")
 heat(ax,a["kernel"],qlabels,"Random-scan Gibbs: eight evidence worlds")
 manifest.append(nt.finish(fig,out,"01-gibbs-kernel.png","八個條件世界的 Gibbs 轉移",7))
 fig,axs=plt.subplots(1,2,figsize=(11,4.8),layout="constrained")
 heat(axs[0],b["full"]["kernel"],list(range(32)),"MC-SAT: all 32 worlds",False)
 heat(axs[1],b["conditioned"]["kernel"],qlabels,"MC-SAT: fixed evidence")
 manifest.append(nt.finish(fig,out,"02-mcsat-kernels.png","完整與條件 MC-SAT 轉移矩陣",8))
 labels=[bit(s) for s in c["inputs"]["states"]]
 fig,axs=plt.subplots(1,2,figsize=(9.5,3.9),layout="constrained")
 axs[0].bar(labels,c["p"],color=COLORS[0]);axs[0].set(xlabel="World (X,Y)",ylabel="Probability",
  title=f"Equality rule, w = {c['inputs']['weight']:g}")
 ts=[r["steps"] for r in c["trajectories"]]
 for method,col in [("gibbs",COLORS[0]),("mcsat",COLORS[1])]:
  axs[1].plot(ts,[r[method+"_TV"] for r in c["trajectories"]],"o-",label=method.upper(),color=col)
 axs[1].set_xscale("symlog",linthresh=1);axs[1].set(xticks=ts,xticklabels=[str(t) for t in ts],xlabel="Saved transition count",ylabel="TV distance",ylim=(0,1.07*max(max(r["gibbs_TV"],r["mcsat_TV"]) for r in c["trajectories"])),title="Start at world 00")
 axs[1].legend();axs[1].grid(alpha=.2)
 manifest.append(nt.finish(fig,out,"03-strong-equality-mixing.png","強等式的目標分布與兩條鏈",9))
 fig,axs=plt.subplots(1,2,figsize=(9,4),layout="constrained")
 axs[0].bar(range(3),d["heights"],color=COLORS[0]);axs[0].set(xticks=range(3),xlabel="State",ylabel="Unnormalized height",title="Slice heights")
 for n,v in enumerate(d["heights"]):axs[0].text(n,v+.06,f"{v:.6g}",ha="center")
 axs[0].set_ylim(0,max(d["heights"])*1.18)
 heat(axs[1],d["kernel"],list(range(3)),"Exact slice transition")
 manifest.append(nt.finish(fig,out,"04-slice-heights-kernel.png","Slice 的三個高度與轉移機率",10))
 fig,axs=plt.subplots(1,3,figsize=(12.4,3.9),layout="constrained");x=np.arange(4)
 axs[0].bar(x-.17,e["target"],width=.34,label="One whole factor",color=COLORS[0])
 axs[0].bar(x+.17,e["incorrect_target"],width=.34,label="Two literal factors",color=COLORS[1])
 axs[0].set(xticks=x,xticklabels=labels,xlabel="World (A,B)",ylabel="Stationary probability",ylim=(0,1),title=f"Original clause w = {e['inputs']['weight']:.4g}")
 axs[0].legend(fontsize=8,loc="upper left")
 heat(axs[1],e["correct_kernel"]["kernel"],labels,"Whole-factor MC-SAT")
 heat(axs[2],e["independent_literal_kernel"]["kernel"],labels,"Two-literal MC-SAT")
 manifest.append(nt.finish(fig,out,"05-negative-grouped-factor.png","整條負公式與分開兩個 literal 的比較",11))
 cases=[("Complete",f["complete"]),("Conditional",f["conditional"]),("Hidden",i["partial"])]
 fig,axs=plt.subplots(1,2,figsize=(9.5,3.9),layout="constrained");xx=np.arange(3)
 for n in range(2):axs[0].bar(xx+(n-.5)*.32,[r["gradient"][n] for _,r in cases],width=.32,label=f"w{n+1}",color=COLORS[n])
 axs[0].axhline(0,color="#444",lw=.7);axs[0].set(xticks=xx,xticklabels=[n for n,_ in cases],ylabel="Ascent gradient",title="Same initial weights, three objectives");axs[0].legend()
 for num,(name,r) in enumerate(cases):
  axs[1].plot([0,1],[r["log_likelihood"],r["log_likelihood_after"]],"o-",color=COLORS[num],label=name)
 axs[1].set(xticks=[0,1],xticklabels=["Before","After"],ylabel="Log-likelihood",title=f"One update, eta = {f['complete']['eta']:g}");axs[1].legend(loc="upper center",bbox_to_anchor=(.5,-.12),ncol=3,fontsize=8)
 manifest.append(nt.finish(fig,out,"06-likelihood-gradients.png","完整、條件與隱變數目標的一步更新",12))
 fig,axs=plt.subplots(1,2,figsize=(9,3.8),layout="constrained")
 rows=[r for r in h["PL"]["local_terms"] if r["empirical_probability"]>0]
 axs[0].bar(ATOM_NAMES,[r["p0_p1"][1] for r in rows],color=COLORS[0]);axs[0].set(ylim=(0,1),ylabel="P(observed bit = 1 | other bits)",title="Five observed local predictions")
 xx=np.arange(2)
 for n,mode in enumerate(["PL","WPLL"]):axs[1].bar(xx+(n-.5)*.32,h[mode]["gradient"],width=.32,label=mode,color=COLORS[n])
 axs[1].axhline(0,color="#444",lw=.7);axs[1].set(xticks=xx,xticklabels=["w1","w2"],ylabel="Ascent gradient",title="Sum, or average within each predicate");axs[1].legend()
 manifest.append(nt.finish(fig,out,"07-pseudo-likelihood.png","PL 的局部條件與 predicate 平均",13))
 fig,axs=plt.subplots(1,2,figsize=(9.5,3.8),layout="constrained");xx=np.arange(2)
 for n,(key,name) in enumerate([("conditional_mean","Given evidence"),("unconditional_mean","Full model")]):
  axs[0].bar(xx+(n-.5)*.32,i[key],width=.32,label=name,color=COLORS[n])
 axs[0].set(xticks=xx,xticklabels=["n1","n2"],ylabel="Expected grounding count",title="Positive and negative phases");axs[0].legend(fontsize=8)
 for n,(val,name) in enumerate([(i["partial"]["gradient"],"Conditional positive phase"),(i["printed_missing_denominator_gradient"],"Missing normalizer")]):
  axs[1].bar(xx+(n-.5)*.32,val,width=.32,label=name,color=COLORS[n])
 axs[1].axhline(0,color="#444",lw=.7);axs[1].set(xticks=xx,xticklabels=["w1","w2"],ylabel="Gradient",title=f"P(evidence) = {i['P_evidence']:.6g}");axs[1].legend(fontsize=8)
 manifest.append(nt.finish(fig,out,"08-hidden-normalizer.png","隱變數正相的條件正規化",14))
 fig,axs=plt.subplots(2,1,figsize=(10,5.6),layout="constrained")
 for n,ax in enumerate(axs):
  for method,col in [("gibbs",COLORS[0]),("mcsat",COLORS[1])]:
   vals=np.asarray(j["chains"][method]["running_feature_mean"])[:,n]
   ax.plot(np.arange(1,len(vals)+1),vals,label=method.upper(),color=col,lw=1.05)
  ax.axhline(j["exact_mean"][n],color="#333",ls="--",lw=1,label="Exact expectation")
  ax.set(xlabel="Retained samples",ylabel=f"Running mean of n{n+1}");ax.grid(alpha=.2)
 axs[0].legend(ncol=3,fontsize=8);fig.suptitle(f"Sampling after burn-in: seed={j['inputs']['seed']}, burn={j['inputs']['burn']}")
 manifest.append(nt.finish(fig,out,"09-sampling-running-means.png","兩條鏈的規則計數平均",15))
 fig,ax=plt.subplots(figsize=(12,4.1),layout="constrained");xx=np.arange(32)
 for n,(values,label) in enumerate([(j["exact_p"],"Exact"),(j["chains"]["gibbs"]["world_frequencies"],"Gibbs"),(j["chains"]["mcsat"]["world_frequencies"],"MC-SAT")]):
  ax.bar(xx+(n-1)*.25,values,width=.25,label=label,color=COLORS[n])
 ax.set(xticks=xx,xticklabels=[bit(s) for s in bits(5)],xlabel="World (F_AB,H_A,H_B,R_A,R_B)",ylabel="Probability / empirical frequency",title=f"All 32 worlds, {j['inputs']['kept']} retained samples")
 ax.tick_params(axis="x",rotation=90,labelsize=8);ax.legend(ncol=3,fontsize=8)
 manifest.append(nt.finish(fig,out,"10-sampling-world-frequencies.png","三十二世界的精確機率與樣本比例",15))
 fig,ax=plt.subplots(figsize=(7,3.8),layout="constrained");xx=np.arange(4)
 freq=np.asarray(k["inputs"]["counts"])/sum(k["inputs"]["counts"])
 ax.bar(xx-.17,freq,width=.34,label="Observed frequency",color=COLORS[0])
 ax.bar(xx+.17,k["fitted_p"],width=.34,label="Fitted model",color=COLORS[1])
 ax.set(xticks=xx,xticklabels=[bit(s) for s in k["inputs"]["worlds"]],xlabel="World (H,R)",ylabel="Probability",ylim=(0,1),title=f"Fitted implication weight = {k['optimal_weight']:.6g}")
 ax.legend(fontsize=9)
 manifest.append(nt.finish(fig,out,"11-negative-weight-fit.png","由完整世界計數擬合負權重",16))
 (Path(out)/"figures"/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf8")
 return manifest
