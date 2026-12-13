"""Small, fully enumerated models for Learning with Hidden Information (2015 fall).
Run: python hidden_information.py --data inputs.json --out results.json
Input dictionaries are editable; all reported scores are recomputed from them.
"""
from pathlib import Path
from itertools import product,combinations
import argparse,json,math
import numpy as np
GROUP_TITLES={
"H01":"最大路徑與邊際化","H02":"硬指派與期望特徵","H03":"語音切段計數","H04":"受限對齊與聲學均值更新",
"H05":"區塊特徵與共同尺度","H06":"預測、補正解與增廣搜尋","H07":"已知隱標籤的一步更新","H08":"六候選 QP 與 KKT",
"H09":"真正的 latent hinge 曲線","H10":"兩個初值的 CCCP","H11":"折點、平手與單側導數","H12":"弱輔助函數反例",
"H13":"四筆觀察的 EM","H14":"共指森林","H15":"Top-k 排名","H16":"情緒選句","H17":"摘要段落純度",
"H18":"動作樹的 max 與 sum","H19":"DPM 星狀模型","H20":"負例與 cache","H21":"候選框覆蓋比","H22":"HOG 加總",
"H23":"階層特徵計數","H24":"iCCCP 掃描量","H25":"Latent perceptron","H26":"平均權重","H27":"可分資料的更新界","H28":"有限序列的 margin 缺口"}
def clean(x):
 if isinstance(x,np.ndarray):return clean(x.tolist())
 if isinstance(x,np.generic):return clean(x.item())
 if isinstance(x,float)and not math.isfinite(x):return None
 if isinstance(x,dict):return {str(k):clean(v)for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [clean(v)for v in x]
 return x
def softmax(x):
 x=np.asarray(x,dtype=float);a=np.exp(x-x.max());return a/a.sum()
def logsumexp(x):
 x=np.asarray(x,dtype=float);m=x.max();return float(m+np.log(np.exp(x-m).sum()))
def covariance(features,p):
 e=p@features;return (features.T*p)@features-np.outer(e,e)
def choose(rows,key):
 best=max(r[key]for r in rows)
 return next(r for r in rows if abs(r[key]-best)<=1e-12)
def alignment(observations,means):
 x=np.asarray(observations,float);means=np.asarray(means,float);T=len(x);S=len(means)
 score=-(x[:,None]-means[None,:])**2
 dp=np.full((T,S),-np.inf);prefix={};back=np.full((T,S),-1,int)
 dp[0,0]=score[0,0];prefix[0,0]=(0,)
 for t in range(1,T):
  for s in range(S):
   options=[(dp[t-1,r]+score[t,s],prefix[t-1,r]+(s,),r)for r in [s,s-1]if r>=0 and(t-1,r)in prefix]
   if options:
    v=max(z[0]for z in options);win=min((z for z in options if abs(z[0]-v)<=1e-12),key=lambda z:z[1]);dp[t,s]=win[0];prefix[t,s]=win[1];back[t,s]=win[2]
 path=list(prefix[T-1,S-1]);rows=[]
 for cuts in combinations(range(1,T),S-1):
  ends=(0,)+cuts+(T,);p=[s for s in range(S)for _ in range(ends[s],ends[s+1])]
  rows.append({"cuts":list(cuts),"lengths":[ends[s+1]-ends[s]for s in range(S)],"score":float(sum(score[t,h]for t,h in enumerate(p)))})
 best=max(r["score"]for r in rows);assert abs(best-dp[-1,-1])<1e-9
 return {"observations":x,"means":means,"emission_scores":score,"dp":dp,"backpointer":back,"path":path,"best_score":dp[-1,-1],"unconstrained_framewise":score.argmax(axis=1),"all_segmentations":rows,"enumeration_count":len(rows)}
def qp_enumerate(a,b,C):
 """min 1/2||w||²+C*xi, a_i·w+xi>=b_i; gold zero row enforces xi>=0."""
 a=np.asarray(a,float);b=np.asarray(b,float);m,d=a.shape
 A=np.column_stack([a,np.ones(m)]);H=np.diag([1.]*d+[0.]);linear=np.r_[np.zeros(d),C]
 solutions=[]
 for size in range(1,min(m,d+1)+1):
  for active in combinations(range(m),size):
   B=A[list(active)];M=np.block([[H,-B.T],[B,np.zeros((size,size))]])
   rhs=np.r_[-linear,b[list(active)]]
   z=np.linalg.lstsq(M,rhs,rcond=None)[0]
   if np.max(np.abs(M@z-rhs))>1e-8:continue
   primal=z[:d+1];alpha=z[d+1:];slacks=A@primal-b
   if slacks.min()<-1e-8 or alpha.min()<-1e-8:continue
   obj=.5*primal[:d]@primal[:d]+C*primal[-1]
   fullalpha=np.zeros(m);fullalpha[list(active)]=alpha
   solutions.append((float(obj),primal,fullalpha,active,slacks))
 if not solutions:raise ValueError("No feasible active-set QP solution")
 obj,z,alpha,active,slacks=min(solutions,key=lambda v:(v[0],v[3]))
 w=z[:-1];dual=alpha@b-.5*w@w
 return {"w":w,"xi":z[-1],"alpha":alpha,"active":active,"margins":a@w,"constraint_slacks":slacks,"primal":obj,"dual":dual,"duality_gap":obj-dual,"stationarity":w-a.T@alpha,"sum_alpha":alpha.sum(),"C":C,"complementarity":alpha*slacks,"feasible_active_solutions":len(solutions)}
def envelope_value(w,lines):return max(s*w+b for s,b in lines)
def univariate_minimum(flines,glines,C=1):
 """Enumerate all envelope breakpoints and each smooth interval's stationary point."""
 cuts=set()
 for lines in [flines,glines]:
  for (s,b),(t,c)in combinations(lines,2):
   if abs(s-t)>1e-14:cuts.add((c-b)/(s-t))
 cuts=sorted(cuts);points=list(cuts);bounds=[-math.inf]+cuts+[math.inf]
 for lo,hi in zip(bounds,bounds[1:]):
  mid=(hi-1 if math.isinf(lo)else lo+1 if math.isinf(hi)else(lo+hi)/2)
  sf=max(flines,key=lambda z:z[0]*mid+z[1])[0];sg=max(glines,key=lambda z:z[0]*mid+z[1])[0]
  root=-C*(sf-sg)
  if root>=lo-1e-12 and root<=hi+1e-12:points.append(root)
 if not points:points=[0.]
 points=sorted(set(points))
 rows=[{"w":x,"objective":.5*x*x+C*(envelope_value(x,flines)-envelope_value(x,glines))}for x in points]
 return min(rows,key=lambda z:(z["objective"],z["w"])),rows
def em_step(data,pi,theta):
 data=np.asarray(data,int);pi=np.asarray(pi,float);theta=np.asarray(theta,float)
 joint=np.array([[pi[h]*np.prod(np.where(row==1,theta[h],1-theta[h]))for h in range(len(pi))]for row in data])
 likelihood=joint.sum(axis=1);q=joint/likelihood[:,None];Nk=q.sum(axis=0)
 newpi=Nk/len(data);newtheta=(q.T@data)/Nk[:,None]
 newjoint=np.array([[newpi[h]*np.prod(np.where(row==1,newtheta[h],1-newtheta[h]))for h in range(len(pi))]for row in data])
 oldLL=np.log(likelihood).sum();newLL=np.log(newjoint.sum(axis=1)).sum()
 Qold=np.sum(q*np.log(joint));Qnew=np.sum(q*np.log(newjoint));entropy=-np.sum(q*np.log(q))
 prediction=[]
 for x in [0,1]:
  probs=[]
  for y in [0,1]:
   obs=np.array([x,y]);probs.append(sum(newpi[h]*np.prod(np.where(obs==1,newtheta[h],1-newtheta[h]))for h in range(len(pi))))
  prediction.append(np.array(probs)/sum(probs))
 return {"joint":joint,"observed_likelihood":likelihood,"posterior":q,"effective_counts":Nk,"weighted_one_counts":q.T@data,"new_pi":newpi,"new_theta":newtheta,"new_joint":newjoint,"new_observed_likelihood":newjoint.sum(axis=1),"old_log_likelihood":oldLL,"new_log_likelihood":newLL,"Q_old":Qold,"Q_new":Qnew,"entropy":entropy,"bound_old":Qold+entropy,"bound_new":Qnew+entropy,"prediction_y_given_x":prediction}
def run_core(c):
 out={};a=c["mass"];joint=np.asarray(a["joint"],float);logs=np.log(joint)
 out["H01"]={"joint":joint,"total_mass":joint.sum(),"max_by_y":joint.max(axis=1),"marginal_y":joint.sum(axis=1),"max_prediction":int(joint.max(axis=1).argmax()),"marginal_prediction":int(joint.sum(axis=1).argmax()),"log_mass":logs,"logsumexp_by_y":[logsumexp(row)for row in logs]}
 p=np.asarray(a["posterior"],float);features=np.asarray(a["features"],float)
 out["H02"]={"posterior":p,"features":features,"expected_feature":p@features,"hard_first_feature":features[0]}
 a=c["alignment"];T=a["frames"];S=a["states"];oral=a["oral_uniform_frames"]
 out["H03"]={"frames":T,"states":S,"nonempty_ordered_segmentations":math.comb(T-1,S-1),"oral_uniform_frames":oral,"oral_uniform_length":oral/S,"oral_segmentations":math.comb(oral-1,S-1),"original_15_frame_lengths":[3,2,3,3,4]}
 means=np.asarray(a["initial_means"],float);trace=[]
 for i in range(a["iterations"]):
  r=alignment(a["observations"],means);path=np.asarray(r["path"]);x=np.asarray(a["observations"])
  new=np.array([x[path==s].mean()for s in range(S)])
  oldscore=r["best_score"];newscore=-sum((x[t]-new[h])**2 for t,h in enumerate(path))
  trace.append({"iteration":i+1,"alignment":r,"new_means":new,"score_before":oldscore,"fixed_path_score_after":newscore})
  if np.max(np.abs(new-means))<1e-12:break
  means=new
 out["H04"]={"model":"new one-dimensional Gaussian acoustic example, fixed variance; emission score = -(x-mean)^2","trace":trace,"final_means":means}
 a=c["six_pair"];boxes=np.asarray(a["box_features"],float);w=np.asarray(a["weights"],float);d=boxes.shape[1];rows=[]
 for box,x in enumerate(boxes):
  for h in [0,1]:
   f=np.zeros(2*d);f[h*d:(h+1)*d]=x;rows.append({"box":box,"h":h,"feature":f,"score":float(w@f),"loss":a["loss"][box],"augmented":float(w@f+a["loss"][box])})
 X=np.array([r["feature"]for r in rows]);loss=np.array([r["loss"]for r in rows]);scores=X@w
 scaled=w.copy();scaled[d:]*=a["rescale_h2"]
 out["H05"]={"rows":rows,"weights":w,"rescaled_weights":scaled,"rescaled_scores":X@scaled,"original_prediction":int(scores.argmax()),"rescaled_prediction":int((X@scaled).argmax())}
 pred=choose(rows,"score");goldrows=[r for r in rows if r["box"]==a["gold_box"]];gold=choose(goldrows,"score");aug=choose(rows,"augmented")
 out["H06"]={"prediction":pred,"gold_completion":gold,"loss_augmented":aug,"latent_hinge":aug["augmented"]-gold["score"]}
 goldindex=2*a["gold_box"]+a["known_gold_h"];goldphi=X[goldindex];hinge=aug["augmented"]-scores[goldindex]
 grad=w+a["C"]*(aug["feature"]-goldphi);new=w-a["eta"]*grad;newscores=X@new;newhinge=max(newscores+loss)-newscores[goldindex]
 out["H07"]={"known_gold_index":goldindex,"scores":scores,"augmented_scores":scores+loss,"hinge":hinge,"regularizer":.5*w@w,"objective":.5*w@w+a["C"]*hinge,"gradient":grad,"eta":a["eta"],"new_weights":new,"new_scores":newscores,"new_hinge":newhinge,"new_objective":.5*new@new+a["C"]*newhinge}
 constraints=goldphi-X
 out["H08"]={"feature_differences":constraints,"losses":loss,"solution":qp_enumerate(constraints,loss,a["C"])}
 a=c["dc"];flines=[(s,0.)for s in a["gold_slopes"]]+[(s,a["loss"])for s in a["wrong_slopes"]];glines=[(s,0.)for s in a["gold_slopes"]];C=a["C"]
 def J(x):return .5*x*x+C*(envelope_value(x,flines)-envelope_value(x,glines))
 optimum,candidates=univariate_minimum(flines,glines,C)
 rows=[{"w":x,"f":envelope_value(x,flines),"g":envelope_value(x,glines),"hinge":envelope_value(x,flines)-envelope_value(x,glines),"objective":J(x),"surrogates":[.5*x*x+C*(envelope_value(x,flines)-s*x)for s in a["gold_slopes"]]}for x in a["grid"]]
 out["H09"]={"f_lines":flines,"gold_lines":glines,"C":C,"rows":rows,"stationary_and_boundary_candidates":candidates,"global_minimum":optimum}
 traces=[]
 for start in a["initials"]:
  x=float(start);tr=[]
  for iteration in range(a["iterations"]):
   gh=max(range(len(glines)),key=lambda h:glines[h][0]*x);s=glines[gh][0]
   nextrow,_=univariate_minimum(flines,[(s,0.)],C);new=nextrow["w"]
   Aold=.5*x*x+C*(envelope_value(x,flines)-s*x);Anew=nextrow["objective"]
   tr.append({"iteration":iteration+1,"w":x,"gold_branch":gh,"gold_slope":s,"objective":J(x),"surrogate_at_current":Aold,"new_w":new,"surrogate_at_new":Anew,"new_objective":J(new),"upper_bound_gap":Anew-J(new),"surrogate_decrease":Aold-Anew})
   if abs(new-x)<1e-12:break
   x=new
  traces.append({"initial":start,"trace":tr,"final_w":x,"final_objective":J(x)})
 out["H10"]={"traces":traces}
 e=c["tie"]["epsilon"];tf=[(0.,0.),(2.,0.),(0.,1.),(1.,1.)];tg=[(0.,0.),(2.,0.)]
 def tj(x):return .5*x*x+envelope_value(x,tf)-envelope_value(x,tg)
 tie_choices=[]
 for s in [0.,2.]:
  minimum,_=univariate_minimum(tf,[(s,0.)]);z=minimum["w"];tie_choices.append({"gold_slope":s,"new_w":z,"surrogate_minimum":minimum["objective"],"new_objective":tj(z)})
 out["H11"]={"epsilon":e,"values":[{"w":x,"objective":tj(x)}for x in [-1,-e,0,e,1]],"choices":tie_choices,"left_difference":(tj(0)-tj(-e))/e,"right_difference":(tj(e)-tj(0))/e,"central_difference":(tj(e)-tj(-e))/(2*e),"exact_one_sided_derivatives":[0,-1],"exact_central_limit":-.5}
 out["H12"]={"current_w":1,"objective_at_current":1,"auxiliary_at_current":1,"objective_derivative_at_current":2,"auxiliary_derivative_at_current":2,"auxiliary_minimizer":-3,"objective_at_auxiliary_minimizer":9,"auxiliary_at_minimizer":-3}
 a=c["em"];pi=np.asarray(a["pi"],float);theta=np.asarray(a["theta"],float);steps=[]
 for iteration in range(a["iterations"]):
  z=em_step(a["data"],pi,theta);steps.append(z);pi=z["new_pi"];theta=z["new_theta"]
 out["H13"]={"data":a["data"],"initial_pi":a["pi"],"initial_theta":a["theta"],"first_step":steps[0],"iterations":steps,"final_pi":pi,"final_theta":theta}
 return out

def run_applications(c):
 out={}
 a=c["coreference"];n=a["nodes"];edges=a["edges"];weights=a["scores"];clusters=a["gold_clusters"];membership={u:k for k,g in enumerate(clusters)for u in g};rows=[]
 for mask in product([0,1],repeat=len(edges)):
  parent=list(range(n+1))
  def find(u):
   while parent[u]!=u:u=parent[u]
   return u
  chosen=[];valid=True
  for take,(u,v),score in zip(mask,edges,weights):
   if take:
    ru,rv=find(u),find(v)
    if ru==rv:valid=False;break
    parent[ru]=rv;chosen.append((u,v,score))
  if not valid:continue
  same=sum(membership[u]==membership[v]for u,v,_ in chosen);cross=len(chosen)-same
  raw=sum(s for _,_,s in chosen);loss=n-len(clusters)-same+cross;modified=n-len(clusters)-same+a["cross_cost"]*cross
  gold=all((find(u)==find(v))==(membership[u]==membership[v])for u,v in combinations(range(1,n+1),2))
  rows.append({"edges":[[u,v]for u,v,_ in chosen],"score":raw,"same_edges":same,"cross_edges":cross,"loss":loss,"augmented":raw+loss,"modified_loss":modified,"modified_augmented":raw+modified,"gold":gold})
 completion=choose([r for r in rows if r["gold"]],"score");aug=choose(rows,"augmented");modified=choose(rows,"modified_augmented")
 out["H14"]={"forest_count":len(rows),"forests":rows,"prediction":choose(rows,"score"),"completion":completion,"loss_augmented":aug,"modified_loss_augmented":modified,"hinge":aug["augmented"]-completion["score"],"modified_hinge":modified["modified_augmented"]-completion["score"]}
 a=c["ranking"];k=a["k"];maxprecision=min(k,sum(a["relevant"]))/k;rows=[]
 for ids in combinations(range(len(a["scores"])),k):
  precision=sum(a["relevant"][i]for i in ids)/k;score=sum(a["scores"][i]for i in ids)/k;loss=maxprecision-precision
  rows.append({"documents":ids,"score":score,"precision":precision,"loss":loss,"augmented":score+loss})
 gold=choose([r for r in rows if abs(r["loss"])<1e-12],"score");aug=choose(rows,"augmented")
 out["H15"]={"k":k,"maximum_precision":maxprecision,"rows":rows,"prediction":choose(rows,"score"),"completion":gold,"loss_augmented":aug,"hinge":aug["augmented"]-gold["score"]}
 a=c["sentiment"];p=np.asarray(a["polarity"],float);s=np.asarray(a["subjectivity"],float);L=a["L"];N=math.sqrt(L);rows=[]
 for y in [-1,1]:
  for size in range(L+1):
   for ids in combinations(range(len(p)),size):
    z=np.zeros(len(p));z[list(ids)]=1;feature=np.r_[y*z,z]/N;num=sum(y*p[i]+s[i]for i in ids);score=num/N;loss=int(y!=a["gold_y"])
    rows.append({"y":y,"selected":[i+1 for i in ids],"numerator":num,"feature":feature,"score":score,"loss":loss,"augmented":score+loss})
 gold=choose([r for r in rows if r["y"]==a["gold_y"]],"score");aug=choose(rows,"augmented")
 out["H16"]={"L":L,"normalizer":N,"rows":rows,"best_by_y":[choose([r for r in rows if r["y"]==y],"score")for y in [-1,1]],"prediction":choose(rows,"score"),"completion":gold,"loss_augmented":aug,"hinge":aug["augmented"]-gold["score"],"hinge_selected_subgradient":aug["feature"]-gold["feature"]}
 a=c["summary"];n=a["sentences"];k=a["segments"];selected=set(a["selected"]);rows=[]
 for cuts in combinations(range(1,n),k-1):
  ends=(0,)+cuts+(n,);segments=[list(range(ends[j]+1,ends[j+1]+1))for j in range(k)];purity=[]
  for segment in segments:
   hit=sum(s in selected for s in segment);purity.append(max(hit,len(segment)-hit)/len(segment))
  rows.append({"cuts":cuts,"segments":segments,"purities":purity,"sum_purity":sum(purity)})
 sims=a["similarities"]
 out["H17"]={"rows":rows,"best":choose(rows,"sum_purity"),"all_pairs_mean":sum(sims)/3,"adjacent_pairs_mean":(sims[0]+sims[2])/2}
 a=c["action"];theta=[]
 for y in range(2):theta.extend([a["root"][y]]+np.array(a["unary"][y]).ravel().tolist()+np.array(a["pair"][y]).ravel().tolist())
 theta=np.array(theta);rows=[]
 for y in range(2):
  for h in product(range(2),repeat=3):
   phi=np.zeros(30);off=15*y;phi[off]=1
   for j,v in enumerate(h):phi[off+1+2*j+v]=1
   phi[off+7+2*h[0]+h[1]]=1;phi[off+11+2*h[1]+h[2]]=1
   score=float(theta@phi);loss=int(y!=a["gold_y"])
   rows.append({"y":y,"h":h,"feature":phi,"score":score,"loss":loss,"augmented":score+loss})
 X=np.array([r["feature"]for r in rows]);scores=X@theta;prob=softmax(scores);goldids=[i for i,r in enumerate(rows)if r["y"]==a["gold_y"]]
 q=np.zeros(16);q[goldids]=softmax(scores[goldids]);goldrows=[rows[i]for i in goldids];gold=choose(goldrows,"score");aug=choose(rows,"augmented")
 dp=[]
 for y in range(2):
  U=np.array(a["unary"][y]);V=np.array(a["pair"][y]);msg32=[];bp32=[]
  for b in range(2):
   z=U[2]+V[1,b];msg32.append(float(z.max()));bp32.append(int(z.argmax()))
  msg21=[];bp21=[]
  for first in range(2):
   z=U[1]+V[0,first]+msg32;msg21.append(float(z.max()));bp21.append(int(z.argmax()))
  root_values=a["root"][y]+U[0]+msg21;first=int(root_values.argmax());second=bp21[first];third=bp32[second]
  dp.append({"y":y,"message_3_to_2":msg32,"backpointer_3":bp32,"message_2_to_1":msg21,"backpointer_2":bp21,"root_values":root_values,"best_h":[first,second,third],"best_score":float(root_values.max())})
 logZ=logsumexp(scores);logZgold=logsumexp(scores[goldids])
 out["H18"]={"parameters":theta,"rows":rows,"dp":dp,"prediction":choose(rows,"score"),"completion":gold,"loss_augmented":aug,"hinge":aug["augmented"]-gold["score"],"hinge_selected_subgradient":aug["feature"]-gold["feature"],"partition_by_y":[float(np.exp(scores[:8]).sum()),float(np.exp(scores[8:]).sum())],"joint_probability":prob,"gold_conditional_hidden_probability":q,"p_gold":float(np.exp(logZgold-logZ)),"log_p_gold":logZgold-logZ,"log_likelihood_gradient":q@X-prob@X,"negative_log_likelihood_gradient":prob@X-q@X,"negative_log_likelihood_hessian":covariance(X,prob)-covariance(X,q)}
 a=c["dpm_star"];rows=[];transforms=[]
 for r,root in enumerate(a["root_scores"]):
  for j in range(len(a["part_responses"])):
   anchor=2*r+a["anchor_offsets"][j];values=[v-a["quadratic_cost"][j]*(q-anchor)**2 for q,v in enumerate(a["part_responses"][j])];best=max(values)
   transforms.append({"root":r,"part":j+1,"anchor":anchor,"values":values,"best":best,"argmax":[q for q,v in enumerate(values)if abs(v-best)<1e-12]})
  for pos in product(*[range(len(v))for v in a["part_responses"]]):
   parts=[a["part_responses"][j][q]-a["quadratic_cost"][j]*(q-(2*r+a["anchor_offsets"][j]))**2 for j,q in enumerate(pos)]
   rows.append({"root":r,"positions":pos,"root_score":root,"part_scores":parts,"score":root+sum(parts)+a["bias"]})
 root_best=[choose([v for v in rows if v["root"]==r],"score")for r in range(len(a["root_scores"]))]
 out["H19"]={"transforms":transforms,"rows":rows,"best_by_root":root_best,"winner":choose(rows,"score")}
 a=c["negative_cache"];X=np.array(a["features"]);old=X@a["old"];new=X@a["new"];oldwinner=int(old.argmax())
 out["H20"]={"old_scores":old,"new_scores":new,"old_winner":oldwinner,"new_winner":int(new.argmax()),"true_new_hinge":max(0,1+new.max()),"old_configuration_new_hinge":max(0,1+new[oldwinner]),"cached_example_hinge":max(0,1+max(a["cached_scores"])),"sum_configuration_hinges":sum(max(0,1+s)for s in a["cached_scores"])}
 a=c["nms"];boxes=a["boxes"];score=a["scores"];threshold=a["threshold"]
 def area(b):return (b[2]-b[0])*(b[3]-b[1])
 def intersection(a,b):return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
 def ratio(selected,candidate,kind):
  n=intersection(boxes[selected],boxes[candidate]);den=area(boxes[candidate])if kind=="coverage"else area(boxes[selected])+area(boxes[candidate])-n
  return n/den
 def nms(kind):
  keep=[];trace=[]
  for i in sorted(range(len(score)),key=lambda q:(-score[q],q)):
   causes=[j for j in keep if ratio(j,i,kind)>=threshold]
   trace.append({"candidate":i,"suppressed_by":causes})
   if not causes:keep.append(i)
  return {"keep":keep,"trace":trace}
 pairs=[{"selected":i,"candidate":j,"intersection":intersection(boxes[i],boxes[j]),"coverage":ratio(i,j,"coverage"),"iou":ratio(i,j,"iou")}for i,j in combinations(range(len(boxes)),2)]
 out["H21"]={"pairs":pairs,"coverage":nms("coverage"),"iou":nms("iou"),"threshold":threshold,"coordinate_convention":"continuous boxes, area=(x2-x1)*(y2-y1)"}
 a=c["hog"];F=np.asarray(a["matrix"]);m,n=F.shape;B=np.zeros((m+n,m*n))
 for i in range(m):B[i,i*n:(i+1)*n]=1
 for j in range(n):B[m+j,j::n]=1
 out["H22"]={"matrix":F,"row_sums":F.sum(axis=1),"column_sums":F.sum(axis=0),"total":F.sum(),"analytic_features":m+n,"mapping_rank":int(np.linalg.matrix_rank(B)),"mapping":B,"final_channels":31,"unsigned":9,"signed":18,"energy":4}
 return out

def latent_perceptron(a):
 x=a["observations"];names=a["states"];S=len(names);O=len(a["emission"]);gold=a["gold_labels"];T=len(x)
 theta=np.r_[np.asarray(a["emission"]).ravel(),np.asarray(a["transition"]).ravel()].astype(float);emdim=O*S
 def feature(h):
  f=np.zeros(emdim+S*S)
  for obs,s in zip(x,h):f[obs*S+s]+=1
  for r,s in zip(h,h[1:]):f[emdim+r*S+s]+=1
  return f
 candidates=list(product(range(S),repeat=T));X=np.array([feature(h)for h in candidates])
 projected=[[s//2 for s in h]for h in candidates];goldids=[i for i,y in enumerate(projected)if y==gold]
 def best(t,restrict=False):
  scores=X@t;ids=goldids if restrict else range(len(candidates));value=max(scores[i]for i in ids)
  i=next(i for i in ids if abs(scores[i]-value)<=1e-12);return i,float(scores[i])
 def dp(t,restrict=False):
  previous={};layers=[]
  for pos,obs in enumerate(x):
   now={}
   for s in range(S):
    if restrict and s//2!=gold[pos]:continue
    if pos==0:now[s]=(t[obs*S+s],(s,))
    else:
     opts=[(v+t[emdim+r*S+s]+t[obs*S+s],p+(s,))for r,(v,p)in previous.items()]
     v=max(z[0]for z in opts);now[s]=min((z for z in opts if abs(z[0]-v)<=1e-12),key=lambda z:z[1])
   layers.append([{"state":s,"score":float(v),"path":p}for s,(v,p)in now.items()]);previous=now
  value=max(z[0]for z in previous.values());winner=min(z[1]for z in previous.values()if abs(z[0]-value)<=1e-12)
  return {"layers":layers,"score":float(value),"path":winner}
 current=theta.copy();trace=[]
 for iteration in range(a["iterations"]):
  ip,sp=best(current);ig,sg=best(current,True);update=projected[ip]!=gold;delta=X[ig]-X[ip]if update else np.zeros_like(current);after=current+delta
  pd=dp(current);gd=dp(current,True)
  assert list(pd["path"])==list(candidates[ip])and list(gd["path"])==list(candidates[ig])
  trace.append({"iteration":iteration+1,"before":current.copy(),"prediction":candidates[ip],"prediction_labels":projected[ip],"prediction_score":sp,"gold_completion":candidates[ig],"gold_score":sg,"delta":delta,"after":after.copy(),"updated":update,"unconstrained_dp":pd,"gold_dp":gd})
  current=after
  if not update:break
 initial=X@theta;first=X@trace[0]["after"];final=X@current
 return {"states":names,"observations":x,"gold_labels":gold,"initial_weights":theta,"feature_order":[f"emission_x{o}_{s}"for o in range(O)for s in names]+[f"transition_{r}_{s}"for r in names for s in names],"all_candidates":[{"path":h,"labels":projected[i],"feature":X[i],"initial_score":initial[i],"after_first_score":first[i],"final_score":final[i]}for i,h in enumerate(candidates)],"gold_candidate_count":len(goldids),"trace":trace,"updates":sum(r["updated"]for r in trace),"final_weights":current,"final_prediction":candidates[best(current)[0]],"final_labels":projected[best(current)[0]],"converged_on_example":projected[best(current)[0]]==gold,"tie_rule":"lexicographic complete path, scores within 1e-12 treated as floating-point ties"}
def run_last(c):
 out={};a=c["hierarchy"];WH=a["W"]*a["H"];C=a["channels"];hog=[WH*C,4*WH*C,4*WH*C];shape=45*4
 out["H23"]={"nodes":[1,9,36],"edges":45,"hog_by_layer":hog,"hog_total":sum(hog),"shape":shape,"per_view":sum(hog)+shape,"all_views_before_bias":(sum(hog)+shape)*a["views"]}
 a=c["icccp"];counts=[a["initial"]*a["growth"]**i for i in range(a["rounds"])];total=sum(counts);standard=a["rounds"]*a["standard_per_round"]
 out["H24"]={"counts":counts,"geometric_sum":sum(a["growth"]**i for i in range(a["rounds"])),"total_scans":total,"standard_scans":standard,"standard_div_incremental":standard/total,"fraction_saved":1-total/standard,"unit":"unrounded image scans"}
 out["H25"]=latent_perceptron(c["perceptron"])
 a=c["averaging"];weights=np.asarray(a["weights"],float);delta=np.asarray(a["feature_difference"]);average=weights.mean(axis=0)
 out["H26"]={"weights":weights,"average":average,"last":weights[-1],"feature_difference":delta,"average_difference_score":float(average@delta),"last_difference_score":float(weights[-1]@delta)}
 a=c["bound"];u=np.asarray(a["separator"],float);splits=a["splits"];expanded=np.repeat(u,splits);T2=float(expanded@expanded);bound=2*T2*a["M"]**2/a["margin"]**2
 out["H27"]={"separator":u,"separator_norm":float(np.linalg.norm(u)),"expanded_separator":expanded,"T_squared":T2,"T":math.sqrt(T2),"margin":a["margin"],"latent_margin_lower_bound":a["margin"]/math.sqrt(T2),"M":a["M"],"mistake_bound":bound,"integer_upper_bound":math.floor(bound),"initialization":"zero"}
 a=c["nonseparable"];g=np.asarray(a["g"]);short=np.maximum(0,a["margin"]-g);D2=float(short@short);bound=(math.sqrt(2)*a["M"]+math.sqrt(D2))**2/a["margin"]**2
 out["H28"]={"g":g,"margin":a["margin"],"shortfalls":short,"D_squared":D2,"D":math.sqrt(D2),"M":a["M"],"bound_for_specified_separator_and_margin":bound,"scope":"the given finite presentation sequence"}
 return out
def run(c):
 groups={};groups.update(run_core(c));groups.update(run_applications(c));groups.update(run_last(c))
 for key,value in groups.items():value["title"]=GROUP_TITLES[key]
 return clean({"config_name":c.get("name","custom"),"group_count":len(groups),"groups":groups,"status":"computed","conventions":{"new_examples":"All configurable numerical examples are newly constructed teaching examples; classroom counts and paper results are labeled separately in the notes.","argmax":"First lexicographic candidate among floating-point ties within 1e-12 unless a group states a coordinate order.","likelihood":"EM uses a two-component Bernoulli product mixture; action HCRF marginalizes hidden configurations.","alignment":"All states appear in order, each for at least one frame; score is negative squared error for the added acoustic example."}})
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data",type=Path,default=Path(__file__).with_name("inputs.json"));p.add_argument("--out",type=Path,default=Path(__file__).with_name("results.json"));args=p.parse_args()
 c=json.loads(args.data.read_text(encoding="utf-8"));r=run(c);args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
 print(json.dumps({"output":str(args.out),"config":r["config_name"],"groups":r["group_count"],"alignment_rounds":len(r["groups"]["H04"]["trace"]),"perceptron_updates":r["groups"]["H25"]["updates"],"perceptron_correct":r["groups"]["H25"]["converged_on_example"]},ensure_ascii=False))
if __name__=="__main__":main()
