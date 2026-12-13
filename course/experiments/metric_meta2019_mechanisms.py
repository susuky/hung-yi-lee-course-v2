"""Small, explicit calculations for Metric-based Meta Learning 2019.
All toy inputs and intermediate states are retained. No model training here.
"""
import os
os.environ["OMP_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import json,math
from pathlib import Path
import numpy as np

OUT=Path("experiments/output/metric-meta-learning-2019")
A={}
def save(k,x):
 A[k]=np.asarray(x)
 return A[k]
def softmax(x,axis=-1):
 z=x-np.max(x,axis=axis,keepdims=True);e=np.exp(z)
 return e/e.sum(axis=axis,keepdims=True)
def sigmoid(x):return 1/(1+np.exp(-x))
def fd(fn,x,eps=1e-6):
 g=np.empty_like(x,dtype=float)
 for i in range(x.size):
  a=x.copy().reshape(-1);b=x.copy().reshape(-1)
  a[i]+=eps;b[i]-=eps
  g.reshape(-1)[i]=(fn(a.reshape(x.shape))-fn(b.reshape(x.shape)))/(2*eps)
 return g
def proto(s,q):
 c=s.mean(1);v=-((q[:,None,:]-c[None,:,:])**2).sum(-1)
 return c,v,softmax(v)
def matching(s,q):
 c,k,d=s.shape;v=-((q[:,None,:]-s.reshape(c*k,d)[None,:,:])**2).sum(-1)
 return softmax(v).reshape(len(q),c,k).sum(-1)
def ce(p,y):return -np.log(p[np.arange(len(y)),y]).mean()

def main():
 OUT.mkdir(parents=True,exist_ok=True);report={}
 # Centroid, logits, shared query/support gradient.
 s=save("proto_support",[[[0.,0.],[2.,0.]],[[0.,3.],[2.,3.]],[[4.,1.],[4.,3.]]])
 q=save("proto_query",[[1.2,.7],[3.2,2.],[1.,2.1]])
 y=save("proto_labels",[0,2,1]).astype(int)
 c,v,p=proto(s,q);save("proto_centroids",c);save("proto_logits",v);save("proto_probability",p)
 linear=2*q@c.T-(c*c).sum(1)[None,:]
 save("proto_linear_logits",linear)
 dz=(p-np.eye(3)[y])/len(y)
 gq=(-2*dz[:,:,None]*(q[:,None,:]-c[None,:,:])).sum(1)
 gc=(2*dz[:,:,None]*(q[:,None,:]-c[None,:,:])).sum(0)
 gs=np.repeat((gc/s.shape[1])[:,None,:],s.shape[1],axis=1)
 gqfd=fd(lambda x:ce(proto(s,x)[2],y),q)
 gsfd=fd(lambda x:ce(proto(x,q)[2],y),s)
 for k,a in [("proto_query_gradient",gq),("proto_support_gradient",gs),("proto_query_gradient_fd",gqfd),("proto_support_gradient_fd",gsfd)]:save(k,a)
 report["prototype"]={"loss":ce(p,y),"argmax":p.argmax(1).tolist(),"softmax_linear_difference":float(np.max(abs(softmax(linear)-p))),"query_gradient_fd_max_abs":float(abs(gq-gqfd).max()),"support_gradient_fd_max_abs":float(abs(gs-gsfd).max()),"mean_minimizes_sum_squared_distance":True}
 # Mean-of-points versus weighted examples.
 ss=save("readout_support",[[[-2.],[2.]],[[.8],[1.2]]]);qq=save("readout_query",[[0.]])
 pp=save("readout_prototype_probability",proto(ss,qq)[2]);mp=save("readout_matching_probability",matching(ss,qq))
 one=ss[:,:1];onep=proto(one,qq)[2];onem=matching(one,qq)
 dup_logits=np.array([0.,0.,0.]);dup_labels=np.array([0,0,1])
 dp=np.bincount(dup_labels,weights=softmax(dup_logits),minlength=2)
 report["readout"]={"prototype_probability":pp.tolist(),"matching_probability":mp.tolist(),"one_shot_max_difference":float(abs(onep-onem).max()),"duplicate_one_class_equal_similarity_probability":dp.tolist(),"before_duplicate_probability":[.5,.5]}
 save("duplicate_logits",dup_logits);save("duplicate_labels",dup_labels);save("duplicate_class_probability",dp)
 # Cosine and full normalization Jacobian.
 x=save("norm_x",[3.,4.]);z=save("norm_z",[4.,3.]);u=x/np.linalg.norm(x);w=z/np.linalg.norm(z)
 J=(np.eye(2)-np.outer(u,u))/np.linalg.norm(x)
 Jfd=np.column_stack([fd(lambda v: (v/np.linalg.norm(v))[i],x) for i in range(2)]).T
 save("normalization_jacobian",J);save("normalization_jacobian_fd",Jfd)
 report["normalization"]={"cosine":float(u@w),"unit_squared_distance":float(((u-w)**2).sum()),"two_minus_two_cosine":float(2-2*u@w),"jacobian_fd_max_abs":float(abs(J-Jfd).max()),"radial_derivative_norm":float(np.linalg.norm(J@x))}
 # PCA can prioritize a large nuisance axis.
 samples=save("pca_samples",[[-1.,-20.],[-1.,20.],[1.,-20.],[1.,20.]])
 labels=save("pca_labels",[0,0,1,1])
 centered=samples-samples.mean(0)
 _,singular,Vt=np.linalg.svd(centered,full_matrices=False)
 save("pca_singular_values",singular);save("pca_directions",Vt);save("pca_first_coordinate",centered@Vt[0]);save("label_coordinate",samples[:,0])
 report["pca"]={"first_axis_variance_fraction":float(singular[0]**2/(singular**2).sum()),"same_coordinate_contains_both_labels":True,"label_axis_separates":True}
 # Shared-encoder Siamese gradients add from both branches.
 W=save("siamese_W",[[.4,-.2],[.1,.5]])
 xa=save("siamese_xa",[1.,2.]);xb=save("siamese_xb",[-1.,.5]);alpha=save("siamese_alpha",[-.7,-.4]);bias=.2
 def sloss(mat):
  d=mat@xa-mat@xb;v=alpha@abs(d)+bias
  return np.logaddexp(0,-v)
 za=W@xa;zb=W@xb;delta=za-zb;logit=alpha@abs(delta)+bias;score=sigmoid(logit)
 gd=(score-1)*alpha*np.sign(delta)
 gl=np.outer(gd,xa);gr=np.outer(-gd,xb);gw=gl+gr
 save("siamese_left_gradient",gl);save("siamese_right_gradient",gr);save("siamese_shared_gradient",gw);save("siamese_shared_gradient_fd",fd(sloss,W))
 # Two positive versus eight negative pairs: balanced BCE differs from all-pair mean.
 pos=save("balanced_positive_logits",[1.,-.5]);neg=save("balanced_negative_logits",[-1.,-2.,.1,.2,-.3,-.8,1.,.4])
 balanced=.5*np.logaddexp(0,-pos).mean()+.5*np.logaddexp(0,neg).mean()
 allmean=(np.logaddexp(0,-pos).sum()+np.logaddexp(0,neg).sum())/10
 report["siamese"]={"score":float(score),"loss":float(sloss(W)),"swap_score":float(sigmoid(alpha@abs(zb-za)+bias)),"shared_gradient_fd_max_abs":float(abs(gw-fd(sloss,W)).max()),"balanced_loss":float(balanced),"all_pairs_mean_loss":float(allmean),"positive_weight_per_pair":.25,"negative_weight_per_pair":.0625}
 # A learned concatenation head can be asymmetric and need not output one at self-match.
 Wr=save("relation_toy_W",[[.8,-.3,.2,.5],[-.6,.4,.9,-.2]])
 br=save("relation_toy_b",[.1,-.1]);vr=save("relation_toy_v",[.7,-.4])
 ra=save("relation_toy_a",[1.,.2]);rb=save("relation_toy_b_input",[-.4,.8])
 def relation(a,b):return float(sigmoid(vr@np.maximum(Wr@np.r_[a,b]+br,0)+.05))
 rgrid=np.linspace(0,1,501);mse=.2*(rgrid-1)**2+.8*rgrid**2
 save("constant_relation_score",rgrid);save("constant_relation_mse",mse);save("constant_relation_derivative",2*(rgrid-.2))
 report["relation"]={"score_ab":relation(ra,rb),"score_ba":relation(rb,ra),"score_aa":relation(ra,ra),"constant_optimum":.2,"constant_minimum_mse":.16,"gradient_wrt_constant_logit_at_optimum":0.0}
 # Full context embedding: a tiny, fixed-weight example of the paper's equations.
 rng=np.random.default_rng(2710);d=2
 support=save("fce_support",[[.2,.9],[.4,.6],[-.7,.1],[-.4,-.3]])
 query=save("fce_query",[.15,.55]);flabel=save("fce_labels",[0,0,1,1]).astype(int)
 def params(name,rec):
  return save(name+"_Wx",rng.normal(0,.5,(d,4*d))),save(name+"_Wh",rng.normal(0,.4,(rec,4*d))),save(name+"_bias",np.r_[np.zeros(d),np.ones(d)*.2,np.zeros(2*d)])
 pf=params("fce_forward",d);pb=params("fce_backward",d);pq=params("fce_query_lstm",2*d)
 def cell(xx,rr,cc,par):
  gx=xx@par[0]+rr@par[1]+par[2];i,f,g,o=np.split(gx,4)
  i=sigmoid(i);f=sigmoid(f);g=np.tanh(g);o=sigmoid(o)
  cn=f*cc+i*g;hn=o*np.tanh(cn)
  return hn,cn,np.r_[i,f,g,o]
 def context(ss):
  forward=[];backward=[];hh=np.zeros(d);cc=np.zeros(d)
  for xx in ss:
   hh,cc,_=cell(xx,hh,cc,pf);forward.append(hh.copy())
  hh=np.zeros(d);cc=np.zeros(d)
  for xx in ss[::-1]:
   hh,cc,_=cell(xx,hh,cc,pb);backward.append(hh.copy())
  return ss+np.array(forward)+np.array(backward)[::-1]
 def read(g,tag):
  hh=query.copy();cc=np.zeros(d);states=[hh.copy()];att=[];reads=[];cells=[cc.copy()];gates=[]
  for step in range(3):
   aa=softmax(g@hh);rr=aa@g
   hhat,cc,gg=cell(query,np.r_[hh,rr],cc,pq);hh=hhat+query
   att.append(aa);reads.append(rr);states.append(hh.copy());cells.append(cc.copy());gates.append(gg)
  cos=(g@hh)/(np.linalg.norm(g,axis=1)*np.linalg.norm(hh))
  aa=softmax(cos);prob=np.bincount(flabel,weights=aa,minlength=2)
  for key,val in [("h",states),("c",cells),("attention",att),("read",reads),("gates",gates),("final_attention",aa),("class_probability",prob)]:save(tag+"_"+key,val)
  return prob
 g=context(support);save("fce_context",g);prob=read(g,"fce_original")
 perm=save("fce_permutation",[2,0,3,1]).astype(int)
 gp=context(support[perm])[np.argsort(perm)];save("fce_permuted_context_aligned",gp);propp=read(gp,"fce_permuted")
 basic=softmax((support@query)/(np.linalg.norm(support,axis=1)*np.linalg.norm(query)))
 report["fce"]={"steps":3,"initial_h":"query vector (explicit toy choice)","gate_order":"input,forget,candidate,output","support_context_order_max_change":float(abs(g-gp).max()),"original_class_probability":prob.tolist(),"permuted_class_probability":propp.tolist(),"basic_class_probability":np.bincount(flabel,weights=basic,minlength=2).tolist(),"note":"Fixed toy weights illustrate equations; no trained Matching Network is claimed."}
 # FaceNet: unit embeddings; hard/semi-hard/easy negatives.
 ang=np.deg2rad([0.,20.,10.,30.,90.]);vec=np.stack([np.cos(ang),np.sin(ang)],1)
 save("triplet_unit_vectors",vec);a,pv=vec[0],vec[1];margin=.2;trip=[]
 for i,kind in zip([2,3,4],["hard","semi-hard","easy"]):
  nv=vec[i];dap=float(((a-pv)**2).sum());dan=float(((a-nv)**2).sum());L=max(dap-dan+margin,0)
  grads=np.stack([2*(nv-pv),2*(pv-a),2*(a-nv)]) if L>0 else np.zeros((3,2))
  raw=np.stack([a,pv,nv])*np.array([1.2,.8,1.5])[:,None]
  jac=[(np.eye(2)-np.outer(t,t))/np.linalg.norm(r) for t,r in zip([a,pv,nv],raw)]
  rawgrad=np.stack([j@gg for j,gg in zip(jac,grads)])
  def tl(v):
   unit=v/np.linalg.norm(v,axis=1,keepdims=True)
   return max(float(((unit[0]-unit[1])**2).sum()-((unit[0]-unit[2])**2).sum()+margin),0)
  ng=fd(tl,raw)
  for k,vv in [("raw",raw),("unit_gradient",grads),("raw_gradient",rawgrad),("raw_gradient_fd",ng)]:save("triplet_"+kind+"_"+k,vv)
  trip.append({"kind":kind,"d_positive_squared":dap,"d_negative_squared":dan,"loss":L,"raw_gradient_fd_max_abs":float(abs(rawgrad-ng).max())})
 report["triplet"]=trip
 distances=np.array([[1.,2.],[100.,101.],[0.,1.],[1.,5.]])
 hoff=2*sigmoid(distances[:,0]-distances[:,1])**2
 save("hoffer_distances",distances);save("hoffer_softmax_mse",hoff)
 report["hoffer"]={"losses":hoff.tolist(),"formula":"2 sigmoid(d_positive-d_negative)^2; Euclidean distances, not squared distances.","source_p3_ratio_claim":"Loss depends on the distance difference, not the ratio. (1,2) and (100,101) have equal loss."}
 # Angular margin curves and the monotone SphereFace extension.
 theta=np.linspace(0,np.pi,721);m=4;k=np.minimum(np.floor(m*theta/np.pi).astype(int),m-1)
 psi=(-1.)**k*np.cos(m*theta)-2*k
 for n,vv in [("theta",theta),("ordinary_cosine",np.cos(theta)),("sphere4_psi",psi),("am035",np.cos(theta)-.35),("arc05",np.cos(theta+.5))]:save("margin_"+n,vv)
 phi=np.pi/2
 boundaries={"normal":phi/2,"sphere_m4":phi/5,"am_m035":math.acos(.35/math.sqrt(2))-math.pi/4,"arc_m05":(phi-.5)/2}
 report["margins"]={"center_angle_degrees":90,"class1_boundary_degrees":{k:float(np.rad2deg(v)) for k,v in boundaries.items()},"theta60_target_values":{"ordinary":.5,"sphere_m4":float(((-1.)**1)*math.cos(4*math.pi/3)-2),"am_m035":.15,"arc_m05":math.cos(math.pi/3+.5)},"sphere_nonincreasing":bool(np.all(np.diff(psi)<=1e-12)),"arc_plot_monotone_interval_degrees":[0,float(180-np.rad2deg(.5))],"feature_norms":"SphereFace retains ||f||; AM/Arc use normalized f and fixed global scale."}
 # Hallucinated feature diversity can cancel under a prototype mean.
 seed=save("hallucination_seed",[[-1.],[1.]])
 noise=save("hallucination_noise",[-1.,1.]);beta=save("hallucination_beta",[.3,.5])
 hq=save("hallucination_query",[[-.2],[1.4]]);hy=save("hallucination_labels",[0,1]).astype(int)
 def augmented(bt):
  gen=seed[:,None,:]+bt[0]*np.tanh(seed[:,None,:])+bt[1]*noise[None,:,None]
  return np.concatenate((seed[:,None,:],gen),axis=1)
 aug=augmented(beta);cent,lv,hp=proto(aug,hq)
 hz=(hp-np.eye(2)[hy])/len(hy)
 hgc=(2*hz[:,:,None]*(hq[:,None,:]-cent[None,:,:])).sum(0)
 dc_da=(2/3)*np.tanh(seed);dc_db=np.full_like(seed,noise.sum()/3)
 hg=np.array([(hgc*dc_da).sum(),(hgc*dc_db).sum()])
 hfd=fd(lambda bt:ce(proto(augmented(bt),hq)[2],hy),beta)
 for n,vv in [("generated_and_seed",aug),("centroids",cent),("probability",hp),("gradient",hg),("gradient_fd",hfd)]:save("hallucination_"+n,vv)
 report["hallucination"]={"loss":ce(hp,hy),"gradient":hg.tolist(),"gradient_fd_max_abs":float(abs(hg-hfd).max()),"noise_scale_gradient":float(hg[1]),"reason":"Symmetric +/- noise cancels in each class mean for this linear-in-noise feature generator. The shared displacement term changes means and receives query-loss gradient."}
 np.savez_compressed(OUT/"mechanisms.npz",**A)
 (OUT/"mechanisms.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
 print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=="__main__":main()
