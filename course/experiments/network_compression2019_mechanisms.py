"""Small executed numerical mechanisms for the 2019 compression lesson."""
import json,math,struct
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/network-compression-2019"
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding="utf-8")
def softmax(z):
 z=np.asarray(z,dtype=np.float64);v=z-z.max(-1,keepdims=True);e=np.exp(v);return e/e.sum(-1,keepdims=True)
def ce(target,z):
 z=np.asarray(z,dtype=np.float64);a=z.max();return float(a+np.log(np.exp(z-a).sum())-target@z)
def conv(x,k):
 n,c,kh,kw=k.shape
 return np.array([[[sum(np.sum(x[j,i:i+kh,l:l+kw]*k[o,j]) for j in range(c))
                    for l in range(x.shape[2]-kw+1)] for i in range(x.shape[1]-kh+1)] for o in range(n)])
def main():
 rng=np.random.default_rng(201929)
 a={};r={}
 # The objective is centered at an explicitly chosen stationary point.
 w=np.array([.1,1.]);h=np.diag([100.,.1]);delta=-np.diag(w)
 sal=.5*np.diag(h)*w*w
 costs=np.array([.5*d@h@d for d in delta])
 r["obd"]={"weights":w.tolist(),"diagonal_curvature":np.diag(h).tolist(),
 "single_deletion_cost":costs.tolist(),"saliency":sal.tolist(),"magnitude_first":int(np.argmin(abs(w))),
 "saliency_first":int(np.argmin(sal)),"definition":"E(theta)=0.5*(theta-w)^T H (theta-w); evaluate deletion from theta=w"}
 wc=np.ones(2);hc=np.ones((2,2));dc=-wc
 r["obd"]["correlated"]={"weights":wc.tolist(),"hessian":hc.tolist(),
 "single_deletion_cost":[.5,.5],"joint_cost":float(.5*dc@hc@dc),"sum_diagonal_cost":1.,
 "objective":"E(theta)=0.5*(theta1+theta2-2)^2"}
 a.update(obd_w=w,obd_h=h,obd_delta=delta,obd_cost=costs,obd_correlated_h=hc)
 teacher=np.array([100.,10.,1.]);student=np.array([5.,1.,0.]);temps=np.array([1.,4.,10.,100.,1000.])
 kd=[]
 for T in temps:
  p=softmax(teacher/T);q=softmax(student/T);g=(q-p)/T
  fd=np.array([(ce(p,(student+np.eye(3)[i]*1e-4)/T)-ce(p,(student-np.eye(3)[i]*1e-4)/T))/2e-4 for i in range(3)])
  approx=((student-student.mean())-(teacher-teacher.mean()))/3
  kd.append({"T":float(T),"teacher_p":p.tolist(),"student_p":q.tolist(),"ce":ce(p,student/T),
  "gradient":g.tolist(),"gradient_times_T2":(g*T*T).tolist(),"finite_difference":fd.tolist(),
  "finite_difference_max_error":float(abs(g-fd).max()),"centered_high_T_gradient":approx.tolist(),
  "high_T_error":float(np.linalg.norm(g*T*T-approx))})
 r["distillation"]=kd
 a.update(kd_teacher=teacher,kd_student=student,kd_temperatures=temps)
 # Four codebook entries shared by sixteen connections.
 assignments=np.array([0]*8+[1]*4+[2]*3+[3],dtype=np.uint8)
 centroids=np.array([-1.5,-.4,.6,1.8]);target=np.linspace(-2,2,16)
 decoded=centroids[assignments];weight_grad=decoded-target
 centroid_grad=np.bincount(assignments,weights=weight_grad,minlength=4)
 fd=np.zeros(4)
 for i in range(4):
  step=np.eye(4)[i]*1e-5
  fd[i]=(.5*np.square((centroids+step)[assignments]-target).sum()-.5*np.square((centroids-step)[assignments]-target).sum())/2e-5
 codes={0:"0",1:"10",2:"110",3:"111"}
 bits="".join(codes[int(i)] for i in assignments)
 fixed="".join(format(int(i),"02b") for i in assignments)
 codefolder=OUT/"codebook-example";codefolder.mkdir(exist_ok=True)
 def pack(s):return int(s+"0"*((-len(s))%8),2).to_bytes(math.ceil(len(s)/8),"big")
 (codefolder/"centroids.bin").write_bytes(centroids.astype("<f4").tobytes())
 (codefolder/"fixed-indices.bin").write_bytes(pack(fixed))
 (codefolder/"huffman-indices.bin").write_bytes(pack(bits))
 save(codefolder/"huffman-description.json",{"codes":codes,"count":len(assignments),"meaningful_bits":len(bits)})
 r["codebook"]={"centroids":centroids.tolist(),"assignments":assignments.tolist(),"targets":target.tolist(),
 "weight_gradient":weight_grad.tolist(),"centroid_gradient_sum":centroid_grad.tolist(),"gradient_fd":fd.tolist(),
 "fixed_index_bits":len(fixed),"huffman_index_bits":len(bits),"codebook_bits":128,
 "dense_float32_bytes":64,"fixed_codebook_payload_bytes":20,"huffman_codebook_payload_bytes":20,
 "huffman_description_bytes":(codefolder/"huffman-description.json").stat().st_size,
 "note":"The 28-bit Huffman index stream and 32-bit fixed stream both occupy four whole bytes for this tiny example; description size is reported separately."}
 a.update(codebook_assignments=assignments,codebook_centroids=centroids,codebook_target=target,
          codebook_weight_gradient=weight_grad,codebook_centroid_gradient=centroid_grad)
 # BinaryConnect-style scalar training, with a real-valued shadow accumulator.
 shadow=.2;tr=[]
 for t in range(100):
  binary=1. if shadow>=0 else -1.
  loss=.5*(binary-.3)**2;grad=binary-.3
  nxt=float(np.clip(shadow-.05*grad,-1,1))
  tr.append([t,shadow,binary,loss,grad,nxt]);shadow=nxt
 tr=np.array(tr)
 STE_x=np.array([-1.5,-1.,-.5,0.,.5,1.,1.5])
 r["binary_shadow"]={"steps":100,"initial":.2,"target":.3,"lr":.05,"final":shadow,
 "rows_first10":tr[:10].tolist(),"binary_positive_fraction":float((tr[:,2]>0).mean()),
 "ste_inputs":STE_x.tolist(),"ste_derivative":(abs(STE_x)<=1).astype(int).tolist(),
 "note":"Scalar demonstration uses binary forward weight and gradient wrt binary weight to update a clipped real shadow. BNN activation STE uses the displayed indicator."}
 a.update(binary_training=tr,ste_input=STE_x,ste_derivative=(abs(STE_x)<=1).astype(float))
 bw=np.array([1,-1,1,1,-1,-1,1,-1]);bx=np.array([1,-1,-1,1,-1,1,1,-1])
 matches=int((bw==bx).sum())
 raww=np.array([.1,-.2,.3,-2.,1.2,-.9,3.,-.4])
 rawx=np.array([2.,.5,-1.,.1,3.,-.4,.2,-2.])
 gamma=np.mean(abs(raww*rawx));alpha=np.mean(abs(raww));beta=np.mean(abs(rawx))
 r["binary_dot"]={"w":bw.tolist(),"x":bx.tolist(),"matches":matches,"dot":int(bw@bx),
 "two_popcount_minus_n":2*matches-len(bw),"real_w":raww.tolist(),"real_x":rawx.tolist(),
 "optimal_joint_scale":float(gamma),"product_of_mean_scales":float(alpha*beta),
 "exact_binary_weight_scale":float(alpha),"note":"Mean(abs(w*x)) and mean(abs(w))*mean(abs(x)) generally differ."}
 a.update(binary_dot_w=bw,binary_dot_x=bx,xnor_real_w=raww,xnor_real_x=rawx)
 # Depthwise+pointwise without an intermediate nonlinearity is a constrained linear kernel.
 x=rng.normal(size=(2,5,5));d=rng.normal(size=(2,3,3));p=rng.normal(size=(4,2))
 k=p[:,:,None,None]*d[None]
 dw=np.stack([conv(x[c:c+1],d[c:c+1,None])[0] for c in range(2)])
 sep=np.einsum("oc,chw->ohw",p,dw);full=conv(x,k)
 relu_sep=np.einsum("oc,chw->ohw",p,np.maximum(dw,0))
 general=rng.normal(size=(4,2,3,3));approx=np.empty_like(general);sv=[]
 for c in range(2):
  u,s,vh=np.linalg.svd(general[:,c].reshape(4,9),full_matrices=False)
  approx[:,c]=(s[0]*np.outer(u[:,0],vh[0])).reshape(4,3,3);sv.append(s)
 r["separable"]={"full_parameters_without_bias":72,"separable_parameters_without_bias":26,
 "output_locations":9,"full_macs":648,"separable_macs":234,
 "constructed_full_max_error":float(abs(full-sep).max()),
 "intermediate_relu_output_change":float(abs(relu_sep-sep).max()),
 "general_kernel_rank1_relative_error":float(np.linalg.norm(general-approx)/np.linalg.norm(general)),
 "singular_values_by_input_channel":np.array(sv).tolist(),
 "scope":"One depthwise kernel per input channel, then four pointwise outputs. No intermediate activation for linear equivalence."}
 a.update(separable_x=x,separable_d=d,separable_p=p,separable_kernel=k,separable_full_output=full,
 separable_output=sep,separable_relu_output=relu_sep,separable_general=general,separable_approx=approx)
 # Group mixing: three groups of three channels.
 group=np.kron(np.eye(3),np.ones((3,3)));perm=np.arange(9).reshape(3,3).T.ravel()
 no_shuffle=group@group;shuffle=group@np.eye(9)[perm]@group
 r["channel_shuffle"]={"groups":3,"channels_per_group":3,"permutation_zero_based":perm.tolist(),
 "dependencies_no_shuffle":(no_shuffle!=0).astype(int).tolist(),"dependencies_with_shuffle":(shuffle!=0).astype(int).tolist(),
 "dense_pointwise_weights":81,"group_pointwise_weights":27,"shuffle_learned_parameters":0}
 a.update(shuffle_group_matrix=group,shuffle_permutation=perm,shuffle_without=no_shuffle,shuffle_with=shuffle)
 W=rng.normal(size=(6,2))@rng.normal(size=(2,4))+.05*rng.normal(size=(6,4))
 u,s,vh=np.linalg.svd(W,full_matrices=False);lr=[]
 for rank in [1,2,3,4]:
  A=u[:,:rank]*s[:rank];B=vh[:rank];approx=A@B
  lr.append({"rank":rank,"full_parameters":24,"factor_parameters":rank*10,
             "relative_error":float(np.linalg.norm(W-approx)/np.linalg.norm(W)),
             "squared_error":float(np.square(W-approx).sum()),
             "discarded_singular_square_sum":float(np.square(s[rank:]).sum())})
 r["low_rank"]={"matrix_shape":[6,4],"singular_values":s.tolist(),"rows":lr,
 "saving_condition":"r*(m+n)<m*n; no bias or activation inserted"};a.update(low_rank_W=W,low_rank_u=u,low_rank_s=s,low_rank_vh=vh)
 r["fire"]={"input_channels":64,"squeeze":16,"expand_1x1":32,"expand_3x3":32,
 "weights":64*16+16*32+9*16*32,"biases":16+32+32,
 "full_3x3_weights_same_input_output":9*64*64}
 np.savez_compressed(OUT/"mechanisms.npz",**a);save(OUT/"mechanisms.json",r)
 print(json.dumps({"mechanisms":list(r),"arrays":len(a),"binary_scalar_updates":100,
 "max_kd_fd_error":max(x["finite_difference_max_error"] for x in kd),"separable_max_error":r["separable"]["constructed_full_max_error"]}))
if __name__=="__main__":main()
