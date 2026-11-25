"""2017 Spring RNN: transparent numeric supplements. Run from the extracted project root."""
from pathlib import Path
import itertools,json,math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
FIG=OUT/"figures"
FIG.mkdir(exist_ok=True)
def softmax(x):
 x=np.asarray(x,dtype=np.float64); e=np.exp(x-x.max(axis=-1,keepdims=True));return e/e.sum(axis=-1,keepdims=True)
def sigmoid(x):return 1/(1+np.exp(-np.asarray(x,dtype=np.float64)))
def fd(fun,x,eps=1e-5):
 x=np.array(x,dtype=np.float64);g=np.empty_like(x)
 for i in np.ndindex(x.shape):
  a=x.copy();b=x.copy();a[i]+=eps;b[i]-=eps;g[i]=(fun(a)-fun(b))/(2*eps)
 return g
def pack(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,dict):return {str(k):pack(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [pack(v) for v in x]
 return x
def trigram(s):return sorted(set(s[i:i+3] for i in range(len(s)-2)))
def cosine(a,b):return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)))
def collapse(path):
 ans=[];last=None
 for x in path:
  if x!=last and x!=0:ans.append(x)
  last=x
 return tuple(ans)
def ctc_forward(p,target):
 ext=[0]
 for x in target:ext.extend([x,0])
 a=np.zeros((len(p),len(ext)));a[0,0]=p[0,0]
 if target:a[0,1]=p[0,target[0]]
 for t in range(1,len(p)):
  for s,k in enumerate(ext):
   incoming=a[t-1,s]+(a[t-1,s-1] if s>=1 else 0)
   if s>=2 and k!=0 and k!=ext[s-2]:incoming+=a[t-1,s-2]
   a[t,s]=p[t,k]*incoming
 return float(a[-1,-1]+a[-1,-2]),a,ext
def ctc_enumerate(p,target):
 accepted=[]
 for path in itertools.product(range(p.shape[1]),repeat=len(p)):
  if collapse(path)==tuple(target):accepted.append((path,float(np.prod([p[t,k] for t,k in enumerate(path)]))))
 z=sum(v for _,v in accepted);post=np.zeros_like(p)
 for path,pr in accepted:
  for t,k in enumerate(path):post[t,k]+=pr/z
 return z,post,accepted
def levenshtein(a,b):
 d=np.zeros((len(a)+1,len(b)+1),dtype=int);d[:,0]=np.arange(len(a)+1);d[0]=np.arange(len(b)+1)
 for i in range(1,len(a)+1):
  for j in range(1,len(b)+1):d[i,j]=min(d[i-1,j]+1,d[i,j-1]+1,d[i-1,j-1]+int(a[i-1]!=b[j-1]))
 return int(d[-1,-1])
def merge_repeats(x):return [k for i,k in enumerate(x) if i==0 or k!=x[i-1]]
r={}
r["word_trigrams"]={"alphabet_size":26,"dimension":26**3,"apple":trigram("apple"),"apply":trigram("apply"),"intersection":sorted(set(trigram("apple"))&set(trigram("apply"))),"cosine":2/3,"binary_collision":{"ababa":trigram("ababa"),"babab":trigram("babab")}}
g=np.array([30.,40.]);tau=15.;norm=np.linalg.norm(g);clipped=g*min(1,tau/norm)
r["clipping"]={"gradient":g,"tau":tau,"norm":norm,"norm_clipped":clipped,"norm_after":np.linalg.norm(clipped),"component_clipped":np.clip(g,-tau,tau),"component_norm":np.linalg.norm(np.clip(g,-tau,tau)),"cosine_norm_clip":cosine(g,clipped),"cosine_component_clip":cosine(g,np.clip(g,-tau,tau))}
fig,ax=plt.subplots(figsize=(6.8,4.5))
for v,color,label in [(g,"#c96c32","Original"),(clipped,"#176b87","Norm clipping"),(np.clip(g,-tau,tau),"#8763a8","Coordinate clipping")]:
 ax.annotate("",xy=v,xytext=(0,0),arrowprops=dict(arrowstyle="->",lw=2.5,color=color));ax.scatter(*v,color=color,label=label)
ax.set(xlim=(-2,34),ylim=(-2,44),xlabel="Gradient coordinate 1",ylabel="Gradient coordinate 2");ax.set_aspect("equal");ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(FIG/"clipping.png",dpi=150);plt.close(fig)
alpha=.95;inputs=np.array([1.,0.,0.,1.,0.]);state=0.;scrn=[]
for x in inputs:state=alpha*state+(1-alpha)*x;scrn.append(state)
r["memory_variants"]={"linear_steps":1000,"powers":[{"w":w,"output":w**999,"d_final_d_initial":w**999,"d_final_d_shared_w":999*w**998} for w in [1.,1.01,.99]],"tiny_w":{"w":.01,"log10_output":-1998,"float64_output":float(.01**999)},"irnn_initial_recurrent":[[1,0],[0,1]],"irnn_active_example":{"h_previous":[2.,3.],"input":[0.,0.],"h_next":[2.,3.],"jacobian":[[1.,0.],[0.,1.]]},"irnn_crosses_zero":{"h_previous":[2.,3.],"input":[-4.,0.],"h_next":[0.,3.],"jacobian":[[0.,0.],[0.,1.]]},"clockwork_periods":[1,2,4],"clockwork_active_modules":[[i for i,p in enumerate([1,2,4]) if t%p==0] for t in range(1,9)],"scrn":{"alpha":alpha,"input":inputs,"states":scrn,"d_s5_d_s0":alpha**5}}
O=np.array([1.,0.]);V=np.array([[-1.,0.],[0.,1.],[1.,0.]]);scores=np.array([cosine(O,v) for v in V])
sharp=softmax(scores);smooth=sigmoid(scores);smooth/=smooth.sum();target=np.array([.5,0,.5]);pred=np.array([.6,.1,.3])
r["keyterm_attention"]={"query":O,"input_embeddings":V,"cosines":scores,"softmax_weights":sharp,"sigmoid_normalized_weights":smooth,"softmax_context":sharp@V,"sigmoid_context":smooth@V,"target":target,"prediction":pred,"cross_entropy":-np.dot(target,np.log(pred)),"logit_gradient":pred-target,"finite_difference":fd(lambda z:-np.dot(target,np.log(softmax(z))),np.log(pred))}
fig,ax=plt.subplots(figsize=(7,4));x=np.arange(3);ax.bar(x-.18,sharp,.36,label="exp / sum(exp)",color="#176b87");ax.bar(x+.18,smooth,.36,label="sigmoid / sum(sigmoid)",color="#c96c32");ax.set(xticks=x,xticklabels=["cos = -1","cos = 0","cos = 1"],ylim=(0,.75),ylabel="Attention weight");ax.legend();ax.grid(axis="y",alpha=.25);fig.tight_layout();fig.savefig(FIG/"attention-normalization.png",dpi=150);plt.close(fig)
p=np.array([[.1,.6,.3],[.4,.4,.2],[.5,.2,.3],[.1,.7,.2]],dtype=np.float64);target=(1,1)
z,post,paths=ctc_enumerate(p,target);zf,a,ext=ctc_forward(p,target)
grad=p-post;gfd=fd(lambda logits:-math.log(ctc_forward(softmax(logits),target)[0]),np.log(p))
zab,aab,extab=ctc_forward(p,(1,2))
r["ctc"]={"alphabet":["blank","A","B"],"probabilities":p,"target":["A","A"],"extended_target":["blank","A","blank","A","blank"],"all_path_count":3**4,"accepted_paths":[{"path":["blank" if x==0 else "A" if x==1 else "B" for x in path],"probability":pr} for path,pr in paths],"target_probability_enumeration":z,"target_probability_forward":zf,"forward_table":a,"nll":-math.log(z),"alignment_posterior":post,"logit_gradient":grad,"finite_difference_gradient":gfd,"max_gradient_error":np.max(np.abs(grad-gfd)),"AB_probability":zab,"AB_forward":aab,"collapse_examples":[{"path":["A","A","blank","A"],"result":["A","A"]},{"path":["A","A","A","A"],"result":["A"]},{"path":["A","space","A"],"result":["A","space","A"]}]}
fig,ax=plt.subplots(figsize=(7,3.9));im=ax.imshow(post.T,vmin=0,vmax=1,cmap="Blues");ax.set(xticks=np.arange(4),xticklabels=["1","2","3","4"],yticks=np.arange(3),yticklabels=["blank","A","B"],xlabel="Frame",ylabel="Label")
for i in range(4):
 for j in range(3):ax.text(i,j,f"{post[i,j]:.3f}",ha="center",va="center",color="white" if post[i,j]>.6 else "#172635")
fig.colorbar(im,ax=ax,label="Posterior given target AA");fig.tight_layout();fig.savefig(FIG/"ctc-alignment.png",dpi=150);plt.close(fig)
probs=np.array([.8,.6,.7]);r["eos_scoring"]={"target":["machine","learning","EOS"],"correct_history_inputs":["BOS","machine","learning"],"correct_token_probabilities":probs,"sequence_probability":np.prod(probs),"sequence_nll":-np.log(probs).sum(),"without_eos_prefix_probability":.8*.6,"continuation_inertia_probability":.8*.6*.2*.5,"continuation_tokens":["machine","learning","inertia","EOS"],"continuation_conditional_probabilities":[.8,.6,.2,.5]}
stream=["(S","(NP","NNP",")NP","(VP","VBZ","(NP","DT","NN",")NP",")VP",".",")S"]
stack=[];trace=[];leaves=[]
for tok in stream:
 if tok.startswith("("):stack.append(tok[1:])
 elif tok.startswith(")"):
  if not stack or stack[-1]!=tok[1:]:raise ValueError("Mismatched bracket")
  stack.pop()
 else:leaves.append(tok)
 trace.append({"token":tok,"stack":stack.copy()})
r["tree_sequence"]={"tokens":stream,"stack_trace":trace,"leaves":leaves,"words":["John","has","a","dog","."],"open_at_end":len(stack),"without_final_close_open":["S"],"paper_experiment_pos_replacement":["XX","XX","XX","XX","XX"]}
vals={"white":1.,"blood":2.,"cells":3.,"destroy":4.,"infection":5.}
seq1=["white","blood","cells","destroy","infection"];seq2=["infection","destroy","white","blood","cells"]
def enc(seq):
 h=0.;hs=[]
 for w in seq:h=.5*h+vals[w];hs.append(h)
 return hs
r["sequence_order"]={"word_values":vals,"input1":seq1,"input2":seq2,"bag_sum1":sum(vals[w] for w in seq1),"bag_sum2":sum(vals[w] for w in seq2),"recurrence":"h_t=0.5*h_(t-1)+value(word_t), h_0=0","states1":enc(seq1),"states2":enc(seq2),"purpose":"Self-made linear example of order-sensitive compression, not a trained semantic representation"}
pi=np.array([.6,.4]);trans=np.array([[.8,.2],[.3,.7]]);prior=np.array([.8,.2]);poster=np.array([[.9,.1],[.55,.45],[.45,.55],[.2,.8]])
em=poster/prior;lp=np.log(em);paths_h=[]
for path in itertools.product(range(2),repeat=4):
 score=math.log(pi[path[0]])+sum(lp[t,k] for t,k in enumerate(path))+sum(math.log(trans[path[t-1],path[t]]) for t in range(1,4))
 paths_h.append({"path":list(path),"log_score":score})
best=max(paths_h,key=lambda v:v["log_score"]);delta=np.empty_like(lp);bp=np.zeros_like(lp,dtype=int);delta[0]=np.log(pi)+lp[0]
for t in range(1,4):
 for k in range(2):
  opts=delta[t-1]+np.log(trans[:,k]);bp[t,k]=opts.argmax();delta[t,k]=opts.max()+lp[t,k]
path=[int(delta[-1].argmax())]
for t in range(3,0,-1):path.append(int(bp[t,path[-1]]))
path=path[::-1]
zcrf=sum(math.exp(v["log_score"]) for v in paths_h)
r["hmm_viterbi"]={"states":["A","B"],"initial":pi,"transition":trans,"state_prior":prior,"network_posteriors":poster,"likelihood_proportional_factors":em,"local_argmax_posterior":poster.argmax(axis=1),"all_paths":paths_h,"viterbi_scores":delta,"backpointers":bp,"best_path":path,"best_log_score":best["log_score"],"crf_partition_for_same_scores":zcrf,"best_conditional_probability":math.exp(best["log_score"])/zcrf,"interpretation":"posterior/prior is proportional to p(x_t|state), with a state-independent p(x_t) omitted; exp(score) is a relative sequence weight"}
# Small expanded-state duration example: label A must last >=5 frames before B.
duration_paths=[]
local=np.array([[.9,.1],[.9,.1],[.9,.1],[.9,.1],[.2,.8],[.1,.9],[.1,.9]])
for nA in range(1,8):
 seq=[0]*nA+[1]*(7-nA)
 score=sum(math.log(local[t,k]) for t,k in enumerate(seq))
 duration_paths.append({"A_duration":nA,"path":seq,"log_score":score,"allowed_min5":nA>=5,"allowed_exact5":nA==5})
valid=[x for x in duration_paths if x["allowed_min5"]]
r["duration"]={"frames":7,"local_probabilities":local,"start":"A","only_transition":"A to B; no return","min_duration_A":5,"all_single_boundary_paths":duration_paths,"unconstrained_best":max(duration_paths,key=lambda x:x["log_score"]),"min5_best":max(valid,key=lambda x:x["log_score"]),"expanded_states":["A1","A2","A3","A4","A5","B"],"allowed_edges_min5":[["A1","A2"],["A2","A3"],["A3","A4"],["A4","A5"],["A5","A5"],["A5","B"],["B","B"]],"exact5_remove_edge":["A5","A5"]}
candidates=[{"label":"gold","score":.7,"delta":0.},{"label":"wrong1","score":1.2,"delta":1.},{"label":"wrong2","score":.3,"delta":2.}]
for item in candidates:item["loss_augmented"]=item["score"]+item["delta"]
winner=max(candidates,key=lambda x:x["score"]);aug=max(candidates,key=lambda x:x["loss_augmented"]);hinge=aug["loss_augmented"]-.7
r["structured_hinge"]={"candidates":candidates,"prediction":winner["label"],"prediction_task_loss":winner["delta"],"loss_augmented_winner":aug["label"],"hinge":hinge,"upper_bound_holds":hinge>=winner["delta"],"score_gradients":{v["label"]:float(v["label"]==aug["label"])-float(v["label"]=="gold") for v in candidates},"assumptions":["Exact argmax over the same candidate set","Nonnegative task loss; gold loss zero","Gold included among candidates"]}
truth=["A"]*5+["B"]*5
preds={"boundary_shift":["A"]*4+["B"]*6,"short_flicker":["A","A","B","A","A","B","B","B","B","B"]}
r["phone_edit"]={"truth_frames":truth,"truth_phones":merge_repeats(truth),"examples":{}}
for name,pred in preds.items():
 collapsed=merge_repeats(pred)
 r["phone_edit"]["examples"][name]={"frames":pred,"frame_errors":sum(a!=b for a,b in zip(truth,pred)),"frame_error_rate":sum(a!=b for a,b in zip(truth,pred))/len(truth),"collapsed":collapsed,"phone_edit_distance":levenshtein(merge_repeats(truth),collapsed)}
payload={"title":"2017 Spring RNN numeric supplements","dtype":"float64","groups":pack(r),"figures":[f"assets/labs/rnn-spring2017/figures/{x.name}" for x in sorted(FIG.glob("*.png"))],"existing_lab":"experiments/20261114-rnn-english2016.py","existing_results":"experiments/output/20261114-rnn-english2016/results.json"}
(OUT/"results.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps({"groups":len(r),"ctc_probability":z,"ctc_paths":len(paths),"ctc_max_gradient_error":float(np.max(np.abs(grad-gfd))),"hmm_best":path,"duration_best":r["duration"]["min5_best"]["A_duration"],"results":str(OUT/"results.json")}))
