from pathlib import Path
import json,math
import numpy as np
out={}
G=np.array([[2*math.sqrt(2),math.sqrt(2)],[2*math.sqrt(2),-math.sqrt(2)],[0,0]])
H=np.array([[1/math.sqrt(2),1/math.sqrt(2)],[1/math.sqrt(2),-1/math.sqrt(2)]])
P=np.array([[3.,1.],[1.,3.],[0.,0.]])
out["biplot"]={"G":G.tolist(),"H":H.tolist(),"P":P.tolist(),"reconstruction":(G@H.T).tolist(),"max_error":float(np.max(np.abs(G@H.T-P)))}
Q=np.array([[3/5,4/5],[-4/5,3/5]])
a=np.array([3.,4.]);A=np.array([[3.,6.],[4.,8.]])
out["givens"]={"Q":Q.tolist(),"Q_T_Q":(Q.T@Q).tolist(),"input_vector":a.tolist(),"output_vector":(Q@a).tolist(),"A":A.tolist(),"QA":(Q@A).tolist(),"singular_values_A":np.linalg.svd(A,compute_uv=False).tolist(),"singular_values_QA":np.linalg.svd(Q@A,compute_uv=False).tolist(),"target_positive_singular_value":5*math.sqrt(5)}
M=np.diag([2.,1.]);K=np.array([[6.,-2.],[-2.,4.]])
W=np.diag([1/math.sqrt(2),1.]);C=W@K@W
values,vectors=np.linalg.eigh(C);Z=W@vectors
out["vibration"]={"M":M.tolist(),"K":K.tolist(),"C":C.tolist(),"eigenvalues_ascending":values.tolist(),"singular_values_descending":np.linalg.svd(C,compute_uv=False).tolist(),"angular_frequencies_ascending":np.sqrt(values).tolist(),"frequencies_hz_ascending":(np.sqrt(values)/(2*math.pi)).tolist(),"mode_residual_max":float(np.max(np.abs(K@Z-(M@Z)*values)))}
out["scope"]="Three authored explanatory examples: biplot reconstruction, one Givens rotation and a stated undamped two-degree-of-freedom model."
dest=Path("experiments/output/20261124-svd-embedded");dest.mkdir(parents=True,exist_ok=True)
(dest/"results.json").write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps(out,ensure_ascii=False))
