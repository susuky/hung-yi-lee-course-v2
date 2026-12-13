"""Small exact calculations for Highway / Grid LSTM 2017."""
from pathlib import Path
import json,itertools,math
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/output/highway-grid-lstm-2017';OUT.mkdir(parents=True,exist_ok=True)
sg=lambda x:1/(1+np.exp(-x))
def jsonable(v):
 if isinstance(v,np.ndarray):return v.tolist()
 if isinstance(v,(np.floating,np.integer)):return v.item()
 if isinstance(v,dict):return {k:jsonable(x) for k,x in v.items()}
 if isinstance(v,(tuple,list)):return [jsonable(x) for x in v]
 return v
r={}
x=np.array([.4,-.7]);WH=np.array([[.8,-.4],[.3,.5]]);bH=np.array([.1,-.2]);WT=np.array([[-.6,.2],[.4,-.3]]);bT=np.array([-1.,.3])
def highway(v):
 h=np.tanh(v@WH+bH);t=sg(v@WT+bT);return v+t*(h-v)
h=np.tanh(x@WH+bH);t=sg(x@WT+bT);y=highway(x)
Jcarry=np.diag(1-t);Jtransform=np.diag(t*(1-h*h))@WH.T;Jgate=np.diag((h-x)*t*(1-t))@WT.T;J=Jcarry+Jtransform+Jgate
eps=1e-6;fd=np.column_stack([(highway(x+eps*np.eye(2)[k])-highway(x-eps*np.eye(2)[k]))/(2*eps) for k in range(2)])
r['highway']={'x':x,'WH':WH,'bH':bH,'WT':WT,'bT':bT,'candidate':h,'transform_gate':t,'carry_gate':1-t,'output':y,'jacobian_carry':Jcarry,'jacobian_transform':Jtransform,'jacobian_gate':Jgate,'jacobian':J,'finite_difference':fd,'max_fd_error':float(np.max(abs(J-fd))),'residual_output':x+h,'half_gate_output':.5*(x+h)}
prev=np.array([2.,-1.]);z=np.array([.8,.3]);bias=np.array([.1,-.2]);cand=np.tanh(bias)
r['gru_reset_zero']={'previous':prev,'carry_gate':z,'candidate_bias':bias,'candidate_when_reset_zero':cand,'carry_contribution':z*prev,'candidate_contribution':(1-z)*cand,'output':z*prev+(1-z)*cand}
w=.7;L=3;x0=2.;r['tied_gradient']={'x':x0,'weight':w,'depth':L,'output':x0*w**L,'untied_each_gradient':x0*w**(L-1),'shared_gradient':L*x0*w**(L-1)}
slopes=np.array([2.,.5,-1.]);biases=np.array([.1,.2,.3]);ts=np.array([.2,.6,.8]);paths=[]
for bits in itertools.product([0,1],repeat=3):
 a=.4;weight=1
 for k,b in enumerate(bits):
  if b:a=slopes[k]*a+biases[k];weight*=ts[k]
  else:weight*=1-ts[k]
 paths.append({'gates':list(bits),'transforms':sum(bits),'output':a,'weight':weight})
a=.4
for s,b,t0 in zip(slopes,biases,ts):a=a+t0*(s*a+b-a)
r['affine_paths']={'input':.4,'slopes':slopes,'biases':biases,'fixed_transform_gates':ts,'paths':paths,'soft_output':a,'weighted_hard_output':sum(p['weight']*p['output'] for p in paths),'weight_sum':sum(p['weight'] for p in paths),'scope':'Fixed gates and affine transforms; distributivity gives this exact path expansion.'}
bs=np.array([-5.,-3.,-1.,0.,1.,3.]);dep=np.array([1,5,20,50,100])
r['carry_decay']={'gate_bias':bs,'initial_transform':sg(bs),'initial_carry':1-sg(bs),'depths':dep,'direct_path_factor':(1-sg(bs))[:,None]**dep[None,:],'scope':'Exact for H=0 and constant gates; illustrates the isolated carry path.'}
rng=np.random.default_rng(7317);Wt=rng.normal(0,.35,(4,8));Wd=rng.normal(0,.35,(4,8))
bt=np.array([.1,-.2,.7,.9,.2,-.1,.05,-.15]);bd=np.array([-.1,.3,.8,.6,-.2,.1,.1,.2])
ht=np.array([.2,-.1]);ct=np.array([.4,-.3]);hd=np.array([-.4,.3]);cd=np.array([.5,.2])
def cell(q,c,W,b):
 zi,zf,zo,zg=np.split(q@W+b,4);i,f,o,g=sg(zi),sg(zf),sg(zo),np.tanh(zg);cn=f*c+i*g;hn=o*np.tanh(cn)
 return {'q':q,'old_cell':c,'i':i,'f':f,'o':o,'g':g,'retained':f*c,'written':i*g,'cell':cn,'hidden':hn}
q=np.r_[ht,hd];tp=cell(q,ct,Wt,bt);dp=cell(q,cd,Wd,bd);dd=cell(np.r_[tp['hidden'],hd],cd,Wd,bd);tt=cell(np.r_[ht,dp['hidden']],ct,Wt,bt)
r['grid_block']={'time_hidden':ht,'time_cell':ct,'depth_hidden':hd,'depth_cell':cd,'time_W':Wt,'time_b':bt,'depth_W':Wd,'depth_b':bd,'parallel':{'time':tp,'depth':dp},'depth_priority':{'time':tp,'depth':dd},'time_priority':{'time':tt,'depth':dp},'priority_meaning':'Prioritized direction updated last, using the other direction newly computed hidden output.'}
hs=[np.zeros(2),np.zeros(2)];cs=[np.zeros(2),np.zeros(2)];grid=[]
inputs_h=np.array([[.2,-.4],[.6,.1]]);inputs_c=np.array([[.1,.3],[-.2,.2]])
for ti in range(2):
 bh=inputs_h[ti];ac=inputs_c[ti]
 for li in range(2):
  before_h=hs[li].copy();before_c=cs[li].copy();incoming_h=bh.copy();incoming_c=ac.copy()
  tres=cell(np.r_[before_h,bh],before_c,Wt,bt);dres=cell(np.r_[tres['hidden'],bh],ac,Wd,bd)
  hs[li],cs[li]=tres['hidden'],tres['cell'];bh,ac=dres['hidden'],dres['cell']
  grid.append({'t':ti,'layer':li,'incoming_time_hidden':before_h,'incoming_time_cell':before_c,'incoming_depth_hidden':incoming_h,'incoming_depth_cell':incoming_c,'time':tres,'depth':dres})
r['two_by_two_grid']={'input_hidden':inputs_h,'input_cell':inputs_c,'records':grid,'final_time_hidden':hs,'final_time_cell':cs,'top_output_hidden':bh,'top_output_cell':ac,'sharing':'Same temporal/directional matrices at both depths and both time steps; state remains separate at each position.'}
o=np.array([.2,.8]);c=np.array([1.4,-.9]);r['output_gate_conventions']={'o':o,'cell':c,'lecture_o_tanh_cell':o*np.tanh(c),'paper_printed_tanh_o_cell':np.tanh(o*c)}
merged=np.zeros((11,11));merged[0,:]=1;merged[:,0]=1
for i in range(1,11):
 for j in range(1,11):merged[i,j]=merged[i-1,j]+merged[i,j-1]
r['memory_merge']={'incoming_cells':[1,1,1],'forget_gates':[.9,.9,.9],'summed_MD_memory':2.7,'separate_Grid_memories':[.9,.9,.9],'unit_forget_MD_lattice':merged,'cell_10_10':merged[10,10],'binomial_20_choose10':math.comb(20,10),'scope':'Fixed unit forget and zero write in the 2D summing recurrence; separate directional Grid cell streams do not perform this sum.'}
r['parameter_counts']={'function':{'width':12,'depth':12,'plain':12*(12*12+12)+5*12+2,'residual':12*(12*12+12)+5*12+2,'highway':24*(12*12+12)+5*12+2},'sequence':{'width':8,'depth':3,'stacked':3*(8*8*8+4*8)+5*8+1,'grid_untied':3*(16*8*8+8*8)+8*8+1,'grid_tied':16*8*8+8*8+8*8+1}}
p=OUT/'mechanisms.json';p.write_text(json.dumps(jsonable(r),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
np.savez_compressed(OUT/'mechanisms.npz',highway_J=J,highway_J_fd=fd,highway_J_carry=Jcarry,highway_J_transform=Jtransform,highway_J_gate=Jgate,grid_Wt=Wt,grid_Wd=Wd,grid_bt=bt,grid_bd=bd,MD_lattice=merged)
print(json.dumps({'path':str(p),'highway':jsonable(r['highway']),'gru':jsonable(r['gru_reset_zero']),'counts':r['parameter_counts'],'grid_parallel_time':tp['hidden'].tolist(),'grid_parallel_depth':dp['hidden'].tolist(),'grid_priority_depth':dd['hidden'].tolist()},ensure_ascii=False))
