"""Figures and measured summaries from saved Highway/Grid runs; no training."""
from pathlib import Path
import json,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
ROOT=Path(__file__).resolve().parents[1];O=ROOT/'experiments/output/highway-grid-lstm-2017';F=ROOT/'assets/charts/highway-grid-lstm2017';F.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':13,'axes.labelsize':11,'legend.fontsize':9,'figure.dpi':120,'savefig.dpi':120})
C=['#2864a4','#e18727','#23866d','#a14f83'];namesF=['Plain','Residual','Highway b=0','Highway b=-3'];namesS=['Stacked','Grid parallel','Grid priority','Grid tied']
f=json.loads((O/'function-results.json').read_text())['runs'];s=json.loads((O/'sequence-results.json').read_text())['runs'];m=json.loads((O/'mechanisms.json').read_text());fd=dict(np.load(O/'function-data.npz'));sd=dict(np.load(O/'sequence-data.npz'));made=[]
def arr(r):return dict(np.load(ROOT/r['arrays']))
def save(name,fig):
 fig.tight_layout(pad=1.8);p=F/(name+'.png');fig.savefig(p,facecolor='white');plt.close(fig);made.append(p.relative_to(ROOT).as_posix())
def npar(v):return np.array(v,dtype=float)
def heat(ax,a,title,vmin=None,vmax=None,cmap='coolwarm',numbers=True):
 im=ax.imshow(a,cmap=cmap,vmin=vmin,vmax=vmax,aspect='auto');ax.set_title(title)
 if numbers:
  for i in range(a.shape[0]):
   for j in range(a.shape[1]):ax.text(j,i,f'{a[i,j]:.3f}',ha='center',va='center',fontsize=10,color=('white' if np.dot(im.cmap(im.norm(a[i,j]))[:3],[.2126,.7152,.0722])<.45 else 'black'))
 return im
# 1. Reset affects the candidate path.
q=m['gru_reset_zero'];fig,ax=plt.subplots(figsize=(8,4.8));xx=np.arange(2);a=npar(q['carry_contribution']);b=npar(q['candidate_contribution'])
ax.bar(xx,a,label='carry: z * previous',color=C[0]);ax.bar(xx,b,bottom=a,label='candidate: (1-z) * tanh(bias)',color=C[1])
for i,y in enumerate(q['output']):ax.annotate(f'{y:.6f}',(i,y),xytext=(0,8 if y>0 else -18),textcoords='offset points',ha='center')
ax.axhline(0,color='#777',lw=.8);ax.set_xticks(xx,['coordinate 1','coordinate 2']);ax.set_ylabel('new hidden value');ax.set_ylim(-.68,1.9);ax.set_title('GRU with reset r = 0');ax.legend();save('gru-reset-zero',fig)
# 2. Highway numeric branch mixing.
h=m['highway'];fig,ax=plt.subplots(figsize=(9,5));x=npar(h['x']);hc=npar(h['candidate']);t=npar(h['transform_gate']);xx=np.arange(2);w=.18
for k,(a,lab) in enumerate([(x,'input x'),(hc,'candidate H'),(npar(h['output']),'output y')]):ax.bar(xx+(k-1)*w,a,w,label=lab,color=C[k])
for i in range(2):ax.text(i,.48,f'T={t[i]:.6f}',ha='center')
ax.axhline(0,color='#777',lw=.8);ax.set_xticks(xx,['coordinate 1','coordinate 2']);ax.set_ylim(-.85,.6);ax.set_ylabel('value');ax.legend(ncol=3);ax.set_title('y = (1-T) * x + T * H(x)');save('highway-branches',fig)
# 3. Complete Jacobian, output rows / input columns.
fig,axs=plt.subplots(1,4,figsize=(12,3.8))
for ax,k,lab in zip(axs,['jacobian_carry','jacobian_transform','jacobian_gate','jacobian'],['Carry path','Candidate path','Gate dependence','Total']):
 heat(ax,npar(h[k]),lab,-1,1);ax.set_xticks([0,1],['x1','x2']);ax.set_yticks([0,1],['y1','y2'])
save('highway-jacobian',fig)
# 4. Bias controls the initial carry rate; exact H=0 model.
q=m['carry_decay'];fig,axs=plt.subplots(1,2,figsize=(10,4.8));bs=npar(q['gate_bias']);axs[0].plot(bs,q['initial_transform'],'o-',label='transform T');axs[0].plot(bs,q['initial_carry'],'s-',label='carry 1-T');axs[0].set_xlabel('transform bias');axs[0].set_ylabel('gate');axs[0].legend()
dep=np.arange(1,101)
for b,c in zip([-3,-1,0],C):axs[1].semilogy(dep,(1/(1+np.exp(b)))**dep,label=f'b={b}',color=c)
axs[1].set_xlabel('depth');axs[1].set_ylabel('derivative of the H=0, fixed-gate model');axs[1].legend();save('gate-bias-decay',fig)
# 5. Fixed affine branches admit an exact weighted path expansion.
q=m['affine_paths'];fig,axs=plt.subplots(2,1,figsize=(10,6),sharex=True);labels=[''.join(map(str,p['gates'])) for p in q['paths']]
axs[0].bar(labels,[p['weight'] for p in q['paths']],color=C[0]);axs[0].set_ylabel('path weight')
axs[1].bar(labels,[p['output'] for p in q['paths']],color=C[1]);axs[1].axhline(q['soft_output'],color=C[2],label=f"soft output = {q['soft_output']:.4f}");axs[1].set_ylabel('hard-path output');axs[1].set_xlabel('transform switches, bottom layer first');axs[1].legend()
fig.suptitle('Three affine layers, fixed gates: sum of 8 weighted hard paths');save('affine-paths',fig)
# 6. Each Grid direction retains and writes its own cell.
q=m['grid_block'];fig,axs=plt.subplots(1,2,figsize=(10,4.8))
for ax,direction in zip(axs,['time','depth']):
 a=q['parallel'][direction];ret=npar(a['retained']);write=npar(a['written']);xx=np.arange(2);ax.bar(xx-.24,ret,width=.23,color=C[0],label='f * old cell');ax.bar(xx,write,width=.23,color=C[1],label='i * candidate');ax.bar(xx+.24,npar(a['cell']),width=.23,color=C[2],label='sum: new cell')
 for i,v in enumerate(a['cell']):ax.text(i+.24,v+(.02 if v>=0 else -.04),f'{v:.6f}',ha='center',fontsize=9)
 ax.axhline(0,color='#777',lw=.8);ax.set_xticks(xx,['coordinate 1','coordinate 2']);ax.set_ylim(-.37,.43);ax.set_title(direction+' cell update');ax.legend()
save('grid-direction-updates',fig)
# 7. Identical parameters, different update order.
fig,axs=plt.subplots(1,2,figsize=(11,4.5));labs=['parallel','depth priority','time priority']
for ax,typ in zip(axs,['hidden','cell']):
 a=np.array([[*q[k]['time'][typ],*q[k]['depth'][typ]] for k in ['parallel','depth_priority','time_priority']]);heat(ax,a,typ+' outputs',cmap='YlGnBu');ax.set_yticks(range(3),labs);ax.set_xticks(range(4),['time1','time2','depth1','depth2'])
save('grid-priority',fig)
# 8. The printed gate convention changes numeric values.
q=m['output_gate_conventions'];fig,ax=plt.subplots(figsize=(8,4.5));xx=np.arange(2);ax.bar(xx-.18,q['lecture_o_tanh_cell'],.36,label='lecture: o*tanh(c)',color=C[0]);ax.bar(xx+.18,q['paper_printed_tanh_o_cell'],.36,label='printed: tanh(o*c)',color=C[1]);ax.axhline(0,color='#777',lw=.8);ax.set_xticks(xx,['o=.2, c=1.4','o=.8, c=-.9']);ax.set_ylabel('hidden value');ax.legend();save('grid-cell-conventions',fig)
# 9. A fully computed two-by-two Grid.
q=m['two_by_two_grid'];fig,axs=plt.subplots(2,2,figsize=(10,6.5))
for ax,(direction,typ) in zip(axs.ravel(),[('time','cell'),('depth','cell'),('time','hidden'),('depth','hidden')]):
 a=np.zeros((2,2,2))
 for z in q['records']:a[z['layer'],z['t']]=z[direction][typ]
 im=ax.imshow(np.linalg.norm(a,axis=-1),cmap='Blues',vmin=0,vmax=.5,aspect='auto')
 for l in range(2):
  for ti in range(2):ax.text(ti,l,f'({a[l,ti,0]:.4f},\n{a[l,ti,1]:.4f})',ha='center',va='center',fontsize=10)
 ax.set_title(direction+' '+typ);ax.set_xticks([0,1],['time 0','time 1']);ax.set_yticks([0,1],['depth 0','depth 1'])
fig.suptitle('Depth-priority block, shared weights, separate cell states');save('grid-two-by-two',fig)
# 10. Summing memory paths versus preserving distinct streams.
q=m['memory_merge'];a=npar(q['unit_forget_MD_lattice']);fig,axs=plt.subplots(1,2,figsize=(10,4.8));im=axs[0].imshow(a,norm=LogNorm(vmin=1,vmax=a.max()),origin='lower',cmap='YlOrRd');fig.colorbar(im,ax=axs[0],label='summed cell');axs[0].set_title('m[i,j] = m[i-1,j] + m[i,j-1]');axs[0].set_xlabel('j');axs[0].set_ylabel('i');axs[0].text(10,10,'184756',ha='right',va='top',color='white',fontsize=10)
axs[1].bar(['summed MD','Grid time','Grid depth','Grid third'],[2.7,.9,.9,.9],color=[C[1],C[0],C[0],C[0]]);axs[1].set_ylabel('cell value');axs[1].set_title('Three incoming cells=1, forget=.9, write=0');axs[1].tick_params(axis='x',rotation=20);save('memory-merge',fig)
# 11. The regression target is explicit at every coordinate.
fig,axs=plt.subplots(1,2,figsize=(10,4.7));delta=fd['mesh_y']-fd['mesh_x']
for k,ax in enumerate(axs):
 im=ax.imshow(delta[:,k].reshape(41,41),origin='lower',extent=[-1,1,-1,1],cmap='coolwarm',vmin=-.45,vmax=.45);ax.set_title(f'target output {k+1} minus input {k+1}');ax.set_xlabel('u');ax.set_ylabel('v');fig.colorbar(im,ax=ax)
save('function-target',fig)
def grouped(runs):
 configs=list(dict.fromkeys(r['config'] for r in runs));return [(c,[r for r in runs if r['config']==c]) for c in configs]
def curve(runs,names,title,filename):
 fig,axs=plt.subplots(1,2,figsize=(11,4.5))
 for (cfg,rr),name,color in zip(grouped(runs),names,C):
  steps=[x['step'] for x in rr[0]['checkpoints']]
  for ax,key in zip(axs,['train_mse','val_mse']):
   vals=np.array([[p[key] for p in r['checkpoints']] for r in rr]);ax.plot(steps,vals.mean(0),color=color,label=name);ax.fill_between(steps,vals.min(0),vals.max(0),color=color,alpha=.12);ax.set_yscale('log');ax.set_xlabel('Adam updates');ax.set_ylabel(key.replace('_',' '))
 for ax in axs:ax.legend()
 fig.suptitle(title+'; lines=3-seed mean, bands=min/max');save(filename,fig)
curve(f,namesF,'12-layer function regression','function-curves')
def resultplot(runs,names,title,filename):
 fig,ax=plt.subplots(figsize=(10,5))
 for k,((cfg,rr),name,color) in enumerate(zip(grouped(runs),names,C)):
  vals=[r['metrics']['test_mse'] for r in rr];ax.scatter(np.full(3,k)+[-.10,0,.10],vals,color=color,s=50,zorder=3)
  ax.hlines(np.mean(vals),k-.24,k+.24,color=color,lw=2)
  for off,r,v in zip([-.1,0,.1],rr,vals):ax.annotate(str(r['seed']),(k+off,v),xytext=(0,8),textcoords='offset points',ha='center',fontsize=9)
 ax.set_xticks(range(4),[f'{name}\n{rr[0]["parameter_count"]:,} parameters' for (cfg,rr),name in zip(grouped(runs),names)]);ax.set_yscale('log');ax.set_ylabel('held-out test MSE');ax.set_title(title+'; labels are random seeds');ax.grid(axis='y',alpha=.2);save(filename,fig)
resultplot(f,namesF,'Validation-selected function models','function-results')
# 14. Same color scale for spatial errors, seed19.
fig,axs=plt.subplots(2,2,figsize=(10,8));maps=[]
for cfg,rr in grouped(f):
 r=next(r for r in rr if r['seed']==19);a=arr(r);maps.append(np.linalg.norm(a['mesh_predictions']-fd['mesh_y'],axis=1).reshape(41,41))
mx=max(v.max() for v in maps)
for ax,v,name in zip(axs.ravel(),maps,namesF):
 im=ax.imshow(v,origin='lower',extent=[-1,1,-1,1],vmin=0,vmax=mx,cmap='magma');ax.set_title(name);ax.set_xlabel('u');ax.set_ylabel('v');fig.colorbar(im,ax=ax,label='Euclidean output error')
save('function-error-map',fig)
# 15. Transform gates of one explicitly named trained model.
fr=next(r for r in f if r['config']=='highway-b3' and r['seed']==19);fa=arr(fr);g=fa['val_gates'];pos=fd['val_x'][:,1]>0
fig,axs=plt.subplots(1,2,figsize=(11,4.8));im=heat(axs[0],g.mean(0).T,'mean transform gate; seed19',0,1,'viridis',False);fig.colorbar(im,ax=axs[0],label='mean T');axs[0].set_xlabel('layer index, 0-based');axs[0].set_ylabel('hidden coordinate');axs[1].plot(range(1,13),g[pos].mean((0,2)),'o-',label='v>0');axs[1].plot(range(1,13),g[~pos].mean((0,2)),'s-',label='v<=0');axs[1].set_xlabel('layer');axs[1].set_ylabel('mean transform gate');axs[1].legend();save('function-gates',fig)
# 16. No retraining after replacing one Highway layer by identity.
fig,axs=plt.subplots(1,2,figsize=(11,4.5))
for ax,cfg in zip(axs,['highway-b0','highway-b3']):
 for color,seed in zip(C,[7,19,43]):
  r=next(r for r in f if r['config']==cfg and r['seed']==seed);a=arr(r);ax.plot(range(1,13),a['lesion_val_mse']-r['metrics']['val_mse'],'o-',label=f'seed{seed}',color=color)
 ax.axhline(0,color='#777',lw=.8);ax.set_xlabel('lesioned layer');ax.set_ylabel('validation MSE change');ax.set_title(cfg);ax.legend()
save('function-lesions',fig)
def unpack(v,spec):
 p={};k=0
 for z in spec:n=z['size'];p[z['name'].removeprefix('P.')]=v[k:k+n].reshape(z['shape']);k+=n
 return p
def depthgrad(r,v,x,y):
 p=unpack(v,r['parameter_spec']);a=np.tanh(x@p['in_W']+p['in_b']);states=[a];hs=[];ts=[]
 for l in range(12):
  h=np.tanh(a@p[f'h{l}_W']+p[f'h{l}_b']);t=1/(1+np.exp(-(a@p[f't{l}_W']+p[f't{l}_b']))) if r['config'].startswith('highway') else None
  a=a+t*(h-a) if t is not None else a+h if r['config']=='residual' else h;states.append(a);hs.append(h);ts.append(t)
 pred=a@p['out_W']+p['out_b'];grad=(2*(pred-y)/pred.size)@p['out_W'].T;gs=[None]*13;gs[-1]=grad
 for l in reversed(range(12)):
  h=hs[l];t=ts[l];a=states[l]
  if t is not None:grad=grad*(1-t)+(grad*t*(1-h*h))@p[f'h{l}_W'].T+(grad*(h-a)*t*(1-t))@p[f't{l}_W'].T
  elif r['config']=='residual':grad=grad+(grad*(1-h*h))@p[f'h{l}_W'].T
  else:grad=(grad*(1-h*h))@p[f'h{l}_W'].T
  gs[l]=grad
 return np.array([np.sqrt(np.mean(g*g)) for g in gs])
gradstats={};fig,axs=plt.subplots(1,2,figsize=(11,4.5))
for (cfg,rr),name,color in zip(grouped(f),namesF,C):
 r=next(r for r in rr if r['seed']==19);a=arr(r);gradstats[cfg]={}
 for ax,key,lab in zip(axs,['initial_parameters','selected_parameters'],['initial','selected']):
  gg=depthgrad(r,a[key],fd['val_x'],fd['val_y']);gradstats[cfg][lab]=gg.tolist();ax.semilogy(range(13),gg,'o-',color=color,label=name);ax.set_title(lab+' weights');ax.set_xlabel('hidden state depth');ax.set_ylabel('RMS of mean-MSE gradient')
for ax in axs:ax.legend()
save('function-gradients',fig)
# 18. One sequence, with all four trained seed19 predictions.
q=sd['test_x'][0];target=sd['test_y'][0,0];fig,axs=plt.subplots(1,2,figsize=(11,4.6));axs[0].bar(range(16),q[:,0],color=[C[1] if v else '#aebccb' for v in q[:,1]]);axs[0].set_xticks(range(0,16,2));axs[0].set_xlabel('time, 0-based');axs[0].set_ylabel('input value');axs[0].set_title(f'two orange values sum to {target:.6f}')
preds=[]
for cfg,rr in grouped(s):preds.append(arr(next(r for r in rr if r['seed']==19))['selected_test_predictions'][0,0])
axs[1].barh(namesS,preds,color=C);axs[1].axvline(target,color='#222',ls='--',label='target');axs[1].set_xlabel('predicted sum');axs[1].legend();save('sequence-example',fig)
curve(s,namesS,'Marked-sum sequence length16','sequence-curves');resultplot(s,namesS,'Validation-selected sequence models','sequence-results')
# 21. Preserve poor length extrapolation and the constant baseline.
fig,ax=plt.subplots(figsize=(10,5));lengths=[8,16,32,64];base=float(sd['train_y'].mean());baseline=[float(np.mean((sd[k+'_y']-base)**2)) for k in ['length8','test','length32','length64']]
for (cfg,rr),name,color in zip(grouped(s),namesS,C):
 vals=np.array([[r['metrics'][k] for k in ['length8_mse','test_mse','length32_mse','length64_mse']] for r in rr]);ax.plot(lengths,vals.mean(0),'o-',color=color,label=name);ax.fill_between(lengths,vals.min(0),vals.max(0),color=color,alpha=.1)
ax.plot(lengths,baseline,'k--',label='training-mean constant');ax.set_yscale('log');ax.set_xticks(lengths);ax.set_xlabel('evaluation length (training length=16)');ax.set_ylabel('MSE, 3-seed mean/min/max');ax.legend(ncol=2);save('sequence-length',fig)
# 22. Gradient w.r.t. each continuous input value, fixed binary markers.
fig,axs=plt.subplots(2,2,figsize=(11,7),sharex=True,sharey=True)
for ax,(cfg,rr),name,col in zip(axs.ravel(),grouped(s),namesS,C):
 a=arr(next(r for r in rr if r['seed']==19));v=a['probe_input_gradient'][0,:,0];ax.plot(range(16),v,'o-',color=col,label='model derivative');ax.step(range(16),q[:,1],where='mid',color='#222',ls='--',label='exact sum derivative');ax.set_title(name);ax.set_xlabel('time');ax.set_ylabel('d output / d value');ax.legend()
save('sequence-sensitivity',fig)
# 23. Separate temporal and depth memories, selected model and first test sample.
r=next(r for r in s if r['config']=='grid-depth-priority' and r['seed']==19);sa=arr(r);fig,axs=plt.subplots(2,2,figsize=(11,7))
for ax,key,lab in zip(axs.ravel(),['probe_time_c','probe_depth_c','probe_time_h','probe_depth_h'],['time cell','depth cell','time hidden','depth hidden']):
 a=np.linalg.norm(sa[key][0],axis=-1).T;im=ax.imshow(a,aspect='auto',cmap='viridis',origin='lower');ax.set_title(lab+' vector norm');ax.set_xlabel('time');ax.set_yticks([0,1,2],['depth0','depth1','depth2']);fig.colorbar(im,ax=ax)
save('sequence-states',fig)
# 24. Tying changes parameters while each cell is still computed.
fig,ax=plt.subplots(figsize=(9,4.7));labs=['Stacked LSTM','Grid untied','Grid tied'];vals=[1673,3329,1153];ax.bar(labs,vals,color=C[:3])
for i,v in enumerate(vals):ax.text(i,v+45,f'{v:,}',ha='center')
ax.set_ylim(0,3800);ax.set_ylabel('trainable parameters');ax.set_title('Depth3, width8; Grid has 2 directional LSTM updates per cell');save('parameter-sharing',fig)
def clean(v):
 if isinstance(v,np.ndarray):return v.tolist()
 if isinstance(v,(np.floating,np.integer)):return v.item()
 if isinstance(v,dict):return {k:clean(x) for k,x in v.items()}
 if isinstance(v,(list,tuple)):return [clean(x) for x in v]
 return v
stats={'function':{},'sequence':{},'function_gradient_rms_seed19':gradstats,'constant_sequence_prediction':base,'constant_sequence_mse_by_length':dict(zip(map(str,lengths),baseline)),'exact_sum_baseline_mse':0.0,'source_models':24,'updates':21600,'figures':made}
for family,runs in [('function',f),('sequence',s)]:
 for cfg,rr in grouped(runs):
  vals=np.array([r['metrics']['test_mse'] for r in rr]);z={'test_mse':vals.tolist(),'mean_test_mse':vals.mean(),'sample_sd_test_mse':vals.std(ddof=1),'parameters':rr[0]['parameter_count'],'selected_steps':[r['selected_step'] for r in rr]}
  if family=='sequence':
   z['length_means']={str(L):np.mean([r['metrics'][k] for r in rr]) for L,k in zip(lengths,['length8_mse','test_mse','length32_mse','length64_mse'])}
   r19=next(r for r in rr if r['seed']==19);aa=arr(r19);gg=aa['probe_input_gradient'][:,:,0];mask=sd['test_x'][:16,:,1].astype(bool);z['sensitivity_seed19_16probes']={'marked_mean_abs':np.abs(gg[mask]).mean(),'unmarked_mean_abs':np.abs(gg[~mask]).mean(),'example0_prediction':aa['selected_test_predictions'][0,0],'example0_gradient':gg[0].tolist()}
  stats[family][cfg]=z
stats['gate_profiles_seed19']={'positive_count':int(pos.sum()),'nonpositive_count':int((~pos).sum()),'positive_mean':g[pos].mean((0,2)),'nonpositive_mean':g[~pos].mean((0,2))}
stats['lesions']={r['config']+'-seed'+str(r['seed']):{'baseline_val_mse':r['metrics']['val_mse'],'lesion_val_mse':arr(r)['lesion_val_mse']} for r in f if r['config'].startswith('highway')}
(O/'analysis.json').write_text(json.dumps(clean(stats),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
(ROOT/'sources/notes/20261115-twentythird-special-structure2017-computed-figures.json').write_text(json.dumps({'figures':made,'count':len(made),'analysis':(O/'analysis.json').relative_to(ROOT).as_posix()},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'figures':len(made),'function_means':{k:float(v['mean_test_mse']) for k,v in stats['function'].items()},'sequence_means':{k:float(v['mean_test_mse']) for k,v in stats['sequence'].items()}},ensure_ascii=False))
