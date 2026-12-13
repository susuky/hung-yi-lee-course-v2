from pathlib import Path
import json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
D=ROOT/'training'; C=ROOT/'tables'; F=ROOT/'figures'
C.mkdir(exist_ok=True);F.mkdir(exist_ok=True)
def csvout(name,header,rows):
 with (C/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(header);w.writerows(rows)
data=np.load(D/'data.npz')
diag={k:np.load(D/k/'diagnostics.npz') for k in ['rnn','lstm']}
res={k:json.loads((D/k/'results.json').read_text()) for k in diag}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140,'savefig.dpi':160})
colors={'rnn':'#225ea8','lstm':'#d94801'}
history={}
for kind in diag:
 history[kind]=json.loads((D/kind/'history.json').read_text())
 csvout(kind+'-validation.csv',['step','MSE','RMSE','read_RMSE','closed_RMSE','final_RMSE'],[[r['step']]+[r['validation'][k] for k in ['mse','rmse','read_rmse','closed_rmse','final_rmse']] for r in history[kind]])
 trace=np.load(D/kind/'training_trace.npz')
 csvout(kind+'-updates.csv',['update','batch_loss_before_update','raw_global_gradient_norm'],[[i+1,trace['batch_loss'][i],trace['gradient_norm'][i]] for i in range(len(trace['batch_loss']))])
 u=np.load(D/kind/'first_update.npz')
 rows=[]
 for key in ['W','U','b','v','by']:
  arr=u['before_'+key]
  for ix in np.ndindex(arr.shape):
   rows.append([key+'['+','.join(map(str,ix))+']']+[float(u[p+'_'+key][ix]) for p in ['before','gradient_raw','gradient_clipped','exp_avg','exp_avg_sq','after']])
 csvout(kind+'-first-adam-update.csv',['parameter','before','raw_gradient','clipped_gradient','Adam_m1','Adam_v1','after'],rows)
 for split in ['test','long','delay9','delay36','delay72']:
  x=data[split+'_X'];y=data[split+'_Y'];mem=data[split+'_C'];q=diag[kind]
  rows=[]
  header=['sample','time','value','command','read','ideal_memory','target','prediction','d_final_d_value','d_final_d_command','d_final_d_read']+['h'+str(i) for i in range(16)]
  if kind=='lstm':header+=['c'+str(i) for i in range(16)]+[g+str(i) for g in ['i','f','g','o'] for i in range(16)]
  for b in range(8):
   for t in range(x.shape[1]):
    row=[b,t+1,*x[b,t],mem[b,t],y[b,t],q[split+'_prediction'][b,t],*q[split+'_input_gradient'][b,t],*q[split+'_hidden'][b,t]]
    if kind=='lstm':row.extend([*q[split+'_cell'][b,t],*q[split+'_gates'][b,t].reshape(-1)])
    rows.append(row)
  csvout(kind+'-'+split+'-steps.csv',header,rows)
# All computed examples remain available as scalar paths for spreadsheet inspection.
j=json.loads((ROOT/'results.json').read_text())['examples']
def leaves(q,path=''):
 if isinstance(q,dict):
  for k,v in q.items():yield from leaves(v,path+'.'+k if path else k)
 elif isinstance(q,list):
  for i,v in enumerate(q):yield from leaves(v,path+'['+str(i)+']')
 else:yield path,q
for name,q in j.items():csvout('example-'+name+'.csv',['path','value'],leaves(q))
fig,ax=plt.subplots(figsize=(8,4))
for k,h in history.items():ax.semilogy([r['step'] for r in h],[r['validation']['rmse'] for r in h],label=k.upper(),color=colors[k])
ax.set(xlabel='Parameter updates',ylabel='Validation RMSE (9 steps)',title='Same data and batches; selection by 9-step validation MSE')
ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(F/'training-validation.png');plt.close(fig)
for split in ['test','long','delay72']:
 T=data[split+'_Y'].shape[1];t=np.arange(1,T+1)
 fig,axes=plt.subplots(3,1,figsize=(10,7),sharex=True,gridspec_kw={'height_ratios':[1,1,2]})
 x=data[split+'_X'][0]
 axes[0].plot(t,x[:,0],color='#666',marker='.',label='value');axes[0].step(t,x[:,1],where='mid',label='command',color='#7542a0');axes[0].legend(ncol=2)
 axes[1].plot(t,data[split+'_C'][0],label='ideal memory',color='black');axes[1].step(t,x[:,2],where='mid',label='read flag',color='#238443');axes[1].legend(ncol=2)
 axes[2].plot(t,data[split+'_Y'][0],color='black',lw=2,label='target')
 for k,q in diag.items():axes[2].plot(t,q[split+'_prediction'][0],label=k.upper(),color=colors[k],lw=1.5)
 axes[2].legend(ncol=3);axes[2].set(xlabel='Time step',ylabel='Output')
 for ax in axes:ax.grid(alpha=.2)
 axes[0].set_title(split+' / sample 0 / identical input for both models')
 fig.tight_layout();fig.savefig(F/(split+'-sample0.png'));plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4))
for k in diag:
 ax.plot([2,4,9,18,36,72],[res[k]['best']['splits']['delay'+str(n)]['final_rmse'] for n in [2,4,9,18,36,72]],marker='o',color=colors[k],label=k.upper())
ax.set(xlabel='Sequence length: write at 1, read only at final step',ylabel='Final-step RMSE',title='Both models trained only on random 9-step sequences')
ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(F/'delay-error.png');plt.close(fig)
q=diag['lstm'];unit=int(np.argmax(np.abs(q['delay72_cell'][0,-1])));t=np.arange(1,73)
g=q['delay72_gates'][0,:,:,unit];c=q['delay72_cell'][0,:,unit];prev=np.r_[0,c[:-1]]
fig,axes=plt.subplots(3,1,figsize=(10,7),sharex=True)
for i,name in enumerate(['input','forget','candidate','output']):axes[0].plot(t,g[:,i],label=name)
axes[0].legend(ncol=4);axes[0].set(ylabel='Gate / candidate',title='LSTM delay72 sample 0, cell '+str(unit)+' (largest |c| at final step)')
axes[1].plot(t,g[:,1]*prev,label='f * previous c');axes[1].plot(t,g[:,0]*g[:,2],label='i * candidate');axes[1].plot(t,c,color='black',label='new c');axes[1].legend(ncol=3);axes[1].set_ylabel('Cell update')
axes[2].plot(t,q['delay72_hidden'][0,:,unit],label='h');axes[2].plot(t,q['delay72_prediction'][0],label='model output');axes[2].plot(t,data['delay72_Y'][0],color='black',label='target');axes[2].legend(ncol=3);axes[2].set(xlabel='Time step',ylabel='Hidden / output')
for ax in axes:ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(F/'delay72-cell.png');plt.close(fig)
fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True)
for ax,z,title in [(axes[0],diag['rnn']['delay72_hidden'][0].T,'RNN hidden (16 units)'),(axes[1],q['delay72_hidden'][0].T,'LSTM hidden (16 units)'),(axes[2],q['delay72_cell'][0].T,'LSTM cell (16 units)')]:
 m=np.max(np.abs(z));im=ax.imshow(z,aspect='auto',origin='lower',extent=[.5,72.5,-.5,15.5],cmap='RdBu_r',vmin=-m,vmax=m)
 fig.colorbar(im,ax=ax,pad=.01);ax.set(ylabel='Unit',title=title)
axes[-1].set_xlabel('Time step');fig.tight_layout();fig.savefig(F/'delay72-states.png');plt.close(fig)
fig,ax=plt.subplots(figsize=(9,4))
for k,q in diag.items():
 ax.plot(t,q['delay72_input_gradient'][0,:,0],label=k.upper(),color=colors[k])
ax.set(xlabel='Input time',ylabel='d final output / d input value',title='Delay72 sample 0: desired value sensitivities are [1, 0, ..., 0]')
ax.axhline(0,color='#555',lw=.5);ax.legend();ax.grid(alpha=.2);fig.tight_layout();fig.savefig(F/'delay72-input-gradient.png');plt.close(fig)
rows=[]
for t0 in [0,1,2,8,17,35,53,70,71]:
 rows.append({'time':t0+1,'unit':unit,'i':float(g[t0,0]),'f':float(g[t0,1]),'g':float(g[t0,2]),'o':float(g[t0,3]),'previous_c':float(prev[t0]),'retained':float(g[t0,1]*prev[t0]),'written':float(g[t0,0]*g[t0,2]),'c':float(c[t0]),'h':float(diag['lstm']['delay72_hidden'][0,t0,unit]),'prediction':float(diag['lstm']['delay72_prediction'][0,t0]),'target':float(data['delay72_Y'][0,t0])})
(ROOT/'training/selected-delay72-trace.json').write_text(json.dumps(rows,indent=2)+'\n')
print('Exported',len(list(C.glob('*.csv'))),'CSV files and',len(list(F.glob('*.png'))),'figures')
print(json.dumps(rows,indent=2))
