from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':160})
def save(fig,path):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,bbox_inches='tight');plt.close(fig);return path
def pgd(C,R,path):
 q=R['B02'];steps=q['steps'];xs=list(range(len(steps)+1))
 fig,ax=plt.subplots(1,2,figsize=(11,4.1),layout='constrained')
 ax[0].plot(xs,[q['source_clean']['loss']]+[s['source_after']['loss'] for s in steps],'-o',color='#026f80')
 ax[0].set(xlabel='PGD step (0 = clean input)',ylabel='True-label BCE',title='Source loss at each projected input')
 for name,label,color in [('source','Source','#b14332'),('target_A','Target A','#026f80'),('target_B','Target B','#6e47a3')]:
  if name=='source':vals=[q['source_clean']['probability_bonafide']]+[s['source_after']['probability_bonafide'] for s in steps]
  else:vals=[q['targets_clean'][name]['probability_bonafide']]+[s['targets_after'][name]['probability_bonafide'] for s in steps]
  ax[1].plot(xs,vals,'-o',label=label,color=color)
 ax[1].axhline(.5,color='#777',ls=':');ax[1].set(xlabel='PGD step',ylabel='P(bonafide)',ylim=(0,1),title='Same perturbed input, different models');ax[1].legend()
 return save(fig,path)
def pretraining(C,R,path):
 q=R['B03'];pre=q['pretraining'];head=q['classifier_training']
 fig,ax=plt.subplots(1,2,figsize=(10,4.1),layout='constrained')
 ax[0].plot(range(len(pre)+1),[pre[0]['weighted_loss']]+[s['weighted_loss_after'] for s in pre],'-o',color='#026f80')
 ax[0].set(xlabel='Parameter update',ylabel='Expected masked L1',title='Update E, D and q')
 ax[1].plot(range(len(head)+1),[head[0]['loss']]+[s['loss_after'] for s in head],'-o',color='#b14332')
 ax[1].set(xlabel='Parameter update',ylabel='Mean binary cross-entropy',title='Freeze E; update classifier w and b')
 return save(fig,path)
def filters(C,R,path):
 q=R['B04'];mats={'Input':q['input']['input'],'Mean':q['output_matrices']['mean'],'Gaussian':q['output_matrices']['gaussian'],'Median':q['output_matrices']['median']}
 fig,axes=plt.subplots(1,4,figsize=(12,3.8),layout='constrained')
 vmax=max(np.asarray(x).max() for x in mats.values());vmin=min(np.asarray(x).min() for x in mats.values())
 for ax,(name,x) in zip(axes,mats.items()):
  x=np.asarray(x);im=ax.imshow(x,vmin=vmin,vmax=vmax,cmap='YlGnBu')
  for i in range(3):
   for j in range(3):ax.text(j,i,f'{x[i,j]:.3g}',ha='center',va='center',color='white' if x[i,j]>(vmax+vmin)/2 else '#14232a',fontsize=11)
  ax.set(title=name,xticks=range(3),yticks=range(3),xlabel='Frequency-bin index')
 axes[0].set_ylabel('Time-frame index');fig.colorbar(im,ax=axes,shrink=.72,label='Toy spectrogram value')
 return save(fig,path)
def lnsr(C,R,path):
 rows=R['B05']['layer_records'];xs=[s['layer'] for s in rows]
 fig,ax=plt.subplots(1,2,figsize=(11,4.1),layout='constrained')
 for k,label,color in [('vector_L2_mean','Flattened L2: pair mean','#026f80'),('spectral_mean','Matrix spectral: pair mean','#b14332'),('pooled_vector_ratio','Pooled L2 ratio','#6e47a3')]:
  ax[0].plot(xs,[s[k] for s in rows],'-o',label=label,color=color)
 ax[0].set(xlabel='Toy layer',ylabel='Noise / signal ratio',title='Three explicitly calculated aggregates');ax[0].legend(fontsize=9)
 for j in range(len(rows[0]['pairs'])):
  ax[1].plot(xs,[s['pairs'][j]['flat_vector_L2_numerator'] for s in rows],'-o',label=f'Pair {j}: difference L2')
 ax[1].set(xlabel='Toy layer',ylabel='Absolute L2 of difference',title='The numerator also changes');ax[1].legend(fontsize=9)
 return save(fig,path)
