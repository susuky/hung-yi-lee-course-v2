from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def finish(fig,path):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);fig.tight_layout();fig.savefig(path,dpi=160,bbox_inches='tight');plt.close(fig);return path
def quantization(C,R,path):
 fig,axes=plt.subplots(1,2,figsize=(11,4.3))
 for ax,name,title in zip(axes,['paper_euclidean','code_squared_euclidean'],['Paper: negative L2','Code: negative squared L2']):
  z=np.array(R['T01'][name]['probabilities']);im=ax.imshow(z,vmin=0,vmax=1,cmap='Blues')
  for (i,j),v in np.ndenumerate(z):ax.text(j,i,(f'{v:.1e}'.replace('e-0','e-') if v<0.0001 else f'{v:.4f}'),ha='center',va='center',color='white' if v>.65 else '#152e38',fontsize=10)
  ax.set_xticks(range(3),C['T01']['labels']);ax.set_yticks(range(len(z)));ax.tick_params(labelsize=10);ax.set_xlabel('Codeword',fontsize=12);ax.set_ylabel('Frame',fontsize=12);ax.set_title(title,fontsize=14,pad=10)
 
 return finish(fig,path)
def affine(C,R,path):
 f=R['T04'];fig,axes=plt.subplots(1,3,figsize=(12,3.6))
 for ax,name,title in zip(axes,['centered','adapted','prediction'],['M - beta','gamma * (M - beta)','Acoustic readout']):
  z=np.array(f[name]);im=ax.imshow(z,cmap='coolwarm',vmin=-max(1,abs(z).max()),vmax=max(1,abs(z).max()),aspect='auto')
  for (i,j),v in np.ndenumerate(z):ax.text(j,i,f'{v:.4f}',ha='center',va='center')
  ax.set_xticks(range(z.shape[1]));ax.set_yticks(range(z.shape[0]));ax.set(title=title,xlabel='Coordinate',ylabel='Time')
 return finish(fig,path)
def training(C,R,path):
 fig,axes=plt.subplots(1,2,figsize=(11,4.2))
 for name,branch in R['T05']['training'].items():
  st=branch['steps'];xx=range(len(st)+1);label=f"lambda={branch['lambda']}, "+('ST' if branch['identity_st'] else 'block encoder')
  for ax,kind in zip(axes,['total','reconstruction']):
   vals=[st[0]['losses'][kind]]+[x['after_losses'][kind] for x in st];ax.plot(xx,vals,marker='o',label=label)
 for ax,title in zip(axes,['Total objective','Reconstruction MSE']):ax.set(xlabel='Completed SGD updates',ylabel='Loss',title=title);ax.grid(alpha=.2);ax.legend(fontsize=8)
 return finish(fig,path)
def results(C,R,path):
 rows=R['T06']['published_table'];ids=[x['id'] for x in rows];fig,axes=plt.subplots(2,1,figsize=(10,6.5),sharex=True)
 axes[0].errorbar(range(len(rows)),[x['mos'] for x in rows],yerr=[x['ci95'] for x in rows],fmt='o',capsize=4,color='#006b77');axes[0].set(ylabel='MOS',ylim=(1,5),title='Published Table 1: naturalness and content')
 axes[1].bar(range(len(rows)),[x['cer'] for x in rows],color='#537b9e');axes[1].set(ylabel='CER (%)',xlabel='Experiment ID');axes[1].set_xticks(range(len(ids)),ids)
 for ax in axes:ax.grid(axis='y',alpha=.2)
 return finish(fig,path)
