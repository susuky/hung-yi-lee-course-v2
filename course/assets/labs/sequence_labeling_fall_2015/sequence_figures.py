"""Figures generated from the actual run, with no hard-coded result values."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
COLORS={'HMM':'#64748b','CRF':'#146c94','Perceptron':'#cf6a20','SSVM':'#7451a8'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':160})

def heatmap(ax,array,columns,rows,title,fmt='.3f',cmap='Blues'):
 values=np.asarray(array,dtype=float);im=ax.imshow(values,aspect='auto',cmap=cmap)
 ax.set_xticks(range(len(columns)),columns);ax.set_yticks(range(len(rows)),rows);ax.set_title(title,pad=12)
 lo,hi=values.min(),values.max()
 for i in range(values.shape[0]):
  for j in range(values.shape[1]):
   rgb=im.cmap(im.norm(values[i,j]))[:3]
   def luminance(channels):
    linear=[c/12.92 if c<=.04045 else ((c+.055)/1.055)**2.4 for c in channels]
    return sum(v*w for v,w in zip(linear,[.2126,.7152,.0722]))
   bg=luminance(rgb);dark=luminance([23/255,43/255,77/255])
   color='white' if 1.05/(bg+.05)>(bg+.05)/(dark+.05) else '#172b4d'
   ax.text(j,i,format(values[i,j],fmt),ha='center',va='center',color=color,fontsize=9)
 return im

def make_figures(results,folder):
 folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);files=[]
 def save(fig,name):
  fig.tight_layout(pad=1.6);fig.savefig(folder/(name+'.png'),facecolor='white');plt.close(fig);files.append('figures/'+name+'.png')
 mini=results['mini']['initial'];dp=mini['dynamic_programming'];paths=mini['paths'];labels=[''.join(r['path']) for r in paths]
 fig,axes=plt.subplots(2,1,figsize=(max(9,len(paths)*.4),7))
 scores=[r['score'] for r in paths];probs=[r['posterior'] for r in paths]
 gold=''.join(mini['gold']);barcolors=['#cf6a20' if label==gold else '#146c94' for label in labels]
 axes[0].bar(labels,scores,color=barcolors);axes[0].set_ylabel('Sequence score');axes[0].set_title('All paths of the editable small chain')
 axes[1].bar(labels,probs,color=barcolors);axes[1].set_ylabel('P(path | input)');axes[1].set_xlabel('Gold path is orange')
 for ax in axes:ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
 save(fig,'01-small-chain-paths')
 fig,axes=plt.subplots(1,3,figsize=(13,4.5));rows=['t='+str(i+1) for i in range(len(dp['unary']))]
 heatmap(axes[0],dp['delta'],dp['tags'],rows,'Viterbi prefix scores')
 heatmap(axes[1],dp['log_alpha'],dp['tags'],rows,'Forward: log alpha')
 heatmap(axes[2],dp['log_beta_excludes_current'],dp['tags'],rows,'Backward: log beta')
 save(fig,'02-max-and-sum-dynamic-programs')
 fig,ax=plt.subplots(figsize=(12,5.5));x=np.arange(len(mini['weights']));width=.19
 ax.bar(x-1.5*width,mini['weights'],width,label='Before',color='#64748b')
 for shift,(method,update) in enumerate(results['mini']['updates'].items()):
  ax.bar(x+(shift-.5)*width,update['weights_after'],width,label=method,color=COLORS[method])
 ax.set_xticks(x,mini['feature_names'],rotation=45,ha='right');ax.axhline(0,color='#334155',lw=.7)
 ax.set_ylabel('Parameter value');ax.set_title('One update from exactly the same parameters');ax.legend(ncol=4)
 save(fig,'03-one-step-parameter-updates')
 models=results['training']['models'];fig,axes=plt.subplots(1,2,figsize=(12,4.7))
 for method,model in models.items():
  history=model['history'];xs=[row['epoch'] for row in history]
  nll=[row['train']['mean_NLL'] for row in history];error=[row['validation']['mean_NLL'] for row in history]
  if method=='HMM':
   axes[0].axhline(nll[0],ls='--',color=COLORS[method],label='HMM')
   axes[1].axhline(error[0],ls='--',color=COLORS[method],label='HMM')
  else:
   axes[0].plot(xs,nll,label=method,color=COLORS[method]);axes[1].plot(xs,error,label=method,color=COLORS[method])
 axes[0].set_title('Train: normalized-score NLL');axes[0].set_ylabel('Mean NLL per sentence')
 axes[1].set_title('Validation: normalized-score NLL');axes[1].set_ylabel('Mean NLL per sentence')
 for ax in axes:ax.set_xlabel('Full-batch updates');ax.grid(alpha=.2);ax.legend()
 save(fig,'04-shared-corpus-learning-curves')
 fig,axes=plt.subplots(2,2,figsize=(10.5,8))
 for ax,(method,model) in zip(axes.flat,models.items()):
  r=model['focus'];d=r['dynamic_programming'];pred=' '.join(d['MAP'])
  heatmap(ax,d['node_marginals'],d['tags'],[str(t+1)+':'+word for t,word in enumerate(r['observations'])],method+' | MAP: '+pred)
  ax.set_xlabel('Tag')
 fig.suptitle('Same focus sentence: marginal probabilities',fontsize=14,y=.985)
 save(fig,'05-focus-sentence-marginals')
 ctc=results['ctc'];fig,ax=plt.subplots(figsize=(max(9,len(ctc['labels'])*.65),4.8))
 labels=[''.join(row['label']) or 'empty' for row in ctc['labels']];values=[row['probability'] for row in ctc['labels']]
 best=''.join(ctc['best_label']) or 'empty';colors=['#cf6a20' if label==best else '#146c94' for label in labels]
 ax.bar(labels,values,color=colors);ax.set_ylabel('Sum of all alignment-path probabilities')
 collapsed=''.join(ctc['best_path']['label']) or 'empty'
 ax.set_title('CTC best label: '+best+' | best single path collapses to: '+collapsed);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
 ax.tick_params(axis='x',rotation=45 if len(labels)>12 else 0)
 save(fig,'06-ctc-label-probabilities')
 neural=results['neural'];fig,axes=plt.subplots(1,3,figsize=(13,4.5))
 heatmap(axes[0],neural['NLL_gradient_unary'],dp['tags'],rows,'Gradient at unary scores',cmap='coolwarm')
 heatmap(axes[1],neural['NLL_gradient_W'],results['inputs']['mini']['vocabulary'],dp['tags'],'Gradient of shared W',cmap='coolwarm')
 heatmap(axes[2],neural['NLL_gradient_hidden'],results['inputs']['mini']['vocabulary'],rows,'Gradient at hidden vectors',cmap='coolwarm')
 save(fig,'07-neural-gradient-flow')
 return files
