from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})

def save(fig,out,name):
 out=Path(out);out.mkdir(parents=True,exist_ok=True)
 f=out/(name+'.png');fig.savefig(f,dpi=150,bbox_inches='tight',facecolor='white');plt.close(fig);return f
def make_plots(category,data,out):
 paths=[]
 if category=='representations':
  fig,ax=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
  for net,color in zip(data['R01']['result']['networks'],['#087f8c','#b65c2f']):
   x=[v['layer']for v in net['layers']]
   ax[0].plot(x,[v['output_length']for v in net['layers']],marker='o',label=net['name'],color=color)
   ax[1].plot(x,[1000*v['receptive_field']/data['R01']['input']['sample_rate']for v in net['layers']],marker='o',label=net['name'],color=color)
  ax[0].set(xlabel='Convolution layer',ylabel='Output time positions',yscale='log',title='Valid convolution: output length')
  ax[1].set(xlabel='Convolution layer',ylabel='Receptive field (ms)',title='One output position sees this much audio')
  for a in ax:a.grid(alpha=.2);a.legend()
  paths.append(save(fig,out,'r01-convolution'))
  v=data['R07']['result'];fig,ax=plt.subplots(1,2,figsize=(10.5,4),layout='constrained')
  x=np.arange(len(v['weights']));ax[0].bar(x,v['weights'],color='#087f8c');ax[0].set(xticks=x,xlabel='Frozen layer index',ylabel='Softmax weight',title='Learned layer mixture',ylim=(0,1))
  for i,y in enumerate(v['weights']):ax[0].text(i,y+.025,f'{y:.5f}',ha='center')
  ax[1].bar(x,v['d_layer_logits'],color=['#b65c2f'if z>0 else '#087f8c'for z in v['d_layer_logits']]);ax[1].axhline(0,color='#4d6068',lw=.8);ax[1].set(xticks=x,xlabel='Layer logit index',ylabel='Loss gradient',title='One update changes the mixture')
  paths.append(save(fig,out,'r07-layer-mixture'))
  v=data['R09']['result'];fig,ax=plt.subplots(1,3,figsize=(12,4.2),layout='constrained')
  arrays=[v['probabilities'],v['forward'],v['d_logits']]
  titles=['Frame softmax','CTC forward probability','Gradient: p - posterior']
  labs=[data['R09']['input']['alphabet'],[data['R09']['input']['alphabet'][i]for i in v['extended_labels']],data['R09']['input']['alphabet']]
  for a,z,title,l in zip(ax,arrays,titles,labs):
   z=np.asarray(z);limits={'vmin':-float(np.max(abs(z))),'vmax':float(np.max(abs(z)))}if title.startswith('Gradient')else{};im=a.imshow(z,aspect='auto',cmap='RdBu_r'if title.startswith('Gradient')else'viridis',**limits);a.set(title=title,xlabel='Class / expanded state',ylabel='Time index',yticks=np.arange(len(z)),xticks=np.arange(len(l)),xticklabels=l)
   for i in range(z.shape[0]):
    for j in range(z.shape[1]):a.text(j,i,f'{z[i,j]:.3f}',ha='center',va='center',fontsize=8,color='black',bbox=dict(facecolor='white',alpha=.8,edgecolor='none',pad=.6))
   fig.colorbar(im,ax=a,shrink=.8)
  paths.append(save(fig,out,'r09-ctc'))
 elif category=='generation':
  v=data['G02']['result'];fig,ax=plt.subplots(1,2,figsize=(11,4.1),layout='constrained')
  for q in v['variants']:
   ax[0].plot(range(len(q['bos_probabilities'])),q['bos_probabilities'],marker='o',label=f"T={q['temperature']}")
   ax[1].plot(range(1,len(q['tokens'])+1),q['tokens'],marker='o',label=f"T={q['temperature']}")
  ax[0].set(xlabel='BOS candidate index',ylabel='Probability',title='Temperature changes the first distribution',ylim=(0,1),xticks=range(len(data['G02']['input']['bos_logits'])))
  ax[1].set(xlabel='Sampling step',ylabel='Chosen token index',title='Same uniforms, different state paths',yticks=range(len(data['G02']['input']['bos_logits'])))
  for a in ax:a.grid(alpha=.2);a.legend()
  paths.append(save(fig,out,'g02-temperature'))
  v=data['G03']['result'];fig,ax=plt.subplots(3,1,figsize=(11,7),layout='constrained',sharex=True)
  for a,k,title in zip(ax,['base','changed_pitch','changed_speaker'],['Base: original F0 and harmonics','Change only F0','Change only harmonic coefficients']):
   a.plot(v['time_seconds'],v[k]['waveform'],color='#087f8c'if k=='base'else'#b65c2f',lw=1.2);a.set(title=title,ylabel='Amplitude');a.grid(alpha=.2)
  ax[-1].set_xlabel('Time (seconds)')
  paths.append(save(fig,out,'g03-three-streams'))
  v=data['G07']['result'];z=np.array(data['G07']['input']['features']);fig,ax=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
  colors=['#087f8c','#b65c2f','#774da1']
  for i,pt in enumerate(z):
   seq=np.array([[0,0]]+[s['reconstruction'][i]for s in v['stages']]);ax[0].plot(seq[:,0],seq[:,1],'-o',color=colors[i%3],label=f'Frame {i} reconstruction')
   ax[0].scatter(*pt,marker='x',s=100,color=colors[i%3]);ax[0].annotate(f'Target {i}',pt,xytext=(4,6),textcoords='offset points',fontsize=8)
  ax[0].set(xlabel='Feature dimension 0',ylabel='Feature dimension 1',title='Add one residual code at a time',aspect='equal');ax[0].grid(alpha=.2);ax[0].legend(fontsize=8)
  ys=[s['mean_squared_error']for s in v['stages']];ax[1].plot(range(1,len(ys)+1),ys,'o-',color='#087f8c')
  for i,y in enumerate(ys):ax[1].annotate(f'{y:.6f}',(i+1,y),xytext=(0,8),textcoords='offset points',ha='center')
  ax[1].set(xlabel='Number of codebooks used',ylabel='Mean squared error per coordinate',title='Residual quantization error',xticks=range(1,len(ys)+1));ax[1].margins(y=.2);ax[1].grid(alpha=.2)
  paths.append(save(fig,out,'g07-rvq'))
 elif category=='multitask':
  v=data['U03']['result'];fig,ax=plt.subplots(figsize=(10.5,3.8),layout='constrained')
  for i,q in enumerate(v['windows']):
   ax.barh(i,q['end']-q['start'],left=q['start'],height=.5,color='#087f8c',alpha=.65)
   ax.plot([q['next_start'],q['next_start']],[i-.3,i+.3],color='#b65c2f',lw=2)
   ax.text((q['start']+q['end'])/2,i,f"Read {q['start']:g}–{q['end']:g}s; next {q['next_start']:g}s",ha='center',va='center',fontsize=9)
  ax.set(xlabel='Global audio time (seconds)',ylabel='Decoding window',yticks=range(len(v['windows'])),yticklabels=range(1,len(v['windows'])+1),title='Timestamp-controlled window shifts',xlim=(-1,data['U03']['input']['duration_seconds']+2));ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
  paths.append(save(fig,out,'u03-windows'))
  v=data['U05']['result'];keys=['unpaired_speech_branch','paired_speech_branch','unpaired_text_branch'];labels=['Speech RQ','Paired ASR','Text reconstruction'];fig,ax=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
  vals=[v[k]['weighted_loss']for k in keys]+[v['weighted_matching_loss']];ax[0].bar(range(4),vals,color=['#087f8c','#b65c2f','#774da1','#7c873a']);ax[0].set(xticks=range(4),xticklabels=['RQ','ASR','Text','Matching'],ylabel='Weighted loss',title='Four contributions to the total objective')
  for i,y in enumerate(vals):ax[0].text(i,y+.015,f'{y:.5f}',ha='center',fontsize=9)
  x=np.arange(4)
  for i,(k,l)in enumerate(zip(keys,labels)):ax[1].bar(x+(i-1)*.22,np.array(v[k]['d_shared_encoder']).ravel(),width=.22,label=l)
  ax[1].plot(x,np.array(v['gradients']['shared_encoder']).ravel(),'ko',label='Sum');ax[1].axhline(0,color='#51616a',lw=.8)
  ax[1].set(xticks=x,xticklabels=['Q00','Q01','Q10','Q11'],ylabel='Gradient',title='Shared Q receives three gradient paths');ax[1].legend(fontsize=8)
  paths.append(save(fig,out,'u05-most'))
  v=data['U06']['result'];fig,ax=plt.subplots(2,3,figsize=(11,7),layout='constrained')
  families=[('local_attention_only','Local attention'),('chunk_attention_only','Chunk attention'),('chunk_then_convolution','Chunk + convolution')]
  for j,(k,title)in enumerate(families):
   for i,layer in enumerate([0,len(v[k])-1]):
    z=np.array(v[k][layer]['matrix']);ax[i,j].imshow(z,cmap='Blues',vmin=0,vmax=1,interpolation='nearest')
    ax[i,j].set(title=f'{title}: layer {layer+1}',xlabel='Input position',ylabel='Output position',xticks=range(len(z)),yticks=range(len(z)))
  paths.append(save(fig,out,'u06-reachability'))
 else:raise ValueError(category)
 return [str(x)for x in paths]
