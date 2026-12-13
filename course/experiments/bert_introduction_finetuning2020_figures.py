"""Figures drawn from the fixed saved BERT/SST-2 run."""
from pathlib import Path
import json,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
import bert_introduction_finetuning2020 as lab
COLORS={'frozen':'#527CA4','weighted':'#8B68AA','adapter':'#D28A26','full':'#187F74','random':'#AD4B5D'}
LABEL={'frozen':'Frozen','weighted':'Layer mix','adapter':'Adapter','full':'Full tune','random':'Random'}
plt.rcParams.update({'font.size':11,'axes.titlesize':13,'axes.labelsize':11,'figure.facecolor':'white','axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
def read(name):return json.loads((lab.OUT/(name+'.json')).read_text(encoding='utf-8'))
def save(fig,name):
 lab.FIG.mkdir(parents=True,exist_ok=True)
 fig.savefig(lab.FIG/(name+'.png'),dpi=160,bbox_inches='tight')
 plt.close(fig)
def main():
 tr=read('training');me=read('mechanisms');co=read('contextual-bank');ev=read('evaluation');it=read('interpolation')
 routes={r['mode']:r for r in tr['routes']};modes=list(lab.MODES)
 fig,ax=plt.subplots(1,2,figsize=(12,4.7),layout='constrained')
 y=np.arange(5);p=[routes[m]['trainable_parameters'] for m in modes]
 ax[0].barh(y,p,color=[COLORS[m] for m in modes]);ax[0].set_xscale('log');ax[0].set_yticks(y,[LABEL[m] for m in modes]);ax[0].invert_yaxis();ax[0].set_xlim(100,6e7)
 for j,v in enumerate(p):ax[0].text(v*1.12,j,f'{v:,}',va='center',fontsize=10)
 ax[0].set_title('Parameters updated per task');ax[0].set_xlabel('Trainable parameters (log scale)')
 for j,m in enumerate(modes):
  a=routes[m]['scores'];ax[1].plot([100*a['train']['accuracy'],100*a['heldout']['accuracy']],[j,j],color=COLORS[m],lw=3)
  ax[1].scatter(100*a['train']['accuracy'],j,marker='o',facecolor='white',edgecolor=COLORS[m],s=60,zorder=3)
  ax[1].scatter(100*a['heldout']['accuracy'],j,marker='s',color=COLORS[m],s=50,zorder=3)
  ax[1].text(100*a['heldout']['accuracy']-1,j+.24,f"{a['heldout']['correct']}/872",ha='center',fontsize=10)
 ax[1].set_yticks(y,[LABEL[m] for m in modes]);ax[1].invert_yaxis();ax[1].set_ylim(4.65,-.45);ax[1].set_xlim(60,102);ax[1].set_xlabel('Accuracy (%)');ax[1].set_title(f"Final update {tr['settings']['steps']}: train ○ / heldout ■")
 save(fig,'01-five-routes')
 fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained');cos=np.array(co['cosine_matrices'])
 for ax,k,title in zip(axes,[0,2,3],['Word lookup','Encoder layer 1','Encoder layer 2']):
  a=cos[k];im=ax.imshow(a,vmin=.85,vmax=1,cmap='YlGnBu');ax.set_title(title)
  ax.set_xticks(range(4),['river','grass','loan','rate'],rotation=35,ha='right');ax.set_yticks(range(4),['river','grass','loan','rate'])
  for i in range(4):
   for j in range(4):ax.text(j,i,f'{a[i,j]:.3f}',ha='center',va='center',color='white' if a[i,j]>.935 else '#17232B',fontsize=10)
 fig.colorbar(im,ax=axes,shrink=.75,label='Cosine similarity');save(fig,'02-bank-context')
 fig,ax=plt.subplots(1,2,figsize=(12,4.4),layout='constrained')
 for m in modes:
  hist=routes[m]['history'];steps=[r['step'] for r in hist]
  for a,split in zip(ax,['train','heldout']):a.plot(steps,[r[split]['nll'] for r in hist],'-o',color=COLORS[m],label=LABEL[m],ms=4)
 ax[0].set_title('512 training examples');ax[1].set_title('872 heldout examples')
 for a in ax:a.set_xlabel('Optimizer updates');a.set_ylabel('Mean negative log likelihood');a.grid(alpha=.2)
 ax[0].legend(fontsize=9);save(fig,'03-training-curves')
 fig,axes=plt.subplots(2,3,figsize=(11,7.1),layout='constrained')
 for ax,m in zip(axes.flat,modes):
  cm=np.array(ev['heldout_scores'][m]['confusion']);ax.imshow(cm,vmin=0,vmax=400,cmap='Blues')
  for i in range(2):
   for j in range(2):ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=15,color='white' if cm[i,j]>240 else '#17232B')
  ax.set_xticks([0,1],['negative','positive']);ax.set_yticks([0,1],['negative','positive']);ax.set_xlabel('Prediction');ax.set_ylabel('Reference');ax.set_title(f"{LABEL[m]}: {ev['heldout_scores'][m]['correct']}/872")
 a=axes.flat[-1];a.axis('off');p=ev['full_random_paired_outcomes'];a.text(.03,.92,'Full tune vs random',fontsize=14,weight='bold',va='top')
 for j,(k,t) in enumerate([('both_correct','Both correct'),('only_full_correct','Only full tune correct'),('only_random_correct','Only random correct'),('both_wrong','Both wrong')]):a.text(.03,.73-j*.15,f'{t}: {p[k]}',fontsize=12)
 a.text(.03,.07,f"Net gain: {p['only_full_correct']}-{p['only_random_correct']} = {p['only_full_correct']-p['only_random_correct']}",fontsize=12,weight='bold')
 save(fig,'04-confusions')
 chosen=[('bert.embeddings.word_embeddings.weight','Word embedding'),('bert.encoder.layer.0.attention.self.query.weight','Layer 1 query'),('bert.encoder.layer.0.attention.output.LayerNorm.weight','Layer 1 norm'),('bert.encoder.layer.0.attention.output.adapter_down.weight','Layer 1 adapter down'),('bert.encoder.layer.1.attention.self.query.weight','Layer 2 query'),('head.weight','Classification head'),('layer_logits','Layer mix logits')]
 mat=np.full((len(chosen),5),np.nan);exists=np.zeros_like(mat,dtype=bool);grad=np.zeros_like(mat,dtype=bool)
 for j,r in enumerate(me['gradient_routes']):
  d={p['name']:p for p in r['parameters']}
  for i,(k,_) in enumerate(chosen):
   if k in d:
    exists[i,j]=True;grad[i,j]=d[k]['has_gradient']
    if grad[i,j]:mat[i,j]=np.log10(max(d[k]['gradient_norm'],1e-12))
 fig,ax=plt.subplots(figsize=(10,5.6),layout='constrained');cmap=plt.colormaps['viridis'].copy();cmap.set_bad('#ECEEF1')
 im=ax.imshow(mat,cmap=cmap,vmin=-8,vmax=1,aspect='auto')
 for i in range(len(chosen)):
  for j in range(5):
   if not exists[i,j]:s='absent';c='#656B72'
   elif not grad[i,j]:s='frozen';c='#34404C'
   else:s=f'{10**mat[i,j]:.2e}';c='white' if mat[i,j]<-3 else '#101720'
   ax.text(j,i,s,ha='center',va='center',fontsize=9,color=c)
 ax.set_xticks(range(5),[LABEL[m] for m in modes]);ax.set_yticks(range(len(chosen)),[x[1] for x in chosen]);ax.set_title('Initial gradient norms: same first 8 training examples')
 fig.colorbar(im,ax=ax,label='log10 gradient norm',shrink=.8);save(fig,'05-gradient-routes')
 qa=me['span_decoding'];j=np.array(qa['joint']);fig,ax=plt.subplots(1,2,figsize=(10.5,4.3),layout='constrained')
 x=np.arange(3);ax[0].bar(x-.18,qa['start'],.36,label='Start',color='#187F74');ax[0].bar(x+.18,qa['end'],.36,label='End',color='#D28A26')
 ax[0].set_xticks(x,['token 1','token 2','token 3']);ax[0].set_ylim(0,.7);ax[0].set_ylabel('Probability');ax[0].legend();ax[0].set_title('Independent maxima: start 3, end 1')
 a=ax[1];a.imshow(j,cmap='YlGnBu',vmin=0,vmax=.35)
 for i in range(3):
  for k in range(3):
   if k<i:a.add_patch(Rectangle((k-.5,i-.5),1,1,facecolor='#D5D9DE',edgecolor='white',hatch='///',alpha=.85))
   a.text(k,i,f'{j[i,k]:.4f}',ha='center',va='center',fontsize=11,color='#17232B')
 a.add_patch(Rectangle((.5,.5),1,1,fill=False,edgecolor='#C24E33',linewidth=3))
 a.set_xticks(x,['1','2','3']);a.set_yticks(x,['1','2','3']);a.set_xlabel('End position');a.set_ylabel('Start position');a.set_title('Best valid span: (2, 2), product 0.0875')
 save(fig,'06-valid-span')
 mk=me['prefix_mask'];fig,ax=plt.subplots(1,2,figsize=(11.2,4.8),layout='constrained')
 ax[0].imshow(mk['allowed'],cmap=ListedColormap(['#E1E4E8','#187F74']),vmin=0,vmax=1)
 names=mk['tokens'];ax[0].set_xticks(range(6),names,rotation=40,ha='right');ax[0].set_yticks(range(6),names);ax[0].set_xlabel('Key: information read');ax[0].set_ylabel('Query');ax[0].set_title('Allowed attention: green = 1')
 for i in range(6):
  for j in range(6):ax[0].text(j,i,str(mk['allowed'][i][j]),ha='center',va='center',color='white' if mk['allowed'][i][j] else '#48515B')
 x=np.arange(6);ax[1].bar(x-.18,mk['full_attention'][3],.36,label='Full bidirectional',color='#AD4B5D');ax[1].bar(x+.18,mk['prefix_attention'][3],.36,label='Prefix mask',color='#187F74')
 ax[1].set_xticks(x,names,rotation=40,ha='right');ax[1].set_ylabel('Attention probability from [SEP]');ax[1].set_ylim(0,.34);ax[1].set_title('Future-target mass: 0.3672 → 0');ax[1].legend(fontsize=9)
 save(fig,'07-prefix-mask')
 fig,ax=plt.subplots(1,2,figsize=(10.8,4.4),layout='constrained')
 w=routes['weighted']['layer_weights'];ax[0].bar(['Layer 1','Layer 2'],w,color=['#8B68AA','#527CA4']);ax[0].set_ylim(0,1);ax[0].set_ylabel('Softmax mixture weight');ax[0].set_title('Learned softmax layer weights')
 for i,v in enumerate(w):ax[0].text(i,v+.035,f'{v:.4f}',ha='center')
 ms=['frozen','weighted','adapter','full'];vals=[me['memory'][m]['float32_mib'] for m in ms]
 ax[1].barh(range(4),vals,color=[COLORS[m] for m in ms]);ax[1].set_yticks(range(4),[LABEL[m] for m in ms]);ax[1].invert_yaxis();ax[1].set_xlim(0,200);ax[1].set_xlabel('Stored float32 parameter values (MiB)');ax[1].set_title('Parameter storage for 10 tasks')
 for i,v in enumerate(vals):ax[1].text(v+2,i,f'{v:.2f}',va='center')
 save(fig,'08-layer-mix-storage')
 fig,ax=plt.subplots(1,2,figsize=(11.8,4.5),layout='constrained')
 for a,m in zip(ax,['full','random']):
  rows=[r for r in it['rows'] if r['mode']==m]
  for split,color,label in [('train_64','#187F74','Training 64'),('heldout_128','#AD4B5D','Heldout 128')]:
   a.plot([r['alpha'] for r in rows],[r['scores'][split]['nll'] for r in rows],'-o',color=color,label=label)
  a.axvline(0,color='#90959B',ls=':',lw=1);a.axvline(1,color='#90959B',ls=':',lw=1)
  a.set_title(LABEL[m]+': final head held fixed');a.set_xlabel('alpha along its own encoder update');a.set_ylabel('Mean negative log likelihood');a.grid(alpha=.2);a.legend(fontsize=9)
 save(fig,'09-encoder-interpolation')
 print('Created 9 figures from saved results.')
if __name__=='__main__':main()
