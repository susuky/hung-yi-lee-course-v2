"""Figures from completed saved models and analysis; no training."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from PIL import Image
from seq2seq_hw8_2020 import ROOT, OUT, ROUTES

FIG=ROOT/'assets/figures/seq2seq-hw8-2020'
COLORS=['#2463a5','#d07925','#2c8b68','#aa4b73','#7657a4','#5e6a70']
LABELS=['Fixed + TF','Attention + TF','Attention + self','Linear','Exponential','Inverse sigmoid']
SEEDS=[17,29,43]
STYLES=['-','--',':','-.',(0,(5,2,1,2)),(0,(1,1))]
plt.rcParams.update({'font.family':['Microsoft JhengHei','DejaVu Sans'],'font.size':10,
 'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140,
 'axes.titleweight':'bold','savefig.facecolor':'white'})
manifest=[]

def save(fig,name):
 p=FIG/(name+'.png');fig.savefig(p,dpi=140,bbox_inches='tight');plt.close(fig)
 with Image.open(p)as im:w,h=im.size
 manifest.append({'path':p.relative_to(ROOT).as_posix(),'width':w,'height':h,'kind':'computed'})

def main():
 d=json.loads((OUT/'analysis/results.json').read_text(encoding='utf-8'))
 z=np.load(OUT/'analysis/analysis-arrays.npz')
 fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
 for i,route in enumerate(ROUTES):
  a=d['routes'][route]['testing']['bleu1']
  ax.barh(i,a['mean'],xerr=a['sample_sd'],color=COLORS[i],alpha=.75,capsize=4)
  for j,value in enumerate(a['values']):ax.scatter(value,i+(j-1)*.12,c='black',s=18,zorder=3,marker=['o','s','^'][j])
  ax.text(a['mean']+a['sample_sd']+.006,i,f"{a['mean']:.4f}",va='center')
 ax.set(yticks=range(6),yticklabels=LABELS,xlabel='Mean sentence BLEU-1 (0–1)',title='Selected by dev, evaluated on all 2,636 test sentences')
 ax.invert_yaxis();ax.set_xlim(0,max(d['routes'][r]['testing']['bleu1']['mean'] for r in ROUTES)+.06)
 ax.grid(axis='x',alpha=.2);save(fig,'15-route-results')

 fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
 for j,seed in enumerate(SEEDS):
  values=[d['routes'][r]['testing']['bleu1']['values'][j]for r in ROUTES[1:3]]
  axs[0].plot([0,1],values,marker=['o','s','^'][j],label=f'seed {seed}',color=COLORS[j])
 axs[0].set(xticks=[0,1],xticklabels=['Teacher p=1','Self p=0'],ylabel='Test mean sentence BLEU-1',title='Paired architectures and initial weights');axs[0].legend()
 x=np.arange(2)
 for i,key in enumerate(['tf_sentence_ce','free_sentence_ce']):
  values=[d['routes'][r]['testing'][key]['mean']for r in ROUTES[1:3]]
  sd=[d['routes'][r]['testing'][key]['sample_sd']for r in ROUTES[1:3]]
  bars=axs[1].bar(x+(i-.5)*.34,values,.34,yerr=sd,capsize=3,color=COLORS[i],label=['Reference history','Own history'][i])
  axs[1].bar_label(bars,fmt='%.3f',padding=5)
 axs[1].set(xticks=x,xticklabels=['Teacher p=1','Self p=0'],ylabel='Mean CE per sentence',title='Same targets, two histories')
 axs[1].set_ylim(0,6.4);axs[1].legend(loc='upper right')
 for ax in axs:ax.grid(axis='y',alpha=.2)
 save(fig,'16-teacher-self-paired')

 fig,ax=plt.subplots(figsize=(10,4.5),layout='constrained')
 groups=d['length_groups']['testing'];x=np.arange(len(groups))
 for j,route in enumerate(ROUTES[:2]):
  y=[g['routes'][route]['mean']for g in groups];sd=[g['routes'][route]['sample_sd']for g in groups]
  ax.errorbar(x+(j-.5)*.04,y,yerr=sd,label=LABELS[j],color=COLORS[j],marker=['o','s'][j],capsize=4,lw=2)
 ax.set(xticks=x,xticklabels=[g['label']+'\nn='+str(g['count'])for g in groups],
        xlabel='Source tokens, excluding BOS/EOS',ylabel='Test mean sentence BLEU-1',
        title='Fixed context and attention across source lengths')
 ax.legend();ax.grid(alpha=.2);save(fig,'17-source-length-results')

 fig,axs=plt.subplots(1,3,figsize=(15,4.8),layout='constrained')
 for i,route in enumerate(ROUTES):
  a=z['history__'+route]
  for j,ax in enumerate(axs):
   for seed_a in a:ax.plot(range(9),seed_a[:,j],color=COLORS[i],alpha=.16,lw=.9)
   ax.plot(range(9),a[:,:,j].mean(0),color=COLORS[i],ls=STYLES[i],lw=2,label=LABELS[i])
 for ax,title,ylabel in zip(axs,['Validation BLEU-1','Reference-history CE','Own-history CE'],
                            ['Mean sentence BLEU-1','Nats / target, then sentence mean','Nats / target, then sentence mean']):
  ax.set(title=title,xlabel='Epoch',ylabel=ylabel);ax.set_xticks(range(9));ax.grid(alpha=.2)
 handles,labels=axs[0].get_legend_handles_labels()
 fig.legend(handles,labels,loc='outside upper center',ncols=3,fontsize=9)
 save(fig,'18-dev-training-curves')

 fig,ax=plt.subplots(figsize=(10,4.5),layout='constrained')
 for i,route in enumerate(ROUTES[3:]):
  rows=d['training_exposure'][route]
  ax.bar(i-.15,rows[0]['mean_scheduled_probability'],.26,color='#a6a6a6',label='Mean schedule probability'if i==0 else None)
  mean=np.mean([r['actual_teacher_fraction']for r in rows])
  ax.bar(i+.15,mean,.26,color=COLORS[i+3],label='Token-weighted actual use'if i==0 else None)
  for j,row in enumerate(rows):ax.scatter(i+.15+(j-1)*.045,row['actual_teacher_fraction'],c='black',s=18,marker=['o','s','^'][j])
  ax.text(i-.15,rows[0]['mean_scheduled_probability']+.015,f"{rows[0]['mean_scheduled_probability']:.4f}",ha='center')
  ax.text(i+.15,mean+.015,f'{mean:.4f}',ha='center')
 ax.set(xticks=range(3),xticklabels=LABELS[3:],ylabel='Teacher fraction',ylim=(0,.70),
        title='Scheduled probabilities and realized teacher feedback')
 ax.legend(loc='upper right');ax.grid(axis='y',alpha=.2);save(fig,'19-realized-sampling')

 fig,axs=plt.subplots(3,1,figsize=(12,10),layout='constrained')
 for ax,case in zip(axs,d['attention_cases']):
  a=z['attention_case__'+case['route']+'__attention']
  im=ax.imshow(a,aspect='auto',interpolation='nearest',cmap='Blues',vmin=0,vmax=1)
  ax.set_xticks(range(len(case['source_tokens'])),case['source_tokens'],rotation=40,ha='right')
  ax.set_yticks(range(len(case['predicted_tokens'])),case['predicted_tokens'])
  ax.set(title=LABELS[ROUTES.index(case['route'])]+' / seed17 / dev row0',ylabel='Generated token')
 fig.colorbar(im,ax=axs,label='Attention probability',shrink=.8)
 save(fig,'20-generated-attention')

 fig,axs=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
 widths=[1,2,4,8]
 for ax,key,title in zip(axs,['bleu1','mean_scoring_length','mean_sequence_log_probability'],
                        ['Test BLEU-1','Scoring length','Sequence log probability']):
  means=[]
  for j,seed in enumerate(SEEDS):
   vals=[d['beam']['testing'][str(k)][key]['values'][j]for k in widths]
   ax.plot(range(4),vals,color=COLORS[j],ls=STYLES[j],marker=['o','s','^'][j],label=f'seed {seed}')
  means=[d['beam']['testing'][str(k)][key]['mean']for k in widths]
  ax.plot(range(4),means,c='black',lw=2.5,marker='o',label='Mean')
  ax.set(title=title,xlabel='Beam width K',xticks=range(4),xticklabels=widths);ax.grid(alpha=.2)
 axs[0].set_ylabel('Mean sentence BLEU-1 (0–1)')
 axs[1].axhline(9.155538694992412,c='#777777',ls=':',label='Reference length')
 axs[1].set_ylabel('Scoring tokens');axs[2].set_ylabel('Natural log probability')
 axs[0].legend(fontsize=9);axs[1].legend(fontsize=8,loc='upper right')
 save(fig,'21-beam-results')

 case=d['beam_case']
 fig,axs=plt.subplots(1,2,figsize=(13,5),layout='constrained')
 for j,width in enumerate([1,8]):
  a=case['alternatives'][str(width)]
  lp=np.array(a['cumulative_logp']);words=a['words']+['<EOS>'];xs=np.arange(1,len(lp)+1)
  axs[0].plot(xs,lp,marker=['o','s'][j],color=COLORS[j],label=f'K={width}',lw=2)
  for t,(xx,yy,w)in enumerate(zip(xs,lp,words)):
   axs[0].annotate(w,(xx,yy),xytext=(0,10 if j==0 else -17),textcoords='offset points',ha='center',fontsize=9,color=COLORS[j])
  axs[1].bar(j,a['bleu1'],color=COLORS[j]);axs[1].text(j,a['bleu1']+.015,f"{a['bleu1']:.4f}",ha='center')
 axs[0].set(title='Accumulated log probability, including EOS',xlabel='Generated-token position',ylabel='Cumulative log probability')
 axs[0].legend();axs[0].xaxis.set_major_locator(MaxNLocator(integer=True));axs[0].margins(x=.12,y=.25);axs[0].grid(alpha=.2)
 axs[1].set(title='Sentence BLEU-1',xticks=[0,1],xticklabels=['K=1','K=8'],ylim=(0,1.12),ylabel='BLEU-1 (0–1)')
 fig.suptitle(f"Dev row {case['index']}: "+case['source']+'\nReference: '+case['reference'],fontsize=11)
 save(fig,'22-beam-sentence')

 fig,ax=plt.subplots(figsize=(11,4.8),layout='constrained')
 x=np.arange(6)
 for i,(key,label,color) in enumerate([('mapped','ID-mapped reference',COLORS[0]),('raw','Original reference text',COLORS[1])]):
  vals=[];sd=[]
  for route in ROUTES:
   rec=d['routes'][route]['testing']['bleu1']if key=='mapped'else d['raw_reference'][route]['testing']
   vals.append(rec['mean']);sd.append(rec['sample_sd'])
  ax.errorbar(x+(i-.5)*.04,vals,yerr=sd,marker=['o','s'][i],label=label,color=color,capsize=4,lw=2)
 ax.set(xticks=x,xticklabels=LABELS,ylabel='Test mean sentence BLEU-1',title='Which reference text is being scored?')
 ax.tick_params(axis='x',labelrotation=16);ax.legend();ax.grid(alpha=.2)
 save(fig,'23-reference-mapping')

 epochs=np.array([d['routes'][r]['selected_epochs']for r in ROUTES])
 fig,ax=plt.subplots(figsize=(7,4.8),layout='constrained')
 im=ax.imshow(epochs,interpolation='nearest',aspect='auto',vmin=0,vmax=8,cmap='Blues')
 for(i,j),v in np.ndenumerate(epochs):
  rgba=im.cmap(im.norm(v));lum=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
  ax.text(j,i,str(v),ha='center',va='center',color='black'if lum>.55 else'white',fontsize=13)
 ax.set(yticks=range(6),yticklabels=LABELS,xticks=range(3),xticklabels=[f'seed {s}'for s in SEEDS],
        title='Earliest epoch with highest dev BLEU-1')
 fig.colorbar(im,ax=ax,label='Selected epoch',ticks=range(9))
 save(fig,'24-selected-epochs')
 (OUT/'result-figure-manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
 print(json.dumps({'figures':len(manifest),'paths':[x['path']for x in manifest]}))

if __name__=='__main__':main()
