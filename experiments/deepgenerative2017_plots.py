from pathlib import Path
import json,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/output/deepgenerative2017'
d=json.loads((OUT/'results.json').read_text());h=json.loads((OUT/'history.json').read_text());n=json.loads((OUT/'numeric.json').read_text())['groups']
data=np.load(OUT/'data.npz');a=np.load(OUT/'generation.npz');palette=data['palette']
figdir=OUT/'figures';figdir.mkdir(exist_ok=True);paths=[]
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
def save(fig,name):
 p=figdir/name;fig.savefig(p,dpi=140,bbox_inches='tight');plt.close(fig);paths.append(p.relative_to(ROOT).as_posix())
def picture(ax,seq,title='',prefix=None):
 rgb=palette[seq.reshape(20,20)].copy()
 if prefix is not None:rgb[prefix//20:]=[208,216,222]
 ax.imshow(rgb,interpolation='nearest');ax.set_xticks([]);ax.set_yticks([]);ax.set_title(title,fontsize=9)
 for sp in ax.spines.values():sp.set_visible(False)
fig,axs=plt.subplots(3,4,figsize=(8,6))
for i,ax in enumerate(axs.flat):picture(ax,data['raw'][i],f'Original row {i}')
save(fig,'original-palette.png')
fig,axs=plt.subplots(1,2,figsize=(11,4))
axs[0].plot([x['step'] for x in h],[x['validation_nll'] for x in h],marker='.',label='All pixels')
axs[0].plot([x['step'] for x in h],[x['validation_foreground_nll'] for x in h],marker='.',label='Nonwhite target pixels')
axs[0].set(xlabel='Adam updates',ylabel='Validation NLL (nats / pixel)',title='Fixed validation set');axs[0].legend()
methods=['Position only','Previous color','LSTM']
overall=[d['baselines']['test']['position_only']['mean_nll'],d['baselines']['test']['previous_color']['mean_nll'],d['checkpoints']['best']['splits']['test']['mean_nll']]
fg=[d['baselines']['test']['position_only']['foreground_mean_nll'],d['baselines']['test']['previous_color']['foreground_mean_nll'],d['checkpoints']['best']['splits']['test']['foreground_mean_nll']]
x=np.arange(3);axs[1].bar(x-.18,overall,.36,label='All pixels');axs[1].bar(x+.18,fg,.36,label='Nonwhite targets')
for i,(u,v) in enumerate(zip(overall,fg)):axs[1].text(i-.18,u+.05,f'{u:.3f}',ha='center',fontsize=9);axs[1].text(i+.18,v+.05,f'{v:.3f}',ha='center',fontsize=9)
axs[1].set(xticks=x,xticklabels=methods,ylabel='Test NLL (nats / pixel)',title=f'Checkpoint {d["checkpoints"]["best"]["step"]}');axs[1].legend(fontsize=9)
fig.tight_layout();save(fig,'training-and-baselines.png')
for prefix in [200,100]:
 fig,axs=plt.subplots(6,5,figsize=(10,12))
 for i in range(6):
  rowid=d['generation']['cases'][0]['original_row_ids'][i][0]
  picture(axs[i,0],a['targets'][i],f'Test row {rowid}')
  picture(axs[i,1],a['targets'][i],f'Given {prefix}/400',prefix)
  for j,rule in enumerate(['greedy','sample','replace10'],2):
   picture(axs[i,j],a[f'prefix{prefix}_{rule}'][i],{'greedy':'Greedy','sample':'Sample, T=1','replace10':'Greedy + 10% replace'}[rule])
   axs[i,j].axhline(prefix//20-.5,color='#e31a1c',lw=.7)
 fig.suptitle('Same six held-out images; red line separates supplied and generated pixels',fontsize=11,y=.995)
 fig.tight_layout();save(fig,f'completion-{prefix}.png')
fig,axs=plt.subplots(4,4,figsize=(8,8))
for i,ax in enumerate(axs.flat):picture(ax,a['scratch16'][i],f'Sample {i+1}')
fig.suptitle('From BOS: all 16 fixed-seed samples, T=1',fontsize=12)
fig.tight_layout();save(fig,'scratch16.png')
fig,axs=plt.subplots(3,6,figsize=(12,6))
for j,rule in enumerate(['greedy','sample','replace10']):
 for i in range(6):picture(axs[j,i],a[f'prefix0_{rule}'][i],f'{rule} #{i+1}')
fig.tight_layout();save(fig,'scratch-sampling-rules.png')
fig,axs=plt.subplots(1,2,figsize=(10,4))
e=n['elbo_tightness']
pairs=[('Restricted q',['restricted_before','restricted_after']),('Start with exact posterior',['exact_q_before','frozen_exact_q_after_decoder_update','refitted_q_after'])]
for ax,(title,keys) in zip(axs,pairs):
 ax.plot(range(len(keys)),[e[k]['log_p_x'] for k in keys],'o-',label='log p(x)')
 ax.plot(range(len(keys)),[e[k]['elbo'] for k in keys],'o-',label='ELBO')
 ax.set(xticks=range(len(keys)),xticklabels=['Before','Decoder update','Refit q'][:len(keys)],ylabel='Nats',title=title);ax.legend()
 for i,k in enumerate(keys):
  ax.annotate(f'{e[k]["log_p_x"]:.3f}',(i,e[k]['log_p_x']),xytext=(0,7),textcoords='offset points',ha='center',fontsize=9)
  ax.annotate(f'{e[k]["elbo"]:.3f}',(i,e[k]['elbo']),xytext=(0,-15),textcoords='offset points',ha='center',fontsize=9)
for ax in axs:ax.margins(y=.20)
fig.tight_layout();save(fig,'elbo-tightness.png')
fig,axs=plt.subplots(1,2,figsize=(10,4))
ys=np.linspace(0,1,100)
for t in [2.,.5,0.]:axs[0].plot(np.full_like(ys,t),ys,label=f'x={t:g}')
axs[0].set(xlabel='Horizontal coordinate',ylabel='Uniform vertical coordinate',title='Parallel probability supports');axs[0].legend()
t=np.linspace(.001,2,300);axs[1].plot(t,np.full_like(t,math.log(2)),label='JS (natural log)');axs[1].plot(np.r_[0,t],np.r_[0,t],label='W1')
axs[1].plot(0,math.log(2),'o',mfc='white',mec='C0');axs[1].plot(0,0,'o',color='C0')
axs[1].set(xlabel='Horizontal displacement',ylabel='Distance / divergence',title='Same y-distribution on both lines');axs[1].legend()
fig.tight_layout();save(fig,'js-wasserstein.png')
fig,axs=plt.subplots(1,4,figsize=(10,3))
for ax,key,title in zip(axs,['target','stroke_extension','isolated_dot','pixel_mean'],['Target',f"Stroke extension: SSE {np.square(np.asarray(n['pixel_structure']['stroke_extension'])-np.asarray(n['pixel_structure']['target'])).sum():g}",f"Isolated dot: SSE {np.square(np.asarray(n['pixel_structure']['isolated_dot'])-np.asarray(n['pixel_structure']['target'])).sum():g}",'Equal-weight mean']):
 ax.imshow(n['pixel_structure'][key],cmap='gray_r',vmin=0,vmax=1,interpolation='nearest');ax.set_title(title,fontsize=10);ax.axis('off')
save(fig,'pixel-structure.png')
(OUT/'figures.json').write_text(json.dumps({'figures':paths},indent=2)+'\n')
print(json.dumps({'figures':paths,'summary':{'source_rows':d['config']['source_rows'],'unique':d['config']['unique_rows'],'splits':{k:len(v) for k,v in d['config']['split_indices'].items()},'parameters':d['config']['parameters'],'checkpoints':{k:{'step':v['step'],'split_nll':{s:a['mean_nll'] for s,a in v['splits'].items()}} for k,v in d['checkpoints'].items()},'test_baselines':d['baselines']['test']}},ensure_ascii=False))
