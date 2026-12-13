"""Render measured figures for the two loss-surface lectures."""
import json,math,os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from PIL import Image
BASE='20261114-twentyfirst-loss-surface2018'
E=Path(os.environ.get('LOSS_GEOMETRY_OUTPUT','sources/experiments/'+BASE));O=Path(os.environ.get('LOSS_GEOMETRY_FIGURES','assets/diagrams/loss-surface-geometry-2018'));O.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False,
 'axes.titlesize':14,'axes.labelsize':12,'legend.fontsize':10,'figure.facecolor':'white','savefig.facecolor':'white'})
colors=['#166B8C','#D66A31','#6A6DB3','#448764'];blue=colors[0];orange=colors[1]
manifest=[]
def sj(p):return json.loads((E/p).read_text('utf-8'))
def npz(p):return dict(np.load(E/p))
def finish(fig,name):
 fig.tight_layout(pad=1.4);path=O/(name+'.png');fig.savefig(path,dpi=160,bbox_inches='tight');plt.close(fig)
 im=Image.open(path);manifest.append({'path':path.as_posix(),'width':im.width,'height':im.height,'native_reviewed':False})
def axes(n=1,rows=1,width=9.6,height=4.6):
 return plt.subplots(rows,n,figsize=(width,height),squeeze=False)
tr=sj('training-summary.json');geo=sj('geometry-summary.json');data=npz('dataset.npz')
keys=[f'{o}-seed{s}' for s in [17,29,43,71] for o in ['sgd','adam']]
runs={r['run']:npz(r['run']+'.npz') for r in tr['runs']}
met={r['run']:sj(r['run']+'-metrics.json')['metrics'] for r in tr['runs']}
# 1
fig,ax=plt.subplots(figsize=(8,5.4));x=data['train_x'];y=data['train_y']
for c,col in [(0,blue),(1,orange)]:ax.scatter(x[y==c,0],x[y==c,1],s=13,c=col,alpha=.7,label=f'class {c}')
ax.set(xlabel='Standardized x1',ylabel='Standardized x2',title='512 training points | 2-8-8-1 ReLU | 105 parameters');ax.legend();finish(fig,'01-data-and-model')
# 2
fig,aa=axes(2,height=4.6);dims=np.arange(1,21)
aa[0,0].semilogy(dims,2.**(-dims),color=blue,label='all positive');aa[0,0].semilogy(dims[1:],1-2*2.**(-dims[1:]),color=orange,label='mixed signs (N >= 2)')
aa[0,0].set(xlabel='Number of independent signs',ylabel='Probability',title='Independent fair signs');aa[0,0].legend()
n2=geo['goe'][0];aa[0,1].bar([-.2,.8,1.8],[.25,.5,.25],.38,label='independent signs',color=blue)
aa[0,1].bar([.2,1.2,2.2],np.array([n2['all_positive_observed'],n2['mixed_observed'],n2['all_negative_observed']])/10000,.38,label='GOE, 10,000 draws',color=orange)
aa[0,1].set(xticks=[0,1,2],xticklabels=['all +','mixed','all -'],ylabel='Observed fraction / probability',title='2 x 2 random symmetric matrices');aa[0,1].legend()
finish(fig,'02-independent-signs-and-goe')
# 3
g=npz('goe-sign-counts.npz');fig,aa=axes(2,height=4.4)
for ax,n in zip(aa[0],[2,10]):
 cnt=np.bincount(g['n'+str(n)],minlength=n+1);ax.bar(np.arange(n+1),cnt/10000,color=blue);ax.set(xlabel='Negative eigenvalue count',ylabel='Fraction of 10,000 draws',title=f'GOE dimension {n}',xticks=np.arange(n+1))
finish(fig,'03-goe-negative-index')
# 4
edge=npz('semicircle-edge.npz');fig,aa=axes(2,height=4.3)
aa[0,0].loglog(edge['delta'],edge['mass'],label='exact semicircle mass',color=blue)
aa[0,0].loglog(edge['delta'],edge['edge_asymptote'],'--',label=r'$2\delta^{3/2}/(3\pi)$',color=orange)
aa[0,0].set(xlabel=r'Edge penetration $\delta$',ylabel='Mass near the left edge',title='A 3/2 exponent from an edge');aa[0,0].legend()
aa[0,1].semilogx(edge['delta'],edge['mass']/edge['edge_asymptote'],color=blue);aa[0,1].axhline(1,color='#888',ls='--');aa[0,1].set(xlabel=r'$\delta$',ylabel='Exact / leading term',title='The approximation improves near the edge')
finish(fig,'04-semicircle-three-halves')
# 5
h=npz('hessian-eigenvalues.npz');hs=sj('hessian-summary.json');fig,aa=axes(2,height=4.8)
for ax,opt in zip(aa[0],['sgd','adam']):
 for step,col in zip([0,500,1000,2000],colors):ax.plot(np.arange(105),h[f'{opt}-seed17-step{step}'],color=col,label=f'step {step}')
 ax.axhline(0,color='#777',lw=.7);ax.set_yscale('symlog',linthresh=1e-5);ax.set(xlabel='Sorted eigenvalue index',ylabel='Hessian eigenvalue',title=opt.upper()+' | seed 17');ax.legend()
finish(fig,'05-full-hessian-spectra')
# 6
fig,aa=axes(2,height=4.8)
for opt,col in [('sgd',blue),('adam',orange)]:
 rows=[r for r in hs if r['run'].startswith(opt)]
 aa[0,0].scatter([r['loss'] for r in rows],[r['negative_count']/105 for r in rows],c=col,label=opt.upper(),s=42)
 aa[0,1].scatter([r['gradient_norm'] for r in rows],[r['negative_count']/105 for r in rows],c=col,label=opt.upper(),s=42)
for ax in aa[0]:ax.set_xscale('log');ax.set_ylabel('Fraction with eigenvalue < -1e-7');ax.legend()
aa[0,0].set(xlabel='Training BCE',title='32 training checkpoints')
aa[0,1].set(xlabel='Full training gradient norm',title='Negative curvature and gradient norm')
finish(fig,'06-index-loss-and-gradient')
# 7
bd=npz('bce-hessian-decomposition.npz');fig,aa=axes(1,rows=2,width=8.5,height=7.6)
for key,col in [('ggn',blue),('residual',orange),('full',colors[2])]:
 ev=np.linalg.eigvalsh(bd[key]);aa[0,0].plot(ev,label=key,color=col);aa[1,0].plot(ev,label=key,color=col)
aa[0,0].set(xlabel='Sorted eigenvalue index',ylabel='Eigenvalue',title='BCE Hessian = positive-semidefinite term + residual term')
aa[1,0].set(xlabel='Sorted eigenvalue index',ylabel='Eigenvalue',title='Zoom near zero',ylim=(-.016,.02))
for ax in aa[:,0]:ax.axhline(0,color='#777',lw=.7);ax.legend()
finish(fig,'07-bce-hessian-decomposition')
# 8
fig,aa=axes(2,height=4.8)
for seed,col in zip([17,29,43,71],colors):
 for opt,ls in [('sgd','-'),('adam','--')]:
  m=met[f'{opt}-seed{seed}'];aa[0,0].plot([x['step'] for x in m],[x['train_loss'] for x in m],ls=ls,color=col,label=f'{seed} {opt.upper()}')
  aa[0,1].plot([x['step'] for x in m],[x['gradient_norm'] for x in m],ls=ls,color=col)
aa[0,0].set_yscale('log');aa[0,1].set_yscale('log')
aa[0,0].set(xlabel='Optimizer updates',ylabel='Training BCE',title='Same initialization and batches within each seed')
aa[0,1].set(xlabel='Optimizer updates',ylabel='Full gradient norm',title='Full gradients at saved checkpoints')
aa[0,0].legend(ncol=2);finish(fig,'08-training-and-gradients')
# 9
fig,aa=axes(2,height=4.6);main=[r for r in tr['runs'] if r['kind']=='main'];xx=np.arange(4)
for opt,col,dx in [('SGD',blue,-.08),('Adam',orange,.08)]:
 rr=[r for r in main if r['optimizer']==opt]
 aa[0,0].plot(xx+dx,[100*r['train_accuracy'] for r in rr],'o-',color=col,label=opt)
 aa[0,1].plot(xx+dx,[100*r['test_accuracy'] for r in rr],'o-',color=col,label=opt)
for ax in aa[0]:ax.set(xticks=xx,xticklabels=[17,29,43,71],xlabel='Seed',ylabel='Accuracy (%)');ax.legend()
aa[0,0].set_title('Training: 512 examples');aa[0,1].set_title('Test: 2,048 examples');finish(fig,'09-final-accuracy-by-seed')
# 10
c=npz('initial-final-profiles.npz');fig,aa=axes(2,rows=2,height=8)
for ax,seed in zip(aa.flat,[17,29,43,71]):
 for opt,col in [('sgd',blue),('adam',orange)]:ax.plot(c['alpha'],c[f'{opt}-seed{seed}'],color=col,label=opt.upper())
 ax.axvline(0,color='#aaa',ls=':');ax.axvline(1,color='#aaa',ls=':');ax.set(xlabel=r'$\alpha$: initial=0, final=1',ylabel='Training BCE',title=f'Seed {seed}');ax.legend()
finish(fig,'10-initial-final-profiles')
# 11
fig,aa=axes(1,rows=4,width=8.8,height=11.8)
examples=[('adam',43,orange),('sgd',71,blue),('adam',71,colors[2])]
for row,(opt,seed,col) in enumerate(examples,1):
 values=c[f'{opt}-seed{seed}'];label=f'{opt.upper()} seed {seed}'
 aa[0,0].plot(c['alpha'],values,color=col,label=label)
 mask=(c['alpha']>=.95)&(c['alpha']<=1)
 aa[row,0].plot(c['alpha'][mask],values[mask],'-o',markersize=3,color=col)
 aa[row,0].set(xlabel=r'$\alpha$',ylabel='Training BCE',title=label+' | final 5% of the segment')
 aa[row,0].ticklabel_format(axis='y',style='plain',useOffset=False)
aa[0,0].set(xlim=(0,1),xlabel=r'$\alpha$',ylabel='Training BCE',title='Three profiles with a small local increase')
aa[0,0].legend()
finish(fig,'11-profile-resolution')
# 12
ep=npz('endpoint-profiles.npz');fig,aa=axes(1,rows=2,width=8.5,height=7.8)
for seed,col in zip([17,29,43,71],colors):aa[0,0].plot(ep['alpha'],ep[f'sgd-seed{seed}__adam-seed{seed}'],color=col,label=f'seed {seed}')
for opt,col in [('sgd',blue),('adam',orange)]:aa[1,0].plot(ep['alpha'],ep[f'{opt}-seed17__{opt}-seed29'],color=col,label=opt.upper())
aa[0,0].set_title('Same start: SGD final to Adam final');aa[1,0].set_title('Different starts: seed 17 final to seed 29 final')
for ax in aa[:,0]:ax.set(xlabel=r'Interpolation $\alpha$',ylabel='Training BCE');ax.legend(ncol=2)
finish(fig,'12-final-final-profiles')
# 13
sym=npz('symmetry-profiles.npz');fig,ax=plt.subplots(figsize=(8.4,5))
ax.plot(sym['alpha'],sym['permutation_curve'],lw=2.5,color=blue)
ax.scatter([0,1],[sym['permutation_curve'][0],sym['permutation_curve'][-1]],c=orange,zorder=3,s=60)
ax.set(xlabel='Interpolation from original to permuted parameters',ylabel='Training BCE',title='A barrier between two identical functions')
finish(fig,'13-permutation-control')
# 14
fig,ax=plt.subplots(figsize=(8.7,5.4))
for p in geo['endpoint_pairs']:
 name=p['left']+' / '+p['right'];ax.scatter(p['parameter_distance'],100*p['prediction_disagreement_count']/2048,c=blue,s=50)
 ax.annotate(name.replace('-seed',' '),(p['parameter_distance'],100*p['prediction_disagreement_count']/2048),xytext=(4,4),textcoords='offset points',fontsize=9)
for name,col in [('permuted',orange),('scaled8',colors[2])]:
 v=geo['symmetry_controls'][name];ax.scatter(v['parameter_distance'],0,s=80,c=col,label=name)
ax.set(xlabel='Euclidean parameter distance',ylabel='Test label disagreement (%)',title='Parameter distance and prediction difference');ax.legend()
finish(fig,'14-parameter-and-function-distance')
# 15
re=npz('rescaling-directions.npz');fig,aa=axes(1,rows=2,width=8.6,height=7.5)
for name,col,ls in [('base',blue,'-'),('scaled',orange,'--')]:
 aa[0,0].plot(re['raw_alpha'],re['raw_'+name],color=col,ls=ls,label=name)
 aa[1,0].plot(re['normalized_alpha'],re['normalized_'+name],color=col,ls=ls,label=name)
aa[0,0].set_title('Same absolute direction');aa[1,0].set_title('Directions normalized to each weight-row norm')
for ax in aa[:,0]:ax.set(xlabel='Direction coefficient',ylabel='Training BCE');ax.legend()
finish(fig,'15-rescaling-and-directions')
# 16
fig,aa=axes(2,height=4.7)
for name,label,col in [('sgd-seed17-step2000','base',blue),('scaled_sgd_seed17','scaled x8',orange)]:aa[0,0].plot(h[name],color=col,label=label)
aa[0,0].set_yscale('symlog',linthresh=1e-5);aa[0,0].set(xlabel='Sorted eigenvalue index',ylabel='Hessian eigenvalue',title='Same predictions, different curvature values');aa[0,0].legend()
vals=[geo['rescaling']['base_hessian_max_eigenvalue'],geo['rescaling']['scaled_hessian_max_eigenvalue']]
aa[0,1].bar(['base','scaled x8'],vals,color=[blue,orange]);aa[0,1].set(ylabel='Largest Hessian eigenvalue',title='A change of parameter coordinates')
for i,v in enumerate(vals):aa[0,1].text(i,v+.3,f'{v:.3f}',ha='center')
finish(fig,'16-curvature-after-rescaling')
# 17
pc=npz('common-pca.npz');layer_pc=npz('first-layer-pca.npz')
fig,aa=axes(1,rows=2,width=8.8,height=10.5)
for ax,dat,title,ratio in [
 (aa[0,0],layer_pc,'First layer: 16 weights + 8 biases',geo['pca']['first_layer_first_two_explained_variance_ratio']),
 (aa[1,0],pc,'Whole model: 105 parameters',geo['pca']['first_two_explained_variance_ratio'])]:
 for i,key in enumerate(keys):
  co=dat['coordinates'][i*81:(i+1)*81];col=colors[i//2];ls='-' if key.startswith('sgd') else '--'
  ax.plot(co[:,0],co[:,1],color=col,ls=ls,label=key.replace('-seed',' '))
  ax.scatter(*co[0],c=col,s=30,marker='x');ax.scatter(*co[-1],c=col,s=35)
 ax.set(xlabel='Common principal component 1',ylabel='Common principal component 2',title=title+f' | retained {ratio:.1%}')
 ax.legend(ncol=2)
finish(fig,'17-common-pca-trajectories')
# 18
fig,aa=axes(1,rows=2,width=8.8,height=7.8)
for i,key in enumerate(keys):
 sl=slice(i*81,(i+1)*81);aa[0,0].scatter(pc['actual_loss'][sl],pc['projected_plane_loss'][sl],s=10,alpha=.55,color=colors[i//2],marker='o' if i%2==0 else 'x',label=key.replace('-seed',' '))
 aa[1,0].plot(np.arange(81)*25,pc['projection_residual_norm'][sl],color=colors[i//2],ls='-' if i%2==0 else '--')
mx=max(pc['actual_loss'].max(),pc['projected_plane_loss'].max());aa[0,0].plot([0,mx],[0,mx],color='#999',ls='--')
aa[0,0].set(xlabel='Loss at actual training parameters',ylabel='Loss after projection back to PCA plane',title='Projection changes the evaluated network');aa[0,0].legend(ncol=2)
aa[1,0].set(xlabel='Optimizer updates',ylabel='Parameter distance discarded by PCA',title='Residual to the common two-dimensional plane')
finish(fig,'18-pca-reconstruction-loss')
# 19
pl=npz('fixed-endpoint-plane.npz');fig,aa=axes(1,rows=2,width=8.8,height=8.6)
cs=aa[0,0].contourf(pl['x'],pl['y'],pl['loss'],levels=np.geomspace(pl['loss'].min(),pl['loss'].max(),25),norm=LogNorm(),cmap='viridis')
fig.colorbar(cs,ax=aa[0,0],label='Training BCE')
for i,opt,col in [(0,'SGD',orange),(1,'Adam','#EFB55A')]:
 sl=slice(i*81,(i+1)*81);co=pl['coordinates'][sl];aa[0,0].plot(co[:,0],co[:,1],color=col,label=opt+' projected path',lw=2)
 aa[1,0].plot(np.arange(81)*25,pl['actual_path_loss'][sl],color=col,label=opt+' actual')
 aa[1,0].plot(np.arange(81)*25,pl['projected_path_loss'][sl],color=col,ls='--',label=opt+' projected')
aa[0,0].set(xlabel='Fixed axis 1',ylabel='Fixed axis 2',title='51 x 51 loss evaluations in a fixed endpoint plane');aa[0,0].legend()
aa[1,0].set(xlabel='Optimizer updates',ylabel='Training BCE',title='Actual and projected trajectory loss');aa[1,0].set_yscale('log');aa[1,0].legend(ncol=2)
finish(fig,'19-fixed-endpoint-plane')
# 20
pr=sj('projection-residual.json');fig,aa=axes(1,rows=2,width=8.5,height=7.6)
for opt,col in [('sgd',blue),('adam',orange)]:
 z=pr[opt+'-seed17'];v=np.array(z['residual_unit_vectors']);aa[0,0].plot(z['along'],z['residual_norm'],color=col,label=opt.upper())
 aa[1,0].plot(np.arange(1,80)*25,(v[1:80]@v[40]),color=col,label=opt.upper())
aa[0,0].set(xlabel='Projection on the start-to-end direction',ylabel='Residual norm',title='Distance from a line, with direction discarded')
aa[1,0].set(xlabel='Optimizer updates',ylabel='Cosine to residual direction at step 1,000',title='The residual direction rotates during training',ylim=(-1.05,1.05))
for ax in aa[:,0]:ax.legend()
finish(fig,'20-projection-residual-directions')
# 21,22
for idx,first,second in [(21,'sgd','adam'),(22,'adam','sgd')]:
 fig,aa=axes(1,rows=2,width=8.8,height=7.5)
 for opt,col in [('sgd',blue),('adam',orange)]:
  m=met[opt+'-seed17'];aa[0,0].plot([x['step'] for x in m],[x['train_loss'] for x in m],color=col,ls='--',label=opt.upper()+' throughout')
 for sw,col in zip([500,1000,1500],['#467C64','#7666A3','#B05265']):
  key=f'{first}-to-{second}-at{sw}';m=met[key];aa[0,0].plot([x['step'] for x in m],[x['train_loss'] for x in m],color=col,label=f'switch at {sw}')
  aa[1,0].plot([x['step'] for x in m],np.linalg.norm(runs[key]['weights']-runs[key]['weights'][0],axis=1),color=col,label=f'switch at {sw}')
 reset=met[first+'-reset-at1000'];aa[0,0].plot([x['step'] for x in reset],[x['train_loss'] for x in reset],color='#555',ls=':',label=first.upper()+' state reset at 1000')
 aa[0,0].set_yscale('log');aa[0,0].set(xlabel='Optimizer updates',ylabel='Training BCE',title=first.upper()+' to '+second.upper()+' | seed 17');aa[0,0].legend(ncol=2)
 aa[1,0].set(xlabel='Optimizer updates',ylabel='Distance from initial parameters',title='Optimizer state is reset at every switch');aa[1,0].legend()
 finish(fig,f'{idx:02d}-{first}-to-{second}')
# 23
pilot=sj('pilot.json');fig,aa=axes(2,height=4.7)
for ax,opt,col in zip(aa[0],['SGD','Adam'],[blue,orange]):
 rr=[x for x in pilot['runs'] if x['optimizer']==opt];ys=[x['validation_loss'] for x in rr];ax.bar(np.arange(3),ys,color=col)
 ax.set(xticks=np.arange(3),xticklabels=[str(x['learning_rate']) for x in rr],xlabel='Learning rate',ylabel='Validation BCE after 400 updates',title=opt)
 best=int(np.argmin(ys));ax.scatter(best,ys[best]+.01,c='#333',marker='*',s=100)
finish(fig,'23-learning-rate-pilot')
# 24
fig,aa=axes(1,rows=2,width=9.2,height=8.1);rows=[x for x in tr['runs'] if x['seed']==17]
labels=[r['run'].replace('-seed17','').replace('-to-',' > ').replace('-at',' @ ') for r in rows]
yy=np.arange(len(rows));cols=[blue if r['run'].startswith('sgd') else orange for r in rows]
aa[0,0].barh(yy,[r['train_loss'] for r in rows],color=cols);aa[1,0].barh(yy,[100*r['test_accuracy'] for r in rows],color=cols)
for ax in aa[:,0]:ax.set(yticks=yy,yticklabels=labels);ax.invert_yaxis()
aa[0,0].set(xlabel='Training BCE',title='Seed 17: every final snapshot, including reset controls')
aa[1,0].set(xlabel='Test accuracy (%)',xlim=(97,100),title='Same 2,048 test examples for all snapshots')
finish(fig,'24-switch-final-results')
(O/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'figures':len(manifest),'paths':[x['path'] for x in manifest]}),flush=True)
