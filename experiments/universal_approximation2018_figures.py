"""Render numerical figures for Theory 1-1; all data come from saved runs."""
from pathlib import Path
import json,sys,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
sys.path.insert(0,str(Path('experiments').resolve()))
from universal_approximation2018 import OUT,target,forward,compact_parameters,literal_parameters,ARCHS
ASSET=Path('assets/figures/universal-approximation-2018');ASSET.mkdir(parents=True,exist_ok=True)
FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.titlesize':15,'axes.labelsize':12,'legend.fontsize':10,'lines.linewidth':2.2,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white','figure.facecolor':'white','axes.grid':True,'grid.alpha':.2})
COL=['#246b9e','#c96119','#248064'];LABEL=['1 hidden: 190','2 hidden: 12,39','3 hidden: 10,20,15']
manifest=[]
def savefig(fig,name):
 fig.tight_layout(pad=1.6)
 p=FIG/(name+'.png');fig.savefig(p,dpi=140);plt.close(fig)
 with Image.open(p)as im:
  im.convert('RGB').save(ASSET/(name+'.webp'),lossless=True,method=6)
  manifest.append({'name':name,'png':p.as_posix(),'path':(ASSET/(name+'.webp')).as_posix(),'width':im.width,'height':im.height})
def axlabels(ax):
 ax.set_xlabel('x');ax.set_ylabel('output')
def data_for(row,refined=False):
 if refined:n=f"refined-{row['function']}-{row['architecture']}-seed-{row['seed']}"
 else:n=f"final-{row['function']}-{row['architecture']}-seed-{row['seed']}-lr-{row['initial_lr']:g}"
 return np.load(OUT/(n+'.npz'))
def main():
 c=json.loads((OUT/'constructions.json').read_text(encoding='utf-8'))
 z=np.load(OUT/'constructions.npz');x=z['grid']
 fig,axes=plt.subplots(2,1,figsize=(9.5,8))
 for a in axes:axlabels(a);a.axvline(1/3,color='#666',ls=':',lw=1);a.axvline(2/3,color='#666',ls=':',lw=1)
 axes[0].plot(x,np.maximum(9*x-3,0),label='ReLU(9x - 3)',color=COL[0])
 axes[0].plot(x,-np.maximum(9*x-6,0),label='-ReLU(9x - 6)',color=COL[1])
 axes[0].set_title('Two ramps cancel their slopes after x = 2/3');axes[0].legend()
 axes[1].plot(x,np.maximum(9*x-3,0)-np.maximum(9*x-6,0),label='Original weights: height 3',color=COL[0])
 axes[1].plot(x,np.maximum(6*x-2,0)-np.maximum(6*x-4,0),label='Weights 6; biases -2,-4: height 2',color=COL[2],ls='--')
 axes[1].scatter([1/3,2/3,1],[0,3,3],color=COL[0]);axes[1].legend();axes[1].set_ylim(-.1,3.5)
 savefig(fig,'01-ramp-correction')
 fig,axes=plt.subplots(2,2,figsize=(10,7.5))
 funcs=[(np.maximum(x-.3,0),'ReLU(x - 0.3)'),(np.maximum(2*x-.6,0),'ReLU(2x - 0.6)'),(-np.maximum(x-.3,0),'-ReLU(x - 0.3)'),(np.maximum(-x+.7,0),'ReLU(-x + 0.7)')]
 for ax,(y,title)in zip(axes.flat,funcs):ax.plot(x,y);ax.set_title(title);axlabels(ax)
 savefig(fig,'02-hinge-controls')
 fig,axes=plt.subplots(1,3,figsize=(12,4.7))
 for ax,y,title in zip(axes,[abs(x-.37),x*x,np.sqrt(x)],['|x - 0.37|: L = 1','x squared: L = 2','sqrt(x): slope grows near 0']):
  ax.plot(x,y);ax.set_title(title);axlabels(ax)
 savefig(fig,'03-lipschitz-examples')
 fig,axes=plt.subplots(2,1,figsize=(9.5,7.5))
 for width,color in zip([.5,.05,.01],COL):
  bump=np.maximum(1-2*abs(x-.5)/width,0);axes[0].plot(x,bump,label=f'width={width:g}',color=color)
 axes[0].legend();axes[0].set_title('Same maximum error: 1');axlabels(axes[0])
 widths=np.array([.5,.2,.05,.01]);axes[1].plot(widths,np.ones(4),'o-',label='Maximum error')
 axes[1].plot(widths,np.sqrt(widths/3),'o-',label='L2 = sqrt(width / 3)')
 axes[1].set_xlabel('width');axes[1].set_ylabel('error');axes[1].legend()
 savefig(fig,'04-error-norms')
 fig,axes=plt.subplots(1,3,figsize=(12,4.8))
 for ax,m in zip(axes,[2,4,8]):
  k=np.linspace(0,1,m+1);y=k*k;ax.plot(x,x*x,color='#333',label='x squared')
  ax.plot(x,np.interp(x,k,y),color=COL[0],label='interpolant');ax.scatter(k,y,color=COL[0])
  ax.set_title(f'{m} segments; max error {1/(4*m*m):.5f}');axlabels(ax)
 axes[0].legend();savefig(fig,'05-square-interpolation')
 fig,ax=plt.subplots(figsize=(9,5.8))
 t=np.linspace(0,.4,801);ax.plot(t,np.minimum(t,.4-t),label='1-Lipschitz target',color=COL[0])
 ax.plot(t,np.zeros_like(t),label='endpoint interpolant',color=COL[1])
 ax.fill_between(t,0,np.minimum(t,.4-t),alpha=.12,color=COL[0]);ax.scatter([0,.2,.4],[0,.2,0],color=COL[0])
 ax.annotate('Maximum gap = Lh/2 = 0.2',xy=(.2,.2),xytext=(.06,.28),arrowprops={'arrowstyle':'->','color':'#333'})
 ax.set_ylim(-.025,.34);axlabels(ax);ax.legend(loc='upper right');savefig(fig,'06-tight-endpoint-bound')
 k=np.linspace(0,1,5);v=np.array([1,2,0,.5,1.5]);sl=np.diff(v)/.25
 components=[s*(np.maximum(x-a,0)-np.maximum(x-b,0))for s,a,b in zip(sl,k[:-1],k[1:])]
 fig,axes=plt.subplots(2,1,figsize=(9.5,8))
 for j,y in enumerate(components):axes[0].plot(x,y,label=f'piece {j+1}: slope {sl[j]:g}')
 axes[0].axhline(v[0],color='#444',ls=':',label='bias = 1');axes[0].legend(ncols=2)
 axes[0].set_title('Four ramps plus a bias');axlabels(axes[0])
 axes[1].plot(x,v[0]+sum(components),color=COL[0]);axes[1].scatter(k,v,color=COL[1]);axlabels(axes[1]);axes[1].set_title('Their sum follows every interval')
 savefig(fig,'07-ramp-decomposition')
 fig,axes=plt.subplots(2,1,figsize=(9.5,7.8))
 p=literal_parameters(k,v);q=compact_parameters(k,v)
 axes[0].plot(x,forward(x,*p),label='8 ReLU units',color=COL[0]);axes[0].plot(x,forward(x,*q),'--',label='4 ReLU units',color=COL[1]);axes[0].legend();axlabels(axes[0])
 for j in range(4):axes[1].plot(x,q[2][j]*np.maximum(x-k[j],0),label=f'coefficient {q[2][j]:g} at x={k[j]:g}')
 axes[1].legend(ncols=2);axlabels(axes[1]);axes[1].set_title('Merge equal breakpoints: 4, -12, 10, 2')
 savefig(fig,'08-compact-hinges')
 fig,ax=plt.subplots(figsize=(9,6));ms=np.array([1,2,4,8,16,32,64,128],float)
 for y,label,style in [(2/ms,'Lecture bound: L/m','--'),(1/ms,'Endpoint bound: L/(2m)','-.'),(1/(4*ms**2),'x squared: exact max error','o-')]:ax.loglog(ms,y,style,label=label)
 ax.set_xlabel('segments m');ax.set_ylabel('maximum absolute error');ax.legend();savefig(fig,'09-square-error-rates')
 fig,axes=plt.subplots(2,1,figsize=(9.5,8))
 for ax,kind in zip(axes,['uniform','adaptive']):
  ax.plot(x,np.sqrt(x),color='#333',label='sqrt(x)')
  ax.plot(x,z['sqrt_'+kind+'_prediction'],color=COL[0],label='16-segment interpolant')
  ks=z['sqrt_'+kind+'_knots'];ax.scatter(ks,np.sqrt(ks),s=20,color=COL[1])
  ax.set_xlim(0,.3);ax.set_ylim(0,.6);axlabels(ax);ax.set_title(kind.title()+' knots near the steep endpoint');ax.legend()
 savefig(fig,'10-sqrt-knots')
 fig,ax=plt.subplots(figsize=(9,6));ms=np.array([2,4,8,16,32,64,128],float)
 ax.loglog(ms,1/(4*np.sqrt(ms)),'o-',label='Uniform: 1/(4 sqrt(m))')
 ax.loglog(ms,1/(4*ms),'s-',label='Adaptive: 1/(4m)')
 ax.set_xlabel('segments m');ax.set_ylabel('exact maximum error');ax.legend();savefig(fig,'11-sqrt-error-rates')
 summary=json.loads((OUT/'training-summary.json').read_text(encoding='utf-8'))
 refinement=json.loads((OUT/'refinement-summary.json').read_text(encoding='utf-8'))
 rows=summary['results'];ref=refinement['runs']
 for fn,fi in [('square',12),('cos4pi',13)]:
  fig,axes=plt.subplots(2,1,figsize=(10,8))
  for ai,arch in enumerate(ARCHS):
   zz=[data_for(r)for r in rows if r['function']==fn and r['architecture']==arch]
   for ax,key in zip(axes,['train_loss','validation_loss']):
    traces=np.array([a[key]for a in zz])
    for y in traces:ax.semilogy(y,color=COL[ai],alpha=.22,lw=.8)
    ax.semilogy(np.median(traces,axis=0),color=COL[ai],label=LABEL[ai])
    ax.set_xlabel('full-batch Adam epochs');ax.set_ylabel('MSE');ax.legend()
  axes[0].set_title(fn+': training loss, all 3 seeds')
  axes[1].set_title('Interleaved validation; thick line = median seed')
  savefig(fig,f'{fi:02d}-{fn}-learning')
 for fn,fi in [('square',14),('cos4pi',15)]:
  fig,axes=plt.subplots(3,1,figsize=(10,10.5))
  for ai,(arch,ax)in enumerate(zip(ARCHS,axes)):
   rr=[r for r in ref if r['function']==fn and r['architecture']==arch]
   first=data_for(rr[0],True);xx=first['test_x'].ravel();ax.plot(xx,first['test_y'].ravel(),color='#222',lw=2.5,label='target')
   for r,style in zip(rr,['-','--',':']):
    a=data_for(r,True);ax.plot(xx,a['test_prediction'].ravel(),color=COL[ai],ls=style,lw=1.7,label='seed '+str(r['seed']))
   axlabels(ax);ax.set_title(LABEL[ai]+' after full-batch refinement');ax.legend(ncols=2)
  savefig(fig,f'{fi:02d}-{fn}-fits')
 fig,axes=plt.subplots(2,1,figsize=(10,8.5))
 for ax,fn in zip(axes,['square','cos4pi']):
  for ai,arch in enumerate(ARCHS):
   rr=sorted([r for r in rows if r['function']==fn and r['architecture']==arch],key=lambda r:r['seed'])
   for offset,r in zip([-.13,0,.13],rr):
    after=next(q for q in ref if q['function']==fn and q['architecture']==arch and q['seed']==r['seed'])
    ax.plot([ai+offset,ai+offset],[r['held_out_grid_mse'],after['held_out_grid_mse']],color=COL[ai],alpha=.7)
    ax.scatter(ai+offset,r['held_out_grid_mse'],marker='o',facecolor='white',edgecolor=COL[ai],s=55)
    ax.scatter(ai+offset,after['held_out_grid_mse'],marker='s',color=COL[ai],s=30)
  ax.set_yscale('log');ax.set_xticks(range(3),LABEL);ax.set_ylabel('held-out grid MSE');ax.set_title(fn+': circles = Adam, squares = refined')
 savefig(fig,'16-before-after-refinement')
 fig,axes=plt.subplots(2,1,figsize=(10,8))
 knot_records=[]
 for ax,fn in zip(axes,['square','cos4pi']):
  r=next(r for r in rows if r['function']==fn and r['architecture']=='shallow'and r['seed']==11);a=data_for(r)
  for tag,ypos,color in [('initial',0,COL[1]),('best',1,COL[0])]:
   w=a[tag+'_0.weight'].ravel();b=a[tag+'_0.bias'].ravel();t=-b/w
   inside=(t>0)&(t<1);always_off=np.maximum(b,w+b)<=0;always_on=np.minimum(b,w+b)>0
   ax.scatter(t[inside],np.full(sum(inside),ypos),s=14,color=color)
   knot_records.append({'function':fn,'stage':tag,'seed':11,'inside_domain':int(sum(inside)),'always_off':int(sum(always_off)),'always_on':int(sum(always_on)),'total':190})
   ax.text(.01,ypos+.15,f'{tag}: {sum(inside)} interior hinges; {sum(always_off)} always off',color=color)
  ax.set_xlim(0,1);ax.set_ylim(-.3,1.45);ax.set_yticks([0,1],['initial','after Adam']);ax.set_xlabel('breakpoint x = -b/w');ax.set_title(fn+' / shallow / seed 11')
 savefig(fig,'17-shallow-breakpoints')
 pilot=json.loads((OUT/'pilot-selection.json').read_text(encoding='utf-8'))
 fig,axes=plt.subplots(2,1,figsize=(10,8))
 for ax,rate in zip(axes,[.003,.01]):
  r=next(r for r in pilot['pilots']if r['function']=='cos4pi'and r['architecture']=='three_hidden'and r['initial_lr']==rate)
  a=np.load(OUT/f"pilot-cos4pi-three_hidden-seed-101-lr-{rate:g}.npz")
  ax.semilogy(a['train_loss'],label='train');ax.semilogy(a['validation_loss'],label='validation')
  ax.set_xlabel('Adam epoch');ax.set_ylabel('MSE');ax.set_title(f'3 hidden / pilot seed 101 / initial learning rate {rate}');ax.legend()
 savefig(fig,'18-learning-rate-pilot')
 fig,axes=plt.subplots(2,1,figsize=(10,8));construction571=[]
 for ax,fn in zip(axes,['square','cos4pi']):
  k=np.linspace(0,1,191);v=target(fn,k);p=compact_parameters(k,v)
  y=forward(x,*p);truth=target(fn,x);err=abs(y-truth)
  ax.plot(x,err,color=COL[2],label='190 uniformly placed hinges')
  for r in rows:
   if r['function']==fn and r['architecture']=='shallow'and r['seed']==11:
    a=data_for(r);ax.plot(a['test_x'].ravel(),abs(a['test_prediction']-a['test_y']).ravel(),color=COL[0],alpha=.85,label='190 learned hinges / Adam seed 11')
  ax.set_yscale('log');ax.set_ylim(1e-9,1);ax.set_title(fn+': 571 parameters in both networks');ax.set_xlabel('x');ax.set_ylabel('absolute error');ax.legend()
  construction571.append({'function':fn,'neurons':190,'parameters':571,'max_error_on_16385_grid':float(max(err)),'grid_mse':float(np.mean(err**2)),'source_values':'target evaluated at 191 knots j/190','interpolation_error_bound':1/(4*190**2)if fn=='square'else (4*np.pi)**2/(8*190**2)})
 savefig(fig,'19-constructed-and-learned')
 fig,axes=plt.subplots(2,1,figsize=(10,8))
 for ax,fn in zip(axes,['square','cos4pi']):
  for ai,arch in enumerate(ARCHS):
   rr=next(r for r in ref if r['function']==fn and r['architecture']==arch and r['seed']==11)
   ax.semilogy([q['outer_step']for q in rr['accepted']],[q['train_mse']for q in rr['accepted']],'o-',color=COL[ai],label=LABEL[ai])
  ax.set_title(fn+' / seed 11 / accepted L-BFGS states');ax.set_xlabel('outer step (at most 50 L-BFGS iterations)');ax.set_ylabel('training MSE');ax.legend()
 savefig(fig,'20-refinement-trajectory')
 details={'figures':manifest,'knots':knot_records,'constructed_571':construction571,'replay':[],'aggregates':[]}
 for stage,rs,refined in [('adam',rows,False),('refined',ref,True)]:
  for r in rs:
   a=data_for(r,refined);y=a['test_x'].astype(np.float64)
   layer_indices=sorted(int(k.split('_',1)[1].split('.')[0])for k in a.files if k.startswith('best_')and k.endswith('.weight'))
   for j,i in enumerate(layer_indices):
    y=y@a[f'best_{i}.weight'].astype(np.float64).T+a[f'best_{i}.bias'].astype(np.float64)
    if j<len(layer_indices)-1:y=np.maximum(y,0)
   details['replay'].append({'stage':stage,'function':r['function'],'architecture':r['architecture'],'seed':r['seed'],'values':int(y.size),'max_abs_difference':float(np.max(abs(y-a['test_prediction'])))})
  for fn in ['square','cos4pi']:
   for arch in ARCHS:
    rr=[r for r in rs if r['function']==fn and r['architecture']==arch]
    details['aggregates'].append({'stage':stage,'function':fn,'architecture':arch,'test_mse_mean':float(np.mean([r['held_out_grid_mse']for r in rr])),'test_mse_min':min(r['held_out_grid_mse']for r in rr),'test_mse_max':max(r['held_out_grid_mse']for r in rr),'dense_max_error_mean':float(np.mean([r['dense_grid_max_error']for r in rr]))})
 (OUT/'figure-manifest.json').write_text(json.dumps(details,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(json.dumps(details,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
