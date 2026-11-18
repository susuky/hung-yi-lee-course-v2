"""Numerical companions for Theory 2-1: every plotted value is computed here."""
from pathlib import Path
import json,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image
from stationary_points2018 import data,forward,derivatives
OUT=Path('experiments/output/stationary-points-2018')
FIG=Path('assets/experiments/stationary-points-2018')
FIG.mkdir(parents=True,exist_ok=True)
FONT=Path('C:/Windows/Fonts/msjh.ttc')
if FONT.exists():
 font_manager.fontManager.addfont(str(FONT))
 plt.rcParams['font.family']=['DejaVu Sans',font_manager.FontProperties(fname=str(FONT)).get_name()]
 plt.rcParams['mathtext.fontset']='dejavusans'
plt.rcParams.update({'font.size':12,'axes.titlesize':15,'axes.labelsize':12,'figure.dpi':120,'axes.unicode_minus':False,'savefig.facecolor':'white'})
COLORS=['#155f8b','#d46a20','#5f8f3e','#955fa1','#ca4666','#318c85','#7b6c4c','#6b76b7']
arrays={};records={};figures=[]
def save(fig,name):
 fig.savefig(FIG/(name+'.png'),dpi=130,bbox_inches='tight')
 with Image.open(FIG/(name+'.png')) as im:
  im.convert('RGB').save(FIG/(name+'.webp'),'WEBP',quality=94)
  figures.append({'id':name,'path':str(FIG/(name+'.webp')).replace('\\','/'),'width':im.width,'height':im.height})
 plt.close(fig)
def grid(ax):
 ax.grid(alpha=.18);ax.spines[['top','right']].set_visible(False)
def execute():
 x,y=data()
 # Exact parameter permutation, with a strict Jensen counterexample.
 a=np.array([1.,-1.,0.,0.,0.,0.,1.,-1.,0.,0.])
 b=np.array([-1.,1.,0.,0.,0.,0.,-1.,1.,0.,0.])
 target=2*np.tanh(x);alphas=np.linspace(0,1,201)
 theta=(1-alphas[:,None])*a+alphas[:,None]*b
 losses=np.array([np.mean((forward(t,x)-target)**2) for t in theta])
 arrays.update(symmetry_x=x,symmetry_target=target,symmetry_alpha=alphas,symmetry_theta=theta,symmetry_loss=losses)
 records['symmetry']={'theta_a':a.tolist(),'theta_b':b.tolist(),'endpoint_losses':[float(losses[0]),float(losses[-1])],'midpoint_loss':float(losses[100]),'max_output_difference':float(np.max(np.abs(forward(a,x)-forward(b,x))))}
 fig,axs=plt.subplots(1,2,figsize=(13,4.7))
 axs[0].plot(x,target,label='θA 與 θB：2 tanh(x)',color=COLORS[0],lw=2.6);axs[0].plot(x,forward((a+b)/2,x),'--',label='參數中點：輸出 0',color=COLORS[1],lw=2.2)
 axs[0].set(xlabel='輸入 x',ylabel='網路輸出',title='交換兩個隱藏單元，輸出相同');axs[0].legend()
 axs[1].plot(alphas,losses,color=COLORS[1],lw=2.5);axs[1].scatter([0,.5,1],[losses[0],losses[100],losses[-1]],color='black')
 axs[1].set(xlabel='α：θ(α) = (1−α)θA + αθB',ylabel='MSE',title=f'兩端為 0；中點為 {losses[100]:.6f}')
 for ax in axs:grid(ax)
 save(fig,'permutation-midpoint')
 # First and second order local approximations.
 z=np.linspace(-.5,2.5,601);z0=1.;f=lambda u:np.sin(u)+.1*u**4
 f0=f(z0);g0=np.cos(z0)+.4*z0**3;h0=-np.sin(z0)+1.2*z0**2
 linear=f0+g0*(z-z0);quadratic=linear+.5*h0*(z-z0)**2
 arrays.update(taylor_x=z,taylor_exact=f(z),taylor_linear=linear,taylor_quadratic=quadratic)
 records['taylor']={'x0':z0,'f0':float(f0),'gradient':float(g0),'hessian':float(h0),'probes':[{'delta':d,'exact':float(f(z0+d)),'linear':float(f0+g0*d),'quadratic':float(f0+g0*d+.5*h0*d*d)} for d in [.1,.5,1.]]}
 fig,axs=plt.subplots(1,2,figsize=(13,4.7))
 axs[0].plot(z,f(z),label='f(x) = sin(x) + 0.1x⁴',color='black',lw=2.5);axs[0].plot(z,linear,label='一次近似',ls='--',color=COLORS[1]);axs[0].plot(z,quadratic,label='二次近似',color=COLORS[0]);axs[0].scatter([z0],[f0],color='black')
 axs[0].set(xlabel='x',ylabel='函數值',title='以 x₀ = 1 為中心');axs[0].legend()
 axs[1].plot(z,np.abs(f(z)-linear),label='一次近似誤差',color=COLORS[1]);axs[1].plot(z,np.abs(f(z)-quadratic),label='二次近似誤差',color=COLORS[0]);axs[1].set(xlabel='x',ylabel='絕對誤差',title='離展開點越遠，重新量誤差');axs[1].legend()
 for ax in axs:grid(ax)
 save(fig,'taylor-approximation')
 # Same gradient, three curvatures.
 d=np.linspace(-1,1,301);fig,axs=plt.subplots(1,3,figsize=(13,4))
 for ax,h,c in zip(axs,[-2,0,2],COLORS):
  val=1+d+.5*h*d*d;ax.plot(d,1+d,'--',color='#888',label='只有斜率');ax.plot(d,val,color=c,lw=2.5,label=f'二階導數 {h}')
  ax.scatter([0],[1],color='black');ax.set(xlabel='位移 δ',ylabel='f(x₀ + δ)',title=f'g = 1，H = {h}');ax.legend();grid(ax)
  arrays[f'curvature_{h}']=val
 arrays['curvature_delta']=d;save(fig,'same-gradient-three-curvatures')
 # A rotated positive definite quadratic.
 angle=np.pi/6;Q=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
 H=Q@np.diag([.5,8.])@Q.T;center=np.array([.6,-.4]);start=np.array([-2.,2.])
 path=[start.copy()]
 for k in range(35):path.append(path[-1]-.22*(H@(path[-1]-center)))
 path=np.array(path);npstep=start-np.linalg.solve(H,H@(start-center))
 qloss=lambda p:.5*np.einsum('...i,ij,...j->...',p-center,H,p-center)
 arrays.update(quadratic_H=H,quadratic_center=center,quadratic_gd_path=path,quadratic_gd_loss=qloss(path),quadratic_newton=npstep)
 records['quadratic']={'H':H.tolist(),'eigenvalues':[.5,8.],'condition_number':16.,'start':start.tolist(),'center':center.tolist(),'gd_lr':.22,'gd_steps':35,'gd_final_loss':float(qloss(path[-1])),'newton_point':npstep.tolist(),'newton_loss':float(qloss(npstep))}
 xx,yy=np.meshgrid(np.linspace(-2.3,2.1,251),np.linspace(-2,2.3,251));zz=qloss(np.stack([xx,yy],axis=-1))
 fig,axs=plt.subplots(1,2,figsize=(13,5))
 axs[0].contour(xx,yy,zz,levels=[.02,.1,.4,1,3,8,15,25,40],colors='#a5b8c7');axs[0].plot(*path.T,'o-',ms=3,color=COLORS[0],label='GD：35 步');axs[0].plot([start[0],npstep[0]],[start[1],npstep[1]],'s--',color=COLORS[1],label='Newton：1 步');axs[0].scatter(*center,s=140,marker='*',c='black')
 axs[0].set(xlabel='θ₁',ylabel='θ₂',title='曲率 0.5 與 8，旋轉 30°',aspect='equal');axs[0].legend()
 axs[1].semilogy(np.arange(36),qloss(path),color=COLORS[0],lw=2,label='GD loss');axs[1].set(xlabel='更新次數',ylabel='loss（對數刻度）',title='Newton 一步到中心，loss 約為 0');grid(axs[1]);save(fig,'quadratic-newton-gd')
 # Degenerate Hessians with different higher-order terms.
 u=np.linspace(-.8,.8,181);xx,yy=np.meshgrid(u,u)
 funcs=[('x² + y⁴',xx**2+yy**4),('x² − y⁴',xx**2-yy**4),('−x⁴ − y⁴',-xx**4-yy**4),('x⁴ + y⁴',xx**4+yy**4),('x³ − 3xy²',xx**3-3*xx*yy**2),('常數 0',np.zeros_like(xx))]
 fig,axs=plt.subplots(2,3,figsize=(13,8.1))
 for ax,(label,zv) in zip(axs.flat,funcs):
  bound=max(float(np.max(np.abs(zv))),.01);im=ax.contourf(xx,yy,zv,levels=np.linspace(-bound,bound,19),cmap='RdBu_r')
  if np.min(zv)<0<np.max(zv):ax.contour(xx,yy,zv,levels=[0],colors='black',linewidths=.8)
  ax.scatter([0],[0],c='black',s=22);ax.set(title=label,xlabel='x',ylabel='y',aspect='equal');fig.colorbar(im,ax=ax,shrink=.7)
 arrays.update(degenerate_grid=u,degenerate_values=np.array([z for _,z in funcs]))
 records['degenerate']=[{'function':name,'hessian_origin':([[2,0],[0,0]] if i<2 else [[0,0],[0,0]]),'classification':['strict minimum','saddle','strict maximum','strict minimum','saddle','constant; non-strict minimum and maximum'][i]} for i,(name,_) in enumerate(funcs)]
 fig.suptitle('同一個原點 Hessian，可以遇到不同高階形狀',y=1.01);fig.tight_layout();save(fig,'degenerate-examples')
 # Monkey saddle has six alternating angular sectors.
 phi=np.linspace(0,2*np.pi,721);r=.7;mp=r**3*np.cos(3*phi)
 arrays.update(monkey_phi=phi,monkey_ring_value=mp)
 fig=plt.figure(figsize=(13,5.1));ax=fig.add_subplot(121,projection='3d');ax.plot_surface(xx,yy,xx**3-3*xx*yy**2,cmap='RdBu_r',rstride=3,cstride=3,alpha=.85)
 ax.set(xlabel='x',ylabel='y',zlabel='f(x,y)',title='Monkey saddle：x³ − 3xy²')
 ax2=fig.add_subplot(122);ax2.plot(phi/np.pi,mp,color=COLORS[0],lw=2.4);ax2.axhline(0,color='#888');ax2.fill_between(phi/np.pi,mp,0,where=mp<0,alpha=.25,color=COLORS[0]);ax2.set(xlabel='角度 φ / π',ylabel='f(r cos φ, r sin φ)',title='固定 r = 0.7，三次上升、三次下降');grid(ax2);save(fig,'monkey-saddle')
 # Bounded double-well: compare exactly on stable axis, tiny displacement, Newton.
 def well(p):x,y=p[...,0],p[...,1];return .25*x**4-.5*x*x+.5*y*y
 def wg(p):return np.array([p[0]**3-p[0],p[1]])
 wp={}
 for name,x0 in [('gd_exact_axis',0.),('gd_tiny_displacement',1e-6),('newton_tiny_displacement',1e-6)]:
  p=np.array([x0,1.]);seq=[p.copy()]
  for k in range(260):
   if name.startswith('newton'):p=p-np.linalg.solve(np.diag([3*p[0]**2-1,1]),wg(p))
   else:p=p-.1*wg(p)
   seq.append(p.copy())
  seq=np.array(seq);gn=np.array([np.linalg.norm(wg(p)) for p in seq]);ll=well(seq)
  arrays[name+'_theta']=seq;arrays[name+'_loss']=ll;arrays[name+'_gradient_norm']=gn
  wp[name]={'initial':seq[0].tolist(),'final':seq[-1].tolist(),'final_loss':float(ll[-1]),'final_gradient_norm':float(gn[-1]),'min_gradient_before_step100':float(gn[:100].min()),'min_gradient_step_before100':int(gn[:100].argmin())}
 records['double_well']={'function':'x^4/4-x^2/2+y^2/2','gd_lr':.1,'updates':260,'paths':wp}
 fig,axs=plt.subplots(1,3,figsize=(15,4.7))
 labels=['GD：x₀ = 0','GD：x₀ = 10⁻⁶','Newton：x₀ = 10⁻⁶']
 for (name,rec),label,c in zip(wp.items(),labels,COLORS):
  path=arrays[name+'_theta'];axs[0].plot(path[:,0],path[:,1],color=c,label=label,lw=2)
  axs[1].plot(arrays[name+'_loss'],color=c,label=label,lw=2)
  gn=arrays[name+'_gradient_norm'];axs[2].semilogy(np.arange(len(gn))[gn>0],gn[gn>0],color=c,label=label,lw=2)
 axs[0].set(xlabel='x',ylabel='y',title='原點是鞍點；(±1,0) 是極小值');axs[0].scatter([0,1,-1],[0,0,0],c='black',s=25)
 axs[1].set(xlabel='更新次數',ylabel='loss',title='偏離軸線的 GD 走到 −0.25')
 axs[2].set(xlabel='更新次數',ylabel='梯度範數（對數）',title='先變小、再變大、最後再下降')
 for ax in axs:grid(ax);ax.legend(fontsize=10)
 save(fig,'approach-and-escape')
 # Positive eigenvalue count vs angular probability.
 phi2=np.linspace(0,2*np.pi,20000,endpoint=False);directions=np.c_[np.cos(phi2),np.sin(phi2)];rh=np.diag([-.02,2.])
 change=.5*np.einsum('bi,ij,bj->b',directions,rh,directions);exact=1-2*np.arctan(.1)/np.pi
 arrays.update(ratio_angles=phi2,ratio_change=change,ratio_H=rh)
 records['two_ratios']={'H':rh.tolist(),'eigen_positive_fraction':.5,'uniform_direction_higher_fraction_exact':float(exact),'uniform_angle_grid_higher_fraction':float(np.mean(change>0)),'directions':len(phi2)}
 fig,axs=plt.subplots(1,2,figsize=(13,4.8))
 axs[0].scatter(directions[::10,0],directions[::10,1],c=np.where(change[::10]>0,COLORS[0],COLORS[1]),s=10);axs[0].arrow(0,0,1,0,width=.009,color=COLORS[1],length_includes_head=True);axs[0].arrow(0,0,0,1,width=.009,color=COLORS[0],length_includes_head=True)
 axs[0].set(xlabel='x 方向分量',ylabel='y 方向分量',title='負曲率 −0.02；正曲率 2',aspect='equal')
 axs[1].bar(['正特徵值比例','均勻方向上升比例'],[.5,exact],color=COLORS[:2],width=.55);axs[1].set(ylim=(0,1.08),ylabel='比例',title='一個數方向數量，一個數角度範圍')
 for i,val in enumerate([.5,exact]):axs[1].text(i,val+.025,f'{val:.4%}',ha='center',fontsize=16)
 grid(axs[1]);save(fig,'two-minimal-ratios')
 # Norm minimization can have nonzero gradient.
 z=np.linspace(-1.2,1.2,401);fv=z**3+z;gv=3*z*z+1;qv=.5*gv*gv
 arrays.update(normtrap_x=z,normtrap_f=fv,normtrap_gradient=gv,normtrap_objective=qv)
 records['gradient_norm_trap']={'function':'x^3+x','gradient_at_zero':1.,'hessian_at_zero':0.,'norm_objective_at_zero':.5,'norm_objective_derivative_at_zero':0.}
 fig,axs=plt.subplots(1,2,figsize=(13,4.5))
 axs[0].plot(z,fv,color=COLORS[0],label='f(x) = x³ + x');axs[0].plot(z,z,'--',color=COLORS[1],label='原點切線：斜率 1');axs[0].set(xlabel='x',ylabel='f(x)',title='原函數持續上升');axs[0].legend()
 axs[1].plot(z,qv,color=COLORS[1],lw=2.5);axs[1].scatter([0],[.5],color='black');axs[1].set(xlabel='x',ylabel='q(x) = ½[f′(x)]²',title='q 在 0 最小；f′(0) = 1')
 for ax in axs:grid(ax)
 save(fig,'gradient-norm-trap')
 # Full 100-run outputs.
 result=json.loads((OUT/'results.json').read_text('utf-8'));runs=result['runs'];loaded=[np.load(OUT/f'run-{i:03}.npz') for i in range(len(runs))]
 L=np.array([r['refined_loss'] for r in runs]);G=np.array([r['refined_grad_norm'] for r in runs]);pos=np.array([r['positive_ratio_tolerant'] for r in runs]);raw=np.array([r['positive_ratio_raw'] for r in runs]);neg=np.array([r['negative'] for r in runs])
 stats={'runs':len(runs),'near_1e-6':int((G<=1e-6).sum()),'near_1e-5':int((G<=1e-5).sum()),'negative_eigen_runs':int((neg>0).sum()),'refined_loss_min_median_max':np.quantile(L,[0,.5,1]).tolist(),'gradient_min_median_max':np.quantile(G,[0,.5,1]).tolist(),'positive_ratio_counts':{str(k):int((pos==k).sum()) for k in np.unique(pos)},'refinement_status_counts':{str(k):sum(r['least_squares']['status']==k for r in runs) for k in set(r['least_squares']['status'] for r in runs)},'total_refine_evaluations':result['total_refine_function_evaluations']}
 records['training_summary']=stats
 fig,axs=plt.subplots(2,2,figsize=(13,8))
 for seed in range(4):
  a=loaded[seed];axs[0,0].semilogy(a['loss_adam'],color=COLORS[seed],label=f'seed {seed}');axs[1,0].semilogy(a['gradient_norm_adam'],color=COLORS[seed],label=f'seed {seed}')
  axs[0,1].semilogy(a['loss_refine_queries'],color=COLORS[seed],label=f'seed {seed}');axs[1,1].semilogy(np.linalg.norm(a['gradient_refine_queries'],axis=1),color=COLORS[seed],label=f'seed {seed}')
 for ax in axs[:,0]:ax.set_xlabel('Adam 更新次數')
 for ax in axs[:,1]:ax.set_xlabel('梯度殘差函數評估次序')
 axs[0,0].set(title='第一階段：降低 MSE',ylabel='MSE（對數）');axs[0,1].set(title='第二階段：最小化 ½‖∇L‖²',ylabel='MSE（對數）')
 axs[1,0].set_ylabel('‖∇L‖（對數）');axs[1,1].set_ylabel('‖∇L‖（對數）');axs[1,1].axhline(1e-6,ls='--',color='black',label='10⁻⁶')
 for ax in axs.flat:grid(ax);ax.legend(fontsize=10)
 fig.tight_layout();save(fig,'training-and-refinement')
 fig,axs=plt.subplots(1,2,figsize=(13,5))
 sc=axs[0].scatter(pos,L,c=np.log10(G),cmap='viridis',s=35,alpha=.8);axs[0].set(xlabel='正特徵值比例（含數值容差）',ylabel='MSE（對數）',yscale='log',title='100 次完整保留');fig.colorbar(sc,ax=axs[0],label='log₁₀ ‖∇L‖')
 axs[1].scatter(np.arange(len(runs)),G,c=np.where(G<=1e-6,COLORS[0],COLORS[1]),s=30);axs[1].axhline(1e-6,color='black',ls='--');axs[1].set(xlabel='seed',ylabel='‖∇L‖（對數）',yscale='log',title=f'{stats["near_1e-6"]}/100 達到 10⁻⁶')
 for ax in axs:grid(ax)
 save(fig,'hundred-candidates')
 pert=np.load(OUT/'perturbations.npz');higher=(pert['losses']>L[:,None,None]).mean(axis=2)
 fig,axs=plt.subplots(1,3,figsize=(15,4.6),sharey=True)
 for j,ax in enumerate(axs):
  ax.scatter(pos,higher[:,j],c=np.log10(G),cmap='viridis',s=28);ax.plot([0,1],[0,1],':',c='#777');ax.set(xlabel='正特徵值比例',ylabel='擾動後 loss 上升比例' if j==0 else '',xlim=(.3,1.03),ylim=(.45,1.03),title=f'半徑 {pert["radii"][j]:g}；4096 個方向');grid(ax)
 save(fig,'network-perturbation-ratios')
 # Fit one PCA for all eight trajectories in each chosen parameter space.
 fig,axs=plt.subplots(1,2,figsize=(13,5.5))
 for j,(inds,name) in enumerate([(np.arange(6),'第一層的 6 個參數'),(np.arange(10),'全部 10 個參數')]):
  mats=[a['theta_adam'][:,inds] for a in loaded[:8]];flat=np.concatenate(mats);mean=flat.mean(axis=0);U,S,Vt=np.linalg.svd(flat-mean,full_matrices=False);coords=(flat-mean)@Vt[:2].T;variance=S*S/np.sum(S*S)
  arrays[f'pca_{j}_mean']=mean;arrays[f'pca_{j}_components']=Vt[:2];arrays[f'pca_{j}_coordinates']=coords;arrays[f'pca_{j}_variance']=variance
  records[f'pca_{j}']={'parameter_indices':inds.tolist(),'seeds':list(range(8)),'points_per_seed':len(mats[0]),'explained_variance_first2':variance[:2].tolist(),'fit':'one PCA fit on all eight full trajectories'}
  k=0
  for seed,m in enumerate(mats):
   z=coords[k:k+len(m)];k+=len(m);axs[j].plot(*z.T,color=COLORS[seed],lw=1.5,label=f'seed {seed}');axs[j].scatter(*z[0],marker='o',s=22,color=COLORS[seed]);axs[j].scatter(*z[-1],marker='x',s=48,color=COLORS[seed])
  axs[j].set(xlabel=f'PC1（{variance[0]:.1%}）',ylabel=f'PC2（{variance[1]:.1%}）',title=name);axs[j].legend(ncol=2,fontsize=9);grid(axs[j])
 save(fig,'eight-trajectories-pca')
 fig,axs=plt.subplots(1,2,figsize=(13,4.8))
 for seed,a in enumerate(loaded[:8]):
  axs[0].plot(x,a['prediction_final'],color=COLORS[seed],alpha=.75,label=f'seed {seed}');axs[1].plot(x,a['prediction_final']-y,color=COLORS[seed],label=f'seed {seed}')
 axs[0].scatter(x,y,s=15,color='black',label='sin(πx) 資料');axs[0].set(xlabel='x',ylabel='預測',title='前 8 組的最後預測');axs[1].set(xlabel='x',ylabel='預測 − 目標',title='放大後看到剩下的誤差');axs[1].axhline(0,c='#777',lw=.7)
 for ax in axs:grid(ax);ax.legend(ncol=3,fontsize=8)
 save(fig,'eight-final-predictions')
 fig,axs=plt.subplots(1,3,figsize=(15,4.5))
 for ax,seed in zip(axs,[0,2,43]):
  ev=loaded[seed]['eigenvalues_final'];tol=runs[seed]['eigen_tolerance'];ax.bar(np.arange(1,11),ev,color=[COLORS[0] if v>tol else COLORS[1] if v < -tol else '#8e8e8e' for v in ev]);ax.set_yscale('symlog',linthresh=tol);ax.set_ylim(min(float(ev.min())*1.5,-2*tol),max(float(ev.max())*1.8,2*tol));ax.axhline(0,color='#666',lw=.7);ax.axhspan(-tol,tol,color='#ccc',alpha=.2);ax.set(xlabel='特徵值排序',ylabel='λ（近零區採線性刻度）',title=f'seed {seed}；‖g‖={G[seed]:.2g}');grid(ax)
  first_exp=int(np.ceil(np.log10(10*tol)));ticks=[0.]+[10.**k for k in range(first_exp,4,2) if 10.**k < float(ev.max())*1.8]
  if float(ev.min()) < -tol:ticks.append(-10.**int(np.floor(np.log10(abs(float(ev.min()))))))
  ax.set_yticks(sorted(ticks))
  if ax is not axs[0]:ax.set_ylabel('')
 fig.tight_layout(pad=1.2,w_pad=1.8)
 save(fig,'three-eigenspectra')
 # Resolve the concrete negative-curvature directions missed by random probes.
 selected=[r['seed'] for r in runs if r['negative']>0]
 offsets=np.linspace(-.1,.1,1001);probe_values=[];probe_vectors=[];probe_records=[]
 for seed in selected:
  a=loaded[seed];v=a['eigenvectors_final'][:,0];t=a['theta_final'];l0=runs[seed]['refined_loss']
  values=np.array([np.mean((forward(t+d*v,x)-y)**2) for d in offsets]);gp=float(a['gradient_final']@v);lam=float(a['eigenvalues_final'][0])
  probe_values.append(values);probe_vectors.append(v)
  probe_records.append({'seed':seed,'lambda_min':lam,'gradient_component':gp,'base_loss':l0,'minimum_probe_loss':float(values.min()),'minimum_offset':float(offsets[values.argmin()]),'lower_than_base_count':int((values<l0).sum()),'delta_at_minus_001':float(values[450]-l0),'delta_at_plus_001':float(values[550]-l0)})
 arrays['negative_probe_seeds']=np.array(selected);arrays['negative_probe_offsets']=offsets;arrays['negative_probe_loss']=np.array(probe_values);arrays['negative_probe_vectors']=np.array(probe_vectors);records['negative_curvature_probes']=probe_records
 seed=selected[0];a=loaded[seed];l0=runs[seed]['refined_loss'];gp=probe_records[0]['gradient_component'];lam=probe_records[0]['lambda_min'];dv=probe_values[0]-l0
 fig,axs=plt.subplots(1,2,figsize=(13,4.7))
 local=np.abs(offsets)<=.0060001
 ss=offsets[local];dd=dv[local]*1e9
 axs[0].plot(ss,dd,color=COLORS[0],label='直接重算 loss',lw=2.4);axs[0].scatter(offsets[np.argmin(dv)],dv.min()*1e9,color=COLORS[1],zorder=5,label='本次取樣最低點');axs[0].axhline(0,color='#888');axs[0].set(xlabel='沿最負特徵向量的位移 s',ylabel='Δloss × 10⁹',title=f'seed {seed}：放大窄小的下降區域');axs[0].legend()
 paired=.5*(probe_values[0]+probe_values[0][::-1])-l0
 axs[1].plot(ss,paired[local]*1e9,color=COLORS[0],label='左右 loss 平均 − 中心',lw=2.4);axs[1].plot(ss,.5*lam*ss**2*1e9,'--',color=COLORS[1],label='½ λ s²');axs[1].axhline(0,color='#888');axs[1].set(xlabel='位移 s',ylabel='平均 Δloss × 10⁹',title='局部二次項向下；高階項讓曲線轉回');axs[1].legend()
 for ax in axs:
  ax.set_xticks(np.array([-6,-3,0,3,6])*1e-3)
  grid(ax)
 save(fig,'negative-eigenvector-probe')
 np.savez_compressed(OUT/'mechanisms.npz',**arrays)
 records['figures']=figures
 (OUT/'mechanisms.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n','utf-8')
 print(json.dumps({'figures':len(figures),'training_summary':stats,'symmetry':records['symmetry'],'two_ratios':records['two_ratios']},ensure_ascii=False,indent=2),flush=True)
 return records
if __name__=='__main__':execute()
