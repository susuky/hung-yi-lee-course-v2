from pathlib import Path
import json,math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
plt.rcParams.update({'font.family':['Microsoft JhengHei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':11,'figure.dpi':130,'savefig.dpi':150,'axes.spines.top':False,'axes.spines.right':False})
BLUE='#007f99';ORANGE='#c15c16';RED='#b13d55';GRAY='#5f6971'
def finish(fig,title):
 fig.suptitle(title,fontsize=15,fontweight='bold');fig.tight_layout(rect=[0,0,1,.94]);return fig
def draw(key,c,r):
 out=[]
 if key=='A01':
  fig,ax=plt.subplots(figsize=(8,4.2));x=np.arange(len(r['rows']));w=.25
  ax.bar(x-w,[z['fixed_training_error']['value']for z in r['rows']],w,label='固定 h 的訓練誤差',color=GRAY)
  ax.bar(x,[z['selected_training_error']['value']for z in r['rows']],w,label='依資料選 h 的訓練誤差',color=BLUE)
  ax.bar(x+w,[z['selected_true_error']['value']for z in r['rows']],w,label='依資料選 h 的真實誤差',color=ORANGE)
  ax.set_xticks(x,[','.join(map(str,z['sample']))for z in r['rows']]);ax.set_xlabel('這次抽到的資料索引');ax.set_ylabel('錯誤率');ax.set_ylim(0,1.05);ax.legend(loc='upper left',fontsize=9);ax.scatter(x,np.zeros(len(x)),color=BLUE,marker='_',s=120,zorder=5)
  out.append(('selection-bias',finish(fig,'相同資料被用來挑模型，訓練平均會偏樂觀')))
 if key=='A02':
  fig,ax=plt.subplots(figsize=(6.6,5.2));t=c['target'];b=[[v['value']for v in z]for z in r['closure']]
  ax.add_patch(Rectangle((t[0][0],t[1][0]),t[0][1]-t[0][0],t[1][1]-t[1][0],facecolor='#e7eef1',edgecolor=BLUE,ls='--',lw=2,label='真正的正例區域'))
  ax.add_patch(Rectangle((b[0][0],b[1][0]),b[0][1]-b[0][0],b[1][1]-b[1][0],facecolor='#bae4da',edgecolor='#2c7b5b',lw=2,label='包住正例的最小矩形'))
  for pts,color,marker,label in [(c['positive'],BLUE,'o','訓練正例'),(c['negative'],RED,'x','訓練負例')]:
   xy=np.array(pts);ax.scatter(xy[:,0],xy[:,1],c=color,marker=marker,s=55,label=label,zorder=4)
  ax.set(xlim=(0,1),ylim=(0,1),xlabel=r'$x_1$',ylabel=r'$x_2$',aspect='equal');ax.legend(loc='upper left',bbox_to_anchor=(1.01,1));ax.set_title('真實錯誤率 = '+format(r['true_error_under_unit_square_uniform']['value'],'.4g')+'；訓練錯誤率 = 0',fontsize=12)
  out.append(('rectangle-closure',finish(fig,'只靠正例，收出一個完全一致的矩形')))
  fig,axes=plt.subplots(1,2,figsize=(10,4.8));ax=axes[0];vx=r['vertical_strip_width']['value'];hy=r['horizontal_strip_height']['value'];x0,x1=t[0];y0,y1=t[1]
  ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor=BLUE,lw=2))
  for args,col in [((x0,y0,vx,y1-y0),ORANGE),((x1-vx,y0,vx,y1-y0),ORANGE),((x0,y0,x1-x0,hy),BLUE),((x0,y1-hy,x1-x0,hy),BLUE)]:ax.add_patch(Rectangle(args[:2],args[2],args[3],facecolor=col,alpha=.35))
  ax.set(xlim=(0,1),ylim=(0,1),aspect='equal',xlabel=r'$x_1$',ylabel=r'$x_2$');ax.set_title('每條邊帶的機率質量 = ε/4')
  ax=axes[1];w=np.array(c['atom_weights']);ax.imshow(w.T,origin='lower',cmap='Blues',vmin=0,vmax=w.max())
  for i in range(3):
   for j in range(3):ax.text(i,j,format(w[i,j],'.2f'),ha='center',va='center',color='white'if w[i,j]>.17 else'#14252b')
  ax.set_xticks(range(3),c['atom_coordinates']);ax.set_yticks(range(3),c['atom_coordinates']);ax.set(xlabel='x 座標',ylabel='y 座標');ax.set_title('原子分布：'+r'$V=[0,1]^2$')
  out.append(('rectangle-strips-atoms',finish(fig,'連續分布與有質量跳躍的分布，都能用邊帶證明')))
 if key=='A03':
  fig,ax=plt.subplots(figsize=(8,4.5));ms=[z['m']for z in r['rows']]
  ax.plot(ms,[z['true_risk']['value']for z in r['rows']],'o-',color=BLUE,label='這條樣本路徑的真實錯誤率')
  ax.plot(ms,[z['raw_consistent_bound']for z in r['rows']],'s--',color=ORANGE,label='信心界限 ln(|H|/δ) / m')
  ax.axhline(1,color=GRAY,ls=':',lw=1,label='錯誤率的自然上限 1');ax.set_xscale('log');ax.set_xticks(ms,[str(m)for m in ms]);ax.set(xlabel='訓練樣本數 m（對數刻度）',ylabel='錯誤率或界限');ax.legend(fontsize=10)
  out.append(('taipei-threshold',finish(fig,'模型碰到關鍵樓層才改善，界限則隨 m 持續縮小')))
 if key=='A06':
  if len(c['labels'])==2:
   fig,axs=plt.subplots(1,3,figsize=(11,4))
   for ax,(name,rs)in zip(axs,r['families'].items()):
    v=np.array(rs['vectors']);ax.scatter(v[:,0],v[:,1],s=70,c=BLUE);ax.set(xlim=(-.15,1.15),ylim=(-.15,1.15),aspect='equal',xlabel=r'$g(z_1)$',ylabel=r'$g(z_2)$')
    if len(v)==2:ax.plot(v[:,0],v[:,1],color=BLUE)
    if len(v)==4:ax.add_patch(Rectangle((0,0),1,1,fill=False,edgecolor=BLUE,lw=1.4))
    ax.set_title(name+'\n'+r'$\widehat{\mathcal{R}} = '+rs['empirical_rademacher']['exact']+'$')
    ax.annotate('',(.9,.9),(.5,.5),arrowprops={'arrowstyle':'->','color':ORANGE});ax.annotate('',(.9,.1),(.5,.5),arrowprops={'arrowstyle':'->','color':ORANGE})
   out.append(('rademacher-geometry',finish(fig,'函數在兩筆資料上的輸出，形成可朝不同方向挑選的集合')))
  else:
   fig,ax=plt.subplots(figsize=(8,4));names=list(r['families']);ax.bar(names,[r['families'][n]['empirical_rademacher']['value']for n in names],color=[GRAY,ORANGE,BLUE]);ax.set_ylabel('精確列舉 8 種符號的平均最大內積');ax.set_ylim(0,.6)
   out.append(('rademacher-geometry',finish(fig,'三筆資料：把全部 8 種隨機正負號算完')))
 if key=='A07':
  fig,ax=plt.subplots(figsize=(8,4.5));x=np.linspace(-1.5,2,500);rho=c['rho']
  ax.plot(x,np.maximum(0,1-x/rho),'--',c=ORANGE,label='ordinary hinge');ax.plot(x,np.minimum(1,np.maximum(0,1-x/rho)),c=BLUE,lw=2.5,label='bounded ramp');ax.step(x,(x<=0).astype(int),where='post',c=RED,label='以 margin ≤ 0 計錯的 0–1 loss')
  ax.axvline(rho,c=GRAY,ls=':');ax.text(rho+.04,1.9,'ρ = '+str(rho));ax.set(xlabel='真類別分數 − 最強競爭類別分數',ylabel='loss',ylim=(-.08,max(2.5,1+1.5/rho+.1)));ax.legend(fontsize=10)
  out.append(('margin-loss',finish(fig,'投影片的藍線在 1 截平：負 margin 的兩種 loss 在這裡分開')))
 if key=='A08':
  fig,axs=plt.subplots(1,2,figsize=(10.5,4.5));a=r['sample_size_curve'];ax=axs[0]
  for k,label,color in [('frobenius_B_bound','Frobenius',BLUE),('mixed_B_bound',r'max row $\ell_1$',ORANGE)]:ax.loglog([v['m']for v in a],[v[k]for v in a],'o-',label=label,c=color)
  ax.set(xlabel='m',ylabel='Rademacher 上界');ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value,pos:format(value,'.3g')));ax.legend();ax=axs[1];a=r['fixed_norm_depth_curve'];ax.plot([z['d']for z in a],[z['frobenius_B_bound']for z in a],'o-',color=BLUE);ax.set(xlabel='深度 d',ylabel='Frobenius 版本上界');ax.set_title('固定 norm 乘積，只改深度因子',fontsize=11)
  out.append(('network-norm-bounds',finish(fig,'樣本數、深度與各層 norm 乘積，都在式子裡留下位置')))
 if key=='A09':
  tri=r['triangle'];fig,axs=plt.subplots(2,4,figsize=(10.6,5.7))
  pts=np.array(tri['points'],dtype=float);xmin,ymin=pts.min(axis=0)-.5;xmax,ymax=pts.max(axis=0)+.5
  for ax,z in zip(axs.flat,tri['labelings']):
   co=[v['value']for v in z['coefficients_w1_w2_b']]
   xx=np.linspace(xmin,xmax,120);yy=np.linspace(ymin,ymax,120);X,Y=np.meshgrid(xx,yy);Z=co[0]*X+co[1]*Y+co[2]
   ax.contourf(X,Y,Z,levels=[-1e8,0,1e8],colors=['#f8e2d5','#d6edf0'],alpha=.8)
   if Z.min()<0<Z.max():ax.contour(X,Y,Z,levels=[0],colors=[GRAY],linewidths=1.5)
   for j,((x,y),lab)in enumerate(zip(pts,z['labels'])):ax.scatter(x,y,c=BLUE if lab==1 else ORANGE,marker='o'if lab==1 else's',s=48,zorder=4);ax.text(x+.07,y+.07,str(j),fontsize=9)
   ax.set(xlim=(xmin,xmax),ylim=(ymin,ymax),aspect='equal');ax.set_title(' '.join('+'if y==1 else'−'for y in z['labels']));ax.set_xticks([]);ax.set_yticks([])
  out.append(('vc-three-points',finish(fig,'三個非共線點：8 種標記都有一條可用的直線')))
  quad=r['quadrilateral'];bad=[z for z in quad['labelings']if not z['separable']];fig,axs=plt.subplots(1,2,figsize=(8,4.1));pts=np.array(quad['points'],dtype=float)
  for ax,z in zip(axs,bad):
   for lab,col in [(1,BLUE),(-1,ORANGE)]:
    sub=pts[np.array(z['labels'])==lab];ax.plot(sub[:,0],sub[:,1],color=col,lw=2);ax.scatter(sub[:,0],sub[:,1],c=col,marker='o'if lab==1 else's',s=65)
   for i,(x,y)in enumerate(pts):ax.text(x+.06,y+.06,str(i))
   ax.set(aspect='equal',xlim=(pts[:,0].min()-.25,pts[:,0].max()+.4),ylim=(pts[:,1].min()-.25,pts[:,1].max()+.4));ax.set_title(' '.join('+'if y==1 else'−'for y in z['labels']))
  out.append(('vc-four-points',finish(fig,'四個凸四邊形頂點：兩種交錯標記的同類連線相交')))
 if key=='A10':
  rows=r['rows'];ms=[x['m']for x in rows];fig,axs=plt.subplots(1,2,figsize=(10.5,4.5));ax=axs[0]
  for k,label,col in [('threshold_growth','1D threshold',GRAY),('interval_growth','1D interval',ORANGE),('affine_plane_general_position_growth','2D affine',BLUE)]:ax.plot(ms,[math.log2(x[k])for x in rows],'o-',label=label,c=col)
  ax.set_xscale('log');ax.set(xlabel='m',ylabel=r'$\log_2$（可實現的標記數）');ax.legend(fontsize=9)
  ax=axs[1];ax.plot(ms,[x['gap_bound_from_sauer']for x in rows],'o-',c=BLUE,label='Sauer + confidence');ax.plot(ms,[x['plane_exact_growth_gap_bound']for x in rows],'s--',c=ORANGE,label='平面精確 growth + confidence');ax.axhline(1,c=GRAY,ls=':');ax.set_xscale('log');ax.set(xlabel='m',ylabel='真實 − 訓練誤差的上界');ax.legend(fontsize=9)
  out.append(('growth-vc',finish(fig,'先數有限資料上的標記，再把 growth 放回泛化界限')))
 return out
