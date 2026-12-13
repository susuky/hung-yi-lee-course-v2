"""Figures from the current explicit inputs and computed results."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from PIL import Image
plt.rcParams.update({'font.sans-serif':['Microsoft JhengHei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':11,'axes.titlesize':13,'axes.labelsize':11,'legend.fontsize':9,'figure.facecolor':'white','axes.spines.top':False,'axes.spines.right':False})
C=['#2563a6','#df6c3f','#35876b','#8b60a8','#b59122','#4c8fa3']
SPEC={
1:('activation-values-slopes','六種 activation 與局部斜率','six-activations-values-and-slopes'),
2:('relu-network-forward','兩層 ReLU 的逐層前傳','all-three-forward-passes'),
3:('deep-gradient-chains','深度、權重尺度與傳回梯度','nine-gradient-chains'),
6:('maxout-envelope','Maxout 的仿射分支與上包絡','maxout-intersections-and-active-pieces'),
7:('maxout-routing','Maxout winner 與梯度路徑','maxout-route-gradient-to-winner'),
11:('softmax-jacobian','Softmax 機率、Jacobian 與一次更新','softmax-jacobian'),
12:('softmax-loss-gradients','CE 與平方損失的完整 softmax 梯度','confidently-wrong-softmax-gradients'),
14:('pca-whitening','中心化、旋轉與 whitening','whitening-and-small-eigenvalues'),
15:('batchnorm-forward-backward','Batch normalization 前傳與反傳','batchnorm-mean-variance-backward'),
16:('quadratic-rates','三種 learning rate 的完整軌跡','three-rates-twelve-complete-updates'),
17:('adagrad-five-steps','梯度歷史進入 AdaGrad 分母','adagrad-five-steps-with-all-scalars'),
19:('sparse-logistic','八筆稀疏特徵的 AdaGrad 更新','sparse-logistic-all-eight-updates'),
20:('rare-feature-hinge','晚出現的特徵與累積 hinge loss','rare-feature-forty-rounds'),
21:('metric-projection','Mahalanobis 投影與 regret 界','metric-projection-all-candidates'),
22:('matrix-root-order','矩陣平方根與取對角的次序','diagonal-and-matrix-root-order'),
24:('curvature-steps','旋轉曲面上的三種位移','newton-diagonal-and-steepest-step'),
25:('momentum-nag','SGD、momentum 與 Nesterov','all-twelve-optimizer-states'),
26:('saddle-trajectories','鞍點附近的初值與速度','saddle-four-complete-trajectories'),
27:('beale-five-methods','Beale 函數的五條完整路徑','beale-all-forty-updates'),
28:('early-stopping','Validation 曲線、停止與恢復位置','eight-epochs-and-patience'),
29:('ensemble-probabilities','十模型的機率平均與投票','majority-vote-and-probability-average'),
30:('bilinear-rotations','同一影像的雙線性旋轉','both-rotated-images-all-pixels'),
31:('noise-expectation','四種輸入雜訊與平方損失期望','four-noise-states-and-exact-loss'),
32:('l2-gradient-parts','資料梯度與 L2 共同決定更新','l2-two-example-full-update'),
35:('dropout-mixtures','十六個遮罩與三種測試計算','three-ways-to-average-dropout-predictions'),
36:('nonlinear-expectation','先過 activation 與先平均','nonlinearity-changes-the-expectation'),
38:('dropout-gradient','遮罩期望梯度與縮放網路梯度','sixteen-gradients-and-the-expectation'),
40:('linear-dropout-penalty','線性 Dropout 的精確損失分解','dropout-linear-objective-and-gradients')}
def heat(fig,ax,a,title,prob=False,limits=None,annotate=True):
 a=np.asarray(a,dtype=float)
 if a.ndim==1:a=a[None,:]
 if limits is None:
  v=float(np.max(np.abs(a)));limits=(0,1) if prob else (-max(v,1e-12),max(v,1e-12))
 im=ax.imshow(a,cmap='Blues' if prob else 'RdBu_r',vmin=limits[0],vmax=limits[1],aspect='auto')
 ax.set_title(title,pad=9);ax.set_xticks(range(a.shape[1]));ax.set_yticks(range(a.shape[0]));ax.set_xlabel('column');ax.set_ylabel('row')
 if annotate and a.size<=80:
  norm=im.norm
  for (i,j),v in np.ndenumerate(a):
   q=float(norm(v));color='white' if (q>.76 or (not prob and q<.24)) else '#152235'
   ax.text(j,i,f'{v:.3g}',ha='center',va='center',color=color,fontsize=10)
 fig.colorbar(im,ax=ax,shrink=.79,pad=.025)
 return im
def line(ax,x,y,label=None,color=None,**kw):
 ax.plot(x,y,'o-',markersize=3,label=label,color=color,**kw);ax.grid(alpha=.22)
def barvalues(ax,x,v,**kw):
 bars=ax.bar(x,v,**kw)
 for b,z in zip(bars,v):ax.annotate(f'{0. if z==0 else z:.5g}',(b.get_x()+b.get_width()/2,z),xytext=(0,4 if z>=0 else -12),textcoords='offset points',ha='center',fontsize=9)
 ax.margins(y=.22);return bars
def flat(x):
 if isinstance(x,dict):return [z for v in x.values() for z in flat(v)]
 if isinstance(x,list):return [z for v in x for z in flat(v)]
 return [x]
def draw(g,I,O):
 cap=''
 if g==1:
  fig,ax=plt.subplots(1,2,figsize=(12,4.9))
  for j,k in enumerate(['sigmoid','tanh','relu','softplus','leaky','prelu']):
   line(ax[0],I['z'],O[k]['values'],k,C[j]);line(ax[1],I['z'],O[k].get('derivatives',O[k].get('dz')),k,C[j])
  for a,t in zip(ax,['activation value','local derivative']):a.set(xlabel='z',ylabel=t);a.axhline(0,color='#aaa',lw=.6)
  ax[1].legend(loc='upper left',bbox_to_anchor=(1.02,1))
  cap='圓點是本次明列的z與計算值；實線連接採樣點。ReLU在0採導數0，PReLU／leaky在0依程式的非負分支。'
 elif g==2:
  fig,ax=plt.subplots(2,3,figsize=(12,7.8));r=O['before']
  for a,k in zip(ax.flat,['z1','h1','z2','h2','scores','probabilities']):heat(fig,a,r[k],k,prob=k=='probabilities')
  cap=f"每列是一筆輸入。前傳平均CE={r['loss']:.9g}，同時更新後為{O['after']['loss']:.9g}；完整每個梯度在本群表格。"
 elif g==3:
  fig,ax=plt.subplots(1,2,figsize=(12,5))
  for j,r in enumerate(O):
   label=f"{r['activation']} ×{r['scale']}"
   vals=[np.linalg.norm(v['dinput']) for v in r['backward']]
   line(ax[0],range(1,len(vals)+1),vals,label,C[j%6],ls=['-','--',':'][j//3])
   ax[1].bar(j,r['input_gradient_norm'],color=C[j%6])
  ax[0].set(xlabel='layer（1最靠近輸入）',ylabel='norm of gradient to layer input');ax[0].set_yscale('symlog',linthresh=1e-10);ax[0].legend(fontsize=8,ncol=2)
  ax[1].set_xticks(range(len(O)),[f"{v['activation']}\n×{v['scale']}" for v in O],rotation=55,ha='right');ax[1].set_yscale('symlog',linthresh=1e-10);ax[1].set_ylabel('norm of d objective / d original input')
  cap='左圖沿各層讀傳回輸入的梯度norm，右圖列最初輸入的梯度。symlog在零附近保留線性尺度，零梯度仍顯示為0。'
 elif g==6:
  fig,ax=plt.subplots(figsize=(10.8,5.4));x=np.linspace(*I['range'],501);v=[]
  for j,(a,b) in enumerate(I['lines']):
   yy=a*x+b;v.append(yy);ax.plot(x,yy,label=f'branch {j}: {a:g}x{b:+g}',color=C[j],alpha=.7)
  ax.plot(x,np.max(v,axis=0),color='#17283c',lw=3,label='max / upper envelope')
  ax.scatter(I['x'],O['outputs'],c=[C[j] for j in O['winner']],s=55,edgecolor='white',zorder=5)
  for r in O['intersections']:
   if r['on_upper_envelope']:ax.axvline(r['x'],ls=':',color='#777',lw=.8)
  ax.set(xlabel='x',ylabel='affine score / maxout');ax.legend(ncol=2);ax.grid(alpha=.2)
  cap='彩色直線是全部仿射分支，粗線是最大值；圓點顏色對應選中的branch。垂直點線標出落在上包絡的交點。'
 elif g==7:
  fig,ax=plt.subplots(2,2,figsize=(11.5,7));b=O['before'];a=O['after']
  heat(fig,ax[0,0],b['z'],'before: four affine values');heat(fig,ax[0,1],b['dz'],'before: gradient to affine values')
  heat(fig,ax[1,0],b['winners'],'before: winner per group',limits=(0,max(1,max(flat(b['winners'])))))
  heat(fig,ax[1,1],a['winners'],'after: winner per group',limits=(0,max(1,max(flat(a['winners'])))))
  cap=f"每組只將梯度傳給獲勝分支；winner索引由0起算。平均CE由{b['loss']:.9g}變為{a['loss']:.9g}。"
 elif g==11:
  fig,ax=plt.subplots(1,3,figsize=(13,4.6));x=np.arange(len(I['logits']))
  ax[0].bar(x-.16,O['probabilities'],.32,label='before',color=C[0]);ax[0].bar(x+.16,O['probabilities_after'],.32,label='after',color=C[1]);ax[0].set(ylim=(0,1),xlabel='class',ylabel='probability');ax[0].legend()
  heat(fig,ax[1],O['jacobian'],'softmax Jacobian')
  barvalues(ax[2],x,O['gradient'],color=C[2]);ax[2].set(xlabel='logit coordinate',ylabel='CE gradient');ax[2].axhline(0,color='#777',lw=.7)
  cap=f"正確類別為{I['label']}；CE由{O['cross_entropy']:.9g}變為{O['cross_entropy_after']:.9g}。Jacobian的非對角項把不同類別的變動連在一起。"
 elif g==12:
  fig,ax=plt.subplots(1,len(O),figsize=(4.3*len(O),4.5));ax=np.atleast_1d(ax)
  for j,(a,r) in enumerate(zip(ax,O)):
   # Keys are taken from the saved calculation, and named explicitly below.
   ce=r['cross_entropy_gradient'];sq=r['squared_gradient'];x=np.arange(len(ce))
   a.bar(x-.16,ce,.32,label='CE',color=C[0]);a.bar(x+.16,sq,.32,label='half squared',color=C[1]);a.set(xlabel='logit coordinate',ylabel='gradient',title=f'case {j}, label={I["labels"][j]}');a.axhline(0,color='#888',lw=.7);a.legend()
  cap='每個case使用自己的完整softmax Jacobian。平方loss的梯度是Jᵀ(p−t)，CE梯度是p−t。'
 elif g==14:
  fig,ax=plt.subplots(2,2,figsize=(10,8))
  for a,key,title in zip(ax.flat,['centered','standardized','rotated','whitened'],['centered','standardized','PCA rotated','whitened']):
   x=np.array(O[key]);a.scatter(x[:,0],x[:,1],c=range(len(x)),cmap='viridis',s=70)
   for j,p in enumerate(x):a.annotate(str(j),p,xytext=(4,5),textcoords='offset points')
   a.axhline(0,color='#ccc',lw=.7);a.axvline(0,color='#ccc',lw=.7);a.set(title=title,xlabel='coordinate 0',ylabel='coordinate 1');a.set_aspect('equal',adjustable='datalim');a.margins(.2)
  cap='相同顏色與編號對應同一筆資料。每個panel按自己的座標單位顯示；whitening使用訓練協方差特徵值與本次epsilon。'
 elif g==15:
  fig,ax=plt.subplots(2,2,figsize=(10,7.5))
  for a,v,t in zip(ax.flat,[I['X'],O['xhat'],O['output'],O['dx']],['input X','normalized xhat','gamma × xhat + beta','gradient to X']):heat(fig,a,v,t)
  cap='每欄使用整個batch的均值與變異數；dX包含均值與變異數兩條反傳路徑。各欄dX加總在浮點精度內為0。'
 elif g==16:
  fig,ax=plt.subplots(1,2,figsize=(12,5))
  for j,r in enumerate(O['runs']):
   s=r['states'];line(ax[0],[v['step'] for v in s],[v['x'] for v in s],f"η={r['learning_rate']}",C[j]);line(ax[1],[v['step'] for v in s],[v['loss'] for v in s],f"η={r['learning_rate']}",C[j])
  ax[0].set(xlabel='step',ylabel='x');ax[0].set_yscale('symlog',linthresh=1);ax[0].axhline(I['minimum'],color='#777',ls=':')
  ax[1].set(xlabel='step',ylabel='loss');ax[1].set_yscale('log')
  for a in ax:a.legend()
  cap='每個圓點都是保存的完整更新；位置採symlog以同時看收斂與爆增，loss採log尺度。水平點線為quadratic最小位置。'
 elif g==17:
  fig,ax=plt.subplots(1,2,figsize=(11.5,4.8));r=O['with_epsilon'];t=[v['t']+1 for v in r]
  line(ax[0],t,[v['gradient'] for v in r],'gradient',C[0]);line(ax[0],t,[np.sqrt(v['sum_squares']) for v in r],'sqrt cumulative g²',C[1]);ax[0].legend();ax[0].set(xlabel='step',ylabel='value')
  barvalues(ax[1],t,[v['update'] for v in r],color=C[2]);ax[1].set(xlabel='step',ylabel='parameter displacement');ax[1].axhline(0,color='#aaa',lw=.7)
  for a in ax:a.set_xticks(t)
  cap=f"分母包含本次梯度平方；epsilon={I['epsilon']:g}加在平方根外。右側畫實際位移，符號與梯度相反。"
 elif g==19:
  fig,ax=plt.subplots(1,2,figsize=(12,5.3));s=O['steps']
  heat(fig,ax[0],[v['gradient'] for v in s],'all gradients: 3 features + bias')
  for j in range(len(s[0]['after'])):line(ax[1],[0]+[v['step'] for v in s],[I['initial'][j]]+[v['after'][j] for v in s],f'w{j}' if j<3 else 'bias',C[j])
  ax[1].set(xlabel='example/update',ylabel='parameter');ax[1].legend()
  cap='左表逐筆列含正則項的梯度，右圖讀同一座標如何更新。稀疏特徵出現的時刻直接對到該座標的累積尺度。'
 elif g==20:
  fig,ax=plt.subplots(1,2,figsize=(12,4.8))
  for j,r in enumerate(O['runs']):
   s=r['states'];line(ax[0],[v['t'] for v in s],np.cumsum([v['hinge'] for v in s]),r['method'],C[j])
   coord=len(s[0]['after'])-1;line(ax[1],[v['t'] for v in s],[v['after'][coord] for v in s],r['method'],C[j])
  for a in ax:a.legend();a.set_xlabel('round')
  ax[0].set_ylabel('cumulative hinge loss');ax[1].set_ylabel('last coordinate after update')
  cap='相同feature序列與投影範圍下，比較全域時間衰減及逐座標AdaGrad。右側是最後一個稀有座標的學習路徑。'
 elif g==21:
  fig,ax=plt.subplots(1,2,figsize=(11.5,5));pts=np.array([I['initial']]+[v['after'] for v in O['states']]);ax[0].plot(pts[:,0],pts[:,1],'o-',color=C[0])
  for j,p in enumerate(pts):ax[0].annotate(str(j),p,xytext=(5,5),textcoords='offset points')
  lo=np.asarray(I['lower']);hi=np.asarray(I['upper'])
  if lo.ndim==0:lo=np.repeat(lo,2);hi=np.repeat(hi,2)
  ax[0].plot([lo[0],hi[0],hi[0],lo[0],lo[0]],[lo[1],lo[1],hi[1],hi[1],lo[1]],ls='--',color='#777')
  u=np.array(I['comparator']);ax[0].scatter(*u,marker='*',s=150,c=C[1],label='comparator');ax[0].legend();ax[0].set(xlabel='x0',ylabel='x1');ax[0].set_aspect('equal');ax[0].margins(.2)
  barvalues(ax[1],[0,1,2,3],[O['regret'],O['bound_initial'],O['bound_gradient'],O['bound']],color=[C[0],C[2],C[3],C[1]])
  ax[1].set_xticks(range(4),['actual regret','initial term','gradient term','bound'],rotation=25,ha='right')
  cap='左側每個點是A-metric投影後的參數；虛線是box限制。右側把實際regret與兩項上界分開列出。'
 elif g==22:
  fig,ax=plt.subplots(2,3,figsize=(12.5,7.5))
  keys=['sqrt_G','diagonal_sqrt_G','sqrt_diagonal_G','full_inverse_sqrt','diagonal_inverse','optimal_A']
  limits=[max(np.max(np.abs(O[k])) for k in keys[:3])]*3+[max(np.max(np.abs(O[k])) for k in keys[3:5])]*2+[np.max(np.abs(O['optimal_A']))]
  for a,k,t,v in zip(ax.flat,keys,['sqrt(G)','diag(sqrt(G))','sqrt(diag(G))','inverse sqrt(G)','diagonal inverse','trace-budget optimal A'],limits):heat(fig,a,O[k],t,limits=(-v,v))
  cap=f"取對角與取矩陣平方根的次序會改變數值。最右下的A滿足trace={O['trace_A']:.9g}，其目標tr(A⁻¹G)={O['objective']:.9g}。"
 elif g==24:
  fig,ax=plt.subplots(figsize=(10,6));x=np.array(O['x']);H=np.array(O['H'])
  ends=[x+np.array(O[k]) for k in ['newton_update','steepest_update','diagonal_curvature_update']]
  pts=np.array([x,[0,0]]+ends);lo=pts.min(0)-.7;hi=pts.max(0)+.7
  xx,yy=np.meshgrid(np.linspace(lo[0],hi[0],220),np.linspace(lo[1],hi[1],220));zz=.5*(H[0,0]*xx*xx+2*H[0,1]*xx*yy+H[1,1]*yy*yy)
  cs=ax.contour(xx,yy,zz,levels=14,cmap='Greys',alpha=.6);ax.clabel(cs,inline=True,fontsize=8,fmt='%.0f')
  ax.scatter(*x,c='#111',s=60,label='start');ax.scatter(0,0,c='#111',marker='*',s=130,label='minimum')
  for j,(name,end) in enumerate(zip(['Newton','SGD','diagonal curvature'],ends)):
   ax.annotate('',end,x,arrowprops={'arrowstyle':'->','color':C[j],'lw':2.2});ax.scatter(*end,color=C[j],s=50,label=name)
  ax.set(xlabel='x0',ylabel='x1');ax.set_aspect('equal');ax.legend(loc='upper left',bbox_to_anchor=(1.02,1))
  cap='所有箭頭從相同起點出發。完整Hessian同時處理旋轉與曲率，僅取對角時保留原座標軸方向。'
 elif g==25:
  fig,ax=plt.subplots(1,2,figsize=(12,5))
  for j,r in enumerate(O):
   s=r['states'];pts=np.array([I['initial']]+[v['after'] for v in s]);ax[0].plot(pts[:,0],pts[:,1],'o-',ms=3,color=C[j],label=r['method'])
   line(ax[1],[0]+[v['step'] for v in s],[s[0]['loss_before']]+[v['loss_after'] for v in s],r['method'],C[j])
  for a in ax:a.legend();a.grid(alpha=.2)
  ax[0].set(xlabel='x0',ylabel='x1');ax[0].set_aspect('equal',adjustable='datalim');ax[1].set(xlabel='update',ylabel='quadratic loss');ax[1].set_yscale('log')
  cap='Momentum在當前點求梯度，Nesterov在lookahead點求梯度。每個圓點對應表中一次更新，右側使用相同loss定義。'
 elif g==26:
  fig,ax=plt.subplots(1,2,figsize=(12,5));xx,yy=np.meshgrid(np.linspace(-1.4,1.4,180),np.linspace(-.8,.8,160));zz=.25*xx**4-.5*xx**2+.5*yy**2
  ax[0].contour(xx,yy,zz,levels=18,cmap='Greys',alpha=.5)
  for j,r in enumerate(O['saddle_runs']):
   s=r['states'];pts=np.array([v['point'] for v in s]);ax[0].plot(pts[:,0],pts[:,1],'o-',ms=3,color=C[j],label=r['name']);line(ax[1],[v['step'] for v in s],[v['loss'] for v in s],r['name'],C[j])
  ax[0].set(xlabel='u',ylabel='v');ax[0].set_aspect('equal');ax[0].legend(fontsize=8,loc='lower left')
  ax[1].set(xlabel='update',ylabel='loss');ax[1].legend(fontsize=8)
  cap='零梯度配零速度停在原點；非零速度或偏離鞍點的初值會走出不同路徑。圖中的loss可以為負，縱軸保留線性尺度。'
 elif g==27:
  fig,ax=plt.subplots(1,2,figsize=(12,5.3));xx,yy=np.meshgrid(np.linspace(0,3.5,200),np.linspace(-.1,1.8,160));zz=(1.5-xx+xx*yy)**2+(2.25-xx+xx*yy**2)**2+(2.625-xx+xx*yy**3)**2
  ax[0].contour(xx,yy,zz,levels=[.1,.5,1,2,5,10,20,40,80,160],cmap='Greys',alpha=.6)
  for j,r in enumerate(O['runs']):
   s=r['states'];pts=np.array([v['point'] for v in s]);name=r['config']['name'];ax[0].plot(pts[:,0],pts[:,1],'-o',ms=2,color=C[j],label=name);line(ax[1],[v['step'] for v in s],[v['loss'] for v in s],name,C[j])
  ax[0].scatter(*O['reference_point'],marker='*',s=160,c='#111',label='zero-loss point');ax[0].set(xlabel='u',ylabel='v');ax[0].set_aspect('equal',adjustable='datalim');ax[0].legend(fontsize=8,ncol=2)
  ax[1].set(xlabel='update',ylabel='Beale loss');ax[1].set_yscale('log');ax[1].legend(fontsize=8)
  cap='五條路徑使用各自明列的learning rate及狀態更新式。圖畫完整保存步驟；黑星是(3,.5)的零loss參考點。'
 elif g==28:
  fig,ax=plt.subplots(figsize=(10.8,5));t=np.arange(1,len(I['train_loss'])+1);stop=O['stopped_epoch'];restore=O['restored_epoch']
  ax.plot(t,I['train_loss'],'o-',label='training input sequence',color=C[0]);ax.plot(t,I['validation_loss'],'o-',label='validation input sequence',color=C[1])
  ax.axvline(stop,color=C[3],ls='--',label=f'stop {stop}');ax.scatter(restore,O['restored_validation'],facecolors='none',edgecolors=C[2],s=180,lw=2,label=f'restore {restore}')
  if stop<len(t):ax.axvspan(stop+.1,t[-1]+.2,color='#eee',label='provided rows after stopping')
  ax.set(xlabel='epoch',ylabel='loss');ax.set_xticks(t);ax.legend(ncol=2);ax.grid(alpha=.2)
  cap=f"原輸入有{len(t)}列；patience規則實際讀到epoch{stop}停止，再恢復epoch{restore}。陰影區是停止後仍保留在輸入的列。"
 elif g==29:
  fig,ax=plt.subplots(1,2,figsize=(12,6));heat(fig,ax[0],I['positive_probabilities'],'P(class 1), ten models',prob=True)
  n=len(I['labels']);x=np.arange(n);ax[1].bar(x-.17,O['mean_probability'],.34,color=C[0],label='mean probability')
  ax[1].bar(x+.17,np.array(O['votes_for_positive'])/len(I['positive_probabilities']),.34,color=C[1],label='positive-vote fraction')
  ax[1].axhline(.5,color='#777',ls=':');ax[1].set(ylim=(0,1),xlabel='example',ylabel='probability / fraction');ax[1].set_xticks(x,[f"{j}\ny={I['labels'][j]}" for j in x]);ax[1].legend()
  cap='左側完整列每個模型的機率，右側對照機率平均與正票比例。兩種決策的同分規則在本群輸出明列。'
 elif g==30:
  imgs=[O['original']]+[r['output'] for r in O['rotations']];titles=['original']+[f"{r['angle']:g} degrees" for r in O['rotations']]
  fig,ax=plt.subplots(1,len(imgs),figsize=(4*len(imgs),4.5));ax=np.atleast_1d(ax)
  for a,x,t in zip(ax,imgs,titles):
   v=np.array(x);a.imshow(v,cmap='gray',vmin=0,vmax=1);a.set_title(t);a.set_xticks(range(v.shape[1]));a.set_yticks(range(v.shape[0]))
   for (i,j),z in np.ndenumerate(v):a.text(j,i,f'{z:.2f}',ha='center',va='center',color='black' if z>.5 else 'white',fontsize=9)
  cap='所有影像共用0到1灰階與正方形像素。每格數字是反向座標加雙線性插值的結果，邊界外取0。'
 elif g==31:
  fig,ax=plt.subplots(1,2,figsize=(11.5,4.7));x=np.arange(len(O['states']))
  barvalues(ax[0],x,[v['prediction'] for v in O['states']],color=C[0]);ax[0].axhline(O['mean_prediction'],color=C[1],ls='--',label='mean prediction');ax[0].set(xlabel='noise state',ylabel='prediction');ax[0].legend()
  barvalues(ax[1],x,[v['loss'] for v in O['states']],color=C[2]);ax[1].axhline(O['expected_loss'],color=C[1],ls='--',label='expected loss');ax[1].axhline(O['base_loss'],color='#777',ls=':',label='no-noise loss');ax[1].set(xlabel='noise state',ylabel='half squared error');ax[1].legend()
  cap='四種等機率雜訊使平均預測維持原值；平方loss的平均增加了½wᵀΣw。各個狀態按本群輸入順序編號。'
 elif g==32:
  fig,ax=plt.subplots(1,2,figsize=(11.5,4.8));n=len(I['w']);x=np.arange(n)
  for j,(name,v) in enumerate([('data',O['raw_gradient']),('L2',O['l2_gradient']),('total',O['gradient'])]):ax[0].bar(x+(j-1)*.24,v,.24,label=name,color=C[j])
  ax[0].set_xticks(x,[f'w{j}' for j in x]);ax[0].set_ylabel('gradient');ax[0].axhline(0,color='#aaa',lw=.7);ax[0].legend()
  ax[1].bar(x-.17,I['w'],.34,label='before',color=C[0]);ax[1].bar(x+.17,O['after_weights'],.34,label='after',color=C[1]);ax[1].set_xticks(x,[f'w{j}' for j in x]);ax[1].set_ylabel('weight');ax[1].axhline(0,color='#aaa',lw=.7);ax[1].legend()
  cap='L2梯度與資料梯度相加後才形成實際位移。Bias按資料梯度更新，完整數字在同群表中。'
 elif g==35:
  fig,ax=plt.subplots(1,2,figsize=(13,5.2));s=O['states'];x=np.arange(len(s));p=[v['probabilities'][0] for v in s];mass=[v['mask_probability'] for v in s]
  points=ax[0].scatter(x,p,s=70+np.array(mass)*700,c=mass,cmap='viridis',vmin=0,vmax=max(mass));fig.colorbar(points,ax=ax[0],shrink=.79,pad=.025,label='P(mask)');ax[0].set_xticks(x,[''.join(str(int(z)) for z in v['mask']) for v in s],rotation=75);ax[0].set(ylim=(0,1),xlabel='input-mask / hidden-mask',ylabel='P(class 0)')
  vals=[O['arithmetic_mean_probability'][0],O['normalized_geometric_mean'][0],O['deterministic_scaled_network']['probabilities'][0]]
  barvalues(ax[1],range(3),vals,color=C[:3]);ax[1].set_xticks(range(3),['arithmetic','normalized\ngeometric','one scaled\nnetwork']);ax[1].set(ylim=(0,1),ylabel='P(class 0)')
  cap='左側圓面積隨mask機率增加，色條列出P(mask)，縱軸是該子網路的類0機率；右側三種計算沿相同0到1尺度比較。'
 elif g==36:
  fig,ax=plt.subplots(figsize=(10.5,5));keys=list(O['comparisons']);x=np.arange(len(keys))
  ax.bar(x-.17,[O['comparisons'][k]['expected_activation'] for k in keys],.34,color=C[0],label='E[f(z)]')
  ax.bar(x+.17,[O['comparisons'][k]['activation_of_expected'] for k in keys],.34,color=C[1],label='f(E[z])')
  ax.set_xticks(x,keys);ax.set_ylabel('activation output');ax.legend();ax.grid(axis='y',alpha=.2)
  cap='相同四個加權和分別經過三種activation。各組兩柱的差，就是交換期望與非線性運算後的差值。'
 elif g==38:
  fig,ax=plt.subplots(1,2,figsize=(13,5));keys=['W','b','U','c'];eg=np.array([z for k in keys for z in flat(O['expected_gradient'][k])]);dg=np.array([z for k in keys for z in flat(O['deterministic_gradient'][k])]);x=np.arange(len(eg))
  ax[0].bar(x-.17,eg,.34,color=C[0],label='mask expectation');ax[0].bar(x+.17,dg,.34,color=C[1],label='scaled-network gradient');ax[0].set_xticks(x,[f'{k}' for k in range(len(x))]);ax[0].set(xlabel='W, b, U, c flattened in row order',ylabel='gradient');ax[0].legend();ax[0].axhline(0,color='#aaa',lw=.7)
  barvalues(ax[1],[0,1],[O['expected_loss'],O['expected_loss_after']],color=[C[0],C[2]]);ax[1].set_xticks([0,1],['before','after expected-\ngradient update']);ax[1].set_ylabel('expected dropout loss')
  cap='左側比較全部十二個參數梯度；右側在同一組mask機率下重新枚舉更新後的loss。'
 elif g==40:
  fig,ax=plt.subplots(1,2,figsize=(11.5,4.8));keys=['ordinary','inverted'];base=[O[k]['mean_network_loss'] for k in keys];pen=[O[k]['penalty'] for k in keys]
  ax[0].bar(range(2),base,label='mean-network loss',color=C[0]);ax[0].bar(range(2),pen,bottom=base,label='variance penalty',color=C[1])
  for j,k in enumerate(keys):ax[0].text(j,base[j]+pen[j]+.015,f"{O[k]['expected_loss']:.9g}",ha='center',fontsize=10)
  ax[0].set_xticks(range(2),keys);ax[0].set_ylabel('expected half squared error');ax[0].margins(y=.2);ax[0].legend()
  x=np.arange(len(I['w']))
  for j,k in enumerate(keys):ax[1].bar(x+(j-.5)*.34,O[k]['expected_gradient_w'],.34,color=C[j],label=k)
  ax[1].set_xticks(x,[f'w{j}' for j in x]);ax[1].set_ylabel('expected gradient');ax[1].axhline(0,color='#aaa',lw=.7);ax[1].legend()
  cap='兩種Dropout尺度都用相同原參數。堆疊兩項之和等於全部遮罩枚舉，梯度也與閉式逐座標相符。'
 else:raise KeyError(g)
 return fig,cap
def build_figures(result,out):
 out=Path(out);out.mkdir(parents=True,exist_ok=True);manifest=[]
 for g,(slug,title,section) in SPEC.items():
  row=result['groups'][str(g)];fig,caption=draw(g,row['inputs'],row['outputs'])
  for axis in fig.axes:
   if axis.get_yscale() in ['log','symlog']:axis.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:'0' if x==0 else format(x,'.0e')))
   if axis.get_xscale() in ['log','symlog']:axis.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:'0' if x==0 else format(x,'.0e')))
  fig.suptitle(title,fontsize=17,y=1.02)
  fig.tight_layout(h_pad=3,w_pad=2)
  filename=f'{g:02d}-{slug}.png';path=out/filename;fig.savefig(path,dpi=140,bbox_inches='tight',facecolor='white');plt.close(fig)
  w,h=Image.open(path).size
  manifest.append({'group':g,'filename':filename,'title':title,'caption':caption,'alt':title+'；'+caption,'section_id':section,'width':w,'height':h})
 (out/'manifest.json').write_text(json.dumps({'figures':manifest},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 return manifest
