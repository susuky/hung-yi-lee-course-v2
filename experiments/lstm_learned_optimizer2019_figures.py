from pathlib import Path
import json,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager,colors
from PIL import Image
from lstm_learned_optimizer2019 import OUT,SEEDS,KINDS,load_np
B='20261115-twentyseventh-lstm-meta2019'
DEST=Path('assets/experiments/lstm-learned-optimizer-2019');DEST.mkdir(parents=True,exist_ok=True)
font_manager.fontManager.addfont('C:/Windows/Fonts/msjh.ttc')
plt.rcParams.update({'font.family':['DejaVu Sans','Microsoft JhengHei'],'mathtext.fontset':'dejavusans','font.size':12,'axes.titlesize':14,'axes.labelsize':12,'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,'figure.dpi':150,'savefig.dpi':150,'legend.fontsize':10})
C={'step':'#176ca8','delta':'#d56319','gates':'#8050ad','sgd':'#167d50','momentum':'#62666a','adam':'#c43b49'}
N={'step':'Scalar-step','delta':'Delta-LSTM','gates':'Gate-LSTM','sgd':'SGD','momentum':'Momentum','adam':'Adam'}
EV=json.loads((OUT/'evaluation.json').read_text(encoding='utf8'))
ME=json.loads((OUT/'mechanisms.json').read_text(encoding='utf8'))
MN=load_np(OUT/'mechanisms.npz')
assets=[]
def save(fig,name,alt,caption):
 fig.canvas.draw()
 fig.savefig(DEST/(name+'.png'),bbox_inches='tight',facecolor='white');plt.close(fig)
 p=DEST/(name+'.png');im=Image.open(p)
 assets.append({'key':name,'kind':'computed','path':p.as_posix(),'width':im.width,'height':im.height,'alt':alt,'caption':caption,'native_reviewed':False})
def grid(ax):
 ax.grid(True,alpha=.17);ax.set_axisbelow(True)
def curve(ax,ys,kind,steps=None,label=None,ls='-'):
 ys=np.array(ys);steps=steps if steps is not None else np.arange(ys.shape[-1])
 if ys.ndim==1:ax.plot(steps,ys,color=C[kind],label=label or N[kind],ls=ls,lw=2)
 else:
  ax.plot(steps,ys.mean(0),color=C[kind],label=label or N[kind],ls=ls,lw=2)
  ax.fill_between(steps,ys.min(0),ys.max(0),color=C[kind],alpha=.14)
def ev(family,kind,seed):return load_np(OUT/f'eval-{family}-{kind}-s{seed}.npz')
# 01
x=np.concatenate([-np.logspace(2,-8,400),[0],np.logspace(-8,2,400)])
a=np.abs(x);cut=np.exp(-10);p1=np.where(a>=cut,np.log(np.maximum(a,cut))/10,-1);p2=np.where(a>=cut,np.sign(x),np.exp(10)*x)
fig,axs=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
for ax,y,title in zip(axs,[p1,p2],['第一個通道：對數幅度','第二個通道：符號／小梯度']):
 ax.plot(x,y,color=C['delta'],lw=2);ax.set_xscale('symlog',linthresh=1e-5);ax.set_xticks([-100,-1,-.01,-.0001,0,.0001,.01,1,100]);ax.set_xticklabels([r'$-10^2$',r'$-1$',r'$-10^{-2}$',r'$-10^{-4}$','0',r'$10^{-4}$',r'$10^{-2}$','1',r'$10^2$']);ax.axvline(cut,color='#666',ls=':');ax.axvline(-cut,color='#666',ls=':');ax.set(xlabel='原始梯度 g',ylabel='轉換後數值',title=title);grid(ax)
save(fig,'01-preprocessing','梯度前處理的兩個通道；在正負 exp(-10) 接上小梯度區間。','p = 10。虛線位於 ±exp(-10)；g = 0 的輸出為 (-1, 0)，沒有計算 log(0)。')
# 02
g=ME['gate_weight_decay'];theta=np.array(g['theta']);retain=np.array(g['forget'])*theta;delta=-np.array(g['input'])*np.array(g['gradient']);nex=retain+delta
fig,ax=plt.subplots(figsize=(10,4.5),layout='constrained');loc=np.arange(2);width=.18
for j,(v,l,c) in enumerate([(theta,'原參數','#176ca8'),(retain,'保留的部分','#8050ad'),(delta,'梯度更新量','#167d50'),(nex,'更新後','#d56319')]):
 b=ax.bar(loc+(j-1.5)*width,v,width,label=l,color=c);ax.bar_label(b,fmt='%.3f',padding=3,fontsize=10)
ax.axhline(0,color='#555',lw=.8);ax.set(xticks=loc,xticklabels=['座標 1','座標 2'],ylabel='參數值／更新量',title='兩個 gate 分別控制保留與寫入');ax.legend(loc='upper center',bbox_to_anchor=(.5,1.2),ncol=4);grid(ax)
save(fig,'02-gate-arithmetic','兩個座標的舊參數、保留量、負梯度更新與最後參數並排。','θ = (2, -1.5)、g = (0.3, -0.4)、f = (0.98, 0.95)、i = (0.1, 0.2)，得到 (1.93, -1.345)。')
# 03
fig,axs=plt.subplots(2,2,figsize=(12,7),layout='constrained')
for ax,(fam,kind) in zip(axs.flat,[('quadratic','delta'),('quadratic','gates'),('fewshot','delta'),('fewshot','gates')]):
 key=fam+'-'+kind;ix=MN[key+'_coords'];fg=MN[key+'_full_gradient'][ix];pg=MN[key+'_detached_gradient'][ix];x=np.arange(len(ix))
 ax.plot(x,fg,'o-',label='完整反傳',color='#176ca8');ax.plot(x,pg,'s--',label='凍結梯度／loss 輸入',color='#d56319');ax.set(xticks=x,xticklabels=[str(i) for i in ix],xlabel='更新器參數展平後的索引',ylabel='外層梯度',title=('二次函數' if fam=='quadratic' else '少樣本回歸')+' · '+N[kind]);grid(ax)
axs[0,0].legend()
save(fig,'03-gradient-paths','四個固定模型在同樣三步前向下，完整反傳與凍結輸入反傳的七個梯度分量。','每格使用 seed 11 的固定選模權重與兩個測試任務。完整反傳用重新計算輸入的差分核對；凍結版用固定輸入序列的差分核對。')
# 04
fig,ax=plt.subplots(figsize=(9,4.2),layout='constrained');x=np.arange(3);A=[1,2029,846];Bcount=[9,2037,854]
for offset,v,l,c in [(-.18,A,'二次函數','#176ca8'),(.18,Bcount,'少樣本回歸','#d56319')]:
 b=ax.bar(x+offset,v,.36,label=l,color=c);ax.bar_label(b,padding=3)
ax.set(xticks=x,xticklabels=[N[k] for k in KINDS],yscale='log',ylabel='可學參數個數（對數軸）',title='回歸模型再加入 8 個可學初始值');ax.legend();grid(ax)
save(fig,'04-parameter-counts','三個更新器的參數量；少樣本回歸各多八個初始參數。','兩個 LSTM 版本都使用 12 個 hidden units。Delta-LSTM 有兩層普通 LSTM；Gate-LSTM 有一層普通 LSTM與兩個 gate head。')
# 05
d=load_np(OUT/'data-quadratic-test.npz');e=d['initial']-d['center'];initial=.5*np.einsum('bi,bij,bj->b',e,d['H'],e)
fig,axs=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
for t in range(3):axs[0].plot(np.arange(1,11),np.sort(d['eigenvalues'][t]),'o-',label=f'測試任務 {t}')
axs[0].set(xlabel='排序後的特徵值',ylabel='曲率 λ',yscale='log',title='同一題內，各方向的曲率不同');axs[0].legend();grid(axs[0])
axs[1].hist(initial,bins=20,color='#176ca8',alpha=.8);axs[1].set(xlabel='初始二次 loss',ylabel='任務數',title='128 個固定測試任務');grid(axs[1])
save(fig,'05-quadratic-tasks','三個任務的十個特徵值與一百二十八個測試任務的初始 loss 分布。','H = Q diag(λ) Qᵀ，λ 在 0.1 到 10 之間按對數均勻抽樣。中心與初始參數都另外抽樣。')
# validation curves
for fam,num,title in [('quadratic','06','二次函數'),('fewshot','16','少樣本回歸')]:
 fig,axs=plt.subplots(1,3,figsize=(12,4),layout='constrained')
 for ax,kind in zip(axs,KINDS):
  for seed in SEEDS:
   a=load_np(OUT/f'{fam}-{kind}-s{seed}.npz');ax.plot(a['checkpoint_steps'],a['validation_final_losses'],'o-',label=f'seed {seed}',ms=4)
   idx=int(a['selected_index']);ax.scatter([a['checkpoint_steps'][idx]],[a['validation_final_losses'][idx]],s=120,facecolor='none',edgecolor='black',lw=1.5)
  ax.set(xlabel='outer 更新次數',ylabel='固定驗證集最後一步 loss',yscale='log',title=N[kind]);grid(ax)
 axs[0].legend();save(fig,num+'-validation-'+fam,title+'三個更新器的驗證曲線，黑圈標出各 seed 選中的停點。','每 100 次 outer 更新評估一次，連同第 0 次共七個停點。以最後一步的驗證 loss 選模；同一模型的最後權重仍另存。')
# quadratic curves
for horizon,num in [(20,'07'),(100,'08')]:
 fig,ax=plt.subplots(figsize=(11,5),layout='constrained')
 for kind in KINDS:curve(ax,[ev('quadratic',kind,s)['ordinary_query_losses'][:horizon+1].mean(1) for s in SEEDS],kind)
 for kind in ['sgd','momentum','adam']:curve(ax,load_np(OUT/f'baseline-quadratic-{kind}-zero.npz')['query_losses'][:horizon+1].mean(1),kind,ls='--')
 if horizon>20:ax.axvline(20,color='#444',ls=':',label='訓練使用的 20 步')
 ax.set(xlabel='任務內更新步數',ylabel='平均二次 loss（對數軸）',yscale='log',title=f'固定 128 個測試任務：跑到第 {horizon} 步');ax.legend(ncol=3);grid(ax)
 save(fig,num+'-quadratic-'+str(horizon),'二次函數測試曲線，包含三種學到的更新器及三種調過學習率的基線。','學到的更新器以三個 seed 的均值畫線，色帶為三個均值的最小到最大範圍；每個 seed 都先對同樣 128 個任務取平均。基線用驗證集第 20 步選學習率。')
# 09
fig,ax=plt.subplots(figsize=(10,4.5),layout='constrained')
for kind in KINDS:
 v=np.sort(np.concatenate([ev('quadratic',kind,s)['ordinary_query_losses'][20] for s in SEEDS]));ax.plot(v,np.arange(1,len(v)+1)/len(v),label=N[kind],color=C[kind],lw=2)
ax.set(xscale='log',xlabel='第 20 步的單一任務 loss',ylabel='累積比例',title='384 組模型／任務配對的分布');ax.legend();grid(ax)
save(fig,'09-quadratic-distribution','三種更新器在三個 seed 乘一百二十八個任務上的最後 loss 累積分布。','橫軸向右是誤差較大的配對；這裡展示分布，不把重複使用的 128 個任務當成獨立抽樣來估信賴區間。')
# 10
fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
for ax,fam,T in zip(axs,['quadratic','fewshot'],[20,10]):
 for k,kind in enumerate(KINDS):
  ratios=[]
  for seed in SEEDS:
   a=ev(fam,kind,seed);ratios.append(a['reset-memory_query_losses'][T].mean()/a['ordinary_query_losses'][T].mean())
  ax.scatter(np.full(3,k)+np.array([-.09,0,.09]),ratios,s=50,color=C[kind]);ax.plot([k-.2,k+.2],[np.mean(ratios)]*2,color='black',lw=2)
 ax.axhline(1,color='#555',ls='--');ax.set(xticks=np.arange(3),xticklabels=[N[k] for k in KINDS],yscale='log',ylabel='清空記憶 loss ÷ 保留記憶 loss',title=('二次函數：20 步' if fam=='quadratic' else '少樣本回歸：10 步'));grid(ax)
save(fig,'10-reset-memory','每一步清空 recurrent 狀態後的 loss 比率，分別評估二十步與十步。','每個點是一個 seed，黑線是三個比率的平均。只清空更新器的記憶，模型參數 θ 照常延續。Scalar-step 的比率恰好為 1。')
# 11
modes=['ordinary','dimension20','hard','diagonal','scale0.1','scale10'];methods=KINDS+['sgd','momentum','adam'];mat=[]
for kind in methods:
 row=[]
 for mode in modes:
  ratios=[]
  seeds=SEEDS if kind in KINDS else [None]
  for seed in seeds:
   if seed is not None:a=ev('quadratic',kind,seed);loss=a[mode+'_query_losses']
   else:
    a=load_np(OUT/f'baseline-quadratic-{kind}-zero.npz');loss=a['query_losses' if mode=='ordinary' else mode+'_query_losses']
   ratios.append(loss[20].mean()/loss[0].mean())
  row.append(math.log10(float(np.mean(ratios))))
 mat.append(row)
mat=np.array(mat);fig,ax=plt.subplots(figsize=(11,5.5),layout='constrained');im=ax.imshow(mat,cmap='coolwarm',aspect='auto',norm=colors.TwoSlopeNorm(vmin=float(mat.min()),vcenter=0,vmax=float(mat.max())))
for i in range(len(methods)):
 for j in range(len(modes)):ax.text(j,i,f'{mat[i,j]:.1f}',ha='center',va='center',color='white' if abs(float(im.norm(mat[i,j]))-.5)>.28 else '#111',fontsize=12)
ax.set(xticks=np.arange(6),xticklabels=['同分布','20 維','曲率 0.01–30','對角 H','loss ×0.1','loss ×10'],yticks=np.arange(6),yticklabels=[N[k] for k in methods],title='第 20 步相對初始 loss 的 log₁₀ 比率');fig.colorbar(im,ax=ax,label='負數：下降；正數：上升')
save(fig,'11-task-transfer','六種方法在六種二次任務條件下的相對 loss 熱圖。','每格是 log10(第 20 步平均 loss／初始平均 loss)。同分布與縮放使用 128 個任務，另外三組使用 64 個新任務；學習率與更新器權重都沿用原驗證集選擇。')
# 12
fig,ax=plt.subplots(figsize=(10,4.5),layout='constrained');x=np.arange(3)
for off,field,label,color in [(-.18,'permutation_max_abs','重排座標','#176ca8'),(.18,'rotation_max_abs','旋轉座標','#d56319')]:
 vals=[ME[k+'-symmetry'][field] for k in KINDS];bars=ax.bar(x+off,vals,.36,label=label,color=color)
 ax.bar_label(bars,labels=[f'{z:.1e}' for z in vals],padding=3,fontsize=10)
ax.set(xticks=x,xticklabels=[N[k] for k in KINDS],yscale='log',ylabel='映回原座標後的最大參數差',title='同一更新規則對兩種座標變換的反應');ax.legend();grid(ax)
save(fig,'12-coordinate-symmetry','三個更新器經過座標置換與正交旋轉後的參數軌跡差。','四個固定任務、20 步、seed 11。置換時連同中心、初始參數與 H 一起重排；旋轉時也做對應變換。')
# 13
fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
for ax,kind in zip(axs,['delta','gates']):
 x=MN[kind+'_history_probe_gradient'];yy=MN[kind+'_history_probe_updates']
 for y,t in zip(yy,[0,4,11]):ax.plot(x,y,label=f'保留第 {t} 步前的記憶',lw=2)
 ax.axhline(0,color='#777',lw=.8);ax.axvline(0,color='#777',lw=.8);ax.set(xlabel='這一步提供的梯度',ylabel='模型參數的更新量',title=N[kind]);ax.legend(fontsize=9);grid(ax)
save(fig,'13-history-probes','相同目前梯度、參數與 loss，配上三種歷史狀態所產生的更新。','固定 θ = 0.4、目前 loss = 1，只改變輸入梯度。記憶取自同一個測試任務的第 0、4、11 步；讀取 seed 11 的選模權重。')
# 14
a=ev('quadratic','gates',11);fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
for ax,key,title in zip(axs,['eta','forget'],['input gate i','forget gate f']):
 vals=a['ordinary_'+key][:20,0,:].T;im=ax.imshow(vals,aspect='auto',origin='lower',extent=[.5,20.5,-.5,9.5],cmap='viridis');ax.set(xlabel='更新步數',ylabel='座標',title=title);fig.colorbar(im,ax=ax)
save(fig,'14-gate-values','同一個二次測試任務的十個座標，在二十步中的 input 與 forget gate。','使用 Gate-LSTM、seed 11、固定測試任務 0。左右各有自己的色條，數值都直接來自保存的前向運算。')
# 15
d=load_np(OUT/'data-fewshot-test.npz');fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
im=axs[0].imshow(d['sx'][0],cmap='coolwarm',aspect='auto');axs[0].set(xlabel='特徵座標',ylabel='support 樣本',title='6 個樣本，8 個未知係數');fig.colorbar(im,ax=axs[0])
axs[1].plot(np.arange(8),d['beta'][0],'o-',label='這個任務的真實 β');axs[1].plot(np.arange(8),d['prior_mean'][0],'s--',label='任務族的平均 μ');axs[1].set(xlabel='係數座標',ylabel='係數值',title='每個任務抽到不同係數');axs[1].legend();grid(axs[1])
save(fig,'15-fewshot-task','固定測試任務零的六乘八 support 特徵矩陣與真實係數。','每個任務有 6 筆 support、64 筆 query。真實 β 來自同一個高斯任務族；support 與 query 各自加上標準差 0.1 的觀測噪音。')
# fewshot curves
for T,num in [(10,'17'),(50,'18')]:
 fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
 for ax in axs:
  for kind in KINDS:curve(ax,[ev('fewshot',kind,s)['ordinary_query_losses'][:T+1].mean(1) for s in SEEDS],kind)
  if T>10:ax.axvline(10,color='#777',ls=':')
  ax.set(xlabel='任務內更新步數',ylabel='query 的 ½MSE',yscale='log');grid(ax)
 for method in ['sgd','momentum','adam']:
  curve(axs[0],load_np(OUT/f'baseline-fewshot-{method}-zero.npz')['query_losses'][:T+1].mean(1),method,ls='--')
  curve(axs[1],[load_np(OUT/f'baseline-fewshot-{method}-step-init-s{s}.npz')['query_losses'][:T+1].mean(1) for s in SEEDS],method,ls='--')
 axs[0].set_title('基線從零開始');axs[1].set_title('基線使用學到的初始值');axs[0].legend(ncol=2,fontsize=9);axs[1].legend(ncol=2,fontsize=9)
 save(fig,num+'-fewshot-'+str(T),'少樣本回歸的 query 曲線，左右分別使用零初始值與學到的初始值作為基線。','三個 learned optimizer 都使用各自學到的初始值。右圖的 SGD／Momentum／Adam 使用 Scalar-step 同 seed 學到的初始值，再按原驗證集第 10 步調學習率；曲線與色帶為三 seed 的均值與最小到最大範圍。')
# 19
fig,axs=plt.subplots(1,3,figsize=(12,4),layout='constrained')
for ax,kind in zip(axs,KINDS):
 for seed in SEEDS:
  meta=json.loads((OUT/f'fewshot-{kind}-s{seed}.json').read_text(encoding='utf8'));a=load_np(OUT/f'fewshot-{kind}-s{seed}.npz');ini=a['selected_weights'][-8:];ax.plot(np.arange(8),ini,'o-',label=f'seed {seed}',ms=4)
 ax.plot(np.arange(8),np.linspace(-.8,.8,8),'k--',lw=2,label='真實任務族平均 μ');ax.set(xlabel='初始參數座標',ylabel='θ⁰',title=N[kind]);grid(ax)
axs[0].legend(fontsize=9);save(fig,'19-learned-initialization','三種更新器各自學到的八個初始係數，和已知任務族平均比較。','黑色虛線是資料生成時的 μ；模型訓練只使用 support／query loss，沒有把這條真實平均線交給模型。')
# 20
fig,ax=plt.subplots(figsize=(10,4.5),layout='constrained');x=np.arange(3)
for off,mode,label,col in [(-.18,'ordinary','各自的初始值','#176ca8'),(.18,'common-initial','同 seed Scalar-step 初始值','#d56319')]:
 vals=np.array([[ev('fewshot',k,s)[mode+'_query_losses'][10].mean() for s in SEEDS] for k in KINDS])
 bars=ax.bar(x+off,vals.mean(1),.36,label=label,color=col,alpha=.8)
 for i in range(3):ax.scatter(np.full(3,x[i]+off)+np.array([-.055,0,.055]),vals[i],color='#222',s=20)
ax.set(xticks=x,xticklabels=[N[k] for k in KINDS],ylabel='第 10 步 query ½MSE',title='固定權重，只換初始參數',ylim=(0,.6));ax.legend();grid(ax)
save(fig,'20-common-initialization','原本初始值和共用 Scalar-step 初始值下，三個方法的十步 query loss。','長條為三 seed 的均值，黑點保留每個 seed。這次只改初始參數；更新器權重與 query 任務都固定。')
# 21
fig,axs=plt.subplots(1,3,figsize=(12,4.2),layout='constrained');d=load_np(OUT/'data-fewshot-test.npz')
for ax,kind in zip(axs,KINDS):
 a=ev('fewshot',kind,29);th=a['ordinary_theta'];err=np.einsum('bnd,tbd->tbn',d['sx'],th)-d['sy'][None];support_loss=.5*np.mean(err**2,axis=2)
 ax.plot(support_loss.mean(1),label='support',color='#176ca8');ax.plot(a['ordinary_query_losses'].mean(1),label='query',color='#d56319');ax.axvline(10,color='#777',ls=':');ax.set(xlabel='更新步數',ylabel='½MSE',yscale='log',title=N[kind]);grid(ax)
axs[0].legend();save(fig,'21-support-query','seed 29 的 support 與 query 曲線沿同一組保存參數軌跡比較。','每個時間點都用相同 θ 同時計算 support 與 query；虛線為訓練使用的第 10 步。兩邊都對 128 個任務取平均。')
# 22
d=load_np(OUT/'data-fewshot-test.npz');ref=load_np(OUT/'analytic-fewshot-reference.npz');fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
axs[0].plot(d['beta'][0],'ko-',label='真實係數');axs[0].plot(ref['posterior_beta'][0],'k--',label='已知生成分布的 posterior mean')
for kind in KINDS:axs[0].plot(ev('fewshot',kind,11)['ordinary_theta'][10,0],marker='.',label=N[kind],color=C[kind])
axs[0].set(xlabel='係數座標',ylabel='係數值',title='固定測試任務 0：第 10 步');axs[0].legend(fontsize=9);grid(axs[0])
names=['Scalar-step','Delta-LSTM','Gate-LSTM','已知 prior','最小範數解']
values=[np.mean([ev('fewshot',k,s)['ordinary_query_losses'][10].mean() for s in SEEDS]) for k in KINDS]+[ref['posterior_query_loss'].mean(),ref['minimum_norm_query_loss'].mean()]
bars=axs[1].bar(np.arange(5),values,color=[C[k] for k in KINDS]+['#222','#999']);axs[1].bar_label(bars,fmt='%.3f',padding=3);axs[1].set(xticks=np.arange(5),xticklabels=names,ylabel='128 任務平均 query ½MSE',title='任務族資訊能影響解的位置');axs[1].tick_params(axis='x',rotation=25);grid(axs[1])
save(fig,'22-known-prior-reference','一個任務的係數估計與全部任務的平均 query loss，加入已知資料分布的解析參考。','解析參考使用資料生成時的 μ、變異數 0.25 與噪音變異數 0.01，得到 Xᵀ(XXᵀ + 0.04I)⁻¹ 的修正；它直接使用已知生成分布。')
Path('sources/notes/'+B+'-computed-assets.json').write_text(json.dumps({'assets':assets,'count':len(assets),'training_updates_added':0},ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({'computed_figures':len(assets),'paths':[x['path'] for x in assets]},ensure_ascii=False),flush=True)
