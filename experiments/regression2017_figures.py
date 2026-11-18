"""Plot saved Regression 2017 results. No fitting or gradient updates."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('experiments/output/regression-2017')
OUT = Path('assets/diagrams/regression-2017')
OUT.mkdir(parents=True, exist_ok=True)
R = json.loads((ROOT/'results.json').read_text(encoding='utf8'))
M = R['mechanisms']
C = ['#126c9b','#d65c22','#168477','#aa3b69','#6b58a5']
ST = ['-','--',':','-.']
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.grid':True,'grid.alpha':.18,'figure.facecolor':'white',
                     'axes.titlesize':13,'axes.labelsize':11,'legend.fontsize':9,
                     'savefig.dpi':150,'lines.linewidth':2})
manifest=[]

def new(nrows=1,ncols=1,w=10.4,h=4.8):
    return plt.subplots(nrows,ncols,figsize=(w,h),layout='constrained',squeeze=False)

def save(fig,name,meaning):
    path=OUT/(name+'.png');fig.savefig(path);plt.close(fig)
    from PIL import Image
    with Image.open(path) as im: width,height=im.size
    manifest.append({'id':name,'path':path.as_posix(),'width':width,'height':height,'meaning':meaning})

def load(seed,name):
    return np.load(ROOT/f'seed-{seed}'/(name+'.npz'))

def context(ax,d):
    ax.plot(d['x_test'],d['truth_test'],color='#333333',ls='--',lw=1.4,label='True curve')
    ax.scatter(d['x_train'],d['y_train'],color='#222222',s=28,zorder=5,label='10 training points')
    ax.set(xlabel='x',ylabel='Prediction')

x=np.array(M['x']);y=np.array(M['y']);theta=np.array(M['theta_star'])
fig,axs=new(1,2)
for ax,pred,title in [(axs[0,0],np.zeros(4),'Before fitting: b = w = 0'),
                      (axs[0,1],theta[0]+theta[1]*x,'Least squares: b = w = 0.9')]:
    ax.scatter(x,y,c=C[0],s=55,label='Observed y',zorder=5)
    ax.plot(x,pred,color=C[1],label='Prediction')
    ax.vlines(x,np.minimum(y,pred),np.maximum(y,pred),color=C[2],ls='--',lw=2,label='Residual')
    ax.set(xlabel='x',ylabel='y',title=title,xticks=x,ylim=(-.3,4.5));ax.legend()
save(fig,'four-points','同四筆資料，逐筆垂直殘差如何隨擬合改變。')

b=np.linspace(-.3,1.6,180);w=np.linspace(-.4,2.4,220)
B,W=np.meshgrid(b,w);Z=np.mean((B[...,None]+W[...,None]*x-y)**2,axis=-1)/2
fig,axs=new(1,2)
for ax,run,label in [(axs[0,0],'raw-rate-0p1','Learning rate 0.1'),
                     (axs[0,1],'raw-rate-2-over-L','Boundary rate 2 / L')]:
    a=np.load(ROOT/f'gd-{run}.npz');q=a['theta'][:31]
    ax.contour(B,W,Z,levels=[.09,.12,.2,.4,.8,1.5,3,5],colors='#b8cbd3',linewidths=.8)
    ax.plot(q[:,0],q[:,1],'-o',color=C[0],ms=3,label='First 30 updates')
    ax.scatter([.9],[.9],c=C[1],marker='*',s=100,label='Optimum',zorder=6)
    ax.set(xlabel='Intercept b',ylabel='Slope w',title=label)
    if run=='raw-rate-0p1':ax.set_ylim(-.4,1.6)
    ax.legend(loc='lower right')
save(fig,'gd-paths','穩定更新向谷底靠近；臨界學習率保留沿陡方向來回的分量。')

fig,axs=new();ax=axs[0,0]
for i,(run,label) in enumerate([('raw-rate-0p1','0.1'),('raw-rate-1-over-L','1 / L'),
                               ('raw-rate-2-over-L','2 / L'),('raw-rate-2p2-over-L','2.2 / L')]):
    a=np.load(ROOT/f'gd-{run}.npz');gap=np.maximum(a['loss']-.0875,1e-15)
    ax.plot(np.arange(len(gap)),gap,ls=ST[i],color=C[i],label=label)
ax.set(yscale='log',xlabel='Gradient updates',ylabel='Objective gap J - J*',title='The same quadratic, four learning rates')
ax.legend(title='Learning rate');save(fig,'learning-rates','固定資料與初始點，學習率決定收斂、持續震盪或發散。')

fig,axs=new(1,2)
for run,label,col,style in [('raw-rate-1-over-L','Original x; rate 1/L',C[0],'-'),
 ('scaled100-stable','100 x; rate 1/L(new)',C[1],'--'),('standardized-rate1','Standardized x; rate 1',C[2],':')]:
    a=np.load(ROOT/f'gd-{run}.npz');gap=np.maximum(a['loss']-.0875,1e-15)
    axs[0,0].plot(np.arange(len(gap)),gap,ls=style,c=col,label=label)
axs[0,0].set_xscale('symlog',linthresh=5)
axs[0,0].set(yscale='log',xlabel='Updates (linear near zero)',ylabel='Objective gap',title='A stable rate can still be slow')
axs[0,0].legend()
for run,label,col,style in [('raw-rate-0p1','Original x',C[0],'-'),('scaled100-same-rate','100 x',C[1],'--')]:
    a=np.load(ROOT/f'gd-{run}.npz');axs[0,1].plot(np.arange(16),a['loss'][:16],c=col,ls=style,label=label)
axs[0,1].set(yscale='log',xlabel='Updates',ylabel='Objective J',title='Keep the old rate 0.1 after changing units')
axs[0,1].legend();save(fig,'feature-scale','改變特徵單位會改變 Hessian；原學習率可能發散，縮小到穩定值又可能很慢。')

q=M['metric_counterexample'];fig,axs=new(1,2)
idx=np.arange(4)
for i,(key,label) in enumerate([('constant_pred','Constant model'),('expanded_pred','Add x')]):
    err=np.abs(np.array(q[key])-q['y'])
    axs[0,0].bar(idx+(i-.5)*.32,err,.32,color=C[i],label=label)
axs[0,0].set(xticks=idx,xticklabels=['x=1','x=-1','x=2','x=-2'],ylabel='Absolute residual',title='Two errors shrink, two appear');axs[0,0].legend()
for i,(key,label) in enumerate([('constant_metrics','Constant model'),('expanded_metrics','Add x')]):
    vals=[q[key]['mse'],q[key]['mae']]
    bars=axs[0,1].bar(np.arange(2)+(i-.5)*.32,vals,.32,color=C[i],label=label)
    axs[0,1].bar_label(bars,fmt='%.2f',padding=3)
axs[0,1].set(xticks=[0,1],xticklabels=['MSE','MAE'],ylim=(0,.75),title='Optimizing squared error changes the ranking');axs[0,1].legend()
save(fig,'metric-counterexample','新增特徵後 MSE .5→.4，MAE .5→.6；用同一個損失比較嵌套模型。')

d=load(17,'inputs');fig,axs=new(2,2,h=7.8)
for ax,degree in zip(axs.flat,[0,1,3,9]):
    a=load(17,f'degree-{degree}');context(ax,d)
    ax.plot(d['x_test'],a['pred_test'],c=C[0],label=f'Degree {degree}')
    ax.set(title=f'Degree {degree}',ylim=(-2,2));ax.legend(loc='upper right')
save(fig,'polynomial-fits','同十筆資料的零、一次、三次與九次模型；九次通過全部訓練點後仍會擺動。')

fig,axs=new(1,3,w=12.0,h=4.5)
for ax,s in zip(axs.flat,R['seeds']):
    rows=s['polynomial_fits'][:10]
    for i,split in enumerate(['train','val','test']):
        ax.plot(range(10),[r['metrics'][split]['rmse'] for r in rows],ST[i],color=C[i],marker=['o','s','^'][i],ms=4,label=split)
    pick=s['selection']['degree']['degree'];ax.axvline(pick,color='#777777',ls=':',lw=1)
    ax.set(title=f'Seed {s["seed"]}; validation picks {pick}',xlabel='Polynomial degree',ylabel='RMSE',xticks=[0,3,6,9],ylim=(0,.85));ax.legend()
save(fig,'degree-errors','各 seed 分開呈現 train／validation／test；驗證集選出的次數為 3、3、6。')

fig,axs=new(1,3,w=12,h=4.5)
for ax,s in zip(axs.flat,R['seeds']):
    a=s['polynomial_fits'][9:];xs=np.arange(9)
    for i,split in enumerate(['train','val','test']):
        ax.plot(xs,[r['metrics'][split]['rmse'] for r in a],ST[i],c=C[i],marker=['o','s','^'][i],ms=4,label=split)
    ax.set(title=f'Seed {s["seed"]}; degree 9',xlabel='Lambda (ordered grid)',ylabel='RMSE',xticks=[0,2,4,6,8],xticklabels=['0','1e-5','.001','.1','10'],ylim=(0,.85));ax.legend()
save(fig,'ridge-errors','九次模型沿固定 λ 網格比較誤差；這三組皆由驗證集選 .001。')

fig,axs=new(2,2,h=7.8)
for ax,name,label in zip(axs.flat,['degree-9','ridge-0.0001','ridge-0.001','ridge-10'],['0','0.0001','0.001','10']):
    a=load(17,name);context(ax,d);ax.plot(d['x_test'],a['pred_test'],c=C[0],label=f'Lambda {label}')
    ax.set(title=f'Degree 9; lambda {label}',ylim=(-2,2));ax.legend(loc='upper right')
save(fig,'ridge-curves','懲罰從零到大值，九次曲線由穿點擺動逐漸縮向平坦。')

fig,axs=new(1,2)
for i,s in enumerate(R['seeds']):
    rows=s['polynomial_fits'][9:];xs=np.arange(9)
    axs[0,0].plot(xs,[r['penalty_norm'] for r in rows],ST[i],c=C[i],marker='o',ms=3,label=f'Seed {s["seed"]}')
    axs[0,1].plot(xs,[r['derivative_rms'] for r in rows],ST[i],c=C[i],marker='o',ms=3,label=f'Seed {s["seed"]}')
for ax in axs.flat:ax.set(xlabel='Lambda (ordered grid)',xticks=[0,2,4,6,8],xticklabels=['0','1e-5','.001','.1','10']);ax.legend()
axs[0,0].set(yscale='log',ylabel='Coefficient penalty norm',title='The penalized coefficient norm decreases')
axs[0,1].set(ylabel='RMS of df/dx on 1000 test x',title='Derivative size can rise between two lambdas')
save(fig,'coefficients-and-slopes','係數範數單調下降；輸入方向導數 RMS 在 .001→.01 卻略升，曲線斜率須直接計算。')

fig,axs=new(1,2)
for ax,name,split,label in [(axs[0,0],'degree-9','train','10 training points'),
                           (axs[0,1],'degree-9-more100','more','100 training points')]:
    a=load(17,name);ax.scatter(d['x_'+split],d['y_'+split],s=18,color='#333333',label=label)
    ax.plot(d['x_test'],d['truth_test'],'--',c='#555555',label='True curve')
    ax.plot(d['x_test'],a['pred_test'],c=C[0],label='Degree 9')
    ax.set(xlabel='x',ylabel='Prediction',title=label,ylim=(-2,2));ax.legend()
save(fig,'more-data','固定九次模型，改用獨立生成的一百筆訓練資料；相同 test 的誤差下降。')

fig,axs=new(1,2)
for ax,lam in [(axs[0,0],0),(axs[0,1],.01)]:
    context(ax,d)
    for i,basis in enumerate(['raw','centered']):
        a=load(17,f'basis-{basis}-lambda{lam:g}')
        ax.plot(d['x_test'],a['pred_test'],c=C[i],ls=ST[i],label=f'{basis} basis')
    if lam:
        a=load(17,'basis-centered-matched-penalty');ax.plot(d['x_test'][::30],a['pred_test'][::30],ls='none',marker='x',ms=5,c=C[2],label='centered, transformed penalty')
    ax.set(title=f'Cubic function family; lambda {lam:g}',ylim=(-1.5,1.5));ax.legend()
save(fig,'basis-and-penalty','換基底但 λ=0 時曲線重合；沿用同一係數 L2 懲罰時不同，轉換懲罰矩陣才恢復一致。')

fig,axs=new(1,2)
for ax,pen in [(axs[0,0],0),(axs[0,1],1)]:
    a=load(17,f'bias-{pen}-shift0');b=load(17,f'bias-{pen}-shift5')
    ax.plot(d['x_test'],a['pred_test'],c=C[0],label='Original target')
    ax.plot(d['x_test'],b['pred_test']-5,c=C[1],ls='--',label='Target +5; prediction -5')
    ax.set(xlabel='x',ylabel='Prediction in original units',title=['Leave intercept unpenalized','Penalize the intercept'][pen],ylim=(-1.4,1));ax.legend()
save(fig,'intercept-shift','目標全加 5 再把預測減回 5：不罰截距時重合，罰截距時改變曲線。')

cd=load(17,'category-data');xx=np.linspace(1,10,120)
fig,axs=new(1,3,w=12,h=4.5)
for ax,kind in zip(axs.flat,['common','intercepts','interactions']):
    a=load(17,'category-'+kind);t=a['theta']
    for g in range(4):
        mask=cd['group_train']==g;ax.scatter(cd['x_train'][mask],cd['y_train'][mask],c=C[g],marker=['o','s','^','x'][g],s=17,alpha=.65)
        pred=(t[0]+t[1]*xx if kind=='common' else t[g]+t[-1]*xx if kind=='intercepts' else t[2*g]+t[2*g+1]*xx)
        ax.plot(xx,pred,c=C[g],ls=ST[g],label=f'Group {g+1}')
    ax.set(title={'common':'One shared line (2 parameters)','intercepts':'Separate intercepts (5)','interactions':'Separate slopes too (8)'}[kind],xlabel='x',ylabel='Prediction',ylim=(-1,37));ax.legend()
save(fig,'category-fits','四種合成類別由共同直線、不同截距，到含類別×x 的獨立斜率。')

fig,axs=new();ax=axs[0,0];A=np.zeros((4,8))
for g in range(4): A[g,2*g:2*g+2]=[1,5]
im=ax.imshow(A,cmap='Blues',vmin=0,vmax=5,aspect='auto')
for g in range(4):
    for j in range(8):ax.text(j,g,f'{A[g,j]:g}',ha='center',va='center',color='white' if A[g,j]>=3 else '#222222',fontsize=13)
ax.set(xticks=range(8),xticklabels=['1(G1)','x*1(G1)','1(G2)','x*1(G2)','1(G3)','x*1(G3)','1(G4)','x*1(G4)'],yticks=range(4),yticklabels=['Group 1, x=5','Group 2, x=5','Group 3, x=5','Group 4, x=5'],title='An interaction design row activates one intercept and one slope')
ax.grid(False);save(fig,'category-design','每一列只啟用該類別的截距與 x 係數；one-hot 本身只有截距效果。')

fig,axs=new()
ax=axs[0,0]
for i,name in enumerate(['degree-3','degree-9','ridge-0.001']):
    a=load(17,name);ax.plot(d['x_extra'],a['pred_extra'],c=C[i],ls=ST[i],label=name)
ax.plot(d['x_extra'],d['truth_extra'],c='#333333',ls=':',label='True curve')
ax.scatter(d['x_train'],d['y_train'],c='#222222',s=22,zorder=5)
ax.axvspan(0,1,color='#eeeeee',zorder=-2);ax.axvline(0,c='#777777',lw=.8);ax.axvline(1,c='#777777',lw=.8)
ax.set_yscale('symlog',linthresh=2)
ax.set(xlabel='x',ylabel='Prediction (linear between -2 and 2)',title='Beyond the observed interval [0, 1]');ax.legend(ncol=2)
save(fig,'extrapolation','灰底是資料範圍；範圍外的多項式值以對稱對數軸完整顯示。')

fig,axs=new()
ax=axs[0,0];ii=np.arange(3)
for j,(key,label) in enumerate([('degree','Validation-selected degree'),('ridge','Validation-selected degree-9 ridge')]):
    vals=[s['selection'][key]['test_rmse'] for s in R['seeds']]
    bars=ax.bar(ii+(j-.5)*.34,vals,.34,color=C[j],label=label)
    ax.bar_label(bars,fmt='%.3f',padding=3)
ax.set(xticks=ii,xticklabels=[f'Seed {s["seed"]}\nDegree {s["selection"]["degree"]["degree"]}' for s in R['seeds']],ylabel='Held-out test RMSE',ylim=(0,.31),title='Test is opened after each validation choice');ax.legend()
save(fig,'selection-results','兩條選模路線各自用 validation 定案；本次較低次模型的 test RMSE 都較低。')

fig,axs=new(1,2)
bb=np.linspace(-1,8,180);ww=np.linspace(-1,4,180);BB,WW=np.meshgrid(bb,ww)
ZZ=(BB+2*WW-7)**2/2
axs[0,0].contour(BB,WW,ZZ,levels=[.01,.1,1,4,10,30],colors=C[0]);axs[0,0].plot(bb,(7-bb)/2,c=C[1],label='b + 2w = 7')
axs[0,0].scatter([7,1],[0,3],c=C[2],s=55,label='Two exact fits');axs[0,0].set(xlabel='b',ylabel='w',title='All inputs x=2: a line of minimizers');axs[0,0].legend()
for b,w,style in [(7,0,'-'),(1,3,'--')]:
    xs=np.linspace(0,4,100);axs[0,1].plot(xs,b+w*xs,style,label=f'b={b}, w={w}')
axs[0,1].scatter([2],[7],c='#222222',s=70,zorder=5);axs[0,1].set(xlabel='x',ylabel='Prediction',title='Same training prediction, different elsewhere');axs[0,1].legend()
save(fig,'rank-deficiency','所有訓練輸入皆為 2 時，b+2w=7 都是最小值，對新輸入的預測卻不同。')

(OUT/'figures.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print(json.dumps({'figures':len(manifest),'manifest':(OUT/'figures.json').as_posix(),'paths':[a['path'] for a in manifest]},ensure_ascii=False))
