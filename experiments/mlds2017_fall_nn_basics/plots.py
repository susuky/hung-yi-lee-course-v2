"""Render figures from saved numerical runs, without retraining."""
from pathlib import Path
import json, shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from numerics import sigmoid, xor_forward
from extensions import ridge_bump
ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent.parent
OUT=ROOT/'outputs/figures';OUT.mkdir(parents=True,exist_ok=True)
PUBLIC=PROJECT/'assets/plots/mlds2017-fall-nn-basics' if (PROJECT/'sources/catalog.json').exists() else ROOT/'rendered';PUBLIC.mkdir(parents=True,exist_ok=True)
D=json.loads((ROOT/'outputs/results.json').read_text(encoding='utf-8'))
plt.rcParams.update({'font.family':['DejaVu Sans','Microsoft JhengHei'],'font.size':12,'axes.unicode_minus':False,
                     'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'#ffffff',
                     'axes.titleweight':'bold','axes.labelcolor':'#253246','text.color':'#253246',
                     'grid.color':'#dce3eb','grid.alpha':.6})
BLUE='#2563a6';ORANGE='#d45e2b';GREEN='#188570';GRAY='#7d8590'
FIGS=[]
def save(fig,name):
    fig.savefig(OUT/(name+'.png'),dpi=150,bbox_inches='tight',facecolor='white')
    plt.close(fig);shutil.copy2(OUT/(name+'.png'),PUBLIC/(name+'.png'));FIGS.append(name)
def axes(n=1,m=1,size=(10,5)):
    return plt.subplots(n,m,figsize=size,constrained_layout=True)
def labelbars(ax,bars,fmt='.3f'):
    for b in bars: ax.annotate(format(b.get_height(),fmt),(b.get_x()+b.get_width()/2,b.get_height()),ha='center',va='bottom',xytext=(0,4),textcoords='offset points')
s=D['single_neuron']
f,a=axes(1,2,(11,4.5))
a[0].bar(['w₁x₁','w₂x₂','b'],[.8,.7,-.2],color=[BLUE,BLUE,ORANGE])
a[0].axhline(0,color=GRAY,lw=1);a[0].set(title='先加總：0.8 + 0.7 − 0.2 = 1.3',ylabel='對 z 的貢獻')
b=a[1].bar(['更新前','一次更新後'],[s['p'],s['p_after']],color=[BLUE,GREEN]);labelbars(a[1],b,'.6f')
a[1].axhline(1,color=ORANGE,ls='--',label='目標 y = 1');a[1].set_ylim(0,1.15)
a[1].set(title='機率更接近目標',ylabel='sigmoid 輸出');a[1].legend()
a[1].text(.5,.15,f"平方誤差\n{s['squared_loss']:.6f} → {s['loss_after']:.6f}",ha='center',transform=a[1].transAxes,bbox=dict(facecolor='white',edgecolor='none',alpha=.94))
save(f,'neuron-step')
f,a=axes(1,2,(11,4.6));xx=np.linspace(-5,5,400)
for b,c in [(-2,ORANGE),(0,GRAY),(2,BLUE)]:a[0].plot(xx,sigmoid(xx+b),label=f'b = {b}',c=c,lw=2.4)
a[0].axhline(.5,color=GRAY,ls=':',lw=1);a[0].set(title='w = 1：加大 b，門檻往左移',xlabel='x',ylabel='σ(x + b)');a[0].legend()
bb=D['bias'];fx=np.array(bb['feature_x']);fp=sigmoid(bb['feature_w']*fx+bb['feature_b'])
a[1].plot(xx,sigmoid(1.7*xx+.4),c=BLUE,lw=2);a[1].scatter(fx,fp,c=ORANGE,s=60,zorder=3)
a[1].axhline(bb['probability_at_zero'],color=GREEN,ls='--',label=f"x=0：{bb['probability_at_zero']:.4f}")
a[1].axhline(bb['mean_feature_probability'],color=ORANGE,ls=':',label=f"四筆平均：{bb['mean_feature_probability']:.4f}")
a[1].set(title='有特徵時，看清楚條件基準',xlabel='x',ylabel='σ(1.7x + 0.4)');a[1].legend(loc='lower right')
save(f,'bias-shift')
grid=np.linspace(-.25,1.25,201);gx,gy=np.meshgrid(grid,grid)
H1=sigmoid(20*(gx+gy)-10);H2=sigmoid(20*(gx+gy)-30);Y=sigmoid(20*H1-40*H2-10)
f,a=axes(1,3,(12.8,4.4))
for ax,z,title in zip(a,[H1,H2,Y],['隱藏單元 1：近似 OR','隱藏單元 2：近似 AND','輸出：OR − 2 AND，再過門檻']):
    ax.pcolormesh(gx,gy,z,cmap='Blues',vmin=0,vmax=1,shading='auto',rasterized=True)
    ax.contour(gx,gy,z,levels=[.5],colors=ORANGE,linewidths=1.7)
    for x,y,t in zip([0,0,1,1],[0,1,0,1],[0,1,1,0]):
        ax.scatter(x,y,s=90,facecolor='white',edgecolor='black',zorder=4)
        ax.annotate(str(t),(x,y),ha='center',va='center',fontsize=10,zorder=5)
    ax.set(title=title,xlabel='x₁',ylabel='x₂',aspect='equal',xticks=[0,1],yticks=[0,1])
f.suptitle('圓圈內是 XOR 目標；橘線是各輸出的 0.5 邊界',fontsize=13)
save(f,'xor-construction')
g=np.linspace(-1.5,1.5,85);gx,gy=np.meshgrid(g,g);rx,ry,bump=ridge_bump(gx,gy)
f=plt.figure(figsize=(13,4.5),layout='constrained')
for i,(z,title) in enumerate([(sigmoid(12*gx),'一道平滑階梯'),(rx,'兩道相反階梯 → 條狀隆起'),(bump,'兩條垂直隆起 → 局部小丘')],1):
    ax=f.add_subplot(1,3,i,projection='3d');ax.plot_surface(gx,gy,z,cmap='viridis',linewidth=0,rasterized=True)
    ax.set(title=title,xlabel='x₁',ylabel='x₂',zlim=(0,1.05));ax.view_init(27,-57)
save(f,'ridge-bump')
m=D['matrix'];f,a=axes(2,4,(13,6.8))
entries=[('W¹：3 × 2',m['W1']),('x：2 × 1',np.array(m['x'])[:,None]),('b¹：3 × 1',np.array(m['b1'])[:,None]),('z¹ = W¹x + b¹',np.array(m['z1'])[:,None]),
('W²：2 × 3',m['W2']),('a¹ = σ(z¹)',np.array(m['a1'])[:,None]),('b²：2 × 1',np.array(m['b2'])[:,None]),('z² = W²a¹ + b²',np.array(m['z2'])[:,None])]
for ax,(title,arr) in zip(a.flat,entries):
    arr=np.array(arr);ax.imshow(arr,cmap='RdBu_r',vmin=-2,vmax=2,aspect='auto')
    for (i,j),v in np.ndenumerate(arr):ax.text(j,i,f'{v:.4f}'.rstrip('0').rstrip('.'),ha='center',va='center',fontsize=14,color='black'if abs(v)<1.4 else 'white')
    ax.set(title=title,xticks=[],yticks=[]);[sp.set_visible(False)for sp in ax.spines.values()]
save(f,'matrix-forward')
f,a=axes(2,3,(11,7.8));x=np.linspace(-4,4,801)
a[0,0].plot(x,np.heaviside(x,.5),c=BLUE,label='step');a[0,0].plot(x,np.sign(x),c=ORANGE,ls='--',label='sign');a[0,0].set_title('硬門檻');a[0,0].legend()
a[0,1].plot(x,x,c=BLUE);a[0,1].set_title('linear：x')
a[0,2].plot(x,np.clip(x+.5,0,1),c=BLUE);a[0,2].set_title('飽和分段線性：clip(x + 0.5, 0, 1)')
a[1,0].plot(x,sigmoid(x),c=BLUE);a[1,0].set_title('sigmoid：0 到 1 之間')
a[1,1].plot(x,np.tanh(x),c=BLUE);a[1,1].set_title('tanh：−1 到 1 之間')
a[1,2].plot(x,np.maximum(x,0),c=BLUE,label='ReLU');a[1,2].plot(x,np.logaddexp(0,x),c=ORANGE,label='softplus');a[1,2].set_title('正半軸可以繼續增加');a[1,2].legend()
for ax in a.flat:ax.axhline(0,c=GRAY,lw=.6);ax.axvline(0,c=GRAY,lw=.6);ax.set_xlabel('輸入 z');ax.grid()
save(f,'activation-functions')
f,a=axes(1,3,(13,4.5));p=np.linspace(.01,.99,300);margin=np.linspace(-2,3,400)
a[0].plot(p,-np.log(p),c=BLUE,label='y=1：−log p');a[0].plot(p,-np.log1p(-p),c=ORANGE,label='y=0：−log(1−p)');a[0].set(title='BCE：回答錯又很有信心，損失更高',xlabel='預測為正類的機率 p',ylabel='loss');a[0].legend()
a[1].plot(margin,np.maximum(0,1-margin),c=BLUE,label='hinge')
a[1].plot(margin,(1-margin)**2,c=ORANGE,label='squared margin')
a[1].plot(margin,np.logaddexp(0,-margin),c=GREEN,label='logistic')
a[1].set(title='margin = t z，標籤 t 是 ±1',xlabel='margin',ylim=(0,10));a[1].legend()
vals=[-np.log(.7),-np.log(.1)]
b=a[2].bar(['正確類別機率 0.7','正確類別機率 0.1'],vals,color=[GREEN,ORANGE]);labelbars(a[2],b)
a[2].set(title='多類別交叉熵：讀目標那一格',ylabel='−log p_target',ylim=(0,2.8))
save(f,'loss-functions')
f,a=axes(1,2,(11.5,4.8))
terms=[2*(s['p']-1),s['p']*(1-s['p']),s['chain']]
b=a[0].bar(['∂ℓ/∂p','∂p/∂z','相乘：∂ℓ/∂z'],terms,color=[ORANGE,BLUE,GREEN])
for bar,val in zip(b,terms):a[0].text(bar.get_x()+bar.get_width()/2,val+(.018 if val>=0 else -.018),f'{val:.6f}',ha='center',va='bottom'if val>=0 else 'top')
a[0].set(title='鏈鎖律：沿著計算路徑相乘',ylim=(-.53,.25));a[0].axhline(0,c=GRAY,lw=.8)
idx=np.arange(3);width=.32
a[1].bar(idx-width/2,s['gradient'],width,label='平方誤差',color=BLUE)
a[1].bar(idx+width/2,s['bce_logit_gradient'],width,label='BCE',color=ORANGE)
a[1].set(xticks=idx,xticklabels=['w₁','w₂','b'],title='同一筆資料、不同 loss 的梯度',ylabel='梯度');a[1].legend()
save(f,'chain-rule')
f,a=axes(1,2,(11.5,4.8))
for row in D['descent']['one_dimension']:
    t=np.array(row['trace']);lab=f"η={row['learning_rate']:g}"
    a[0].plot(t[:,0],t[:,1],marker='o',ms=3,label=lab)
    a[1].plot(t[:,0],t[:,2],marker='o',ms=3,label=lab)
a[0].axhline(3,c=GRAY,ls='--');a[0].set(title='參數走到哪裡？',xlabel='更新次數',ylabel='θ')
a[1].set_yscale('symlog',linthresh=1e-6);a[1].set(title='C(θ) = (θ − 3)²',xlabel='更新次數',ylabel='平方誤差（對稱對數軸）');a[1].legend(ncol=2)
save(f,'descent-learning-rates')
f,a=axes(1,3,(12,4.5));xx,yy=np.meshgrid(np.linspace(-.3,3.3,100),np.linspace(-1.3,1.3,100));cost=.5*xx**2+10*yy**2
for ax,row in zip(a,D['descent']['two_dimension']):
    t=np.array(row['trace']);ax.contour(xx,yy,cost,levels=[.1,.5,1,2,4,8,12,18],cmap='Blues')
    ax.plot(t[:,1],t[:,2],'-o',c=ORANGE,ms=2.5);ax.scatter(0,0,marker='*',s=110,c=GREEN,zorder=3)
    ax.set(title=f"η = {row['learning_rate']}",xlabel='θ₁',ylabel='θ₂',xlim=(-.3,3.3),ylim=(-1.3,1.3))
a[2].text(.03,.03,'超出圖框的路徑繼續發散',transform=a[2].transAxes,fontsize=10,bbox=dict(facecolor='white',edgecolor='none',alpha=.94))
f.suptitle('同時更新兩個參數：C = 0.5 θ₁² + 10 θ₂²',fontsize=14)
save(f,'descent-two-dimensions')
f,a=axes(1,2,(11,4.6));xx=np.linspace(-1.9,1.9,400);cc=.25*xx**4-.5*xx**2+.15*xx
a[0].plot(xx,cc,c=GRAY,lw=2)
for row,c in zip(D['descent']['nonconvex'],[BLUE,GREEN,ORANGE]):
    t=np.array(row['trace']);a[0].scatter(t[0,1],t[0,2],c=c,s=55);a[0].scatter(t[-1,1],t[-1,2],c=c,s=90,marker='x')
    a[1].plot(t[:,0],t[:,2],c=c,label=f"起點 {row['initial']:g}")
a[0].set(title='圓點：起點；叉號：200 次後',xlabel='θ',ylabel='C(θ)')
a[1].set(title='左右兩個谷底的高度不同',xlabel='更新次數',ylabel='C(θ)');a[1].legend()
save(f,'local-minima')
batch=D['batch'];f,a=axes(1,2,(11,4.5));pp=np.array(batch['per_example_gradient']);full=np.array(batch['full_mean_gradient'])
for i in range(3):a[0].plot(np.arange(1,9),pp[:,i],'o-',label=['w₁','w₂','b'][i])
a[0].set(title='固定同一組 θ：每筆資料的梯度',xlabel='樣本編號',ylabel='梯度');a[0].legend()
rows=batch['uniform_subsets'];vals=[r['mean_squared_gradient_error']for r in rows]
b=a[1].bar([str(r['batch_size'])for r in rows],vals,color=[ORANGE,BLUE,GREEN,GRAY]);labelbars(a[1],b,'.4f')
a[1].set(title='窮舉所有等機率、不重複的批次',xlabel='batch size',ylabel='E[‖g_batch − g_full‖²]',ylim=(0,.9))
save(f,'batch-gradients')
be=D['benchmark'];times=[be['timings'][k]['median_seconds']*1000 for k in ['64_matrix_vector_calls','one_matrix_matrix_call']]
f,a=axes(1,2,(11,4.6))
b=a[0].bar(['64 次 matrix-vector','1 次 matrix-matrix'],times,color=[ORANGE,BLUE]);labelbars(a[0],b,'.4f')
a[0].set(title='同一份 W 和 64 個輸入',ylabel='15 次量測的中位數（毫秒）',ylim=(0,max(times)*1.22))
a[1].axis('off');a[1].text(.03,.92,'W：256 × 128\nX：128 × 64\nWX：256 × 64',va='top',fontsize=22,linespacing=1.6)
a[1].text(.03,.36,f"float64 / NumPy {be['numpy_version']}\n預熱 3 次，量測 15 次\n兩種結果的最大差：{be['max_abs_difference']:.2e}",va='top',fontsize=13,linespacing=1.8)
save(f,'batch-computation')
f,a=axes(1,2,(11,4.8))
for row in D['xor_training']:
    label='全零權重與 bias'if row['zero_initialization']else f"隨機權重 seed {row['seed']}、bias=0"
    a[0].plot([q['step']for q in row['trace']],[q['loss']for q in row['trace']],label=label)
    a[1].plot(np.arange(4),row['probabilities'],'o-',label=label)
a[0].set_yscale('log');a[0].set(title='同一個 2 → 2 → 1 XOR 網路',xlabel='更新次數',ylabel='平均 BCE');a[0].legend(fontsize=9)
a[1].plot(np.arange(4),[0,1,1,0],'x',c='black',ms=10,label='目標')
a[1].set(xticks=range(4),xticklabels=['00','01','10','11'],title='2000 次後，四個輸入的答案',xlabel='(x₁, x₂)',ylabel='預測機率',ylim=(-.05,1.05))
save(f,'xor-training')
ov=D['overfit'];f,a=axes(1,3,(12.5,4.8))
for ax,row in zip(a,ov['models']):
    ax.plot(ov['grid'],ov['truth'],c=ORANGE,label='真實曲線',lw=2)
    ax.plot(ov['grid'],row['grid_prediction'],c=BLUE,label='擬合曲線')
    ax.scatter(ov['training_x'],ov['training_y'],c=BLUE,s=23,alpha=.75,label='16 筆訓練資料')
    ax.set(title=f"{row['degree']} 次多項式",xlabel='x',ylim=(-.6,1.8))
    ax.text(.04,.95,f"訓練 MSE {row['training_mse']:.5f}\n驗證 MSE {row['validation_mse']:.5f}",va='top',transform=ax.transAxes,fontsize=11,bbox=dict(facecolor='white',edgecolor='none',alpha=.9))
a[2].legend(loc='lower right',fontsize=9);f.suptitle('同一組資料：由 160 筆新驗證資料挑選，2 次多項式較好',fontsize=13)
save(f,'overfit')
f,a=axes(1,2,(11,4.5))
for row,c in zip(D['shuffle']['rows'],[BLUE,ORANGE]):
    t=row['trace'];lab='先 +1，後 −1'if row['order'][0]>0 else '先 −1，後 +1'
    a[0].plot([v['step']for v in t],[v['w']for v in t],'o-',c=c,label=lab)
    a[1].bar(lab,row['final_w'],color=c)
a[0].set(title='同樣兩筆資料，第二步的起點不同',xlabel='更新次數',ylabel='w',xticks=[0,1,2]);a[0].legend()
a[1].axhline(0,c=GRAY,lw=1);a[1].set(title='一個 epoch 後：−0.01 與 +0.01',ylabel='最後的 w',ylim=(-.014,.014))
save(f,'shuffle-order')
myth=json.loads((ROOT/'inputs/mythbusters-results.json').read_text(encoding='utf-8'))
f,a=axes(1,2,(11.5,5))
for ax,protocol,title in zip(a,['fixed_examples','fixed_updates'],['固定看過 18,432 筆','固定更新 576 次']):
    rows=[r for r in myth['aggregate']if r['protocol']==protocol];pos=np.arange(3)
    vals=np.array([r['test_accuracy_mean']for r in rows])*100
    err=np.array([r['test_accuracy_sd']for r in rows])*100
    ax.errorbar(pos,vals,yerr=err,fmt='o-',color=BLUE,capsize=5,lw=2,label='三個 seed 平均 ± 樣本 SD')
    for i,r in enumerate(rows):
        seeds=[q for q in myth['results']if q['protocol']==protocol and q['batch_size']==r['batch_size']]
        ax.scatter(np.full(3,i)+np.linspace(-.07,.07,3),[q['test']['accuracy']*100 for q in seeds],s=25,c=ORANGE,zorder=4)
    ax.set(title=title,xticks=pos,xticklabels=['B=1','B=32','B=128'],ylabel='測試準確率（%）',ylim=(50,100));ax.grid(axis='y')
a[0].legend(fontsize=10);f.suptitle('同一架構、學習率與配對資料流；先說清楚比較預算',fontsize=14)
save(f,'mnist-budget')
manifest={'figures':[{'name':n,'source':str(OUT/(n+'.png')),'public':str(PUBLIC/(n+'.png'))}for n in FIGS],'count':len(FIGS),'training_rerun':False}
(OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'count':len(FIGS),'figures':FIGS},ensure_ascii=False))
