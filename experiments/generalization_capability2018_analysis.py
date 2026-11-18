"""Read saved MNIST runs and compute capacity/generalization mechanisms."""
from pathlib import Path
import json, itertools, math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from matplotlib.ticker import FuncFormatter,NullFormatter
from generalization_capability2018 import load_mnist
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/results/generalization-capability2018'
FIG=ROOT/'assets/diagrams/generalization-capability2018'
FIG.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':['Microsoft JhengHei','DejaVu Sans'],'mathtext.fontset':'stix','font.size':12,'axes.spines.top':False,'axes.spines.right':False,
 'axes.titlesize':15,'axes.labelsize':12,'figure.facecolor':'#faf9f5','axes.facecolor':'#faf9f5','savefig.facecolor':'#faf9f5','axes.unicode_minus':False})
colors={'clean':'#166b81','fixed':'#ba4b38','reshuffle':'#8c6bb1'}
figures=[]
def save(fig,name,title,details):
    for ax in fig.axes:
        if ax.get_xscale()=='log':
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value,pos: format(value,'.0e') if value>=1e6 or value<.001 else format(value,'g')));ax.xaxis.set_minor_formatter(NullFormatter())
        if ax.get_yscale()=='log':
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value,pos: format(value,'.0e') if value>=1e6 or value<.001 else format(value,'g')));ax.yaxis.set_minor_formatter(NullFormatter())
    png=FIG/(name+'.png');webp=FIG/(name+'.webp')
    fig.savefig(png,dpi=155,bbox_inches='tight');plt.close(fig)
    im=Image.open(png).convert('RGB');im.save(webp,quality=91)
    figures.append({'id':name,'title':title,'path':webp.relative_to(ROOT).as_posix(),'png':png.relative_to(ROOT).as_posix(),'width':im.width,'height':im.height,'details':details})
def jdefault(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x).__name__)
result=json.loads((OUT/'results.json').read_text(encoding='utf-8'))
runs=result['results']
widths=result['widths'];seeds=result['seeds']
by={r['name']:r for r in runs}
summary=[]
for w in widths:
    rs=[by[f'w{w}-s{s}-clean'] for s in seeds]
    row={'width':w,'parameters':2*w*w+797*w+10}
    for field in ['train_assigned','test_true']:
        for metric in ['loss','accuracy']:
            a=np.array([r['final'][field][metric] for r in rs])
            row[field+'_'+metric]={'values':a,'mean':a.mean(),'minimum':a.min(),'maximum':a.max(),'std':a.std(ddof=1)}
    summary.append(row)
# 1 Capacity is tested with fixed points and all binary assignments.
pts=np.array([[0.,0.],[1.,0.],[0.,1.]])
patterns=np.array(list(itertools.product([-1,1],repeat=3)))
coef=np.column_stack([patterns[:,0],patterns[:,1]-patterns[:,0],patterns[:,2]-patterns[:,0]])
fig,axs=plt.subplots(2,4,figsize=(13.5,6.4))
grid=np.linspace(-.3,1.3,150);xx,yy=np.meshgrid(grid,grid)
for ax,y,c in zip(axs.flat,patterns,coef):
    score=c[0]+c[1]*xx+c[2]*yy
    ax.contourf(xx,yy,score,levels=[-100,0,100],colors=['#f6d7cf','#d2e9ef'],alpha=.8)
    if c[1] or c[2]:ax.contour(xx,yy,score,levels=[0],colors=['#45575d'],linewidths=1)
    ax.scatter(pts[:,0],pts[:,1],c=np.where(y>0,'#166b81','#ba4b38'),s=85,edgecolors='white',linewidths=1.3)
    for k,(x,z) in enumerate(pts):ax.text(x+.06,z+.06,str(int(y[k])),fontsize=10)
    ax.set_title(f"b={c[0]:g}, a=({c[1]:g},{c[2]:g})",fontsize=11);ax.set_aspect('equal');ax.set_xticks([0,1]);ax.set_yticks([0,1])
fig.subplots_adjust(hspace=.42)
fig.suptitle('固定三個點，八種標記都能用直線分開',y=1.02)
save(fig,'vc-three-eight','三點的八種標記',{'points':pts,'labels':patterns,'coefficients_bias_first':coef})
quad=np.array([[0.,0.],[1.,0.],[0.,1.],[1.,1.]])
qp=np.array(list(itertools.product([-1,1],repeat=4)));solutions=[]
candidates=sorted(itertools.product(range(-4,5),repeat=3),key=lambda c:(sum(abs(v) for v in c),c))
for y in qp:
    found=next((c for c in candidates if np.all(y*(np.column_stack([np.ones(4),quad])@c)>=1)),None)
    solutions.append(found)
fig,axs=plt.subplots(1,2,figsize=(10,4.2))
for ax,y in zip(axs,[np.array([1,-1,-1,1]),np.array([-1,1,1,-1])]):
    ax.plot([0,1],[0,1],color=('#166b81' if y[0]>0 else '#ba4b38'),lw=2);ax.plot([0,1],[1,0],color=('#166b81' if y[1]>0 else '#ba4b38'),lw=2)
    ax.scatter(quad[:,0],quad[:,1],c=np.where(y>0,'#166b81','#ba4b38'),s=150,zorder=3)
    ax.scatter([.5],[.5],c='#222',marker='x',s=90,zorder=4)
    for (x,z),v in zip(quad,y):ax.text(x+.04,z+.04,str(v))
    ax.set(xlim=(-.2,1.2),ylim=(-.2,1.2),xticks=[0,.5,1],yticks=[0,.5,1],title='兩類的中點落在同一個位置')
    ax.set_aspect('equal')
fig.suptitle('四個方形頂點：16 種標記中，這兩種 XOR 分不開',y=1.04)
save(fig,'xor-midpoint','XOR 的中點衝突',{'points':quad,'separable_count':sum(c is not None for c in solutions),'labels':qp,'integer_separators':solutions})
# 3 A finite-class bound.
n=np.geomspace(10,100000,180);Hs=[2,100,1000000]
fig,ax=plt.subplots(figsize=(9,4.6))
for H,col in zip(Hs,['#166b81','#ba4b38','#8c6bb1']):
    ax.plot(n,np.sqrt(np.log(2*H/.05)/(2*n)),label=f'H = {H:,}',color=col,lw=2)
ax.set(xscale='log',yscale='log',xlabel='訓練樣本數 n',ylabel='兩側一致界的 ε',title='固定有限函數集合：更多樣本縮小上界，更多選項放寬上界')
ax.legend(title='δ = 0.05');ax.grid(alpha=.2)
save(fig,'finite-class-bound','有限函數集合的泛化界',{'delta':.05,'class_sizes':Hs,'sample_counts':n})
# 4 Random-label finite ReLU interpolation.
X=np.array([[-1,-.5],[-.5,.8],[0,-.4],[.2,.7],[.5,-.7],[.7,.2],[1,.9]])
a=np.array([1.,.3]);target=np.array([.6,-.7,.5,1.,-.4,.8,-.2])
perm=np.argsort(X@a);X=X[perm];target=target[perm];t=X@a
b=np.r_[t[0]-.25,(t[:-1]+t[1:])/2];A=np.maximum(t[:,None]-b[None,:],0);iw=np.linalg.solve(A,target)
tt=np.linspace(t[0]-.2,t[-1]+.2,500);pred=np.maximum(tt[:,None]-b[None,:],0)@iw
fig,axs=plt.subplots(1,2,figsize=(11,4.4))
im=axs[0].imshow(A,cmap='Blues');fig.colorbar(im,ax=axs[0],shrink=.8)
axs[0].set(xlabel='ReLU 單元 j',ylabel='資料 i',title='投影排序後的下三角矩陣')
axs[1].plot(tt,pred,color='#166b81',lw=2);axs[1].scatter(t,target,color='#ba4b38',s=65,zorder=3)
axs[1].set(xlabel='t = a dot x',ylabel='輸出',title='解 Aw = y：七個任意目標都穿過')
axs[1].grid(alpha=.2)
save(fig,'relu-random-interpolation','有限資料的 ReLU 插值',{'X':X,'a':a,'target':target,'thresholds':b,'matrix':A,'output_weights':iw,'residual_max':np.max(np.abs(A@iw-target)),'shared_free_parameters':2*len(t)+X.shape[1],'untied_dense_parameters':len(t)*(X.shape[1]+2)})
# 5 Accuracy and CE use different information.
scale=np.linspace(.01,8,400)
loss=(3*np.logaddexp(0,-scale)+np.logaddexp(0,scale))/4
fig,ax=plt.subplots(figsize=(9,4.4))
ax.plot(scale,loss,color='#ba4b38',lw=2,label='四筆資料的平均交叉熵')
ax.axvline(np.log(3),color='#777',ls='--',label='CE 最小值：倍率 ln 3')
ax.set(xlabel='所有 logits 的倍率',ylabel='交叉熵',title='同樣答對三題：信心繼續變大，loss 會先降後升')
ax2=ax.twinx();ax2.plot(scale,np.full_like(scale,.75),color='#166b81',lw=2,label='準確率固定75%');ax2.set(ylim=(0,1),ylabel='準確率')
ax.legend(loc='upper left');ax2.legend(loc='upper right');ax.grid(alpha=.18)
save(fig,'accuracy-crossentropy','準確率與交叉熵',{'margins':[1,1,1,-1],'scales':[.1,1,math.log(3),3,8],'losses':[(3*np.logaddexp(0,-s)+np.logaddexp(0,s))/4 for s in [.1,1,math.log(3),3,8]],'accuracy':.75})
# 6 One model class; an optimizer can preserve invisible directions.
LX=np.array([[1.,0.,1.],[0.,1.,1.]]);ly=np.ones(2);v=np.array([1.,1.,-1.])
minimum=LX.T@np.linalg.solve(LX@LX.T,ly);trajectories=[]
for alpha in [0.,10.]:
    z=alpha*v;hist=[z.copy()]
    for it in range(100):
        z=z-.2*(LX.T@(LX@z-ly))/len(ly);hist.append(z.copy())
    trajectories.append(np.array(hist))
fig,axs=plt.subplots(1,2,figsize=(11,4.4))
for traj,label,col in zip(trajectories,['零初始化','初始化多 10v'],['#166b81','#ba4b38']):
    ls=np.sum((traj@LX.T-ly)**2,axis=1)/(2*len(ly))
    axs[0].semilogy(np.arange(101),np.maximum(ls,1e-32),label=label,color=col)
    axs[1].plot(np.arange(101),np.linalg.norm(traj,axis=1),label=label,color=col)
axs[0].set(xlabel='梯度更新',ylabel='訓練平方損失',title='兩條訓練曲線重疊');axs[1].set(xlabel='梯度更新',ylabel='參數 L2 範數',title='資料看不到的 v 分量一直保留')
for ax in axs:ax.legend();ax.grid(alpha=.2)
save(fig,'linear-implicit-bias','線性梯度下降保留零空間分量',{'X':LX,'y':ly,'null_direction':v,'minimum_norm_solution':minimum,'step_size':.2,'trajectories':trajectories})
# Main-run plots. Every dot is a saved run.
P=np.array([z['parameters'] for z in summary])
fig,axs=plt.subplots(1,2,figsize=(12.5,4.6))
for seed,col in zip(seeds,['#166b81','#ba4b38','#8c6bb1']):
    rs=[by[f'w{w}-s{seed}-clean'] for w in widths]
    for ax,field in zip(axs,['train_assigned','test_true']):
        ax.plot(P,[100*r['final'][field]['accuracy'] for r in rs],'-o',label=f'seed {seed}',color=col,ms=4)
for ax,tit in zip(axs,['訓練集：寬度 12 起全部答對','測試集：答對訓練集後仍有差距']):
    ax.set(xscale='log',xlabel='參數數量（10 種寬度）',ylabel='準確率 %',title=tit);ax.grid(alpha=.2);ax.legend()
save(fig,'width-accuracy','十種寬度的訓練與測試準確率',{'seeds':seeds,'widths':widths,'summary':summary})
fig,axs=plt.subplots(1,2,figsize=(12.5,4.6))
for seed,col in zip(seeds,['#166b81','#ba4b38','#8c6bb1']):
    rs=[by[f'w{w}-s{seed}-clean'] for w in widths]
    for ax,field in zip(axs,['train_assigned','test_true']):
        ax.plot(P,[r['final'][field]['loss'] for r in rs],'-o',label=f'seed {seed}',color=col,ms=4)
for ax,tit in zip(axs,['訓練 loss 繼續縮小','測試 loss 的變化']):
    ax.set(xscale='log',yscale='log',xlabel='參數數量',ylabel='交叉熵（對數軸）',title=tit);ax.grid(alpha=.2);ax.legend()
save(fig,'width-loss','十種寬度的訓練與測試交叉熵',{})
fig,axs=plt.subplots(1,2,figsize=(11.5,4.4))
for k,(field,metric) in enumerate([('test_true','accuracy'),('test_true','loss')]):
    vals=np.array([[by[f'w{w}-s{s}-clean']['final'][field][metric] for s in seeds] for w in widths])
    if metric=='accuracy':vals*=100
    axs[k].plot(widths,vals.mean(1),'-o',color='#166b81',label='三次平均')
    axs[k].fill_between(widths,vals.min(1),vals.max(1),color='#166b81',alpha=.16,label='最小至最大')
    axs[k].set(xscale='log',xlabel='每層寬度',ylabel='測試準確率 %' if metric=='accuracy' else '測試交叉熵')
    axs[k].legend();axs[k].grid(alpha=.2)
fig.suptitle('三次結果的平均與範圍：陰影從最小值到最大值',y=1.02)
save(fig,'width-summary','寬度比較的平均與範圍',{'range_type':'minimum_to_maximum_of_three_runs'})
fig,axs=plt.subplots(1,2,figsize=(11.5,4.4))
for w,col in zip([4,12,64,256],['#8c6bb1','#b88a31','#ba4b38','#166b81']):
    hist=by[f'w{w}-s11-clean']['history'];ep=[h['epoch'] for h in hist]
    axs[0].plot(ep,[h['train_assigned']['accuracy']*100 for h in hist],'-o',label=f'寬 {w}',color=col,ms=3)
    axs[1].plot(ep,[h['test_true']['accuracy']*100 for h in hist],'-o',label=f'寬 {w}',color=col,ms=3)
for ax,tit in zip(axs,['訓練集','測試集']):
    ax.set(xlabel='epoch',ylabel='準確率 %',title=tit);ax.legend();ax.grid(alpha=.2)
fig.suptitle('固定 seed 11，直接看學習過程',y=1.02)
save(fig,'width-learning-curves','四種寬度的學習過程',{'seed':11,'widths':[4,12,64,256]})
# Label conditions, paired initial states and orders.
names={'clean':'真實標籤','fixed':'固定亂標籤','reshuffle':'每輪重洗標籤'}
fig,axs=plt.subplots(1,2,figsize=(12,4.6))
for cond in names:
    hist=by[f'w256-s11-{cond}']['history'];ep=[h['epoch'] for h in hist]
    axs[0].semilogy(ep,[h['train_assigned']['loss'] for h in hist],'-o',color=colors[cond],label=names[cond],ms=3)
    axs[1].plot(ep,[100*h['train_assigned']['accuracy'] for h in hist],'-o',color=colors[cond],label=names[cond],ms=3)
axs[0].axhline(np.log(10),ls=':',color='#888',label='均勻猜測 ln 10')
axs[0].set(ylabel='當前訓練標籤的 CE',xlabel='epoch');axs[1].set(ylabel='當前訓練標籤的準確率 %',xlabel='epoch')
for ax in axs:ax.legend();ax.grid(alpha=.2)
fig.suptitle('同一組初始權重與批次順序：只改標籤規則（seed 11）',y=1.02)
save(fig,'label-learning-curves','固定亂標籤與每輪重洗的訓練',{'seed':11,'width':256})
fig,axs=plt.subplots(1,3,figsize=(13.5,4.4),sharey=True)
for ax,field,title in zip(axs,['train_assigned','test_true','test_random'],['記住指定訓練答案','測試原本數字標籤','測試獨立均勻亂標籤']):
    for k,cond in enumerate(names):
        vals=[100*by[f'w256-s{s}-{cond}']['final'][field]['accuracy'] for s in seeds]
        ax.scatter(np.array([-0.13,0,.13])+k,vals,color=colors[cond],s=60,zorder=3)
        ax.hlines(np.mean(vals),k-.25,k+.25,color=colors[cond],lw=2)
    ax.axhline(10,color='#888',ls=':',lw=1);ax.set(xticks=range(3),xticklabels=['真實','固定亂標籤','每輪重洗'],title=title,ylim=(0,105));ax.tick_params(axis='x',rotation=15);ax.grid(axis='y',alpha=.2)
axs[0].set_ylabel('準確率 %')
save(fig,'label-final-accuracy','三種標籤規則的最終準確率',{'seeds':seeds})
fig,axs=plt.subplots(1,2,figsize=(11.5,4.4))
for cond in names:
    hs=by[f'w256-s11-{cond}']['history'];ep=[h['epoch'] for h in hs]
    axs[0].plot(ep,[h['test_true']['loss'] for h in hs],'-o',label=names[cond],color=colors[cond],ms=3)
    axs[1].plot(ep,[h['test_random']['loss'] for h in hs],'-o',label=names[cond],color=colors[cond],ms=3)
for ax,title in zip(axs,['測試真實數字標籤','測試獨立均勻亂標籤']):
    ax.axhline(np.log(10),color='#888',ls=':',label='ln 10');ax.set(xlabel='epoch',ylabel='交叉熵',title=title);ax.legend();ax.grid(alpha=.2)
save(fig,'label-test-loss','亂標籤與高信心錯誤的測試損失',{'seed':11})
# Dataset examples and confusion matrices.
raw,rawy,rawtest,ytest=load_mnist();inp=np.load(OUT/'inputs.npz');idx=inp['train_indices'];trainy=inp['train_labels'];x=raw[idx].astype(float)/255.
choice=np.concatenate([np.flatnonzero(trainy==c)[:1] for c in range(10)])
fig,axs=plt.subplots(2,5,figsize=(11,4.8))
for ax,i in zip(axs.flat,choice):
    ax.imshow(raw[idx[i]].reshape(28,28),cmap='gray_r');ax.set_title(f"原標籤 {trainy[i]} → 固定 {inp['fixed_labels_s11'][i]}",fontsize=11);ax.axis('off')
fig.suptitle('圖片保持原樣，只把這 1,000 張的答案洗一次（seed 11）',y=1.02)
save(fig,'fixed-label-examples','原圖與固定亂標籤',{'indices_in_training_subset':choice,'source_mnist_indices':idx[choice],'true_labels':trainy[choice],'fixed_labels':inp['fixed_labels_s11'][choice]})
conf={}
fig,axs=plt.subplots(1,2,figsize=(10.5,4.6))
for ax,cond in zip(axs,['clean','fixed']):
    z=np.load(OUT/f'w256-s11-{cond}.npz')['final_test_logits'];pred=z.argmax(1);cm=np.zeros((10,10),int);np.add.at(cm,(ytest,pred),1);conf[cond]=cm
    frac=cm/cm.sum(1,keepdims=True);im=ax.imshow(frac,cmap='Blues',vmin=0,vmax=1);ax.set(xticks=range(10),yticks=range(10),xlabel='模型預測',ylabel='真正數字',title=names[cond])
fig.colorbar(im,ax=axs.ravel().tolist(),label='同一真實類別的比例',shrink=.85)
save(fig,'confusion-clean-fixed','真實與固定亂標籤模型的測試混淆矩陣',{'seed':11,'width':256,'counts':conf})
# Individual test loss and confidence reveal the meaning of CE.
z=np.load(OUT/'w256-s11-clean.npz')['final_test_logits']
mx=z.max(1,keepdims=True);logp=z-mx-np.log(np.exp(z-mx).sum(1,keepdims=True));ce=-logp[np.arange(len(ytest)),ytest];pred=z.argmax(1);wrong=pred!=ytest
fig,ax=plt.subplots(figsize=(9,4.6))
bins=np.linspace(0,max(ce),42)
ax.hist(ce[~wrong],bins=bins,label=f'答對 {np.sum(~wrong)} 張',color='#166b81',alpha=.7)
ax.hist(ce[wrong],bins=bins,label=f'答錯 {np.sum(wrong)} 張',color='#ba4b38',alpha=.7)
ax.set(yscale='log',xlabel='每張測試圖片的交叉熵',ylabel='圖片數量（對數軸）',title='少數高信心錯誤，會把平均 loss 拉高');ax.legend()
save(fig,'test-loss-histogram','正確與錯誤圖片的交叉熵分布',{'model':'w256-s11-clean','correct_count':int((~wrong).sum()),'incorrect_count':int(wrong.sum()),'incorrect_fraction_of_total_loss':float(ce[wrong].sum()/ce.sum())})
# Examples are selected by a declared largest-loss rule.
selected=np.argsort(ce)[-10:][::-1]
fig,axs=plt.subplots(2,5,figsize=(11,4.8))
for ax,i in zip(axs.flat,selected):
    ax.imshow(rawtest[i].reshape(28,28),cmap='gray_r');ax.set_title(f'真 {ytest[i]}／判 {pred[i]}\nCE={ce[i]:.1f}',fontsize=11);ax.axis('off')
fig.suptitle('同一模型測試 loss 最大的十張圖片',y=1.02)
save(fig,'test-high-loss-examples','測試損失最大的十張圖片',{'selection':'top10_per_example_CE_descending','test_indices':selected,'labels':ytest[selected],'predictions':pred[selected],'losses':ce[selected]})
# Number of completely inactive ReLUs on this fixed set, initial and final.
inactive=[]
for width,seed in [(4,s) for s in seeds]+[(8,11),(256,11)]:
    dat=np.load(OUT/f'w{width}-s{seed}-clean.npz')
    for cp,stage in [(0,'initial'),(-1,'final')]:
        act=x;counts=[]
        for l in range(3):
            pre=act@dat[f'checkpoint_p{2*l}'][cp]+dat[f'checkpoint_p{2*l+1}'][cp];counts.append(int(np.all(pre<=0,axis=0).sum()));act=np.maximum(pre,0)
        inactive.append({'width':width,'seed':seed,'stage':stage,'inactive_on_all_training_examples':counts})
fig,ax=plt.subplots(figsize=(10,4.5))
rows=[r for r in inactive if r['width']==4]
vals=np.array([r['inactive_on_all_training_examples'] for r in rows])
im=ax.imshow(vals,cmap='Oranges',vmin=0,vmax=4,aspect='auto')
for i in range(len(rows)):
    for k in range(3):ax.text(k,i,str(vals[i,k]),ha='center',va='center')
ax.set(xticks=[0,1,2],xticklabels=['隱藏層 1','隱藏層 2','隱藏層 3'],yticks=range(len(rows)),yticklabels=[f"seed {r['seed']}｜{'初始' if r['stage']=='initial' else '200 epochs'}" for r in rows],title='寬度 4：各檢查點中，對 1,000 張圖都不啟動的單元數')
save(fig,'narrow-inactive-units','窄模型的啟動情形',{'records':rows,'definition':'preactivation<=0 on every selected training example; not claimed inactive for all possible inputs'})
# Parameter breakdown for the original demonstration and our sweep.
demo=[]
for w in [100,1000]:
    layers=[785*w,(w+1)*w,(w+1)*w,(w+1)*10];demo.append({'width':w,'layer_parameters':layers,'total':sum(layers)})
fig,ax=plt.subplots(figsize=(9,4.5))
bottom=np.zeros(2)
for i,(lab,col) in enumerate(zip(['784→w','w→w','w→w','w→10'],['#166b81','#4695a6','#8ab9b6','#ba4b38'])):
    a0=np.array([r['layer_parameters'][i] for r in demo]);ax.bar(['原片 w=100','原片 w=1000'],a0,bottom=bottom,label=lab,color=col);bottom+=a0
for i,r in enumerate(demo):ax.text(i,r['total']+40000,f"{r['total']:,}",ha='center')
ax.set(ylabel='參數數量（包含 bias）',title=f"每層寬十倍，這個網路的參數變成 {demo[1]['total']/demo[0]['total']:.2f} 倍")
ax.legend(ncol=4,loc='upper left');ax.set_ylim(0,3300000)
save(fig,'demo-parameter-count','原片示範的精確參數計數',{'demo':demo,'ratio':demo[1]['total']/demo[0]['total']})
# Uniform fresh labels: expected CE is minimized by uniform probabilities.
qs=np.linspace(.1,.999,400);ece=-(np.log(qs)+9*np.log((1-qs)/9))/10
fig,ax=plt.subplots(figsize=(9,4.3));ax.plot(qs,ece,color='#ba4b38',lw=2);ax.axhline(np.log(10),color='#166b81',ls='--',label='均勻分配：ln 10')
ax.set(xlabel='對某一類的預測機率 q',ylabel='均勻隨機真標籤下的期望 CE',title='答案獨立隨機時，提高信心只會加重錯誤代價');ax.legend();ax.grid(alpha=.2)
save(fig,'random-label-expected-loss','獨立隨機標籤的期望損失',{'classes':10,'q':[.1,.9,.99],'expected_losses':[-(np.log(q)+9*np.log((1-q)/9))/10 for q in [.1,.9,.99]]})
# Sampling reversal is possible even with one fixed classifier.
p=.2;binom=np.array([math.comb(4,k)*p**k*(1-p)**(4-k) for k in range(5)])
joint=np.outer(binom,binom);fig,ax=plt.subplots(figsize=(6.5,5))
im=ax.imshow(joint,origin='lower',cmap='Blues');fig.colorbar(im,ax=ax,label='聯合機率')
for i in range(5):
    for k in range(5):ax.text(k,i,f'{joint[i,k]:.3f}',ha='center',va='center',fontsize=9,color='white' if joint[i,k]>.12 else '#222')
ax.set(xticks=range(5),yticks=range(5),xlabel='測試 4 筆的錯誤數',ylabel='訓練 4 筆的錯誤數',title='固定錯誤率 20% 的分類器：兩份小樣本仍會上下波動')
save(fig,'finite-sample-gap','有限樣本的誤差波動',{'population_error':p,'binomial_probabilities':binom,'joint':joint,'train_one_test_zero':joint[1,0],'test_lower_probability':sum(joint[i,k] for i in range(5) for k in range(i))})
mechanisms={'vc_three':{'points':pts,'patterns':patterns,'coefficients_bias_first':coef},'square':{'points':quad,'patterns':qp,'separators':solutions},
 'finite_class_bound':{'n1000_H100_delta05':float(np.sqrt(np.log(4000)/2000)),'formula':'sqrt(log(2H/delta)/(2n))'},
 'relu_interpolation':{'X':X,'a':a,'target':target,'thresholds':b,'matrix':A,'weights':iw,'residual_max':np.max(np.abs(A@iw-target))},
 'linear_implicit_bias':{'X':LX,'y':ly,'v':v,'minimum':minimum,'trajectories':trajectories,'unseen_input':v,'unseen_predictions':[traj[-1]@v for traj in trajectories]},
 'parameter_demo':demo,'sampling_reversal_probability':float(joint[1,0]),'random_expected_loss':{'uniform':float(np.log(10)),'q09':float(-(np.log(.9)+9*np.log(.1/9))/10)},
 'width_summary':summary,'inactive_units':inactive,'figures':figures,
 'source_results':'experiments/results/generalization-capability2018/results.json'}
(OUT/'analysis.json').write_text(json.dumps(mechanisms,ensure_ascii=False,indent=2,default=jdefault)+'\n',encoding='utf-8')
print('FIGURES',len(figures));print('VC',sum(c is not None for c in solutions),'RELUERR',np.max(np.abs(A@iw-target)))
print('DEMO',demo);print('INACTIVE',inactive);print('LOSS_ERROR_SHARE',float(ce[wrong].sum()/ce.sum()))
print('W12',summary[2]['test_true_accuracy'],'W256',summary[-1]['test_true_accuracy'])
