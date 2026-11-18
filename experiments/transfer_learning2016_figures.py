"""Plots and saved deductions for the executed transfer-learning experiment."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image
import transfer_learning2016 as lab

FIG=lab.ROOT/'assets/experiments/transfer-learning-2016'
C=['#27658c','#d06b40','#358467','#8a669e','#ba9336','#526774']
NAMES={'source-only':'來源模型','target-only':'目標從頭訓練','head-only':'只調輸出層','full-finetune':'全部微調','anchor-0p02':'參數拉回 β=0.02','anchor-0p2':'參數拉回 β=0.2','output-distill':'輸出蒸餾 α=0.5','multitask':'兩任務一起學','progressive':'保留舊欄＋新欄','source-continued':'來源再訓練','dann':'DANN','self-taught':'自學特徵＋輸出層'}
def read(n): return json.loads((lab.OUT/n).read_text(encoding='utf-8'))
def npz(n): return np.load(lab.OUT/n)
def save(fig,name,manifest):
 FIG.mkdir(parents=True,exist_ok=True)
 p=FIG/(name+'.png'); fig.savefig(p,dpi=140,bbox_inches='tight',facecolor='white'); plt.close(fig)
 with Image.open(p) as im:
  im.convert('RGB').save(FIG/(name+'.webp'),quality=93)
  w,h=im.size
 manifest.append({'path':(FIG/(name+'.webp')).relative_to(lab.ROOT).as_posix(),'width':w,'height':h})
def style():
 font_manager.fontManager.addfont('C:/Windows/Fonts/msjh.ttc')
 plt.rcParams.update({'font.family':[font_manager.FontProperties(fname='C:/Windows/Fonts/msjh.ttc').get_name(),'DejaVu Sans'],'font.size':11,'axes.titlesize':14,'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,'axes.labelcolor':'#263b49','text.color':'#263b49','xtick.color':'#405360','ytick.color':'#405360','grid.alpha':.18})
def scatter(ax,data,split,n=300,alpha=.5):
 x=data[split+'_x'][:n];y=data[split+'_y'][:n]
 for c in [0,1]:
  a=x[y==c];ax.scatter(a[:,0],a[:,1],s=12,color=C[c],alpha=alpha,label='類別 '+str(c))
 ax.set(xlabel='第一個特徵 x₁',ylabel='第二個特徵 x₂',xlim=(-3.5,3.5),ylim=(-3.5,7.5));ax.grid()
def run():
 style(); data=npz('data.npz'); r=read('results.json'); cr=r['classification']; pr=read('domain-probes.json'); mech=read('mechanisms.json'); manifest=[]
 fig,axs=plt.subplots(1,2,figsize=(11,5.2),layout='constrained')
 for ax,s,title in zip(axs,['source_train','target_unlabelled'],['來源：兩類中心在 (-1,-1)、(1,1)','目標：第二座標整體加 4']):
  scatter(ax,data,s,450);ax.set_title(title)
 sup=data['target_support_x'];axs[1].scatter(sup[:,0],sup[:,1],s=70,marker='D',facecolors='none',edgecolors='#202020',linewidths=1.2,label='另有標籤的 16 筆')
 axs[0].legend(loc='upper left');axs[1].legend(loc='upper left');save(fig,'01-data-shift',manifest)

 grid=npz('grid.npz');xx=grid['x'][:,0].reshape(grid['shape']);yy=grid['x'][:,1].reshape(grid['shape'])
 fig,axs=plt.subplots(2,2,figsize=(11,9.5),layout='constrained')
 for ax,name in zip(axs.flat,['source-only','head-only','full-finetune','dann']):
  logits=npz(name+'-forward.npz')['grid_logits'].reshape(xx.shape);p=1/(1+np.exp(-np.clip(logits,-80,80)))
  ax.contourf(xx,yy,p,levels=np.linspace(0,1,11),cmap='RdBu_r',alpha=.22)
  ax.contour(xx,yy,logits,levels=[0],colors='#20343d',linewidths=1.5)
  scatter(ax,data,'target_test',240,.55)
  ax.set_title(NAMES[name]+'｜目標 '+format(100*cr[name]['target_test']['accuracy'],'.2f')+'%')
 save(fig,'02-boundaries',manifest)

 order=['source-only','source-continued','dann','target-only','head-only','full-finetune','anchor-0p02','anchor-0p2','output-distill','multitask','progressive','self-taught']
 fig,ax=plt.subplots(figsize=(11,8.2),layout='constrained');y=np.arange(len(order))
 source=[100*cr[n].get('old_source',cr[n]['source_test'])['accuracy'] for n in order]
 target=[100*cr[n]['target_test']['accuracy'] for n in order]
 ax.barh(y-.18,source,.33,label='來源測試（多頭模型走來源頭）',color=C[0])
 ax.barh(y+.18,target,.33,label='目標測試',color=C[1])
 for i,(s,tg) in enumerate(zip(source,target)):
  ax.text(s+.3,i-.18,f'{s:.2f}',va='center',fontsize=9);ax.text(tg+.3,i+.18,f'{tg:.2f}',va='center',fontsize=9)
 ax.set_yticks(y,[NAMES[n] for n in order]);ax.invert_yaxis();ax.set(xlim=(0,108),xlabel='正確率（%）',title='同一批測試資料下，各種訓練方式的表現')
 ax.axhline(2.5,color='#7c8b94',lw=1)
 ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,frameon=False,fontsize=9);ax.set_title('同一批測試資料下，各種訓練方式的表現',pad=44);ax.grid(axis='x');save(fig,'03-results',manifest)

 fig,axs=plt.subplots(1,2,figsize=(11.5,4.8),layout='constrained')
 for ax,name in zip(axs,['source-only','dann']):
  fw=npz(name+'-forward.npz')
  for split,ls in [('source_test','-'),('target_test','--')]:
   for cls in [0,1]:
    z=fw[split+'_features'].ravel()[data[split+'_y']==cls]
    ax.hist(z,bins=35,density=True,histtype='step',linewidth=1.8,color=C[cls],linestyle=ls,label=('來源' if split=='source_test' else '目標')+f' 類別 {cls}')
  ax.set(xlabel='特徵抽取器的單一輸出 z',ylabel='密度',title=NAMES[name]+f"｜domain probe {100*pr[name]['balanced_accuracy']:.2f}%")
 axs[0].legend(fontsize=9);save(fig,'04-domain-features',manifest)

 dh=read('dann-training.json');fig,axs=plt.subplots(1,2,figsize=(11.5,4.6),layout='constrained')
 for name,c in [('source-continued',C[0]),('dann',C[1])]:
  h=dh[name];x=[v['step'] for v in h]
  axs[0].plot(x,[v['source_bce'] for v in h],label=NAMES[name],color=c)
  axs[1].plot(x,[v['domain_bce'] for v in h],label=NAMES[name],color=c)
 axs[0].set(title='來源分類仍要有用',ylabel='來源 mini-batch BCE',xlabel='更新次數')
 axs[1].axhline(np.log(2),color='#62737c',ls=':',label='均分機率的 BCE = ln 2')
 axs[1].set(title='判別領域的 loss 與分類一起變',ylabel='領域 mini-batch BCE',xlabel='更新次數')
 for ax in axs: ax.legend(fontsize=9);ax.grid()
 save(fig,'05-dann-training',manifest)

 source_weights=read('source-only-weights.json');distance={}
 for name in ['full-finetune','anchor-0p02','anchor-0p2','output-distill']:
  w=read(name+'-weights.json');distance[name]=float(sum(np.sum((np.array(w[k])-source_weights[k])**2) for k in source_weights)**.5)
 fig,axs=plt.subplots(1,2,figsize=(11.5,4.7),layout='constrained');order=list(distance)
 axs[0].bar(np.arange(4),list(distance.values()),color=C[:4]);axs[0].set_xticks(np.arange(4),[NAMES[n] for n in order],rotation=18,ha='right');axs[0].set(ylabel='與來源參數的歐氏距離',title='拉回來源初值，參數確實移得較少')
 for i,n in enumerate(order):
  axs[1].scatter(distance[n],100*cr[n]['target_test']['accuracy'],color=C[i],s=70)
  axs[1].annotate(NAMES[n],(distance[n],100*cr[n]['target_test']['accuracy']),xytext=((6,-22) if n=='anchor-0p02' else (6,5)),textcoords='offset points',fontsize=9)
 axs[1].margins(x=.35,y=.25);axs[1].set(xlabel='與來源參數的距離',ylabel='目標測試正確率（%）',title='原模型在目標上有偏差時，保守程度會影響結果')
 save(fig,'06-anchor-tradeoff',manifest)

 fig,axs=plt.subplots(1,2,figsize=(11,4.7),layout='constrained');names=['source-only','full-finetune','multitask','progressive']
 for j,(split,title) in enumerate([('source_test','來源任務'),('target_test','目標任務')]):
  vals=[100*(cr[n].get('old_source',cr[n][split]) if j==0 else cr[n][split])['accuracy'] for n in names]
  axs[j].bar(np.arange(4),vals,color=C[:4])
  for i,v in enumerate(vals): axs[j].text(i,v+1,f'{v:.2f}%',ha='center',fontsize=10)
  axs[j].set_xticks(np.arange(4),[NAMES[n] for n in names],rotation=15,ha='right');axs[j].set(ylim=(0,108),ylabel='正確率（%）',title=title)
 save(fig,'07-old-task',manifest)

 ae=npz('autoencoder-forward.npz');fig,axs=plt.subplots(1,2,figsize=(11,4.7),layout='constrained')
 x=data['ae_source_x'][:350];z=ae['train_reconstruction'][:350];axs[0].scatter(x[:,0],x[:,1],s=10,alpha=.3,label='無標籤輸入',color=C[0]);axs[0].scatter(z[:,0],z[:,1],s=8,alpha=.45,label='1 維 bottleneck 重建',color=C[1]);axs[0].set(aspect='equal',xlabel='x₁',ylabel='x₂',title='先用無標籤資料學常見方向');axs[0].legend(fontsize=9)
 h=read('autoencoder-training.json');axs[1].plot([q['step'] for q in h],[q['mse'] for q in h],color=C[0]);axs[1].set(xlabel='更新次數',ylabel='每個座標的 MSE',title='800 次重建更新');axs[1].grid();save(fig,'08-self-taught',manifest)

 attrs=data['zsl_attributes'];zf=npz('zero-shot-forward.npz');labels=data['zsl_test_y'];novel=labels>=6
 # Remove the third distinguishing coordinate at retrieval time; prototypes 6/7 become identical.
 dist2=((zf['test_embeddings'][novel,None,:2]-attrs[None,6:,:2])**2).sum(-1)
 drop_pred=dist2.argmin(-1)+6;drop_acc=float(np.mean(drop_pred==labels[novel]))
 np.savez_compressed(lab.OUT/'zero-shot-attribute-ablation.npz',two_attribute_distances=dist2,predictions=drop_pred,true_labels=labels[novel])
 fig,axs=plt.subplots(1,2,figsize=(11,5.1),layout='constrained')
 axs[0].imshow(attrs,cmap='RdBu_r',vmin=-1,vmax=1,aspect='auto')
 for i in range(8):
  for j in range(3):axs[0].text(j,i,'+1' if attrs[i,j]>0 else '−1',ha='center',va='center',color='white',fontsize=12)
 axs[0].axhline(5.5,color='#202020',lw=2);axs[0].set_yticks(range(8),[f'類別 {i}'+('（新組合）' if i>=6 else '') for i in range(8)]);axs[0].set_xticks(range(3),['屬性 A','屬性 B','屬性 C']);axs[0].set_title('6 類訓練，2 類只給屬性描述')
 err=zf['test_embeddings']-attrs[labels]
 axs[1].boxplot([err[~novel,j] for j in range(3)]+[err[novel,j] for j in range(3)],tick_labels=['見過 A','見過 B','見過 C','新類 A','新類 B','新類 C'],showfliers=False)
 axs[1].axhline(0,color='#546873',lw=1);axs[1].tick_params(axis='x',rotation=20);axs[1].set(title='學到的映射，在新組合上也能預測屬性',ylabel='預測值 − 真實屬性值')
 save(fig,'09-zero-shot',manifest)

 fig,ax=plt.subplots(figsize=(8.5,4.8),layout='constrained')
 vals=[100*read('zero-shot-results.json')['unseen_only']['accuracy'],100*read('zero-shot-results.json')['generalized_unseen']['accuracy'],100*drop_acc]
 ax.bar(range(3),vals,color=C[:3])
 for i,v in enumerate(vals):ax.text(i,v+1,f'{v:.0f}%',ha='center',fontsize=12)
 ax.set_xticks(range(3),['3 屬性，只選新類','3 屬性，全部 8 類競爭','只留 A、B，新類描述相同']);ax.set(ylim=(0,110),ylabel='新類測試正確率（256 筆）',title='新類的描述要能把類別分開')
 save(fig,'10-attribute-collision',manifest)

 grl=mech['grl'];gy=np.array(grl['feature_label_gradient'][0]).ravel();gd=np.array(grl['feature_domain_gradient'][0]).ravel();combined=np.array(grl['combined']['model']['feature.weight']).ravel()
 fig,ax=plt.subplots(figsize=(9.5,4.8),layout='constrained');x=np.arange(2)
 for off,v,label,c in [(-.25,gy,'分類梯度',C[0]),(0,-.7*gd,'−0.7 × 領域梯度',C[1]),(.25,combined,'合計：特徵層收到的梯度',C[2])]:
  ax.bar(x+off,v,.23,label=label,color=c)
  for xx,vv in zip(x+off,v):ax.text(xx,vv+(0.02 if vv>=0 else -.02),f'{vv:.4f}',ha='center',va='bottom' if vv>=0 else 'top',fontsize=9)
 ax.set_xticks(x,['特徵權重 w₁','特徵權重 w₂']);ax.axhline(0,color='#526774');ax.set(ylabel='Loss 對參數的導數',title='GRL 保留前向數值，反向加上負號與 λ');ax.legend(loc='lower left',fontsize=9);ax.set_ylim(-1.08,.15)
 save(fig,'11-grl-gradient',manifest)

 gaps=np.linspace(-.4,.8,241);fig,axs=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
 axs[0].plot(gaps,np.maximum(0,.3-gaps),color=C[0],lw=2.5);axs[0].scatter([.3],[0],color=C[1],s=60,zorder=3);axs[0].axvline(.3,color=C[1],ls='--');axs[0].set(xlabel='正確分數 − 最高錯誤分數',ylabel='hinge loss',title='分數差達到 0.3，loss 就等於 0')
 s=np.array(mech['ranking']['score_matrix']);axs[1].imshow(s,cmap='Blues',vmin=0,vmax=1)
 for i in range(3):
  for j in range(3):axs[1].text(j,i,f'{s[i,j]:.2f}',ha='center',va='center',color='white' if s[i,j]>.5 else '#20343d')
 axs[1].set_xticks(range(3),['類別 0','類別 1','類別 2']);axs[1].set_yticks(range(3),['圖片 0','圖片 1','圖片 2']);axs[1].set_title('每列先找最高的錯誤類別');save(fig,'12-ranking',manifest)

 con=mech['conse'];fig,ax=plt.subplots(figsize=(7.6,6.1),layout='constrained')
 points={'lion':(1,0),'tiger':(0,1),'wolf':(-1,0),'liger（示範向量）':tuple(con['unseen_liger_vector']),'ConSE T=2':tuple(con['embedding'])}
 ax.plot([1,0],[0,1],ls='--',color='#adb7bc')
 for i,(label,(x,y)) in enumerate(points.items()):
  ax.annotate('',xy=(x,y),xytext=(0,0),arrowprops={'arrowstyle':'->','color':C[i%len(C)],'lw':2})
  offset=(-24,-19) if label=='lion' else ((8,-14) if label=='ConSE T=2' else (7,5))
  ax.annotate(label,(x,y),xytext=offset,textcoords='offset points',fontsize=11)
 ax.scatter(*con['embedding'],s=65,color=C[4],zorder=3)
 ax.set(xlim=(-1.25,1.3),ylim=(-.25,1.2),aspect='equal',xlabel='語意座標 1',ylabel='語意座標 2',title='0.5、0.3 重新正規化 → 0.625、0.375')
 ax.grid();save(fig,'13-conse',manifest)
 details={'parameter_distance_from_source':distance,'two_attribute_unseen_accuracy':drop_acc,'two_attribute_unseen_correct':int((drop_pred==labels[novel]).sum()),'two_attribute_unseen_n':int(novel.sum()),'zero_shot_test_per_coordinate_mse':((zf['test_embeddings']-attrs[labels])**2).mean(0).tolist(),'old_task_source_accuracy':dict(zip(names,[cr[n].get('old_source',cr[n]['source_test'])['accuracy'] for n in names]))}
 lab.savej('analysis.json',details);lab.savej('figures.json',manifest)
 print(json.dumps({'plots':len(manifest),'analysis':details},ensure_ascii=False),flush=True)
 return manifest,details
if __name__=='__main__':run()
