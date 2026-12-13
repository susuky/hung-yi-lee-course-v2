from pathlib import Path
import os,json
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/output/basis-machine-learning-2016'
FIG=ROOT/'assets/diagrams/basis-machine-learning-2016';FIG.mkdir(parents=True,exist_ok=True)
BASE='20261116-fortythird-basis-ml2016'
data=np.load(OUT/'data.npz');m=np.load(OUT/'mechanisms/examples.npz')
r=json.loads((OUT/'results.json').read_text(encoding='utf-8'))
p=np.load(OUT/'pca-full.npz')
sel=r['selection'];n=np.load(OUT/sel['nmf']['id']/'evaluation.npz')
nt=np.load(OUT/'nmf-selected-test.npz');pt=np.load(OUT/'pca-selected-test.npz');sc=np.load(OUT/'rescaling.npz')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':False,'figure.facecolor':'white','savefig.facecolor':'white','axes.titleweight':'bold','axes.labelcolor':'#223348','text.color':'#223348','xtick.color':'#374151','ytick.color':'#374151'})
blue='#2166ac';orange='#d95f02';green='#238b45';purple='#7b3294'
manifest=[]
def save(fig,key,title,alt,caption,kind='computed'):
 path=FIG/(key+'.png');fig.savefig(path,dpi=160,bbox_inches='tight',pad_inches=.16);plt.close(fig)
 im=Image.open(path);manifest.append({'key':key,'path':path.relative_to(ROOT).as_posix(),'width':im.width,'height':im.height,'title':title,'alt':alt,'caption':caption,'kind':kind,'source':'experiments/output/basis-machine-learning-2016'})
def clean(ax):ax.set_xticks([]);ax.set_yticks([]);[sp.set_visible(False)for sp in ax.spines.values()]
def grid(ax,a,title,cmap='gray',vmin=0,vmax=1):
 im=ax.imshow(a,cmap=cmap,vmin=vmin,vmax=vmax,interpolation='nearest');ax.set_title(title,fontsize=10);clean(ax);return im
# 01: Real MNIST image, exact resize weights.
idx=int(np.flatnonzero(data['train_y']==7)[0])
fig,ax=plt.subplots(1,3,figsize=(10.5,3.3),layout='constrained')
grid(ax[0],data['train_raw28'][idx]/255.,'Original MNIST: 28 x 28')
grid(ax[1],data['train_images16'][idx],'Area average: 16 x 16')
im=ax[2].imshow(data['area_weights'],cmap='Blues',interpolation='nearest',aspect='auto',vmin=0,vmax=1)
ax[2].set(title='One-axis averaging weights',xlabel='Original pixel column',ylabel='New pixel row')
fig.colorbar(im,ax=ax[2],shrink=.8)
save(fig,'01-data-resize','從28×28轉到16×16','同一張MNIST數字7的原始與縮小圖片，右側為16乘28面積平均矩陣。','原資料是28×28灰階。每個新像素按覆蓋面積平均，使用同一個16×28矩陣處理水平與垂直方向；矩陣各列總和為1。',kind='dataset')
# 02: affine reconstruction, exact points.
fig,ax=plt.subplots(figsize=(6.7,5),layout='constrained')
X=m['pca_X'];re=m['pca_rank1'];mu=m['pca_mean']
ax.plot([-1,9],[-1,9],color=blue,alpha=.6,label='First affine PCA direction')
ax.scatter(X[:,0],X[:,1],s=70,c=orange,label='Original')
ax.scatter(re[:,0],re[:,1],s=55,marker='s',c=blue,label='Rank-1 reconstruction')
for i,(a,b)in enumerate(zip(X,re)):
 ax.plot([a[0],b[0]],[a[1],b[1]],'--',color='#777777');ax.annotate(str(i+1),(a[0],a[1]),xytext=(6,6),textcoords='offset points')
ax.scatter(*mu[:2],marker='x',s=100,c='black',label='Training mean (4,4)')
ax.set(xlim=(-1,9),ylim=(-1,8),xlabel='Pixel coordinate 1',ylabel='Pixel coordinate 2',title='Mean + projection; every point has coordinate 3 = 1')
ax.set_aspect('equal');ax.legend(fontsize=9,loc='upper left')
save(fig,'02-pca-affine','平均圖加上投影','四個二維點投影到經過平均點的斜直線，虛線表示殘差。','四筆資料的第三座標皆為1。中心化後前兩個方向的平方奇異值為40與8；只保留第一方向，四筆資料的總平方殘差為8。')
# 03 spectrum.
fig,ax=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
s2=p['singular_values']**2;cum=np.cumsum(s2)/sum(s2)
ax[0].semilogy(np.arange(1,65),s2[:64],color=blue)
ax[0].set(xlabel='Component',ylabel='Squared singular value',title='Training spectrum: first 64 directions')
ax[1].plot(np.arange(1,len(cum)+1),cum,color=blue)
for k in (8,16,32):ax[1].scatter(k,cum[k-1],color=orange);ax[1].annotate(f'{k}: {cum[k-1]:.1%}',(k,cum[k-1]),xytext=(10,-10 if k==16 else 5),textcoords='offset points',fontsize=9)
ax[1].set(xlabel='Retained directions k',ylabel='Fraction of centered variance',ylim=(0,1.04),title='Cumulative variance')
save(fig,'03-pca-spectrum','成分數與訓練變異','左圖為前64個平方奇異值，右圖為累積變異比例並標出8、16、32個成分。','2,000張訓練圖片先扣除平均。8、16、32個方向分別保留52.83%、70.32%、85.32%的中心化變異。')
# 04 cone.
fig,ax=plt.subplots(1,2,figsize=(9.5,4.1),layout='constrained')
pts=m['cone_points'];good=m['cone_remaining_feasible']
for a,mask,title in [(ax[0],np.ones(len(pts),bool),'All three nonnegative components'),(ax[1],good,'After removing (0,1)')]:
 a.scatter(pts[:,0],pts[:,1],s=10,c=np.where(mask,blue,'#e3e7ec'))
 for j,color in zip(range(3 if a is ax[0] else 2),[orange,green,purple]):
  v=m['cone_W'][:,j];a.arrow(0,0,*v,width=.012,head_width=.08,length_includes_head=True,color=color,zorder=3)
 a.scatter(0,1,marker='*',s=160,c='#c51b7d',edgecolor='white',zorder=4)
 a.set(xlim=(-.2,2.2),ylim=(-.2,2.2),xlabel='x',ylabel='y',title=title);a.set_aspect('equal')
save(fig,'04-nonnegative-cone','刪除相依成分後的可達範圍','左圖三個非負成分覆蓋第一象限，右圖刪除向上向量後只覆蓋0≤y≤x。','三欄為(1,0)、(1,1)、(0,1)。刪掉第三欄後，線性張成空間仍是R²；以非負係數組合時，可達範圍縮成0≤y≤x。星號(0,1)改需係數(−1,1)。')
# 05 family.
fig,ax=plt.subplots(1,2,figsize=(9.5,3.7),layout='constrained')
t=m['cone_family_t'];c=m['cone_family_coeff']
ax[0].plot(t,c[:,0],label='c1 = c3 = 1 - t',color=blue);ax[0].plot(t,c[:,1],label='c2 = t',color=orange)
ax[0].set(xlabel='t',ylabel='Nonnegative coefficient',title='Every combination reconstructs (1,1)');ax[0].legend()
for a,cc,tt in [(ax[1],m['cone_unique_coeff'],'Target (0,1): unique nonnegative coefficients')]:
 a.bar([1,2,3],cc,color=[blue,orange,green]);a.set(xticks=[1,2,3],ylim=(0,1.2),xlabel='Component',ylabel='Coefficient',title=tt)
save(fig,'05-nonnegative-uniqueness','相依字典中的兩種目標','左圖列出目標(1,1)的連續係數族，右圖顯示目標(0,1)只有第三個係數為1。','同一個相依字典，(1,1)有(1−t,t,1−t)、0≤t≤1整段表示；(0,1)的非負表示則只有(0,0,1)。')
# 06 signed cancellation.
fig,ax=plt.subplots(1,3,figsize=(9,3),layout='constrained')
for a,key,title in zip(ax,['add_outer','add_inner','add_ring'],['Component 1','Subtract component 2','Result: a ring']):grid(a,m[key],title)
save(fig,'06-signed-cancellation','正負係數的消去作用','實心外方塊減去較小內方塊後得到空心框。','使用係數(1,−1)時，重疊像素會相消。原課PCA的加減說明可以先用這個小矩陣直接計算。')
# 07 MU real toy.
fig,ax=plt.subplots(1,3,figsize=(10.5,3.5),layout='constrained')
grid(ax[0],m['mu_X'],'Target X',vmax=3)
grid(ax[1],m['mu_C2']@m['mu_D2'],'After one alternating update',vmax=3)
vals=[np.mean((m['mu_X']-m['mu_C0']@m['mu_D0'])**2),np.mean((m['mu_X']-m['mu_C1']@m['mu_D0'])**2),np.mean((m['mu_X']-m['mu_C2']@m['mu_D2'])**2)]
ax[2].bar(['Start','Update C','Update D'],vals,color=[blue,orange,green]);ax[2].set(ylabel='Elementwise MSE',ylim=(0,1.05),title='Same squared-error objective')
for i,v in enumerate(vals):ax[2].text(i,v+.025,f'{v:.5f}',ha='center',fontsize=10)
save(fig,'07-multiplicative-step','一輪乘法更新','左圖目標矩陣，中圖一輪更新後重建，右圖依序比較初始、更新C與更新D的MSE。','先更新係數C，再更新字典D，MSE依序為0.893417、0.231041、0.039982。最後把D的列歸一化並補回C，重建保持相同。')
# 08 classification loss of low variance.
fig,ax=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
tr=m['class_train'];qu=m['class_query'];y=m['class_labels']
for label,color in [(0,blue),(1,orange)]:
 mask=y==label;ax[0].scatter(tr[mask,0],tr[mask,1],c=color,s=70,label=f'Train class {label}');ax[0].scatter(qu[mask,0],qu[mask,1],c=color,s=90,marker='x')
 ax[1].scatter(tr[mask,0],np.zeros(2),facecolors='none' if label==0 else color,edgecolors=color,s=140 if label==0 else 45,label=f'Class {label}')
ax[0].set(xlabel='High-variance coordinate',ylabel='Class coordinate',ylim=(-1.5,1.5),title='Two coordinates: 4/4 queries correct');ax[0].legend(loc='upper center',ncol=2,fontsize=9)
ax[1].set(xlabel='Retained first PCA coordinate',yticks=[],ylim=(-.5,.5),title='99.01% variance retained: 2/4 correct');ax[1].legend(fontsize=9)
save(fig,'08-variance-and-class','低變異方向也可能決定類別','左圖兩類由上下座標區分，右圖只保留水平座標後兩類重疊。','左圖圓點是訓練資料，叉號是四個query。第一個PCA方向保留100/101的變異，卻移除了決定類別的上下差異。固定最低訓練索引解平手後，四個query只答對兩個。')
# 09/10 dictionaries.
for key,d,title,cmap,lo,hi,caption in [
 ('09-pca-components',p['Vt'][:32],'PCA: 32 centered directions','RdBu_r',-np.max(abs(p['Vt'][:32])),np.max(abs(p['Vt'][:32])),'32個PCA方向皆為單位向量，使用共同的零中心色階；紅藍兩色對應相反符號。'),
 ('10-nmf-components',n['D'],'NMF: 32 nonnegative components','gray',0,float(n['D'].max()),'選定的NMF字典為k=32、seed43。每個成分L2長度為1，全部圖片使用共同色階；各成分可同時包含多個位置的筆畫。')]:
 fig,ax=plt.subplots(4,8,figsize=(10.8,6),layout='constrained')
 for i,a in enumerate(ax.ravel()):im=grid(a,d[i].reshape(16,16),str(i+1),cmap,lo,hi)
 fig.suptitle(title);fig.colorbar(im,ax=ax.ravel().tolist(),shrink=.7,pad=.01)
 save(fig,key,title,'四排八欄排列32個成分，各圖有固定的成分編號與共同色階。',caption)
# 11 budget.
fig,ax=plt.subplots(1,2,figsize=(10.5,4),layout='constrained')
ks=np.array([8,16,32]);prec=[x for x in r['models']if x['method']=='pca']
ax[0].plot(ks,[x['dev_mse']for x in prec],'-o',c=blue,label='PCA')
ax[1].plot(ks,[x['dev_correct']/5 for x in prec],'-o',c=blue,label='PCA coordinates')
for metrickey,color,label in [('dev_correct',orange,'NMF coordinates'),('dev_gram_correct',green,'NMF Gram')]:
 vv=np.array([[z[metrickey]/5 for z in r['models']if z['method']=='nmf'and z['k']==k]for k in ks])
 ax[1].errorbar(ks,vv.mean(1),yerr=vv.std(1,ddof=1),fmt='-s',capsize=4,color=color,label=label)
 for j in range(3):ax[1].scatter(ks+[-.4,0,.4][j],vv[:,j],c=color,s=13,alpha=.65)
mm=np.array([[z['dev_mse']for z in r['models']if z['method']=='nmf'and z['k']==k]for k in ks])
ax[0].errorbar(ks,mm.mean(1),yerr=mm.std(1,ddof=1),fmt='-s',capsize=4,c=orange,label='NMF')
for a in ax:a.set_xticks(ks);a.set_xlabel('Component count k');a.legend(fontsize=9)
ax[0].set(ylabel='Validation MSE',title='Fixed-D encoding for NMF')
ax[1].set(ylabel='Validation correct (%)',ylim=(65,96),title='Same 500 validation images')
save(fig,'11-rank-budget','成分數、重建與辨識','左右兩圖分別比較驗證MSE及1-NN正確率，橫軸為8、16、32個成分。','NMF點線為三個seed的平均，誤差線為樣本標準差（ddof=1），右圖小點為各seed。MSE使用固定字典重新編碼後的結果；PCA與NMF皆在相同500張dev圖片上比較。')
# 12 training.
fig,ax=plt.subplots(1,3,figsize=(11,3.8),layout='constrained')
for a,k in zip(ax,ks):
 for seed,color in [(17,blue),(29,orange),(43,green)]:
  z=np.load(OUT/f'nmf-k{k}-s{seed}'/'trajectory.npz')
  a.semilogy(np.arange(301),z['loss'],label=f'seed {seed}',color=color)
 a.set(xlabel='Alternating iteration',ylabel='Fitted training MSE',title=f'k = {k}');a.legend(fontsize=9)
save(fig,'12-nmf-training','九組NMF的實際訓練曲線','三個小圖各對應一個成分數，每圖比較三個seed的300輪MSE。','每輪先更新C、再更新D，字典尺度正規化後記錄逐元素MSE。縱軸採對數，包含初始點；這裡使用訓練中的C，與固定D重新編碼的MSE分開。')
# 13 recon.
ids=[int(np.flatnonzero(data['test_y']==k)[0])for k in range(5)]
errors=np.concatenate([abs(data['test_x'][ids]-pt['reconstruction'][ids]),abs(data['test_x'][ids]-nt['reconstruction'][ids])])
vmax=float(errors.max());fig,ax=plt.subplots(5,5,figsize=(8.6,8.5),layout='constrained')
for row,i in enumerate(ids):
 arrays=[data['test_images16'][i],pt['reconstruction'][i].reshape(16,16),nt['reconstruction'][i].reshape(16,16),abs(data['test_x'][i]-pt['reconstruction'][i]).reshape(16,16),abs(data['test_x'][i]-nt['reconstruction'][i]).reshape(16,16)]
 for col,imdata in enumerate(arrays):
  grid(ax[row,col],imdata,['Original','PCA','NMF','PCA error','NMF error'][col]if row==0 else '',cmap='gray'if col<3 else'magma',vmax=1 if col<3 else vmax)
 ax[row,0].set_ylabel(f'Digit {data["test_y"][i]}');ax[row,0].yaxis.set_label_position('left')
save(fig,'13-reconstruction-images','同一張圖片的重建與殘差','五列依次為數字0到4，每列對照原圖、PCA與NMF重建、兩種絕對殘差。','各取測試序列中第一張0、1、2、3、4。重建圖以共同0–1色階顯示，超出顯示區間的值只在畫圖時飽和；MSE使用完整數值。兩種殘差共用色階。')
# 14 contributions.
i=int(np.flatnonzero(data['test_y']==7)[0]);c=nt['codes'][i];order=np.argsort(-c)[:6];parts=c[order,None]*n['D'][order]
fig,ax=plt.subplots(2,5,figsize=(11,4.8),layout='constrained')
tiles=[*parts,parts.sum(0),nt['reconstruction'][i],data['test_x'][i],abs(nt['reconstruction'][i]-data['test_x'][i])]
titles=[f'#{j+1}, c={c[j]:.2f}'for j in order]+['Top 6 summed','All 32 summed','Original 7','Absolute residual']
for a,arr,title in zip(ax.ravel(),tiles,titles):grid(a,arr.reshape(16,16),title)
save(fig,'14-additive-components','係數乘上成分後逐項相加','六張高係數成分貢獻，加上前六項總和、完整重建、原圖與殘差。','取測試序列中第一張7，列出係數最大的六項c_j d_j。完整重建仍使用全部32項；所有面板使用0–1共同色階。')
# 15 test.
fig,ax=plt.subplots(figsize=(8.6,4.2),layout='constrained')
names=['Pixels','PCA coordinates','NMF coordinates','NMF Gram'];vals=[920,927,898,918]
bars=ax.bar(names,np.array(vals)/10,color=['#707b8b',blue,orange,green]);ax.set(ylim=(0,100),ylabel='Correct (%)',title='Selected settings: one final 1,000-image test')
for bar,v in zip(bars,vals):ax.text(bar.get_x()+bar.get_width()/2,v/10+1,f'{v}/1000',ha='center')
save(fig,'15-final-test','選定設定的測試結果','四根長條比較原像素、PCA座標、NMF座標及NMF Gram距離的辨識結果。','dev選定PCA k32與NMF k32 seed43後，測試正確數依序為920、927、898、918。NMF兩種距離使用同一個字典與同一批係數。')
# 16 geometry small.
fig,ax=plt.subplots(1,2,figsize=(9,4),layout='constrained')
for a,xy,title in [(ax[0],m['metric_codes'][:2],'Coefficient distance squared = 2'),(ax[1],m['metric_points'][:2],'Image distance squared = 1')]:
 a.plot(xy[:,0],xy[:,1],'--',color='#777777')
 for j,color in [(0,blue),(1,orange)]:
  a.arrow(0,0,*xy[j],width=.012,head_width=.08,length_includes_head=True,color=color);a.scatter(*xy[j],s=55,color=color);a.annotate(f'c{j+1}'if a is ax[0] else f'x{j+1}',xy[j],xytext=(7,6),textcoords='offset points')
 a.set(xlim=(-.2,1.4),ylim=(-.2,1.4),title=title,xlabel='Coordinate 1',ylabel='Coordinate 2');a.set_aspect('equal')
save(fig,'16-gram-example','係數距離與圖片距離','左圖係數向量(1,0)與(0,1)，右圖經非正交基底映射後為(1,0)與(1,1)。','字典欄為(1,0)與(1,1)。兩個係數的平方歐氏距離是2，圖片的平方距離是1；把Gram矩陣WᵀW放進二次型即可得到1。')
# 17 rescaling pair distances.
fig,ax=plt.subplots(1,3,figsize=(11,3.7),layout='constrained')
ax[0].semilogy(np.arange(1,len(sc['scales'])+1),sc['scales'],color=purple);ax[0].set(title='Predeclared component scales',xlabel='Component',ylabel='Scale')
for a,old,new,title in [(ax[1],sc['pair_euclidean2'],sc['pair_scaled_euclidean2'],'Coefficient squared distance'),(ax[2],sc['pair_gram2'],sc['pair_scaled_gram2'],'Gram squared distance')]:
 hi=float(max(old.max(),new.max())*1.1);a.plot([0,hi],[0,hi],'--',c='#888888');a.scatter(old,new,color=orange if a is ax[1]else green);a.set(xlim=(0,hi),ylim=(0,hi),xlabel='Before scaling',ylabel='After scaling',title=title);a.set_aspect('equal')
save(fig,'17-scaling-distances','重建相同，座標距離改變','左圖為32個預先指定正尺度，中圖係數距離縮放前後，右圖Gram距離落在對角線。','20對固定配對取前20個測試query及它們原先的座標最近鄰。D的第j列乘s_j、C的第j欄除s_j後，重建差至多2.22×10⁻¹⁶；Gram距離保持，直接座標距離改變。')
# 18 changed neighbours.
ids=np.flatnonzero(sc['old_prediction']!=sc['scaled_prediction'])[:3]
fig,ax=plt.subplots(len(ids),4,figsize=(8,6.3),layout='constrained')
for row,i in enumerate(ids):
 inds=[int(sc['old_nearest'][i]),int(sc['scaled_nearest'][i]),int(sc['old_gram_nearest'][i])]
 ims=[data['test_images16'][i]]+[data['train_images16'][j]for j in inds]
 tt=[f'Query: {data["test_y"][i]}',f'Original coord: {data["train_y"][inds[0]]}',f'Scaled coord: {data["train_y"][inds[1]]}',f'Gram: {data["train_y"][inds[2]]}']
 for a,im,title in zip(ax[row],ims,tt):grid(a,im,title)
save(fig,'18-neighbor-changes','重縮放後選到不同鄰居','三列各顯示一張query及縮放前後的座標最近鄰、Gram最近鄰。','依測試順序取前三個座標預測改變的query。全體1,000張有705張更換座標最近鄰、230張更換預測類別；Gram最近鄰與預測皆維持。')
# 19 Gram matrices.
fig,ax=plt.subplots(1,2,figsize=(9,4),layout='constrained')
for a,g,title in [(ax[0],p['Vt'][:32]@p['Vt'][:32].T,'PCA Gram: orthonormal directions'),(ax[1],n['gram'],'NMF Gram: unit length, correlated')]:
 im=a.imshow(g,cmap='Blues',vmin=0,vmax=1,interpolation='nearest');a.set(xlabel='Component',ylabel='Component',title=title)
fig.colorbar(im,ax=ax.ravel().tolist(),shrink=.8)
save(fig,'19-gram-matrices','獨立與正交的差別','PCA的Gram矩陣集中在對角線，NMF的Gram矩陣有正的非對角項。','兩個選定字典都具有32個線性獨立方向。PCA方向正交；NMF各列已歸一化，非對角項顯示成分在像素方向上的重疊。')
(ROOT/'sources/notes'/f'{BASE}-computed-figures.json').write_text(json.dumps({'figures':manifest,'count':len(manifest),'dataset_images':1,'computed_images':len(manifest)-1},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'complete':True,'figures':len(manifest),'paths':[x['path']for x in manifest]}),flush=True)
