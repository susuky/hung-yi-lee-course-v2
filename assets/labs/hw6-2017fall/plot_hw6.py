"""Replot saved HW6 experiments; do not retrain."""
from pathlib import Path
import json, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from PIL import Image
B=Path(__file__).resolve().parent
O=B/'figures';O.mkdir(exist_ok=True)
font=B/'fonts/NotoSansCJKtc-Regular.otf'
if font.exists():
 import matplotlib.font_manager as fm
 fm.fontManager.addfont(str(font));plt.rcParams['font.family']=[FontProperties(fname=str(font)).get_name(),'DejaVu Sans']
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.titlepad':12,'figure.facecolor':'white','axes.unicode_minus':False,'axes.labelcolor':'#24364a','text.color':'#24364a'})
BLUE='#245c9b';TEAL='#168a83';ORANGE='#d97138';GRAY='#bec8d3'
def save(fig,name):
 fig.savefig(O/(name+'.png'),dpi=145,bbox_inches='tight',facecolor='white')
 with Image.open(O/(name+'.png')) as im:im.convert('RGB').save(O/(name+'.webp'),quality=88,method=6)
 plt.close(fig)
 return str(O/(name+'.webp'))
def colorimg(a):return np.clip(np.rint(a),0,255).astype('uint8')
def faces():
 a=np.load(B/'faces/pca.npz');r=json.loads((B/'faces/results.json').read_text(encoding='utf-8'))
 fig,ax=plt.subplots(2,3,figsize=(12,8))
 ax=ax.ravel();ax[0].imshow(colorimg(a['mean'].reshape(600,600,3)));ax[0].set_title('415 張照片的平均臉')
 for k,v in enumerate(a['components']):
  im=((v-v.min())/(v.max()-v.min())*255).astype('uint8').reshape(600,600,3)
  ax[k+1].imshow(im);ax[k+1].set_title(f"主成分 {k+1}｜變異量 {100*r['explained_variance_ratio_first10'][k]:.1f}%")
 for x in ax:x.set_axis_off()
 ax[5].text(.03,.85,'每張主成分圖獨立縮放到 0–255。\n顏色顯示這個方向怎麼改變像素；\n重建時使用原始有正負號的向量。',ha='left',va='top',fontsize=13,linespacing=2)
 fig.suptitle('四個方向合計保留 45.8% 的變異量',fontsize=17)
 fig.tight_layout();save(fig,'01-mean-eigenfaces')
 ks=[0,1,2,4,16,100];rec={k:np.load(B/f'faces/recon-k{k}.npy') for k in ks}
 fig,ax=plt.subplots(4,7,figsize=(18,11))
 for i,idx in enumerate(a['selected_ids']):
  ax[i,0].imshow(a['selected_original'][i]);ax[i,0].set_title(f'原圖 {idx}.jpg')
  for j,k in enumerate(ks,1):
   ax[i,j].imshow(colorimg(rec[k][i]));ax[i,j].set_title(f"k={k}\nMSE={r['selected'][str(k)]['mse_per_image'][i]:.1f}",fontsize=10)
 for x in ax.ravel():x.set_axis_off()
 fig.suptitle('同一張臉，逐步加回主成分',fontsize=17)
 fig.tight_layout();save(fig,'02-face-reconstruction')
 vals=a['squared_singular_values']/r['total_centered_squares']
 fig,ax=plt.subplots(1,2,figsize=(12,4.6))
 ax[0].plot(np.arange(1,len(vals)+1),np.cumsum(vals)*100,color=TEAL,lw=2)
 ax[0].scatter([4],[r['first4_cumulative']*100],color=ORANGE,zorder=4)
 ax[0].annotate(f"k=4：{r['first4_cumulative']*100:.1f}%",(4,r['first4_cumulative']*100),xytext=(55,35),arrowprops={'arrowstyle':'->','color':ORANGE})
 ax[0].set(xlabel='保留的主成分數 k',ylabel='累積解釋變異量（%）',ylim=(0,103))
 mm=r['all_image_mse_by_k'];xx=np.array([int(k) for k in mm]);yy=np.array(list(mm.values()))
 ax[1].plot(xx,yy,'o-',color=BLUE);ax[1].set(xlabel='保留的主成分數 k',ylabel='全部 415 張的原始像素 MSE',ylim=(0,float(yy.max())*1.08))
 for k in [4,100]:
  ax[1].annotate(f"k={k}：{mm[str(k)]:.1f}",(k,mm[str(k)]),xytext=(k+35,mm[str(k)]+300),arrowprops={'arrowstyle':'->','color':BLUE},fontsize=10)
 fig.tight_layout();save(fig,'03-variance-reconstruction-error')
def words():
 from adjustText import adjust_text
 r=json.loads((B/'words/results.json').read_text(encoding='utf-8'));d=json.loads((B/'words/diagnostics.json').read_text(encoding='utf-8'))
 names=r['selected_words'];p=np.array(d['projections']['tsne-p30-pca-seed17']['coordinates'])
 highlights={'我','你','妳','他','她','我們','你們','他們','媽媽','爸爸','爸','媽','現在','今天','剛才','可以','會','要','可能','沒有','有','沒','不要','別'}
 fig,ax=plt.subplots(figsize=(14,10))
 ax.scatter(p[:,0],p[:,1],s=12,c=[ORANGE if w in highlights else BLUE for w in names],alpha=.75)
 texts=[ax.text(x,y,w,fontsize=8.5,color=ORANGE if w in highlights else '#24364a') for (x,y),w in zip(p,names)]
 np.random.seed(17);adjust_text(texts,ax=ax,iter_lim=300,arrowprops={'arrowstyle':'-','color':'#aab4bf','lw':.45},force_text=(.25,.35),expand=(1.08,1.2))
 ax.set_title(f"官方語料訓練的 64 維詞向量 → t-SNE｜詞頻 ≥ 3000，共 {len(names)} 詞",fontsize=16)
 ax.set(xlabel='t-SNE 第 1 座標',ylabel='t-SNE 第 2 座標');ax.margins(.12)
 fig.tight_layout();save(fig,'04-word-tsne-all')
 fig,axes=plt.subplots(2,2,figsize=(12,8))
 for ax,w in zip(axes.ravel(),['你','媽媽','台北','老師']):
  n=r['nearest'][w][:5];val=[x['cosine'] for x in n];labs=[f"{x['word']}（{x['count']:,}次）" for x in n]
  ax.barh(labs[::-1],val[::-1],color=TEAL);ax.set_xlim(0,1.08)
  for i,v in enumerate(val[::-1]):ax.text(v+.01,i,f'{v:.3f}',va='center',fontsize=10)
  ax.set_title(f'「{w}」在完整 31,428 詞表中的近鄰');ax.set_xlabel('64 維向量 cosine')
 fig.tight_layout();save(fig,'05-word-neighbors')
 selections=['pca','tsne-p10-pca-seed17','tsne-p30-pca-seed17','tsne-p50-pca-seed17']
 labels=['PCA 前 2 軸','t-SNE perplexity=10','t-SNE perplexity=30','t-SNE perplexity=50']
 fig,axes=plt.subplots(2,2,figsize=(13,10))
 for ax,key,label in zip(axes.ravel(),selections,labels):
  z=np.array(d['projections'][key]['coordinates']);ax.scatter(z[:,0],z[:,1],s=14,c=GRAY,alpha=.75)
  texts=[]
  for i,w in enumerate(names):
   if w in highlights:
    ax.scatter(*z[i],c=ORANGE,s=20);texts.append(ax.text(*z[i],w,fontsize=9))
  np.random.seed(17);adjust_text(texts,ax=ax,iter_lim=100,arrowprops={'arrowstyle':'-','color':'#aab4bf','lw':.5})
  ax.set_title(f"{label}\n10 近鄰平均保留 {100*d['projections'][key]['mean_overlap']:.1f}%")
  ax.set_xlabel('第 1 座標');ax.set_ylabel('第 2 座標')
 fig.tight_layout();save(fig,'06-projection-comparison')
 keys=list(d['projections']);labs=['PCA','p30 / PCA / seed17','p30 / PCA / seed29','p10 / PCA / seed17','p50 / PCA / seed17','p30 / random / seed17','p30 / random / seed29']
 vals=[100*d['projections'][k]['mean_overlap'] for k in keys]
 fig,ax=plt.subplots(figsize=(11,5.2));ax.barh(labs[::-1],vals[::-1],color=[TEAL]*6+[BLUE]);ax.set_xlim(0,max(vals)*1.2)
 for i,v in enumerate(vals[::-1]):ax.text(v+.5,i,f'{v:.1f}%',va='center')
 ax.set_title('同一批 148 詞：原始 64 維的 10 個近鄰，投影後剩下多少？');ax.set_xlabel('原始近鄰與 2D 近鄰的交集比例（平均）')
 fig.tight_layout();save(fig,'07-neighbor-preservation')
 return r,d
def examples():
 g=json.loads((B/'examples.json').read_text(encoding='utf-8'))['groups']
 f=g['f1_original'];z=np.array([f['truth'],f['pred']])
 fig,ax=plt.subplots(figsize=(12,3.8));ax.imshow(z,cmap='Blues',vmin=0,vmax=1,aspect='auto')
 for i in range(2):
  for j in range(10):ax.text(j,i,str(z[i,j]),ha='center',va='center',fontsize=16,color='white' if z[i,j] else '#24364a')
 ax.set_xticks(range(10),[str(i+1) for i in range(10)]);ax.set_yticks([0,1],['正確答案','模型預測']);ax.set_xlabel('10 組圖片配對（原稿例子）')
 ax.set_title(f"TP={f['TP']}、FP={f['FP']}、FN={f['FN']}、TN={f['TN']}｜F1={f['F1']:.3f}，accuracy={f['accuracy']:.1f}")
 fig.tight_layout();save(fig,'08-original-f1')
 return g
if __name__=='__main__':
 faces();words();examples()
 print(json.dumps([{'path':str(p),'bytes':p.stat().st_size} for p in O.glob('*.webp')],ensure_ascii=False),flush=True)
