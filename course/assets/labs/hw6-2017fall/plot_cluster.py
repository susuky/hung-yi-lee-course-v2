"""Saved-weight HW6 teaching diagnostics and figures; no training."""
from pathlib import Path
import json, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cluster_pipeline as cp
import plot_hw6 as ph
B=Path(__file__).resolve().parent
def main():
 o=B/'clustering';d=B/'teaching-data'
 ev=json.loads((o/'evaluation.json').read_text(encoding='utf-8'))
 hist=json.loads((o/'history.json').read_text(encoding='utf-8'))
 held=cp.normalized(d/'visualization.npy');truth=np.load(d/'origin-evaluation-only.npz')['heldout_origin']
 fig,ax=plt.subplots(figsize=(10,4.8))
 ax.semilogy([h['epoch'] for h in hist],[h['validation_mse'] for h in hist],color=ph.BLUE,label='validation：每輪結束後固定模型')
 ax.semilogy([h['epoch'] for h in hist[1:]],[h['training_batch_mse'] for h in hist[1:]],color=ph.TEAL,label='train：各 batch 更新前 loss 的加權平均')
 ax.set(xlabel='epoch',ylabel='每張圖 784 像素的平均平方誤差',title=f"教學 AE｜最後 validation MSE {hist[-1]['validation_mse']:.6f}")
 from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
 ax.yaxis.set_major_locator(FixedLocator([.01,.02,.05,.1,.2]));ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{v:.2g}'));ax.yaxis.set_minor_locator(NullLocator())
 ax.legend(fontsize=10);fig.tight_layout();ph.save(fig,'09-cluster-training')
 ids=np.array([0,1,2,3,5000,5001,5002,5003])
 diag={'image_ids':ids,'original':held[ids]};metadata={'scope':'固定已訓練模型的可視化；投影只fit原110000筆features；labels只著色','image_ids':ids.tolist(),'methods':{}}
 for method in ['pca','ae-last']:
  fit=np.load(o/(method+'-fit-predictions.npz'))['features'].astype(np.float64)
  mu=fit.mean(0);c=fit-mu;w,v=np.linalg.eigh(c.T@c/(len(c)-1));axis=v[:,-2:][:,::-1].T
  for z in axis:
   if z[np.argmax(np.abs(z))]<0:z*=-1
  pred=np.load(o/(method+'-heldout-predictions.npz'));xy=(pred['features']-mu)@axis.T
  _,_,rec,_=cp.infer(method,o,held[ids])
  diag[method+'_projection_mean']=mu;diag[method+'_projection_components']=axis
  diag[method+'_xy']=xy;diag[method+'_reconstruction']=rec
  metadata['methods'][method]={'projection_variance_ratio':(w[-2:][::-1]/w.sum()).tolist(),'projection_fit_rows':len(fit),'heldout_rows':len(xy)}
 np.savez_compressed(o/'figure-data.npz',**diag);cp.write_json(o/'figure-data.json',metadata)
 fig,axes=plt.subplots(3,8,figsize=(15,8))
 for j,i in enumerate(ids):
  axes[0,j].imshow(held[i].reshape(28,28),cmap='gray',vmin=0,vmax=1);axes[0,j].set_title(('MNIST' if i<5000 else 'Fashion')+f'\nrow {i}',fontsize=11)
  for row,method in [(1,'pca'),(2,'ae-last')]:
   rec=diag[method+'_reconstruction'][j];mse=np.mean((rec-held[i])**2)
   axes[row,j].imshow(np.clip(rec,0,1).reshape(28,28),cmap='gray',vmin=0,vmax=1);axes[row,j].set_title(f'MSE {mse:.4f}',fontsize=10)
 for ax in axes.ravel():ax.set_xticks([]);ax.set_yticks([])
 for ax,label in zip(axes[:,0],['原圖','PCA32 重建','AE32 重建']):ax.set_ylabel(label,fontsize=12)
 fig.suptitle('沒有進入訓練的 8 張圖｜MSE 以原始輸出計算，顯示才裁到 0–1',fontsize=16);fig.tight_layout(h_pad=3.0);ph.save(fig,'10-cluster-reconstruction')
 fig,axes=plt.subplots(2,2,figsize=(13,10))
 for row,method in enumerate(['pca','ae-last']):
  xy=diag[method+'_xy'];lab=np.load(o/(method+'-heldout-predictions.npz'))['labels']
  for col,labels in enumerate([truth,lab]):
   ax=axes[row,col];palette=[ph.BLUE,ph.ORANGE] if col==0 else [ph.TEAL,'#8b60aa']
   for k in [0,1]:
    mask=labels==k;name=['MNIST','Fashion-MNIST'][k] if col==0 else f'cluster {k}'
    ax.scatter(xy[mask,0],xy[mask,1],s=3,alpha=.35,color=palette[k],label=f'{name}（{int(mask.sum()):,}）',rasterized=True)
   ax.set_title(('PCA32' if method=='pca' else 'AE32')+' 表示 → PCA 二維｜'+('真實來源著色' if col==0 else 'KMeans 預測著色'))
   ax.set_xlabel('表示的第 1 主成分');ax.set_ylabel('表示的第 2 主成分');ax.legend(markerscale=4,fontsize=10)
 fig.tight_layout();ph.save(fig,'11-cluster-projections')
 fig,axes=plt.subplots(1,2,figsize=(10,4.7))
 for ax,method,name in zip(axes,['pca','ae-last'],['PCA32＋KMeans','AE32＋KMeans']):
  r=ev['methods'][method]['heldout'];t=np.array(r['all_unordered_pairs']['contingency_origin_by_cluster'])
  ax.imshow(t,cmap='Blues',vmin=0,vmax=5000)
  for i in range(2):
   for j in range(2):ax.text(j,i,f'{t[i,j]:,}',ha='center',va='center',fontsize=20,color='white' if t[i,j]>3000 else '#24364a')
  ax.set_xticks([0,1],['cluster 0','cluster 1']);ax.set_yticks([0,1],['MNIST','Fashion'])
  ax.set_title(f"{name}\n全部無序對 F1={r['all_unordered_pairs']['F1']:.4f}")
 fig.suptitle('教學 heldout：兩種來源各 5,000 張，分到了哪一群？',fontsize=15)
 fig.tight_layout();ph.save(fig,'12-cluster-contingency')
 pair=np.load(d/'pair-evaluation-only.npz');labels=np.load(o/'ae-last-heldout-predictions.npz')['labels']
 ans=(labels[pair['i']]==labels[pair['j']]).astype(int);yy=pair['truth']
 cases=[('TP',1,1),('FP',0,1),('FN',1,0),('TN',0,0)]
 fig,axes=plt.subplots(4,3,figsize=(9,11));case_record=[]
 for row,(tag,y,p) in enumerate(cases):
  j=int(np.flatnonzero((yy==y)&(ans==p))[0]);a=int(pair['i'][j]);b=int(pair['j'][j])
  for col,i in enumerate([a,b]):
   axes[row,col].imshow(held[i].reshape(28,28),cmap='gray',vmin=0,vmax=1);axes[row,col].set_title(f"row {i}｜{'MNIST' if truth[i]==0 else 'Fashion'}\ncluster {labels[i]}",fontsize=11)
  axes[row,2].text(.02,.6,f'{tag}｜pair ID {j}\n真實同源：{y}\n預測同源：{p}',fontsize=14,va='center',linespacing=1.8)
  case_record.append({'tag':tag,'pair_ID':j,'image_rows':[a,b],'origin':truth[[a,b]].tolist(),'clusters':labels[[a,b]].tolist(),'truth':y,'prediction':p})
 for ax in axes.ravel():ax.set_axis_off()
 fig.suptitle('AE 最終模型的四種配對結果｜各取第一個實際案例',fontsize=16);fig.tight_layout();ph.save(fig,'13-cluster-error-pairs')
 metadata['pair_examples']=case_record;cp.write_json(o/'figure-data.json',metadata)
 print(json.dumps(metadata,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
