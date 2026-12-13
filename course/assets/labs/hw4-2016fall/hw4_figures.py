"""Plot current fixed examples and saved fitted results."""
from pathlib import Path
import json,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import joblib
ROOT=Path(__file__).resolve().parent
TOPICS=['wordpress','oracle','svn','apache','excel','matlab','visual-studio','cocoa','osx','bash','spring','hibernate','scala','sharepoint','ajax','qt','drupal','linq','haskell','magento']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
BLUE='#2563a6';ORANGE='#df7a24';GREEN='#2c8d70'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def heat(ax,A,title,cols=None,rows=None,vmax=None):
 A=np.asarray(A);vmax=float(A.max()) if vmax is None else vmax
 im=ax.imshow(A,cmap='Blues',vmin=0,vmax=max(vmax,1e-12),aspect='auto')
 for i in range(A.shape[0]):
  for j in range(A.shape[1]):
   s=f'{A[i,j]:.3f}' if A.max()<3 and np.any(A!=np.floor(A)) else f'{A[i,j]:g}'
   ax.text(j,i,s,ha='center',va='center',fontsize=9,color='white' if A[i,j]>.55*vmax else '#15243a')
 ax.set_title(title,pad=14);ax.set_xticks(range(A.shape[1]),cols if cols is not None else range(A.shape[1]),rotation=35,ha='right')
 ax.set_yticks(range(A.shape[0]),rows if rows is not None else range(A.shape[0]));return im
def make_all(output_dir=None,result_file=None,fitted_dir=None):
 dest=Path(output_dir or ROOT);dest.mkdir(exist_ok=True,parents=True)
 g=read(result_file or ROOT/'results.json')['examples'];out=Path(fitted_dir or ROOT/'output')
 ev=read(out/'evaluation.json');models={m['name']:m for m in ev['models']};diag=read(out/'diagnostics.json')
 projection=np.load(out/'projection/coordinates.npz');pr=read(out/'projection/report.json')
 truth=np.loadtxt(ROOT/'data/label_StackOverflow.txt',dtype=int)-1
 z=np.load(out/'clusters/lsa100-k20/labels.npy');manifest=[]
 def save(fig,name):
  fig.savefig(dest/name,dpi=110,bbox_inches='tight');plt.close(fig);manifest.append(name)
 q=g['tfidf_versions'];fig,ax=plt.subplots(1,3,figsize=(14,3.6),layout='constrained')
 for a,key,title in zip(ax,['counts','course_tfidf','default_tfidf_l2'],['Raw counts','Course: count x log(N/df)','Smoothed IDF + row L2']):
  heat(a,q[key],title,q['vocabulary'],[f'D{i}' for i in range(len(q['documents']))])
 save(fig,'01-counts-tfidf.png')
 q=g['kmeans_steps'];X=np.array(q['points']);fig,ax=plt.subplots(1,3,figsize=(13,4),layout='constrained')
 stages=[(q['history'][0]['centers_before'],q['history'][0]['labels'],'Initial assignment'),(q['history'][0]['centers_after'],q['history'][0]['labels'],'Move to each assigned mean'),(q['final_centers'],q['final_labels'],'Reassign, then move again')]
 for a,(cc,zz,title) in zip(ax,stages):
  C=np.array(cc);zz=np.array(zz);a.scatter(X[:,0],X[:,1],c=np.array(['#b3202c','#2470a7'])[zz],s=75)
  a.scatter(C[:,0],C[:,1],marker='X',s=180,c=['#b3202c','#2470a7'],edgecolor='black')
  for i,p in enumerate(X):
   a.plot([p[0],C[zz[i],0]],[p[1],C[zz[i],1]],color='#8b94a4',lw=.8);a.annotate(str(i),p,xytext=(5,5),textcoords='offset points')
  a.set_title(title);a.set_aspect('equal');a.set_xlim(X[:,0].min()-1,X[:,0].max()+1);a.set_ylim(X[:,1].min()-1,X[:,1].max()+1);a.grid(alpha=.2)
 fig.suptitle(f"Lloyd updates: final sum of squared distances = {q['final_inertia']:.6f}")
 save(fig,'02-kmeans-updates.png')
 q=g['lsa_vs_pca'];X=np.array(q['X']);fig,ax=plt.subplots(1,2,figsize=(12,4),layout='constrained')
 for a,key,title,error in zip(ax,['lsa_reconstruction','pca_reconstruction'],['Uncentered rank-1 SVD','Centered rank-1 PCA'],[q['lsa_squared_error'],q['pca_squared_error']]):
  rec=np.array(q[key]);a.scatter(X[:,0],X[:,1],s=80,color=BLUE,label='input');a.scatter(rec[:,0],rec[:,1],s=80,marker='x',color=ORANGE,label='reconstruction')
  for p,r in zip(X,rec):a.plot([p[0],r[0]],[p[1],r[1]],color='#98a1ae',ls='--')
  a.axhline(0,color='#ccd1d8',lw=.8);a.axvline(0,color='#ccd1d8',lw=.8)
  a.set_title(f'{title}\nsquared error = {error:g}');a.legend(loc='upper left')
  points=np.vstack([X,rec,[0,0]]);span=np.ptp(points,axis=0);a.set_xlim(points[:,0].min()-.1*max(span[0],1),points[:,0].max()+.1*max(span[0],1));a.set_ylim(points[:,1].min()-.3*max(span[1],1),points[:,1].max()+.3*max(span[1],1));a.grid(alpha=.2)
 save(fig,'03-lsa-pca.png')
 q=g['autoencoder_step'];fig,ax=plt.subplots(1,2,figsize=(11,3.8),layout='constrained')
 for i,a in enumerate(ax):
  x=np.arange(len(q['X'][i]));w=.24
  for off,key,lab,col in [(-w,'X','input',BLUE),(0,'reconstruction','before',ORANGE),(w,'updated_reconstruction','after',GREEN)]:a.bar(x+off,q[key][i],w,label=lab,color=col)
  a.set_xticks(x,[f'feature {j}' for j in x]);a.set_title(f'Document {i}');a.axhline(0,color='gray',lw=.8);a.legend(ncol=3,loc='upper left');a.margins(y=.25)
 fig.suptitle(f"AE toy: loss {q['loss']:.6f} -> {q['updated_loss']:.6f} (eta={q['eta']:g})")
 save(fig,'04-ae-one-step.png')
 q=g['sgns_step'];fig,ax=plt.subplots(figsize=(9,4),layout='constrained');x=np.arange(len(q['scores']));w=.34
 ax.bar(x-w/2,q['scores'],w,label='before',color=BLUE);ax.bar(x+w/2,q['updated_scores'],w,label='after',color=ORANGE)
 ax.set_xticks(x,[f"positive {q['positive_context']}"]+[f'negative {j}' for j in q['negative_contexts']]);ax.axhline(0,color='gray',lw=.7);ax.set_ylabel('dot product');ax.legend()
 ax.set_title(f"SGNS: loss {q['loss']:.6f} -> {q['updated_loss']:.6f}; both repeated-negative terms included")
 save(fig,'05-sgns-one-step.png')
 q=g['pair_fbeta'];m=q['metrics'];fig,ax=plt.subplots(1,2,figsize=(12,4),layout='constrained')
 heat(ax[0],[[m['TN'],m['FP']],[m['FN'],m['TP']]],'All 15 distinct title pairs',['pred different','pred same'],['true different','true same'])
 q=g['cluster_count'];names=['one_cluster','two_correct','four_pure','eight_singletons'];x=np.arange(4)
 for d,key,col in [(-.24,'precision',BLUE),(0,'recall',ORANGE),(.24,'Fbeta',GREEN)]:ax[1].bar(x+d,[q['partitions'][n]['metrics'][key] for n in names],.24,label='F0.25' if key=='Fbeta' else key,color=col)
 ax[1].set_xticks(x,['K=1','K=2 correct','K=4 pure','K=8 singleton']);ax[1].set_ylim(0,1.2);ax[1].legend(ncol=3,loc='upper center');ax[1].set_title('Eight-document toy: changing K')
 save(fig,'06-pair-score.png')
 names=['count-k20','count_l2-k20','tfidf-k20','lsa100-k20','ae32-k20','mean_sgns-k20','dbow64-k20'];x=np.arange(len(names));fig,ax=plt.subplots(figsize=(13,4.4),layout='constrained')
 for d,key,col in [(-.25,'precision',BLUE),(0,'recall',ORANGE),(.25,'F0.25',GREEN)]:
  bars=ax.bar(x+d,[models[n]['provided_5m_rows'][key] for n in names],.25,label=key,color=col)
  if key=='F0.25':ax.bar_label(bars,fmt='%.3f',fontsize=9,padding=3)
 ax.set_xticks(x,['Count','Count / L2','TF-IDF','LSA100 / L2','AE32 / L2','Mean SGNS / L2','PV-DBOW / L2']);ax.set_ylim(0,.82);ax.legend(ncol=3,loc='upper right');ax.set_title('K=20, same 5,000,000 provided rows; post-fit label evaluation')
 save(fig,'07-feature-comparison.png')
 names=[f'lsa100-k{k}' for k in [10,20,40,80]];fig,ax=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
 for key,col in [('precision',BLUE),('recall',ORANGE),('F0.25',GREEN)]:
  y=[models[n]['provided_5m_rows'][key] for n in names];ax[0].plot([10,20,40,80],y,'o-',color=col,label=key)
  for k,v in ([] if key=='precision' else zip([10,20,40,80],y)):ax[0].annotate(f'{v:.3f}',(k,v),xytext=(0,{'precision':-15,'recall':8,'F0.25':8}[key]),textcoords='offset points',ha='center',fontsize=8)
 ax[0].set_xlabel('K');ax[0].set_ylim(0,.88);ax[0].legend();ax[0].set_title('LSA100: precision and recall')
 ax[1].plot([10,20,40,80],[models[n]['NMI_geometric'] for n in names],'o-',color=BLUE,label='NMI (geometric)')
 ax[1].plot([10,20,40,80],[models[n]['provided_5m_rows']['F0.25'] for n in names],'s-',color=GREEN,label='pair F0.25');ax[1].set_xlabel('K');ax[1].set_ylim(0,.8);ax[1].legend();ax[1].set_title('Two criteria describe different aspects')
 save(fig,'08-cluster-count.png')
 h=read(out/'ae/history.json');rec=diag['reconstruction_comparison'];fig,ax=plt.subplots(1,2,figsize=(12,4),layout='constrained')
 ax[0].plot([r['epoch'] for r in h],[r['reconstruction_sum_mse'] for r in h],marker='o',color=BLUE);ax[0].set_yscale('log');ax[0].set_title('AE full trajectory');ax[0].set_xlabel('epoch')
 ax[1].plot([r['epoch'] for r in h[1:]],[r['reconstruction_sum_mse'] for r in h[1:]],marker='o',color=BLUE,label='AE32')
 for name,value,col in [('constant mean',rec['constant_mean'],ORANGE),('SVD32 projection',rec['approximate_svd_rank']['32'],GREEN)]:ax[1].axhline(value,color=col,ls='--',label=name)
 ax[1].set_title('After the first epoch');ax[1].set_xlabel('epoch');ax[1].legend(loc='upper right')
 for a in ax:a.set_ylabel('squared reconstruction error / title');a.grid(alpha=.2)
 save(fig,'09-ae-training.png')
 h=read(out/'words/history.json');fig,ax=plt.subplots(figsize=(8,4),layout='constrained');ax.plot([r['epoch'] for r in h],[r['mean_loss'] for r in h],'o-',color=BLUE)
 for r in h:ax.annotate(f"{r['mean_loss']:.3f}",(r['epoch'],r['mean_loss']),xytext=(0,8),textcoords='offset points',ha='center')
 ax.set_xlabel('SGNS epoch');ax.set_ylabel('mean fixed-pair negative-sampling loss');ax.set_title('Same 1,024 positive pairs + 5 negatives each');ax.margins(y=.2);ax.grid(alpha=.2);save(fig,'10-word-diagnostic.png')
 order=np.random.default_rng(51).permutation(len(truth));cm=plt.get_cmap('tab20')
 def projected(ax,xy,labels,title,k=20):
  ax.scatter(xy[order,0],xy[order,1],c=labels[order],cmap=cm if k==20 else 'turbo',vmin=0,vmax=k-1,s=3,alpha=.5,linewidths=0,rasterized=True)
  ax.set_title(title);ax.set_xlabel('coordinate 1');ax.set_ylabel('coordinate 2');ax.set_aspect('equal',adjustable='datalim')
 for key,name,title in [('pca2','11-pca-colors.png',f"PCA2 ({pr['pca2_explained_variance_ratio']:.2%} of centered LSA variance)"),('tsne2','12-tsne-colors.png','t-SNE: same 20,000 coordinates; perplexity 30')]:
  xy=projection[key];fig,ax=plt.subplots(1,2,figsize=(13,6.2),layout='constrained');projected(ax[0],xy,z,'Predicted cluster IDs 0..19');projected(ax[1],xy,truth,'Released topic labels 1..20');fig.suptitle(title)
  handles=[Line2D([0],[0],marker='o',lw=0,color=cm(i/19),label=f'{i+1} {t}',markersize=5) for i,t in enumerate(TOPICS)]
  fig.legend(handles=handles,loc='outside lower center',ncol=5,fontsize=8,title='Right panel topic legend; left IDs are arbitrary');save(fig,name)
 xy=projection['tsne2'];fig,ax=plt.subplots(2,2,figsize=(12,10),layout='constrained')
 for a,k in zip(ax.flat,[10,20,40,80]):projected(a,xy,np.load(out/f'clusters/lsa100-k{k}/labels.npy'),f"K={k}; F0.25={models[f'lsa100-k{k}']['provided_5m_rows']['F0.25']:.3f}",k)
 fig.suptitle('Fixed t-SNE positions, four KMeans partitions');save(fig,'13-k-projections.png')
 mat=np.load(out/'clusters/lsa100-k20/contingency.npy');frac=mat/mat.sum(1,keepdims=True);fig,ax=plt.subplots(figsize=(12,8),layout='constrained');im=ax.imshow(frac,cmap='Blues',vmin=0,vmax=1)
 for i in range(20):
  for j in range(20):
   if frac[i,j]>=.1:ax.text(j,i,str(mat[i,j]),ha='center',va='center',fontsize=8,color='white' if frac[i,j]>.5 else '#19283a')
 ax.set_xticks(range(20));ax.set_yticks(range(20),TOPICS);ax.set_xlabel('predicted cluster ID');ax.set_title('Each topic has 1,000 titles; numbers shown for cells >=10%');fig.colorbar(im,ax=ax,label='fraction of a true topic');save(fig,'14-topic-cluster-table.png')
 fig,ax=plt.subplots(3,2,figsize=(12,10),layout='constrained')
 for rr,k in enumerate([7,12,17]):
  d=diag['keywords'][k]
  for a,key,title,col in [(ax[rr,0],'raw_total_counts','raw occurrence count',BLUE),(ax[rr,1],'mean_tfidf','mean row-normalized TF-IDF',GREEN)]:
   items=d[key][:6];a.barh([v['word'] for v in items][::-1],[v['value'] for v in items][::-1],color=col);a.set_title(f'Cluster {k} (n={d["size"]}): {title}')
 fig.suptitle('Keyword diagnostics: full vocabulary, no stopword removal');save(fig,'15-keywords.png')
 km=joblib.load(out/'clusters/lsa100-k20/model.joblib');dist=np.sum(km.cluster_centers_**2,axis=1);fig,ax=plt.subplots(figsize=(11,4),layout='constrained');bars=ax.bar(range(len(dist)),dist,color=[ORANGE if i==int(np.argmin(dist)) else BLUE for i in range(len(dist))])
 ax.set_xticks(range(len(dist)));ax.set_xlabel('cluster ID');ax.set_ylabel('squared distance from the zero vector');ax.set_title(f"{len(diag['zero_rows'])} zero title vectors all choose cluster {int(np.argmin(dist))}");ax.bar_label(bars,fmt='%.2f',fontsize=8,padding=3);ax.margins(y=.18);save(fig,'16-zero-titles.png')
 q=g['tsne_step'];fig,ax=plt.subplots(1,3,figsize=(13,4),layout='constrained');v=max(np.max(q['P']),np.max(q['Q']));heat(ax[0],q['P'],'High-dimensional P',vmax=v);heat(ax[1],q['Q'],'Low-dimensional Q',vmax=v)
 y=np.array(q['low_Y']);u=np.array(q['updated_Y']);ax[2].scatter(y[:,0],y[:,1],label='before',color=BLUE,s=50);ax[2].scatter(u[:,0],u[:,1],label='after',color=ORANGE,marker='x',s=50)
 for i,(a,b) in enumerate(zip(y,u)):ax[2].annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'->','color':'black'});ax[2].annotate(str(i),a,xytext=(6,6),textcoords='offset points')
 ax[2].set_title(f"KL {q['KL']:.6f} -> {q['updated_KL']:.6f}");ax[2].legend();ax[2].margins(.2);save(fig,'17-tsne-one-step.png')
 fig,ax=plt.subplots(figsize=(8,4),layout='constrained');ret=projection['neighbor_retention'];vals=np.arange(11)/10;ax.bar(vals,[int(np.sum(np.isclose(ret,v))) for v in vals],.075,color=BLUE)
 ax.axvline(ret.mean(),color=ORANGE,lw=2,label=f'mean={ret.mean():.4f}');ax.set_xticks(vals);ax.xaxis.set_major_formatter(PercentFormatter(1));ax.set_xlabel('10-neighbor overlap: PCA50 vs t-SNE2');ax.set_ylabel('number of sampled titles');ax.set_title('1,000 fixed probes, searched among all 20,000 titles');ax.legend();save(fig,'18-neighbor-retention.png')
 (dest/'figure-manifest.json').write_text(json.dumps({'figures':manifest,'source_results':str(result_file or ROOT/'results.json'),'source_fits':str(out)},indent=2)+'\n',encoding='utf-8')
 return manifest
if __name__=='__main__':print(json.dumps(make_all(),indent=2))
