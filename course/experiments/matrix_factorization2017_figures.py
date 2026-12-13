"""Figures from saved Matrix Factorization experiments; no predictor retraining."""
from pathlib import Path
import json, math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/output/matrix-factorization-2017'
FIG=ROOT/'assets/diagrams/matrix-factorization2017';FIG.mkdir(parents=True,exist_ok=True)
font_manager.fontManager.addfont('C:/Windows/Fonts/msjh.ttc')
plt.rcParams.update({'font.family':['Microsoft JhengHei','DejaVu Sans'],'mathtext.fontset':'dejavusans','font.size':13,'axes.titlesize':17,'axes.labelsize':13,'figure.facecolor':'white','axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,'savefig.facecolor':'white'})
C=['#28789d','#d26830','#3c9270','#8b67a8','#c79925']
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
A=read(OUT/'analysis.json');M=read(OUT/'mechanisms/results.json');Z=dict(np.load(OUT/'mechanisms/mechanisms.npz'))
D=read(OUT/'data.json');runs=read(OUT/'results.json')['models']+read(OUT/'regularization-followup.json')['models']
manifest=[]
def save(fig,key,title,alt):
    fig.suptitle(title,fontsize=21,y=.995)
    fig.tight_layout(rect=(0,0,1,.95))
    p=FIG/(key+'.png');fig.savefig(p,dpi=120);plt.close(fig)
    im=Image.open(p);manifest.append(dict(id=key,path=str(p.relative_to(ROOT)).replace('\\','/'),width=im.width,height=im.height,title=title,alt=alt))
def grid(ax,a,title,rows=None,cols=None,mask=None,vmin=None,vmax=None,fmt='.2f'):
    a=np.asarray(a); cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('#e2e6eb');shown=a if mask is None else np.ma.masked_where(~np.asarray(mask,dtype=bool),a);im=ax.imshow(shown,cmap=cmap,vmin=vmin,vmax=vmax,aspect='auto')
    ax.set_title(title);ax.set_xticks(range(a.shape[1]),cols or list(range(1,a.shape[1]+1)));ax.set_yticks(range(a.shape[0]),rows or list('ABCDE')[:a.shape[0]])
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            if mask is not None and not mask[i,j]:s='？';color='#d26830'
            else:s=format(a[i,j],fmt);color='black'
            ax.text(j,i,s,ha='center',va='center',color=color,fontsize=14,bbox=dict(facecolor='white',alpha=.72,edgecolor='none',pad=1))
    return im
def group(name,protocol='course-random'):return A['groups'][protocol+'/'+name]
def rrun(name,seed=17,protocol='course-random'):return next(r for r in runs if r['protocol']==protocol and r['config']['name']==name and r['seed']==seed)
def compare(ax,names,labels,metrics=('selected_validation_rmse','selected_test_rmse'),title='',ylim=None):
    x=np.arange(len(names));w=.34
    for j,metric in enumerate(metrics):
        means=[group(n)[metric]['mean'] for n in names];sd=[group(n)[metric]['sd'] for n in names]
        bars=ax.bar(x+(j-(len(metrics)-1)/2)*w,means,w,label={'selected_validation_rmse':'驗證：選到的輪次','selected_test_rmse':'測試：選到的輪次','final_test_rmse':'測試：第 20 輪','selected_test_clipped_rmse':'測試：裁回 1–5'}[metric],color=C[j],yerr=sd,capsize=3)
        for b,v,e in zip(bars,means,sd):ax.text(b.get_x()+b.get_width()/2,v+max(.003,e+.0015),f'{v:.4f}',ha='center',va='bottom',fontsize=10)
    ax.set_xticks(x,labels);ax.set_ylabel('RMSE（原評分尺度）');ax.set_title(title);ax.legend(fontsize=11);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    if ylim:ax.set_ylim(*ylim)
# 01 original and masked matrices
fig,axs=plt.subplots(1,2,figsize=(12,5.8))
grid(axs[0],Z['X'],'20 格全部作為已知觀測',vmin=0,vmax=5,fmt='.0f')
grid(axs[1],Z['X'],'15 個已知格；五格改成未知',mask=Z['mask'],vmin=0,vmax=5,fmt='.0f')
for ax in axs:ax.set_xlabel('角色');ax.set_ylabel('收藏者')
save(fig,'01-observed-matrix','同一張表，遮罩決定哪些格子參與學習','左表含五個已知零；右表把 A3、B3、C3、D2、E1 改成問號，其餘15格不變。')
#02 SVD
fig,axs=plt.subplots(1,2,figsize=(12,5.8))
s=Z['S'];axs[0].bar(np.arange(1,5),s,color=[C[0],C[0],C[1],C[1]]);axs[0].set_xticks(range(1,5));axs[0].set_xlabel('奇異值編號');axs[0].set_ylabel('奇異值')
for i,v in enumerate(s):axs[0].text(i+1,v+.15,f'{v:.3f}',ha='center')
axs[0].set_title('保留前兩項；丟掉的平方和 = 11.960')
grid(axs[1],Z['svd2'],'全矩陣的最佳 rank-2 近似',vmin=-.5,vmax=5)
save(fig,'02-svd','原表的 SVD：20 個格子都計入平方誤差','左邊四個奇異值約10.014、7.125、3.295、1.051；右邊是保留前兩項得到的五乘四重建矩陣。')
#03 rounding
fig,ax=plt.subplots(figsize=(11,5.8));x=np.arange(5);interval=Z['rounding_intervals']
ax.vlines(x,interval[:,0],interval[:,1],color=C[0],linewidth=5,alpha=.4,label='每座標 ±0.05 的可行區間')
ax.scatter(x-.07,M['source_rounding']['from_displayed_factors'],s=80,marker='o',color=C[0],label='直接乘畫面上一位小數')
ax.scatter(x+.07,Z['printed_missing'],s=110,marker='x',linewidths=3,color=C[1],label='原片顯示的補值')
ax.set_xticks(x,['A3','B3','C3','D2','E1']);ax.set_ylabel('補值');ax.axhline(0,color='#aaa',lw=1);ax.legend();ax.grid(axis='y',alpha=.2)
save(fig,'03-rounding','畫面上的因子已四捨五入','五個原片補值都落在座標每項正負0.05的區間內；直接乘顯示因子得到的五個數和畫面補值略有差異。')
#04 missing predictions
fig,axs=plt.subplots(1,2,figsize=(13,6))
modes=['masked','masked-ridge','zero-filled'];labs=['遮罩，λ=0','遮罩，λ=.02','五格填零']
for j,mode in enumerate(modes):
    rr=[r for r in M['toy_fits'] if r['mode']==mode]
    vals=np.array([r['unobserved_predictions'] for r in rr]);off=(j-1)*.13
    for k in range(3):axs[0].scatter(np.arange(5)+off,vals[k],s=45,alpha=.7,color=C[j],label=labs[j] if k==0 else None)
    axs[1].scatter([j]*3,[r['observed_rmse'] for r in rr],s=90,color=C[j])
axs[0].set_xticks(range(5),['A3','B3','C3','D2','E1']);axs[0].set_ylabel('未知格的預測');axs[0].legend(fontsize=11);axs[0].axhline(0,c='#bbb',lw=1);axs[0].set_title('三次初始化，五個未知格')
axs[1].set_xticks(range(3),labs);axs[1].set_ylabel('相同 15 個觀測格的 RMSE');axs[1].set_title('已知格擬合得好，未知格仍可能分歧')
for ax in axs:ax.grid(axis='y',alpha=.2)
save(fig,'04-mask-results','把問號納入或排除 loss，會學到不同答案','遮罩不加正則時 A3 預測約負6.21、9.58、9.44；加正則後三個seed集中約1.367；五格填零後約負0.423。')
#05 toy loss
fig,axs=plt.subplots(1,2,figsize=(12,5.8))
for j,mode in enumerate(modes):
    r=np.load(OUT/'mechanisms'/f'{mode}-17.npz')
    loss=r['loss']
    axs[0].plot(np.arange(len(loss)),loss[:,1],label=labs[j],c=C[j])
    axs[1].plot(np.arange(len(loss)),loss[:,0],label=labs[j],c=C[j])
for ax in axs:ax.set_yscale('log');ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter('{x:g}'));ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter());ax.set_xlabel('Adam 更新前的步數');ax.grid(alpha=.2);ax.legend(fontsize=11)
axs[0].set_ylabel('各自目標中的 MSE');axs[0].set_title('遮罩用 15 格；填零用 20 格')
axs[1].set_ylabel('MSE + 各自的正則項');axs[1].set_title('seed 17，共 1,500 次更新')
save(fig,'05-toy-loss','每條曲線的分母和正則項都要一起讀','左圖是三個不同訓練目標的MSE；右圖加入各自正則項。遮罩與填零分別平均15與20格。')
#06 transform
fig,axs=plt.subplots(1,2,figsize=(12,5.8))
p=Z['P'];q=Z['Q'];names=['原因子','對角伸縮 (4, .25)','共同正交旋轉']
axs[0].bar(range(3),Z['norms'],color=[C[0],C[1],C[2]]);axs[0].set_xticks(range(3),names,rotation=10);axs[0].set_ylabel('所有因子的平方和')
for k,v in enumerate(Z['norms']):axs[0].text(k,v+5,f'{v:.2f}',ha='center')
grid(axs[1],p@q.T,'三種表示的預測矩陣相同',vmin=-.5,vmax=5)
save(fig,'06-factor-transform','預測相同，因子的座標與長度可以不同','不等比例縮放使因子平方和從34.29升到283.44；共同正交旋轉維持34.29，三者的內積預測相同。')
#07 gradient
fig,axs=plt.subplots(1,2,figsize=(13,5.8));labels=['p[0]','p[1]','q1[0]','q1[1]','q2[0]','q2[1]','b_u','b_i1','b_i2']
axs[0].bar(np.arange(9),Z['hand_gradient'],color=[C[0] if v>=0 else C[1] for v in Z['hand_gradient']]);axs[0].set_xticks(range(9),labels);axs[0].axhline(0,color='#999');axs[0].set_ylabel('batch mean loss 的梯度');axs[0].set_title('同一個使用者出現兩次，梯度要相加')
axs[1].bar([0,1],[M['hand_step']['loss_before'],M['hand_step']['loss_after']],color=C[:2]);axs[1].set_xticks([0,1],['更新前','SGD η=.1 後']);axs[1].set_ylabel('MSE + 每筆因子正則');axs[1].set_title('0.439150 → 0.218138')
save(fig,'07-hand-gradient','兩筆評分，一次可手算的更新','左邊列九個參數梯度；使用者向量梯度為0.065及負0.117。右邊顯示一次SGD後的目標下降。')
#08 disconnected
fig,ax=plt.subplots(figsize=(10,6))
cc=Z['disconnected_c'];pp=Z['disconnected_predictions']
ax.plot(cc,pp[:,0,1],c=C[0],lw=2.5,label='未知 X12 = 2/c');ax.plot(cc,pp[:,1,0],c=C[1],lw=2.5,label='未知 X21 = 2c')
ax.axhline(1,color=C[2],ls='--',label='已知 X11 = 1');ax.axhline(4,color=C[3],ls='--',label='已知 X22 = 4')
ax.set_xlabel('可自由改變的 c > 0');ax.set_ylabel('矩陣格子的值');ax.legend();ax.grid(alpha=.2)
save(fig,'08-disconnected','兩個觀測區塊沒有連起來時，補值可以自由變動','兩個已知對角線固定1和4；非對角線沿2除以c與2乘c變化，所有點仍是rank-1矩陣。')
#09 distribution
d=dict(np.load(OUT/'course-random-data.npz'));tr=d['train']
fig,axs=plt.subplots(1,2,figsize=(12,5.8));cnt=np.bincount(d['y'][tr].astype(int),minlength=6)[1:]
axs[0].bar(range(1,6),cnt,color=C[0]);axs[0].set_xticks(range(1,6));axs[0].set_xlabel('評分');axs[0].set_ylabel('訓練筆數')
for k,v in enumerate(cnt):axs[0].text(k+1,v+2500,f'{v:,}',ha='center',fontsize=11)
ic=np.sort(d['item_count'][d['item_count']>0])[::-1];axs[1].plot(range(1,len(ic)+1),ic,c=C[1]);axs[1].set_yscale('log');axs[1].set_xlabel('依訓練評分數排序的電影');axs[1].set_ylabel('訓練評分數（對數軸）')
save(fig,'09-rating-distribution','訓練資料偏向高分，也偏向熱門電影','左圖為719,898筆訓練評分的1到5分分布；右圖由熱門到冷門排列每部電影的訓練評分次數。')
#10 split groups
fig,axs=plt.subplots(1,2,figsize=(13,5.8));protocols=['course-random','ml1m-random','ml1m-time'];plabs=['秋季 HW5\n隨機 80/10/10','ML-1M\n隨機 70/15/15','ML-1M\n依時間']
for sn,c in zip(['train','validation','test'],C):
    vals=[D[p]['counts'][sn] for p in protocols];bottom=np.zeros(3) if sn=='train' else np.array([sum(D[p]['counts'][x] for x in ['train','validation','test'][:['train','validation','test'].index(sn)]) for p in protocols])
    axs[0].bar(range(3),vals,bottom=bottom,label=sn,color=c)
axs[0].set_xticks(range(3),plabs);axs[0].set_ylabel('評分筆數');axs[0].legend()
bottom=np.zeros(3)
for g,c,label in zip(range(4),C,['人與片都見過','新電影','新使用者','人與片都新']):
    vals=np.array([D[p]['groups']['test'][str(g)]/D[p]['counts']['test'] for p in protocols]);axs[1].bar(range(3),vals,bottom=bottom,color=c,label=label);bottom+=vals
axs[1].set_xticks(range(3),plabs);axs[1].set_ylabel('測試評分占比');axs[1].legend(fontsize=10,loc='upper left',bbox_to_anchor=(1.01,1))
save(fig,'10-data-splits','先定義想預測的情境，再切資料','左圖列三種切分的筆數；右圖顯示隨機切分幾乎全是見過的人與片，時間切分有約49.3%的測試評分來自新使用者。')
#11 baselines
fig,axs=plt.subplots(1,2,figsize=(13,5.8))
for ax,pr,ttl in zip(axs,['course-random','ml1m-time'],['秋季 HW5，隨機切分','官方 ML-1M，時間切分']):
    rows=A['baselines'][pr];x=np.arange(4)
    for j,sn in enumerate(['validation','test']):
        vals=[r[sn]['rmse'] for r in rows];bs=ax.bar(x+(j-.5)*.34,vals,.34,color=C[j],label={'validation':'驗證','test':'測試'}[sn])
        for b,v in zip(bs,vals):ax.text(b.get_x()+b.get_width()/2,v+.004,f'{v:.3f}',ha='center',fontsize=10)
    ax.set_xticks(x,['總平均','使用者偏差','電影偏差','雙偏差']);ax.set_title(ttl);ax.set_ylabel('RMSE');ax.set_ylim(.84,1.17);ax.legend();ax.grid(axis='y',alpha=.2)
save(fig,'11-baselines','先看四個便宜的基準模型','左圖比較秋季隨機切分的四種平均與偏差基準，雙偏差測試 RMSE 約 0.9035；右圖為時間切分，雙偏差約 0.9570。')
#12 rank/bias
fig,ax=plt.subplots(figsize=(12,6))
compare(ax,['dot8','bias8','dot32','bias32'],['8 維\n無偏差','8 維\n有偏差','32 維\n無偏差','32 維\n有偏差'],title='λ=.002；每組三個 seed；誤差棒為 seed 標準差',ylim=(.86,.915))
save(fig,'12-rank-bias','增加維度與加入偏差，分開比較','八維與三十二維各比較有無偏差；所有模型先依驗證挑輪次，再報測試，三十二維在這個正則係數下較差。')
#13 curves
fig,axs=plt.subplots(2,2,figsize=(13,10))
for ax,name in zip(axs.ravel(),['bias8','bias32','bias32-no-reg','bias32-lambda0.1']):
    r=rrun(name);curve=r['curve'];ep=[v['epoch'] for v in curve]
    ax.plot(ep,[v['train_rmse'] for v in curve],label='訓練',color=C[0]);ax.plot(ep,[v['validation_rmse'] for v in curve],label='驗證',color=C[1]);ax.axvline(r['best_epoch'],ls='--',c=C[2],label=f'選第 {r["best_epoch"]} 輪')
    ax.set_title(name+'，seed 17');ax.set_xlabel('epoch');ax.set_ylabel('RMSE');ax.legend(fontsize=10);ax.grid(alpha=.2)
save(fig,'13-learning-curves','訓練誤差下降時，驗證曲線可能往相反方向走','四個seed17模型分別畫訓練和驗證RMSE，垂直線標出驗證最低的輪次；強正則化的最佳輪次較晚。')
#14 regularization
fig,ax=plt.subplots(figsize=(12,6))
compare(ax,['bias32-no-reg','bias32','bias32-lambda0.02','bias32-lambda0.1'],['λ=0','λ=.002','λ=.02','λ=.1'],metrics=('selected_test_rmse','final_test_rmse'),title='同為 32 維、有偏差；三個 seed',ylim=(.84,1.08))
save(fig,'14-regularization','同樣 32 維，正則化改變了學習結果','各係數並列依驗證選到的測試RMSE與第20輪測試RMSE；λ=.1平均選到第19至20輪，測試約0.8661。')
#15 standardized and MLP
fig,axs=plt.subplots(1,2,figsize=(13,6))
compare(axs[0],['bias32','bias32-standardized'],['只減平均','減平均／除標準差'],title='輸出都換回原評分尺度',ylim=(.87,.915))
compare(axs[1],['bias32','mlp32','bias32-lambda0.1'],['MF λ=.002','DNN λ=.002','MF λ=.1'],title='DNN：64 → 64 → 16 → 1',ylim=(.85,.915))
save(fig,'15-scaling-dnn','標準化與 DNN 都用相同評分尺度結帳','左圖標準化沒有改善本次固定設定；右圖DNN優於弱正則的MF，但強正則MF的平均測試RMSE更低。')
#16 genre
fig,axs=plt.subplots(1,2,figsize=(13,6))
compare(axs[0],['bias32','genre32'],['MF','MF＋電影類型'],title='秋季 HW5；λ=.002',ylim=(.87,.91))
vals=[];sds=[]
for n in ['bias32','genre32']:
    g=group(n,'ml1m-time');vals.append(g['selected_test_rmse']['mean']);sds.append(g['selected_test_rmse']['sd'])
base=next(r for r in A['baselines']['ml1m-time'] if r['kind']=='bias')['test']['rmse']
axs[1].bar(range(3),vals+[base],yerr=sds+[0],color=C[:3],capsize=4);axs[1].set_xticks(range(3),['MF','MF＋電影類型','雙偏差基準']);axs[1].set_ylim(.94,.98);axs[1].set_ylabel('測試 RMSE');axs[1].set_title('官方 ML-1M，時間切分')
for k,(v,e) in enumerate(zip(vals+[base],sds+[0])):axs[1].text(k,v+e+.0007,f'{v:.4f}',ha='center')
save(fig,'16-genre-features','電影類型有幫上忙；雙偏差基準仍值得留下','左圖類型特徵改善秋季資料；右圖時間切分類型MF約0.9585，雙偏差基準約0.9570。')
#17 clipping
fig,axs=plt.subplots(1,2,figsize=(15,6),gridspec_kw={'width_ratios':[1.5,1]})
ns=['bias8','bias32','mlp32','bias32-lambda0.1']
compare(axs[0],ns,['8 維','32 維','DNN','32 維 λ=.1'],metrics=('selected_test_rmse','selected_test_clipped_rmse'),title='裁回合法的 1–5 區間',ylim=(.85,.905))
vals=[group(n)['selected_test_outside']['mean'] for n in ns];axs[1].bar(range(4),vals,color=C[0]);axs[1].set_xticks(range(4),['8 維','32 維','DNN','32 維 λ=.1']);axs[1].set_ylabel('超出 1–5 的測試預測筆數');axs[1].set_title('三個 seed 的平均')
for k,v in enumerate(vals):axs[1].text(k,v+3,f'{v:.1f}',ha='center')
save(fig,'17-clipping','評分有固定範圍，可以把預測裁回 1–5','左圖比較原始與裁切後RMSE，右圖列超出評分範圍的筆數；選輪次使用的仍是原始驗證RMSE。')
#18 bins
fig,axs=plt.subplots(1,2,figsize=(13,6))
for ax,kind,ttl in zip(axs,['user','item'],['使用者的訓練評分數','電影的訓練評分數']):
    rows=A['popularity_bins'][kind];ax.bar(range(len(rows)),[r['rmse'] for r in rows],color=C[0]);ax.set_xticks(range(len(rows)),[r['bin']+'\nn='+str(r['n']) for r in rows]);ax.set_xlabel(ttl);ax.set_ylabel('測試 RMSE');ax.set_ylim(0,1.85)
    for k,r in enumerate(rows):ax.text(k,r['rmse']+.03,f'{r["rmse"]:.3f}',ha='center')
save(fig,'18-frequency-errors','把熱門與冷門拆開，平均誤差的差異才看得清楚','使用驗證挑出的32維λ=.1 seed17模型，依訓練評分次數分箱；新電影只有12筆，圖上保留每箱樣本數。')
#19 rating groups
fig,ax=plt.subplots(figsize=(11,6));rr=A['rating_groups']
ax.bar(range(1,6),[r['rmse'] for r in rr],color=C[0]);ax.set_xticks(range(1,6),[str(r['rating'])+'\nn='+str(r['n']) for r in rr]);ax.set_xlabel('實際評分');ax.set_ylabel('這個分數群的測試 RMSE')
for r in rr:ax.text(r['rating'],r['rmse']+.03,f'{r["rmse"]:.3f}',ha='center')
save(fig,'19-rating-errors','低分評價是這個模型最難的部分','seed17最佳設定在實際1分群RMSE約1.754，在4分群約0.519；圖上列出各群測試筆數。')
#20 tSNE
zz=dict(np.load(OUT/'movie-embeddings-layouts.npz'));fig,axs=plt.subplots(1,2,figsize=(13,6))
for ax,perp in zip(axs,[20,50]):
    xy=zz[f'p{perp}-seed17']
    for j,lab in enumerate(['紀錄片','兒童片','恐怖片']):
        m=zz['labels']==j;ax.scatter(xy[m,0],xy[m,1],s=18,alpha=.75,color=C[j],label=lab)
    ax.set_title(f'perplexity = {perp}');ax.set_xlabel('t-SNE 軸 1');ax.set_ylabel('t-SNE 軸 2');ax.legend(fontsize=11)
save(fig,'20-movie-tsne','555 部電影的 32 維向量，換兩種鄰域尺度觀看','兩幅圖使用相同555部電影和同一組權重，perplexity分別20與50；多類型電影依紀錄片、兒童片、恐怖片順序指定一個顏色。')
#21 LSA
fig,axs=plt.subplots(1,3,figsize=(15,6));words=['投資','股票','總統','選舉','立委'];cols=['d1','d2','d3','d4']
grid(axs[0],Z['term'],'原始詞頻',words,cols,vmin=0,vmax=5,fmt='.0f')
grid(axs[1],Z['tfidf'],'tf × log(4/df)',words,cols,vmin=0,vmax=4)
grid(axs[2],Z['lsa'],'TF-IDF 的 rank-2 重建',words,cols,vmin=0,vmax=4)
save(fig,'21-lsa-matrices','同樣的分解，也能用在詞 × 文件矩陣','五個詞與四篇文件的原始詞頻、TF-IDF權重及rank-2重建並排；沒有出現的詞保留為已知零。')
#22 LSA coordinates
fig,axs=plt.subplots(1,2,figsize=(12,6))
for ax,co,labels,ttl in [(axs[0],Z['word_coordinates'],words,'詞向量'),(axs[1],Z['document_coordinates'],cols,'文件向量')]:
    ax.scatter(co[:,0],co[:,1],s=95,color=C[0])
    for xy,lab in zip(co,labels):ax.annotate(lab,xy,xytext=(5,7),textcoords='offset points')
    ax.axhline(0,c='#ccc');ax.axvline(0,c='#ccc');ax.set_title(ttl);ax.set_xlabel('潛在軸 1');ax.set_ylabel('潛在軸 2');ax.margins(.2)
save(fig,'22-lsa-coordinates','詞與文件共享同一個二維內積空間','左圖五個詞的向量，右圖四篇文件的向量；座標來自TF-IDF矩陣SVD的U乘根號奇異值和V乘根號奇異值。')
#23 cold groups
fig,ax=plt.subplots(figsize=(13,6));x=np.arange(4);counts=[75930,97,73973,30]
for j,(name,label) in enumerate([('bias32','MF'),('genre32','MF＋類型'),('baseline','雙偏差')]):
    if name=='baseline':rows=next(r for r in A['baselines']['ml1m-time'] if r['kind']=='bias')['test_groups'];vals=[rows[str(k)]['rmse'] for k in range(4)];sd=[0]*4
    else:
        rr=[r for r in runs if r['protocol']=='ml1m-time' and r['config']['name']==name]
        arr=np.array([[r['metrics']['selected_test_groups'][str(k)]['rmse'] for k in range(4)] for r in rr]);vals=arr.mean(0);sd=arr.std(0,ddof=1)
    bars=ax.bar(x+(j-1)*.24,vals,.24,color=C[j],label=label,yerr=sd,capsize=3)
    for b,v in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,v+.015,f'{v:.3f}',ha='center',fontsize=9)
ax.set_xticks(x,[f'{s}\nn={n:,}' for s,n in zip(['人與片都見過','只有電影新','只有使用者新','人與片都新'],counts)]);ax.set_ylim(0,1.55);ax.set_ylabel('測試 RMSE');ax.legend();ax.grid(axis='y',alpha=.2)
save(fig,'23-cold-start','時間切分的四種預測情境','75,930筆熟人熟片、97筆新片、73,973筆新使用者、30筆兩者都新；比較MF、加入類型及雙偏差基準的RMSE。')
#24 examples
fig,axs=plt.subplots(1,2,figsize=(13,6))
for ax,case,ttl in zip(axs,[A['cases'][0],A['cases'][3]],['固定測試集第一筆','依絕對誤差挑出的最差一筆']):
    vals=[case['mean'],case['user_bias'],case['item_bias'],case['interaction']]
    ax.bar(range(4),vals,color=[C[0] if v>=0 else C[1] for v in vals])
    for k,v in enumerate(vals):ax.text(k,v+(.08 if v>=0 else -.08),f'{v:.3f}',ha='center',va='bottom' if v>=0 else 'top')
    ax.axhline(0,c='#999');ax.set_xticks(range(4),['總平均','人偏差','片偏差','內積']);ax.set_ylim(-.65,5.4);ax.set_title(ttl+f'\n預測 {case["prediction"]:.3f}；實際 {case["rating"]:.0f}');ax.set_ylabel('加進預測的數值')
save(fig,'24-prediction-cases','把一個預測拆回四項，看清數字從哪裡來','左圖固定第一筆預測3.132、實際2；右圖最大誤差案例預測4.932、實際1，四個加總項都為正。')
# additional metrics computed only from fixed predictions
pr=ROOT/A['exemplar'];pred=np.load(pr/'selected-predictions.npz')['test'];ix=d['test'];yy=d['y'][ix].astype(float);uu=d['u'][ix];sq=(pred-yy)**2
cntu=np.bincount(uu,minlength=len(d['user_count']));sse=np.bincount(uu,weights=sq,minlength=len(cntu));active=cntu>0;umse=sse[active]/cntu[active]
diag={'selected_run':A['exemplar'],'test_micro_rmse':float(np.sqrt(sq.mean())),'sqrt_mean_user_mse':float(np.sqrt(umse.mean())),'mean_user_rmse':float(np.sqrt(umse).mean()),'n_test_users':int(active.sum()),'tsne_seed_max_abs_difference':{str(p):float(np.abs(zz[f'p{p}-seed17']-zz[f'p{p}-seed29']).max()) for p in [20,50]},'tsne_seed_note':'init=pca produced identical coordinates for seeds17 and29 at each perplexity; two different perplexities are shown.'}
(OUT/'diagnostics.json').write_text(json.dumps(diag,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'figure-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'figures':len(manifest),'diagnostics':diag},ensure_ascii=False),flush=True)
