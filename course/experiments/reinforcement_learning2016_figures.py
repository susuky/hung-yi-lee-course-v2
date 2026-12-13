from pathlib import Path
import json, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image
OUT=Path('assets/experiments/reinforcement-learning-2016');OUT.mkdir(parents=True,exist_ok=True)
DATA=Path('experiments/output/reinforcement-learning-2016')
m=json.loads((DATA/'mechanisms.json').read_text(encoding='utf-8'));r=json.loads((DATA/'results.json').read_text(encoding='utf-8'))
font=fm.FontProperties(fname='C:/Windows/Fonts/msjh.ttc').get_name()
plt.rcParams.update({'font.family':[font,'DejaVu Sans'],'font.size':13,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.titlepad':16,'axes.labelcolor':'#24354a','text.color':'#24354a','axes.edgecolor':'#8a99ab','xtick.color':'#52657b','ytick.color':'#52657b','figure.facecolor':'#fcfcfa','axes.facecolor':'#fcfcfa'})
BLUE='#2463a6';GREEN='#22836f';GOLD='#cd8a25';RED='#c25263';PURPLE='#7656aa';GRAY='#6b7e92';colors=[BLUE,GREEN,PURPLE,GOLD,RED,GRAY]
records=[]
def save(fig,stem):
 fig.savefig(OUT/(stem+'.png'),dpi=135,bbox_inches='tight',facecolor=fig.get_facecolor())
 plt.close(fig)
 with Image.open(OUT/(stem+'.png')) as im:
  im.convert('RGB').save(OUT/(stem+'.webp'),quality=93)
  records.append({'id':stem,'path':(OUT/(stem+'.webp')).as_posix(),'width':im.width,'height':im.height})
 print(stem,flush=True)
def finish(ax,title,x=None,y=None):
 ax.set_title(title,loc='left',fontweight='bold')
 if x:ax.set_xlabel(x)
 if y:ax.set_ylabel(y)
 ax.grid(axis='y',alpha=.16)
# 1. Fully specified finite environment
fig,ax=plt.subplots(figsize=(11.8,6.7));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
def box(x,y,w,h,label,color=BLUE):
 p=FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0.012,rounding_size=0.015',edgecolor=color,facecolor='white',lw=1.7);ax.add_patch(p);ax.text(x,y,label,ha='center',va='center',fontsize=15,color=color)
def arr(a,b,label,xy,color=GREEN):
 ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=16,lw=2,color=color));ax.text(*xy,label,ha='center',va='center',fontsize=12,color=color)
ax.text(.02,.96,'先拿鑰匙，才開得了大箱',fontsize=21,fontweight='bold',va='top')
box(.14,.70,.19,.13,'入口 s₀');box(.49,.70,.19,.13,'通道 s₁');box(.84,.70,.19,.13,'寶箱前 s₂')
arr((.25,.70),(.38,.70),'進通道\n−0.25',(.315,.82))
arr((.60,.70),(.73,.70),'拿鑰匙\n−0.25',(.665,.82))
box(.14,.38,.20,.13,'領小獎\n+1 → 結束',GOLD);arr((.14,.62),(.14,.46),'',(.14,.52),GOLD)
box(.49,.38,.20,.13,'退回\n0 → 結束',GRAY);arr((.49,.62),(.49,.46),'',(.49,.52),GRAY)
box(.78,.38,.20,.13,'普通箱\n+1 → 結束',GOLD);arr((.80,.62),(.78,.46),'',(.78,.52),GOLD)
box(.87,.13,.22,.14,'大箱 → 結束\n75%：+6；25%：−2',GREEN)
arr((.94,.70),(.98,.13),'開大箱',(.90,.51))
ax.text(.04,.16,'每局從入口開始，最多 3 步。\n大箱平均：0.75 × 6 + 0.25 × (−2) = 4\n整條路平均：−0.25 −0.25 + 4 = 3.5',fontsize=14,va='center')
save(fig,'01-three-step-game')
# 2. Exact initial path distribution
paths=m['initial']['paths'];names=[p['name'] for p in paths];yy=np.arange(5)
fig,axs=plt.subplots(1,2,figsize=(12.2,4.8),gridspec_kw={'width_ratios':[1.25,1]},layout='constrained')
vals=[p['probability'] for p in paths];ret=[p['return'] for p in paths]
axs[0].barh(yy,vals,color=BLUE);axs[0].set_yticks(yy,names);axs[0].invert_yaxis();axs[0].set_xlim(0,.70)
for i,v in enumerate(vals):axs[0].text(v+.008,i,f'{100*v:.2f}%',va='center',fontsize=12)
finish(axs[0],'起步時，五條路各有多常出現','機率')
axs[1].barh(yy,ret,color=[GREEN if x>0 else RED for x in ret]);axs[1].set_yticks(yy,[]);axs[1].invert_yaxis();axs[1].axvline(0,color=GRAY,lw=1);axs[1].set_xlim(-3.6,6.7)
for i,v in enumerate(ret):axs[1].text(v+(.15 if v>=0 else -.15),i,f'{v:g}',ha='left' if v>=0 else 'right',va='center')
finish(axs[1],'每條路自己的總回報','整局回報')
fig.suptitle(f'把左邊機率乘右邊回報再加總：J = {m["initial"]["expected_return"]:.6f}',fontsize=17,fontweight='bold')
save(fig,'02-five-paths')
# 3. Return credit matrix
a=np.array([m['return_example'][k] for k in ['full_return','reward_to_go','immediate']])
fig,ax=plt.subplots(figsize=(10.5,4.9),layout='constrained');ax.imshow(a,cmap='YlGnBu',vmin=-.25,vmax=6,aspect='auto')
ax.set_xticks(range(3),['進通道\nr₀ = −0.25','拿鑰匙\nr₁ = −0.25','大箱成功\nr₂ = +6'])
ax.set_yticks(range(3),['整局回報 R','從現在往後 Gₜ','只看當下 rₜ'])
for i in range(3):
 for j in range(3):ax.text(j,i,f'{a[i,j]:g}',ha='center',va='center',fontsize=24,color='white' if a[i,j]>3 else '#24354a')
ax.set_title('同一場成功，前兩步會收到完全不同的學習訊號',loc='left',fontweight='bold',pad=20)
save(fig,'03-credit-assignment')
# 4. Log versus direct probability
fig,ax=plt.subplots(figsize=(10.5,4.7),layout='constrained');xx=np.arange(2);ww=.32
v1=m['log_probability_example']['correct_score_gradient'];v2=m['log_probability_example']['incorrect_probability_gradient']
ax.bar(xx-ww/2,v1,ww,label='R × ∇ log p',color=BLUE);ax.bar(xx+ww/2,v2,ww,label='R × ∇ p',color=RED);ax.axhline(0,color=GRAY,lw=1);ax.set_xticks(xx,['動作 a 的 logit','動作 b 的 logit']);ax.legend()
for offset,vs in [(-ww/2,v1),(ww/2,v2)]:
 for x,v in zip(xx,vs):ax.text(x+offset,v+(.012 if v>=0 else -.012),f'{v:+.6f}',ha='center',va='bottom' if v>=0 else 'top')
ax.set_ylim(-.25,.29);finish(ax,'a 獎勵 2、b 獎勵 1；四筆資料抽到 a 一次、b 三次',y='平均上升梯度')
save(fig,'04-log-probability')
# 5. Single sample baseline
bb=m['bandit_baselines'];fig,ax=plt.subplots(figsize=(11.5,4.8),layout='constrained');xx=np.arange(3);ww=.24
vs=[bb['probabilities']]+[v['after'] for v in bb['single_updates']]
for j,(val,label,col) in enumerate(zip(vs,['更新前','抽到 B：直接乘獎勵 1','抽到 B：乘 1 − 2.7'],[GRAY,RED,BLUE])):
 bars=ax.bar(xx+(j-1)*ww,val,ww,label=label,color=col)
 ax.bar_label(bars,labels=[f'{v:.3f}' for v in val],padding=4,fontsize=12)
ax.set_xticks(xx,['A：獎勵 2','B：獎勵 1','C：獎勵 4']);ax.set_ylim(0,.72);ax.legend(loc='upper left',ncol=1)
finish(ax,'有拿到分數，也可能比平常表現差',y='動作機率')
save(fig,'05-baseline-one-update')
# 6. Exact bandit gradient variance
tab=bb['table'];fig,ax=plt.subplots(figsize=(10.4,4.8),layout='constrained');vv=[x['trace_variance'] for x in tab[:3]]
bars=ax.bar(range(3),vv,color=[GRAY,BLUE,GREEN],width=.6);ax.bar_label(bars,labels=[f'{v:.6f}' for v in vv],padding=6)
ax.set_xticks(range(3),['b = 0',f'b = E[R] = {tab[1]["baseline"]:.1f}',f'b* = {tab[2]["baseline"]:.6f}'])
ax.set_ylim(0,4.35);ax.text(.98,.9,'三者的平均梯度相同：\n(−0.14, −0.51, +0.65)',transform=ax.transAxes,ha='right',va='top',fontsize=14)
finish(ax,'換 baseline，改變的是梯度的晃動幅度',y='梯度三個座標的變異數總和')
ax.text(.98,.72,f'若把 b 設成 10，變異數總和升至 {tab[3]["trace_variance"]:.4f}',transform=ax.transAxes,ha='right',color=RED,fontsize=12)
save(fig,'06-baseline-variance')
# 7. Six route learning curves
routes=r['routes'];label={**r['labels'],'reward-to-go':'從現在往後','value-baseline':'減精確 V','learned-baseline':'減學到的 V','greedy-behavior':'只選最大機率'}
hist={route:[np.load(DATA/f'{route}-seed-{s}.npz') for s in r['seeds']] for route in routes}
fig,axs=plt.subplots(1,2,figsize=(13.5,5.6),layout='constrained')
for route,col in zip(routes,colors):
 ys=np.stack([h['expected_return'] for h in hist[route]]);x=np.arange(ys.shape[1])
 for ax in axs:
  ax.plot(x,np.median(ys,axis=0),lw=2.2,color=col,label=label[route]);ax.fill_between(x,ys.min(0),ys.max(0),color=col,alpha=.11)
for ax in axs:
 ax.axhline(3.5,color=GRAY,lw=1,ls='--');ax.set_ylim(.55,3.70);ax.set_xlabel('訓練更新次數');ax.grid(alpha=.16)
axs[0].set_xlim(0,55);axs[1].set_xlim(0,320);axs[0].set_ylabel('精確期望回報 J')
axs[0].set_title('先看前 55 次更新',loc='left',fontweight='bold');axs[1].set_title('再看完整 320 次更新',loc='left',fontweight='bold')
fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,fontsize=12)
fig.suptitle('同一個小遊戲，差在怎麼分配回報與收集動作\n線：3 seeds 中位數；淡色範圍：3 seeds 最小到最大',fontsize=16,fontweight='bold')
save(fig,'07-learning-curves')
# 8. Final action choices
mat=np.stack([np.median(np.stack([h['policy'][-1,:,1] for h in hist[route]]),axis=0) for route in routes])
fig,ax=plt.subplots(figsize=(10.7,5.6),layout='constrained');ax.imshow(mat,cmap='Blues',vmin=0,vmax=1,aspect='auto');ax.set_xticks(range(3),['入口：進通道','通道：拿鑰匙','寶箱前：開大箱']);ax.set_yticks(range(6),[label[v] for v in routes])
for i in range(6):
 for j in range(3):ax.text(j,i,f'{mat[i,j]*100:.3f}%',ha='center',va='center',fontsize=16,color='white' if mat[i,j]>.55 else '#24354a')
ax.set_title('訓練結束後，各位置願不願意往大箱走？\n每格是 3 seeds 的動作機率中位數',loc='left',fontweight='bold',pad=16)
save(fig,'08-final-policy')
# 9. Learned value versus actual value
h=hist['learned-baseline'][0];fig,axs=plt.subplots(1,3,figsize=(13.5,4.4),sharey=True,layout='constrained')
for j,ax in enumerate(axs):
 ax.plot(h['exact_values'][:,j],color=BLUE,label='當前 actor 的精確 V',lw=2.2);ax.plot(h['critic'][:,j],color=GOLD,label='學到的 baseline',lw=1.7);ax.set_title(m['environment']['states'][j],loc='left',fontweight='bold');ax.set_xlabel('更新次數');ax.grid(alpha=.17)
axs[0].set_ylabel('從這個位置往後的期望回報');axs[0].legend(fontsize=11)
fig.suptitle('Actor 在進步，critic 也在追一個會移動的目標（seed 20261114）',fontsize=16,fontweight='bold')
save(fig,'09-critic-tracking')
# 10. Exact estimator variance and bias at initialization
ks=['full_return','reward_to_go','value_baseline','immediate_only'];enames=['整局回報','從現在往後','減精確 V','只看當下']
ev=[m['initial']['estimators'][k]['trace_variance'] for k in ks];bias=[m['initial']['estimators'][k]['max_abs_difference_from_true_gradient'] for k in ks]
fig,axs=plt.subplots(1,2,figsize=(12.4,4.9),layout='constrained')
bars=axs[0].bar(range(4),ev,color=[BLUE,GREEN,PURPLE,RED]);axs[0].bar_label(bars,labels=[f'{v:.4f}' for v in ev],padding=5);axs[0].set_ylim(0,15);axs[0].set_xticks(range(4),enames,rotation=12)
finish(axs[0],'初始 actor：單一 episode 的梯度變異',y='50 維梯度的變異數總和')
bars=axs[1].bar(range(4),bias,color=[BLUE,GREEN,PURPLE,RED]);axs[1].bar_label(bars,labels=['< 1e−15' if v<1e-15 else f'{v:.6f}' for v in bias],padding=6);axs[1].set_ylim(0,.55);axs[1].set_xticks(range(4),enames,rotation=12)
finish(axs[1],'平均方向是否仍等於真正的 ∇J？',y='各座標最大絕對差')
save(fig,'10-gradient-variance-and-bias')
# 11. Same batch baseline bias
rows=bb['same_batch'];ns=np.array([v['episodes'] for v in rows]);fig,ax=plt.subplots(figsize=(10.4,4.8),layout='constrained')
ax.plot(ns,[v['plain'][2] for v in rows],color=GRAY,label='直接用回報',lw=2.2,ls='--')
ax.plot(ns,[v['same_batch_mean'][2] for v in rows],color=RED,marker='o',label='減同一批的平均回報',lw=2.2)
ax.plot(ns[1:],[v['leave_one_out'][2] for v in rows[1:]],color=BLUE,marker='x',ms=9,label='減其他局的平均回報',lw=1.5)
ax.set_xticks(ns);ax.set_ylim(-.04,.80);ax.legend(loc='lower right');finish(ax,'N = 1 時，拿自己的回報減自己，梯度就歸零','同批 episode 數 N','動作 C 的期望 logit 上升梯度')
save(fig,'11-same-batch-baseline')
# 12. Discount changes objective
gam=np.linspace(0,1,301);long=-.25-.25*gam+4*gam**2;cross=(.25+np.sqrt(.25**2+20))/8
fig,ax=plt.subplots(figsize=(10.5,4.9),layout='constrained');ax.plot(gam,np.ones_like(gam),color=GOLD,lw=2.3,label='直接領小獎');ax.plot(gam,long,color=BLUE,lw=2.3,label='兩步成本後開大箱');ax.axvline(cross,color=GRAY,ls='--');ax.scatter([cross],[1],s=55,color=GREEN,zorder=5);ax.text(cross+.02,.15,f'γ ≈ {cross:.4f}',color=GREEN);ax.set_xlim(0,1);ax.set_ylim(-.5,4);ax.legend();finish(ax,'把未來折得太小，最佳選擇也會跟著改變','折扣 γ','從入口計算的折扣回報')
save(fig,'12-discount-objective')
# 13. Reward shift changes variable episode length objective
fig,ax=plt.subplots(figsize=(10.3,4.9),layout='constrained');xx=np.arange(2);ww=.30
bars=ax.bar(xx-ww/2,[1,3.5],ww,color=BLUE,label='原始每步獎勵');ax.bar_label(bars,padding=4)
bars=ax.bar(xx+ww/2,[-1,-2.5],ww,color=RED,label='每一步獎勵都減 2');ax.bar_label(bars,padding=4)
ax.set_xticks(xx,['1 步領小獎','3 步開大箱']);ax.axhline(0,color=GRAY,lw=1);ax.set_ylim(-3.2,4.5);ax.legend()
finish(ax,'每一步改獎勵，長路與短路會被扣不同次數',y='整局期望回報')
save(fig,'13-reward-shift')
(OUT/'figures.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print('FIGURES_COMPLETE',len(records),flush=True)
