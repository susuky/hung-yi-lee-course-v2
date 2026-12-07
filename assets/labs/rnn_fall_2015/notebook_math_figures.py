"""Reproducible numeric figures from the current 48-group results."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from PIL import Image
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':120,'savefig.dpi':140})
COLORS=['#176b9a','#e68432','#33956f','#a158a4','#b24549','#667a93']
def build(result,out):
 out=Path(out);fd=out/'figures';fd.mkdir(parents=True,exist_ok=True)
 G={g['number']:g for g in result['groups']};O={k:v['outputs']for k,v in G.items()};F=[]
 def axes(r=1,c=2,size=None,title=''):
  fig,ax=plt.subplots(r,c,figsize=size or(5*c,3.5*r),squeeze=False,layout='constrained')
  if title:fig.suptitle(title,fontsize=14)
  return fig,ax
 def heat(ax,a,title,x='column',y='row',prob=False,symmetric=False,limit=None,annotate=True):
  a=np.atleast_2d(np.asarray(a,dtype=float))
  kw={}
  if prob:kw={'vmin':0,'vmax':1}
  if symmetric:
   v=limit or max(float(np.max(abs(a))),1e-15);kw={'vmin':-v,'vmax':v}
  im=ax.imshow(a,aspect='auto',cmap='RdBu_r'if symmetric else'viridis',**kw)
  ax.set(title=title,xlabel=x,ylabel=y);ax.xaxis.set_major_locator(MaxNLocator(integer=True));ax.yaxis.set_major_locator(MaxNLocator(integer=True))
  if a.shape[1]<=12:ax.set_xticks(np.arange(a.shape[1]))
  if a.shape[0]<=12:ax.set_yticks(np.arange(a.shape[0]))
  if annotate and a.size<=36:
   for ij in np.ndindex(a.shape):
    rgba=im.cmap(im.norm(a[ij]));bright=.299*rgba[0]+.587*rgba[1]+.114*rgba[2]
    ax.text(ij[1],ij[0],f'{a[ij]:.3g}',ha='center',va='center',fontsize=8,color='black'if bright>.6 else'white')
  ax.figure.colorbar(im,ax=ax,shrink=.82,pad=.02)
 def lines(ax,a,title,y='value',labels=None,x=None):
  a=np.asarray(a,dtype=float);a=a[:,None]if a.ndim==1 else a
  x=np.arange(len(a))if x is None else np.asarray(x)
  for j in range(a.shape[1]):ax.plot(x,a[:,j],marker='o'if len(a)<=12 else None,ms=3,color=COLORS[j%len(COLORS)],label=labels[j]if labels else f'coordinate {j}')
  ax.set(title=title,xlabel='time / step',ylabel=y);ax.grid(alpha=.2);ax.xaxis.set_major_locator(MaxNLocator(integer=True))
  if a.shape[1]>1:ax.legend(fontsize=8,loc='best')
 def fw(q,k='h'):return np.asarray([v['forward'][k]for v in q['steps']])
 def flat(v):return np.concatenate([np.asarray(a).reshape(-1)for a in v.values()])
 def save(fig,num,slug,groups,caption):
  fn=fd/f'{num:02}-{slug}.png';fig.savefig(fn,bbox_inches='tight');plt.close(fig)
  with Image.open(fn)as im:w,h=im.size
  F.append({'number':num,'groups':groups,'display_at':min(groups),'path':fn.relative_to(out).as_posix(),'width':w,'height':h,'caption':caption})
 # 01--08: basic recurrence.
 q=O[1];fig,ax=axes(title='Carry is a state')
 rows=q['steps'];x=np.arange(len(rows));ax[0,0].bar(x-.2,[z['sum']for z in rows],.4,label='sum');ax[0,0].bar(x+.2,[z['output']for z in rows],.4,label='output digit')
 ax[0,0].set(xticks=x,xlabel='least-significant place first',ylabel='value',title='Per-place addition');ax[0,0].legend()
 lines(ax[0,1],[[z['carry_before'],z['carry_after']]for z in rows],'Carry before and after',labels=['before','after'])
 save(fig,1,'carry',[1],'每一位把carry讀進來，再把新的carry交給下一位；輸出位依低位到高位保存。')
 fig,ax=axes(title='Original hello logits')
 heat(ax[0,0],O[2]['probabilities'],'Softmax probability','class','time',prob=True)
 heat(ax[0,1],O[2]['logit_gradient_sum_ce'],'Gradient of sum CE','class','time',symmetric=True)
 save(fig,2,'original-hello',[2],'原課hello示意的機率與sum CE梯度；每列先做softmax，再扣正確類別one-hot。')
 fig,ax=axes(title='Declared 40-parameter recurrence')
 heat(ax[0,0],fw(O[3]),'Hidden state','coordinate','time',symmetric=True)
 heat(ax[0,1],fw(O[3],'probabilities'),'Next-character probability','class','time',prob=True)
 save(fig,3,'hello-forward',[3],'新增完整40參數例：相同輸入字元在不同history下得到不同hidden與下一字機率。')
 fig,ax=axes(1,len(O[4]['local']),size=(13,3.3),title='Local hidden-state Jacobians')
 vals=[z['state_jacobian']for z in O[4]['local']];v=max(np.max(abs(np.asarray(a)))for a in vals)
 for a,z in zip(ax.flat,O[4]['local']):heat(a,z['state_jacobian'],f"time {z['time']}",symmetric=True,limit=v)
 save(fig,4,'local-jacobians',[4],'四個時間點的hidden Jacobian使用同一個對稱色階，顯示活化狀態如何改變局部敏感度。')
 fig,ax=axes(title='Reset or continue the second sequence')
 v=max(np.max(abs(fw(O[5][k])))for k in ['reset_second','continued_second'])
 heat(ax[0,0],fw(O[5]['reset_second']),'Explicit reset','coordinate','time',symmetric=True,limit=v)
 heat(ax[0,1],fw(O[5]['continued_second']),'Continue previous final state','coordinate','time',symmetric=True,limit=v)
 save(fig,5,'reset-boundary',[5],'兩份第二句輸入相同；圖中只改句首state來自明列reset值或上一句最後hidden。')
 fig,ax=axes(1,3,size=(12,3.5),title='Hidden states under three feedback paths')
 a1=fw(O[6]['elman']);a2=np.array([x['h']for x in O[6]['jordan']['soft_feedback']]);a3=np.array([x['h']for x in O[6]['jordan']['teacher_feedback']]);v=max(np.max(abs(x))for x in [a1,a2,a3])
 for a,x,t in zip(ax.flat,[a1,a2,a3],['Elman: hidden feedback','Jordan: probability feedback','Jordan: teacher feedback']):heat(a,x,t,'hidden','time',symmetric=True,limit=v)
 save(fig,6,'feedback',[6],'Elman、Jordan機率回饋及teacher回饋各依自己的明列輸入計算，hidden使用共同色階。')
 fig,ax=axes(1,3,size=(12,3.5),title='Bidirectional alignment')
 q=O[7]['aligned_outputs'];limit=max(np.max(abs(np.asarray([z[k]for z in q])))for k in ['forward_h','backward_h'])
 for a,k,t in zip(ax.flat,['forward_h','backward_h','probabilities'],['Forward hidden','Backward, aligned to input','Classifier probability']):heat(a,[v[k]for v in q],t,'coordinate / class','input time',prob=k=='probabilities',symmetric=k!='probabilities',limit=limit)
 save(fig,7,'bidirectional',[7],'反向網路先反序讀取，再把hidden放回原輸入time；classifier讀同一time的兩個方向。')
 fig,ax=axes(title='Two recurrent layers')
 lower=np.asarray([x['h']for x in O[8]['lower']]);upper=fw(O[8]['upper']);limit=max(np.max(abs(lower)),np.max(abs(upper)))
 heat(ax[0,0],lower,'Lower hidden','coordinate','time',symmetric=True,limit=limit)
 heat(ax[0,1],upper,'Upper hidden','coordinate','time',symmetric=True,limit=limit)
 save(fig,8,'stacked',[8],'上層每一步讀取同一時間剛算出的下層hidden，兩層各自保留自己的recurrent state。')
 # Decoding.
 fig,ax=axes(1,3,size=(13,3.6),title='Conditioned decoding')
 heat(ax[0,0],[x['h']for x in O[9]['encoder']],'Encoder hidden','coordinate','source time',symmetric=True)
 heat(ax[0,1],fw(O[9]['teacher_forcing'],'probabilities'),'Teacher-forced probabilities','class','decoder time',prob=True)
 heat(ax[0,2],[x['probabilities']for x in O[10]['greedy']['steps']],'Image-conditioned greedy','class','decoder time',prob=True)
 save(fig,9,'conditioned-decoder',[9,10],'encoder context或image projection給decoder起點；teacher與greedy的實際輸入/停止狀態在完整表中分列。')
 fig,ax=axes(size=(12,4),title='Complete sequence probability and search')
 seqs=O[11]['all_eos_sequences'];labels=[' '.join(G[11]['inputs']['vocabulary'][i]for i in x['sequence'])for x in seqs]
 ax[0,0].barh(np.arange(len(seqs)),[x['probability']for x in seqs],color=COLORS[0]);ax[0,0].set(yticks=np.arange(len(seqs)),yticklabels=labels,title='All retained EOS sequences',xlabel='joint probability');ax[0,0].invert_yaxis()
 beams=O[11]['beams'];ax[0,1].bar([str(x['width'])for x in beams],[x['best']['probability']for x in beams],color=COLORS[1]);ax[0,1].set(title='Best sequence found',xlabel='beam width',ylabel='joint probability')
 for j,z in enumerate(beams):ax[0,1].text(j,z['best']['probability']+.008,' '.join(G[11]['inputs']['vocabulary'][i]for i in z['best']['sequence']),ha='center',fontsize=8)
 save(fig,10,'beam',[11],'所有EOS序列保留原聯合機率；beam寬度改變實際保留下來的候選，未列尾端質量另外保存。')
 fig,ax=axes(title='Temperature changes the distribution')
 q=O[12]['runs'];width=.8/len(q);x=np.arange(len(q[0]['probabilities']))
 for j,z in enumerate(q):ax[0,0].bar(x+(j-(len(q)-1)/2)*width,z['probabilities'],width,label=f"T={z['temperature']}")
 ax[0,0].set(xticks=x,title='Probability',xlabel='class',ylabel='probability',ylim=(0,1));ax[0,0].legend()
 for z in q:ax[0,1].step(np.r_[-1,x,x[-1]+1],np.r_[0,z['cdf'],z['cdf'][-1]],where='post',label=f"T={z['temperature']}")
 for u in G[12]['inputs']['uniforms']:ax[0,1].axhline(u,color='grey',ls=':',lw=.6,alpha=.65)
 ax[0,1].set(title='CDF and specified uniforms',xlabel='class',ylabel='cumulative probability',xticks=x,xlim=(-.2,x[-1]+.25),ylim=(0,1.03));ax[0,1].legend()
 save(fig,11,'temperature',[12],'同一組logit經不同temperature重新正規化；抽樣以每個給定U與累積機率比較。')
 fig,ax=axes(2,2,size=(11,7),title='CTC: emissions, posteriors, and all paths')
 heat(ax[0,0],G[14]['inputs']['probabilities'],'Input symbol probabilities','symbol ID','frame',prob=True)
 for j,z in enumerate(O[14]['targets']):heat(ax[0,j+1]if j==0 else ax[1,0],z['symbol_posterior'],f"Target {z['target']}: posterior",'symbol ID','frame',prob=True)
 q=O[14]['targets'];ax[1,1].bar([str(z['target'])for z in q],[z['target_mass']for z in q],color=COLORS[:2]);ax[1,1].set(title='Sum of every matching path',ylabel='probability',ylim=(0,max(z['target_mass']for z in q)*1.22))
 for j,z in enumerate(q):ax[1,1].text(j,z['target_mass']+.01,f"{z['target_path_count']} paths",ha='center')
 save(fig,12,'ctc',[13,14],'先合併相鄰重複再去blank；兩個target各由完整81路徑加總，posterior是依指定target條件化後的結果。')
 fig,ax=axes(1,1,size=(10,5),title='Every word and boundary candidate')
 q=O[15]['word_candidates'];ax=ax[0,0];ax.barh(np.arange(len(q)),[z['score']for z in q],color=[COLORS[1]if j==O[15]['best_candidate_index']else COLORS[0]for j in range(len(q))]);ax.set(yticks=np.arange(len(q)),yticklabels=[f"{z['word']} | boundary {z['boundary']}"for z in q],xlabel='prior × emission product');ax.invert_yaxis()
 save(fig,13,'word-candidates',[15],'每個詞與分界都使用完整frame emission與word prior；橘色是完整候選中的最大值。')
 # LSTM forward and cell.
 fig,ax=axes(1,3,size=(13,3.5),title='Standard, peephole, and coupled LSTM')
 vals=[fw(O[n],'c')for n in [19,21,22]];lo=min(x.min()for x in vals);hi=max(x.max()for x in vals);pad=max((hi-lo)*.08,.01)
 for a,x,t in zip(ax.flat,vals,['Standard','Peephole','Coupled input/forget']):lines(a,x,t,y='cell');a.set_ylim(lo-pad,hi+pad)
 save(fig,14,'lstm-variants',[16,19,21,22],'三種LSTM分別沿該群完整輸入計算cell；單步第16群是標準三步例的第一步。')
 fig,ax=axes(2,2,size=(11,7),title='Original scalar LSTM controls')
 for row,n in enumerate([17,18]):
  q=O[n]['steps'];lines(ax[row,0],[[z['ideal_c_after'],z['finite_c_after']]for z in q],f'Group {n}: cell after update',labels=['ideal gate','finite sigmoid'])
  lines(ax[row,1],[z['output_difference']for z in q],f'Group {n}: finite minus ideal',y='output difference')
 save(fig,15,'scalar-lstm',[17,18],'原控制例candidate/output採identity；有限sigmoid與理想0/1 gate的差異另用右圖完整顯示。')
 fig,ax=axes(1,3,size=(12,3.5),title='Cell carry and other gradient paths')
 q=O[20];arr=[np.diag(q['direct_carry_diagonal']),q['other_paths'],q['total_cell_from_initial_cell']];v=max(np.max(abs(np.asarray(x)))for x in arr)
 for a,x,t in zip(ax.flat,arr,['Direct carry','Other paths','Total cell Jacobian']):heat(a,x,t,'initial cell','final cell',symmetric=True,limit=v)
 save(fig,16,'cell-paths',[20],'直接carry、其他路徑及總cell Jacobian共用同一色階；直接carry與其他路徑相加得到總cell Jacobian。')
 fig,ax=axes(1,1,size=(10,4),title='Parameters from declared dimensions')
 q=O[23]['counts'];a=ax[0,0];a.bar([z['model']for z in q],[z['total']for z in q],color=COLORS[:len(q)]);a.set(ylabel='parameter count',ylim=(0,max(z['total']for z in q)*1.15));a.tick_params(axis='x',rotation=15)
 for i,z in enumerate(q):a.text(i,z['total'],str(z['total']),ha='center',va='bottom')
 save(fig,17,'parameter-counts',[23],'參數數量由CONFIG所列input/hidden/output/layer/context維度計算，每個組成項在表中保留。')
 # Training.
 fig,ax=axes(title='Shared scalar weight across time')
 cases=O[25]['cases']
 for w in dict.fromkeys(z['w']for z in cases):
  q=[z for z in cases if z['w']==w];n=[z['steps']for z in q]
  ax[0,0].semilogy(n,[max(abs(z['y']),1e-300)for z in q],'o-',label=f'w={w}')
  ax[0,1].semilogy(n,[max(abs(z['dy_dw']),1e-300)for z in q],'o-',label=f'w={w}')
 for a,t,y in zip(ax.flat,['Output magnitude','Shared derivative magnitude'],['|y|','|dy/dw|']):a.set(title=t,xlabel='unrolled steps',ylabel=y,xticks=sorted({z['steps']for z in cases}));a.legend();a.grid(alpha=.2)
 save(fig,18,'shared-power',[25],'每個時間copy都使用同一個w，總導數由每條edge的貢獻加總；圖用log軸顯示大小。')
 fig,ax=axes(title='BPTT sums four loss contributions')
 vals=np.array([flat(z['gradients'])for z in O[27]['terms']])
 heat(ax[0,0],vals,'Per-loss parameter gradient','parameter index','loss time',symmetric=True,annotate=False)
 ax[0,1].plot(flat(O[26]['parameter_gradients']),label='full BPTT');ax[0,1].plot(vals.sum(0),'--',label='sum of four losses');ax[0,1].set(title='All 40 coordinates',xlabel='parameter index',ylabel='gradient');ax[0,1].legend();ax[0,1].grid(alpha=.2)
 save(fig,19,'bptt-sources',[26,27],'左圖每列只從一個loss反傳；四列相加重建全部40個共享參數梯度。')
 fig,ax=axes(1,2,size=(12,4),title='Truncation and minibatch reduction')
 full=flat(O[26]['parameter_gradients']);q=O[28]['horizons']
 for z in q:ax[0,0].plot(flat(z['total_parameter_gradients'])-full,label=f"horizon {z['horizon']}")
 ax[0,0].set(title='Horizon gradient minus full BPTT',xlabel='parameter index',ylabel='difference');ax[0,0].legend(fontsize=8);ax[0,0].grid(alpha=.2)
 ax[0,1].plot(flat(O[29]['token_mean_gradient']),label='token mean');ax[0,1].plot(flat(O[29]['sentence_mean_gradient']),label='mean of sentence means');ax[0,1].set(title='Two weighting rules',xlabel='parameter index',ylabel='gradient');ax[0,1].legend(fontsize=8);ax[0,1].grid(alpha=.2)
 save(fig,20,'horizons-and-means',[28,29],'每個loss的horizon與完整BPTT比較；右圖把token平均和先句內平均的不同權重直接畫成參數梯度。')
 fig,ax=axes(title='Products of local and constant matrices')
 q=O[30];heat(ax[0,0],q['direct_final_wrt_initial'],'Nonlinear final-state Jacobian',symmetric=True)
 for z in O[31]['cases']:ax[0,1].semilogy([x['power']for x in z['powers']],[max(x['spectral_norm'],1e-300)for x in z['powers']],'o-',label=z['name'])
 ax[0,1].set(title='Spectral norm of each matrix power',xlabel='power',ylabel='operator norm');ax[0,1].legend(fontsize=7);ax[0,1].grid(alpha=.2)
 save(fig,21,'jacobian-products',[30,31],'非線性Jacobian使用逐步活化導數；固定矩陣例另外呈現衰減、Jordan與非正規的有限時間行為。')
 fig,ax=axes(title='Original histogram counts and explicit powers')
 heat(ax[0,0],O[32]['original_counts'],'Original histogram frequencies','bin','source panel',annotate=False)
 q=O[32]['new_matrix_powers'];ax[0,1].semilogy([z['power']for z in q],[z['spectral_norm']for z in q],'o-',label='spectral norm');ax[0,1].semilogy([z['power']for z in q],[z['max_absolute']for z in q],'s-',label='max absolute entry');ax[0,1].set(title='Declared 4 x 4 matrix',xlabel='power',ylabel='magnitude');ax[0,1].legend();ax[0,1].grid(alpha=.2)
 save(fig,22,'histograms',[32],'原六張直方圖保留頻數；右圖使用新增明列4×4矩陣的實際冪次，完整矩陣另列。')
 fig,ax=axes(2,2,size=(12,8),title='Cliff points and actual next loss')
 q=O[33];pts=q['points'];im=ax[0,0].imshow(q['grid_loss'],origin='lower',extent=[q['grid_w'][0],q['grid_w'][-1],q['grid_b'][0],q['grid_b'][-1]],aspect='auto',cmap='viridis');fig.colorbar(im,ax=ax[0,0],shrink=.8)
 ax[0,0].scatter([z['parameters'][0]for z in pts],[z['parameters'][1]for z in pts],c='white',s=35,edgecolors='black');ax[0,0].set(title='Loss surface and specified points',xlabel='w',ylabel='b')
 for i,z in enumerate(pts):
  nearby=any(np.linalg.norm(np.asarray(z['parameters'])-np.asarray(p['parameters']))<.035 for p in pts[:i])
  ax[0,0].annotate(str(i),z['parameters'],xytext=(5,-16 if nearby else 5),textcoords='offset points',fontsize=8,color='white',bbox={'facecolor':'black','alpha':.45,'edgecolor':'none','pad':1})
 for i,z in enumerate(pts):ax[0,1].plot([v['state']for v in z['states']],label=f'point {i}')
 ax[0,1].set(title='Complete scalar states',xlabel='time',ylabel='state');ax[0,1].legend(fontsize=8,loc='lower right',ncol=2);ax[0,1].grid(alpha=.2)
 x=np.arange(len(pts));raw=[np.linalg.norm(z['gradient'])for z in pts];clipped=[np.linalg.norm(z['clipped_gradient'])for z in pts]
 ax[1,0].bar(x-.18,raw,.36,label='raw');ax[1,0].bar(x+.18,clipped,.36,label='clipped');ax[1,0].axhline(G[33]['inputs']['clip'],color='black',ls='--',lw=.8,label='clip threshold');ax[1,0].set(yscale='log',title='Gradient norm',xlabel='point index',ylabel='norm',xticks=x);ax[1,0].legend(fontsize=8)
 for j,(k,label)in enumerate([('loss','before'),('raw_next_loss','raw next'),('clipped_next_loss','clipped next')]):ax[1,1].bar(x+(j-1)*.25,[z[k]for z in pts],.25,label=label)
 ax[1,1].set(title='Loss evaluated after each actual update',xlabel='point index',ylabel='loss',xticks=x);ax[1,1].legend(fontsize=8)
 save(fig,23,'cliff',[33],'每個指定點都保留完整state軌跡；raw/clipped更新後重新計算loss，下降或上升直接依右下圖判讀。')
 fig,ax=axes(1,1,size=(10,4),title='Global and coordinate clipping')
 q=O[34]['methods'];a=ax[0,0];x=np.arange(len(q[0]['gradient']))
 a.bar(x-.25,q[0]['gradient'],.25,label='raw')
 for j,z in enumerate(q):a.bar(x+j*.25,z['clipped'],.25,label=z['kind'])
 a.axhline(0,color='#455',lw=.7);a.set(xticks=x,xlabel='coordinate',ylabel='gradient');a.legend()
 save(fig,24,'clip-directions',[34],'三列柱狀依座標列出raw、global與coordinate clipping；完整norm、factor與更新後參數可直接讀表。')
 fig,ax=axes(title='GD, classical momentum, and NAG')
 for z in O[35]['runs']:
  path=[z['steps'][0]['theta_before']]+[v['theta_after']for v in z['steps']]
  a=np.asarray(path);ax[0,0].plot(a[:,0],a[:,1],'o-',ms=4,label=z['method'])
  ax[0,1].plot([z['steps'][0]['loss_before']]+[v['loss_after']for v in z['steps']],'o-',ms=3,label=z['method'])
 opt=O[35]['optimum'];ax[0,0].scatter(*opt,c='black',marker='*',s=100,label='optimum');ax[0,0].set(title='Parameter trajectory',xlabel='theta 0',ylabel='theta 1');ax[0,0].legend(fontsize=8);ax[0,0].grid(alpha=.2)
 ax[0,1].set(title='Actual quadratic objective',xlabel='updates',ylabel='objective');ax[0,1].legend(fontsize=8);ax[0,1].grid(alpha=.2)
 save(fig,25,'momentum',[35],'每一步gradient_point、velocity與參數已完整保存；圖使用更新後實際成本，保留軌跡中的上升。')
 fig,ax=axes(title='Adaptive accumulators and updates')
 for z in O[36]['runs']:
  ax[0,0].plot([v['accumulator_after'][0]for v in z['steps']],'o-',ms=3,label=z['method'])
  ax[0,1].plot([v['theta_after'][0]for v in z['steps']],'o-',ms=3,label=z['method'])
 for a,t,y in zip(ax.flat,['Coordinate 0 accumulator','Coordinate 0 after update'],['accumulator','theta 0']):a.set(title=t,xlabel='update index',ylabel=y);a.legend(fontsize=7);a.grid(alpha=.2)
 save(fig,26,'adaptive',[36],'四種累積量初始化與epsilon約定沿各自的定義重算；完整兩座標及每步分母均列在表中。')
 fig,ax=axes(title='Standard and peephole LSTM backpropagation')
 std=O[37];pee=O[38];a=np.array([s['backward']['c']for s in std['steps']]);b=np.array([s['backward']['c']for s in pee['steps']]);v=max(np.max(abs(a)),np.max(abs(b)))
 heat(ax[0,0],a,'Standard cell gradient','coordinate','time',symmetric=True,limit=v);heat(ax[0,1],b,'Peephole cell gradient','coordinate','time',symmetric=True,limit=v)
 save(fig,27,'lstm-backward',[37,38],'cell節點的總梯度共用色階；peephole多了output回到本輪cell，以及input/forget回到舊cell的路徑。')
 fig,ax=axes(1,3,size=(13,3.6),title='GRU gates and reset placement')
 heat(ax[0,0],fw(O[39],'r'),'Reset gate','coordinate','time',prob=True);heat(ax[0,1],fw(O[39],'z'),'Keep gate','coordinate','time',prob=True)
 a=fw(O[40]['reset_after_same_numbers'])-fw(O[40]['Cho_keep']);heat(ax[0,2],a,'Reset-after minus reset-before','coordinate','time',symmetric=True)
 save(fig,28,'gru',[39,40],'Cho的z是保留比例。右圖維持相同參數數字，只移動reset的矩陣順序，hidden便出現可量化差異。')
 fig,ax=axes(title='SCRN context and adaptive decay')
 lines(ax[0,0],fw(O[41],'s'),'Fixed scalar decay',y='context')
 lines(ax[0,1],fw(O[42],'s'),'Per-coordinate sigmoid decay',y='context')
 vals=np.r_[fw(O[41],'s').ravel(),fw(O[42],'s').ravel()];pad=max(np.ptp(vals)*.08,.01)
 for a in ax.flat:a.set_ylim(vals.min()-pad,vals.max()+pad)
 save(fig,29,'scrn',[41,42],'兩版先更新s_t再供hidden與輸出使用；每格decay與完整即時/共享梯度都在表中。')
 fig,ax=axes(1,2,size=(11,4),title='ReLU paths under identity-scaled initialization')
 vals=np.concatenate([np.asarray([v['h']for v in z['steps']]).ravel()for z in O[43]['runs']]);pad=max(np.ptp(vals)*.08,.01)
 for j,z in enumerate(O[43]['runs']):lines(ax[0,j],[v['h']for v in z['steps']],f"W = {z['scale']} I",y='hidden');ax[0,j].set_ylim(vals.min()-pad,vals.max()+pad)
 save(fig,30,'irnn',[43],'相同五步輸入下，ReLU active pattern逐步改變；零點導數取0，完整反傳另列。')
 fig,ax=axes(1,3,size=(13,3.5),title='Add the two marked values')
 vals=G[44]['inputs']['values'];mask=G[44]['inputs']['masks']
 for i,a in enumerate(ax.flat):
  x=np.arange(len(vals[i]));a.bar(x,vals[i],color=[COLORS[1]if v else COLORS[0]for v in mask[i]]);a.set(title=f"Target = {O[44]['targets'][i]:.6g}",xlabel='time',ylabel='value',xticks=x,ylim=(0,1))
 save(fig,31,'adding',[44],'橘色兩格相加得到target；三筆有限樣本MSE、Uniform母體1/6與原文列值各依其條件保留。')
 fig,ax=axes(title='Two immediate gradient regularizers')
 versions=O[45]['versions'];v=max(np.max(abs(np.asarray(z['immediate_W_gradient'])))for z in versions)
 for a,z in zip(ax.flat,versions):heat(a,z['immediate_W_gradient'],z['mode'],'column','row',symmetric=True,limit=v)
 save(fig,32,'regularizer',[45],'norm-ratio與squared-norm-ratio的immediate W梯度共用色階；hidden與upstream在此微分中固定。')
 fig,ax=axes(title='Six cells on the same delayed-recall input')
 q=O[48]['models'];ax[0,0].bar([z['model']for z in q],[z['loss']for z in q],color=COLORS);ax[0,0].set(title='Loss under declared initial parameters',ylabel='loss');ax[0,0].tick_params(axis='x',rotation=20)
 for z in q:
  v=np.linalg.norm(z['input_gradients'],axis=1);ax[0,1].plot(v,'o-',ms=3,label=z['model'])
 ax[0,1].set(title='Input-gradient norm at every time',xlabel='time',ylabel='norm',xticks=np.arange(len(q[0]['input_gradients'])));ax[0,1].legend(fontsize=8);ax[0,1].grid(alpha=.2)
 save(fig,33,'delayed-six-cells',[48],'同一份明列讀取題交給六種cell，先觀察指定參數下的loss與各時間輸入敏感度；正式實訓另在training Notebook。')
 manifest={'figures':F,'count':len(F),'source':'current results.json','group_coverage':sorted({g for f in F for g in f['groups']})}
 (out/'figure-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
 return manifest
