from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
from hidden_more_examples import plain

plt.rcParams.update({'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans','font.size':11,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
COLORS=['#2563eb','#e76f51','#159588','#9b5de5']
GROUPS=[
'block_features','box_loss','inference_and_loss_augmentation','prediction_loss_upper_bound','known_type_margin_constraints','correct_output_latent_type','affine_upper_envelope','scalar_nonconvex_objective','two_valid_auxiliary_bounds','initialization_and_local_minima','four_sample_training_excluded','four_sample_training_full','total_descent_and_individual_losses','source_assignment_animation','frozen_competitor_counterexample','working_set_rounds','max_vs_sum_inference','hidden_crf_gradient','latent_perceptron_update','hard_completion_and_soft_posterior','head_permutation','dc_decomposition_conditions','sum_mean_regularization','tie_subgradient_stationary_point']
def export_groups(payload,out,names):
 out=Path(out);out.mkdir(parents=True,exist_ok=True);files=[]
 for name in names:
  rows=[]
  def walk(v,path):
   if isinstance(v,dict):
    for k,z in v.items():walk(z,path+'.'+k if path else k)
   elif isinstance(v,list):
    for i,z in enumerate(v):walk(z,path+f'[{i}]')
   else:rows.append({'field':path,'value':v})
  walk(payload['groups'][name],'')
  p=out/(name+'-all-fields.csv');pd.DataFrame(rows).to_csv(p,index=False,encoding='utf-8-sig');files.append(p.name)
 return files
def matrix(ax,A,rows,cols,title,cmap='Blues',limits=None,fmt='.3f'):
 A=np.array(A,float);lo,hi=(limits if limits is not None else(A.min(),A.max()))
 if lo==hi:hi=lo+1.
 im=ax.imshow(A,aspect='auto',cmap=cmap,vmin=lo,vmax=hi)
 ax.set_xticks(range(A.shape[1]),cols);ax.set_yticks(range(A.shape[0]),rows);ax.set_title(title)
 for i in range(A.shape[0]):
  for j in range(A.shape[1]):
   v=0 if abs(A[i,j])<.5*10**(-int(fmt[1:-1]))else A[i,j]
   ax.text(j,i,format(v,fmt),ha='center',va='center',color='white'if sum(c*v for c,v in zip((.2126,.7152,.0722),im.cmap(im.norm(A[i,j]))[:3]))<.48 else'#142738',fontsize=10)
 return im

def make_figures(payload,out,scope='all'):
 G=payload['groups'];out=Path(out);out.mkdir(parents=True,exist_ok=True);manifest=[]
 def save(f,name,title,groups,caption):
  f.savefig(out/name,dpi=140,bbox_inches='tight',facecolor='white');plt.close(f);w,h=Image.open(out/name).size
  manifest.append({'file':name,'title':title,'groups':groups,'caption':caption,'width':w,'height':h})
 if scope in ['all','cccp']:
  q=G['block_features'];f,a=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
  A=np.array(q['psi']).reshape(6,4);mx=max(abs(A).max(),1)
  matrix(a[0],A,[f'y{y}, h{h}'for y in range(3)for h in range(2)],['h0:f0','h0:f1','h1:f0','h1:f1'],'Two heads in one feature vector','RdBu_r',[-mx,mx],'.1f')
  a[1].bar(range(4),q['w'],color=[COLORS[0]]*2+[COLORS[1]]*2);a[1].axhline(0,c='gray',lw=.8);a[1].set_xticks(range(4),['h0:w0','h0:w1','h1:w0','h1:w1']);a[1].set_title('Current weights')
  save(f,'01-block-features.png','把兩個外觀模型接成同一個向量',['block_features'],'每個候選只啟用一個 head 的特徵區塊，內積就會選到該模型的分數。')
  q=G['inference_and_loss_augmentation'];f,a=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
  limits=(min(np.min(q['scores'][0]),np.min(q['augmented'])),max(np.max(q['scores'][0]),np.max(q['augmented'])))
  matrix(a[0],q['scores'][0],['gold y0','near y1','far y2'],['h0','h1'],'Raw scores',limits=limits)
  matrix(a[1],q['augmented'],['gold y0','near y1','far y2'],['h0','h1'],'Score + task loss',limits=limits)
  save(f,'02-loss-augmented-scores.png','一般推論與加上任務損失的推論',['inference_and_loss_augmentation','box_loss'],'相同分數表加入候選框的 IoU 損失後，最違反候選可能改變。')
  q=G['affine_upper_envelope'];f,a=plt.subplots(figsize=(9,4.3),layout='constrained')
  for i in range(3):a.plot(q['w'],np.array(q['lines'])[:,i],lw=1.3,ls='--',label=f'{q["slopes"][i]:g}w {q["intercepts"][i]:+g}',color=COLORS[i])
  a.plot(q['w'],q['envelope'],c='#182f3b',lw=2.6,label='maximum');a.set_xlabel('w');a.set_ylabel('Score');a.legend(ncol=2);a.set_title('Upper envelope of affine scores')
  save(f,'03-affine-envelope.png','多個 affine 分數的上包絡',['affine_upper_envelope'],'每個區間由分數最高的分支決定斜率；在交點處，最高分支會更換。')
  q=G['scalar_nonconvex_objective'];A=np.array(q['rows']);ix={n:i for i,n in enumerate(q['columns'])};f,a=plt.subplots(figsize=(10,4.8),layout='constrained')
  for k,c,style in [('J',COLORS[0],'-'),('Q_excluded',COLORS[1],'--'),('Q_full',COLORS[3],':')]:a.plot(A[:,0],A[:,ix[k]],label=k,c=c,ls=style,lw=2.2)
  for j,k in enumerate(['positive','negative']):
   r=G['initialization_and_local_minima'][k];ww=[r['initial'][0]]+[t['after']['w'][0]for t in r['trace']];jj=[r['trace'][0]['before']['objective']]+[t['after']['objective']for t in r['trace']]
   a.plot(ww,jj,'o-',c=COLORS[j+1],ms=7,label=k+' start')
  a.set_xlabel('w');a.set_ylabel('Objective');a.set_title(f'Scalar latent objective and h0 bounds (C={q["C"]:g})');a.legend()
  save(f,'04-scalar-bounds-minima.png','標量目標、兩種上界與不同初始值',['scalar_nonconvex_objective','initialization_and_local_minima'],'固定正確解釋 h0 可得到兩個合法上界；兩個初始值沿不同分支到達不同局部解。')
  q=G['two_valid_auxiliary_bounds'];f,a=plt.subplots(figsize=(10,4.3),layout='constrained');xx=np.arange(len(q['points']))
  for j,(k,l)in enumerate([('latent','L'),('excluded','A excluded'),('full','A full')]):
   bars=a.bar(xx+(j-1)*.24,[p[k][0]for p in q['points']],.24,label=l,color=COLORS[j]);a.bar_label(bars,fmt='%g',padding=3,fontsize=10)
  a.set_xticks(xx,[str(p['w'])for p in q['points']]);a.set_xlabel('Probe w');a.set_ylabel('Loss / upper bound');a.legend();a.set_title('Both upper bounds touch at the anchor')
  save(f,'05-two-upper-bounds.png','四個探測點的真實 loss 與兩上界',['two_valid_auxiliary_bounds'],'兩個上界在 anchor 接觸原目標；離開 anchor 後，包含其他正確解釋的上界可能較高。')
  q=G['four_sample_training_excluded'];u=G['four_sample_training_full'];f,a=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
  for j,(r,label)in enumerate([(q,'exclude gold'),(u,'include gold')]):
   tr=r['trace'];x=np.arange(len(tr)+1);vals=[tr[0]['before']['objective']]+[t['after']['objective']for t in tr]
   a[0].plot(x,vals,'o-',label='J / '+label,color=COLORS[j])
   a[0].plot(np.arange(1,len(tr)+1),[t['surrogate_after']for t in tr],'x--',label='Q at new w / '+label,color=COLORS[j])
  states=[q['trace'][0]['before']]+[t['after']for t in q['trace']]
  matrix(a[1],[s['gold_completion']for s in states],[f'after {i}'for i in range(len(states))],['A','B','C','D'],'Gold completion (exclude-gold run)','Blues',[0,1],'.0f')
  a[0].set_xlabel('Convex subproblems solved');a[0].set_ylabel('Objective');a[0].legend(fontsize=9);a[0].set_title('J(new w) ≤ Q(new w) ≤ J(old w)')
  save(f,'06-cccp-descent.png','CCCP 的總目標、上界與正確解釋',['four_sample_training_excluded','four_sample_training_full'],'每輪固定正確解釋再解 QP；新權重下的真實目標位於該輪上界之下。')
  f,a=plt.subplots(1,2,figsize=(11,4.1),layout='constrained');st=[q['trace'][0]['before']]+[t['after']for t in q['trace']];xx=np.arange(len(st))
  for j in range(4):a[0].plot(xx,[s['hinge'][j]for s in st],'o-',label=chr(65+j),color=COLORS[j])
  counts=[sum(np.array(s['prediction_y'])==0)for s in st];a[1].plot(xx,counts,'o-',c=COLORS[0],ms=8)
  for x,y in zip(xx,counts):a[1].text(x,y+.08,f'{y}/4',ha='center')
  a[1].set_ylim(-.1,4.5);a[1].set_yticks(range(5));a[1].set_ylabel('Correct output predictions')
  for ax in a:ax.set_xlabel('Convex subproblems solved');ax.set_xticks(xx)
  a[0].legend(ncol=4);a[0].set_ylabel('Per-sample latent hinge');a[0].set_title('Individual losses');a[1].set_title('Task accuracy at each weight')
  save(f,'07-individual-losses.png','每筆 loss 與逐輪預測',['total_descent_and_individual_losses'],'總目標下降時，個別 hinge 與分類正確數仍依各自的數值改變；可直接追蹤四筆樣本。')
  last=u['trace'][-1]['qp'];f,a=plt.subplots(2,1,figsize=(12,5.8),layout='constrained')
  labels=[f'{r}:{y},{h}'for r,y,h in last['constraints']];xx=np.arange(len(labels));res=np.array(last['residuals'])
  a[0].bar(xx,np.where(abs(res)<1e-10,0,res),color=COLORS[0]);a[0].set_ylabel('D w + slack − loss');a[0].set_ylim(-.04,max(.4,float(res.max())*1.1));a[0].set_title('Last full QP: every margin residual')
  a[1].bar(xx,last['alpha'],color=COLORS[1]);a[1].set_ylabel('Dual alpha');a[1].set_title(f'Primal {last["objective"]:.9f}; dual {last["dual_value"]:.9f}')
  for ax in a:ax.set_xticks(xx,labels,rotation=55,ha='right',fontsize=8)
  a[1].set_xlabel('sample : output, hidden type')
  save(f,'08-qp-constraints.png','最後一輪完整 QP 的 24 條限制',['four_sample_training_full'],'每條限制都列出剩餘間隔與對偶乘子；原始小數及三種互補殘差保存在同輪表格。')
  q=G['frozen_competitor_counterexample'];f,a=plt.subplots(1,2,figsize=(11,4),layout='constrained')
  st=[q['old'],q['frozen_single_candidate'],q['full_state']]
  matrix(a[0],[np.array(s['scores'])[0,1]+1 for s in st],['old w','one candidate','both candidates'],['wrong h0 + loss','wrong h1 + loss'],'Incorrect explanations after each update')
  a[1].bar(['old','one candidate','both'],[s['objective']for s in st],color=COLORS[:3]);a[1].set_ylabel('True objective');a[1].set_title('Keep the working set and search again')
  save(f,'09-working-set.png','固定單一錯誤候選與完整工作集合',['frozen_competitor_counterexample','working_set_rounds'],'更新後重新搜尋，會找到先前未納入的錯誤解釋；把兩條限制一起保留才得到完整凸子問題的解。')
 if scope in ['all','extensions']:
  q=G['max_vs_sum_inference'];f,a=plt.subplots(1,3,figsize=(12,3.5),layout='constrained')
  matrix(a[0],q['scores'],['y0','y1'],['h0','h1'],'Joint scores')
  x=np.arange(2);a[1].bar(x-.16,q['max_scores'],.32,label='max',color=COLORS[0]);a[1].bar(x+.16,q['log_sum_exp'],.32,label='log-sum-exp',color=COLORS[1]);a[1].set_xticks(x,['y0','y1']);a[1].legend(loc='lower center',bbox_to_anchor=(.5,-.26),ncol=2,frameon=False);a[1].set_title('Aggregate hidden explanations')
  a[2].bar(x,q['conditional_label_probability'],color=COLORS[:2]);a[2].set_xticks(x,['y0','y1']);a[2].set_ylim(0,1);a[2].set_title('P(y | x)')
  save(f,'10-max-versus-sum.png','取最大分數與累加隱藏解釋',['max_vs_sum_inference'],'一個很高的分支與兩個中等分支，在 max 和 log-sum-exp 下可能產生不同輸出。')
  q=G['hidden_crf_gradient'];f,a=plt.subplots(1,3,figsize=(13,3.8),layout='constrained');x=np.arange(4)
  a[0].bar(x-.15,q['model_expectation'],.3,label='all y,h',color=COLORS[0]);a[0].bar(x+.15,q['gold_expectation'],.3,label='gold y, all h',color=COLORS[1]);a[0].legend(fontsize=9);a[0].set_title('Two feature expectations')
  a[1].bar(x,q['gradient'],color=COLORS[:4]);a[1].axhline(0,c='gray',lw=.7);a[1].set_title('NLL gradient')
  for ax in a[:2]:ax.set_xticks(x,['00','01','10','11']);ax.set_xlabel('y,h coordinate')
  H=np.array(q['hessian']);m=abs(H).max();matrix(a[2],H,['00','01','10','11'],['00','01','10','11'],'Hessian = Cov(all) − Cov(gold)','RdBu_r',[-m,m])
  save(f,'11-hcrf-derivatives.png','HCRF 的兩個期望與 Hessian',['hidden_crf_gradient'],'梯度是整體後驗期望減掉固定正確輸出的後驗期望；Hessian 是兩個協方差矩陣的差。')
  q=G['latent_perceptron_update'];f,a=plt.subplots(1,3,figsize=(12,3.7),layout='constrained')
  A=np.array([q['scores'],q['new_scores']]);limits=[A.min(),A.max()]
  matrix(a[0],q['scores'],['gold y0','wrong y1'],['h0','h1'],'Before update',limits=limits)
  matrix(a[1],q['new_scores'],['gold y0','wrong y1'],['h0','h1'],'After update',limits=limits)
  x=np.arange(2);a[2].bar(x-.15,q['w'],.3,label='before',color=COLORS[0]);a[2].bar(x+.15,q['new_w'],.3,label='after',color=COLORS[1]);a[2].set_xticks(x,['w0','w1']);a[2].legend();a[2].set_title(f'Feature-difference update, eta={q["eta"]:g}')
  save(f,'12-latent-perceptron.png','隱藏 Perceptron 的前後分數',['latent_perceptron_update'],'固定正確輸出的最高分解釋，再減掉目前整體最高分候選的特徵，沿差向量更新。')
  q=G['hard_completion_and_soft_posterior'];f,a=plt.subplots(figsize=(8.5,4),layout='constrained');A=np.array(q['posterior'])
  for j in range(2):a.plot(q['temperatures'],A[:,j],'o-',label=f'h{j}',color=COLORS[j])
  a.set_xscale('log');a.invert_xaxis();a.set_ylim(-.03,1.03);a.set_xlabel('Temperature (decreasing →)');a.set_ylabel('P(h | gold y,x)');a.legend();a.set_title('Soft posterior approaches the maximizing explanation')
  save(f,'13-soft-completion.png','溫度與隱藏解釋的後驗',['hard_completion_and_soft_posterior'],'溫度降低時，後驗越集中在高分解釋；同分分支則保留各自的後驗質量。')
  q=G['head_permutation'];f,a=plt.subplots(1,2,figsize=(11,3.8),layout='constrained');x=np.arange(4)
  a[0].bar(x-.15,q['w'],.3,label='original',color=COLORS[0]);a[0].bar(x+.15,q['swapped_w'],.3,label='swap heads',color=COLORS[1]);a[0].set_xticks(x,['h0:w0','h0:w1','h1:w0','h1:w1']);a[0].legend();a[0].set_title('Swap parameter blocks')
  old=np.array(q['original']['scores']).max(axis=2);new=np.array(q['swapped']['scores']).max(axis=2)
  a[1].plot(old.flatten(),new.flatten(),'o',c=COLORS[2]);lo=min(old.min(),new.min());hi=max(old.max(),new.max());a[1].plot([lo,hi],[lo,hi],'--',c='gray');a[1].set_xlabel('Original max score');a[1].set_ylabel('Swapped max score');a[1].set_title('All output scores stay on y=x')
  save(f,'14-head-permutation.png','交換外觀模型編號後的分數',['head_permutation'],'兩個 head 的權重互換後，每個輸出的最高分保持相同；隱藏編號隨之交換。')
  q=G['dc_decomposition_conditions'];f,a=plt.subplots(1,2,figsize=(11,4),layout='constrained')
  for key,c in [('f',COLORS[0]),('convex',COLORS[1]),('concave',COLORS[2])]:a[0].plot(q['x'],q[key],label=key,c=c)
  a[0].legend();a[0].set_xlabel('x');a[0].set_title('A smooth DC decomposition')
  a[1].loglog(q['continuous_counterexample_x'],q['slope_from_zero'],'o-',c=COLORS[3]);a[1].set_xlabel('x > 0');a[1].set_ylabel('sqrt(x) / x');a[1].set_title('Continuity alone permits an unbounded local slope')
  save(f,'15-dc-conditions.png','光滑 DC 分解與連續函數的斜率',['dc_decomposition_conditions'],'四次式可直接拆成凸項與凹項；平方根例子則顯示原點附近的局部斜率持續增加。')
  q=G['sum_mean_regularization'];f,a=plt.subplots(figsize=(8.5,4),layout='constrained')
  a.bar(['C sum(loss)','n C mean(loss)','C mean(loss)'],[q['sum_objective'],q['mean_objective'],q['mistakenly_unchanged_C_mean']],color=COLORS[:3])
  a.set_ylabel('Objective at the same w');a.set_title(f'Sum / mean convention (n={q["n"]}, C={q["C_sum"]:g})')
  save(f,'16-sum-and-mean.png','損失加總與平均的係數',['sum_mean_regularization'],'把四筆損失的加總改成平均時，係數乘上四，才能得到相同目標。')
  q=G['tie_subgradient_stationary_point'];r=G['scalar_nonconvex_objective'];A=np.array(r['rows']);ix=r['columns'].index('J');f,a=plt.subplots(figsize=(9,4.4),layout='constrained')
  a.plot(A[:,0],A[:,ix],lw=2.2,c=COLORS[0],label='J')
  a.scatter([0],[q['J_at_zero']],s=75,c='#152d3a',label='averaged slope = 0',zorder=4)
  for j,p in enumerate(q['pure_branch_choices']):
   a.scatter(p['next_w'],p['next_J'],s=80,c=COLORS[j+1],label=f'choose h{p["gold_h"]}',zorder=4)
   a.annotate('',xy=(p['next_w'],p['next_J']),xytext=(0,q['J_at_zero']),arrowprops={'arrowstyle':'->','color':COLORS[j+1]})
  a.set_xlabel('w');a.set_ylabel('Objective');a.legend();a.set_title('Averaged slope can stay at a DC stationary point')
  save(f,'17-tie-stationary.png','同分處的平均斜率與單一分支',['tie_subgradient_stationary_point'],'平均斜率為零時可留在原點；選定不同分支，會得到圖中的兩個凸子問題解。')
 (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 return manifest
