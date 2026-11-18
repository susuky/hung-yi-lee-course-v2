"""Computed figures and explicit constructions for Why Deep."""
from pathlib import Path
import json,itertools
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from PIL import Image
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'experiments/output/why-deep-2016';FIG=ROOT/'assets/figures/why-deep-2016';FIG.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(1);torch.set_default_dtype(torch.float64)
plt.rcParams.update({'font.family':'Microsoft JhengHei','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','figure.facecolor':'white','savefig.facecolor':'white','axes.unicode_minus':False})
BLUE='#277DA8';RED='#C6634B';GREEN='#447B64';GRAY='#7B8490';CM=ListedColormap(['#DCE9F2','#F1B3A2'])
records=[]
def finish(fig,name):
 p=FIG/name;fig.savefig(p,dpi=145,bbox_inches='tight');plt.close(fig)
 with Image.open(p)as im:w,h=im.size
 records.append({'path':p.relative_to(ROOT).as_posix(),'kind':'computed_figure','width':w,'height':h})
def read(p):return json.loads(p.read_text('utf-8'))
def save(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def tent(x):return 2*np.maximum(x,0)-4*np.maximum(x-.5,0)+2*np.maximum(x-1,0)
def folded(x,k):
 y=x.copy()
 for _ in range(k):y=tent(y)
 return y
def softmax(x):e=np.exp(x-np.max(x));return e/e.sum()
def params(d):return sum((a+1)*b for a,b in zip(d[:-1],d[1:]))
r=read(OUT/'results.json');data=np.load(OUT/'data.npz');grid=np.load(OUT/'grid.npz');xy=grid['x'];axis=grid['axis']
by={x['name']:x for x in r['runs']+r['mimic_runs']}
m={'historical_parameters':{'deep5':params([429]+[2048]*5+[9304]),'shallow3772':params([429,3772,9304]),'deep7':params([429]+[2048]*7+[9304]),'shallow4634':params([429,4634,9304])},'toy_parameters':{'shallow':params([2,152,1]),'deep':params([2,16,16,16,1])}}
# A common detector receives gradients through both class outputs.
x=np.array([2.,-1.]);w=np.array([.5,-.25]);v=np.array([.8,-.4]);h=x@w;logits=h*v;p=softmax(logits);delta=p-np.array([0.,1.]);parts=delta*v;gh=parts.sum();gw=gh*x;wn=w-.1*gw
m['shared_gradient']={'x':x.tolist(),'w':w.tolist(),'head_weights':v.tolist(),'hidden':float(h),'logits':logits.tolist(),'probabilities':p.tolist(),'loss':float(-np.log(p[1])),'head_contributions':parts.tolist(),'hidden_gradient':float(gh),'weight_gradient':gw.tolist(),'updated_w':wn.tolist(),'updated_loss':float(-np.log(softmax((x@wn)*v)[1]))}
fig,ax=plt.subplots(1,2,figsize=(9.2,3.5));ax[0].bar(['出口 0','出口 1','加總'],[*parts,gh],color=[BLUE,RED,GREEN]);ax[0].set_ylabel('對共同 h 的梯度');ax[0].set_title('兩條路徑一起更新前層')
ax[1].plot([0,1],w,'o-',color=GRAY,label='更新前');ax[1].plot([0,1],wn,'o-',color=BLUE,label='η=0.1 更新後');ax[1].set_xticks([0,1],['w1','w2']);ax[1].set_title('同一份 w 收到加總後的梯度');ax[1].legend();fig.tight_layout();finish(fig,'01-shared-gradient.png')
# Constructive one-dimensional approximation.
xx=np.linspace(0,1,2001);yy=np.sin(2*np.pi*xx);m['piecewise']=[]
fig,axs=plt.subplots(1,3,figsize=(11.5,3.3),sharey=True)
for ax,n in zip(axs,[4,8,16]):
 knots=np.linspace(0,1,n+1);vals=np.sin(2*np.pi*knots);slopes=np.diff(vals)/np.diff(knots)
 pred=vals[0]+slopes[0]*xx
 for j in range(1,n):pred+=(slopes[j]-slopes[j-1])*np.maximum(xx-knots[j],0)
 err=float(np.max(np.abs(pred-yy)));m['piecewise'].append({'segments':n,'knots':knots.tolist(),'values':vals.tolist(),'slopes':slopes.tolist(),'grid_max_abs_error':err})
 ax.plot(xx,yy,color=GRAY,label='sin(2πx)');ax.plot(xx,pred,color=BLUE,label='ReLU 折線');ax.scatter(knots,vals,s=14,color=BLUE);ax.set_title(str(n)+' 段｜最大誤差 '+format(err,'.4f'));ax.set_xlabel('x')
axs[0].legend();fig.tight_layout();finish(fig,'02-piecewise-approximation.png')
# Exact parity construction, exhaustively enumerated.
parity=[]
for d in range(1,13):
 a=np.array(list(itertools.product([0,1],repeat=d)),dtype=np.int64);truth=(a.sum(1)%2==0)
 z=a[:,0].copy()
 for j in range(1,d):z=np.maximum(z-a[:,j],0)+np.maximum(a[:,j]-z,0)
 pred=1-z;parity.append({'bits':d,'inputs':len(a),'dnf_terms':2**(d-1),'xor_gates':d-1,'xor_plus_final_not':d,'errors':int(np.sum(pred!=truth))})
m['parity']=parity
fig,ax=plt.subplots(figsize=(7.3,4.2));ds=np.arange(1,13);ax.plot(ds,[q['dnf_terms']for q in parity],'o-',color=RED,label='兩層 AND/OR：DNF 項數');ax.plot(ds,ds,'s-',color=BLUE,label='XOR 樹加最後一個 NOT');ax.set_yscale('log',base=2);ax.set_xticks(ds);ax.set_xlabel('輸入 bit 數 d');ax.set_ylabel('項數／閘數（log2 軸）');ax.legend();ax.set_title('把已算好的 parity 接著用');fig.tight_layout();finish(fig,'03-parity-cost.png')
# A numerical version of the lecture's XOR folding picture.
bx=np.array([[0,0],[1,0],[0,1],[1,1]],dtype=float);btarget=np.logical_xor(bx[:,0],bx[:,1]).astype(int)
z1=2*bx[:,0]-2*bx[:,1]-1;z2=-2*bx[:,0]+2*bx[:,1]-1;hidden=1/(1+np.exp(-np.column_stack([z1,z2])))
m['xor_fold']={'inputs':bx.tolist(),'labels':btarget.tolist(),'hidden':hidden.tolist(),'decision_threshold':.6,'sum':hidden.sum(1).tolist(),'predictions':(hidden.sum(1)>.6).astype(int).tolist()}
fig,axs=plt.subplots(1,2,figsize=(9.5,4.3))
for ax,coords in zip(axs,[bx,hidden]):
 for cls,col in [(0,BLUE),(1,RED)]:ax.scatter(coords[btarget==cls,0],coords[btarget==cls,1],color=col,s=80,label='XOR='+str(cls))
 ax.set_aspect('equal');ax.set_xlim(-.12,1.12);ax.set_ylim(-.12,1.12);ax.set_xlabel('第一個座標');ax.set_ylabel('第二個座標')
for i,lab in enumerate(['00','10','01','11']):axs[0].annotate(lab,bx[i],xytext=(6,5),textcoords='offset points')
axs[1].annotate('00、11 疊在這裡',hidden[0],xytext=(5,9),textcoords='offset points',fontsize=10)
axs[1].plot([0,.6],[.6,0],color=GREEN,label='h1+h2=0.6');axs[1].legend(loc='upper right');axs[0].set_title('原本四個角落');axs[1].set_title('兩個 sigmoid 之後');fig.tight_layout();finish(fig,'04-xor-folding.png')
# Repeated tent maps and equivalent shallow hinge expansions.
m['tent']=[]
fig,axs=plt.subplots(2,2,figsize=(9.6,6.3),sharex=True,sharey=True)
for ax,L in zip(axs.ravel(),[1,2,3,6]):
 deep=folded(xx,L);shallow=(2**L)*xx
 for j in range(1,2**L):shallow+=2**(L+1)*(-1)**j*np.maximum(xx-j/2**L,0)
 m['tent'].append({'folds':L,'linear_regions':2**L,'composed_relu_units':3*L,'shallow_hinge_units_including_base':2**L,'max_equivalence_error':float(np.max(np.abs(deep-shallow)))})
 ax.plot(xx,deep,color=BLUE,lw=1.4);ax.set_title(str(L)+' 次摺疊 → '+str(2**L)+' 段直線');ax.set_xlabel('x');ax.set_ylabel('T 的重複合成')
fig.tight_layout();finish(fig,'05-tent-composition.png')
# The same colored samples through two folds.
u=(data['diamond-17-n512_x']+1)/2;colors=data['diamond-17-n512_y'];stages=[u,tent(u),folded(u,2)]
fig,axs=plt.subplots(1,3,figsize=(11.2,3.7))
for ax,z,title in zip(axs,stages,['原座標 u','第一次 T(u)','第二次 T(T(u))']):
 ax.scatter(z[:,0],z[:,1],c=colors,cmap=CM,s=12,edgecolors='none');ax.set_aspect('equal');ax.set_title(title);ax.set_xlim(0,1);ax.set_ylim(0,1)
axs[2].plot([0,1],[1,0],color=GREEN,lw=2);fig.tight_layout();finish(fig,'06-diamond-fold-stages.png')
# Explicit weights fit inside exactly the same 609-parameter deep architecture.
model=nn.Sequential(nn.Linear(2,16),nn.ReLU(),nn.Linear(16,16),nn.ReLU(),nn.Linear(16,16),nn.ReLU(),nn.Linear(16,1))
with torch.no_grad():
 for p0 in model.parameters():p0.zero_()
 for coordinate in range(2):
  for j in range(3):
   row=3*coordinate+j;model[0].weight[row,coordinate]=.5;model[0].bias[row]=.5-.5*j
   model[2].weight[row,3*coordinate:3*coordinate+3]=torch.tensor([2.,-4.,2.]);model[2].bias[row]=-.5*j
 model[4].weight[0,:6]=torch.tensor([2.,-4.,2.,2.,-4.,2.]);model[6].weight[0,0]=10;model[6].bias[0]=-10
with torch.no_grad():cg=model(torch.from_numpy(xy)).ravel().numpy();ct=model(torch.from_numpy(data['test_x'])).ravel().numpy()
expected=10*(folded((xy+1)/2,2).sum(1)-1)
m['constructed_deep']={'parameters':sum(p0.numel()for p0 in model.parameters()),'test_accuracy':float(np.mean((ct>=0)==data['test_diamond_y'])),'max_grid_logit_error':float(np.max(np.abs(cg-expected))),'test_size':len(ct),'updates':0}
np.savez_compressed(OUT/'constructed-deep-weights.npz',**{k:v.detach().numpy()for k,v in model.state_dict().items()});np.savez_compressed(OUT/'constructed-deep-predictions.npz',test=ct,grid=cg)
# Result summaries, no outcome-dependent reruns.
m['matched_summary']=[]
fig,axs=plt.subplots(1,2,figsize=(10,4.2))
for kind,col in [('shallow',BLUE),('deep',RED)]:
 for n in [128,512,2048]:
  q=[z for z in r['runs']if z['name'].startswith('diamond-')and z['training_size']==n and z['kind']==kind]
  acc=np.array([z['metrics']['test']['accuracy']for z in q]);bce=np.array([z['metrics']['test']['bce']for z in q])
  m['matched_summary'].append({'kind':kind,'n':n,'accuracy_mean':float(acc.mean()),'accuracy_min':float(acc.min()),'accuracy_max':float(acc.max()),'bce_mean':float(bce.mean())})
  xpos=[128,512,2048].index(n)+(0 if kind=='shallow'else .13)
  axs[0].scatter([xpos]*3,acc*100,c=col,s=40);axs[0].plot([xpos-.04,xpos+.04],[acc.mean()*100]*2,color=col,lw=3)
  axs[1].scatter([xpos]*3,bce,c=col,s=40)
 axs[0].plot([],[],color=col,marker='o',label=kind+'｜609 參數')
for ax in axs:ax.set_xticks([.065,1.065,2.065],['128','512','2048']);ax.set_xlabel('訓練點數');ax.grid(axis='y',alpha=.2)
axs[0].set_ylabel('測試正確率（%）');axs[0].legend();axs[1].set_ylabel('測試 binary cross-entropy');fig.suptitle('同參數、同訓練點、同 batch 排程｜3 個 seeds');fig.tight_layout();finish(fig,'07-matched-budget-results.png')
# Constructed function, directly trained solutions, identical grid.
fig,axs=plt.subplots(1,3,figsize=(11.2,3.5))
zdeep=np.load(OUT/'diamond-17-n512-deep-predictions.npz')['grid']
for ax,z,title in zip(axs,[grid['diamond_y'],(cg>=0).astype(float),(zdeep>=0).astype(float)],['四個菱形的目標','手設深網路：測試 100%','Adam 深網路：測試 95.34%']):
 ax.imshow(z.reshape(161,161),origin='lower',extent=[-1,1,-1,1],cmap=CM,vmin=0,vmax=1);ax.set_title(title);ax.set_xlabel('x1');ax.set_ylabel('x2')
fig.tight_layout();finish(fig,'08-constructed-and-trained.png')
for n in [128,512,2048]:
 fig,axs=plt.subplots(1,2,figsize=(8.3,3.7))
 for ax,kind in zip(axs,['shallow','deep']):
  name=f'diamond-17-n{n}-'+kind;pred=np.load(OUT/(name+'-predictions.npz'))['grid'];q=by[name];tr=data[f'diamond-17-n{n}_x'];ty=data[f'diamond-17-n{n}_y']
  ax.imshow((pred>=0).reshape(161,161),origin='lower',extent=[-1,1,-1,1],cmap=CM,vmin=0,vmax=1)
  ax.contour(axis,axis,grid['diamond_y'].reshape(161,161),levels=[.5],colors='#34495E',linewidths=.7)
  if n==128:ax.scatter(tr[:,0],tr[:,1],c=ty,cmap=CM,s=12,edgecolors='#444',linewidths=.3)
  ax.set_title(kind+'｜測試 '+format(q['metrics']['test']['accuracy']*100,'.2f')+'%');ax.set_xlabel('x1');ax.set_ylabel('x2')
 fig.suptitle('seed 17｜'+str(n)+' 個訓練點；細線為目標邊界');fig.tight_layout();finish(fig,'09-boundary-n'+str(n)+'.png')
fig,axs=plt.subplots(2,2,figsize=(10,6.8))
for row,n in enumerate([128,2048]):
 for col,kind in enumerate(['shallow','deep']):
  ax=axs[row,col]
  for seed in [17,29,43]:
   q=by[f'diamond-{seed}-n{n}-'+kind];h0=q['history'];steps=[p['step']for p in h0];ax.plot(steps,[p['train_bce']for p in h0],color=BLUE,alpha=.55,label='train'if seed==17 else None);ax.plot(steps,[p['dev_bce']for p in h0],color=RED,alpha=.55,label='validation'if seed==17 else None)
  ax.set_title(kind+'｜n='+str(n));ax.set_xlabel('更新次數');ax.set_ylabel('BCE');ax.legend()
fig.tight_layout();finish(fig,'10-learning-curves.png')
# Mimic comparisons preserve all seeds and the direct baseline.
m['mimic_summary']=[]
fig,axs=plt.subplots(1,2,figsize=(11,4.2));labels=['原標籤淺網路','深網路老師','同 512 點模仿','多 2048 點模仿']
for seed,col in zip([17,29,43],[BLUE,RED,GREEN]):
 names=[f'diamond-{seed}-n512-shallow',f'diamond-{seed}-n512-deep',f'mimic-{seed}-same-inputs',f'mimic-{seed}-plus-unlabeled']
 vals=[by[name]['metrics']['test']['accuracy']*100 for name in names];axs[0].plot(range(4),vals,'o-',color=col,label='seed '+str(seed))
 mse=[by[names[i]]['metrics']['test']['teacher_logit_mse']for i in [2,3]];axs[1].plot([0,1],mse,'o-',color=col)
 m['mimic_summary'].append({'seed':seed,'test_accuracy_percent':vals,'student_teacher_mse':mse})
axs[0].set_xticks(range(4),labels,rotation=18);axs[0].set_ylabel('測試正確率（%）');axs[0].legend();axs[1].set_xticks([0,1],['同 512 點','加 2048 個無原標籤點']);axs[1].set_ylabel('學生與老師的測試 logit MSE');fig.tight_layout();finish(fig,'11-mimic-results.png')
fig,ax=plt.subplots(figsize=(7.6,4.2))
for kind,col in [('shallow',BLUE),('deep',RED)]:
 vals=[by[f'line-{seed}-n128-'+kind]['metrics']['test']['accuracy']*100 for seed in [17,29,43]];ax.plot([17,29,43],vals,'o-',color=col,label=kind)
ax.set_xticks([17,29,43]);ax.set_xlabel('seed');ax.set_ylabel('測試正確率（%）');ax.set_title('直線目標｜128 點、相同 609 參數');ax.legend();fig.tight_layout();finish(fig,'12-line-control.png')
# A constant offset changes logit regression, while softmax remains identical.
a=np.array([10.,20.,30.]);b=a-20;pa=softmax(a);pb=softmax(b)
m['logit_shift']={'teacher':a.tolist(),'shifted':b.tolist(),'probabilities':pa.tolist(),'shifted_probabilities':pb.tolist(),'max_probability_difference':float(np.max(np.abs(pa-pb))),'mean_squared_logit_difference':float(np.mean((a-b)**2)),'half_mse':float(.5*np.mean((a-b)**2))}
fig,axs=plt.subplots(1,2,figsize=(9.4,3.7));ii=np.arange(3);axs[0].bar(ii-.17,a,.34,color=BLUE,label='原 logits');axs[0].bar(ii+.17,b,.34,color=RED,label='全部減 20');axs[0].set_xticks(ii,['類別 0','類別 1','類別 2']);axs[0].legend();axs[0].set_ylabel('logit')
axs[1].bar(ii-.17,pa,.34,color=BLUE);axs[1].bar(ii+.17,pb,.34,color=RED);axs[1].set_xticks(ii,['類別 0','類別 1','類別 2']);axs[1].set_ylabel('softmax 機率');axs[1].set_title('機率相同，logit MSE=400');fig.tight_layout();finish(fig,'13-logit-offset.png')
# Shared state-to-Gaussian maps in a tiny SGMM.
state_v=np.array([[1.,0.],[.5,1.]]);M=np.array([[1.,.2],[-.5,.8]]);W=np.array([[.6,-.2],[-.4,.5]]);means=state_v@M.T;mix=np.stack([softmax(W@v0)for v0 in state_v]);sig=np.array([.3,.5]);domain=np.linspace(-2,2,501)
dens=np.stack([sum(q*np.exp(-.5*((domain-mu)/s)**2)/(s*np.sqrt(2*np.pi))for q,mu,s in zip(weights,mu0,sig))for weights,mu0 in zip(mix,means)])
m['sgmm']={'state_vectors':state_v.tolist(),'shared_M':M.tolist(),'shared_W':W.tolist(),'standard_deviations':sig.tolist(),'means':means.tolist(),'mixture_weights':mix.tolist()}
np.savez_compressed(OUT/'mechanism-arrays.npz',tent_x=xx,sgmm_x=domain,sgmm_density=dens)
fig,ax=plt.subplots(figsize=(7.5,4));ax.plot(domain,dens[0],color=BLUE,label='state A：v=(1,0)');ax.plot(domain,dens[1],color=RED,label='state B：v=(0.5,1)');ax.set_xlabel('一維聲學特徵 x');ax.set_ylabel('p(x | state)');ax.set_title('共用 M、W、Σ，狀態向量改變平均與混合權重');ax.legend();fig.tight_layout();finish(fig,'14-shared-sgmm.png')
# Representations from the actual classifier run.
rp=OUT/'representation';rr=read(rp/'results.json');pp=np.load(rp/'pca.npz');dd=np.load(rp/'inputs.npz');qy=dd['query_y'];names=['input','hidden1','hidden2','hidden3']
fig,axs=plt.subplots(2,2,figsize=(9,7.6));cmap=plt.get_cmap('tab10')
for ax,name,q in zip(axs.ravel(),names,rr['representations']):
 zz=pp[name+'_query_xy'];ax.scatter(zz[:,0],zz[:,1],c=qy,cmap=cmap,vmin=-.5,vmax=9.5,s=10,alpha=.7);ax.set_title(name+'｜'+str(q['dimensions'])+' 維 → 2 維');ax.set_xlabel('PC1');ax.set_ylabel('PC2')
for label in range(10):axs[1,1].scatter([],[],color=cmap(label),label=str(label))
axs[1,1].legend(ncol=5,fontsize=9,loc='upper center',bbox_to_anchor=(.5,-.17),frameon=False)
fig.suptitle('同一組 500 張測試圖；各層 PCA 用訓練參照資料擬合');fig.tight_layout();finish(fig,'15-mnist-layer-projections.png')
fig,ax=plt.subplots(figsize=(8.5,4.3));ix=np.arange(4);initial=[q['initial_knn_accuracy']*100 for q in rr['representations']];trained=[q['knn_accuracy']*100 for q in rr['representations']]
ax.bar(ix-.18,initial,.36,color=GRAY,label='初始化');ax.bar(ix+.18,trained,.36,color=BLUE,label='訓練後')
for i,val in enumerate(trained):ax.text(i+.18,val+.9,format(val,'.1f'),ha='center',fontsize=10)
ax.set_xticks(ix,['原始 784 維','第 1 層 64 維','第 2 層 32 維','第 3 層 16 維']);ax.set_ylim(0,103);ax.set_ylabel('5-NN 正確率（%）');ax.set_title('在每層原維度找鄰居｜同 2000 參照、同 500 測試');ax.legend(loc='upper center',bbox_to_anchor=(.5,-.12),ncol=2);fig.tight_layout();finish(fig,'16-mnist-knn.png')
fig,axs=plt.subplots(1,2,figsize=(9.7,3.7));hist=rr['history']
for key,col in [('train',BLUE),('validation',RED)]:
 axs[0].plot([q['step']for q in hist],[q[key]['cross_entropy']for q in hist],color=col,label=key)
 axs[1].plot([q['step']for q in hist],[100*q[key]['accuracy']for q in hist],color=col,label=key)
axs[0].set_ylabel('cross-entropy');axs[1].set_ylabel('正確率（%）')
for ax in axs:ax.set_xlabel('更新次數');ax.legend()
fig.tight_layout();finish(fig,'17-mnist-training.png')
save(OUT/'mechanisms.json',m);save(ROOT/'sources/notes/20261114-eighteenth-why-deep2016-computed-assets.json',records)
print(json.dumps({'figures':len(records),'mechanisms':m,'representation':rr['representations']},ensure_ascii=False),flush=True)
