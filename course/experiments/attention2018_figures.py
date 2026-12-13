"""Figures and deterministic diagnostics for Attention 2018; saved experiments only."""
from pathlib import Path
import argparse,json,textwrap
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'assets/diagrams/attention2018'
AN=ROOT/'experiments/output/attention-analysis-2018'
BASE='20261115-twentysecond-attention2018'
font_manager.fontManager.addfont('C:/Windows/Fonts/msjh.ttc')
plt.rcParams.update({'font.family':[font_manager.FontProperties(fname='C:/Windows/Fonts/msjh.ttc').get_name(),'DejaVu Sans'],
 'font.size':12,'axes.titlesize':15,'axes.labelsize':12,'figure.facecolor':'#f7f8fa',
 'axes.facecolor':'#ffffff','axes.spines.top':False,'axes.spines.right':False,
 'axes.unicode_minus':False,'savefig.facecolor':'#f7f8fa'})
COL=['#2463a5','#d05e36','#419278']; SEEDS=[11,29,47]
def read(p): return json.loads((ROOT/p).read_text(encoding='utf-8'))
def merge_analysis(k,obj):
 AN.mkdir(parents=True,exist_ok=True);p=AN/'analysis.json'
 d=json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}
 d[k]=obj;p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def save(fig,name,alt,caption):
 OUT.mkdir(parents=True,exist_ok=True);fig.tight_layout(pad=1.5)
 png=OUT/(name+'.png');fig.savefig(png,dpi=140);plt.close(fig)
 im=Image.open(png).convert('RGB');path=OUT/(name+'.webp');im.save(path,'WEBP',quality=92)
 mp=ROOT/'sources/notes'/f'{BASE}-computed-assets.json'
 a=json.loads(mp.read_text(encoding='utf-8')) if mp.exists() else []
 item=dict(path=path.relative_to(ROOT).as_posix(),png=png.relative_to(ROOT).as_posix(),width=im.width,height=im.height,alt=alt,caption=caption,kind='computed',script='experiments/attention2018_figures.py')
 a=[x for x in a if x['path']!=item['path']]+[item]
 mp.write_text(json.dumps(a,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(name,im.size,flush=True)
def heat(ax,a,xt,yt,title='',fmt='.2f',cmap='Blues',vmin=None,vmax=None):
 a=np.asarray(a);im=ax.imshow(a,aspect='auto',cmap=cmap,vmin=vmin,vmax=vmax)
 ax.set_xticks(range(len(xt)),xt);ax.set_yticks(range(len(yt)),yt);ax.set_title(title)
 for (i,j),v in np.ndenumerate(a):
  if np.isfinite(v):
   rgb=np.array(im.cmap(im.norm(v))[:3]);linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
   luminance=float(linear@np.array([.2126,.7152,.0722]));color='white' if luminance<.179 else '#182333'
   ax.text(j,i,format(v,fmt),ha='center',va='center',fontsize=11,color=color)
 return im
def mechanisms():
 m=read('experiments/output/attention-mechanisms-2018/mechanisms.json')
 d=m['memory'];x=np.arange(3)
 fig,ax=plt.subplots(1,2,figsize=(10,4.2))
 for a,key,title in zip(ax,['weights','hop2_weights'],['第 1 次讀取：q = (1, 0)','第 2 次讀取：q + o，新的 keys']):
  a.bar(x,d[key],color=COL[0]);a.set_xticks(x,['記憶 1','記憶 2','記憶 3']);a.set_ylim(0,1);a.set_ylabel('注意力權重');a.set_title(title)
  for i,v in enumerate(d[key]):a.text(i,v+.025,f'{v:.4f}',ha='center')
 save(fig,'memory-two-hop','兩次讀取的權重從0.5714、0.2857、0.1429變為0.3186、0.5642、0.1172','固定三筆 keys／values 的算例。第一讀較重視記憶1；加入讀取結果並讓下一層 key 使用上一層 value 後，第二讀較重視記憶2。')
 fig,ax=plt.subplots(1,2,figsize=(10,4.2))
 ax[0].bar(x,d['score_gradient'],color=[COL[0] if v>=0 else COL[1] for v in d['score_gradient']]);ax[0].axhline(0,color='#68727d',lw=.8)
 ax[0].set_xticks(x,['s1','s2','s3']);ax[0].set_title('對分數的梯度');ax[0].set_ylabel('dL / ds')
 for i,v in enumerate(d['score_gradient']):ax[0].text(i,v+(.025 if v>0 else -.06),f'{v:.5f}',ha='center')
 ax[1].bar(x-.18,d['weights'],.36,label='原 key',color=COL[0]);ax[1].bar(x+.18,d['dot_scaled_weights'],.36,label='key1 乘 10',color=COL[1]);ax[1].set_xticks(x,['記憶1','記憶2','記憶3']);ax[1].set_ylim(0,1.1);ax[1].set_title('內積會讀到向量長度');ax[1].legend()
 save(fig,'memory-gradient','注意力分數的梯度有正有負；第一個key放大十倍後內積softmax權重接近1','取讀取向量的上游梯度 (1, −0.5)。三個分數梯度約為 0.77551、−0.75510、−0.02041，總和為0；右圖只放大第一個 key，cosine 值保持不變，內積權重則改變。')
 fig,ax=plt.subplots(1,2,figsize=(10.2,4.2))
 heat(ax[0],d['pe_J3_d4'],['維度1','維度2','維度3','維度4'],['詞位1','詞位2','詞位3'],'PE：J=3，d=4')
 ax[1].bar(x-.18,d['padding_unmasked'],.36,label='未遮罩',color=COL[1]);ax[1].bar(x+.18,d['padding_masked'],.36,label='遮罩 padding',color=COL[0]);ax[1].set_xticks(x,['真實句1','真實句2','空槽']);ax[1].set_ylim(0,1);ax[1].set_title('空槽分數 0 也會搶走權重');ax[1].legend()
 save(fig,'position-and-padding','位置編碼矩陣及padding遮罩前後權重；未遮罩空槽取得0.6652','左圖逐格代入 MemN2N 的位置編碼。右圖真實句分數為 −2、−1，空槽為0；遮罩前空槽拿走66.52%的權重，遮罩後兩句分得26.89%與73.11%。')
 d=m['reasonet'];fig,ax=plt.subplots(1,2,figsize=(10,4.4))
 for a,gates,stops,title in [(ax[0],d['gates']+[1.],d['stop_probability'],'手算例：第3步強制停止'),(ax[1],d['paper_fig3_gate_probability'],d['paper_fig3_stop_probability'],'原論文 Figure 3 的前三步')]:
  a.bar(x-.18,gates,.36,label='到達該步後的停止率',color=COL[1]);a.bar(x+.18,stops,.36,label='從起點算的停止機率',color=COL[0]);a.set_xticks(x,['第1步','第2步','第3步']);a.set_ylim(0,1.1);a.set_title(title);a.legend(fontsize=9)
 save(fig,'reasonet-stopping','ReasoNet條件停止率與整段流程停止機率並列','到第k步才問一次停止門，整段機率還要乘上前面各步的存活率。手算例停止機率為0.20、0.48、0.32，預期停止步號2.12；原論文前三步尚有剩餘存活機率，圖中的三柱不要求相加為1。')
 d=m['bidaf'];fig,ax=plt.subplots(1,3,figsize=(11,4.2),gridspec_kw={'width_ratios':[1,1,1.1]})
 heat(ax[0],d['scores'],['問題1','問題2'],['文章1','文章2','文章3'],'相似度 S')
 heat(ax[1],d['c2q_weights'],['問題1','問題2'],['文章1','文章2','文章3'],'每列 softmax：C2Q')
 ax[2].barh(range(3),d['q2c_weights'],color=COL[0]);ax[2].set_yticks(range(3),['文章1','文章2','文章3']);ax[2].invert_yaxis();ax[2].set_xlim(0,1);ax[2].set_title('列最大值 → softmax：Q2C')
 for i,v in enumerate(d['q2c_weights']):ax[2].text(v+.02,i,f'{v:.4f}',va='center')
 save(fig,'bidaf-two-directions','BiDAF的文章對問題逐列softmax與問題對文章max再softmax','C2Q替每個文章位置讀出自己的問題向量；Q2C先找每個文章位置與問題詞的最高分，再在文章位置間正規化，得到0.2447、0.6652、0.0900。')
 fig,ax=plt.subplots(1,2,figsize=(9,4.3));joint=np.asarray(d['joint']);valid=np.asarray(d['valid'])
 heat(ax[0],joint,['end 0','end 1','end 2'],['start 0','start 1','start 2'],'所有起終點乘積')
 masked=joint.copy();masked[~valid]=np.nan
 heat(ax[1],masked,['end 0','end 1','end 2'],['start 0','start 1','start 2'],'保留 start ≤ end')
 for i,j in zip(*np.where(~valid)):ax[1].text(j,i,'×',ha='center',va='center',fontsize=22,color=COL[1])
 save(fig,'pointer-span','起點終點機率乘積矩陣；排除起點晚於終點後選0到0','分開取 argmax 得到起點2、終點0；加上順序條件後，最高有效乘積為0.12，選位置0到0。索引在此由0起算。')
 d=m['spatial'];fig,ax=plt.subplots(1,3,figsize=(11,4))
 heat(ax[0],d['word_patch_scores'],['區塊1','區塊2','區塊3'],['問題詞1','問題詞2'],'逐詞與區塊配對')
 for a,key,title in zip(ax[1:],['hop1_weights','hop2_weights'],['第1讀：各區塊取詞最大值','第2讀：更新後的整題向量']):
  a.bar(x,d[key],color=COL[0]);a.set_xticks(x,['區塊1','區塊2','區塊3']);a.set_ylim(0,1);a.set_title(title,fontsize=12)
  for i,v in enumerate(d[key]):a.text(i,v+.03,f'{v:.3f}',ha='center')
 save(fig,'spatial-two-hop','固定向量例的兩次空間注意力權重；最大權重由區塊3轉往區塊2','這張圖直接計算固定向量：先按每個區塊的最高詞分數讀 evidence，再更新問題狀態進行第二讀。圖上的數字不來自貓照片的模型推論。')
 d=m['ntm'];fig,ax=plt.subplots(1,1,figsize=(10.8,4.4))
 vals=np.stack([d[k] for k in ['prior_weights','content_weights','interpolated_weights','shifted_weights','final_weights']])
 for i in range(3):ax.plot(range(5),vals[:,i],'-o',label=f'位置{i+1}',color=COL[i],lw=2)
 ax.set_xticks(range(5),['前次權重','內容匹配','g = 0.25 混合','循環位移','γ = 2 銳化']);ax.set_ylim(0,1);ax.set_ylabel('寫入權重');ax.set_title('NTM：沿著每一道尋址操作往下算');ax.legend(ncol=3)
 save(fig,'ntm-addressing','NTM三個位置經過內容匹配混合位移與銳化的權重曲線','內容匹配最偏向位置1；g=0.25保留大量前次位置2的權重，最後銳化後位置2取得0.7312。這裡同時使用內容與位置尋址。')
 fig,ax=plt.subplots(1,3,figsize=(10,4))
 for a,k,title in zip(ax,['memory','fixed_erased','fixed_updated'],['原記憶 M','先擦除','再寫入']):
  heat(a,d[k],['維度1','維度2'],['位置1','位置2','位置3'],title,cmap='coolwarm',vmin=-.5,vmax=1.5)
 save(fig,'ntm-write','三列二維記憶經擦除和寫入後的完整數字','固定寫入權重 (0.6,0.3,0.1)、erase=(0.5,0.25)、add=(1,−0.5)。位置1由(1,0)變成(1.3,−0.3)；add可以是負數，erase控制留下多少舊值。')
 d=m['stack'];fig,ax=plt.subplots(1,4,figsize=(11,4))
 for a,k,title in zip(ax,['push_result','pop_result','nothing_result','mixed_result'],['Push 候選\n權重 0.7','Pop 候選\n權重 0.2','No-op 候選\n權重 0.1','加權後的新 stack']):
  heat(a,np.asarray(d[k])[:,None],['值'],['top','下一格','再下一格','底部'],title,cmap='coolwarm',vmin=-1,vmax=1)
 save(fig,'stack-mixture','同一份舊stack分別push pop不動，再把三個結果加權相加','先以同一份舊狀態計算三種候選，再按0.7、0.2、0.1混合，得到(0.56,0.39,−0.09,−1)。連續值讓梯度能回傳到動作權重。')
 merge_analysis('mechanisms',dict(gradient_errors={k:m[k]['gradient_max_error'] for k in ['memory','ntm','reasonet','stack']}))
def stack():
 root=ROOT/'experiments/output/attention-stack-2018'
 runs=[json.loads(p.read_text()) for p in sorted(root.glob('*-seed*.json'))]+[json.loads(p.read_text()) for p in sorted((root/'width58').glob('*-seed*.json'))]
 groups=[('RNN 48',lambda r:r['kind']=='rnn' and r['protocol']['hidden']==48),('Stack RNN 48',lambda r:r['kind']=='stack'),('RNN 58',lambda r:r['kind']=='rnn' and r['protocol']['hidden']==58)]
 lengths=[2,4,8,12,16,24,32];fig,ax=plt.subplots(1,2,figsize=(11,4.6))
 for gi,(name,pred) in enumerate(groups):
  for r in filter(pred,runs):
   for a,metric in zip(ax,['bit_accuracy','sequence_accuracy']):
    y=[r['selected_test']['lengths'][str(l)][metric]*100 for l in lengths]
    a.plot(lengths,y,marker={11:'o',29:'s',47:'^'}[r['seed']],linestyle={11:'-',29:'--',47:':'}[r['seed']],color=COL[gi],alpha=.8,lw=1.5,label=f'{name}／{r["seed"]}')
 for a,title in zip(ax,['每一位答對的比例','整串完全答對的比例']):
  a.axvspan(2,8,color='#dce6ed',alpha=.5);a.set_xticks(lengths);a.set_ylim(-3,104);a.set_xlabel('測試字串長度');a.set_ylabel('%');a.set_title(title)
 ax[1].legend(fontsize=8,ncol=2)
 save(fig,'stack-all-seeds','三架構各三seed的逐位與整串正確率；訓練長度2到8以底色標示','全部9次訓練都保留。Stack seed29長度12仍全對，長度32逐位92.52%，整串只有4/256=1.56%；其餘兩個Stack seed在長度12就明顯下降。')
 fig,ax=plt.subplots(1,2,figsize=(10.5,4.4))
 for gi,(name,pred) in enumerate(groups):
  rr=list(filter(pred,runs));x=gi+np.array([-.12,0,.12])
  for a,metric in zip(ax,['bit_accuracy','sequence_accuracy']):
   y=[r['selected_test']['lengths']['8'][metric]*100 for r in rr]
   a.scatter(x,y,color=COL[gi],s=65);a.plot([gi-.22,gi+.22],[np.mean(y)]*2,color=COL[gi],lw=3)
 for a,title in zip(ax,['L=8：逐位正確率','L=8：整串正確率']):
  a.set_xticks(range(3),['RNN 48\n2,642 參數','Stack 48\n3,810 參數','RNN 58\n3,772 參數']);a.set_ylim(0,105);a.set_ylabel('%');a.set_title(title)
 save(fig,'stack-parameter-comparison','原始同hidden比較與參數接近的RNN58；每個點代表一seed','先做同hidden的RNN48與Stack48比較，再補三次RNN58作為參數接近的對照。RNN58在L=8的整串正確率仍介於10.16%到14.84%。橫線是三seed平均。')
 fig,ax=plt.subplots(1,1,figsize=(10,4.5))
 for gi,(name,pred) in enumerate(groups):
  for r in filter(pred,runs):ax.plot([x['step'] for x in r['history']],[x['mean_length_ce'] for x in r['history']],color=COL[gi],linestyle={11:'-',29:'--',47:':'}[r['seed']],alpha=.8,label=f'{name}／{r["seed"]}')
 ax.set_xlabel('更新次數');ax.set_ylabel('各長度等權的 dev CE');ax.set_title('每100步看一次固定 dev；按最低 CE 選模型');ax.legend(ncol=3,fontsize=8)
 save(fig,'stack-dev-curves','九組模型固定dev交叉熵曲線','dev包含長度2到8，每種長度64串；各長度的平均交叉熵等權平均。選模只使用這條曲線，測試較長字串留到選完以後。')
 inp=np.load(root/'inputs.npz');traceinfo=[]
 for seed,label in [(29,'good'),(11,'failed')]:
  z=np.load(root/f'stack-seed{seed}.npz');l=8;n=0
  acts=z[f'trace_L{l}_action'][n];tops=z[f'trace_L{l}_old_top'][n,:,:,0];push=z[f'trace_L{l}_push'][n]
  pred=z[f'trace_L{l}_logits'][n,l:].argmax(-1);target=inp[f'test_L{l}_target'][n]
  fig,ax=plt.subplots(4,2,figsize=(11,9),sharex=True)
  for s in range(4):
   for k,aname in enumerate(['Push','Pop','No-op']):ax[s,0].plot(range(2*l),acts[:,s,k],color=COL[k],label=aname)
   ax[s,0].set_ylabel(f'Stack {s+1}');ax[s,0].set_ylim(-.03,1.05)
   ax[s,1].plot(tops[:,s],label='讀入的舊 top',color=COL[0]);ax[s,1].plot(push[:,s],label='預備 push 的值',color=COL[1],ls='--');ax[s,1].set_ylim(-1.08,1.08)
   for a in ax[s]:a.axvline(l-.5,color='#30343b',ls=':',lw=1)
  ax[0,0].legend(ncol=3,fontsize=8);ax[0,1].legend(fontsize=8);ax[0,0].set_title(f'seed {seed}：四個 stack 的動作');ax[0,1].set_title('讀取舊 top 與準備寫入的值')
  ax[-1,0].set_xlabel('時間步：0–7輸入位元，8起輸出');ax[-1,1].set_xlabel('同一個L=8測試樣本，index=0')
  save(fig,'stack-trace-'+label,f'seed{seed}第一個L8測試樣本的四stack動作、讀取top與push值',f'固定取測試index0，輸入{"".join(map(str,inp[f"test_L{l}_input"][n,:l]))}；目標{"".join(map(str,target))}，預測{"".join(map(str,pred))}。虛線左邊讀入位元，右邊回答；四個stack的功能由訓練形成。')
  traceinfo.append(dict(seed=seed,length=l,index=n,input=inp[f'test_L{l}_input'][n,:l].tolist(),target=target.tolist(),prediction=pred.tolist(),correct_bits=int((pred==target).sum())))
 z=np.load(root/'stack-seed29.npz');l=32;pred=z[f'test_L{l}_logits'].argmax(-1);target=inp[f'test_L{l}_target'];err=pred!=target
 fig,ax=plt.subplots(2,1,figsize=(11,6),gridspec_kw={'height_ratios':[1,1.2]})
 ax[0].bar(np.arange(1,l+1),err.mean(0)*100,color=COL[1]);ax[0].set_ylabel('該輸出位置答錯率 %');ax[0].set_title('seed29：每串32位元，錯誤散落在哪裡？')
 ax[1].imshow(err[:32],aspect='auto',cmap='Reds',vmin=0,vmax=1);ax[1].set_yticks([0,15,31],['樣本0','樣本15','樣本31']);ax[1].set_xticks([0,7,15,23,31],[1,8,16,24,32]);ax[1].set_xlabel('輸出位置；下圖固定顯示前32個測試樣本')
 save(fig,'stack-long-errors','Stack seed29長度32的逐輸出位置錯誤率與前32樣本錯誤格','上圖統計全部256串，下圖按原順序列前32串。逐位總共答對7,579/8,192，整串完全正確只有4串；兩個指標回答不同的使用需求。')
 fig,ax=plt.subplots(2,2,figsize=(11,7),sharex=True,sharey=True)
 for s,a in enumerate(ax.flat):
  im=a.imshow(z[f'trace_L{l}_memory'][0,:,s,:40].T,origin='upper',aspect='auto',vmin=-1,vmax=1,cmap='coolwarm');a.axvline(l-.5,color='black',ls=':',lw=1);a.set_title(f'Stack {s+1}：寫入後的內容');a.set_xlabel('時間步');a.set_ylabel('深度，0在頂端')
 fig.colorbar(im,ax=ax.ravel().tolist(),shrink=.7,label='記憶值',pad=.02);fig.subplots_adjust(right=.85)
 # Use a separate save without constrained colourbar overlap.
 fig.delaxes(fig.axes[-1])
 save(fig,'stack-long-memory','Stack seed29第一個長度32樣本的四份記憶，顯示深度0到39','固定測試index0，顏色範圍−1到1。虛線標示讀入32個位元後開始回答；圖顯示每步完成軟push/pop混合之後的內容，與controller讀入的舊記憶相差一個階段。')
 metrics=[dict(kind=r['kind'],hidden=r['protocol']['hidden'],seed=r['seed'],parameters=r['parameter_count'],selected_step=r['selected_step'],test=r['selected_test']) for r in runs]
 merge_analysis('stack',dict(runs=metrics,total_updates=sum(r['steps'] for r in runs),traces=traceinfo,length32_seed29=dict(error_by_position=err.mean(0).tolist(),correct_bits=int((~err).sum()),bits=err.size,correct_sequences=int((~err).all(1).sum()),sequences=len(err))))
def memory():
 root=ROOT/'experiments/output/attention-memory-2018'
 result=read('experiments/output/attention-memory-2018/results.json')
 runs=result['runs']
 if len(runs)!=36:raise RuntimeError(f'Need all36 fixed runs, found {len(runs)}')
 configs=['one-hop','three-hop','three-hop-no-time'];names=['1讀＋時間','3讀＋時間','3讀無時間'];tasks=[1,2,3,16]
 fig,ax=plt.subplots(2,2,figsize=(11,8))
 summaries=[]
 for a,task in zip(ax.flat,tasks):
  for k,c in enumerate(configs):
   rr=sorted([r for r in runs if r['task']==task and r['config']==c],key=lambda r:r['seed'])
   y=np.array([r['test']['accuracy']*100 for r in rr]);a.scatter(k+np.array([-.12,0,.12]),y,color=COL[k],s=60);a.plot([k-.22,k+.22],[y.mean()]*2,color=COL[k],lw=3)
   summaries.append(dict(task=task,config=c,test_percent=y.tolist(),mean_percent=float(y.mean()),selected_epochs=[r['selected_epoch'] for r in rr]))
  a.set_xticks(range(3),names);a.set_ylim(0,105);a.set_title({1:'Task1：單一線索',2:'Task2：兩個線索',3:'Task3：三個線索',16:'Task16：歸納'}[task]);a.set_ylabel('官方 test 正確率 %')
 save(fig,'memory-all-seeds','四個bAbI任務各三架構三seed的全部36組測試結果','每點是一個seed，橫線為三seed平均。所有模型按固定dev最低CE選出；時間編碼對Task1幫助明顯，多讀兩次在這組1k資料與訓練設定下沒有普遍帶來更高正確率。')
 r=next(r for r in runs if r['task']==2 and r['config']=='three-hop' and r['seed']==29)
 h=r['history'];fig,ax=plt.subplots(1,2,figsize=(11,4.6))
 for a,metric,title in zip(ax,['ce','accuracy'],['交叉熵：懲罰自信的錯誤','正確率：只看最大分數類別']):
  for split,color in [('train',COL[0]),('dev',COL[1])]:a.plot([x['epoch'] for x in h],[x[split][metric] for x in h],label=split,color=color)
  a.axvline(r['selected_epoch'],color='#586474',ls=':',label=f'選定 epoch {r["selected_epoch"]}');a.set_xlabel('epoch');a.set_title(title);a.legend()
 save(fig,'memory-training-selection','Task2三讀seed29的train dev交叉熵與正確率曲線','固定展示Task2／三讀＋時間／seed29。dev CE在epoch8最低；後期train更熟，dev CE升高。這張圖讓模型選擇依據與訓練進展一起被看見。')
 z=np.load(ROOT/r['arrays']);y=np.load(root/'task2/inputs.npz')['test_y'];cal=[]
 fig,ax=plt.subplots(1,2,figsize=(10.5,4.4))
 for idx,(key,title) in enumerate([('test_logits','dev選定 epoch8'),('final_test_logits','最後 epoch80')]):
  logits=z[key].astype(float);v=logits-logits.max(-1,keepdims=True);p=np.exp(v)/np.exp(v).sum(-1,keepdims=True);correct=p.argmax(-1)==y;confidence=p.max(-1);loss=-np.log(p[np.arange(len(y)),y])
  ax[idx].hist(confidence[correct],bins=np.linspace(0,1,21),alpha=.65,label='答對',color=COL[0]);ax[idx].hist(confidence[~correct],bins=np.linspace(0,1,21),alpha=.65,label='答錯',color=COL[1]);ax[idx].set_title(title+f'\nacc={correct.mean():.3f}，CE={loss.mean():.3f}');ax[idx].set_xlabel('預測類別的機率');ax[idx].set_ylabel('題數');ax[idx].legend()
  cal.append(dict(checkpoint=title,accuracy=float(correct.mean()),ce=float(loss.mean()),wrong_mean_confidence=float(confidence[~correct].mean()),correct_count=int(correct.sum())))
 save(fig,'memory-confidence','Task2 seed29選定與最後checkpoint的正確錯誤預測信心分布','epoch80的test正確率高於epoch8，同時錯誤答案更有把握、平均CE更大。主表仍使用事先訂好的dev CE選模，這裡完整並列兩個保存checkpoint的行為。')
 fig,ax=plt.subplots(2,2,figsize=(11,8))
 for a,task in zip(ax.flat,tasks):
  for k,c in enumerate(configs):
   rr=sorted([r for r in runs if r['task']==task and r['config']==c],key=lambda r:r['seed'])
   yy=[(r['shuffled_story_test']['accuracy']-r['test']['accuracy'])*100 for r in rr]
   a.scatter(k+np.array([-.12,0,.12]),yy,color=COL[k],s=60)
  a.axhline(0,color='#626b75',lw=.8);a.set_xticks(range(3),names);a.set_title(f'Task {task}');a.set_ylabel('打亂後 − 原本正確率（百分點）')
 save(fig,'memory-permutation','整句記憶位置打亂後的測試正確率差；不帶時間的模型接近0','每個樣本的50個記憶槽一起重排，包含padding；時間embedding仍留在原槽位。無時間模型的key/value一起換位置，加權和在數學上不變；帶時間模型則改變句子與相對時間的配對。')
 cases=[]
 for task,want in [(1,True),(2,False),(3,False),(16,False)]:
  rr=next(r for r in runs if r['task']==task and r['config']=='three-hop' and r['seed']==29)
  a=np.load(ROOT/rr['arrays']);inp=np.load(root/f'task{task}/inputs.npz');raw=json.loads((root/f'task{task}/raw-examples.json').read_text(encoding='utf-8'))['test'];meta=json.loads((root/f'task{task}/data.json').read_text(encoding='utf-8'))
  pred=a['test_logits'].argmax(-1);valid_count=inp['test_story'].any(-1).sum(-1)
  eligible=np.flatnonzero(((pred==inp['test_y'])==want)&(valid_count<=15))
  ix=int(eligible[0] if len(eligible) else np.flatnonzero((pred==inp['test_y'])==want)[0])
  facts=raw[ix]['facts'][-50:][::-1];n=len(facts);att=a['test_attention'][ix,:,:n].T;support=set(raw[ix]['support'])
  labels=[('★ ' if f['line'] in support else '')+f'{f["line"]}: {f["text"]}' for f in facts]
  fig,ax=plt.subplots(figsize=(11,max(4,n*.35+1.8)));im=ax.imshow(att,aspect='auto',cmap='Blues',vmin=0,vmax=max(.1,att.max()))
  ax.set_yticks(range(n),labels,fontsize=10);ax.set_xticks(range(3),['第1讀','第2讀','第3讀']);ax.set_title(f'Task{task} index{ix}：{raw[ix]["question"]}\n目標 {raw[ix]["answer"]}；預測 {meta["answers"][pred[ix]]}',fontsize=13)
  for (i,j),v in np.ndenumerate(att):ax.text(j,i,f'{v:.3f}',ha='center',va='center',fontsize=9,color='white' if v>att.max()/2 else '#1a2532')
  save(fig,f'memory-case-task{task}',f'Task{task}測試index{ix}的完整三次注意力，星號標官方線索',f'三讀＋時間、seed29。依固定規則取記憶不超過15句的第一個'+('答對' if want else '答錯')+f'樣本；index={ix}。由新到舊列句子，★是資料集提供的supporting facts，訓練loss沒有使用星號標註。')
  cases.append(dict(task=task,config='three-hop',seed=29,test_index=ix,criterion=f'first {"correct" if want else "incorrect"} test sample with <=15 stored facts',raw=raw[ix],predicted=meta['answers'][int(pred[ix])],attention=att.tolist(),memory_order='newest first',supports=support.__iter__().__class__.__name__ if False else sorted(support)))
 merge_analysis('memory',dict(runs=36,total_updates=result['total_updates'],task_config=summaries,cases=cases,confidence=cal,permutation_max_no_time=max(r['shuffled_logit_max_diff'] for r in runs if not r['temporal_encoding']),mean_support=[dict(task=r['task'],config=r['config'],seed=r['seed'],**r['attention']) for r in runs]))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--part',default='mechanisms,stack,memory');args=ap.parse_args()
 for p in args.part.split(','):globals()[p]()
