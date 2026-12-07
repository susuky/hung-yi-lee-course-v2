"""Figures are generated from saved experiment measurements and exact arithmetic."""
from pathlib import Path
import json,collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
AVAILABLE_FONTS={f.name for f in font_manager.fontManager.ttflist}
PLOT_FONT=next((n for n in ['Microsoft JhengHei','Noto Sans CJK TC','DejaVu Sans'] if n in AVAILABLE_FONTS),'DejaVu Sans')
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'figures';OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':PLOT_FONT,'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,'figure.dpi':140})
def read(name):return json.loads((ROOT/name).read_text(encoding='utf-8'))
data=read('data/data.json');m=read('outputs/mechanics.json');r=read('outputs/results.json');a=read('outputs/input-controls.json')
fig,axs=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
for ax,side,title in zip(axs,['input_tokens','reply_tokens'],['輸入句長','回答句長']):
 for name,color in [('train','#2676b5'),('test','#d65c38')]:
  counts=collections.Counter(len(p[side]) for p in data['splits'][name])
  ax.plot(list(range(2,13)),[counts[i]/len(data['splits'][name]) for i in range(2,13)],'o-',label=name,c=color)
 ax.set(xlabel='token 數（含標點、不含 EOS）',ylabel='該 split 中的比例',title=title,xticks=range(2,13));ax.grid(alpha=.2)
axs[0].legend();fig.savefig(OUT/'01-lengths.png');plt.close(fig)
b=m['policy_gradient']['baselines']
fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
labels=['0','0.4','0.43','0.47645']
axs[0].bar(labels,[x['trace_variance'] for x in b],color=['#b2bcc5','#2676b5','#279b73','#6f5ca7'])
axs[0].set(title='換 baseline，估計的起伏改變',xlabel='baseline',ylabel='梯度變異數總和')
for i,x in enumerate(b):axs[0].text(i,x['trace_variance']+.004,f"{x['trace_variance']:.5f}",ha='center')
for i in range(3):axs[1].plot(labels,[x['expected_gradient'][i] for x in b],'o-',label=f'action {i+1}')
axs[1].set(title='平均梯度保持同一個方向',xlabel='baseline',ylabel='期望 logit 梯度');axs[1].legend();axs[1].axhline(0,c='#888',lw=.7)
fig.savefig(OUT/'02-baselines.png');plt.close(fig)
fig,ax=plt.subplots(figsize=(8,3.5),layout='constrained')
values=np.array(m['policy_gradient']['baselines'][1]['per_action_gradients'])
im=ax.imshow(values,cmap='RdBu',vmin=-.5,vmax=.5)
for i in range(3):
 for j in range(3):ax.text(j,i,f'{values[i,j]:+.2f}',ha='center',va='center',color='white' if abs(values[i,j])>.3 else '#172334')
ax.set(xticks=range(3),xticklabels=['logit 1','logit 2','logit 3'],yticks=range(3),yticklabels=['抽到 action 1，A=+0.6','抽到 action 2，A=0','抽到 action 3，A=-0.3'],title='baseline=0.4：抽到不同詞，單次梯度不同')
fig.colorbar(im,ax=ax,label='對 J 的上升方向');fig.savefig(OUT/'03-sampled-gradients.png');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
s=m['td_and_shaping'];axs[0].plot(range(5),s['prefix_scores'],'o-',c='#2676b5');axs[0].set(xticks=range(5),xlabel='已生成的 token 數',ylabel='前綴評分',title='先評每一段前綴')
axs[1].bar(range(1,5),s['shaped_rewards'],color=['#279b73','#d65c38','#279b73','#279b73']);axs[1].axhline(0,c='#777',lw=.7);axs[1].set(xticks=range(1,5),xlabel='這一步新增的 token',ylabel='相鄰評分差',title='每一步回饋，加總仍為 0.7')
fig.savefig(OUT/'04-reward-shaping.png');plt.close(fig)
h=r['history'];epochs=[x['epoch'] for x in h]
fig,axs=plt.subplots(2,2,figsize=(10,7),layout='constrained')
axs[0,0].plot(epochs,[x['train_batch_mean_xent'] for x in h],label='training batch 平均',c='#2676b5')
axs[0,0].plot(epochs,[x['token_nll'] for x in h],label='development token NLL',c='#d65c38');axs[0,0].set(title='訓練與 development loss');axs[0,0].legend(fontsize=9)
axs[0,1].plot(epochs,[x['mean_sentence_bleu2'] for x in h],c='#2676b5');axs[0,1].axvline(r['selection']['S2S']['epoch'],c='#d65c38',ls='--');axs[0,1].set(title='Development BLEU-2；第 4 輪被選中')
axs[1,0].plot(epochs,[x['unique_replies'] for x in h],c='#279b73');axs[1,0].set(title='128 句輸入得到幾種不同回答',ylabel='不同回答數')
axs[1,1].plot(epochs,[x['mean_length'] for x in h],c='#6f5ca7');axs[1,1].set(title='生成回覆平均 token 數',ylabel='token 數')
for ax in axs.flat:ax.set_xlabel('epoch');ax.grid(alpha=.2)
fig.savefig(OUT/'05-supervised-training.png');plt.close(fig)
h=r['rl_history'];steps=[x['step'] for x in h]
fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
axs[0].plot(steps,[x['mean_sentence_bleu2'] for x in h],'o-',c='#2676b5');axs[0].axhline(r['S2S']['dev']['metrics']['mean_sentence_bleu2'],c='#777',ls='--',label='S2S 起點');axs[0].axvline(r['selection']['RL']['step'],c='#d65c38',ls=':');axs[0].set(title='RL 的 development BLEU-2',xlabel='RL 更新次數');axs[0].legend()
axs[1].plot(steps,[dict(x['top_replies']).get("i don't know.",0) for x in h],'o-',c='#d65c38');axs[1].set(title='Development 中固定回答的次數',xlabel='RL 更新次數',ylabel="i don't know. / 128")
for ax in axs:ax.grid(alpha=.2)
fig.savefig(OUT/'06-rl-training.png');plt.close(fig)
labels=["i don't know.",'<unk>.','<unk>!','what?'];x=np.arange(len(labels))
fig,ax=plt.subplots(figsize=(8,3.8),layout='constrained')
for offset,mode,color in [(-.18,'S2S','#2676b5'),(.18,'RL','#d65c38')]:
 counts=dict(r[mode]['test']['metrics']['top_replies']);vals=[counts.get(k,0) for k in labels]
 ax.bar(x+offset,vals,.36,label=mode,color=color)
 for xx,v in zip(x+offset,vals):ax.text(xx,v+1,str(v),ha='center',fontsize=10)
ax.set(xticks=x,xticklabels=labels,ylabel='128 句測試輸入中的次數',title='分數微升，固定回答也更集中');ax.legend();fig.savefig(OUT/'07-response-frequency.png');plt.close(fig)
modes=['s2s','rl','s2s-last'];names=['S2S 第4輪','RL 第275步','S2S 第30輪'];x=np.arange(3)
fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
axs[0].bar(x-.18,[a['models'][k]['original']['metrics']['mean_sentence_bleu2'] for k in modes],.36,label='正確輸入',color='#2676b5')
axs[0].bar(x+.18,[a['models'][k]['shuffled']['metrics']['mean_sentence_bleu2'] for k in modes],.36,label='替換輸入',color='#d65c38')
axs[0].axhline(a['constant_replies'][0]['test_mean_sentence_bleu2'],ls='--',color='#279b73',label='固定 i don’t know.');axs[0].set(xticks=x,xticklabels=names,title='輸入替換後的句級 BLEU-2',ylim=(0,.25));axs[0].legend(fontsize=8)
v=[a['models'][k]['identical_reply_count'] for k in modes];axs[1].bar(names,v,color=['#2676b5','#d65c38','#6f5ca7'])
for i,y in enumerate(v):axs[1].text(i,y+1,str(y),ha='center')
axs[1].set(title='換了輸入，回答仍相同的筆數',ylabel='筆數 / 128',ylim=(0,128))
fig.savefig(OUT/'08-input-controls.png');plt.close(fig)
attention=ROOT/'outputs/attention.json'
if attention.exists():
 at=read('outputs/attention.json');fig,axs=plt.subplots(1,3,figsize=(13,4.8),layout='constrained')
 for ax,mode,title in zip(axs,['s2s','rl','s2s-last'],['S2S 第4輪','RL 第275步','S2S 第30輪']):
  z=at['models'][mode];ar=np.array(z['attention']);im=ax.imshow(ar,cmap='Blues',vmin=0,vmax=1,aspect='auto')
  ax.set(xticks=range(len(z['source_tokens'])),xticklabels=z['source_tokens'],yticks=range(len(z['output_tokens'])),yticklabels=z['output_tokens'],title=title,xlabel='輸入 token',ylabel='生成 token')
  plt.setp(ax.get_xticklabels(),rotation=45,ha='right')
 fig.colorbar(im,ax=axs.tolist(),label='attention weight',shrink=.8)
 fig.suptitle('同一個問題：Is he on his own?');fig.savefig(OUT/'09-attention.png');plt.close(fig)
print(json.dumps({'figures':[p.name for p in OUT.iterdir() if p.suffix=='.png']}))
