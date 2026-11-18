from pathlib import Path
import json,sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'experiments'))
import attention_stack2018 as st
import attention2018_figures as f
root=ROOT/'experiments/output/attention-stack-2018'
data=np.load(root/'inputs.npz');L=8
n11=np.load(root/'stack-seed11.npz')
target=data['test_L8_target']
bad=np.any(n11['test_L8_logits'].argmax(-1)!=target,axis=1)
idx=int(np.flatnonzero(bad)[0]);arr={};info=[]
for seed in [29,11]:
 n=np.load(root/f'stack-seed{seed}.npz');net=st.ReverseNet('stack');st.loadflat(net,n['selected_parameters'])
 with torch.no_grad():z,tr=net(torch.from_numpy(data['test_L8_input'][idx:idx+1]),True)
 z=z.numpy()[0];tr={k:v.numpy()[0] for k,v in tr.items()};pred=z[L:].argmax(-1)
 arr[f'seed{seed}_logits']=z
 arr.update({f'seed{seed}_{k}':v for k,v in tr.items()})
 actions=tr['action'];tops=tr['old_top'][:,:,0];push=tr['push']
 fig,ax=f.plt.subplots(4,2,figsize=(11,9),sharex=True)
 for s in range(4):
  for k,name in enumerate(['Push','Pop','No-op']):ax[s,0].plot(range(2*L),actions[:,s,k],label=name,color=f.COL[k])
  ax[s,0].set_ylabel(f'Stack {s+1}');ax[s,0].set_ylim(-.03,1.04)
  ax[s,1].plot(tops[:,s],label='讀入舊 top',color=f.COL[0]);ax[s,1].plot(push[:,s],label='準備 push 的值',color=f.COL[1],ls='--');ax[s,1].set_ylim(-1.08,1.08)
  for a in ax[s]:a.axvline(L-.5,color='#323945',ls=':',lw=1)
 ax[0,0].set_title(f'seed {seed}：四個 stack 的動作');ax[0,1].set_title('讀取與寫入的數值')
 ax[0,0].legend(ncol=3,fontsize=8);ax[0,1].legend(fontsize=8)
 ax[-1,0].set_xlabel('時間步，8起輸出反轉結果');ax[-1,1].set_xlabel(f'同一個 L8 test index{idx}')
 inp=data['test_L8_input'][idx,:L]
 cap=f'按固定規則選seed11第一個答錯的L8測試樣本，再用兩模型讀同一串。index{idx}，輸入'+''.join(map(str,inp))+'，目標'+''.join(map(str,target[idx]))+'，預測'+''.join(map(str,pred))+f'；答對{int((pred==target[idx]).sum())}/8位。'
 f.save(fig,f'stack-paired-seed{seed}',f'Stack seed{seed}對固定失敗樣本index{idx}的完整四stack動作與讀寫數值',cap)
 info.append(dict(seed=seed,index=idx,length=L,input=inp.tolist(),target=target[idx].tolist(),prediction=pred.tolist(),correct_bits=int((pred==target[idx]).sum()),mean_input_actions=actions[:L].mean(0).tolist(),mean_output_actions=actions[L:].mean(0).tolist(),criterion='first L8 test error of seed11; same input for seed29'))
out=ROOT/'experiments/output/attention-analysis-2018'
np.savez_compressed(out/'stack-paired-case.npz',input=data['test_L8_input'][idx],target=target[idx],**arr)
p=out/'analysis.json';a=json.loads(p.read_text(encoding='utf-8'));a['stack_paired_case']=info;p.write_text(json.dumps(a,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(info,ensure_ascii=False),flush=True)
