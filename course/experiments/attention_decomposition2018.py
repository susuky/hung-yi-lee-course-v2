from pathlib import Path
import json,sys
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'experiments'))
import attention_memory2018 as mm
import attention2018_figures as figs
torch.set_num_threads(1)
anpath=ROOT/'experiments/output/attention-analysis-2018/analysis.json'
a=json.loads(anpath.read_text(encoding='utf-8'));out=[]
for c in a['memory']['cases']:
 task=c['task'];root=ROOT/f'experiments/output/attention-memory-2018/task{task}'
 meta=json.loads((root/'data.json').read_text(encoding='utf-8'))
 r=json.loads((root/'three-hop-seed29.json').read_text(encoding='utf-8'))
 n=np.load(root/'three-hop-seed29.npz');data=np.load(root/'inputs.npz')
 net=mm.MemoryNetwork(len(meta['vocab']),len(meta['answers']),3,True).double()
 k=0
 with torch.no_grad():
  for p in net.parameters():
   size=p.numel();p.copy_(torch.tensor(n['selected_parameters'][k:k+size]).reshape(p.shape));k+=size
  ix=c['test_index'];z,d=net(torch.tensor(data['test_story'][ix:ix+1]),torch.tensor(data['test_question'][ix:ix+1]),True)
 H=net.H.weight.detach().numpy();W=net.Wout.weight.detach().numpy()
 q=d['states'][0,0].numpy();o=d['read'][0].numpy()
 terms=np.stack([W@np.linalg.matrix_power(H,3)@q,W@np.linalg.matrix_power(H,2)@o[0],W@H@o[1],W@o[2]])
 target=int(data['test_y'][ix]);pred=int(z[0].argmax())
 rival=pred if pred!=target else int(np.argsort(z[0].numpy())[-2])
 row=dict(task=task,index=ix,answers=meta['answers'],target=target,prediction=pred,rival=rival,terms=terms.tolist(),term_names=['原問題經H三次','第1讀經H兩次','第2讀經H一次','第3讀'],logits=z[0].tolist(),sum_max_error=float(np.max(np.abs(terms.sum(0)-z[0].numpy()))),saved_float32_max_difference=float(np.max(np.abs(z[0].numpy()-n['test_logits'][ix]))),target_minus_rival_by_term=(terms[:,target]-terms[:,rival]).tolist(),target_minus_rival=float(z[0,target]-z[0,rival]))
 out.append(row)
fig,axes=figs.plt.subplots(2,2,figsize=(11,7))
for ax,d in zip(axes.flat,out):
 v=np.array(d['target_minus_rival_by_term']);ax.bar(range(4),v,color=[figs.COL[0] if x>=0 else figs.COL[1] for x in v]);ax.axhline(0,color='#526171',lw=.8)
 ax.set_xticks(range(4),['原問題','第1讀','第2讀','第3讀']);ax.set_ylabel('目標 − 對照答案的 logit')
 ax.set_title(f'Task{d["task"]}：{d["answers"][d["target"]]} − {d["answers"][d["rival"]]}\n合計 {d["target_minus_rival"]:.4f}')
figs.save(fig,'memory-logit-decomposition','四個案例的答案logit差，拆成原問題與三次讀取貢獻','把u3=H³u0＋H²o1＋Ho2＋o3代回線性答案層W。每柱是目標答案減對照答案的分數差，四柱相加得到最後差值；失敗例的對照就是模型預測類別。這是固定一次forward的代數拆解。')
a=json.loads(anpath.read_text(encoding='utf-8'));a['decomposition']=out;anpath.write_text(json.dumps(a,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(out,ensure_ascii=False),flush=True)
