"""Build figures and an executed companion notebook from the completed HW4 run."""
import json,sys,shutil,subprocess
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpec
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads((ROOT/p).read_text(encoding='utf8'))
def make_figures():
    r=read('outputs/results.json');m=read('outputs/mechanics.json')
    out=ROOT/'figures';out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.labelcolor':'#213845','text.color':'#213845','axes.titleweight':'bold',
                         'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})
    def save(fig,name):
        fig.savefig(out/(name+'.png'),dpi=150,bbox_inches='tight')
        fig.savefig(out/(name+'.svg'),bbox_inches='tight');plt.close(fig)
    h=r['history'];e=[a['epoch'] for a in h]
    fig,ax=plt.subplots(3,1,figsize=(10,10),layout='constrained')
    ax[0].plot(e,[a['train_batch_mean_xent'] for a in h],label='Training batch-mean XENT',color='#087f8c')
    ax[0].plot(e,[a['token_nll'] for a in h],label='Development token NLL',color='#c46820')
    ax[0].set(ylabel='Negative log probability',title='Same training run, three different views');ax[0].legend()
    ax[1].plot(e,[a['mean_sentence_bleu2'] for a in h],color='#087f8c');ax[1].set(ylabel='Mean sentence BLEU-2')
    ax[2].plot(e,[a['unique_replies'] for a in h],label='Different replies',color='#087f8c')
    ax[2].plot(e,[a['largest_reply_count'] for a in h],label='Count of most common reply',color='#c46820')
    ax[2].set(ylabel='Out of 128 dev inputs',xlabel='S2S epoch',ylim=(0,132));ax[2].legend()
    for a in ax:a.axvline(r['selection']['S2S']['epoch'],color='#6c7780',linestyle='--',linewidth=1);a.grid(axis='y',alpha=.18)
    save(fig,'supervised-training')
    rh=[{'step':0,**r['S2S']['dev']['metrics']}]+r['rl_history'];steps=[a['step'] for a in rh]
    fig,ax=plt.subplots(3,1,figsize=(10,9),layout='constrained')
    for a,key,label in zip(ax,['mean_sentence_bleu2','distinct2','largest_reply_count'],['Mean sentence BLEU-2','Distinct bigram ratio','Most common reply / 128']):
        a.plot(steps,[row[key] for row in rh],marker='o',markersize=4,color='#087f8c')
        a.set(ylabel=label);a.axvline(r['selection']['RL']['step'],color='#c46820',linestyle='--');a.grid(axis='y',alpha=.18)
    ax[0].set_title('RL starts from S2S epoch 4; dashed line: selected step 275')
    ax[-1].set_xlabel('RL optimizer step');save(fig,'rl-training')
    stages=[('S2S selected',r['S2S']['test']['metrics']),('RL selected',r['RL']['test']['metrics']),
            ('S2S epoch 30',read('outputs/s2s-last-test.json')['metrics']),('RL step 300',read('outputs/rl-last-test.json')['metrics'])]
    fig,ax=plt.subplots(1,3,figsize=(13,5),layout='constrained')
    for a,key,title in zip(ax,['mean_sentence_bleu2','perplexity','unique_replies'],['Mean sentence BLEU-2','Token perplexity','Different replies / 128']):
        vals=[v[key] for _,v in stages];bars=a.barh(range(4),vals,color=['#087f8c','#c46820','#84b7bd','#d8aa7b'])
        a.set_yticks(range(4),[k for k,_ in stages] if a==ax[0] else ['']*4);a.invert_yaxis();a.set_title(title);a.set_xlim(0,max(vals)*1.23)
        for b,v in zip(bars,vals):a.text(v+max(vals)*.02,b.get_y()+b.get_height()/2,f'{v:.4f}' if key=='mean_sentence_bleu2' else f'{v:.2f}' if key=='perplexity' else str(v),va='center')
    fig.suptitle('Held-out movie test set: selected and final checkpoints');save(fig,'checkpoint-comparison')
    pg=m['policy_gradient'];bs=pg['baselines']
    fig,ax=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
    labels=['0','0.4','E[R]\n0.43','Optimal\n0.476452'];vals=[x['trace_variance'] for x in bs]
    bars=ax[0].bar(labels,vals,color=['#d8aa7b','#84b7bd','#087f8c','#c46820'])
    for b,v in zip(bars,vals):ax[0].text(b.get_x()+b.get_width()/2,v+.003,f'{v:.6f}',ha='center',fontsize=10)
    ax[0].set(ylabel='Sum of gradient-coordinate variances',ylim=(0,.24),title='Baseline changes estimator variance')
    ax[1].bar(['Answer A','Answer B','Answer C'],pg['exact_gradient'],color=['#087f8c','#c46820','#c46820'])
    ax[1].axhline(0,color='#213845',linewidth=.8);ax[1].set(ylabel='Expected reward gradient w.r.t. logits',title='All four constants keep this expectation')
    save(fig,'baseline-variance')
    td=m['td_and_shaping'];fig,ax=plt.subplots(2,1,figsize=(9,6.5),layout='constrained')
    ax[0].plot(range(5),td['prefix_scores'],'o-',color='#087f8c');ax[0].set(ylabel='Prefix score',title='Reward shaping: differences add back to the final score')
    ax[1].bar(range(1,5),td['shaped_rewards'],color=['#087f8c' if v>=0 else '#c46820' for v in td['shaped_rewards']])
    ax[1].axhline(0,color='#213845',linewidth=.8);ax[1].set(ylabel='New score - previous score',xlabel='Target position',xticks=range(1,5))
    save(fig,'reward-shaping')
    import torch
    from core import load_data,load_model,batch,decode
    torch.set_num_threads(2);d=load_data();model,obj=load_model(ROOT/'outputs/s2s.pt')
    pair=d['splits']['test'][0];x,l,y=batch([pair],d['vocab'])
    with torch.no_grad():ids,_,attn=model.generate(x,l)
    response=decode(ids[0],d['vocab']);rows=response+(['<eos>'] if int(ids[0,min(len(response),ids.shape[1]-1)])==2 else [])
    sources=[d['vocab'][int(i)] for i in x[0]];arr=attn[0,:len(rows),:len(sources)].numpy()
    fig,ax=plt.subplots(figsize=(max(7,len(sources)*.65),4.5),layout='constrained')
    im=ax.imshow(arr,aspect='auto',cmap='YlGnBu',vmin=0,vmax=1)
    ax.set_xticks(range(len(sources)),sources,rotation=40,ha='right');ax.set_yticks(range(len(rows)),rows)
    ax.set(xlabel='Encoder input token',ylabel='Generated token',title='Actual S2S attention on the first held-out movie example')
    fig.colorbar(im,ax=ax,label='Attention weight');save(fig,'attention-example')
    (ROOT/'outputs/attention-example.json').write_text(json.dumps({'input':pair['input'],'reference':pair['reply'],
        'input_tokens_with_eos':sources,'generated_tokens_with_eos':rows,'attention':arr.tolist()},ensure_ascii=False,indent=2),encoding='utf8')
    return sorted(p.name for p in out.glob('*.png'))

def make_notebook():
    nb=nbformat.v4.new_notebook();cells=[]
    md=lambda s:cells.append(nbformat.v4.new_markdown_cell(s))
    code=lambda s:cells.append(nbformat.v4.new_code_cell(s))
    md('# 2017 HW4：從電影對話到 Seq2Seq 與 Policy Gradient\n\n這份筆記本沿用完整訓練留下的權重與紀錄，重新跑資料檢查、梯度算例、scheduled sampling、MIXER 小批次、Monte Carlo rollout、兩組 test 推論和三種作業輸出模式。完整 30 epochs＋300 steps 訓練在 train.py；下方也提供重跑指令。\n\n教材環境是 Python 3.12、PyTorch CPU。2017 作業的繳交環境為 TensorFlow r1.0，命令列三個位置參數保留原介面。')
    code("from pathlib import Path\nimport json, sys, math, random, subprocess, copy\nimport torch\nfrom IPython.display import display, Image, Markdown\nROOT=Path.cwd()\nif not (ROOT/'core.py').exists(): ROOT=ROOT/'experiments/mlds2017-hw4-chatbot'\nsys.path.insert(0,str(ROOT))\nfrom core import *\nfrom advanced import scheduled_sampling_loss, mixer_loss, rollout_prefix\ntorch.set_num_threads(2)\nrandom.seed(20170519); torch.manual_seed(20170519)\ndata=load_data(); vocab=data['vocab']\nresults=json.loads((ROOT/'outputs/results.json').read_text(encoding='utf8'))\nprint('Python',sys.version.split()[0], 'PyTorch',torch.__version__)\nprint('Parameters',results['settings']['parameters'])")
    md('## 1. 句子順序來自 conversation 的 line ID\n\nmovie_lines.txt 儲存台詞，movie_conversations.txt 的 ID 清單才提供對話順序。每段相鄰兩句形成一組輸入與回覆。同一電影整批分到 train／dev／test，字典只用 train 建立。')
    code("print(json.dumps(data['counts'],ensure_ascii=False,indent=2))\ngroups={k:set(v) for k,v in data['settings']['movie_splits'].items()}\nprint('Movie overlap:', {a+' / '+b:len(groups[a]&groups[b]) for a,b in [('train','dev'),('train','test'),('dev','test')]})\nfor row in data['splits']['train'][:2]:\n    print(row['movie'],row['input_id'],'->',row['reply_id'])\n    print(row['input'],'\\n  ->',row['reply'])")
    md('## 2. Token、BOS／EOS／PAD 與 teacher forcing\n\nTarget 每句加 EOS。Decoder input 在左邊放 BOS，再接 target 去掉最後一格；PAD 不進平均 loss。來源的 PAD 也從 attention softmax 排除。下面真的跑一個 backward，確認圖上的機率能一路接回參數。')
    code("pairs=data['splits']['train'][:4]\nx,lengths,y=batch(pairs,vocab)\nprobe=Seq2Seq(len(vocab)); logits,weights=probe.teacher_logits(x,lengths,y)\nloss=probe.xent(x,lengths,y); loss.backward()\nprint('source / target / logits:',tuple(x.shape),tuple(y.shape),tuple(logits.shape))\nprint('loss:',float(loss.detach()),'finite gradients:',all(torch.isfinite(p.grad).all().item() for p in probe.parameters() if p.grad is not None))\nprint('target:',[vocab[int(i)] for i in y[0]])\nprint('decoder input:',[vocab[1]]+[vocab[int(i)] for i in y[0,:-1]])\nprint('attention row sums:',weights[0].sum(-1).detach().tolist())")
    md('## 3. 給自己產生的字當下一步輸入\n\nScheduled sampling 每一步抽一次硬幣，決定要餵模型剛選的字或正確字。Loss 仍對應原答案同一位置。下面在同一個小批次跑機率 0、0.5、1，三個值分別是全 teacher forcing、混合、全模型輸入。')
    code("sampling_runs=[]\nfor probability in [0.,0.5,1.]:\n    model=copy.deepcopy(probe);model.zero_grad();torch.manual_seed(123)\n    ss_loss,chosen=scheduled_sampling_loss(model,x,lengths,y,probability)\n    ss_loss.backward()\n    sampling_runs.append({'model_input_probability':probability,'loss':float(ss_loss.detach()),'chosen_model_count':int(chosen.sum()),'finite_gradients':all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)})\nprint(json.dumps(sampling_runs,indent=2))")
    md('## 4. Reward 算法攤開來看\n\n這個跟做採單一參考答案、句子層級 BLEU-2：unigram 和 bigram 都用 add-one smoothing，再乘 brevity penalty。標點是 token，EOS 不計分。四字完全不重疊也會拿到 0.2236；平滑方式會直接改變短句的報酬。')
    code("reference='today is very hot'.split()\nfor text in ['today is very hot','today was so awesome','i do not know','today']:\n    print(f'{text:25s} {bleu2(text.split(),reference):.9f}')")
    md('## 5. REINFORCE、baseline、TD 與 reward shaping\n\nmechanics.py 枚舉三答案模型與兩次抽樣的所有組合。相同 batch 包含自己的平均值會縮小梯度；leave-one-out 的 baseline 使用其他抽樣，期望維持原梯度。')
    code("subprocess.run([sys.executable,str(ROOT/'mechanics.py')],cwd=ROOT,check=True,capture_output=True,text=True)\nmechanics=json.loads((ROOT/'outputs/mechanics.json').read_text())\npg=mechanics['policy_gradient']\nprint('Exact / autograd:',pg['exact_gradient'],pg['autograd'])\nfor row in pg['baselines']:print('b=',round(row['baseline'],6),'variance=',round(row['trace_variance'],6),'E[g]=',row['expected_gradient'])\nprint('Two-sample baselines:',json.dumps(pg['two_sample_baselines'],indent=2))")
    code("td=mechanics['td_and_shaping']\nprint('TD target:',td['reward_now'],'+',td['next_policy'],'dot',td['next_q'],'=',td['target'])\nprint('Squared error / derivative:',td['squared_error'],td['q_gradient'])\nprint('Actor logit gradient:',td['actor_logit_gradient'])\nprint('Prefix scores:',td['prefix_scores'],'\\nShaped rewards:',td['shaped_rewards'],'sum=',td['shaped_sum'])\nprint('Soft update:',td['soft_update'])\nprint('Ease / coherence:',mechanics['ease_of_answering'],mechanics['coherence'])")
    md('## 6. MIXER：逐漸縮短 teacher-forced 前綴\n\nteacher_steps 數的是實際預測的 target 位置，BOS 不列入。原論文第 8 頁 Figure 4 與 Algorithm 1 以 s=1 結束，第一個預測位置仍有 XENT；第 7 頁文字描述逐步到整句 REINFORCE。這裡把全句 RL 另外列為 s=0 延伸。小批次最長 target 為 10，下面實跑 10、3、1、0，各從同一份 S2S 權重做一次 optimizer step。 原 Figure 4 第一個有 XENT 的預測位置也抽 w₂ᵍ 給下一步；此格用前 s 個正確 target token 作固定 prefix，再從下一個位置抽樣，便於分開檢查兩區 loss。')
    code("mixed_runs=[]\nsmall=data['splits']['train'][:4];mx,ml,my=batch(small,vocab)\nfor teacher_steps in [my.shape[1],3,1,0]:\n    model,_=load_model(ROOT/'outputs/s2s.pt');model.train();torch.manual_seed(101)\n    optimizer=torch.optim.Adam(model.parameters(),lr=0.0002)\n    mixed_loss,info=mixer_loss(model,mx,ml,my,small,vocab,teacher_steps)\n    optimizer.zero_grad();mixed_loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()\n    info.update(total_loss=float(mixed_loss.detach()),gradient_norm=float(norm));mixed_runs.append(info)\nprint(json.dumps(mixed_runs,ensure_ascii=False,indent=2))")
    md('## 7. Monte Carlo：固定已說的 prefix，再接完八次\n\n在同一題固定 prefix，後半句依 policy 重新取樣。八個 reward 的平均估計這個 prefix 的 Q；增加 N 會增加抽樣成本。seed 固定後可重看同一批句子。')
    code("model,_=load_model(ROOT/'outputs/s2s.pt');pair=data['splits']['dev'][0]\nrx,rl,ry=batch([pair],vocab); lookup={w:i for i,w in enumerate(vocab)}\ntorch.manual_seed(2026)\nrollouts=[rollout_prefix(model,rx,rl,[lookup[word]],vocab,pair['reply_tokens'],n=8) for word in ['i','what']]\nprint('Input:',pair['input'],'Reference:',pair['reply'])\nprint(json.dumps(rollouts,ensure_ascii=False,indent=2))")
    md('## 8. S2S 與 RL 的完整訓練設定\n\nS2S 共 30 epochs，每 epoch 64 batches；RL 從 dev BLEU-2 選出的 epoch 4 繼續訓練 300 steps。每次 RL 更新對 16 題各抽一句，減去同題 greedy 回覆的分數，再加 0.2×cross entropy。完整訓練紀錄與四份 checkpoint 已放在 outputs。\n\n要重跑完整訓練，在這個資料夾執行：python train.py --epochs 30 --rl-steps 300 --output rerun。這會把新結果寫到 rerun。')
    code("print(json.dumps(results['settings'],ensure_ascii=False,indent=2))\nprint('Saved complete run seconds:',results['elapsed_seconds'])\nprint('Selection:',json.dumps(results['selection'],ensure_ascii=False,indent=2))\nprint('S2S updates:',30*math.ceil(len(data['splits']['train'])/64),'RL updates:',len(range(300)))")
    md('## 9. 把圖重新畫出來\n\n開發集分數用來選 checkpoint，test 在模型固定後評估。曲線同時追蹤 NLL、BLEU、回答種類和最常見回答的次數。')
    code("from materials import make_figures\nfigure_files=make_figures()\nfor filename in ['supervised-training.png','rl-training.png']:\n    display(Image(filename=str(ROOT/'figures'/filename)))")
    md('## 10. 用儲存的權重重新回答全部 128 題 test\n\nS2S 與 RL 使用同一組題目與同一個 greedy decoder。這裡重新計算全部 test 指標，並跟保存的完整訓練輸出相對照。')
    code("recomputed={}\nfor mode in ['S2S','RL']:\n    model,_=load_model(ROOT/'outputs'/f'{mode.lower()}.pt')\n    recomputed[mode]=evaluate(model,data['splits']['test'],vocab)\n    saved=results[mode]['test']['metrics'];fresh=recomputed[mode]['metrics']\n    print(mode,json.dumps(fresh,ensure_ascii=False,indent=2))\n    print('BLEU delta from saved run:',fresh['mean_sentence_bleu2']-saved['mean_sentence_bleu2'])\ndisplay(Image(filename=str(ROOT/'figures/checkpoint-comparison.png')))")
    md('## 11. 讀回覆，找出指標正在獎勵什麼\n\n先看第一批連續 test 題目，再看兩個模型答得不同的題目。英文原文及 line ID 都保留，方便回到資料。')
    code("for i in range(8):\n    a=recomputed['S2S']['outputs'][i];b=recomputed['RL']['outputs'][i]\n    print(a['input_id'],a['input'],'\\n REF:',a['reference'],'\\n S2S:',a['hypothesis'],'\\n RL :',b['hypothesis'])\ndifferent=[(a,b) for a,b in zip(recomputed['S2S']['outputs'],recomputed['RL']['outputs']) if a['hypothesis']!=b['hypothesis']]\nprint('Changed replies:',len(different))\nfor a,b in different[:5]: print(a['input_id'],a['hypothesis'],'->',b['hypothesis'])")
    code("display(Image(filename=str(ROOT/'figures/attention-example.png')))\nprint((ROOT/'outputs/attention-example.json').read_text(encoding='utf8'))")
    md('## 12. 原作業的三種輸出介面\n\nS2S 讀監督學習 checkpoint，RL 讀 policy-gradient checkpoint，BEST 依保存的 dev 決策選擇。每行輸入對應一行回覆，樣本有 8 句。Windows 可直接用 Python；Git Bash 可跑 bash run.sh S2S sample_input.txt sample_output_S2S.txt。')
    code("cli=[]\nfor mode in ['S2S','RL','BEST']:\n    output=ROOT/f'sample_output_{mode}.txt'\n    proc=subprocess.run([sys.executable,str(ROOT/'generate.py'),mode,str(ROOT/'sample_input.txt'),str(output)],cwd=ROOT,capture_output=True,text=True,check=True)\n    line_count=len(output.read_text(encoding='utf8').splitlines())\n    cli.append({'mode':mode,'lines':line_count,'stdout':proc.stdout.strip()})\n    print(proc.stdout.strip());print(output.read_text())\nprint('All three output modes completed.')")
    md('## 13. 接下來改一件事，再看回答怎麼變\n\n可以把 reward 換成「BLEU-2 減去重複回覆懲罰」，或提高訓練資料量，另存一次訓練。先固定資料切分與 decoding，再比較同一批 dev 題目的回覆、重複率和人工判讀。要研究 baseline，只換 baseline，保留相同 reward。要研究 MIXER，就把上面的 prefix schedule 接到完整 training loop。\n\n參考：官方 HW4 51 頁投影片、MIXER（arXiv:1511.06732v7）、An Actor-Critic Algorithm for Sequence Prediction（arXiv:1607.07086v3）、Deep Reinforcement Learning for Dialogue Generation（EMNLP 2016）、Cornell Movie-Dialogs Corpus README。')
    code("notebook_run={'scheduled_sampling':sampling_runs,'mixer_updates':mixed_runs,'rollouts':rollouts,'recomputed_test':{k:v['metrics'] for k,v in recomputed.items()},'cli':cli}\n(ROOT/'outputs/notebook-run.json').write_text(json.dumps(notebook_run,ensure_ascii=False,indent=2),encoding='utf8')\nprint('Saved notebook-run.json')\nprint('Executed code cells have completed.')")
    for kind,source in [('markdown', '## 14. 用相同資料檢查 reward 與輸入依賴\n\n先看實際句長、單次梯度與回答集中度，再把固定回答及換題 controls 加進同一套評分。'), ('code', "import html, io\nfrom PIL import Image as PILImage\nfrom IPython.display import HTML\nfrom prepare import tokens\ndef read(name):\n    return json.loads((ROOT/name).read_text(encoding='utf-8'))\ndef rows(headers, values):\n    head=''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)\n    body=''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in values)\n    display(HTML('<table><thead><tr>'+head+'</tr></thead><tbody>'+body+'</tbody></table>'))\ndef figure(name,width=1000):\n    with PILImage.open(ROOT/'figures'/name) as image_file:\n        buffer=io.BytesIO();image_file.convert('RGB').save(buffer,format='PNG')\n    display(Image(data=buffer.getvalue(),width=width))\ncontrols=read('outputs/input-controls.json')\nfigure('01-lengths.png')\nfigure('03-sampled-gradients.png',width=850)\nfigure('07-response-frequency.png',width=850)\n"), ('markdown', '### 固定回同一句，然後把問題換掉\n\n參考答案保持原位，輸入循環位移 31 格；同一組權重重新生成。下面重算常數回覆與 RL control，並對照保存結果。'), ('code', 'test = data["splits"]["test"]\nconstants = []\nfor text in ["i don\'t know.", "yes.", "what?", "i don\'t know. i don\'t know."]:\n    value = sum(bleu2(tokens(text),p["reply_tokens"]) for p in test)/len(test)\n    constants.append([text,value])\nrows(["固定回答","test mean sentence BLEU-2"],constants)\nassert abs(constants[0][1]-controls["constant_replies"][0]["test_mean_sentence_bleu2"]) < 1e-12\nshifted = [dict(p, input=test[(i+31)%len(test)]["input"],\n                input_tokens=test[(i+31)%len(test)]["input_tokens"])\n           for i,p in enumerate(test)]\nrl,rl_obj = load_model(ROOT/"outputs/rl.pt")\noriginal = evaluate(rl,test,vocab)\nchanged = evaluate(rl,shifted,vocab)\nunchanged = sum(a["hypothesis"]==b["hypothesis"]\n                for a,b in zip(original["outputs"],changed["outputs"]))\nequal_text = sum(a["input_tokens"]==b["input_tokens"] for a,b in zip(test,shifted))\nprint("換題後相同輸入文字筆數:",equal_text)\nprint("換題後同一句回答:",unchanged,"/",len(test))\nprint("原始 BLEU-2:",original["metrics"]["mean_sentence_bleu2"])\nprint("換題 BLEU-2:",changed["metrics"]["mean_sentence_bleu2"])\nassert unchanged == controls["models"]["rl"]["identical_reply_count"]\nassert abs(changed["metrics"]["mean_sentence_bleu2"]-controls["models"]["rl"]["shuffled"]["metrics"]["mean_sentence_bleu2"]) < 1e-7\nfigure("08-input-controls.png")'), ('markdown', '### 三個 checkpoint 讀來源的哪個位置？\n\n來源 EOS 的 encoder state 已累積整句輸入。把它與換題實驗一起讀，再觀察每一步生成的 token。'), ('code', 'attention = read("outputs/attention.json")\nfor name,item in attention["models"].items():\n    w = torch.tensor(item["attention"])\n    print(name, "| shape",tuple(w.shape), "| 每列權重和",w.sum(-1).tolist(),\n          "| EOS 權重最小值",float(w[:,-1].min()))\n    assert torch.allclose(w.sum(-1),torch.ones(w.shape[0]),atol=1e-6)\nfigure("09-attention.png",width=1200)'), ('markdown', '## 15. 從同一份 S2S 真正更新一次 policy\n\n新載入 S2S，對 train 前 16 題抽樣，計算 $L=-\\operatorname{mean}[(R-b)\\log p]+0.2L_{\\rm XE}$，執行 backward、clipping 與 optimizer step。loss 的正負取決於 advantage；回答品質由 reward 與逐句內容判讀。'), ('code', 'torch.manual_seed(20170608)\none,one_obj = load_model(ROOT/"outputs/s2s.pt")\none.train()\nps = data["splits"]["train"][:16]\nxb,lb,yb = batch(ps,vocab)\nopt = torch.optim.Adam(one.parameters(),lr=.0002)\nwith torch.no_grad():\n    greedy,_,_ = one.generate(xb,lb)\n    baselines = torch.tensor([bleu2(decode(ids,vocab),p["reply_tokens"]) for ids,p in zip(greedy,ps)])\nsampled,logp,_ = one.generate(xb,lb,sample=True)\nrewards = torch.tensor([bleu2(decode(ids,vocab),p["reply_tokens"]) for ids,p in zip(sampled.detach(),ps)])\nadvantages = (rewards-baselines).detach()\npolicy_loss = -(advantages*logp).mean()\nxent = one.xent(xb,lb,yb)\nloss = policy_loss + .2*xent\nweight_before = one.out.weight.detach().clone()\nopt.zero_grad()\nloss.backward()\nassert all(torch.isfinite(p.grad).all() for p in one.parameters() if p.grad is not None)\ngradient_norm = float(torch.nn.utils.clip_grad_norm_(one.parameters(),5.))\nopt.step()\ndelta = float(torch.linalg.vector_norm(one.out.weight.detach()-weight_before))\nrecord = {"sample_reward":float(rewards.mean()),"greedy_reward":float(baselines.mean()),\n          "advantage":float(advantages.mean()),"policy_loss":float(policy_loss.detach()),\n          "xent":float(xent.detach()),"total_loss":float(loss.detach()),\n          "gradient_norm_before_clip":gradient_norm,"output_weight_delta_l2":delta,\n          "seed":20170608,"pairs":"first 16 train pairs"}\nprint(json.dumps(record,ensure_ascii=False,indent=2))\nassert delta > 0\n(ROOT/"outputs/notebook-one-step.json").write_text(json.dumps(record,indent=2),encoding="utf-8")\nrows(["input","sampled response","greedy response","sample reward","greedy baseline"],\n     [[p["input"],display_sentence(decode(a,vocab)),display_sentence(decode(b,vocab)),\n       round(float(rewards[i]),6),round(float(baselines[i]),6)]\n      for i,(p,a,b) in enumerate(zip(ps,sampled,greedy))][:6])')]:
        (md if kind=='markdown' else code)(source)
    nb['cells']=cells;nb.metadata.kernelspec={'display_name':'Python 3','language':'python','name':'python3'}
    path=ROOT/'follow-along.ipynb';nbformat.write(nb,path)
    km=KernelManager(kernel_name='python3')
    km._kernel_spec=KernelSpec(argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],display_name='Python 3',language='python')
    client=NotebookClient(nb,km=km,timeout=180,resources={'metadata':{'path':str(ROOT)}})
    client.execute();nbformat.write(nb,path)
    errors=[o for c in nb.cells if c.cell_type=='code' for o in c.get('outputs',[]) if o.output_type=='error']
    record={'notebook':str(path),'code_cells':sum(c.cell_type=='code' for c in nb.cells),
            'markdown_cells':sum(c.cell_type=='markdown' for c in nb.cells),'execution_counts':[c.execution_count for c in nb.cells if c.cell_type=='code'],'errors':len(errors)}
    (ROOT/'outputs/notebook-execution.json').write_text(json.dumps(record,indent=2),encoding='utf8')
    print(json.dumps(record),flush=True)
if __name__=='__main__':
    make_figures()
    subprocess.run([sys.executable,str(ROOT/'plots.py')],check=True)
    make_notebook()
