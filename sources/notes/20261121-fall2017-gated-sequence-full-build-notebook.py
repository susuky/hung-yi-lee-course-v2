from pathlib import Path
import json, nbformat, time
from nbclient import NotebookClient

ROOT=Path.cwd()
PREFIX='20261121-fall2017-gated-sequence-full'
cells=[]
def md(s):cells.append(nbformat.v4.new_markdown_cell(s.strip()))
def code(s):cells.append(nbformat.v4.new_code_cell(s.strip()))

md(r'''# Gated RNN、Attention 與序列生成：從兩步手算到完整倒序模型

這份 Notebook 對應 2017 秋季 ADL×MLDS 的 10/30 與 11/2 兩版課程。先把 LSTM、GRU、attention、記憶更新、beam 和 REINFORCE 算清楚，再載入實際完成 1,200 次更新的模型，重新生成測試序列。

原課的 ABB／BBB 機率沿用投影片；其餘小矩陣與倒序資料是講義設計的教學實驗。所有計算使用 `float64`。原始來源、逐頁導讀和 28 題詳解在同篇學習講義。

執行順序由上到下。訓練入口也放在後半部，切換 `RUN_TRAINING` 即可重跑。''')
code(r'''from pathlib import Path
import sys, json, math, inspect, collections
import numpy as np
import torch
from torch.nn import functional as F
from IPython.display import display, Markdown, HTML, Image

ROOT = Path.cwd()
if not (ROOT / 'experiments').exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / 'experiments'))
import fall2017_gated_attention as numerical
import fall2017_gated_attention_training as training
OUT = ROOT / 'experiments/output/fall2017-gated-attention'
torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)
np.set_printoptions(precision=10, suppress=True, linewidth=120)

def read(name):
    return json.loads((OUT / name).read_text(encoding='utf-8'))
def show(value):
    print(json.dumps(numerical.plain(value), ensure_ascii=False, indent=2))
def rows_table(headers, rows):
    import html
    def esc(x): return html.escape(str(x))
    display(HTML('<table><thead><tr>'+''.join('<th>'+esc(x)+'</th>' for x in headers)+
                 '</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(x)+'</td>' for x in row)+
                 '</tr>' for row in rows)+'</tbody></table>'))
def show_plot(name):
    display(Image(filename=str(OUT / (name+'.png'))))

print('Python', sys.version.split()[0], '| torch', torch.__version__, '| numpy', np.__version__)
print('dtype', torch.get_default_dtype(), '| threads', torch.get_num_threads())''')
md(r'''## 1. 一次重算 14 組機制算例

程式會重新計算小矩陣、有限差分和完整八路生成樹，並回傳每個中間值。這裡的 16 個對照包含參數梯度、cell Jacobian、softmax 梯度、mask、記憶正規化和精確 policy gradient。''')
code(r'''r = numerical.numeric_experiments()
rows_table(['對照', '最大絕對差', '容許差', '通過'],
           [(c['name'], f"{c['max_abs_error']:.3g}", c['tolerance'], c['passed'])
            for c in r['verification']['checks']])''')
md(r'''## 2. LSTM 的 40 個參數

輸入、hidden 都是兩維，每條分支有 $2(2+2)+2=10$ 個參數。四條分支依序是候選 $g$、input $i$、forget $f$、output $o$。矩陣的前兩欄讀 $x_t$，後兩欄讀 $h_{t-1}$。

$$c_t=f_t\odot c_{t-1}+i_t\odot g_t,\qquad h_t=o_t\odot\tanh(c_t).$$''')
code(r'''l = r['lstm']
theta = np.asarray(l['theta'])
for name, w, b in zip(['candidate', 'input', 'forget', 'output'],
                      theta[:32].reshape(4,2,4), theta[32:].reshape(4,2)):
    print(name, '\nW =\n', w, '\nb =', b)
show({k:l[k] for k in ['input_sequence','h0','c0','target','counts']})''')
code(r'''for t, step in enumerate(l['steps'], 1):
    print('\n時間步', t)
    show(step)
print('loss =', l['loss'])
print('loss 對初始 cell 的梯度 =', np.asarray(l['initial_cell_gradient']))''')
md(r'''### 共享權重收到每個時間點的貢獻

下面 40 列對照自動微分和中央差分；差分會擾動同一個共享參數，重新跑兩個時間點。把兩步拆成兩份獨立權重時，各份權重的梯度要加起來才等於這裡的共享梯度。''')
code(r'''ag=np.asarray(l['gradient']); fd=np.asarray(l['finite_difference_gradient'])
rows_table(['參數 index','autograd','central difference','差值'],
           [(i,f'{a:.10g}',f'{b:.10g}',f'{a-b:.3g}') for i,(a,b) in enumerate(zip(ag,fd))])
print('最大差', np.max(np.abs(ag-fd)))''')
md(r'''### 沿 cell 直接走，和沿全部支路走

固定 gates 時，兩步直接邊相乘為 $\operatorname{diag}(f_2\odot f_1)$。完整 Jacobian 也走經 $h_1$、下一步 gates 的支路，因此有非對角項。''')
code(r'''print('直接 cell 路徑：\n',np.asarray(l['direct_cell_path']))
print('完整 d c2 / d c0：\n',np.asarray(l['full_cell_jacobian']))
print('兩者差：\n',np.asarray(l['full_cell_jacobian'])-np.asarray(l['direct_cell_path']))''')
md(r'''### Peephole 的時間點

標準三分支版本：input／forget 讀舊 cell，output 讀更新後的 cell，共 46 個參數。課堂簡化圖讓舊 cell 接四條分支，共 48 個。下面用同一份基礎權重走一次。''')
code(r'''show({k:l[k] for k in ['standard_peephole_weights','standard_peephole',
                        'lecture_peephole_weights','lecture_peephole']})
rows_table(['forget bias','sigmoid(bias)','固定 50 步直接路徑'],
           [(x['bias'],x['forget'],x['direct_50_steps']) for x in l['bias_retention']])
show_plot('forget-path')''')
md(r'''## 3. GRU：先 reset，再混合舊值

本課 $z$ 乘舊狀態，$1-z$ 乘新候選；候選採 $U(r\odot h)$。把它改成 $r\odot(Uh)$，縮放的位置從矩陣輸入端移到輸出端，跨座標混合會使結果改變。''')
code(r'''g=r['gru']; gt=np.asarray(g['theta'])
for name,w,b in zip(['retain z','reset r','candidate'],gt[:24].reshape(3,2,4),gt[24:].reshape(3,2)):
    print(name,'\nW =\n',w,'\nb =',b)
show({k:g[k] for k in ['input','old_hidden','reset_before','reset_after',
                      'reset_order_difference','loss','mon_interpolation','thu_interpolation']})
rows_table(['參數 index','autograd','central difference'],
           [(i,f'{a:.10g}',f'{b:.10g}') for i,(a,b) in
            enumerate(zip(g['gradient'],g['finite_difference_gradient']))])''')
md(r'''## 4. Attention：query 改變，讀出的內容跟著改變

四個來源狀態為兩維向量。先算 $e_i=h_i^\top Wq$，對來源位置做 softmax，再算 $c=\sum_i\alpha_i h_i$。以下兩個 query 共用來源與 $W$。''')
code(r'''a=r['attention']
show({k:a[k] for k in ['states','weight','query','scores','alpha','context',
                      'second_query','second_scores','second_alpha','second_context']})
print('loss =', a['loss'])
print('dL/dW =\n',np.asarray(a['weight_gradient']))
print('dL/dq =',np.asarray(a['query_gradient']))
print('在最後補 (99,99) 但先 mask：alpha =',np.asarray(a['padded_alpha']))
print('mask 後 context =',np.asarray(a['padded_context']))''')
md(r'''### Coverage 的總量與目標值

兩個輸出步、四個來源位置，所有欄位累計注意力總和是 2。平均分配的目標為 $T/N=0.5$。

對固定 $T,N$，$\sum_i(s_i-\tau)^2$ 中和 $\tau$ 有關的部分只增加常數；下面把 $\tau=1$ 改成 $0.5$，loss 減 1，而 logits 梯度相同。''')
code(r'''c=r['coverage']
show(c)
show_plot('attention-coverage')''')
md(r'''### Soft 與 hard context 經非線性後的差異

抽到 $-1$ 的機率是 $0.25$，抽到 $2$ 是 $0.75$。soft context 是期望值 $1.25$；通過 tanh 時，$\tanh(E[v])$ 和 $E[\tanh(v)]$ 會得到不同結果。''')
code(r'''show(r['hard_soft'])''')
md(r'''## 5. 讀記憶三次

key 負責比對 query，value 提供讀出內容。每輪以 $q_{k+1}=q_k+o_k$ 更新 query；因此下一輪在同一批 key 上會有不同權重。這個兩維算例讓每個乘法都可以直接追。''')
code(r'''show(r['memory_hops'])''')
md(r'''## 6. NTM：找位置、位移、erase、add

本算例明定循環邊界，shift 跨過末端會回到開頭。列是記憶位置，欄是內容座標。對位置 $i$：

$$m'_i=m_i\odot(1-w_i e)+w_i a.$$

先看 content softmax、interpolation、shift、sharpening，再看內容更新。''')
code(r'''show(r['ntm'])''')
md(r'''### 官稿第 55 頁的另一個算例

官稿將位置放在欄，用 inner product 得到 $(0,5,2,1)$，$\beta=50$ 後近似只選第二欄。原圖右移示意在左側補零，和前節循環位移的邊界設定各自保留。這份結果由補充程式重新計算。''')
code(r'''supplement=read('supplemental-results.json')
show(supplement['source_page_55'])''')
md(r'''## 7. Stack：三個可能更新做連續混合

PUSH、POP、NO-OP 權重是 $0.7,0.2,0.1$。先列三個候選 stack，再逐格加權。''')
code(r'''show(r['stack'])''')
md(r'''## 8. 完整八條路徑：greedy 的 ABB 與 beam 的 BBB

沿用原片 $P(ABB)=0.216$、$P(BBB)=0.324$。原圖未標數字的 AA、BA 最後兩叉，在本例各補成 $0.5/0.5$，因此能完整枚舉八個葉節點。這項補值已寫在圖上。''')
code(r'''show(r['beam']['conditional_p_A'])
rows_table(['完整序列','joint probability'],[(x['sequence'],x['probability']) for x in r['beam']['leaves']])
for key in ['greedy','beam2','beam3']:
    print('\n',key)
    show(r['beam'][key])
show_plot('beam-paths')''')
md(r'''### 入口前字改變，學到的是哪一個條件機率？

reference 固定為 ABB。teacher forcing 沿空前綴、A、AB；模型產生 BAA 時，會走空前綴、B、BA。對固定 targets 算 CE，入口不同就得到不同 loss。''')
code(r'''rows_table(['方式','使用的前綴','reference token 機率','sum CE'],
           [(x['name'],x['prefixes'],x['probabilities'],x['sum_cross_entropy'])
            for x in r['training_histories']])
show(r['soft_feedback'])''')
md(r'''## 9. REINFORCE：枚舉精確期望與一次抽樣

這裡自訂 reward：ABB 得 1、BBB 得 0.2，其餘得 0。$J=0.216+0.2\times0.324=0.2808$。七個參數是七個前綴節點的 Bernoulli logits。

$$\nabla J=\sum_y P_\theta(y)R(y)\nabla\log P_\theta(y).$$

下面同時計算直接微分、score-function 加權和與中央差分，並列出八條路徑各自的 score gradient。''')
code(r'''rl=r['reinforce']
print('七個參數的前綴順序：',rl['prefixes'])
rows_table(['序列','機率','reward','score gradient'],
           [(s,p,v,np.asarray(g).round(7).tolist()) for s,p,v,g in
            zip(rl['sequences'],rl['probabilities'],rl['rewards'],rl['score_gradients'])])
show({k:rl[k] for k in ['expected_reward','exact_expected_reward_gradient','reinforce_gradient',
                       'finite_difference_gradient','sample']})''')
md(r'''### Baseline 改變抽樣變異，保留同一個期望梯度

常數 baseline 的平均 score-gradient 貢獻是 $b\nabla\sum_yP(y)=0$。平均 reward 常用作 baseline；針對此離散例子，最小 trace variance 的常數還會依各路徑 score-gradient 的平方長度加權。''')
code(r'''rows_table(['baseline','數值','gradient trace variance','平均梯度'],
           [(x['name'],x['value'],x['trace_variance'],np.asarray(x['mean_gradient']).round(7).tolist())
            for x in rl['baselines']])
print('learning rate =',rl['learning_rate'])
print('更新前 J =',rl['expected_reward'],'；更新後 J =',rl['updated_expected_reward'])
rows_table(['序列','更新前 P','更新後 P'],zip(rl['sequences'],rl['probabilities'],rl['updated_probabilities']))''')
md(r'''## 10. MIXER 排程與原論文數字

九個預測步、每階段增加三個 RL 步：9/0 → 6/3 → 3/6 → 0/9（XENT／RL）。原論文的三任務排程以 epochs 暖身、每階段 epochs、$\Delta$ 記錄。原文把 BOS 算入索引，這裡的九步例子只數預測 token。

原論文結果的差值、相對變化在程式中直接由報告表格算出。LAS 數字指 16 頁預印本 Table 1；Scheduled Sampling 指 COCO development 表。''')
code(r'''show(r['mixer_schedule'])
show(r['reported_results'])''')
md(r'''## 11. 實際訓練：讀一串數字，倒著輸出

資料用固定 seed 產生，輸入數字 0–7，長度 3–7。四個 split 的來源序列互斥；JSON 的 target 保存反序數字，組 batch 時再追加 EOS。另有長度 8–10 的 180 筆題目，觀察模型如何處理更長序列。

模型有 45,100 個參數：16 維 embedding、雙向 encoder 每向 32 維、decoder 64 維、attention 48 維。學出的初始 query 先讀 context，再由前一詞和 context 更新 decoder。''')
code(r'''data=read('reversal-data.json')
config=read('training-config.json')
history=read('training-history.json')
stored=read('training-results.json')
show(config)
rows_table(['split','筆數','來源長度分布','前一筆例子'],
           [(name,len(part),dict(sorted(collections.Counter(len(x['source']) for x in part).items())),part[0])
            for name,part in data.items()])
print('固定 seed 重新產生同一組資料：',training.make_data()==data)
sets={name:{tuple(x['source']) for x in part} for name,part in data.items()}
print('四組來源交集大小：',[(a,b,len(sets[a]&sets[b])) for i,a in enumerate(sets) for b in list(sets)[i+1:]])''')
md(r'''### 用程式對回課堂圖

`LectureGRU` 的 reset 在 recurrent candidate matrix 前，$z$ 保留舊狀態。`encode` 在 PAD 位置保留前一步狀態；`step` 在 softmax 前遮掉 PAD 分數。下面直接列出這三個實作函數。''')
code(r'''print(inspect.getsource(training.LectureGRU))
print(inspect.getsource(training.AttentionReverser.encode))
print(inspect.getsource(training.AttentionReverser.step))''')
md(r'''### 想重新訓練時，將這格的開關改成 True

完整訓練程式採 Adam，1,200 次更新，前 700 步 learning rate 0.003，其後 0.001；每次對非 PAD targets（含 EOS）取平均 NLL，再做 norm clipping 1。訓練產物另放 `notebook-retrain`，方便和附帶的完整結果一起比較。''')
code(r'''RUN_TRAINING=False
if RUN_TRAINING:
    previous_output=training.OUT
    training.OUT=OUT/'notebook-retrain'
    training.train(steps=1200)
    training.OUT=previous_output
else:
    print('本次執行載入已訓練的 1,200 步 checkpoint；以下會實際重新計算測試推論。')''')
md(r'''### 依 validation NLL 選 checkpoint

每 100 步評估，另記錄第 1 步。第 300 步整句正確率已達 100%，NLL 仍逐步下降；依事先設定的 NLL 規則，最佳點和最後一步都落在 1,200。''')
code(r'''rows_table(['step','batch NLL','validation NLL/token','validation exact','clip 前 norm'],
           [(x['step'],x['training_batch_nll'],x['validation_nll'],x['validation_exact'],x['preclip_gradient_norm'])
            for x in history])
selected=min(history,key=lambda x:x['validation_nll'])
print('選出的步數：',selected['step'])
checkpoints={name:torch.load(OUT/f'reversal-{name}.pt',map_location='cpu',weights_only=True)
             for name in ['best','last']}
print('保存的步數：',{k:v['step'] for k,v in checkpoints.items()})
print('best／last 的所有 tensor 相同：',all(torch.equal(checkpoints['best']['state_dict'][k],v)
                                   for k,v in checkpoints['last']['state_dict'].items()))
show_plot('training-curves')''')
md(r'''## 12. 用 checkpoint 重新推論 200 筆 test 與 180 筆長序列

這格真正執行 teacher-forced NLL、free-running greedy 和 beam 4。整句正確要求所有數字與 EOS 都對；NLL 除以全部非 PAD target token 數。''')
code(r'''model=training.AttentionReverser()
model.load_state_dict(checkpoints['best']['state_dict'])
model.eval()
print('參數數量：',sum(p.numel() for p in model.parameters()))
fresh={name:training.evaluate(model,data[name],with_beam=True) for name in ['test','long_test']}
rows_table(['split','target tokens','NLL sum','NLL/token','greedy exact','beam4 exact'],
           [(name,res['target_tokens'],res['nll_sum'],res['nll_per_token'],
             f"{res['greedy_exact_count']}/{res['examples']}",f"{res['beam4_exact_count']}/{res['examples']}")
            for name,res in fresh.items()])
for name,res in fresh.items():
    previous=stored['best'][name]
    print(name,'與保存結果的 NLL 差 =',res['nll_per_token']-previous['nll_per_token'],
          '；greedy／beam exact 相同 =',res['greedy_exact_count']==previous['greedy_exact_count'] and
          res['beam4_exact_count']==previous['beam4_exact_count'])''')
md(r'''### 長度分開看

長度 8 的 60 題中，greedy 做對 58；長度 9 是 52；長度 10 是 20。beam 4 在長度 9 多救回一題，其他兩組不變。''')
code(r'''length_rows=[]
for length in [8,9,10]:
    part=[x for x in fresh['long_test']['cases'] if len(x['source'])==length]
    length_rows.append((length,len(part),sum(x['greedy_exact'] for x in part),sum(x['beam4_exact'] for x in part)))
rows_table(['來源長度','筆數','greedy exact','beam4 exact'],length_rows)''')
md(r'''## 13. 三個生成案例，沿 attention 看每一步

先看長度 7 的成功例子。深色帶從最右欄移往最左欄，EOS 權重分散。每一列仍是對來源位置的機率分布。''')
code(r'''success=read('plotted-attention-case.json')
show({k:v for k,v in success.items() if k!='attention'})
print('逐步 attention：\n',np.asarray(success['attention']))
show_plot('trained-reversal-attention')''')
md(r'''### 長度 10：三個連續 0，只輸出兩個

這題 greedy 與 beam 4 都輸出同一句，少了一個 0。沿零所在的三欄看，注意力變分散，之後提早走到下一個 4。''')
code(r'''failure_source=supplement['failure']['source']
failure=next(x for x in fresh['long_test']['cases'] if x['source']==failure_source)
show({k:v for k,v in failure.items() if k!='attention'})
print('逐步 attention：\n',np.asarray(failure['attention']))
show_plot('long-reversal-attention')''')
md(r'''### 長度 9：beam 保留了第八步的另一個選項

greedy 結尾是 `0,7,7,EOS`，beam 保留 `0,5,7,EOS` 並得到較高整句 log probability。本實作先用舊 hidden 算 attention，再吃入 previous token。第八個 token 選擇分歧時，h8 已算好；第九步先讀同一 h8，attention 仍相同，接著吃入 token8 才得到不同 h9。第十步 EOS 的 attention 才分歧。比較前先切回九個有效來源位置；batch 補上的第十欄是 PAD，attention 為零。''')
code(r'''improved_source=supplement['improved']['source']
improved=next(x for x in fresh['long_test']['cases'] if x['source']==improved_source)
show({k:v for k,v in improved.items() if k!='attention'})
greedy_attention=np.asarray(improved['attention'])[:,:len(improved_source)]
print('greedy attention（有效來源位置）：\n',greedy_attention)
print('beam 路徑的 attention：\n',np.asarray(supplement['improved_beam_recomputed']['attention']))
attention_diff=np.max(np.abs(greedy_attention-np.asarray(supplement['improved_beam_recomputed']['attention'])),axis=1)
print('每一列 attention 的最大絕對差：',attention_diff)
show_plot('beam-reversal-attention')''')
md(r'''### Beam 的 state 與停止條件

每條前綴保存自己的 state。raw log probability 每接一個 token 都加上一個不大於零的數，因此當最佳完成句的分數已高於所有 active prefixes，這些 active 路徑往後延伸也追不上它。這個界線配合本例未做長度正規化的分數。''')
code(r'''print(inspect.getsource(training.AttentionReverser.beam_one))''')
md(r'''## 14. 接著改哪個實驗？

1. 固定同一 checkpoint，比較 greedy、beam 2、4、8，逐題看搜尋救回哪些序列。
2. 固定架構與訓練預算，另產生與固定長測試集互斥的 8–10 位訓練序列，再用同一組長測試題比較漏字。
3. 保持資料不變，加入 coverage，觀察重複數字區域的權重與 exact 是否一起改變。
4. 將預測序列的 edit distance 當作 reward，先用小型完整枚舉核對 REINFORCE，再擴大到取樣。

每次改動選一個明確問題，用同一批題目配對比較。講義的 28 題詳解已涵蓋本 Notebook 各步公式。''')
code(r'''execution_summary={
    'numeric_modules':14,
    'numeric_checks':len(r['verification']['checks']),
    'numeric_passed':r['verification']['passed'],
    'training_rerun_in_this_notebook':RUN_TRAINING,
    'loaded_checkpoint_step':checkpoints['best']['step'],
    'fresh_inference':{name:{k:v for k,v in result.items() if k!='cases'} for name,result in fresh.items()},
    'length_results':length_rows,
    'torch':str(torch.__version__),
    'numpy':np.__version__,
    'dtype':str(torch.get_default_dtype()),
    'plots_embedded':7,
}
report=ROOT/'sources/notes/20261121-fall2017-gated-sequence-full-notebook-checks.json'
report.write_text(json.dumps(execution_summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print('完成：14 組算例、16 個數值對照、380 筆重新推論、7 張內嵌圖。')''')

md('## 來源與課堂對照\n\n原課：[10/30](https://www.youtube.com/watch?v=OYM7nBTHYKE)、[11/2](https://www.youtube.com/watch?v=3e4yf5_XyRI)、[72 頁官方投影片](../sources/pdf/mlds2017-fall-attention.pdf)。完整逐頁路線見 [reading.md](../sources/notes/20261121-fall2017-gated-sequence-full-reading.md)。\n\n| 對應內容 | 原始來源 |\n|---|---|\n| LSTM、peephole 與變體 | [Greff 2015v1，第 2–6 頁](../sources/papers/gatedrnn2017-greff2015v1.pdf#page=2) |\n| GRU reset-before、z 保留舊值 | [Cho 等，第 2–3 頁](../sources/papers/gatedrnn2017-cho2014.pdf#page=2) |\n| forget bias 初始化 | [Jozefowicz，第 3、6 頁](../sources/papers/gatedrnn2017-jozefowicz2015.pdf#page=3) |\n| 視覺 attention 與 coverage | [Show, Attend and Tell，第 3–6 頁](../sources/papers/autoregressive2017-showattend2015.pdf#page=3) |\n| 多 hop 記憶 | [End-To-End Memory Networks，第 2–3 頁](../sources/papers/attention2018-memory2015v5.pdf#page=2) |\n| NTM addressing 與 erase/add | [Neural Turing Machines，第 5–9 頁](../sources/papers/attention2018-ntm2014v2.pdf#page=5) |\n| 官稿第 55 頁外部記憶 | [Controllable External Memory，第 2–3 頁](../sources/papers/attention2018-memorylm2017.pdf#page=2) |\n| 連續 stack | [Stack-Augmented Recurrent Nets，第 2–4 頁](../sources/papers/attention2018-stack2015v4.pdf#page=2) |\n| LAS 表格與搜尋 | [16 頁作者預印本，第 5–8 頁](../sources/papers/asr2-las2020-chan2015.pdf#page=5) |\n| Scheduled Sampling 的 COCO development | [Scheduled Sampling，第 6 頁](../sources/papers/autoregressive2017-scheduled2015.pdf#page=6) |\n| REINFORCE、MIXER 與三任務表格 | [MIXER，第 4–11 頁](../sources/papers/autoregressive2017-mixer2016.pdf#page=4) |\n\n小矩陣、八路生成樹補值和數字倒序資料由講義設計；圖說與正文保留原片機率及原論文數字的出處。')

nb=nbformat.v4.new_notebook(cells=cells,metadata={
    'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
    'language_info':{'name':'python','version':'3.12'},
    'title':'Gated RNN、Attention 與序列生成：完整算例與倒序模型',
})
dest=ROOT/'notebooks/20261121-fall2017-gated-attention.ipynb'
dest.parent.mkdir(parents=True,exist_ok=True)
nbformat.write(nb,dest)
start=time.monotonic()
client=NotebookClient(nb,timeout=180,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}})
client.execute()
nbformat.write(nb,dest)
errors=[dict(cell=i,ename=o.get('ename'),evalue=o.get('evalue')) for i,c in enumerate(nb.cells)
        for o in c.get('outputs',[]) if o.output_type=='error']
report=dict(notebook=str(dest.relative_to(ROOT)).replace('\\','/'),cells=len(nb.cells),
            code_cells=sum(c.cell_type=='code' for c in nb.cells),
            executed_code_cells=sum(c.cell_type=='code' and c.get('execution_count') is not None for c in nb.cells),
            png_outputs=sum('image/png' in o.get('data',{}) for c in nb.cells for o in c.get('outputs',[])),
            errors=errors,completed=not errors,elapsed_seconds=time.monotonic()-start,
            checkpoint_inference_cases=380,retrained=False)
(ROOT/f'sources/notes/{PREFIX}-notebook-run.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n','utf-8')
print(json.dumps(report,ensure_ascii=False))
