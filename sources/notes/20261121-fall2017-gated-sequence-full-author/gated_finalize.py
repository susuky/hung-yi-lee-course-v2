from pathlib import Path
import json, re, sys

HERE=Path(__file__).resolve().parent
ns={'__file__':str(HERE/'gated_author.py')}
for name in ['gated_author.py','gated_author_part2.py','gated_author_part3.py','gated_author_part4.py','gated_author_part5.py']:
    exec(compile((HERE/name).read_text('utf-8'),name,'exec'),ns)
S,C,F,Q=ns['S'],ns['C'],ns['F'],ns['Q']
P=ns['PREFIX']
sources=[]
def source(id,title,year,kind,url,read,pdf=None,retrieved_url=None):
    a=dict(id=id,title=title,year=year,kind=kind,url=url,read=read)
    if pdf:a['pdf']=pdf
    if retrieved_url:a['retrieved_url']=retrieved_url
    sources.append(a)
source('official-index','李宏毅歷年課程入口','歷年','course','https://speech.ee.ntu.edu.tw/~hylee/index.php','2017 秋季 ADL×MLDS 的歷年入口。')
source('fall2017-syllabus','ADL×MLDS 2017 秋季官方課表','2017','course','https://www.csie.ntu.edu.tw/~yvchen/f106-adl/syllabus.html','Lecture 5：10/30、11/2 兩版錄影、72 頁官稿與四篇指定閱讀。')
source('OYM7nBTHYKE','Gated RNN and Sequence Generation（10/30 週一）','2017','video','https://www.youtube.com/watch?v=OYM7nBTHYKE','李宏毅，完整 115:05；20 段 OpenAI Audio API 逐字稿、全部 20 秒候選幀與入文原幀。')
source('3e4yf5_XyRI','Gated RNN and Sequence Generation（11/2 週四）','2017','video','https://www.youtube.com/watch?v=3e4yf5_XyRI','李宏毅，完整 119:53；20 段逐字稿，保留現場下標更正、gate、query 與反向傳播問答。')
source('mlds2017-fall-171030-171102-attention-pdf','Gated RNN／Sequence Generation 官方投影片','2017','slides','https://www.csie.ntu.edu.tw/~yvchen/f106-adl/doc/171030+171102_Attention.pdf','72 頁全文與原圖；第 44–56 頁以官稿及原論文展開。','sources/pdf/mlds2017-fall-attention.pdf')
source('mlds2017-fall-1502-03044-pdf','Show, Attend and Tell: Neural Image Caption Generation with Visual Attention','2015','paper','https://arxiv.org/pdf/1502.03044.pdf','指定閱讀，實讀 PMLR 10 頁正式版；soft／hard attention、視覺 gate、訓練、圖像與結果。','sources/papers/autoregressive2017-showattend2015.pdf','https://proceedings.mlr.press/v37/xuc15.pdf')
source('mlds2017-fall-1502-08029-pdf','Describing Videos by Exploiting Temporal Structure','2015','paper','https://arxiv.org/pdf/1502.08029.pdf','指定閱讀，9 頁全文；local／global attention、3D 時序特徵、YouTube／M-VAD 表格。','sources/papers/autoregressive2017-temporal2015.pdf')
source('mlds2017-fall-wchan-icassp-2016-pdf','Listen, Attend and Spell','2015／2016','paper','http://williamchan.ca/papers/wchan-icassp-2016.pdf','課表指定 ICASSP 2016；本篇實讀 arXiv 1508.01211v2、16 頁作者預印本（2015-08-20）。本文 LAS 頁碼與表格均指該預印本。','sources/papers/asr2-las2020-chan2015.pdf','https://arxiv.org/pdf/1508.01211v2')
source('autoregressive2017-mixer2016','Sequence Level Training with Recurrent Neural Networks','2016','paper','https://arxiv.org/pdf/1511.06732','指定閱讀，16 頁全文；XENT、REINFORCE、MIXER 排程、baseline 與三項任務。','sources/papers/autoregressive2017-mixer2016.pdf')
source('gatedrnn2017-greff2015v1','LSTM: A Search Space Odyssey（2015v1）','2015','paper','https://arxiv.org/pdf/1503.04069v1','課堂 Figure 2 箱形圖和附錄 Figure 9 散點來源；核對第 2–6、8、13、16–18 頁。','sources/papers/gatedrnn2017-greff2015v1.pdf')
source('gatedrnn2017-greff2017','LSTM: A Search Space Odyssey（後續版本）','2017','paper','https://arxiv.org/pdf/1503.04069v2','第 1–10 頁；標準 peephole 公式與變體操作定義。','sources/papers/gatedrnn2017-greff2017.pdf')
source('gatedrnn2017-jozefowicz2015','An Empirical Exploration of Recurrent Network Architectures','2015','paper','https://proceedings.mlr.press/v37/jozefowicz15.pdf','9 頁全文；Table 1 accuracy、Table 3 NLL／PPL、forget bias 與 MUT gate 方向。','sources/papers/gatedrnn2017-jozefowicz2015.pdf')
source('gatedrnn2017-nas2017','Neural Architecture Search with Reinforcement Learning','2017','paper','https://arxiv.org/pdf/1611.01578v2','第 2–6、8–10、16 頁；controller、PTB reward、架構搜尋、max／sin 控制實驗。','sources/papers/gatedrnn2017-nas2017.pdf')
source('gatedrnn2017-cho2014','Learning Phrase Representations using RNN Encoder–Decoder','2014','paper','https://aclanthology.org/D14-1179.pdf','第 2–3 頁；GRU reset-before 與 z 保留舊狀態。','sources/papers/gatedrnn2017-cho2014.pdf')
source('autoregressive2017-scheduled2015','Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks','2015','paper','https://arxiv.org/pdf/1506.03099','9 頁全文；三個排程、COCO development、parsing 與 TIMIT 的差異。','sources/papers/autoregressive2017-scheduled2015.pdf')
source('attention2018-memory2015v5','End-To-End Memory Networks','2015','paper','https://arxiv.org/pdf/1503.08895v5','第 1–7、11 頁；key／value、多 hop、bAbI，Greg 的完整八句表與節錄權重。','sources/papers/attention2018-memory2015v5.pdf')
source('autoregressive2017-ham2016','Hierarchical Attention Model for Improved Machine Comprehension of Spoken Content','2016','paper','https://arxiv.org/pdf/1608.07775v3','本地 HAM 原文，7 頁全文；Child-Sum Tree-LSTM、片語記憶、多選閱讀理解與結果。','sources/papers/autoregressive2017-ham2016.pdf')
source('attention2018-ntm2014v2','Neural Turing Machines','2014','paper','https://arxiv.org/pdf/1410.5401v2','第 2–9 頁；controller、content／location addressing、erase／add 與循環 shift。','sources/papers/attention2018-ntm2014v2.pdf')
source('attention2018-memorylm2017','Recurrent Neural Network Based Language Modeling with Controllable External Memory','2017','paper','sources/papers/attention2018-memorylm2017.pdf','5 頁全文；可控外部記憶、讀寫公式、PTT／PTB 與 addressing 刪改表。','sources/papers/attention2018-memorylm2017.pdf')
source('attention2018-stack2015v4','Inferring Algorithmic Patterns with Stack-Augmented Recurrent Nets','2015','paper','https://arxiv.org/pdf/1503.01007v4','第 1–4 頁；PUSH／POP／NO-OP 的連續 stack 更新。','sources/papers/attention2018-stack2015v4.pdf')
source('fall2017-gated-notebook','Gated RNN、Attention、Beam 與 Reversal Notebook','2026','notebook','notebooks/20261121-fall2017-gated-attention.ipynb','40 參數 LSTM、30 參數 GRU、14 組算例、實際訓練 checkpoint、長序列失敗與 beam 改善。')

draft=dict(id='fall2017-gated-sequence-generation',title='Gated RNN 與 Attention（2017 秋）：記憶、讀取、生成與搜尋',subtitle='',topic='語音與語言',summary='從 LSTM 的四條分支走到會回頭讀來源的 decoder，保留原片的翻譯、圖片、影片、beam 與整句訓練例子，再實際訓練數字倒序模型，讀成功與漏字的 attention。',level='進階',minutes=260,prerequisites=['fall2017-rnn-language-modeling','backpropagation-2017-fall'],routes=['foundations','train-small-model','speech'],status='ready',updated='2026-11-21',order=98,keywords=['LSTM','GRU','peephole','attention','seq2seq','LAS','Memory Network','NTM','beam search','scheduled sampling','REINFORCE','MIXER'],related=['fall2017-rnn-language-modeling','fall2017-recursive-structure','gated-rnn-sequence-generation-2017','mlds2017-fall-a2-caption'],sources=sources,sections=S,exercises=Q)

destination=Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'gated-final-draft.json'
destination.write_text(json.dumps(draft,ensure_ascii=False,indent=2)+'\n','utf-8')
destination.with_name(P+'-author-content-map.json' if destination.name==P+'-draft.json' else 'gated-author-content-map.json').write_text(json.dumps(dict(prefix=P,sections=C,figures=F,counts=dict(sections=len(S),figures=len(F),unique_figures=len({x['src'] for x in F}),multiple_choice=len(Q),worked_solutions=28)),ensure_ascii=False,indent=2)+'\n','utf-8')
print(json.dumps(dict(path=str(destination),sections=len(S),figures=len(F),multiple_choice=len(Q),html_characters=sum(len(s['html']) for s in S)),ensure_ascii=False))
