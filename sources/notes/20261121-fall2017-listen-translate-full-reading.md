# Listen and Translate：來源閱讀路線

## 從正式作業開始

2017 Fall 原課表的 Listen and Translate 列連到 14 頁投影片與討論頁。本列以投影片提供技術內容，沒有列錄影。

- [原課表](https://speech.ee.ntu.edu.tw/~tlkagk/courses_ML17_2.html)
- [官方投影片](https://docs.google.com/presentation/d/1dz4c0CQPBC1CJ7Iy7pcop0L8Ko0EdT0qyqNz1sK_WQo/edit#slide=id.p3)
- [本地 PDF](../pdf/20261120-ml2017fall-final-asr-translation.pdf)
- [本地 PPTX](../pptx/ml2017-fall-final-asr-translation.pptx)
- [原稿文字與超連結](../text/ml2017-fall-final-asr-translation-pptx.json)

14 頁全文與原圖均已讀，PPTX 的 14 頁附註皆為空。第 2 頁定義台語聲音與四個中文選項；第 3 頁連到 MFCC；第 4、5 頁分別是 seq2seq 與向量配對；第 6、7 頁提供參考與 fastText/OOV；第 8–12 頁說明資料、答案格式與 accuracy；第 13、14 頁保存當時的課務與 Q&A 收尾。

[官方討論入口](https://www.facebook.com/notes/machine-learning-2017-fall/final-listen-and-translate/453217415079741/) 的本次公開回應只有 Facebook 文字；本篇的討論與例子依投影片、具名原典和實際資料展開。

## 聲音到 MFCC

- 原始指定檔：[DSP 2017 7.0.pptx](http://speech.ee.ntu.edu.tw/DSP2017Autumn/Slides/7.0.pptx)，實際由同路徑 HTTPS 取得。
- [PowerPoint 匯出的 PDF](../pdf/listentranslate2017-dsp-mfcc.pdf)
- [PPTX](../pptx/listentranslate2017-dsp-mfcc.pptx)
- [50 頁逐頁文字](../text/listentranslate2017-dsp-mfcc.json)

本次完整讀 50 頁文字與全部 contact 頁圖；入文第 3、9、18、20、23、29、32、37、44、47、49 頁均另以原尺寸閱讀，第 46 頁也另作原圖核對。PPTX 有兩個只含頁碼的附註，實質附註為零。

| 頁碼 | 讀這裡可以接起什麼 |
|---|---|
| 2–14 | 激發、音高、諧波、聲道共振、時域卷積、頻譜與 spectrogram |
| 15–19 | LPC 的 all-pole 聲道模型與語音編碼 |
| 20–30 | 預強調、窗長／位移、Hamming 的主瓣旁瓣取捨、FFT |
| 31–33 | Mel 尺度與聽覺臨界頻帶 |
| 35–37 | log 能量、cosine transform、降低頻帶相關的動機 |
| 38–43 | 流程回顧與 log 頻譜的加法結構 |
| 44–47 | delta 的局部斜率、端點、穩定通道與 CMN |
| 48–50 | 端點偵測、漏收語音與收進安靜的取捨；最後一頁參考書目 |

原流程圖將最後轉換標成 IDFT，第 37 頁展開 cosine transform。本實作採 Kaldi 的正交 DCT-II：零起算索引用 m+1/2，第 0 列另外縮放。第 44 頁 delta 式印 c[t−m]；本篇沿 Kaldi 使用 c[t+m]，讓遞增序列產生正斜率。相關原圖、主式與可執行對照都留在講義。

## Kaldi：逐步對到實作

| 原始來源 | 本次實讀範圍 |
|---|---|
| [feature-mfcc.h](https://kaldi-asr.org/doc/feature-mfcc_8h_source.html) | MfccOptions 全段：頻帶數、cepstra 數、energy 與 liftering 選項 |
| [feature-mfcc.cc](https://kaldi-asr.org/doc/feature-mfcc_8cc_source.html) | MfccComputer::Compute 全段：FFT、power、Mel、log、DCT、lifter、energy |
| [matrix-functions.cc](https://kaldi-asr.org/doc/matrix-functions_8cc_source.html) | ComputeDctMatrix 第 592–608 行 |
| [feature-functions.cc](https://kaldi-asr.org/doc/feature-functions_8cc_source.html) | DeltaFeatures 建構與 Process，第 54–111 行 |
| [mel-computations.h](https://kaldi-asr.org/doc/mel-computations_8h_source.html) | MelScale／InverseMelScale，第 81–87 行 |
| [transform 文件](https://kaldi-asr.org/doc/transform.html) | Delta feature computation 段落 |

快取位於 sources/html/20261121-fall2017-listen-translate-full-kaldi-*。二階 delta 先合併係數再延伸原序列的邊界，和「對有限長一階結果再延伸」會在頭尾產生不同數字。

## seq2seq 與 fastText

[Sequence to Sequence Learning with Neural Networks](https://arxiv.org/abs/1409.3215)，Sutskever et al. 2014：

- [本地 PDF](../papers/autoregressive2017-seq2seq2014.pdf)
- 本篇讀 PDF 第 2–4 頁：encoder–decoder、條件機率、EOS、訓練與候選重評分。
- 原題圖的 RNN 在本實作具體化成單層 GRU；hidden 尺寸、bridge、optimizer 和 1,200 次更新是本篇固定的實驗設定。

[Enriching Word Vectors with Subword Information](https://aclanthology.org/Q17-1010/)，Bojanowski et al. 2017：

- [本地正式 TACL PDF](../papers/listentranslate2017-fasttext.pdf)
- 12 頁全文與全部 contact 圖已讀，PDF 第 3、5、7、10 頁另作原尺寸核對。
- 第 3–4 頁：片段向量相加、負取樣、字首／字尾、3–6 字元與完整詞。
- 第 5–8 頁：相似度／類比、OOV、稀少訓練資料、片段長度。
- 第 9–10 頁：語言模型實驗與片段貢獻分析；第 11–12 頁參考文獻。
- 論文的九語言實驗不包含中文。本題的原 token 是單一中文字元；本篇另外示範「你／妳」在 3–6 字元規則下的共享情形。

原題還連到 [RNN (v2)](http://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2016/Lecture/RNN%20(v2).pdf)。該課已有完整講義；本次重讀本地 [PDF](../pdf/ml2020-rnn-v2.pdf) 第 46–50、52–59、67–69、75、89 頁相關文字。第 6 頁的兩篇操作文章與 hinge blog 超連結保留在原 PPTX 文字紀錄；本篇推導依上述原典與實際程式。

## 原資料與這次實驗

[官方 data.zip](https://drive.google.com/open?id=1rqz_-uIrPyVee96H83hGo6KNy9UJt1uB) 共 2,657,231,368 bytes。本次讀取全部 45,036 筆 train 陣列、2,000 筆 test 陣列、所有 caption／候選與五個示範 WAV 格式。

[逐筆資料盤點](20261121-fall2017-listen-translate-full-data-audit.json) 保存來源與統計。投影片寫 39×time，實際陣列為 time×39；所有官方測試題的四個選項同字數。CSV 示圖使用 1 起算 ID、0–3 選項，與該頁 lowercase 字樣並列說明。

實作包保存 5,120 個不同完整 caption 群中各一筆聲音，以 4,096／512／512 切分；每四幀平均。normalization 只讀訓練 pooled frames，兩模型共用固定 1,200 批正例順序。

- [16 組全部中間值](../../assets/labs/listentranslate2017/numeric.json)
- [獨立數值重算](20261121-listentranslate2017-independent-numerics.json)：880 比較，817 數值、63 exact。
- [獨立實訓重算](20261121-listentranslate2017-independent-training.json)：1,459 比較，14,252,154 數值、1,551,323 exact；涵蓋原資料、首步、各 checkpoint、全部候選打分、CSV、輪替／零特徵與自由生成。
- [逐頁／段落映射](20261121-fall2017-listen-translate-full-coverage.json)
