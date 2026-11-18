# MAML 2019 作者交接

## 已固定的稿件
- lesson_id：maml-2019
- 草稿：sources/notes/20261115-twentysixth-maml2019-lesson.json
- 8 份 parts：sources/notes/20261115-twentysixth-maml2019-part01.json 至 part08.json
- 題庫：20261115-twentysixth-maml2019-exercises.json、20261115-twentysixth-maml2019-open-exercises.json
- 80 節：74 內容、6 組開放題；24 選擇題、48 開放題與完整解答。
- 73 張正文圖：50 張原片、18 張實算、5 張官方／TA。全部以原尺寸逐張檢視。
- 102 組數式 KaTeX 零錯／零警告；221 次本機引用有效；parts、題目與圖說 manifest 已同步。

## 完整來源
- 九片原始影片共約 71.93 分鐘；155 段全片 ASR、87 段局部補轉錄均讀完。原片為640×480，2019-04-25公開，錄影日期未由metadata確認。
- 官方 Meta1(v6)：34 PDF、34 PPT、11 notes 全讀。PDF沿用 ml2020-meta1-v6 快取；官方URL是2019課程，PPT為本次2019原檔。
- 五份原論文／附錄共49頁：MAML10、supp3、Reptile v3 15、MetaNMT10、MAML++v3 11，全頁讀完。
- 2020 HW13：12 PDF／12 PPT、兩份原Notebook25+29格；分類tutorial11張＋1note；TA Meta Learning and More56頁，全讀。
- Finn data_generator.py174行全讀；現有meta-learning講義28節已讀並比對錄影／版面，確認2019為獨立錄影。
- 完整路徑與逐頁讀記：20261115-twentysixth-maml2019-reading.json；採用圖：20261115-twentysixth-maml2019-selected-assets.json；原尺寸紀錄：20261115-twentysixth-maml2019-native-review.json。
- 課程年度：2019這一列搭配HW6 RNN；本文的MAML實作題是2020 HW13延伸。

## 已執行實驗與 Notebook
- experiments/maml_sine2019.py：1→40→40→1 ReLU，1761參數，完整MAML／FOMAML／兩步Reptile／共同訓練。
- 主實驗12模型、36000次outer Adam；Notebook新seed73四模型、12000次，總16模型／48000次。
- output：experiments/output/maml-2019/，所有任務、參數、外梯度、Adam狀態、496個驗證停點與selected/final適應結果保留。
- experiments/maml_sine2019_mechanisms.py：十參數tanh、Taylor、梯度對齊、五步Adagrad累積量、六狀態多步損失、ReLU Hessian與相位平均。
- Notebook：notebooks/20261115-maml2019.ipynb，43格／21code全部執行，15PNG全native。執行紀錄：20261115-twentysixth-maml2019-notebook-run.json。
- 最小數據入口：20261115-twentysixth-maml2019-peer-data-guide.md。主訓練與Notebook維持既有完成輸出。

## 已完成的獨立核對
- Transfer數值：20261115-twentysixth-maml2019-peer-numerical.json/.md，195068組／335472438值，全部通過；48,000外更新、496停點與機制重算。
- 10處float32差異另存20261115-twentysixth-maml2019-peer-precision-resolution.json；獨立Torch同算序重播差0，手寫NumPy梯度在相同activation最大差3.82e−6。
- Sequence TA來源：20261115-twentysixth-maml2019-ta-independent-review.json/.md，79PDF頁／23PPT／1note、meta1全25格、80張native；part07十節claim check通過。
- Transfer HW13／MAML++：20261115-twentysixth-hw13-maml-plus-independent-review.json/.md。
- 完整正文／來源／圖與Notebook互審接交Sequence；production仍in_progress、reviewed:false。

## 正文保留的結果與來源修正
- 一步測試MSE：MAML1.7682、FO3.0230、Reptile3.6258、共同訓練4.1271。共同訓練選定100／100／0步；完整3000更新仍保留。
- 新seed73 MAML較弱，一步2.6869；保留不理想曲線與全部結果。
- 原MAML正弦波相位半圈、Finn程式sin(x-phase)，與本篇完整週期明確對照。
- 官方p24二階偏導分子、MAML Eq3與tutorial p6的NLL負號、Reptile p7文字的對齊符號均按原式核對。
- MetaNMT課堂曲線是Figure4資料量圖；Figure3微調部位與Table2來源語言數分開說明。
- HW13原meta1的測試MAML SGD .001、pretrain Adam狀態延續、cell19更新前loss與cell24互動加線狀態都保留。
- BN affine逐步更新、MAML++按步BNWB與BNRS分開寫；旋轉前後切類別的差異列明。


## 全篇互審完成

2026-11-15T22:44:46.355282+00:00：/root/resume_sequence_labeling18 完成全文、來源、題解、73 正文圖及 15 Notebook PNG 的獨立互審。canonical：20261115-twentysixth-maml2019-peer-review.json。102 式 KaTeX、222 本機引用及 80 節 parts 同步通過；數值互審 195,068 組／335,472,438 值通過。首題答案索引 2。正文三張任務圖與 Notebook cell39 已局部重繪，0 次新增訓練。
