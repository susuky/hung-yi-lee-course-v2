# ML2021 HW4 Speaker Identification 來源閱讀紀錄

## 本篇範圍

- 講義：content/lessons/speaker-identification-workshop.json。
- 官方課表：https://speech.ee.ntu.edu.tw/~hylee/ml/2021-spring.php；Homework 項目 ml2021-spring-t01-r007，Self-Attention，黃子賢、林政豪。
- 既有 speech-representation 全文核對後，確認它整理 2025 語音表示，未包含這份 HW4 的資料與訓練流程。本篇補上這份歷年助教作業。
- 原始中文影片：https://www.youtube.com/watch?v=EPerg2UnGaI；1920×1080，來源 format 137+140，實際長度 1522.718186 秒。
- PDF：https://speech.ee.ntu.edu.tw/~hylee/ml/ml2021-course-data/hw/HW04/HW04.pdf。
- Notebook：https://colab.research.google.com/github/ga642381/ML2021-Spring/blob/main/HW04/HW04.ipynb；raw https://raw.githubusercontent.com/ga642381/ML2021-Spring/main/HW04/HW04.ipynb。

## 完整音訊與字幕

sources/transcripts/EPerg2UnGaI.asr.json 的 663 段已逐段全文讀完。完整音訊以 faster-whisper small / int8 / CPU threads=2，非 batch、無 initial prompt、condition_on_previous_text=False、vad_filter=False 轉錄，處理耗時 395.4 秒。閱讀分段為 cues 0–229、230–449、450–662，所有時間與內容均輸出後逐段閱讀。

原始第 662 號 cue（0-based）起於 1522.62、終於 1524.62，出現字幕署名；其終點超出原片 1522.718。另以 1514–1522.718 的 8.718 秒音訊、VAD=True、相同 small 模型局部重讀，只取得 1516.38–1520.30 的結束語。原轉錄保留，該署名 cue 標記排除。重讀結果：sources/transcripts/EPerg2UnGaI.asr-tail-recheck.json。最後幾秒仍有背景音，紀錄不把它寫成數位靜音。

| 時段 | 已讀內容與正文對應 |
| --- | --- |
| 0:00–1:15 | HW4 目的、self-attention 與 Transformer，整句分類入口 |
| 1:15–2:08 | HW2 音素與 HW4 說話者任務、VoxCeleb 600 類、69,438 / 6,000 |
| 2:08–4:35 | mel-spectrogram、40 維、三個 JSON 與 pt、metadata 欄位 |
| 4:35–5:04 | 不同句長與隨機連續 segmentation |
| 5:04–8:19 | Simple／Medium／Hard、改模型維度／head／分類層、Conformer |
| 8:19–10:52 | 計分、CSV、截止與程式打包、bonus、各來源連結 |
| 10:52–13:48 | self-attentive pooling、Conformer 圖、AM-Softmax |
| 13:48–15:19 | 原作業規則、提問方式、投影片結束 |
| 15:19–17:34 | 資料下載、Dataset、128 切窗、短句分支 |
| 17:34–18:35 | collate、padding、90/10 split、DataLoader |
| 18:35–20:25 | prenet、encoder、head、FFN、分類層、transpose、mean |
| 20:25–22:18 | warmup/cosine、model_fn、cross entropy、validation |
| 22:18–23:43 | config、AdamW、scheduler、訓練 iterator |
| 23:43–25:22.718 | 完整句推論、batch size 1、模型路徑、CSV 與結束語 |

口語的作業名、VoxCeleb、mel-spectrogram、head、Conformer、cosine、utterance 等 ASR 誤字，以畫面、PDF 與 notebook 對照還原。影片提到截止「凌晨」，正文採官方 PDF 明列的 2021/04/16 23:59 (UTC+8)。原口語把減 head 與模型複雜度相連；正文用實際層維度區分參數量與 score 份數。Conformer 的區塊順序按第一手論文與圖核對。

## PDF 26 / 26 頁

sources/pdf/ml2021-hw04.pdf，822,986 bytes；文字 sources/text/ml2021-hw04.json；26 頁全文已讀。

1–3：封面、outline、任務；4–5：音素／說話者任務；6：資料量；7：特徵前處理；8：資料格式；9–10：句長與切片；11–14：範例、三種 baseline；15：計分；16：CSV；17：截止；18：bonus；19–20：打包；21：來源連結；22–24：pooling／Conformer／AM-Softmax；25：作業規則；26：提問管道。

p7、9、10、22、23、24 另以原尺寸渲染圖逐張查看。圖的箭頭、紅框、時間軸、Conv 子模組與 AM 邊界皆對上正文。

## Notebook 23 / 23 cells

sources/code/ml2021-hw04.ipynb，26,442 bytes；sources/code/ml2021-hw04-source.txt 全 596 行已讀，含所有 Markdown、code 與保存輸出。

| Cells | 已讀內容 |
| --- | --- |
| 0–4 | 任務、下載連結、資料與 baseline 說明 |
| 5 | myDataset，speaker2id，128-frame random crop，短句保留 |
| 6–7 | collate -20、90/10 random_split、train/valid drop_last |
| 8–9 | Classifier：40→80、單 encoder、2 heads、FFN256、mean、600 logits |
| 10–11 | warmup cosine LambdaLR |
| 12–13 | model_fn：raw logits、CrossEntropyLoss、argmax accuracy |
| 14–15 | valid：eval/no_grad、batch 平均、train 恢復 |
| 16–18 | config、70,000 steps、AdamW、scheduler、最佳狀態與存檔 |
| 19–20 | InferenceDataset：整句特徵與 stack |
| 21–22 | 推論 batch=1，mapping id2speaker，Id/Category CSV |

## 真實資料：ZIP Range 讀取

官方 notebook 的新版 Drive 檔：
https://drive.google.com/file/d/1gaFy8RaQVUEXo2n0peCBR5gYKCB-mNHc/view。

中央目錄顯示原 ZIP 8,151,360,511 bytes、75,447 entries。17 次有界 HTTP Range 下載共 11,347,531 bytes，只取中央目錄、metadata.json、mapping.json、testdata.json 與兩個 pt。過程紀錄 sources/notes/catalog-speaker-mini-data-acquisition.json，保存於 sources/data/ml2021-hw04-mini/。

- metadata：69,438 訓練句、600 位說話者、每框40維；句長 min/median/max=96/584/11,682。只有1句短於128，沒有句子恰好128。每人句數35–992。
- testdata：6,000 句；長度 min/median/max=158/583/7,676。第一筆長2112、第二筆586。
- mapping：0–599完整，speaker2id/id2speaker雙向一致。
- 檔名：train/valid不重疊、train/test不重疊、測試檔名無重複。
- 真實短句 uttr-f71b58229faf4c808b634b2512ed3e42.pt：96×40，id11060，label502。
- 真實中位長句 uttr-38584df05c284f36bdc2715fa68e99a4.pt：584×40，id10926，label430。
- 種子2021逐句切分：train62,494句/600人，valid6,944句/598人。正文直接寫598，並說明按說話者分層的替代切法。

## 原幀

sources/frames/EPerg2UnGaI.json 有55個候選原幀；正文採21張。作者與 math_lessons 均逐張全尺寸查看，本文圖說依實際畫面撰寫：

105、120、150、240、300、420、540、660、720、780、1050、1080、1110、1140、1200、1230、1320、1380、1410、1470、1508 秒。

assets/frames/EPerg2UnGaI/frame-XXXXXX.webp。每張都有可放大連結、具體圖說與原片時間連結。1508是推論設定入口；1470是InferenceDataset與stack；1410是loss/optimizer/scheduler與iterator，圖說沒有把它寫成未顯示的best_state保存程式。

## CPU 實驗

命令：.qa\torch-env\Scripts\python.exe experiments/speaker_identification_workshop.py --threads 2。

experiments/speaker_identification_workshop.py 共437行；直接從官方notebook cells5、7、9、11、13、20取AST定義，再與修正版對照。PyTorch2.15.0+cpu，兩筆真實特徵，隨機初始權重，一次小batch更新。結果 experiments/output/speaker-identification-workshop/checks.json、predictions-mini.csv，process 754b96dc2c0c4a8aa5f3e5c48b17595d exit0，4435bytes輸出全讀。

- 原labels shape(2)、int64；輸出(2,600)。
- nhead2/1總參數均125896，MHA投影25920；原dropout=0引數未傳入，encoder實際.1；修正版0。
- 同一96-frame真實短句solo vs128-frame batch：無mask/mean .2234627455；attention mask/rawmean .1149171516；attention mask/有效音框mean 1.1920929e−7。
- 原eval模型任意換序96音框，logit最大差5.9604645e−8。
- 同一584-frame特徵三次random crop起點428/206/439；固定center為228，重讀完全相同。
- best_state_dict原參照在一次更新後最大權重變化.0134158507；deepcopy為0。
- weighted mean toy(.25,.75,0)→(2.5,1.5)；實際attentionpool有效權重和1、padding權重0。
- AM cosine[.8,.6]、s10/m.3：無target margin logits[8,6]，有margin[5,6]；CE .126928/1.313262。
- LambdaLR初始lr0；第一次optimizer更新權重變化0，第一次scheduler.step後lr1e−6。
- mini_train loss6.604606、更新後同兩例eval loss6.567370、兩者accuracy0；正文明寫同樣兩例的流程驗證。
- 倒序預測依expected_paths還原，重複檔名會被拒絕。CSV兩欄為檔名與說話者名稱。

Learning_methods另以獨立計算核對metadata/切分，發現valid缺id10869與id11215；另以相同權重測nhead2→1載入成功但logits變化，結果 .qa/learning-methods-hw4-independent-checks-20261110.json。正文因此把model_config隨checkpoint保存。

## 補充第一手來源

- Zhu等，Self-Attentive Speaker Embeddings，https://www.isca-archive.org/interspeech_2018/zhu18_interspeech.pdf：摘要、§2.1–2.2、Eq1–3，ReLU scoring、時間softmax、單／多頭、mean/std與diversity。
- Conformer，https://arxiv.org/html/2005.08100v1：§2.1–2.4、Figure1–4，relative position、FFN半步、attention、conv、LayerNorm。
- AM-Softmax，https://arxiv.org/html/1801.05599v4：§3.1 Eq4–6、§3.2.1–3.2.2，normalization、scale、target cosine margin。
- PyTorch2.15 TransformerEncoderLayer／MultiheadAttention／Module.state_dict官方介面與文件，核對batch_first、True為padding與淺複製。

## 交叉覆核

root、learning_methods、math_lessons 已全文讀完最終 ready 稿，19節/21幀/12題與實驗程式、數值均通過，沒有未結事項。各項來源與獨立覆核範圍記錄於：

- .qa/root-speaker-content-review-20261110.json。
- .qa/learning-methods-hw4-review-20261110.json。
- .qa/learning-methods-hw4-independent-checks-20261110.json。
- sources/notes/math-cross-speaker-identification-20261110.md。

修訂包含正確站內ID、paper來源類型、12題正確選項分散、尾批略過30句、QK/AV各80T² MAC/合計160T²、mel圖方位、AM扣margin與完整caller/forward接法、歷年規則收進details、來源下載細節移至此紀錄。已通過的437行helper與數值沒有改動。

最終 .qa/speaker-identification-reference-math-audit.json 通過：19節、80個HTML引用、4個來源路徑、68個KaTeX公式；缺失連結、related/prerequisite ID、控制字元、損壞escape、HTML公式保留與KaTeX錯誤均為0。實際使用專案vendor KaTeX，throwOnError=True。
