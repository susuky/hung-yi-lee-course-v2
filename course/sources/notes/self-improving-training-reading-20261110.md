# 自我訓練上集完整閱讀與製作紀錄

日期：2026-11-10  
作者：learning_methods

## 本輪完成

- self-improving-training：23 節、14 題、21 張原片幀、2 張實算圖。
- test-time-entropy：20 節、12 題、9 張原片幀、2 張實算圖、1 張論文 Figure 2。
- 上集 s06mSAGN4gM 的 1,713 段創作者字幕（1.334–3822.618 秒）及 62 頁官方 PDF 全文已讀，兩篇共同覆蓋整片教學內容。
- 原課開頭的未來預測與部分生物比喻已讀；教學正文聚焦可定義、可實作的訊號與更新。
- 本片合計抽取並原尺寸查看 35 張幀，採用 30 張，淘汰 5 張未展開動畫或過密重複圖。完整逐張理由見同名 frame-review JSON。

## 來源

影片：sources/video/s06mSAGN4gM.mp4，3824 秒，1280×720。  
字幕：sources/transcripts/s06mSAGN4gM.zh-TW.json。  
字幕 SHA256：8434364a19350a075f1c6cc1dfe2dfc7eca45d460f596652ae8e680724009943。  
官方 PDF：sources/pdf/ml2026-self-improving.pdf，62 頁。  
PDF SHA256：0bf81bb4af728ed04c21e2811aa2f1cb0210c70d09d7c6ebb2acf3c3f77b4844。  
文字：sources/text/ml2026-self-improving.json。  
PDF 原頁圖：assets/slides/ml2026-self-improving/page-001.webp 至 page-062.webp。  
官方課表：https://speech.ee.ntu.edu.tw/~hylee/ml/2026-spring.php 。

## 完整閱讀分工

- 0–27 分：資料生成、蒸餾、reward 設計、門把案例、模型評分、多數決與內在訊號，接入 training。
- 約27–44:55：entropy、測試時更新、自回歸完整梯度、Whisper 實驗，接入 entropy。
- 約44:55–63:44：Absolute Zero、R-Zero、SPICE/R-Few、PostTrainBench、weak-to-strong、自動研究與 agent 組成，接入 training。
- 全文閱讀的字幕分段與 PDF 頁段由 sources/notes/self-improving-reading-checkpoint-20261110.json 保留；該早期 checkpoint 的圖數是中途狀態，採用清單以本次 frame-review 為準。

## 追加的第一手方法閱讀

- Absolute Zero 2505.03335v1：第2–8頁，三元組、程式驗證、proposer reward、實際採樣和角色切換。
- R-Zero 2508.05004v1：第1–10頁，完整方法與 Table4；Table4 在 §5.2。每輪200題以 GPT-4o 參照答案評 pseudo-label。
- URLVR 2603.08660v1：第1–4、12–14頁，確認 Qwen3-1.7B-Base、DAPO、AIME/AMC、32份答案的平均正確率。
- PostTrainBench 2603.08640v1：第1–4頁，10小時/1H100、4×7設定與 Figure3 trace。
- SPICE 2510.24684v1、R-Few 2512.02472v1：各第1–3頁，文件資訊差及少量 anchors 的加入位置。
- OpenAI 官方 weak-to-strong PDF：瀏覽器第1–4頁範圍、lines0–173；設定與 Figure2 四組模型比較。
- Anthropic Automated Weak-to-Strong Researcher：官方文章 lines0–345，讀取環境、PGR、平行研究、方法案例與評分介面。正文只採流程與指標設定。
- 上述 arXiv 檔都存 sources/papers/self-improving-{ID}.pdf 與 -text.json；未讀頁數保持未覆蓋，來源不標整篇全文讀完。

## 原幀與文字的校正

- 2930秒：圖的列是題集、欄是 Solver；已按圖修正正文比較方向。
- 2990秒：4B 42.58→49.07→46.52 歸屬課程延伸曲線，與 v1 論文已讀表格各依實際範圍標示。
- 3290秒：原紀錄 203178筆、2epochs、batch4，後改20000筆、1epoch、batch8；本篇20倍更新數算例另明訂兩者 batch8。
- 3655秒：弱教師、naive student、best student、strong groundtruth 各自角色已說明；PGR分母寫出參照條件。
- 2545/2620秒及 EM-tok-b 的校正詳見 entropy 閱讀紀錄。

## 可重跑實驗

指令：
.qa/torch-env/Scripts/python.exe experiments/self_improving_training_examples.py

程式：274 行，SHA256 a04775ef49f91d45a4cd5801e75487606f29cd6bac92e5c3e94552f962b703cf。  
結果：experiments/output/self-improving-training/results.json，1206 行，SHA256 54f59b9afc122d0e6eae23974bb19a71459c3fa774fd7c0065ac0b18d72864c4。  
原 process c6a8ef8e235f4e9a99bfdf9a4a7bfcac，exit 0，輸出讀完 cursor172。  
完整結果語義組已讀；讀取 process327b8c421e6043f7b388e6aaddd052f5，exit0，cursor20873。  
38項檢查全過：真實5種程式執行、40/81/243不交疊輸入、26個輪次分布、精確MLE、門把256條序列、potential望遠鏡消去、AZ二項期望、三種程式推理及R-Zero訊號。  
兩張實算圖 filtered-program-policy、proposer-difficulty 均已原尺寸查看。

## 交叉覆核與正式檔

Root 完整讀23節14題、274行helper、1206行結果的全部語義組；38 checks 與推導通過，並實看3290秒原幀。  
Root 提出的 Table4章節、2930矩陣方向與圖說「最右欄」三項修正已完成。  
正式檔 content/lessons/self-improving-training.json。  
正式 SHA256 07d71f14fbe34a8f402e8622c4e2a66c98273f58cc2ab0e6351b62aa79dbec3c。  
HTML/KaTeX/引用：105式、23圖、74引用，0問題。  
報告 .qa/self-improving-training-render-check-20261110.json。  
公式檔 .qa/self-improving-training-scoped-formulas.json，SHA256 ebd4aab63325c0f8cd144be29fde53c115b0dc728ac2894036778446b794ef37。  
formal render processd464141fd3804fde9a307ddc1c5fac6f，exit0，cursor585，輸出已讀完。  
站點路線、共享 catalog/index、瀏覽器整合由 root 處理。
