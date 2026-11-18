# 20261114 PLM 2022 TA：來源閱讀與互審交接

- Lesson ID：`plm-efficient-adaptation-ta-2022`
- 獨立稿：`sources/additions/20261114-plm-efficient-adaptation-ta-2022.json`
- 38 節、45 題、51 張採用原片幀。
- 所屬官網項目：`ml2022-spring-t01-r008`，影片 `NzElV8jTNmw`。此課表列有其他影片，本批只完成這支 TA 來源；不將整列標為 complete。
- 本批未改共用 build、UI、routes、catalog 或 manifest。

## 完整來源

官網： https://speech.ee.ntu.edu.tw/~hylee/ml/2022-spring.php
影片： https://www.youtube.com/watch?v=NzElV8jTNmw
官方 PDF： https://speech.ee.ntu.edu.tw/~hylee/ml/ml2022-course-data/PLM.pdf

GPU ASR：`sources/transcripts/NzElV8jTNmw.asr.json`，CUDA float16 medium、172 段，0.18–4928.46 秒，完整依序閱讀（1–44、45–88、89–132、133–172）。
官方 PDF：`sources/pdf/ml2022-plm.pdf`，120 頁，全頁文字依序讀完（1–40、41–80、81–120）；完整文字 `sources/text/ml2022-plm.json`。PDF 實體頁碼與影片顯示頁碼不同。

ASR 是語音辨識結果；BERT、LM-BFF、LoRA、prefix、verbalizer 等專名依官方 PDF 校正。約1235–1265秒，講者修正 NLI 圖上的答案；正文 Mary likes/hates pie 例子採 no / contradiction。影片沒有可用公開字幕，ASR 完成後完整閱讀，正文不直接貼逐字稿。

## 主要核對與教學決定

1. 前段 prompt-based fine-tuning 會更新 PLM；後段 Soft Prompt 固定 PLM、更新入口向量。以可訓練參數解釋命名。
2. LM-BFF K=16 是 per class，dev 與 train 等量。三類即48+48。
3. PET 先合併類別 logits，再用 T=2 softmax。算例並列另一種先 softmax 再平均的運算結果。
4. ALBERT 同時有 embedding factorization 與跨層 sharing；數值算例計算23,040,000→3,938,304，並以同一函數重複三次顯示儲存與執行深度。
5. Adapter 的原論文會更新 LayerNorm；本講義統一參數帳本明定 LN 凍結、head 計入。
6. 原片以 FFN 展開示範 LoRA；原論文主要 attention 選位。合併公式逐線性層使用，alpha/r保留。
7. Prefix 的原 token 權重也受共同 softmax 分母影響，使用 h'=(1-lambda)h+lambda*h_prefix，delta=lambda*(h_prefix-h)。
8. Prefix 訓練 MLP 與部署展開 K/V 分別說明。
9. PEFT 統一算例明定 d768、f3072、L12、3類head、Adapter r16、LoRA r4、prefix/soft prompt n20、100任務、float32、十進位MB。
10. BERxiT 原表 RTE 70.1 的95%約66.6；節省33%層數對24層約16.08。ALT表與LTE是不同實驗設定，正文先講出口規則，再明列Table2是confidence+Alternating。
11. LTE 為跨層共用sigmoid，分類目標為是否答對，迴歸目標1−tanh(abs error)，MSE訓練。
12. 早退六筆軌跡明示為本講義手工設計算例，沒有稱為模型benchmark。動態active batch與回填索引放在實作節。

## 原論文閱讀

- LM-BFF：本機PDF第3頁全文；官方網頁PDF Figure1、§6示範抽樣與Table3。
- PET：官方PDF §3.2–3.3全文。
- T0：本機PDF第3–5頁全文。
- ALBERT：官方arXiv HTML §3.1 embedding factorization / cross-layer sharing全文。
- Houlsby Adapter：本機PDF第2–3頁全文。
- LoRA：本機PDF第4–5頁全文。
- Prefix-Tuning：本機PDF第4–5頁全文。
- Soft Prompt：本機PDF第6–8頁全文，Table1及MRQA/SQuAD dev選擇條件。
- Adapter Effectiveness：本機PDF第3–4頁全文，Table1及評估指標。
- BERxiT：官方PDF §3–4全文、§5.1、§5.3、Table2。表格與原片逐項對照。

## 實際執行

- `python experiments/20261114_plm_efficiency_lab.py`：exit 0；結果寫入 `experiments/20261114_plm_efficiency_results.json`。
- `notebooks/20261114-plm-efficient-adaptation.ipynb`：9 個 code cells 按順序以同一 Python namespace 執行，stdout 保存回 Notebook，19 個 cells。
- Adapter原例輸出[2,-1,3,0]；改bias後[1,-1,4,-.5]。
- LoRA 分開與合併輸出[-1,2,-1.5]，最大差0。
- Prefix 原輸出5、新輸出7.5；prefix value改0後2.5。
- 100任務LoRA含共用基底588.3788 MB；Adapter684.3788；Soft Prompt447.0668。
- 早退門檻.7：5/6、平均2層；.95：6/6、平均19/6層。
- 51張引用圖片均存在、原尺寸640×360；45題答案索引合法、JSON可解析。

## 圖幀實看紀錄

影片成功取得 progressive MP4，原尺寸640×360。抽取61張候選、檢視7張contact sheets，以下51張全數逐張原尺寸開啟檢視。保留演算法的分階段畫面；表格小字在正文另轉HTML表格。原片圖說帶時間連結，alt說明機制，各圖設定width/height及lazy。

| 秒 | 講義節 ID | 原幀 |
| --- | --- | --- |
| 225 | language-model | assets/frames/NzElV8jTNmw/frame-000225.webp |
| 350 | language-model | assets/frames/NzElV8jTNmw/frame-000350.webp |
| 450 | language-model | assets/frames/NzElV8jTNmw/frame-000450.webp |
| 526 | masked-lm | assets/frames/NzElV8jTNmw/frame-000526.webp |
| 620 | masked-lm | assets/frames/NzElV8jTNmw/frame-000620.webp |
| 708 | standard-ft | assets/frames/NzElV8jTNmw/frame-000708.webp |
| 928 | three-budgets | assets/frames/NzElV8jTNmw/frame-000928.webp |
| 1047 | three-budgets | assets/frames/NzElV8jTNmw/frame-001047.webp |
| 1075 | three-budgets | assets/frames/NzElV8jTNmw/frame-001075.webp |
| 1238 | prompt-nli | assets/frames/NzElV8jTNmw/frame-001238.webp |
| 1342 | prompt-nli | assets/frames/NzElV8jTNmw/frame-001342.webp |
| 1387 | verbalizer | assets/frames/NzElV8jTNmw/frame-001387.webp |
| 1452 | verbalizer | assets/frames/NzElV8jTNmw/frame-001452.webp |
| 1518 | why-prompt | assets/frames/NzElV8jTNmw/frame-001518.webp |
| 1570 | why-prompt | assets/frames/NzElV8jTNmw/frame-001570.webp |
| 1798 | lmbff | assets/frames/NzElV8jTNmw/frame-001798.webp |
| 1830 | lmbff | assets/frames/NzElV8jTNmw/frame-001830.webp |
| 1886 | fewshot-budget | assets/frames/NzElV8jTNmw/frame-001886.webp |
| 2073 | pet-flow | assets/frames/NzElV8jTNmw/frame-002073.webp |
| 2134 | pet-flow | assets/frames/NzElV8jTNmw/frame-002134.webp |
| 2170 | pet-flow | assets/frames/NzElV8jTNmw/frame-002170.webp |
| 2417 | t0 | assets/frames/NzElV8jTNmw/frame-002417.webp |
| 2452 | t0 | assets/frames/NzElV8jTNmw/frame-002452.webp |
| 2495 | read-t0 | assets/frames/NzElV8jTNmw/frame-002495.webp |
| 2678 | smaller-base | assets/frames/NzElV8jTNmw/frame-002678.webp |
| 2734 | smaller-base | assets/frames/NzElV8jTNmw/frame-002734.webp |
| 2790 | shared-base | assets/frames/NzElV8jTNmw/frame-002790.webp |
| 2875 | shared-base | assets/frames/NzElV8jTNmw/frame-002875.webp |
| 3001 | adapter-mechanism | assets/frames/NzElV8jTNmw/frame-003001.webp |
| 3052 | adapter-mechanism | assets/frames/NzElV8jTNmw/frame-003052.webp |
| 3098 | adapter-numbers | assets/frames/NzElV8jTNmw/frame-003098.webp |
| 3185 | lora-placement | assets/frames/NzElV8jTNmw/frame-003185.webp |
| 3247 | lora-placement | assets/frames/NzElV8jTNmw/frame-003247.webp |
| 3293 | lora-numbers | assets/frames/NzElV8jTNmw/frame-003293.webp |
| 3350 | lora-numbers | assets/frames/NzElV8jTNmw/frame-003350.webp |
| 3590 | prefix-start | assets/frames/NzElV8jTNmw/frame-003590.webp |
| 3652 | prefix-start | assets/frames/NzElV8jTNmw/frame-003652.webp |
| 3737 | prefix-normalizer | assets/frames/NzElV8jTNmw/frame-003737.webp |
| 3796 | prefix-normalizer | assets/frames/NzElV8jTNmw/frame-003796.webp |
| 3838 | prefix-storage | assets/frames/NzElV8jTNmw/frame-003838.webp |
| 3908 | soft-prompt | assets/frames/NzElV8jTNmw/frame-003908.webp |
| 3942 | soft-prompt | assets/frames/NzElV8jTNmw/frame-003942.webp |
| 3992 | soft-prompt | assets/frames/NzElV8jTNmw/frame-003992.webp |
| 4040 | parameter-table | assets/frames/NzElV8jTNmw/frame-004040.webp |
| 4237 | read-peft-results | assets/frames/NzElV8jTNmw/frame-004237.webp |
| 4320 | read-peft-results | assets/frames/NzElV8jTNmw/frame-004320.webp |
| 4396 | early-exit-heads | assets/frames/NzElV8jTNmw/frame-004396.webp |
| 4446 | early-exit-heads | assets/frames/NzElV8jTNmw/frame-004446.webp |
| 4485 | exit-rule | assets/frames/NzElV8jTNmw/frame-004485.webp |
| 4514 | exit-table | assets/frames/NzElV8jTNmw/frame-004514.webp |
| 4548 | exit-table | assets/frames/NzElV8jTNmw/frame-004548.webp |

## Web guidance

已完整讀 modern-web-guidance skill，執行 CLI search「accessible content images」，retrieve html、accessibility、optimize-image-priority，完整閱讀1094行指引。
本稿套用 figure/figcaption、資訊性alt、圖片width/height、below-fold lazy；表格caption/th scope，table-scroll keyboard region；code pre可鍵盤聚焦。沒有新增前端依賴。

## Gate

Author read / frame review / numeric execution 已完成；lesson仍為draft，production仍in_progress。等待另一代理互審及root整合後的既有UI gate，再由root推進ready與production.complete。

## 獨立審查回覆

root 已全文閱讀38節、45題及七組結果，確認主要計數、LoRA與Prefix推導、BERxiT分數/層數與confidence/LTE區分正確。依回饋將讀者summary改為學習內容；數量保留本製作紀錄。官方PyTorch stable URL本輪實開後redirect至2.15，已讀requires_grad/Grad Modes/No-grad Mode。等待root正式peer review檔與UI整合。
