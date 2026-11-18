# 2026 HW5：Finetuning without Forgetting 閱讀與製作紀錄

## 範圍

- 課程 ml2026-spring；課表項目 ml2026-spring-t02-r011；影片 HlSGih7bnrs。
- 獨立講義 finetuning-forgetting-workshop，連回既有 finetuning-forgetting、finetuning-workshop、continual-learning-workshop。
- 正文 32 節、24 題、22 來源。保留原始資料、實際輸出與完整重跑程式。

## 全文來源

原片 30:48.293，完整音訊以 faster-whisper small、CPU int8 轉成 779 段，三批讀完 0–239、240–479、480–778。專有名詞與數字逐段對照 24 頁官方 PDF 與 34 cells／349 行 notebook。最後 ASR 時間超過媒體 1.007 秒，保留 raw_end 並將結束時間對齊 1848.293 秒。

PDF 24 頁文字與連結完整讀取，3 張接觸表全部檢視，第13頁另看原尺寸。影片 54 張候選幀、7 張接觸表完整檢視，29 張原尺寸核對，正文使用 28 張原幀、PDF 第13頁及4張由真實資料繪製的圖。圖中的字型減號已修正並重新看過。

影片18:40的 strong math accuracy 為0.455，現行PDF第13頁為0.445。正文同時保留兩張圖，門檻表採PDF；132題所需答對數分別為61與59。PDF的simple重複標籤由約11:30口頭說明核對為public/private各三個baseline。

## 程式與資料

完整讀取34 cells，包括gated model登入、4-bit NF4、LoRA、few-shot角色、模板、SFTConfig、checkpoint、生成、整數擷取、兩種測試與list輸出。五份資料實際載入：7473／7472／132／132／240，提交504項。兩份train按問題配對7472題，最終數字全部一致。

官方pipeline.model屬性指定的行為，用實際PEFT0.17.1與Transformers4.57.3檢查。PEFT原地改變base，所以舊generator輸出也改變，與wrapper logits一致。新增PAD的tiny模型，8列embedding遇到ID8為IndexError；resize到9列後forward成功。LoRA r8 alpha16七投影，共4096可訓練參數；初始化logits差0，A首步梯度0、B非零，更新後最大logits差0.06617929。

另外用TRL0.24.0真正SFTTrainer訓練tiny Llama一步，loss2.27897191；full-text labels與completion mask都實際印出確認。八段正文CPU程式已逐段執行通過；三段Llama上下文程式語法解析。主GPU程式的資料讀取、messages、integer_answer函式也實際執行。

## 135M三組對照

使用現有HuggingFaceTB/SmolLM2-135M，base134515008參數、LoRA2442240參數。共同題目篩選兩種答案都能完整放入384token者，共7229題；seed1126打亂取48train、另16heldout。零示範Q/A格式、full-sequence訓練、AdamW、32updates、累積4、float32 CPU2threads。

數學評估固定16題原始解答，共1895target tokens。舊任務是10句自訂英文接句，共21target tokens，只用於評估。原始2e-4、原始2e-5、改寫2e-4均完成32updates；共同起點mathCE1.67544910、oldCE1.20449878。

| 組別 | 數學CE | 舊接句CE | 訓練target tokens |
| --- | ---: | ---: | ---: |
| 原始2e-4 | 1.30307255 | 1.12302433 | 22159 |
| 原始2e-5 | 1.63975061 | 1.19840788 | 22159 |
| 改寫2e-4 | 1.48193872 | 1.07510084 | 24808 |

三組都是九句舊probe改善、一句退步，正文用逐句差值圖說明。四題greedy數學輸出均未完成可解析的####整數，原文全部保留；正文並排解釋指定參考答案CE與自由生成的差異。三組紀錄耗時合計903.315秒。

官方Llama3.2 gated模型config請求回傳401，完整1B GPU訓練與正式平台評分未執行。本文將官方跟跑程式與已完成的135M對照各自標明。

## 校閱與交付

作者完成全文、程式、圖文對應與資料閱讀核對。根代理已讀32節／24題／22來源及四圖；其兩項文字建議「寵物題的錯誤」「顯示卡記憶體」已修正。正式頁、共享production、catalog、app.js與build均交由根代理整合，作者只寫隔離稿及專屬素材。

八段程式結果：.qa/morning-forgetting2026-check-20261111.json。
完整來源範圍：sources/notes/morning-forgetting2026-source-review-20261111.json。
整合清單：sources/notes/morning-forgetting2026-integration-20261111.json。
