# Train+Test as RNN：作者交接

## 完成內容

講義《把新任務當成一串輸入：LSTM、外部記憶與 SNAIL（2019）》已固定為 **60 節、24 題互動選擇題、36 題開放題、39 張正文圖**。正文從當前回合的示範與名稱配對開始，逐步算過 LSTM 狀態、MANN 的延遲標籤與記憶讀寫，再接 SNAIL 的因果卷積和注意力。

- 草稿：sources/notes/20261115-twentyeighth-train-test-rnn2019-lesson.json
- 章節：同前綴 -part01.json 至 -part07.json
- 題庫：-exercises.json、-open-exercises.json
- 來源閱讀：-reading.json
- 圖像與圖說：-selected-assets.json、-caption-manifest.json、-native-review.json
- 作者 QA：-author-qa.json、-katex-check.json

39 張圖包含 12 張原片、22 張實算圖、3 張原論文裁圖、2 張官方作業頁；全部已在原尺寸看過。94 張原片候選保留於來源資料夾，另逐張核過 14 個原片時點。

## 可執行 Notebook 與實驗

notebooks/20261115-train-test-rnn2019.ipynb 已完整執行 39 格中的 19 個程式格，18 張 PNG 全部原尺寸核對，沒有程式錯誤。Notebook 的 seed73 attention／SNAIL 各完成 1,200 次更新，與主實驗合計 **14 個模型、16,800 次更新、182 個停點**。

主程式為 experiments/train_test_rnn2019.py；同目錄的 _mechanisms.py、_analysis.py、_figures.py、_order.py 保存機制實算、固定權重介入、作圖與順序對照。輸出根目錄是 experiments/output/train-test-rnn-meta-2019/。順序對照另外用保存權重重算一次，8 份陣列差異均為 0，新增訓練次數為 0。

四種主體使用相同、固定的 32 維 Omniglot 表徵和 episodes。LSTM／TC 多數停在固定類別猜測；attention／compact SNAIL 有提升。相同表徵的 prototype 在 1／5-shot 得到 64.4%／81.0%，高於本次記憶主體。正文保留結果，並利用清除標籤、只留 query、反轉順序和一致改名來追蹤預測依據。

## 來源與課表對應

主片 ePimv_k-H24 完整長度 466.694 秒，2019-06-06 公開，錄影日期未提供。17 段主轉錄與 93 段局部補轉錄已全文讀完；SNAIL v3 共 17 頁、MANN v1 共 13 頁均完整閱讀。

官方 2022 課表的 ml2022-spring-t01-r018 明列這支 Extra Material。2019 官方播放清單亦包含它；交接沒有替它指定 2019 的獨立課程列。

Meta2(v4) 第 17 頁對應開場 Learning+Prediction 圖，頁首標為「開場圖 PDF／開場圖 PPT」。30 頁 PDF、30 張 PPT 和 15 則 notes 的完整閱讀沿用前一篇 Metric。後段 MANN／SNAIL 的完整原始投影片檔尚未定位，講義採用原片影格。

MoreMeta(v6) 是同列的另一份 2022 延伸講題，32 頁 PDF、32 張 PPT 與 14 則 notes 已讀完，列在 supporting association；主影片的 material_ids 保持空白。

HW15 延伸包含 21 頁官方 PDF、41 格原始 Notebook，以及 330 段助教說明轉錄。正文把 class-pool 的 task_num、support 更新、query 評估及固定訓練步數的報告題對準實際原碼。

## 查核與互審

作者 QA 已通過 171 個 KaTeX 公式、125 個本機 HTML 引用、9 個講義路由、21 個表格結構及 parts／題庫一致性。所有 prerequisites 都是已存在的 lesson ID。

Transfer 的獨立數值報告 -peer-numerical.json 已 passed：105,168 組、224,564,755 個值。其來源、39 張正文圖、18 張 Notebook 圖與 60 節／60 題也已讀完，正收最後合稿檢查與 canonical full peer。保存權重、梯度和預測均維持原值。

Root 負責正式 lesson、catalog 與路線合併；建議接在 Metric 後、Meta Learning Workshop 前。


## 完整互審完成

2026-11-16T03:00:54.429271+00:00：全篇、原始來源、39 張正文圖、18 張 Notebook 圖與全部數值通過。Canonical：20261115-twentyeighth-train-test-rnn2019-peer-review.json；105,168 組／224,564,755 值，0 未解決差異。
