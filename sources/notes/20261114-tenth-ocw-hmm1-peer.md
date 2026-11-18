# HMM1 獨立互審

結果：通過。作者最後一輪文字修正已重新讀回；沒有待修的內容或數值問題。

- 課程：李琳山，2016《數位語音處理概論》，03. 第四章 More about Hidden Markov Models。
- 影片：ohz-t1KJKIM，2:16:09；講義 ID：hmm-foundations-ocw2016。
- 作者稿：sources/notes/20261114-tenth-ocw-hmm1-lesson.json。
- 審閱者：/root/fifth_kd_resume；2026-11-14。
- 獨立數值：sources/notes/20261114-tenth-ocw-hmm1-peer-numerics.json。
- 格式與練習補算：sources/notes/20261114-tenth-ocw-hmm1-peer-format.json。

## 完整閱讀範圍

已讀全部 266 段本機 ASR、50 節正文、50 題的所有選項和解釋、468 行實驗程式，以及 Notebook 的 42 格內容和全部執行輸出。影片後段的 epsilon、轉移期望次數、Gaussian 責任、加權平均與 covariance、反覆重估均已涵蓋；沒有只讀前面的 forward／Viterbi。

已核對官方 OCW 第 3 支影片頁與 DLHLP 2020 的 HMM 自修連結。Rabiner 1989 全文 OCR 已在本批共用來源閱讀，forward／backward／gamma／Viterbi／重估及 scaling 對照原頁，這次另以原尺寸閱讀第 6、7 頁；作者勘誤兩頁亦已核讀。官方 PPTX 下載回 403 的紀錄與實際取得範圍一致。

來源：
- https://ocw.aca.ntu.edu.tw/courses/104S204/3
- https://speech.ee.ntu.edu.tw/~hylee/dlhlp/2020-spring.php
- sources/transcripts/ohz-t1KJKIM.local-asr-medium.json
- sources/papers/ocw-hmm-rabiner1989.pdf
- sources/text/ocw-hmm-rabiner1989-web-ocr.json
- sources/papers/ocw-hmm-rabiner1989-errata.pdf

## 獨立數值

376 項檢查、33,732 個數值全部通過，最大絕對差 1.268745108973235e-10，來自 3,000 框的 log likelihood。檢查程式沒有匯入作者的計算函式，也未改寫作者結果。

1. 以 Fraction 枚舉 ABC 的 27 條狀態路徑，分別重算 prior、emission、joint、posterior，並從完整路徑和前綴／後綴重建 alpha、beta、gamma、xi、delta、回溯索引。總機率為 28579/1000000；最佳路徑 231 的 joint 為 0.0063，其 posterior 為 0.22044158298051017。
2. 用完整路徑的後驗責任直接累計五輪離散 EM，獨立核對每輪 pi、A、B、likelihood、第一輪 expected counts 與 Q。P(ABC) 從 0.028579 升至 0.9999525994904084；只有一條教學序列的訓練條件在正文與圖中寫明。
3. 重算逐框最大後驗形成非法路徑 13 的反例，以及總和選 A、最大路徑選 B 的分類反例；每一條路徑的機率皆對上。
4. 以 70 位精度的 scalar recurrence 重算 3,000 框 forward。log likelihood 為 -3590.751892482754887904491349579461563766046665802793292619463492515661。全部 3,000 組 filtering／predictive factor／prefix log likelihood／log alpha 與原輸出相符；float32 第 87 框、float64 第 623 框全部歸零的時點也符合獨立計算。
5. Gaussian 密度與區間機率以高精度積分重算；混合責任、16 個分箱機率、二維加權 mean／covariance 與舊均值中心化的外積差均通過。
6. 練習 ACB 的機率 0.02792、最佳路徑 223 與 joint 0.00588 已核對。格式收尾時另直接枚舉 ACB 的全部 gamma，以及 ABC 訓練五輪後 P(ACB)=7.502734458803086e-10，與正文／Notebook 相符。

## 來源與推導的關鍵核對

- 原片 S3 self-loop 圖標 0.7，矩陣第三列為 0.3、0.2、0.5；已在 650／1190 秒原幀確認。講義明示依矩陣使用 0.5，全套計算一致。
- conditional independence 的條件是目前 state；正文將 alpha 與 beta 的乘積寫成指定 HMM 內的精確關係。Viterbi 推導同樣使用該模型假設。
- dense forward 的 O(TN²)、sparse topology 的 O(TE)，以及表內 NT 個位置，分別說明清楚。
- beta_T=1 使用固定序列長度、所有終點狀態皆可的設定。轉移計 T−1 個位置，emission 計 T 個位置。
- 連續密度高度與區間機率分開計算；Gaussian covariance 以新均值中心化，與舊中心化結果的差用外積完整展示。
- HMM1 完整保留原片的一輪重估與五輪離散示例；HMM2 接續多錄音 GMM-HMM、初始化、VQ／LBG 與多輪訓練，分工清楚。

## 圖片與 Notebook

32 張採用原幀均已逐張原尺寸檢視：
20、290、560、650、830、1010、1190、1370、1640、1820、2000、2090、2450、2720、2810、3170、3620、4160、4520、5060、5150、5510、5870、6410、6590、6680、6950、7220、7580、7670、7940、8030 秒。

9 張實驗圖均已原尺寸檢視。圖 03 的最終回溯線與數字已錯開；27 路徑、前後向、非法路徑、密度／分箱、長序列、sum／max、五輪 EM、加權 covariance 的圖文和數據相符。

Notebook 為 42 格、20 個程式格，execution_count 依序 1–20，0 個錯誤輸出。已讀作者實跑紀錄及全部輸出，沒有重新執行作者訓練或覆寫檔案。

獨立格式檢查：233 條 KaTeX，0 錯誤；41 張圖片的寬高與檔案一致；48 個唯一本機路徑全部存在；25 張表都有 caption 與可鍵盤捲動外框；3 個 pre 均可鍵盤聚焦；50 題的答案索引與選項均有效。

## 已修正並驗收

- alpha、beta 的「最後一欄」改為最後一個時間點，長手算式拆成多行。
- 類別比較明寫 likelihood 乘 prior；若使用最佳路徑分數，則比較 V_k 乘 prior。
- results.json 的介紹改為路徑合計；27 條路徑個別資料保留在 lecture-paths.json。
- Notebook 的 AABC 練習統一為 [0,0,1,2]。
- 第 11 題解釋直接綁定 0.0063、0.00049、0.1101，排除選項打散後的相對順序用語；第 17 題同樣改為最後一個時間點。

以上修正均已 fresh-read 驗收。可交 root 進行正式內容整合與桌機／手機檢查。
