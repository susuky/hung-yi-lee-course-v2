# Ensemble 2016 獨立互審

通過，可交由 root 合併。41 節講解、42 題練習與 14 格已執行的 Notebook 相互一致；三輪 AdaBoost 的精確權重、training-error bound、margin、function-space 梯度及 stacking 資料分工皆通過。正文無須更正。

- 審查者：`completion_docs`
- 審查日期：2026-11-13 UTC／2026-11-14 台灣時間
- 作者稿：`sources/notes/20261114-third-ensemble2016.lesson.json`
- Notebook：`notebooks/20261114-ensemble.ipynb`
- 作者結果：`experiments/output/ensemble-2016/results.json`
- 獨立運算：`sources/notes/20261114-third-ensemble2016-peer-numeric.json`

## 三輪 AdaBoost 算得一致

獨立運算從十筆等權資料開始，以 Python `Fraction` 計算每輪加權錯誤率與下一輪機率。分錯的點更新為 D/(2ε)，分對的點更新為 D/[2(1−ε)]；分類器由精確分數的最小錯誤率選出，平手依 f1、f2、f3 順序。此運算直接使用三條直線的分類結果，沒有呼叫作者的更新函式。

| 輪次 | 分類器 | 精確 ε | d | α |
| --- | --- | --- | --- | --- |
| 1 | f1 | 3/10 | 1.527525231652 | 0.423648930194 |
| 2 | f2 | 3/14 | 1.914854215513 | 0.649641492065 |
| 3 | f3 | 3/22 | 2.516611478424 | 0.922913345249 |

更新後機率的分組如下：

- 第 1 輪後：A/B/C 各 1/6，其餘各 1/14。
- 第 2 輪後：A/B/C 各 7/66；D/E/I/J 各 1/22；F/G/H 各 1/6。
- 第 3 輪後：A/B/C 各 7/114；F/G/H 各 11/114；D/E/I 各 1/6；J 為 1/38。

每一輪的權重和均精確為 1，剛訓練完的弱分類器在新分布下錯誤率均精確為 1/2。第 3 輪加權投票將十點全部分對。延伸到 30 輪，選中的分類器、ε、α、逐點權重與作者結果的最大差為 3.3306690738754696e−16。

官方 PDF 第 24–27 頁的 ε、d、α 會隨每輪取兩位小數而累積差異。作者稿同時列出原課件顯示值與持續保留精度的運算值，讀者能對上原幀，也能重現 Notebook 的結果。三條線與 A/B/C、D/E、F/G/H、I/J 分組對得上原畫面；數值實驗自行選定的座標已明確交代。

## 誤差界與 margin 的條件完整

逐式核對得到：

1. 在 y、f ∈ {−1,+1}、α = 0.5 ln[(1−ε)/ε]、初始未正規化權重均為 1 的設定下，平均 exponential loss 等於各輪 2√[ε(1−ε)] 的乘積，也構成訓練分類錯誤率的上界。
2. 每輪 0 < ε < 1/2 時，這個乘積持續下降；有統一的 γ > 0，使 ε ≤ 1/2 − γ 時，exp(−2γ²T) 的推導成立。
3. 界小於 1/N 時，訓練錯誤筆數由整數條件推出為零。ε = 0 與 ε = 1/2 的處理和 α 的公式一致。
4. 作者稿以 yF/Σα 比較不同輪數的 margin，並交代 α > 0 與共同縮放的條件。每個點的正規化 margin 可以有不同變化，圖說和實際累積分布一致。

| 輪數 | 平均 exponential loss／乘積界 | 最小正規化 margin |
| --- | --- | --- |
| 3 | 0.516230090651 | 0.075331526499 |
| 10 | 0.089373664684 | 0.265941406212 |
| 30 | 0.000724608927 | 0.311055823290 |

30 輪逐輪核對了 loss 與乘積的恆等式，以及 training error ≤ bound。官方 PDF 第 31 頁與原幀的推導可對應到正文的每一步。

## Function-space 梯度與 residual 實作

對三筆正負標籤和非零預測值，以中央差分重算 exponential loss 的梯度，與 −y exp(−yg) 的最大差為 1.36e−10。再列舉全部八種 ±1 弱分類器，驗證負梯度內積 = S(1−2ε)，最大浮點差 1.33e−15。正文有交代弱分類器的輸出範圍與共同長度，因此從方向對齊轉成最小化加權錯誤率的步驟完整。

Line search 的 L(α) = 3e^α + 7e^−α 在 α = 0.5 ln(7/3) 的導數為 8.88e−16。平方損失例子的 residual、葉節點平均值與更新方向也一致：η = 0、0.5、1 的 SSE 分別為 4.666666666667、1.541666666667、0.5。

## Stacking 的資料分工可重現

逐行追查 Notebook 第 12 格：base models 只由 A 訓練，B 產生 meta model 的訓練資料，C 與 D 分別列為 validation 與 test。正文的 A/B/C/D 圖表、原片 98:59 的資料流與程式一致。OOF 延伸段也交代每筆 meta feature 由沒看過該筆資料的 base model 產生，以及最後重訓 base models 的順序。

Memorizer 在 A 回傳由標籤決定的 0.99／0.01，對 B/C/D 回傳固定 0.9。Logistic objective 對斜率施加 L2、保留不受懲罰的截距，因此在 B 訓練時，常數 feature 的係數趨近零，與第 40 題解答相符。兩種 meta training 方式的 test error 52.4167% 與 15.4167%，以及圖中的係數，都與結果檔一致。

## 圖文與教材結構

全文已讀完 41 節、42 題含選項與解答；Notebook 14 格程式碼也已讀完。其 execution_count 為 1–14，輸出沒有 error。另以原尺寸檢視下列 7 張來源關鍵幀：

- `QsO2zyED7Lw/frame-003270.webp`：第 1 輪後權重。
- `tH9FH1DH5n0/frame-002945.webp`：第 2 條線與 ε₂。
- `QsO2zyED7Lw/frame-003394.webp`：第 3 條線與被分錯的 D/E/I。
- `QsO2zyED7Lw/frame-003528.webp`：三條弱分類器加權投票。
- `QsO2zyED7Lw/frame-004590.webp`：training error、margin 累積分布。
- `tH9FH1DH5n0/frame-005464.webp`：function-space 梯度與權重。
- `QsO2zyED7Lw/frame-005939.webp`：stacking 資料分工。

5 張實算圖均已原尺寸檢視：bootstrap-variance、tree-and-forest、adaboost-ten-points、gradient-line-search、stacking-heldout。文字、標籤、曲線與已核對數值吻合。

53 張圖片包含 48 張原片幀及 5 張實算圖；檔案均存在，宣告尺寸符合實際像素，alt、figure、figcaption 齊全。首圖採瀏覽器預設 eager 載入。15 張表均有 caption、thead、tbody、具 scope 的 th，以及可鍵盤捲動的 region；程式區也具鍵盤捲動屬性。正文連結的 57 個本機資源均存在。

## 交接

作者稿通過內容與數值互審，沒有待修項目。本次新增此記錄與獨立數值結果兩份檔案，正文維持作者交付版本。root 可繼續合併與整頁 UI 驗收。
