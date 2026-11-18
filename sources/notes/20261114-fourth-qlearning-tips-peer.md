# Q-learning Advanced：獨立互審

結果：可整合進正式講義。29 節、40 題的推導、來源圖解與 Notebook 數值已核對；作者稿目前維持獨立 JSON，由主代理接續正式頁面的桌機與手機驗收。

## 已讀來源

- 原片 `2-zGCx4iv_k`：618 段作者字幕全部讀完；另讀完 585–680、1540–1590、1844–2027 秒的 115 段補 ASR，涵蓋 Dueling 手寫例子、跑步示範與回報分布 Demo。
- 官方 `QLearning (v2)` PDF：43 頁全文已讀，Advanced 對應第 20–37 頁。共用 PPTX 第 19–43 張及其關聯備註也已核對，接續先前 Basic 的第 1–18 張。
- 草稿 29 節、40 題及所有答案解析；handoff、reading 紀錄；完整 Python 實驗程式；Notebook 15 個 code cells 與已存輸出。
- 獨立回查原論文：Double DQN PDF 第 4–5 頁、Dueling 第 3–5 頁、PER 第 4–5 頁、Parameter Space Noise 第 2–3 頁、NoisyNet 第 3–5 頁、C51 第 4 與 6 頁、Rainbow 第 1 與 3–7 頁。

## 主要內容核對

1. **Double DQN**：online 網路選動作、target 網路評分；原論文的 target copy 週期維持 DQN 設定。原片估值曲線與同色水平線的解說，符合 Figure 3 的估計值與實際折扣回報。四動作正負誤差的完整枚舉得到 2.875；獨立估值器得到 2。
2. **Dueling**：減動作平均後，V 等於目前 Q 輸出的動作算術平均；原始 advantage 整排加常數的自由度仍被明確保留。共同更新時，value 接收動作梯度總和，advantage 接收減平均梯度。手算與 autograd 相符。
3. **PER**：原始 IS 權重在 beta=1 時回復 uniform-buffer 期望；以整個 buffer 最大權重正規化後，本例再乘固定的 1/3.75。稿件將 1.25 與 1/3 的用途交代清楚，且保留新資料以最大優先度入池的作法。
4. **Multi-step**：三步 target 為 6.085，終止時為 2.44；原片從 t 到 t+N 的記法被明確換成 n 筆獎勵。中間行為策略改變已記錄的獎勵，相關例子與 off-policy 條件正確。Rainbow 的 n=3 設定與原文調參敘述一致。
5. **參數噪聲**：Plappert 的整局固定與 NoisyNet 的 replay 更新後重抽已有清楚區分。NoisyNet batch 內固定樣本、current/target/action noise 分別取樣，符合原文第 5 頁。factorized noise 的 4+3 個隨機數與 30 個可學參數計數正確。
6. **C51**：softmax 沿 atom 軸，各動作各有一個分布；投影含上下界裁切、精確落點與終止 mask。以獨立三角基底實作核對正負邊界、質量守恆、平均值與終止投影。固定回報在粗格點上分到兩格的說明清楚。
7. **Mini Rainbow**：distributional dueling 沿動作軸扣平均，沿 atom 軸正規化；Double 選擇與估值、n-step target、PER 權重、noisy 參數與分布 loss 接合正確。範例明寫指定 buffer 第 2、4 筆。priority 使用未加權 KL，與 Rainbow 原文第 3 頁一致。
8. **實驗圖解**：Rainbow 7M / 44M frames、57 遊戲 median human-normalized score、消融結果與「支撐範圍裁切可能抵銷高估」的作者解釋，均與原論文相符。

## 獨立數值結果

`20261114-fourth-qlearning-tips-peer-numeric.json` 保存 54 項比較，全數通過；最大絕對差為 1.1102230246251565e-15。

重算採用 Fraction 枚舉、三角基底投影與 Torch float64 autograd，沒有匯入作者的實驗實作。已比較：

- 16 組估值誤差與 256 組獨立估值器配對。
- Dueling 的 V / 原始 advantage 梯度、更新後 Q 與 loss。
- PER 原始及正規化權重、三種期望梯度；三步折扣回報。
- NoisyNet 的 mu / sigma 梯度與同一噪聲下的更新。
- C51 reward=2、8、-8 與 terminal 的機率、總質量與平均。
- categorical fit 的初始梯度、一步後與 200 步後機率及 cross-entropy。
- Mini Rainbow 的選擇 Q、估值 Q、兩個 target、四組參數的 autograd 梯度範數，以及更新前後機率、KL 與加權 loss。

Mini Rainbow 的加權 loss 確認為 0.5212618218209727 → 0.5061785101983711；兩筆更新後 KL 為 0.2885148893532703、1.0094560887176687。

Notebook 15 個 code cells 的 execution_count 依序為 1–15，已存輸出沒有 error。

## 原尺寸視覺核對

逐張檢視 13 張原片畫面：135、987、1064、1190、1508、1550、1565、1738、1885、1940、2018、2040、2179 秒，以及 6 張實算圖。

- 1550 / 1565 秒的成對畫面能讀出起步與動作姿態分歧。
- 1885 / 1940 / 2018 秒呈現高回報主峰左移、掩體消失後的零回報尖峰，圖說與補 ASR 相符。
- Double、PER、multi-step 的原圖符號與正文對應；原課部分未寫折扣或採不同索引的地方，正文已給完整數式。
- 六張實算圖的軸、標籤、數值與圖例可讀，沒有發現文字裁切。

## 已直接修正獨立草稿

- 將 Dueling 策略加權平均的長 inline 式改成三行 aligned 計算。
- 將 n-step target 的 bootstrap 項拆至下一行。
- Dueling 改參數練習明列可直接貼入的 `observed = np.array([0,1,2])` 與 `y = np.array([4.,0.,-1.])`，兩個陣列長度一致。
- 題目 34 將「概率」改成「機率」。

## 結構與公式

`20261114-fourth-qlearning-tips-peer-structure.json`：29 張圖片皆有正確尺寸與非空 alt，23 張原幀加 6 張實算圖；首圖 eager；5 個 pre 有 tabindex；14 張表格各有可鍵盤捲動的區塊。所有本地圖片與連結存在，40 題的答案索引與解析完整。

既有 KaTeX checker：24 個公式，0 個錯誤。下一步由主代理在正式頁面驗收手機實際寬度、表格捲動與圖像實載。
