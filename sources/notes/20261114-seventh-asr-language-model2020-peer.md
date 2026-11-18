# ASR7 Language Modeling 獨立互審

- 日期：2026-11-14
- Reviewer：`/root/fifth_vocoder_resume`
- 結論：**通過，可整合。**
- 草稿：`sources/notes/20261114-seventh-asr-language-model2020-lesson.json`

## 實際閱讀與來源範圍

全文閱讀 44 節、44 題與題解；讀完實驗程式 353 行及 Notebook 全 35 格。Notebook 的 17 個程式格均有依序執行的 output，execution count 為 1–17，沒有 error output。

原片 dymfkWtVUdo 的 96 段 medium ASR 已逐段文字核讀（0.08–2713.55 秒），並對照官方 ASR3 全 24 頁及本文原幀。ASR 的 LM/LN、N-gram、smoothing、one-hot、Bengio、Cold Fusion 等誤字由原課畫面與原論文校正；此次互審的音訊來源處理是轉錄文字對照。

主要論文核讀：Bengio 2003 第 3–6 頁、Mikolov 2010 第 1–2 頁、Kannan 2018 第 1–4 頁、Gulcehre 2015 第 3–4 頁、Sriram 2018 全 5 頁。來源精確性已核：

- Kannan §4.2 記錄約 12,500 小時、15M 句語音；每分鐘 130 詞的乘法是課堂估算，正文有分開交代。
- Bengio 的共享 C、tanh 與 softmax 對上原圖；教材的小型 FFN 明列自己的架構與參數數量。
- Gulcehre 所述 Deep Fusion 訓練階段固定原有模型，更新新增輸出／融合相關參數。
- Sriram §3 使用 token logits 投影與減最大值的處理，明示可換入包含 n-gram 的 LM。§4.5 保留涵蓋兩域的同一 LM，只微調融合機制；Table 4 的 0.6% 目標域資料對應 WER 27.50→23.13。
- 原課第 21 頁的換 LM／重訓 LAS 說法，在正文中依接口與原論文實驗展開為具體條件。

## 獨立數值核對

`sources/notes/20261114-seventh-asr-language-model2020-peer-numerics.json`：**215 項全部通過**。獨立檢查程式為 `.qa/20261114-seventh-asr7-peer-numerics.py`，已執行完成，exit 0。

使用 Fraction、NumPy float64 與保存的權重，分別重算：

- 官方 4×3 計數表、15 句語料、BOS／EOS 事件、加 α=0.5 的整列分布與完整句子機率。四個因子的乘積為 0.0036581870901397522，含 EOS 的 NLL 與 perplexity 一致。
- Rank-2 分解以 SVD 的最小平方誤差獨立對照；14 參數、MSE 0.08235828656、dog-jumped 分數 0.7872543551 一致。
- FFN 605 參數、RNN 749 參數；以 NumPy 實作獨立 forward，核對保存權重產生的全部 token 分布、63 個目標位置、NLL、perplexity、九個動詞問題與可推導的條件熵下限。
- Shallow Fusion 三候選、三種領域分布、λ 交叉點 0.10730936496，以及 λ=1 的候選分數。
- Beam 的四條完整路徑與每一輪保留結果；逐前綴額外正規化後，Ay=0.014285714、Bx=0.010452962，兩者排名確實交換。
- LM 隱藏座標正交旋轉與輸出矩陣的配套變換、原輸出 logits／機率保持，以及未調整的固定融合權重讀值 −3→−4。
- 48 參數融合切片的全部 forward、每筆與平均 cross-entropy、各參數組解析梯度、一次 SGD 與更新後 loss。Deep／Cold 比較使用相同切片與初始數值，只改 task 的凍結排程；正文與圖皆明示此設定。

字級 CER 的「我喜歡程式」對「我喜歡城市」有兩個替換，為 2/5；指定三詞切分的 WER 為 1/3。此處正文與題解正確。

## 原尺寸圖檢

逐張以 960×720 查看全部 36 張原片幀：

50、113、178、265、402、555、600、686、731、812、864、923、970、1020、1120、1207、1313、1530、1638、1740、1788、1933、1981、2040、2104、2148、2173、2214、2244、2280、2406、2456、2566、2598、2643、2704 秒。

另逐張原尺寸檢視全部八張實算圖。計數表方向、上下 panel、柱狀圖配對、顏色、訓練 NLL、beam 圖的 ASR 標題與數值、最後的梯度圖都對上 caption 與 alt，沒有圖文錯配。

## 修正驗收與檔案檢查

作者完成兩項修正，均 fresh-read 驗收：

1. token-order-and-ngram 使用「平滑後的 N-gram」，接回前文的非零條件機率，再取 log 與減最大值。
2. 44 題以固定 seed 重新排列選項並同步 answer；逐題正解內容與題解保持正確。

44 圖的原檔尺寸與 HTML width／height 全相符，所有 alt 非空；52 個不同本地引用全部存在。17 張表均有 caption、scope 與可鍵盤操作的水平捲動容器；1 個 pre 有 tabindex=0；首圖 eager。以專案 vendor KaTeX、經 HTML entity 解碼後解析 25 組數學表達式，0 errors。

講義能沿著計數、向量、機率、候選分數與梯度獨立讀完；原課引用、作者手算例與實跑結果均有明確位置。沒有待修項目。
