# Audio BERT 2/3 獨立互審

**結果：通過。** 作者回覆的圖說與來源定位修正已逐項讀回，沒有待修項目。

- 審閱者：`/root/fifth_kd_resume`
- 講義：`audio-bert-models-2020`
- 草稿：`sources/notes/20261114-twelfth-audio-bert2-2020-lesson.json`
- 原片：`0KNvAYb1emQ`，70:27.332
- 範圍：53 節、56 題、27 張採用原幀、9 張實算圖、41 格 Notebook。

## 獨立重算

另寫 functional Transformer，直接讀保存的張量字典，以線性投影、QKV、attention、LayerNorm 與 GELU 重建 forward。沒有匯入作者的 Model／Block，也沒有重新訓練或覆寫作者輸出。

**763 項檢查、3,090,108 個數值全部通過；最大絕對差 2.980232238769531×10⁻⁷。**

完整重算包含：

- 240／60／96 段資料、內容字串切分、類別平衡、雜訊、固定測試遮罩，以及 1,200 次更新的 batch／mask 計畫。
- 共享 2,504 與獨立 6,952 個參數、初始 forward、所有初始梯度，以及共享區塊梯度等於三個獨立區塊梯度之和。
- 兩份最終模型在各資料分割的重建與中間表示；21 個保存的線性 probes 在 train／dev／test 的 logits、預測、交叉熵與混淆矩陣。
- G、V、D、W，逐句 PRM 聯合分布、均勻基準、相對偏好與 concentration。
- 全部 28 組逐頭消融與 6 組 span 消融的保存預測、分類分數、遮罩 MAE 與保留質量。
- Fraction 手算的 PRM，另寫連續區域掃描的音素邊界例子，以及重疊計分窗口。

報告：`20261114-twelfth-audio-bert2-2020-peer-numerics.json`。可重跑程式：`.qa/20261114-twelfth-audio-bert2-2020-peer-numerics.py`。

## 原始來源與解讀

140 段 ASR 全文、兩份教材共 33 頁及全部 PPTX notes 已讀。教材圖像以對應的原片畫面核對，剩餘標題／任務頁另外開啟原頁。AALBERT v2、SAT arXiv／ISCA、SAT 補充與 ALBERT v6 共 34 頁全文已讀；SAT 兩版逐行比較後，本文公式一致。作者目前重實作、配置、SAT README 與勘誤，以及 611 行實驗程式都已核讀。

主要條件交代清楚：

- 2020 論文的降採樣、15%／80-10-10、LAMB／batch 50，課堂 batch 48，以及目前作者重實作的三框拼接／AdamW／累積梯度，分別依來源記載。
- 嵌入參數的精確整數總數為 3,938,304；配置表與原準確率圖的 Mockingjay 參數標示差異保留。
- G／V／D 依各自排名分類。圖庫的 D 數字尺度與印出公式不同，講義手算與程式統一採 1/T²。
- PRM 使用 1/T 正規化；均勻基準先算每句頻率外積，再跨句平均。C 對 query 音素類別等權平均。
- kernel 使用未平方 L2；遠方相同音素透過連續條件與中間斷點分開；20 ms 評分窗口避免重複計數。
- 原課與小模型的剪頭排序效果各自保留。兩模型固定第 1,200 次權重，dev／test 每 100 步的觀察沒有用來挑最終 checkpoint。
- 小模型的內容準確率隨深度下降、身分提高，G／W 排名相同，以及移除一頭後 MAE 略降但分類變差，都對得上保存輸出。
- span 在 softmax 後置零且不再正規化，列和縮小的效果有一起呈現。

## 圖片、題目與修訂

27 張採用原幀與 9 張實算圖已全部原尺寸檢視，56 題的答案與解釋逐題核對。作者已修正並讀回：

- 原片 315 秒上下兩張表；735 秒同圖 WS／FT；915 秒同圖三組說話者任務；1155 秒三張音素 panel 加一張 speaker panel。
- 3015 秒中央 P′ 與右側 P；3675 秒前兩排的 head 數與第三排的 span；實算圖 07 的層為欄、head 為列。
- AALBERT §4.2／§4.3、ALBERT PDF 5／7 頁、SAT §3–4／§5／§6、PRM Figure 3、precision-recall PDF 第 2 頁、官方比較圖第 10 頁。
- 三框拼接新增 system.py/downsample 的直接引用。

數值、模型、圖片與 Notebook 程式均維持原版。Notebook 41 格／20 格程式，執行序號連續、0 errors；全體說明與輸出已讀。

## 格式結果

最後修訂版：27 條 KaTeX、36 張圖片尺寸與 alt、57 個唯一本文本機引用、17 個表格、1 個程式區塊全部通過。表格和程式區塊可用鍵盤捲動，首圖 eager。

完整閱讀紀錄：`20261114-twelfth-audio-bert2-2020-peer-reading.json`。格式紀錄：`20261114-twelfth-audio-bert2-2020-peer-format.json`。

可交 root 合併正式內容與桌機／手機檢查。
