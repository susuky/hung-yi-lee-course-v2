# TTS Beyond Tacotron（2020）獨立互審

**互審通過。** 48 節正文、48 題與題解、完整原片及官方來源、保存模型數值、Notebook、32 張採用原幀和 8 張實算圖均完成獨立核對；目前沒有待修項目。

## 審核範圍

- 影片 `Eau1Fr2x86Y`：完整 124 段 ASR，另核 1578–1625 秒補轉的 5 段。最後關於 speaker／prosody、單一向量與細粒度控制的問答一併讀完。
- 官方 `TTS (v4)` 第 22–52 頁及相應 PPTX notes。
- 11 篇相關論文共 114 頁，包含 FastSpeech、DurIAN、GST、prosody transfer、speaker encoder、Speech Chain、ASR-guided style transfer、guided／location-relative attention、Deep Voice 3、pronunciation；Deep Voice 3 的圖片式 100 句附錄和 speaker similarity 評分介面另以原頁圖像閱讀。
- 56 張原影片候選幀以 960×720 原尺寸檢視，涵蓋最終採用的全部 32 張；8 張實算圖全部原尺寸檢視。
- `experiments/tts_beyond_tacotron_2020.py` 完整程式及所有保存輸出；Notebook 全部 36 格、17 個程式格、執行序 1–17、0 errors。

詳細記錄：`20261114-eleventh-tts2020-beyond-peer-reading.json`。

## 獨立實算：全部通過

`20261114-eleventh-tts2020-beyond-peer-numerics.json` 保存 **5,022 項核對、60,941 個數值**，0 失敗。核對程式使用獨立 NumPy／Fraction／解析導數重建資料、模型 forward、損失與梯度，不載入作者的計算函式，也未重訓兩個模型。

### Duration 與平行 decoder

獨立重建全部 320 筆資料及保存模型：256 筆訓練、64 筆測試。測試字串和訓練字串沒有重疊；測試中的所有局部 token pair 曾在訓練中出現。773 個參數拆為目前 token embedding 40、前一 token embedding 20、duration MLP 225、decoder 488。

300 個測試 token 的整數 duration 全對，64 句的長度全對。保存模型的測試 feature MSE `0.00026892768571589555` 與獨立 forward 一致。全資料的 log-duration、取整、重複後長度與 feature MSE 均核對。

語速範例 `DBDBB` 的三組 duration 為 `[2,1,1,1,1]`、`[3,2,2,2,3]`、`[4,3,3,3,4]`，對應 α 為 0.5、1、1.3，總長 6、12、17。首尾連續預測約 3.000066 與 2.999926，先乘 0.5 再取整後分別為 2 與 1；Notebook 已補上這個具體差異。

### Guided attention 與離散展開

核對所有 `T×N` 格的平均懲罰、softmax 解析梯度與有限差分。uniform guided loss `0.191289579218`，一步更新後 `0.184785420217`。focus rate 0.99 但全停在第一個字的例子，duration 是 `[6,0,0]`；正常分配的 focus rate 0.8，duration 是 `[2,3,1]`。

整數 repeat 的 feature loss 對 embedding 梯度會依重複次數累積；duration 的整數選擇沒有一般連續反傳路徑。獨立核對 embedding 梯度、log-duration MSE 與相應梯度。

### GST

獨立重建全部 640 筆 train／heldout 統計量的 forward、五個 probe 的 attention 權重與加權和，以及所有 38 個參數的梯度。heldout MSE `0.0012946486240252852` 相符。手算權重 `[.2,.1,.3,.4]` 對四個 2D token 的混合為 `[.1,-.3]`；同步置換 token 和權重不改輸出。

此實驗直接輸入兩個 reference 統計量，token 1 與 2 學到幾乎相同的位置。新圖 06 已改成共同標註 1、2，legend 放到不遮資料的位置。

### 固定 ASR 的內容回傳

同內容 reference 配對下，每個 α 的重建誤差與 α 梯度都是零。交叉 reference 下，CE 為 `log(1+exp(2−4α))`，初始導數 `−3.5231883119115297`。獨立核對完整 21 個 projected SGD 狀態；第 6 次更新 α 抵達 1。固定 ASR 參數仍可把輸入梯度傳回生成端；`detach()` 後生成端梯度為 None。

### Attention consistency

以 Fraction 核對列正規化 `R@S`：正確對齊的平方 Frobenius 誤差 0，交換前兩個字為 4，uniform 範例為 `13/6`。原論文以欄為 attention 的記法與本例互為轉置，平方 Frobenius 誤差相同。新圖 08 的深色格已用白字，矩陣與數值保持一致。

## 作者已修正並經 fresh-read 驗收的來源細節

1. FastSpeech 的教師是自回歸 Transformer TTS，並使用 sequence-level knowledge distillation 的聲學目標；duration 來自教師 attention。
2. DurIAN 使用 forced alignment 與明確時長，但 decoder 保留自回歸與局部 attention。FastSpeech 的聲學 decoder 採平行輸出。
3. GST 論文第 6 節的風格展示使用單一說話者；第 7.2 節另有 439 位 TED 說話者與 1,024 tokens。原片末段問答按對應實驗範圍閱讀。
4. Speech Chain 投影片標示 1,600 paired／7,200 unpaired；保存的 2017 v1 第 6 節記 50 speakers、每人 80 paired utterances。兩個設定分別註明來源。
5. Speech Chain 表中 Raw 的 13.175→12.839 是線性頻率頻譜誤差。課件右上寫 raw waveform，正文應依論文定義表達。CER 26.47→19.99、Mel 10.213→9.198 均符合原表。
6. Deep Voice 3 的 inference window 從上次 attended position 向前延伸 3 個位置；PPTX notes 的上標 8 是註腳。
7. 1185 秒原幀僅有 cat 與 mel bars；1275／1320 秒出現 duration／length regulator，1365 秒才有 decoder。2850 秒僅有四個權重，2895 秒才出現 token bank。圖說應跟動畫實際階段一致。

## 正文、題解與跟做驗收

48 節和 48 題逐項讀完，數值題全部對上保存結果或獨立手算。FastSpeech Table 3 的集合計數、PDF 頁碼及速度範圍已校正；Speech Chain 的 Raw 頻譜定義與 1,600／7,200 課件配置、2017 v1 的 4,000 配對配置各自標明。GST 單語者與多語者範圍、課尾同人共同線索和局部控制問答均已包含。

Speech Chain 採用幀由 1815 秒換成 1860 秒，畫面完整呈現語音、ASR、文字、TTS 的循環。末尾 ASR-guided 段落沿原片圖說描述，attention 一致性則配獨立計算圖，不把動畫尚未出現的細節寫入圖說。

Notebook 的 duration、GST、guided attention 三種修改都列出後續需重跑的輸出／繪圖格；17 個程式格保存完整執行序且沒有 errors。最後三處紀錄／題目用語已 fresh-read 驗收：37 候選來源記錄、補轉 Table 3、由「初始 energy」開始更新。

## 公式與本機引用

- 16 條 KaTeX，0 errors。
- 40 張圖的原始尺寸、alt、figure caption 均通過；正文首圖非 lazy。
- 12 個表格均有 caption、thead、scoped th 與可鍵盤聚焦且有名稱的捲動區域。
- 2 個 pre 可鍵盤聚焦。
- 57 個不同本機路徑存在，包含官方 PDF、論文、Notebook、程式與保存權重。
- 所有題目選項／answer 索引合法，答案內容已逐題人工核對。

詳見 `20261114-eleventh-tts2020-beyond-peer-format.json`。本次未修改正式課文、目錄或介面。
