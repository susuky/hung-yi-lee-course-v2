# Audio BERT 1 獨立互審

**結論：通過，可正式整合。** 48 節、48 題、33 張原片幀與 8 張實算圖均已核完；作者回覆的圖說、來源頁碼與跟做位置修正已重新讀回。沒有待修項目。

## 範圍

- 講義：`sources/notes/20261114-twelfth-audio-bert1-2020-lesson.json`，lesson ID `audio-bert-pretraining-2020`。
- 全片 `NN9Q9Jhtvvg`，51:40.839，109 段 ASR；官方 105 頁投影片與全部 PPTX notes，第 103 頁為唯一非空 notes。
- 10 篇原論文共 83 頁，包含 CPC、wav2vec、APC、multi-target APC、Modified CPC、DeCoAR、vq-wav2vec、Mockingjay、TERA v3 與防偽研究；全文、表格、附錄與引用均已讀。
- 舊 Mockingjay repo 的 11 份主線檔案共 2,886 行，以及兩份實驗程式全文。
- `notebooks/20261114-audio-bert-pretraining2020.ipynb` 全 34 格已讀，17 格程式有完整執行結果，0 errors。

## 獨立數值

`sources/notes/20261114-twelfth-audio-bert1-2020-peer-numerics.json`：**641 項／76,736,671 個值全部通過，最大絕對差 2.7418×10⁻⁶**。

驗證另寫 Transformer 的 functional forward，從來源快取重建裁切、460,794 框的正規化統計、兩份 encoder、六份微調 encoder 和 18 份分類器。全部 train／validation／test 機率、96 列 test CSV、混淆矩陣與索引 22 的個別案例吻合。

固定 120 句重建監看的原值、遮罩、完整模型輸出、零預測與線性內插已重算；1,500 步的隨機 mask 計畫只重播抽樣，沒有重訓。原碼 seed 1337 的四個起點、十個被改位置、四個 loss 位置、候選範圍和 uint8 索引行為吻合。L1、InfoNCE、binary loss、加權／微調梯度路徑、參數量與 LNSR 分子分母例子亦通過。

這次結果保留原來的排序：12 句標籤時，Mel 49/96、初始凍結 36/96、預訓練最後一層 25/96、加權 29/96、初始微調 52/96、預訓練微調 45/96。各路線皆採固定 400 步，重建監看採固定 1,500 步終點。

## 圖文與來源修正

作者已完成並同步到獨立草稿及 author helpers：

- Audio2Vec 的 CBOW、skip-gram 與 Temporal gap 補上明確的輸入和目標；820 秒分類圖的 alt 依畫面分區重寫。
- SLU BERT 的 [PAD] 說明改為遮罩時間位置的 one-hot posterior 替換規則。
- BASE／LARGE 的 target 與 R／C 設定連到 Mockingjay PDF 第 3 頁 Table 1。
- 1945 秒 alt 只列畫面可見的 Mel／BASE／LARGE；正文 LARGE-WS 數字保留論文來源。
- 2125 秒 alt 明列 FT2 曲線與全量標籤的 FT500 單點。
- 1720 秒的圖說按原圖先標灰再串框的畫法描述，接著說明原碼先 reshape 再選 span，因此 R=3、C=3 的實算會涵蓋 9 個原始框。
- C=6 跟做指明第一個程式格的插入位置，並開啟兩個訓練旗標。

原片和論文的版本差異也已保留：公開 Large YAML 為 C=1、論文 Large 為 C=3；原碼 loss 只標 span 起點；0.1% 的 360 小時換成 21.6 分鐘；防偽資料是 ASVspoof 2019 LA，原研究用 FGSM／PGD 轉移攻擊，教學實驗用固定高斯擾動。

## 閱讀與格式

全部 33 張採用原幀及 8 張實算圖均以原尺寸逐張看過，每次最多三張。48 題的選項、正解和題解全部核完。

`sources/notes/20261114-twelfth-audio-bert1-2020-peer-format.json`：69 條 KaTeX、41 張圖的實際尺寸／alt／caption、68 個本地引用（含 sources 的 PDF）、15 個表格、6 個 pre 均通過。首圖沒有 lazy loading，表格有 caption、thead、th scope 與具名稱的鍵盤捲動區域，pre 有 tabindex。

完整來源與 native 閱讀記錄：`sources/notes/20261114-twelfth-audio-bert1-2020-peer-reading.json`。

互審只寫獨立 peer 記錄；作者處理獨立草稿修正。保存權重、訓練結果、正式課文、catalog、共用 UI 均維持原交接分工。
