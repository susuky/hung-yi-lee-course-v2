# QA1 完整獨立互審

結論：**通過，可交 ROOT 整合。**

審閱者：`/root/final_links_images`
講義：`question-answering-foundations-2020`
作者稿：`sources/notes/20261114-fifteenth-qa1-2020-lesson.json`

## 全文與來源

已逐節讀完 54 節、56 題和完整 Notebook 37 格（18 個程式格）。原影片 89 段 ASR、官方 QA(v12) 全 74 頁及 26 則非空 PPTX notes 已全文核讀；本片使用教材第 1–28 頁。18 篇論文共 144 頁全部讀完，另重讀 BERT 第 4–8、13–14 頁與 Google BERT-Tiny 模型說明。三份實驗程式及 277 行官方 SQuAD 2.0 評分程式亦已完整讀取。

來源核對包含 S-Net 的 ROUGE-L 標籤與篩選條件、Read then Verify 的訓練答案句及推論預測句、DrQA 檢索／閱讀流程、V-Net 三個目標與候選分數相乘，以及語音問答各資料集、輸入條件與指標。ODSQA 原始收集與篩選後測試規模分別記載；SpeechBERT v3 的 word F1、frame F1、AOS 與答案被 ASR 遺失的子集皆按原表解讀。

## 獨立數值

`-peer-numerics.json` 記錄 **403,639 項檢查、10,652,946 個數值、257,870 個文字值**，全部通過；最大數值差為 **9.5367431640625e−7**。

驗證程式重新實作 functional BERT 的 embedding、LayerNorm、Q/K/V attention、GELU、residual 與位置輸出頭，直接讀保存參數重建初始／最後模型的全部三組前向輸出。也從原始 SQuAD 資料重建選題、分割、WordPiece、字元 offset、答案標籤、600 組 batch 計畫、合法 span 搜尋、null 決策、各門檻的 EM/F1／回答率／混淆矩陣。

檢索部分重新建立 unigram／bigram TF-IDF、詞頻與逆文件頻率、192×512 個 cosine 分數、960 個問題／候選段落配對的前向輸出及全部 top-1／3／5 決策。手算核對包含 softmax／sigmoid、起訖交叉熵與 CLS 梯度、45 個近似片段、V-Net 六組分數乘積及重複向量的 cosine 變化。

數值核對直接使用原資料與保存參數，沒有匯入作者模型函式，也沒有重新訓練。

已確認以下結果：

- 固定 600 次更新後，零門檻 train F1 約 92.80%，heldout 約 38.07%。
- 以 calibration F1 選出的門檻約 −12.1721，使 calibration／heldout 全部留白，兩組 EM／F1 都是 50%，回答率 0。
- 192 題檢索測試取回 1／3／5 段時，標註段落命中數為 159／172／181，強制作答的完整正確數為 6／2／2。
- 誤答代價由 1 改成 3 的跟做使用同一組模型分數，門檻和輸出決策變化與保存結果相符。
- 官方 token F1 依多重集合計重疊詞數，先取各題最佳標註分數再做逐題平均；原始字元 offset 與模型 token 起訖已分清楚。

一個 CSV 浮點字串的初始檢查誤差已更正為數值比較：`0.2` 與 `0.19999999999999998` 相差 2.78e−17；原逐題數值早已通過。這項修正在驗證程式，作者結果保留。

## 圖片與題解

27 張採用原片幀、8 張實算圖均逐張以原尺寸檢視，另直接看過 6 頁原論文表格：V-Net PDF7、SpeechBERT PDF4、TOEFL PDF3、ODSQA PDF6、Read then Verify PDF6、QA-CNN PDF4。圖片中的位置、標記、數值與圖說相符。

56 題的正解、解釋與選項均已核對。原稿每個正解選項都以句號結尾，形成可猜答案的格式規律；作者已統一移除全部選項末尾句號，答案索引與內容保留。

## 跟做修正與引用

完成並讀回以下修正：

1. SQuAD 2.0 的引用由 Figure1／§3 改為 Figure1／§2／§4.1。
2. Adversarial2019 的 §5.2 與 Table2 分別連至 PDF3／PDF4。
3. 300 次更新的跟做改為：第一個程式格設定新 `OUT`／`FIG` 與 `STEPS`，再從 Notebook 第 2 節手算開始一路執行。原先從第 5 節開始會讓新輸出目錄缺少 `mechanisms.json`，後續繪圖讀不到它。正文、最後一題和 Notebook 文字已同步。

既有 Notebook 完整保留 600 次實際訓練與評分。原先繪圖遇到全留白結果後，作者改用零門檻的實際錯例並從保存輸出續行；沒有重做訓練。最終 18 個程式格的 execution counts 為 1–18，沒有 error output。

## 格式與交接

13 條 KaTeX 無錯；35 張圖的本機路徑、尺寸、alt 與 figure 均有效，首圖 eager。47 個去除 PDF 頁碼後的唯一本機引用存在；21 個表格有 caption、thead、scope、可鍵盤捲動且具有效名稱的 region；3 個 pre 可鍵盤聚焦。站內課程連結也已核對存在。

完整閱讀、圖片與修正紀錄：`-peer-reading.json`。
獨立格式報告：`-peer-format.json`。
獨立數值報告：`-peer-numerics.json`。

沒有待修項目。正式課文、catalog、共用程式與 UI 由 ROOT 整合。
