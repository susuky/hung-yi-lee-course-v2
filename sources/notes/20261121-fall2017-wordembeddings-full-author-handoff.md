# October Word Embeddings 作者交接

## 成品

- .qa/20261121-fall2017-wordembeddings-full-word2vec-draft.json
  - lesson id: word-embeddings-2017-fall
  - 45 節、45 題、25 圖（22 原片、1 原論文頁、2 實驗圖）
  - 主文純文字 19,223 字元
- .qa/20261121-fall2017-wordembeddings-full-glove-draft.json
  - lesson id: glove-word-evaluation-2017-fall
  - 39 節、39 題、23 圖（18 原片、1 原論文頁、4 實驗圖）
  - 主文純文字 14,299 字元
- assets/labs/word-embeddings-2017-fall/
  - word_embeddings_2017_fall.ipynb：44 cells、22 code，全部執行成功，6 PNG
  - word_embeddings_lab.py、results.json、README.md、6 PNG
- assets/labs/word-embeddings-2017-fall.zip：10 個檔案的完整實驗包

兩篇共 84 節／84 題／48 圖。所有題目有推理說明，答案位置輪替。正文完成後逐張重新開啟全部 40 張刊用原幀，修正早段 review、CBOW／LM 和結論的配圖位置。完整公式採動畫完成影格，loss 展開用 2085 秒、輸出梯度用 2340 秒、結論用 6440 秒。

作者目前停止修改兩份 draft，等獨立內容 peer 回報。後續 canonical 整合與手機排版由 root 接手。

## 完整來源與 coverage

- sources/notes/20261121-fall2017-wordembeddings-full-coverage.json
  - 35 個原始 STT 音訊區段 → 章節
  - 官稿全部 49 頁 → 章節
  - 三篇原論文 → 解說與實驗
  - 每張刊用圖的段落、來源秒數、尺寸、alt、native 閱讀紀錄
- sources/notes/20261121-fall2017-wordembeddings-full-source-reading.json
- sources/notes/20261121-fall2017-wordembeddings-full-u_tDdcpkgJI-stt.json
- sources/notes/20261121-fall2017-wordembeddings-full--GPs7mrRWiY-stt.json

兩片完整長度 6478.854966 與 5878.503039 秒，18＋17 段 gpt-transcribe 全文已讀。原始 618 張 20 秒候選幀全部經 contact sheets 閱讀，再增加 24 個密集位置，其中 22 個為新影格，共 640 個不同候選。STT 沒有 word-level timestamps；coverage 使用原始 clip bounds。

官稿：
- sources/pdf/mlds2017-fall-wordembeddings.pdf
- sources/text/mlds2017-fall-wordembeddings.json

三論文 PDF／JSON：
- sources/papers/wordemb2016-mikolov-efficient2013.*
- sources/papers/mlds2017-fall-wordembeddings-negative2013-published.*
- sources/papers/wordemb2016-glove2014.*

三篇分別 12、9、12 頁全文已讀；來源閱讀紀錄逐項保留 native 看圖頁碼。引用公開 NIPS 出版版，而非較早 arXiv 版本。

## 必須保留的內容處理

- Full softmax：E_j=Cp_j−n_j，重複鄰居保留次數；輸出表一般全部有梯度，輸入只動中心列。
- 官稿 p24／25 的重複下標，正文以輸入列 r、座標 a、輸出詞 j 分開。
- p27 負採樣 loss 的符號依 NIPS 式 4 修正，與 σ−label 更新一致。
- p28 的 3/4 次方數字另外正規化，保留原始／次方／機率三欄。
- GloVe 使用 steam；Xi 是 context 列總量；機率式、自由 bias 與最後計數加權是模型設計步驟。
- ice／steam 原文比值和已四捨五入機率重算值分開保留。
- GloVe 三詞練習句為講義將官稿中心／context records 重排；程式、Notebook、results provenance 已一致。
- Food eat 從未當中心，經驗條件分布未定義；圖中遮罩並標 no observed center。V[eat] 保持初始化，U[eat] 仍參與 softmax。
- Food loss 使用「整體降低」，保留約 850 步局部上升的實際曲線。
- NIPS 片語正確率為 Table 3，Table 2 是題目例子。
- 類比使用完整 cosine 並排除題目三詞，明定原向量 offset 與正規化約定。
- p41 的 hiding:hit 以 hitting:hit 說明誤植。
- p47 保留精確 log-sum-exp 與 margin loss；正確類別排第一仍可有正 loss。
- soft target 的 entropy floor、CE=H+KL、KL 方向，以及兩組手算數字完整保留。

## 驗證

- sources/notes/20261121-fall2017-wordembeddings-full-author-structure.json
  - 章節／題目指向、HTML 元素、圖片尺寸與 alt、當地連結、table 語義與 scroll wrapper、每篇一張高優先圖片：0 問題
- sources/notes/20261121-fall2017-wordembeddings-full-author-katex.json
  - 375 個公式，strict KaTeX 0 error
- sources/notes/20261121-fall2017-wordembeddings-full-notebook-execution.json
  - Python 3.12.14／NumPy 1.26.4，22 code 全成功、6 PNG、0 error
- sources/notes/20261121-wordembeddings-independent-peer.json
  - /root/wordrepr_sequence_continue 已獨立重建數值
  - 122 個嚴格通過群組、852 個比較值，最大絕對誤差 2.2871e−14
  - 另外 4 個跨 runtime food 軌跡比較如實列為嚴格差異，報告已追到浮點敏感性
  - 同一已存參數的 NLL／機率／梯度最大誤差 9.992e−16
  - 原 runtime 同加總次序重播 51 個 history points 與最終 V／U，差異為 0

數值設定與結果沒有為了跨 runtime 軌跡一致而改動。Notebook、README 保留具體執行條件。所有作者已啟動的持久程序均已 drain。

## 課表整合範圍

- u_tDdcpkgJI 為週四 10/19 錄影，在 r011 和 r013 重用。
- -GPs7mrRWiY 為週一 10/16＋10/23 錄影，r012。
- official material: mlds2017-fall-171016-171019-wordembeddings-pdf
- 三個 paper material IDs 已寫在 sources 與 coverage。
- r011／r012 的 guest events、reports 仍是其他課表項目；這次只完成 Word Embeddings 影片與指定材料部分。
- canonical、catalog、app、production、build 均未修改。沒有 commit／push，沒有新增 hash 或完整性機制。

### Modern Web Guidance

- **responsive-table**：我保留數字表格的橫向比較與原生表頭，捲動容器加入 tabindex、region 與名稱，讓鍵盤使用者能進入寬表。依據：「Add a tabindex="0" attribute to the container」。
- **html**：我為所有原幀、論文頁與實算圖寫入實際尺寸，首圖優先、其他圖延後載入，避免長講義圖像載入時移動段落。依據：「specify width and height on all img tags」。

完整本輪檢索與讀取的兩份 guide 保存在 .qa/20261121-fall2017-wordembeddings-full-modern-guides.md。
