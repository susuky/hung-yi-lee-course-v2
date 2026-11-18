# HW5 文字風格轉換：獨立互審

**結論：通過，可交正式整合。** 全部 50 節、50 題、32 張採用原幀與 9 張實算圖已完成核讀；操作步驟和題解的修正已重新讀回。沒有待修項目。

## 完整來源與閱讀

- 原片 IBjCkt4eJCg，共 2,370.107 秒。完整閱讀 70 段 medium ASR；另看 12、2250、2340 秒原幀，核對開頭標題、結束問答畫面與最後頭像。作者保存的振幅紀錄顯示後段 RMS 約 8.73e−5、2.70e−4、6.66e−6；講課 100–130 秒為 0.10776。紀錄使用 ASR 核讀與振幅觀察的用語。
- 官方 HW5-1 PDF 全 34 頁、PPTX 抽文及 14 份非空備註已讀；HW5-2 與 HW5-3 的內容由後半原片、口述和 part2.py 補齊。
- Dai 等人 ACL 2019 原論文完整 11 頁，涵蓋 soft embedding、三個 loss、Conditional／Multiclass 判別器與實驗表。
- 原 repository 的 15 份核心檔案共 1,905 行全部閱讀，包括 Transformer、train／main／data／test／utils／part2、evaluator、README、sweep 和三份資料組裝程式。
- 實驗主程式 476 行、原輸出評分程式 114 行，以及整份 Notebook 的程式、文字和已執行輸出已讀。

## 獨立數值

報告：sources/notes/20261114-twelfth-hw5-text-style-transfer2020-peer-numerics.json。

**1,243 項檢查通過，包含 69,568 個數值與 9,796 個精確文字值；最大絕對差 2.8610×10⁻⁶，0 failures。**

以 functional linear／QKV／pre-LN Transformer 另寫前向計算。生成時採完整前綴重算，與作者沿原碼使用的逐步 cache 互相對照。沒有匯入作者模型進行重算，也沒有重訓。

重建並核對全部 240 句、詞表、token／length／style 與 176／24／40 切分。重載 initial、pretrain、final、self-only 四份保存權重，核對預訓練 40 句、完整模型 240 句與對照 240 句的生成、重建、分數和全部評估統計。原始 attention、80 組 CLS、位置梯度、共享表梯度、遮字結果和固定答案分數皆吻合。

另外逐句重算 copy／Conditional／Multiclass 共 3,000 筆 Yelp 輸出。BLEU 使用獨立 n-gram Counter、裁切計數與 brevity penalty，核對原評分器的逐句平均和 corpus 聚合。Conditional ref-BLEU 17.1108788、Multiclass 20.3086656 與保存結果一致。

## 機制與結果

原程式的具體行為已核對：padding_idx=None 的整表清零、Multi D 的 style 輸入差異、tensor2text 越過 EOS 繼續讀取、生成表示使用來源長度、共享 embedding 表的重複詞梯度，以及 mix 資料組裝重複讀同一來源。講義的修正與原始來源逐項對應。

三項 loss 的分母、−log p 對比 −p、soft embedding 的 logits 梯度、F／D 更新次數皆正確。D 參數凍結後，對 F 輸入的梯度路徑仍保留。

固定 F 更新預算 900 次時，self-only 與三項 loss 模型在 40 句的風格、內容骨架、名詞與重建四項均為 100%；講義保留同分結果。400 次預訓練已能選對評價風格，但名詞與內容保留為 0%，例句確實將 food 換成 staff。

負轉正與真實正面表示的中心近乎重合，可回查為兩組 20 句恰有相同文字多重集合。遮住 food 使生成轉成 soup，固定答案的每 token NLL 增量 0.7725488；重複 food 的逐位置梯度不同，共享表查回的累積梯度相同。

原 fastText 0.8 模型在目前 0.9.2 環境載入失敗、KenLM binding 未接通，結果中的 ACC／PPL 留 null；BLEU、原論文報告與新小模型各自保留來源及評估定義。

## 圖、題目、Notebook

32 張採用原幀和 9 張實算圖皆以原尺寸逐張觀看；另核開頭／尾段 3 幀。全部 50 題的正解、選項與題解已讀，題目數字與保存結果相符。

Notebook 共 45 格、21 個程式格，execution counts 1–21、0 errors。實際訓練包含 F 900、D 500 與 self-only F 900，合計 2,300 次更新。權重與數值由本次獨立前向計算核對。

獨立格式報告：sources/notes/20261114-twelfth-hw5-text-style-transfer2020-peer-format.json。9 條 KaTeX、41 張圖片尺寸／alt／caption、67 個本機引用、18 個表格與 8 個 pre 全通過。HTML 解析前後公式數一致；表格和程式區具鍵盤捲動入口。

## 已驗收修正

- Notebook 環境文字補入載入評分模組所需的 fastText 0.9.2 與 NLTK 3.10.4。
- analysis-command 寫明第 9 個程式格沿用第 6 格記憶體中的模型；另開工作階段可呼叫 lab.load_trained("final")，接收七個返回值。
- 跟做標題直接寫「把更新次數降到 400」，與兩分支的 200＋200 設定一致。
- 第 1 題題解改成直接引用 overpriced food, terrible service，與打散後的選項相合。
- 作者更正的三個站內路由，以及資料 helper 的實際檔名已讀回。

閱讀明細：sources/notes/20261114-twelfth-hw5-text-style-transfer2020-peer-reading.json。
