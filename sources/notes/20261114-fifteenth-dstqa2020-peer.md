# 對話狀態追蹤：完整互審通過

- 審閱者：/root/fifth_vocoder_resume
- 完成：2026-11-14T17:01:57.443411+00:00
- 狀態：passed；沒有待修項目。
- 作者稿：sources/notes/20261114-fifteenth-dstqa2020-lesson.json

## 實際讀取範圍

56節正文、56題的所有選項與題解、全片90段ASR、官方27頁PDF/PPTX及16份非空notes均已核讀。TRADE、MultiWOZ、SGD、Gao閱讀理解式DST、DSTQA v2與SimpleTOD v1六篇共73頁全文文字已讀；CrossWOZ本輪重讀第1–4頁，前一輪NLP Tasks peer已讀其全14頁。

32張採用原幀和10張實算圖均逐張以原尺寸閱讀。第04圖改版後已重新看到完整1550×791輸出，0–1機率色階、36/39邊界與索引38注意力對得上；第02圖先前截斷的輸出已重取，完整看過才列入紀錄。

Notebook全部43格、21個程式格及保存輸出已讀。21格執行次序完整、0 errors；本輪沿保存權重核對forward與20組評分，原作者兩個模型各600次更新的執行紀錄保留。

## 獨立數值

37,029項檢查、4,469,832個浮點數、623,891個精確值全部通過，最大絕對差4.579982956e-6。另寫NumPy float64雙向GRU、attention、gate/span和序列解碼，重建資料、切分、批次計畫、20組評估、保存陣列以及pointer、graph、span、DB與指標手算；沒有載入作者模型實作，也沒有訓練。

主要結論均保留：只讀當輪在test teacher為96/144、rollout為72/144；加入舊狀態正常144/144；倒序teacher82/144、rollout48/144、slot675/864；新指代句仍144/144。資料中216個COPY目標有168個在當輪出現，對應4/6和3/6的整輪上限。這些比例、逐輪錯字與後續KEEP均能由原始預測重建。

## 來源與實作條件

TRADE的none是完整狀態中的未設定；SGD的none是沿用。DSTQA v2的圖由前輪預測建立，context gate與建圖訓練分別有來源定位。Gao的changed gate、oracle dev表及SimpleTOD v1的標記／初始化消融也依各自原文版本核過。

實驗的rollout輸入採模型前態，但gate目標仍由gold前態定義；正文同時報gate與最終state字串。比較模型共用初始化和批次；實體名稱切分、字元重疊、共享模板都已明寫。圖04中的36–39是從0起算，gate讀取和start/end解碼各有用途。

## 已同步的修正

1. 11張表補caption及對應的鍵盤捲動區名稱，draft、parts和共用作者helper同步。
2. MultiWOZ統計來源由PDF5改成PDF6 §4.1–4.2。
3. DSTQA PDF7連結改標§5.1「以前輪預測建立圖」；context gate維持其PDF6來源。
4. test-000圖文明示36–39為零起始索引。
5. 1980秒原幀圖說改成實際可見的服務說明與contact_name欄位說明兩條編碼箭頭。
6. 作者補第04圖共用0–1機率色階並同步Notebook嵌圖；peer同步draft／part4／helper／selected-assets尺寸與色階圖說。

模型、權重及數值輸出保持原樣。沒有重跑assemble或修改正式網站檔。

## 最後格式

56節、56題、42圖的尺寸／alt與本機檔案一致；61個獨立本機引用、39個PDF定位均有效。1條KaTeX、11表、8個pre、43格Notebook／21code全過，0 errors。

詳細紀錄：
- sources/notes/20261114-fifteenth-dstqa2020-peer-numerics.json
- sources/notes/20261114-fifteenth-dstqa2020-peer-reading.json
- sources/notes/20261114-fifteenth-dstqa2020-peer-format.json
- sources/notes/20261114-fifteenth-dstqa2020-peer-scoped-fixes.json
