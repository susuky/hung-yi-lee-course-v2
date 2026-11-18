# 第120批獨立審閱

狀態：**passed**。新增消去律與負號推導、原幀圖說與來源均通過；沒有待修項目。

## 閱讀範圍

- 2018、2019 官方 PDF 各9頁，PPT各9張，備註各1份；共18頁、18張、2份備註全文讀完。
- Vector全片32段ASR讀完。逐張原生閱讀18頁PDF與666、786秒兩張採用幀，共20張圖片。
- 舊講義61節、36題完整解答、24題互動選擇全部讀完；新增1節、2處append、3圖說及7來源卡全部讀完，最後合併副本再讀3個受影響章節。

## 數學

消去律從兩邊加上相同反元素開始，反元素唯一性接著使用消去律。乘零由分配律與消去律推出，負一倍再由反元素唯一性接到三種負號位置。零向量唯一性直接使用加法單位元素的定義。推導順序正確。

獨立以Fraction係數的稀疏多項式重建16組計算，共28個結果；作者actual與expected兩欄共56個值均相符。沒有引用作者函式或SymPy。實跑job：`ba9b0d8f8db7493f8871fe4caa376e6c`，exit0。

## 來源與合併

錄影只到講稿第8頁；第9頁More Properties是公開教材補充，新增段落與來源卡已明寫。666秒手寫u、v的逐分量；786秒圈出零向量與反元素，均與圖說一致。

兩年度原課表2列、6個原連結已從保存的官方HTML獨立解析。2019保留長YouTube網址，2018保留youtu.be網址；原PDF沒有頁碼anchor。

保留比對實跑job：`89c2911aba704690867f7b5dca2bbbc7`，exit0。原61節、64圖、60題、21來源均保留，候選為**62節、67圖、60題、28來源**。新節緊接rn；55個公式定界符、圖片尺寸、鍵盤可捲動區域與新增本地／SPA連結均符合稿件。

本批沿用既有Notebook，沒有新Notebook或新執行操作。新增數式已用獨立腳本實跑。

## 檔案

- `20261118-hundredtwentieth-la-vector2018-peer-review.json`
- `20261118-hundredtwentieth-la-vector2018-peer-source-reading.json`
- `20261118-hundredtwentieth-la-vector2018-peer-numeric.json`
- `20261118-hundredtwentieth-la-vector2018-peer-candidate-review.json`

canonical JSON保存job：`79e459725a9d4e93b526632cbaf55f59`。正式整合與瀏覽器操作交由root接續。
