# 第125批獨立審閱

**通過。** 四處追加、三張原圖、兩份新來源卡已完成全文、原尺寸圖像與精確運算審閱，無待修項目。

## 來源與圖像

2018／2019兩份inverse教材共90頁PDF、90張PPT、34份notes沿用第124批已完成的同源全文與90原頁原生閱讀記錄。兩支新片完整146段ASR已逐段讀完：fOK-bLERPUM 85段、vV2ff0xFPbw 61段。

本輪三張採用原幀全部獨立原尺寸讀取：

| 原幀 | 核對內容 | peer job |
|---|---|---|
| fOK 1116秒 | 3D→2D→3D與2D→3D→2D的兩條往返 | 61a2e17fde3248e7b6f8d997ed8d905a |
| vV2 462秒 | 三個基本矩陣分別作用於原A的完整結果 | 98c7b763c5b443f3a76d5d78c10d5374 |
| vV2 732秒 | 交換、縮放、加列的三個逆操作 | 13b13ec52a644fec94bd005618edf3c1 |

1116秒圖說明寫A滿列秩、rank2，取B=C0才得到AB=I2；上排以非零核方向z說明BA=I3無法成立。462秒E2A第二列為(-8,-20)，E3A最後列為(5,14)；732秒−4的還原係數−1/4、加2倍的還原係數−2，皆與原幀一致。

25個錄影時段對照、5個版本觀察、兩列6個官方連結與兩份新來源卡已全文讀完。片中作業二是助教講解預告，這兩個錄影檔未包含作業解說。

## 獨立運算

自行以Fraction矩陣乘法、Gauss–Jordan消去求逆，再以SymPy展開A(v+tz)-Av；3包15項128個精確結果全部通過。實際執行 `4a7024ad63af42658f47fddb33c506ae` exit 0。未引用作者函式。

## 候選保留

以124正式fresh基線比較完整candidate，實跑 `daacb131539a4b28a2b53aaa91644d16` exit 0。

- 原79節HTML、117張圖、36完整題解、24互動題及37來源卡完整保留。
- 最終79節、120張圖、60題、39份來源卡。
- 新課表的可聚焦捲動區已補region與aria-label，表頭scope正確。
- 原課表href在course-map逐字保留；來源卡和課文連結指向相同公開教材／影片，包含YouTube短網址與完整網址的對照。
- 125只擁有2019新列r011；2018共用r012仍由原124 claim管理，三支影片在125完成後已覆蓋完整。

本章Notebook為45格，全部來源與儲存文字輸出已在124讀完；125沒有新增或改動Notebook。本輪實跑獨立精算，未重跑未修改的45格或重讀舊內嵌PNG。

## 報告

- `sources/notes/20261118-hundredtwentyfifth-la-find-inverse2018-peer-source-reading.json`
- `sources/notes/20261118-hundredtwentyfifth-la-find-inverse2018-peer-numeric.json`
- `sources/notes/20261118-hundredtwentyfifth-la-find-inverse2018-peer-candidate-review.json`
- `sources/notes/20261118-hundredtwentyfifth-la-find-inverse2018-peer-review.json`

正式整合與瀏覽器檢查由root接續。peer未修改共享正式檔案。
