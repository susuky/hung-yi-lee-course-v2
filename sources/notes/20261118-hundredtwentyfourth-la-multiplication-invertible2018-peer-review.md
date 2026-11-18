# 第124批獨立審閱

**通過。** 兩章5處追加、3張原幀與14份來源卡已完成來源、數學、圖說及候選保留核對，沒有待修項目。

## 審閱範圍

- 官方PDF全文156頁、PPT156張與56份備註；156原頁逐張原尺寸閱讀。
- 兩片完整ASR219段：yO8lDzf4jMs 131段，d43mGvCnuBU 88段。
- 三張採用原幀全讀：1320秒第二列係數、2190秒外積與區塊網格、2226秒左逆反證。
- 原兩章155節、72完整題解、48互動題，以及兩本Notebook90格（44程式格）的來源與儲存文字輸出全文讀完。
- 最新5處追加HTML、14來源卡、4官方列14個原始連結全讀；root改寫的來源卡read已回讀。

## 精確計算

自行以Fraction重建矩陣乘法、列消去與逆，再用SymPy核符號等式；23項133值全部通過，未引用作者函式。實跑 `9c0ec98859a645e9b64f4db121bd5b68` exit 0。

包括兩個3×2外積、區塊6B／31B、2000000／2000次乘法、左右單側逆、兩個三階RREF、零方向及伴隨矩陣恆等式。來源的1×2區塊網格乘2×1網格產生一個區塊，內部純量矩陣仍為3×2，本文寫法正確。

## 候選保留

直接比較原稿、正式基線、最新additions與完整candidate；實跑 `ca87822e1483470e8a37d8b3d62000a5` exit 0。原155節HTML、203張圖、120題及53份來源卡全部保留。兩張新表格有可聚焦捲動區與th scope，40個新anchor的檔案及SPA節點有效。

| 章節 | 節數 | 圖數 | 完整題解 | 互動題 | 來源卡 |
|---|---:|---:|---:|---:|---:|
| matrix-multiplication-2016 | 76 | 89 | 36 | 24 | 30 |
| matrix-inverse-2016 | 79 | 117 | 36 | 24 | 37 |

本批沒有新增或修改Notebook。兩本舊Notebook程式與文字輸出已全讀；本輪執行的是獨立精算腳本，未重跑未修改的90格Notebook，也未重讀其舊內嵌PNG。

## 來源差異

2018 inverse第46頁確實把未知逆矩陣右下角h印成f，第40頁與正文為正確h；兩頁均已原生核對。兩版MM的首欄係數下標、standard matrix字樣與ASR的m/n、AB/BA混讀，皆依原頁／原幀與維度計算判讀。2018/2019一對一與映滿頁的reverse句位於形狀必要條件之後，正文解讀正確。

root把14份來源卡的製作進度文字改成教材範圍與版本差異，peer已全文回讀；latest additions與candidate一致。

2018 inverse整列含三片，本批完成d43，另兩片fOK-bLERPUM與vV2ff0xFPbw交125。該列在本批範圍保持partial，其餘3列complete；14個官方原始連結都保留。

## 報告

- `sources/notes/20261118-hundredtwentyfourth-la-multiplication-invertible2018-peer-source-reading.json`：156原頁＋3原幀逐張job、全部全文與ASR閱讀範圍。
- `sources/notes/20261118-hundredtwentyfourth-la-multiplication-invertible2018-peer-numeric.json`：23項133值獨立結果。
- `sources/notes/20261118-hundredtwentyfourth-la-multiplication-invertible2018-peer-candidate-review.json`：兩章保留、3圖、來源卡與官方列比對。
- `sources/notes/20261118-hundredtwentyfourth-la-multiplication-invertible2018-peer-review.json`：canonical passed。

正式整合與UI由root接續；peer未修改共享正式檔案。
