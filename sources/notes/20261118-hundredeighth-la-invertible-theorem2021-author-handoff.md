# 第108批：可逆矩陣定理與兩段構造證明

本批以 matrix-inverse-2016 為唯一目標章，增加2節、20張原影片畫面；24題互動與36題詳解、既有45格Notebook沿用。

## 新內容

- 從每個標準基底 e_j 的唯一解 c_j 排出 C，逐步證明 AC=I、CA=I，再接回逆映射的線性。
- 從 R=PA 的零列選 b=P^(-1)e_i，造出0=1；再用原課B寫出所有可解右側、完整解族與兩欄右側的實跑短程式。
- 10個已有段落補20張動畫步驟原幀，涵蓋一對一的「至多一解」、映滿、rank、RREF與左右單側逆。

## 已讀來源

兩片全片ASR共84 cues；18頁PDF文字與原生頁面、18張PPT與10則notes；406候選幀的14張接觸表，20張採用畫面逐張原尺寸審閱。三年課表21列已依實際HTML映射影片起點與PDF頁碼。兩片2020/10/16上傳，2021–2023課表沿用。

材料取得與完整閱讀詳見 sources/notes/20261118-hundredeighth-la-invertible-theorem2021-source-reading.json；逐項與舊章比較詳見 sources/notes/20261118-hundredeighth-la-invertible-theorem2021-source-comparison.json。19項精確檢查通過，刊出的9行程式已在既有Fraction模組跑出兩欄右側 [[0,1],[0,0],[1,0]]。

## 交接

完整增量在 sources/notes/20261118-hundredeighth-la-invertible-theorem2021-additions.json；peer canonical 使用 sources/notes/20261118-hundredeighth-la-invertible-theorem2021-peer-review.json。根端三支script為 .qa/20261118-hundredeighth-root-integrate.py、-finalize.py、-aggregate.py。

先整合107，再將108增量套入fresh formal。預期77節96圖變為79節116圖，題目仍60。既有proof材料與期中複習的關係、過往reading紀錄保留。作者沒有修改formal/shared或執行root scripts。

待獨立peer與根端瀏覽驗收。
