# Minecraft 梯度下降補篇

作者稿完成，等待獨立審閱。

- 擴寫 gradient-descent-geometry-2016，接在 finite-descent-range 後。
- 新增6節、6題選擇題與4題開放題，8張原幀與2張計算圖。
- 原片 wzPAInDF_gI 全36段創作者字幕、100.38秒已讀；34候選幀、10張原尺寸候選，採8張。
- 既有38節正文完整讀過，正式檔尚未合併這次新增內容。
- Notebook12格、6格程式、2張PNG全部執行；兩圖標籤加白底後，正文與Notebook圖再以原尺寸核對。

## 核心算例

同一起點(0,0)，L=10+x²+y²+1.8xy−1.5x−1.5y。只改x或y到1，loss都為9.5；同時到(1,1)為10.8；各走0.5則為9.45。學習率與座標位移的關係為s=1.5η，下降範圍0<η<2/3.8。Hessian特徵值0.2、3.8皆正，最佳一步η=5/19，loss=715/76。

## 檔案

- 新增內容：sources/notes/20261115-twentyfourth-minecraft-gd2016-additions.json
- 合併草稿：sources/notes/20261115-twentyfourth-minecraft-gd2016-lesson.json
- 閱讀／原尺寸圖／作者QA：同base的reading、native-review、author-qa記錄。
- Notebook：notebooks/20261115-minecraft-gradient-descent.ipynb
- 程式：experiments/minecraft_gradient_descent2016.py
- 結果：experiments/output/minecraft-gradient-descent-2016/results.json

## 審閱重點

對照三次移動與99秒末段，檢查文字所說的站位和較高平台；核對全部新增公式、6題選項與4題解答。這裡的數字算例明列為講義設計，圖中loss來自同一函數。整合時以新增內容合併最新正式檔，保留其他已存在的38節。


## 獨立互審

已通過，報告：sources/notes/20261115-twentyfourth-minecraft-gd2016-peer-review.json。71個數值、59式、10正文圖與2張Notebook輸出均通過；待根代理正式整合與瀏覽器檢查。
