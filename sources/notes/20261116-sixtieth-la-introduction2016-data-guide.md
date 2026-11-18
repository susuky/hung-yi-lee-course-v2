# 第 60 份：獨立互審資料導讀

課程：linear-algebra-introduction-2016；BASE：20261116-sixtieth-la-introduction2016。

## 已有結果

主資料、seed 80 基線與 20 個可調實驗都已保存，直接讀取即可。主計算和整本 Notebook 都已有實際 exit 0；不用再執行 build 取得相同資料。

|資料|packets|arrays|數值|
|---|---:|---:|---:|
|experiments/output/linear-algebra-introduction-2016/main/calculations.json|32|239|9409|
|experiments/output/linear-algebra-introduction-2016/notebook-seed80/calculations.json|32|239|9409|
|experiments/output/linear-algebra-introduction-2016/notebook-seed80/editable-controls.json|20|149|6687|

## 程式與資料格式

核心 experiments/la_introduction2016.py；繪圖 experiments/la_introduction2016_figures.py。每個 packet 有 label、arrays、exact、info。arrays 是二維浮點串列；向量為單欄、純量為 1×1。exact 保存同形的 SymPy 字串；零欄的 null_basis 可能是 n 個空列。影像 SVD 和生成影像沒有假造精確分數。

main 與 seed80 的 cases 有 24 組，fresh 有 8 組：兩組可逆系統、兩組相容 rank1 系統、兩組矛盾 rank1 系統、兩組超定最小平方。fresh 的矩陣可直接用獨立列運算／最小平方重建。所有新圖由保存的資料繪製。

各欄貢獻為 A·diag(x)；analyze 的 particular 將自由變數設 0；least_squares 使用 A.pinv()·b，normal_residual 是 Aᵀ(b−A xhat)。filter packet 的 projector_residual 檢查 P²−P，A 則允許兩方向任意實數增益。

卷積採索引外補零、完整長度 n+m−1。time_varying 在固定視窗內左側補零、右側捨去。resistor_network 的 branch_currents 依序為節點1向地、節點2向地、節點1流向2。SVD 的單個向量可因符號而異，以分解重建、正交性、尾端誤差等關係核對。synthetic_image 的原矩陣先限制到 0–1，重建數據未再裁切；顯示固定灰階 0–1。storage 計同精度數字數，r=0 的比例在 info 中寫為字串 ∞。

## Notebook

notebooks/linear-algebra-introduction-2016.ipynb：45 cells、22 code，全數執行，22 PNG。cell 1 內嵌完整 CORE_SOURCE／FIGURE_SOURCE；cell 3 才建立 seed80 基線。局部互審可只執行 cell 1 加目標格，OUT 指向 peer 自己的目錄，避免覆蓋作者資料。remember 直接以完整控制名稱為 key 存 packet，重跑一格會只替換該 key。

|控制|code cell|主函式／圖|
|---|---:|---|
|system|5|改右邊或係數，讓解的型態改變|
|columns|7|看每個輸入替輸出加了多少|
|superposition|9|走兩條路，檢查線性組合|
|model_checks|11|用一組數字抓到非線性|
|basis_recovery|13|換一組探針，再找回系統|
|nonlinear_probe|15|讓藏起來的交互項現形|
|least_squares|17|給四個要求，找兩個最合適的參數|
|near_singular|19|把兩條線轉到幾乎平行|
|divider|21|改電阻，調整固定增益|
|network|23|從電流平衡算兩個節點的電壓|
|channel|25|訊號混在一起後，試著解回來|
|convolution|27|移動一小段回應，組成卷積矩陣|
|time_varying|29|交換延遲和增益的順序|
|prediction|31|用小資料算出斜率與截距|
|filter|33|替兩個方向設定不同增益|
|toy_svd|35|先用四個像素改保留項數|
|image|37|用同一張數值圖逐次加回細節|
|storage|39|把課堂上的壓縮比算得更精確|
|tiny_storage|41|找出小圖何時開始省空間|
|fresh_system|43|自己生成一組沒看過的方程式|

各格的可調參數與適用尺寸寫在前一個 markdown cell。system 支援長方形／無解／無窮多；near_singular 使用非零 epsilon；電阻均為正；channel 使用可逆方陣；prediction 至少兩個不同 x；direction_filter 使用非零二維方向；影像 rank 是 0 到較小邊長的整數；fresh_system 的 rows/cols 是 2–6，mode 為 consistent 或 shift_last。

## 圖像與來源

主圖清單：assets/diagrams/linear-algebra-introduction-2016/figures.json。講義 50 張圖及圖說：sources/notes/20261116-sixtieth-la-introduction2016-selected-assets.json。22 張 Notebook 圖：sources/notes/20261116-sixtieth-la-introduction2016-notebook-run.json。作者全部 72 張（26 原幀、24 主圖、22 Notebook）已逐張原尺寸讀過。

作者局部視覺修正：main18／NB33 向量標籤分開；main20／NB35 殘差文字對比；main21／NB37 影像列間距。僅刷新這三個案例，主資料、seed80 基線及原 custom 檔都保留。生成器會讀最新繪圖檔，Notebook 內嵌亦已同步。

來源包：sources/notes/20261116-sixtieth-la-introduction2016-peer-source-preparation.json/.md。16 PDF/PPT、72 cues 完整口述、265 候選幀、26 入選原幀；PPT 9 頁實質備註。原 PDF p2 受動畫遮罩影響，以120秒原幀／PPT補足三條式子；p7 方框 Linear System 為平方反例的錯標；彩色圖的計數以單通道寫明，三通道同秩時比例相同。此課表列沒有另附題單或助教片。

## 題庫與實際程序

36 道完整解：sources/notes/20261116-sixtieth-la-introduction2016-practice.json；24 MC：同 BASE-mc.json。題目精算 104 組、247 值：同 BASE-practice-calculations.json，腳本 .qa/20261116-sixtieth-la-introduction2016-practice-calculations.py。正文分 part1–3，每份18節；組裝 lesson 共60節，後6節是練習。

- main: 43dcab2e7c5f4e1792776d93385893c7，已觀察 actual exit 0。
- figures: f169c41f80ac45aabbbbd9851a2500f6，已觀察 actual exit 0。
- notebook_generation: 80bc39360f0c447f9e83fa2bf99a5911，已觀察 actual exit 0。
- notebook: 1362d4a2373f4bf99d6b4e9cd4c53a38，已觀察 actual exit 0。
- practice_calculations: cc061429ad064a91b9457e503505bdae，已觀察 actual exit 0。
- visual_refresh: 2c05c1056aea4a73a84ce6a1799a5f0f，已觀察 actual exit 0。

作者未跑 shared build/browser，未改 catalog/routes/docs，未 commit/push。獨立數值、參數更動與 native 互審完成後，由 root 做正式整合及桌面／手機檢查。

作者組裝原程序 740a2730e3b140878b9394bbd9a0c203 已觀察 actual exit 0。
