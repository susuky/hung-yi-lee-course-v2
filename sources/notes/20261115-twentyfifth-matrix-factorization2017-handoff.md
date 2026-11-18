# 矩陣分解 2017：作者交接

正文 sources/notes/20261115-twentyfifth-matrix-factorization2017-lesson.json。68節、24互動題＋48演練、54正文圖（25原片、24計算、5同年秋季TA）。Notebook43格／21程式格／16圖已實際執行。191式與97本機連結、10個可鍵盤捲動表格通過作者QA。全部正文圖與Notebook輸出已逐張原尺寸檢視。

## 來源與範圍

2017春季官方MF.mp4完整1369.188秒。47段全片辨識＋32段局部補辨識、8頁PDF／8張PPT及1則notes全文讀完。2017秋HW5原稿36頁／36張／3notes，歷史保存同稿另36張／3notes；Koren2009全8頁、Harper2015全20頁與ML-1M README157行全文已讀。Spring原片口述HW6，原競賽已定位，Spring專屬原作業稿未取得；本文使用的36頁與資料明確標Fall HW5。

## 讀這篇會得到什麼

從五人四角色的原表出發，逐步算內積、形狀、SVD、遮罩、偏差與正則。原片的五個藍字補值可由完整20格的rank2 SVD重現；只學15格時得到另一組結果。講義保留三seed差異、不可唯一辨識的反例、手算一次梯度與ALS。

同年課程電影資料899873筆，搭配官方ML-1M1000209筆，各自保留ID和切分。真實模型41組＋toy9組，共151640 Adam更新；另30個baseline候選。包含rank、bias、正則、標準化、DNN、電影類型、裁切、冷啟動、頻率群與失誤個案。強正則32維course test平均.866120707；時間切分雙bias基準.957024439優於此設定MF.966005112與genreMF.958549839，原結果均保留。

## 固定檔案入口

- 數值互審：sources/notes/20261115-twentyfifth-matrix-factorization2017-peer-data-guide.md
- 完整來源：sources/notes/20261115-twentyfifth-matrix-factorization2017-reading-progress.json
- 圖片：sources/notes/20261115-twentyfifth-matrix-factorization2017-selected-assets.json、sources/notes/20261115-twentyfifth-matrix-factorization2017-native-review.json
- 執行：sources/notes/20261115-twentyfifth-matrix-factorization2017-notebook-run.json
- 作者QA：sources/notes/20261115-twentyfifth-matrix-factorization2017-author-qa.json

作者以NumPy另算39主模型selected/final三分割共234組、71996142預測，最大差約1.31e-6。Notebook另訓練seed73兩模型1760更新。最後僅重執行顯示相關六格，0訓練更新。

Root接完整來源／正文互審，Gated接獨立數值。共享網站檔案交root整合。
