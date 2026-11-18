# 第77批：座標與線性映射獨立互審
結果：**passed**。更新：2026-11-17T11:55:33.474980+00:00

## 覆算與實跑

獨立使用有理數高斯消去求解、反矩陣、RREF、秩、核與欄空間，逐項對照作者保存的矩陣、形狀、NPZ數值和判定。參考程式未匯入作者核心。

| 範圍 | 案例 | 陣列 | 精確值 |
| --- | ---: | ---: | ---: |
| 作者 main | 38 | 444 | 1,924 |
| 預設 Notebook | 24 | 280 | 1,194 |
| 作者修改版 Notebook | 24 | 280 | 1,201 |
| 同儕實改控制格 | 24 | 280 | 971 |
| 合計 | 110 | 1,284 | 5,290 |

相同的5,290個NPZ值與374個判定也逐項通過。正式Notebook的24個控制格全部實際執行，83個可改欄位全改，產生25張圖；控制格無error、stderr或warning。局部顯示修正沿用原保存packet。

36題完整解答與24題選擇題全部讀完；32個數值題共115組比較、365個精確值重新計算通過。4、6、14、19題的一般證明逐式檢查。三段刊出的Python程式直接由HTML抽出執行，並核對產生的矩陣變數。

## 逐張圖面

102張唯一圖片全部以原存尺寸native開啟：29張主圖、25張預設Notebook圖、25張同儕改參圖、22張官方頁與1張作者原遮擋案例修後圖。官方頁的圖說與alt逐張對上原題及手寫內容。正式65主節、36完整解、24選擇題與51圖說全讀。

## 已修正項目

- 座標路徑footer改成左側以B還原輸入、右側以C⁻¹讀取輸出座標。
- 投影圖去掉覆蓋紅色投影向量的重複綠箭頭；反射圖保留平面內分量。
- 座標圖例改為自動選位；原x=(-3,4)端點已完整顯示。
- 內積圖採「用BᵀB，從座標算出實際內積」，同一個diag(2,3)案例的座標內積0與實際內積−5均清楚。

## 來源範圍

兩份官方教材共32頁PDF／32張PPT，由root與作者完整閱讀；本同儕另逐張讀22張採用原頁並核對所有刊出題意及算例。官方Drive錄影回傳404，來源維持blocked；本篇沒有宣稱取得影片、逐字稿或原片幀。

完整逐項紀錄：
- `20261117-seventyseventh-la-exercise-4-4-4-5-2021-peer-independent-numerics.json`
- `20261117-seventyseventh-la-exercise-4-4-4-5-2021-peer-controls.json`
- `20261117-seventyseventh-la-exercise-4-4-4-5-2021-peer-practice-computations.json`
- `20261117-seventyseventh-la-exercise-4-4-4-5-2021-peer-native-review.json`
- `20261117-seventyseventh-la-exercise-4-4-4-5-2021-peer-content-review.json`
- `20261117-seventyseventh-la-exercise-4-4-4-5-2021-peer-source-reading.json`

未解決finding：0。
