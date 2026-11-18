# 子空間 2016 作者交接

完整稿：sources/notes/20261116-thirtyninth-subspace2016-lesson.json。

40 節（34 主節、6 題組），24 選擇題與 36 詳解題；29 張正文圖（15 原幀、14 實算圖），Notebook 39 格／19 程式格／17 張 PNG。

## 教學主線

從非空集合與封閉性開始，以第一象限、交叉直線與平移平面給出反例。接著用原課 2×3 矩陣建立零空間與平行解族，再以同一個 3×4 矩陣串起 Null、Col、Row、兩個右側向量、特解加零方向、可逆列運算與秩分解。最後比較交集／聯集、單射／滿射，並用 Notebook 六個新矩陣重做。

PDF6 的向量和下標、PPT8 的 Null/range notes、PDF12 的欄空間一般情況皆已處理；Range 使用 1784 秒的完整四欄 span 畫面。

## 已完成的執行與核對

- 主程式採 Fraction 精確運算；Notebook 唯一完整執行已 actual exit 0。
- 獨立數值 peer：585 組、7,567 比較值、79 陣列、33 次列運算全部通過。
- 29 正文圖與 17 Notebook PNG 全部原尺寸閱讀；cell3/9 只刷新刻度／圖例。
- 作者 QA：557 式 KaTeX 零錯零警告、78 次本機引用、5 個可聚焦表格與 1 個 pre；分稿／題庫／selected 一致。
- Root 已完成全部來源及 34 主節／60 題的獨立全文審閱。

## 入口

- 分稿：part01–07；開放題：open01–03；MC：exercises。
- Notebook：notebooks/20261116-subspace2016.ipynb。
- 主程式：experiments/subspace2016.py；圖：experiments/subspace2016_figures.py。
- 閱讀：sources/notes/20261116-thirtyninth-subspace2016-reading.json；原尺寸：sources/notes/20261116-thirtyninth-subspace2016-native-review.json；作者 QA：sources/notes/20261116-thirtyninth-subspace2016-author-qa.json。
- 來源 peer：sources/notes/20261116-thirtyninth-subspace2016-peer-source-review.json。
- 數值 peer：sources/notes/20261116-thirtyninth-subspace2016-peer-numerical.json。
- 全文 peer：sources/notes/20261116-thirtyninth-subspace2016-root-content-review.json。

下一講 basis-dimension-2016 保留在 pending_related。正式合併、路線／課表與瀏覽器驗收由 root 接手。
