# 秩、乘積與旋轉：作者交接

- 稿件：sources/notes/20261116-fortyfifth-rank-review2016-lesson.json
- 74 節（68 主節＋6 題組），24 MC＋36 詳解，53 圖（25 原幀＋24 實算＋4 課堂頁）。
- Notebook：notebooks/20261116-rank-review2016.ipynb，43 格／21 code／19 PNG，唯一主執行 exit 0；cell31 僅局部刷新空基底文字。
- 來源：90 ASR、26 PDF／26 PPT、7 非空 notes；26 PDF 原頁、12 接觸表、全部採用圖已作者原尺寸核讀。
- 844 式 KaTeX 零錯零警告；正文與7 parts、24 MC完全對齊。
- 主數值已獨立 passed；seed73/custom 與操作入口由 Gated 收 canonical，root 接全文題解及UI。

## 圖像與數據

完整 inventory 見 selected-assets、native-review、notebook-run。所有原始矩陣與主／新種子輸出固定，peer 沿保存資料核算。

## 來源處理

PDF21 的 singleton 標籤反置已依 cu=0 更正；第20–26頁明列課件補充。RB非零列只用作秩上界；等號要求中間維度的滿列／滿欄條件；影像低維說明以線性子空間模型為條件。基本矩陣行列式引理與逆排列同奇偶性均已補證。

## 互動頁

assets/interactive/rank-review2016.html。預設v=(1,2)，3–4–5旋轉；五預設、角度滑桿與數字、輸入x/y、Enter更新、重設及返回講義。90／270度rank0；180度rank1；v=(0,2)在預設角度輸出0但映射rank1。正式瀏覽器由root驗收。
## 數值與 Notebook 獨立互審

已通過：2,015 個陣列、113,913 個保存值，8,301 組獨立核對及 244,945 個比較值。24 張主計算圖、19 張 Notebook PNG、43 格原碼與文字輸出、32 組實際控制操作均完成。

數值報告：sources/notes/20261116-fortyfifth-rank-review2016-peer-numerical.json

計算圖／Notebook 報告：sources/notes/20261116-fortyfifth-rank-review2016-peer-computed-notebook-review.json
