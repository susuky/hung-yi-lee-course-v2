# 90 作者交接

特徵值練習章的 2022 複習擴寫已完成，作者與獨立 peer 檢查通過。主要檔案為 sources/notes/20261117-ninetieth-la-coordinate-eigen-review2022-lesson.json；逐節插入資料為 sources/notes/20261117-ninetieth-la-coordinate-eigen-review2022-additions.json。

| 項目 | 原章 | 最終候選 |
|---|---:|---:|
| 正文節 | 54 | 78 |
| 完整詳解 | 36 | 60 |
| 互動題 | 24 | 36 |
| 全部題目 | 60 | 96 |
| 圖片 | 49 | 75 |

新增 24 正文節、24 題詳解、12 題互動題、14 張來源原幀與 12 張計算圖。另有三張原幀補入座標系統、線性函數的座標表示、特徵多項式三篇既有講義。原章題目、來源與段落次序保留。

內容沿 Gram 雙向對應、四階題、冪等拆解、五次多項式，再走到三階左右特徵基底。五次多項式以 s² 代換完成推導；左特徵值題補完整基底、倍率合併與座標重建。來源的 −8、非零向量條件、零根分支與多項式符號均已對照原尺寸畫面。

作者四組保存 54 cases、758 arrays、4,435 values。獨立 peer 加入第三套後，五組共 64 cases、956 arrays、5,422 values 逐項核對通過。Notebook 有 13 code cells、10 組控制、31 欄，原值、作者改值與 peer 第三組皆完整實跑，各產生 10 張圖。

作者原生讀完 12 主圖、20 張 Notebook 圖、17 張刊出原幀，共 49 張。另已讀完 143 段 ASR、43 頁共用 PDF、24 張原始 PNG。KaTeX 1,307 條公式通過。

## 整合檔案

- 作者完整記錄：sources/notes/20261117-ninetieth-la-coordinate-eigen-review2022-author-handoff.json
- 檢查與執行：sources/notes/20261117-ninetieth-la-coordinate-eigen-review2022-author-qa.json
- 逐張讀圖：sources/notes/20261117-ninetieth-la-coordinate-eigen-review2022-author-native-review.json
- 獨立 peer：sources/notes/20261117-ninetieth-la-coordinate-eigen-review2022-peer-review.json
- 計算、題目、原幀對照：sources/notes/20261117-ninetieth-la-coordinate-eigen-review2022-peer-data-guide.md
- 三篇跨章補圖：sources/notes/20261117-ninetieth-la-coordinate-eigen-review2022-separate-existing-patches.json
- Notebook：notebooks/20261117-coordinate-eigen-review2022.ipynb

Root 依 main_insertion_plan 逐節插入，再套用七個主章原幀追加與三篇跨章補圖，接續正式頁桌面／手機閱讀與 finalizer。

### Modern Web Guidance

- 我依 responsive-table 為表格容器加上鍵盤焦點與可見表題，採用指引的 “Add a `tabindex="0"` attribute to the container”。
- 我依 accessibility 為表頭標上欄範圍，採用指引的 “Do use the `scope` attribute on `<th>` elements”。
