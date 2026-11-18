# Network Compression 2019 交接

## 固定稿

- Lesson: network-compression-2019
- Draft: sources/notes/20261116-twentyninth-compression2019-lesson.json
- Parts: sources/notes/20261116-twentyninth-compression2019-part01.json, sources/notes/20261116-twentyninth-compression2019-part02.json, sources/notes/20261116-twentyninth-compression2019-part03.json, sources/notes/20261116-twentyninth-compression2019-part04.json, sources/notes/20261116-twentyninth-compression2019-part05.json, sources/notes/20261116-twentyninth-compression2019-part06.json, sources/notes/20261116-twentyninth-compression2019-part07.json, sources/notes/20261116-twentyninth-compression2019-part08.json, sources/notes/20261116-twentyninth-compression2019-part09.json
- 84 節；24 選擇題＋48 開放題；93 張圖（63 原幀＋27 實算＋3 HW8 原頁）。
- Topic／level：基礎與訓練／進階。

## 完整來源與閱讀

六段原片共 3,673.031406 秒，131 段全片 ASR＋52 段補轉錄。34 頁主 PDF、34 張 PPT／17 則 notes、31 頁 HW8 PDF／31 張 PPT／1 頁報告與原始手把手、FAQ。16 篇主論文共 214 頁均全文讀完，53 張重要原頁逐張開圖。來源 cache ID ml2020-small-v6 指向官方 2019 Small(v6)。正式課表對應 2019 r015 與 2020 r011-lecture；2020 HW7／TA 為各自來源。

Reading: sources/notes/20261116-twentyninth-compression2019-reading.json
Native: sources/notes/20261116-twentyninth-compression2019-native-review.json
Selected/caption: sources/notes/20261116-twentyninth-compression2019-selected-assets.json

## Notebook 與數值

notebooks/20261116-network-compression2019.ipynb，41 格／20 程式格／17 PNG，完整執行 0 error。兩個新 seed73 模型共 752 更新；後續只刷新顯示格，0 新訓練。全部 17 PNG 已原尺寸看過。

44 組訓練共 63,920 更新。獨立數值報告核 27,687 組／1,852,602,030 個值，包含 724 停點與 680 完整保存更新；逐步參數未保存的區間按已存 order/loss/norm 紀錄界定。輸出根目錄 experiments/output/network-compression-2019/。

## 作者與互審

133 式 KaTeX 零錯誤／零警告；本機連結、圖片尺寸、9 份 parts、題庫一致。作者逐張核 93 正文圖＋17 Notebook 圖，保留全部已收到的 peer 修訂。數值報告 sources/notes/20261116-twentyninth-compression2019-peer-numerical.json 已 passed；root 9 篇 99 頁來源 peer 已 passed，其餘 7 篇 115 頁由完整 peer 接手。

尚由 Transfer 落 canonical 全篇 peer，root 做正式整合與 UI。請以目前 fresh draft/parts 為準，勿重跑 assemble 或主訓練。
