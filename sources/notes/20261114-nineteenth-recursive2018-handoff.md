# Recursive Network 2018：作者交接

正式稿已完成，等待完整互審與桌機／手機整合。

- 正式稿：`content/lessons/recursive-network-2018.json`
- 草稿：`sources/notes/20261114-nineteenth-recursive2018-lesson.json`
- 分段稿：`sources/notes/20261114-nineteenth-recursive2018-parts.json`
- 50 節、50 題附解答、51 圖：34 原片關鍵幀、9 實算圖、1 官方頁、7 TA 頁。
- Notebook：`notebooks/20261114-recursive-network2018.ipynb`，35 格／18 程式格／9 PNG，全部實際執行。
- 實驗：`experiments/recursive_network2018.py`。
- 結果與 18 組權重：`experiments/output/recursive-network-2018/`。

## 來源與圖像讀取

完整 1497.794 秒、960×720 原片已取得。發布字幕檔只有時間戳、沒有可用文字；全文閱讀 medium ASR 52 段，另針對 7 段模糊處讀完 54 則補轉錄。

官方 PDF 15 頁、PPT 15 張與 10 張非空講者備註、HW2-2 TA 26 頁全部閱讀。核心論文 50 頁全讀：RNTN 12、MV-RNN 11、Tree-LSTM 11、RNTN supplement 6、learned structure arXiv v1 10。

Native 逐張讀取：候選原幀 40（採 34）、官稿 15、TA 14（採 7）、論文關鍵原頁 12、實算 WebP 9、Notebook PNG 9。完整觀察在 native-review.json；所有採用圖另列 selected-assets.json。

## 實際訓練與結果

SST 原始切分 8544／1101／2210 棵樹全部解析；固定抽樣 1800／300／500 個 2–24 詞句，詞表 2144。六路線各跑 seeds 11／29／47，14 epochs、batch32、d16、Adam .006、weight decay 1e−5、gradient norm clip5、CPU2 threads。所有訓練在 Notebook 真正執行，完整 run 169.111 秒。

| 路線 | test root accuracy 三種子平均 | macro F1 |
|---|---:|---:|
| Mean/root | 38.0% | .253 |
| TreeRNN/root | 30.1% | .151 |
| ChainRNN/root | 27.0% | .243 |
| TreeRNN/all | 38.7% | .340 |
| RNTN/all | 31.1% | .210 |
| TreeLSTM/all | 39.1% | .312 |

root/all 監督改善、RNTN 負結果、TreeLSTM 與 TreeRNN/all 小差距都保留。所有 test 機率載入權重重新計算，18×500 份最大差 0。RNTN 中央差分最大差 5.49e−11；共用梯度相加最大差 7.45e−9。

其餘機制包括：operator 最小平方法 63 訓練／60 測試、MV-RNN 指定矩陣手算、Tree-LSTM 三份記憶相加。MV-RNN 只作機制算例，六路 SST 實訓清單已明列。

## 互審請特別留意

1. 錄影是 2017-03-24 上傳、2018 課程重用；2020 共用課程列還有其他內容。
2. MV-RNN 原文矩陣堆疊 [A;B]，投影片 [B;A]；正文說明交換 W_M 區塊。採 2012 原文線性矩陣合成。
3. RNTN 有 aa／ab／ba／bb 四塊，d 個 2d×2d 切片。教學使用負交叉熵。
4. Own binary Tree-LSTM 的葉／內部 bias 分開；標準 h=o*tanh(c) 引 Tai2015，與 learned-structure v1 的輸出慣例分開。
5. 固定權重改左鏈與重新訓練左鏈分別報告；強制左鏈的內部 dummy 標籤不作 all-node accuracy 結論。
6. Probe 圖固定 seed11；正文完整機率表使用三種子平均。not bad 的負向失敗保留。
7. HW2-2 baseline 門檻為 PPL<100、Correlation>.45。Correlation 是 sigmoid 配對判別器；參數列寫 GRU，圖中方塊卻寫 LSTM，正文照參數列陳述。
8. Learned-structure 讀取 arXiv 2016-11 v1、投稿 ICLR2017，未當作最後修訂版。

## 作者檢查

KaTeX 23 組公式、65 本地引用、51 圖、50 題均通過。圖片都有 intrinsic width／height、alt、說明與來源；首圖 eager/high，其餘 lazy。表格使用既有 table-scroll、th scope 與可鍵盤捲動的命名區域。實際讀完 modern-web-guidance 的 html、performance、responsive-table，共 943 行；應用規則包括 “specify width and height”。

Notebook 主訓練後，只重跑 setup/data/toy/shared-gradient 四格，把 float(loss) 改為 float(loss.detach())；數值相同。另精確化整句標籤與 MV 算例的 Markdown，未重訓。

Claim 保持 in_progress／reviewed:false，階段 peer_ready。待 root 完成獨立互審與瀏覽器整合。
