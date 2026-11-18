# Computational Graph：作者交接

狀態：作者完成，交由 Sequence 代理做完整獨立互審。

## 成品
- 草稿：sources/notes/20261115-twentysecond-computationalgraph2017-lesson.json
- 分段：sources/notes/20261115-twentysecond-computationalgraph2017-parts
- Notebook：notebooks/20261115-computational-graph2017.ipynb
- 閱讀：sources/notes/20261115-twentysecond-computationalgraph2017-reading-progress.json
- 圖像：sources/notes/20261115-twentysecond-computationalgraph2017-native-review.json
- 作者 QA：sources/notes/20261115-twentysecond-computationalgraph2017-author-qa.json
- 68 節、68 題、78 張正文圖：52 原幀、23 實算、3 助教圖。
- Notebook 45 格／22 程式格、12 張輸出圖，執行零錯誤。
- 375 式 KaTeX 零錯誤、零警告；160 連結與圖片尺寸、七份分段同步均通過。

## 來源
原片 3,653.834 秒，125 段完整 ASR 全文閱讀；2017 課表列 3/17，公開日 3/20，錄影日期未標示。2018 課表再次列用。
2017/2018 官稿各 35 PDF 頁＋35 PPT 張；HW1-2 22 PDF 頁＋22 PPT 張，8 則非空 notes 均讀完。
Baydin 43 頁、Pearlmutter 13 頁、Deep Learning 第六章 60 頁全部讀完，Colah 與 PyTorch 原文全文讀完。
Baydin 9 原頁、Pearlmutter 全部 13 原頁、官方 8 原頁另做 native 檢視。
Outlace 回 404、Gomez 回 403，維持取得記錄中的實際狀態。

## 實驗
NumPy float64 手寫反向引擎：2→8→3 的 51 參數圓環分類器，3 seed 各 1,000 更新；106 參數 RNN 的完整與每步 detach 各 3 seed，各 2,000 更新，主實驗共 15,000。
Notebook 新 seed 73 另做三組各 600 更新，共 1,800。所有主模型與新模型的權重、梯度和更新資料均保存。
完整 RNN 與 detach 結果保留全部六組；seed 7 的 detach 較好、seed 43 正確率相同而 detach CE 較低、seed 19 完整反傳較好。
52 真正原幀均有時間戳。23 實算圖與12 Notebook圖均逐張原尺寸核對；共享輸入圖標注高度已修，2053秒採動畫完整Jacobian。

## 互審重點
- 共享x的重複父邊與節點拓樸去重分開；前向Jv與反向VJP的方向、平均CE的1/B。
- 對2017/2018 PDF16、17頁與1670秒原圖的第一/第二層輸入標記逐一對照。
- RNN手算總和loss與主訓練BT平均分開；同loss/使用位置下三角矩陣與共享加總。
- 每步detach仍有前向記憶；整段重新前向FD對應full梯度。六個seed結果有正有負並完整保留。
- 51參數Hessian的22/20/9→36/6/9使用1e-8閾值，最後gradientnorm.02029為訓練位置。9個softmax平移方向。
- HVP對固定v求導；三種自動/解析乘法和梯度差分。HW1-2 minimal ratio的特徵值比例與取樣上升比例例子。
- Notebook共45格22code，fresh seed73三組1800更新，圖輸出12張全部native。
