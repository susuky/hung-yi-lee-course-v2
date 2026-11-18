# 第 59 篇資料指南

作者工作已完成。正式講義為 sources/notes/20261116-fiftyninth-first-ml2016-lesson.json，靜態預覽為 sources/notes/20261116-fiftyninth-first-ml2016-draft.html。全篇 74 主節＋6 練習節、26 原幀＋24 計算圖、60 題完整解答＋24 題選擇題。

## 來源與程式

- 官方 row：la2016-spring-t01-r024；日期 2016/05/12。
- PDF/PPT：la2016-not-deep-v4、la2016-not-deep-v4-pptx，共 30 頁；完整 ASR 79 段。
- 完整來源閱讀與處理決定：sources/notes/20261116-fiftyninth-first-ml2016-author-source-reading.json。
- 來源準備：sources/notes/20261116-fiftyninth-first-ml2016-peer-source-preparation.json / .md。
- 原來源精算：sources/notes/20261116-fiftyninth-first-ml2016-source-exact-checks.json，57 組／206 值；原 aa730c74af5c4cffa3a8c841cc98e53f actual 0，作者沿用已完成結果。
- core：experiments/first_ml2016.py；figure source：experiments/first_ml2016_figures.py。
- notebook：notebooks/20261116-first-ml2016.ipynb，53 cells／26 code／24 PNG；完整執行原 be7b49d06a3d472da02c37dd00ef02d6 actual 0。
- 實際改參數：sources/notes/20261116-fiftyninth-first-ml2016-author-controls.json；24 組全部 83 參數已改，再加 4 邊界，共 28 案；原 a2547a99efa9444eb981a56365c067e4 actual 0。
- Notebook 控制規格：.qa/20261116-fiftyninth-first-ml2016-notebook-spec.json；作者改參數規格：.qa/20261116-fiftyninth-first-ml2016-author-controls-spec.json。
- 60 題精算：sources/notes/20261116-fiftyninth-first-ml2016-author-exact-checks.json；原 144e8075d3764723839d78bea450d3db actual 0，60 題記錄、26 組明確比較／62 比較值，另含全部 9 個反傳導數。
- 題庫：sources/notes/20261116-fiftyninth-first-ml2016-practice.json、sources/notes/20261116-fiftyninth-first-ml2016-mc.json。

## 已保存數據

| 路徑（experiments/output/machine-learning-first-lecture-2016/ 下） | 案例 | arrays | 保存值 |
| --- | ---: | ---: | ---: |
| main | 34 | 340 | 54,642 |
| notebook-seed85/base | 34 | 340 | 54,642 |
| notebook-seed85/custom | 24 | 240 | 54,472 |
| author-controls | 28 | 281 | 94,900 |

各資料夾均有 results.json 與 arrays.npz。主計算 seed84，Notebook base seed85；兩套各含 24 主例＋10 新信件。四套合計 1,201 arrays／258,656 保存值。

results.json 的 cases 記錄 name、kind、parameters、array_keys。arrays.npz 保存同名數值；exact_arrays 含 shape 與 row-major 表達式字串，float_keys 記錄抽樣/迭代陣列。純量採 1×1，SymPy 向量 n×1，NumPy grids 保留原形狀。

函式依序：feature_counts、link、linear_clip、mail_score、boundary、odds_shift、loss_shapes、batch_step、train、learning_rates、finite_difference、repeated_features、separable、feature_scaling、thresholds、independent_sigmoids、flatten_pixels、multiclass_layer、xor_linear、xor_interaction、xor_hidden、two_layer、affine_composition、background_bias。Notebook 第 5、7、…、51 格與上述順序一致；setup 在第 1 格，全套 build 在第 3 格。互審直接讀保存值、獨立實作覆算，並實際執行變參數格即可。

## 數學約定

- y=1 為垃圾信；p≥0.5 為 yes，p<0.5 為 no。
- BCE 使用自然對數並平均樣本；平方誤差採 (p−y)²/2。
- θ 最後一項是 bias，A=[X,1]；L2 為 λ‖w‖²/2，bias 不懲罰。
- 梯度為 Aᵀ(p−y)/m＋λ(w,0)。
- p24 是各自 sigmoid 後 argmax，softmax 放在補充比較。
- XOR 四筆順序 00、01、10、11。隱藏值 sigmoid(K(s−0.5)) 與 sigmoid(K(s−1.5))，輸出 sigmoid(K(h1−h2−0.5))。
- TP/FP/TN/FN 依此欄序。precision/recall 未定義時，以 metric_defined 旗標配 0 佔位。
- separable λ=0 的 regularized_optimum=0 為佔位，has_finite_optimum=0；圖文寫明最佳損失沿 w→∞ 逼近。
- 背景偏誤使用明示的自訂資料。

## 最後圖面修正與實際程序

- L2 標籤：042b4cae02814248bd8e35e984a63cef actual 0；main 8/9、NB 19/21、controls 08/09。
- log 刻度、XOR：734b4cd84fa74f06bfd4f99db16608b8 actual 0；main 10/19/21、NB 23/41/45、controls 10/19/21。
- 機率/odds/仿射圖例：a3f275ff03374631a1727bb7ed58a47e actual 0；main 4/6/23、NB 11/15/49、controls 04/06/23。
- 以上皆局部實執，custom 24 案及 controls 28 案保留。
- 各 PNG 的最終路徑使用 sources/notes/20261116-fiftyninth-first-ml2016-notebook-execution.json / sources/notes/20261116-fiftyninth-first-ml2016-author-controls.json 的 images 陣列。部分原先 warning 造成的舊 PNG 索引已更新，不使用資料夾裡的舊索引推測。
- 作者 native 共 102 張均已閱讀並通過：sources/notes/20261116-fiftyninth-first-ml2016-author-native-review.json。
- 最後組裝 8a7c30efb6104708859bbaca6e2587aa actual 0。
- KaTeX c68b283db8384c25a32cf368e7f0444c actual 0，824 式、0 錯、0 警告。
- 結構／連結／Notebook QA 586f9f0b493e428ba84ffeca747a6a5e actual 0。

## 交接

sources/notes/20261116-fiftyninth-first-ml2016-author-source-review.json 記錄來源、數值、圖面與所有原程序；sources/notes/20261116-fiftyninth-first-ml2016-author-qa.json 是最後檔案與 Notebook 狀態。完整 handoff：sources/notes/20261116-fiftyninth-first-ml2016-handoff.json / .md。作者無未修項目，root 接續正式整合與瀏覽器檢查。
