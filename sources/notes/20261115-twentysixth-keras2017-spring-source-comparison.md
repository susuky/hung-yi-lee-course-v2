# 春季 Keras：錄影與教材版本對照

官方 2017 春季 Keras.mp4 與既有 Lx3l4lOrquw 是同一場講授，交由既有講義涵蓋；補上相配的春季17頁官方教材與講者備註。

已完整閱讀既有講義的25節與32題。春季錄影的核心教學均已涵蓋，這次補上相配的17頁PDF/PPT及11則講者備註。精確文字與21張原片圖的頁碼方案在同 base 的 source-update-proposal.json。

## 錄影證據

首中尾0–75、870–960、1700–1790秒口述相配，連中段更正「同一個batch」與尾段GPU例子都一致。5、900、1200、1740、1785秒五組原幀相配。

300秒的官方MP4仍是六格心得圖，既有YouTube檔為黑色轉頁畫面且仍有EverCam角標。以輸入後 seek 重新解碼，300秒仍黑；YouTube280秒有同一六格圖、320秒已到MNIST。這個時點的畫面狀態不同，未把片長差直接當固定時間偏移。

qet2016的5秒已是mini-batch，loss符號用c；750秒是矩陣批次，1495秒是stock/president新聞分類。它的首中尾口述與Spring不同；Spring並非接在qet之前的缺失前段。

## 春秋頁碼與正文

| 春季頁 | 秋季頁 | 內容 | 既有段落 | 對照結果 |
|---:|---:|---|---|---|
| 1 | 1 | Hello world 標題 | `one-image` | 主題已涵蓋；開場標題不需要另加教學。 |
| 2 | 2 | Keras 與數值後端 | `keras-backend` | 已說明 Keras 介面與本次 PyTorch backend；春季來源可直接補在此節。 |
| 3 | 3 | Keras 作者、命名與文件 | `keras-backend` | 既有正文略去人物與命名背景；可在來源註記保留，教學步驟完整。原稿任職文字屬 2017 年背景。 |
| 4 | 4 | 把現成模組疊成網路的六格圖 | `keras-backend`、`full-network` | 既有正文用 Sequential 程式實現同一概念；可加一句搭積木比喻，附圖署名沈昇勳。 |
| 5 | 5 | MNIST 28×28 手寫數字 | `one-image`、`mnist-arrays` | 已涵蓋影像、標籤、原始尺寸與實際資料。 |
| 6 | 6 | 784→500→500→10，兩層 sigmoid | `first-dense`、`full-network`、`version-map` | 完全對應原片。秋季 p6 改用 units、內建 activation='relu'；春季用 output_dim 與獨立 Activation('sigmoid')。 |
| 7 | 7 | 用正確標籤與模型輸出計算 loss | `cross-entropy`、`compile` | 春季獨立一頁，秋季 p7 保留 compile 程式但整頁改成設定/資料整合版。正文已展開 CE，並修正原圖 x256 誤標。 |
| 8 | 7 | compile 與 fit 分別設定規則、更新參數 | `compile`、`fit`、`version-map` | 正文已分節解釋。春季 fit 使用 nb_epoch；秋季 p7 使用 epochs。 |
| 9 | 7 | x_train、y_train 的陣列與 one-hot | `flatten-scale`、`one-hot`、`three-splits`、`fit` | 正文已解釋原圖每張一欄、實作每張一列，並實際切分。 |
| 10 | 8 | 第一批、第二批與一個 epoch | `batch-first`、`batch-next` | 兩節完整；已區分原圖 loss 總和與本次 batch 平均，保留每輪 shuffle 的講者備註。 |
| 11 | 9 | batch_size=100、nb_epoch=20 | `epoch-clock` | 已實算每輪 500 次與總 10,000 次更新。 |
| 12 | 10 | GTX980 的 166 秒與 17 秒 | `speed-budget` | 已交代 50,000 筆、每輪時間、固定更新預算與累積樣本次數。 |
| 13 | 11 | 逐層矩陣前向計算 | `matrix-forward`、`matrix-numbers` | 已涵蓋轉置慣例、bias broadcasting 與三筆小矩陣手算。 |
| 14 | 12 | 向量逐張算與整批矩陣乘法 | `matrix-forward`、`matrix-numbers` | 已區分固定權重前向等價與逐筆更新後路徑差異。 |
| 15 | 13 | save/load、evaluate、predict | `evaluate`、`predict`、`save-load` | 已實作並保存結果。可補 p15 講者備註：回傳 scalar 或 list 取決於 outputs/metrics；本次用 return_dict=True。 |
| 16 | — | Theano GPU 啟動方式 | `keras-backend` | 這是春季檔案後附頁；此錄影尾段停在 p15。現有程式採 Keras3/PyTorch；可在版本段落附一句歷史來源，不新增 Theano 執行步驟。 |
| 17 | 14 | Live Demo 標題 | `run-it` | 僅標題，這支錄影未進到實際 demo。現有獨立實跑 Notebook 已完成 MNIST 流程；後續 Fall 四支 demo 維持獨立講義。 |

## 25節正文位置

| 段落 | 春季頁 | 教學位置 |
|---|---|---|
| `one-image` | 1、5 | 任務與原片範圍 |
| `keras-backend` | 2、3、4、16 | 介面與後端；p3/p4 背景可簡短補入，p16 標為未在影片展開的歷史後附頁 |
| `mnist-arrays` | 5、9 | 資料尺寸；60k/10k 實際載入屬既有實作延伸 |
| `flatten-scale` | 9 | 輸入形狀與行/列慣例 |
| `one-hot` | 7、9 | 標籤十欄與實作索引0–9 |
| `three-splits` | 5、9 | 既有實作選定 50k/10k/10k 的評估設計 |
| `first-dense` | 6 | 第一層與392500參數 |
| `full-network` | 6 | 完整648010參數與softmax |
| `version-map` | 6、8、11、15、16 | 補春季17頁為主來源；秋季14頁保留為改版對照 |
| `cross-entropy` | 7 | CE手算與x256→784 |
| `compile` | 7、8 | loss/optimizer/metrics |
| `fit` | 8、9 | 資料、batch、epoch與shuffle |
| `batch-first` | 10 | 同一份權重計算整批平均梯度 |
| `batch-next` | 10 | 下一批沿用新權重 |
| `epoch-clock` | 11 | 更新次數 |
| `speed-budget` | 12 | 硬體條件、時間與更新預算 |
| `matrix-forward` | 13、14 | 矩陣前向與整批運算 |
| `matrix-numbers` | 13、14 | 作者小矩陣實算 |
| `training-history` | 8、11 | 原片流程的既有20輪實跑 |
| `first-epoch` | 8、11 | 訓練/驗證量測時點的既有實作說明 |
| `evaluate` | 15 | 測試loss/accuracy與回傳型別 |
| `predict` | 15 | 十類機率與argmax |
| `actual-errors` | 15 | 既有實跑221錯誤及可見案例 |
| `save-load` | 15 | 既有存檔/讀回重算 |
| `run-it` | 17 | 已執行Notebook入口；p17只標示後續demo |

## 交付 root 的修訂

將春季17頁來源列為本片主稿；秋季14頁保留於ReLU與API改名比較。version-map 把「錄於2017年3月」改為2017/03/23課表日期，錄影日未另明載。evaluate 可補春季p15 notes的scalar/list回傳說明。p16 Theano指令是檔案後附頁，錄影在p15結束；p17僅Live Demo標題。原片時間連結與已跑模型保持原值。

## 閱讀及圖像

春季17PDF、17PPT、11notes；秋季14PDF、14PPT、8notes皆全文讀。春季17原頁、秋季6/7/13三原頁、15張比對原幀及3張重新解碼影格，共38張逐張檢視。訓練更新0次。正式講義與共用目錄待root套用proposal。
