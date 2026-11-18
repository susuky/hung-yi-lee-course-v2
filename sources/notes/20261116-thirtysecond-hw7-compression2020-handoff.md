# 2020 HW7 Network Compression 作者交接

- 講義：network-compression-hw7-2020；64 節、24 選擇題與 48 開放題。
- 權威草稿：sources/notes/20261116-thirtysecond-hw7-compression2020-lesson.json
- 八個 parts、題庫與採用圖片清單已同步。正式整合由 root 處理。
- 正文 42 張獨立圖片：15 原幀、3 保存 PDF 頁、2 原 Colab 圖、2 論文圖、19 實算圖、1 Food-11 資料照片拼圖。
- Notebook：notebooks/20261116-hw7-compression2020.ipynb，41 格／20 code／18 PNG，實際完整執行一次、0 errors；後續兩個顯示格只依保存資料刷新。
- 作者 QA：131 公式零錯零警告；105 本機引用、23 來源檔、17 可鍵盤捲動表格與 7 pre 全部通過。
- Root 完整互審 passed：38,117 組、63,614,352 比較值；全 64 節／72 題／42 正文圖／41 Notebook 格與18輸出圖已讀。

## 主要教學發現

原始剪枝程式替換 model 後，optimizer 仍持有舊參數。固定 batch 的實驗中，新模型參數不動、BN buffers 改變，第四次梯度為第一次的四倍；BN-only 與 stale 的 probe 輸出完全相同。正文與 Notebook 的 BN-only 梯度欄標示未計算，圖中略去該梯度線。

相近 17.4k 參數的 Q4 比較中，DW/PW 的寬前段付出 89.69M MAC，ordinary 62.82M、group2 58.98M。短預算三 seed 平均準確率分別 26.30%、25.21%、25.03%。

同一原學生的兩條 Q1 路線：剪枝搬移＋CE 平均24.79%，fresh小學生＋KD平均18.48%；同起點的剪枝＋KD追加對照平均25.64%。全部使用550訓練圖、72更新與配對資料順序。

原學生 uint8 實檔265,256bytes，完整3430張答對2771；packed4實檔136,104bytes，答對506。17,412參數學生的packed4檔15,558bytes，但六組held-out只答對49–96／550。檔案解碼後使用float32前向。

## 執行範圍

主48fits：2376更新、180epoch checkpoints。
Notebook新4fits：72更新、8checkpoints。
主optimizer機制與Notebook機制各做4次重綁更新。
合計52fits、2456次實際optimizer更新；43個實際codec檔案。

所有fits保存初始／每epoch／selected／final權重，完整dev與selected/final held-out logits、batch順序、逐步loss及norm、首步完整gradient/AdamW與最末動量。中間步完整梯度未保存，互審報告逐項列出實際可核範圍。

## 來源

完整784.873秒原片、27段ASR；15頁保存PDF與4原Colab共45格／18code全讀。新讀Slimming10頁、Fog13頁；同版KD9頁與MobileNet9頁沿既有完整閱讀紀錄。完整範圍見sources/notes/20261116-thirtysecond-hw7-compression2020-reading.json。

原片規則300000bytes／容許0.05／10分鐘；保存PDF20000bytes／0.01／未列分鐘限制。兩版本逐項呈現，不推定修訂先後。原GoogleSlides410，保存PDF的鏡像來源明列；未取得原PPT。Q2兩個ResNet教師僅引用原投影片報告數字，自己的KD教師是仍可取得的原StudentNet。

## 接手入口

- 所有詳細路徑與數字：sources/notes/20261116-thirtysecond-hw7-compression2020-handoff.json
- 來源：sources/notes/20261116-thirtysecond-hw7-compression2020-reading.json
- 原尺寸閱讀：sources/notes/20261116-thirtysecond-hw7-compression2020-native-review.json
- 正文圖片：sources/notes/20261116-thirtysecond-hw7-compression2020-selected-assets.json
- 作者QA：sources/notes/20261116-thirtysecond-hw7-compression2020-author-qa.json
- 數值互審：sources/notes/20261116-thirtysecond-hw7-compression2020-peer-numerical.json
- 完整互審：sources/notes/20261116-thirtysecond-hw7-compression2020-peer-review.json
- 推論程式：experiments/hw7_compression2020_predict.py
