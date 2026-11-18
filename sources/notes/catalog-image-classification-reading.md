# ML2021 HW3：影像分類作業完整閱讀紀錄

更新：2026-11-10
講義：content/lessons/image-classification-workshop.json
官方課表項：ml2021-spring-t01-r006
全文與程式交叉校閱：root；原幀與來源核對：official_catalog。

## 官方入口與本機來源

- 課表：https://speech.ee.ntu.edu.tw/~hylee/ml/2021-spring.php
- Homework 表格 HW3 CNN，助教曾韋誠、黃健祐。已核對中文影片、英文影片、Slide 與 Code 欄位。
- 本篇採中文影片：https://www.youtube.com/watch?v=WhOek_gQna0 ，ML2021 hw3 作業說明，24:55。
- 原片：sources/video/WhOek_gQna0.mp4，1920×1080。YouTube video 137 + audio 140 合併；先取得的 360p 版本保存在 sources/video/WhOek_gQna0-preview-360p.mp4。
- PDF：https://speech.ee.ntu.edu.tw/~hylee/ml/ml2021-course-data/hw/HW03/HW03.pdf
- PDF 原檔：sources/pdf/ml2021-hw03.pdf；全文：sources/text/ml2021-hw03.json；18 頁全數已讀。
- 投影片圖：assets/slides/ml2021-hw03/page-001.webp 至 page-018.webp。
- Notebook：https://colab.research.google.com/github/ga642381/ML2021-Spring/blob/main/HW03/HW03.ipynb
- Notebook 原檔：sources/code/ml2021-hw03.ipynb；展開文字：sources/code/ml2021-hw03-source.txt；16 個 cell 全數已讀。
- 取得紀錄：sources/notes/catalog-image-classification-acquisition.json
- 整合資料：sources/notes/catalog-image-classification-integration.json

## 完整音訊

無公開字幕，已由完整原音訊執行 faster-whisper small、CPU int8、threads=2。
來源：sources/transcripts/WhOek_gQna0.asr.json。
時長 1495.388 秒，49 cues；從第一段 0.00 秒讀到最後一段 1495.02 秒。全片已通讀，專有名詞與數值以原幀、PDF、notebook 交叉核對。

| 音訊範圍 | 閱讀內容 |
| --- | --- |
| 00:00–02:31 | 作業目標、11 類食物、labeled/unlabeled/validation/test 的分工與數量 |
| 02:31–03:29 | logits、softmax、argmax，第 7 類為十一個輸出中的第八個位置 |
| 03:32–06:32 | simple/medium/strong baseline，架構、augmentation、semi-supervised 與 self-supervised 的作業方向 |
| 06:32–09:01 | 偽標籤流程、信心門檻、加入篩選資料後再次訓練 |
| 09:01–12:58 | CSV、Category 範圍、列數、public/private baseline、程式包、截止日期與助教聯絡方式 |
| 12:58–18:19 | 下載來源、匯入套件、兩條 transform、DatasetFolder、DataLoader、取樣時重新做變換 |
| 18:19–19:18 | 三段卷積與全連接、flatten、預訓練權重規則 |
| 19:19–21:55 | pseudo-label TODO、threshold=0.65、CrossEntropyLoss、Adam 與 do_semi |
| 21:55–22:43 | 篩選無標籤圖、ConcatDataset 與重建訓練 loader |
| 22:43–24:24 | 測試推論、原始程式引用、CSV 輸出與下載 |
| 24:24–24:55 | 助教更正前段的 Label 欄名，要求依範例程式使用 Id,Category |

完整 ASR 第 19 段與第 44 段有重複辨識，已用獨立片段再次轉錄並全文閱讀：

- sources/transcripts/rechecks/WhOek_gQna0-000535-000575.json，08:55–09:35，16 段；確認早期口頭說明為 ID/Label、類別 0–10。正確標頭由影片尾段更正、PDF 第 12 頁與 notebook cell 15 一致確認。
- sources/transcripts/rechecks/WhOek_gQna0-001310-001355.json，21:50–22:35，20 段；內容為先產生及篩選 pseudo-labels，再與有標籤資料合併、重建 DataLoader。ASR 的「slow labels」「concave」分別對回 notebook 中的 pseudo-labels 與 ConcatDataset。
- 原始 ASR 文字保留；reviewed、review_path 與 rechecks 欄位標出已完成的閱讀。

## PDF 與 notebook 閱讀範圍

PDF 全 18 頁：目標、Food-11 分割、模型輸出、三段 baseline、偽標籤、CSV、作業配分、程式繳交、規則與補充資源。

Notebook 索引從 0 起：

| Cells | 內容與核對重點 |
| --- | --- |
| 0–2 | 作業說明、資料集與下載／解壓命令；沿官方 Drive ID 取得資料包中央目錄 |
| 3–4 | imports，torch、torchvision、PIL、ConcatDataset、Subset、DatasetFolder |
| 5–7 | train/test transform、batch_size=128、四份 DatasetFolder、loader 的 shuffle 與 workers |
| 8–9 | 模型說明與 Classifier 原碼；CPU 實驗直接載入 cell 9 |
| 10–11 | semi-supervised 說明、get_pseudo_labels 的 TODO、threshold=0.65 |
| 12 | device、Adam、80 epochs、train/valid 迴圈、梯度裁切、do_semi 與 batch 平均 |
| 13–14 | eval/no_grad 測試推論、依序收集 argmax |
| 15 | Id,Category 標頭，enumerate(predictions) 從 0 開始 |

## 實際資料包核對與版本差異

官方 notebook 使用 Drive file ID 1awF7pZ9Dz7X1jn1_QAiKN-_v56veCEKy。
來源：https://drive.google.com/file/d/1awF7pZ9Dz7X1jn1_QAiKN-_v56veCEKy/view

以公開下載回應的最後 2 MiB 範圍讀取 ZIP 中央目錄；伺服器回傳 HTTP 206，完整 ZIP 長度 962,849,330 bytes。中央目錄共有 13,903 個項目、13,873 張 JPG。

| 分割 | JPG 張數 | 其他核對 |
| --- | ---: | --- |
| training/labeled | 3,080 | 類別資料夾 00–10，每類 280 張 |
| training/unlabeled | 6,786 | 用於產生偽標籤 |
| validation | 660 | 類別資料夾 00–10，每類 60 張 |
| testing | 3,347 | testing/00/0000.jpg 至 3346.jpg，無缺號 |

完整路徑清單：sources/notes/ml2021-hw3-archive-manifest.json。
已執行的計數、class_to_idx 與連續 ID 核對：experiments/output/image-classification-workshop/archive-check.json。

三處版本差異已寫入正文：

1. 原片前段說 validation 每類 30 張；現行 PDF 第 4 頁與實際資料包都是每類 60 張。講義採 660 張驗證圖計算。
2. 原片早段說 ID/Label；助教 24:24–24:55 自行更正為 Id,Category，PDF 第 12 頁與 notebook cell 15 同樣使用後者。
3. PDF 圖例的第一筆為 0001，notebook enumerate 從 0 起；實際測試檔名從 0000 到 3346。資料包內沒有 CSV 模板。講義以 sample submission 的 Id 字串、順序與實際檔名 mapping 做對照，保留前導零。

DatasetFolder 的類別排序已依官方原始碼核對。本資料包的字串 00、01、…、10 排序等於整數類別 0、1、…、10。自訂 0、1、10、2… 的資料夾例子則明寫 argmax 索引先轉回類別名稱，再對回作業的 Category。

## 原幀與圖說

從 1920×1080 原片抽取 47 個候選，輸出寬 1280 的 WebP。
候選清單：sources/frames/WhOek_gQna0.json。
接觸表：.qa/contact-sheets/WhOek_gQna0-1.jpg 至 -6.jpg。

正文引用 15 張原幀，已逐張以最終解析度檢視：

190、310、430、490、670、970、1030、1090、1115、1140、1230、1250、1270、1330、1450 秒。

兩張投影片圖為 PDF 第 4 頁與第 12 頁，皆已檢視。圖說對照資料流、CNN 張量、偽標籤前後、訓練設定、CSV 與程式包；程式要點另寫為可複製文字。

## CPU 實驗與數值

執行命令：

```text
.qa\torch-env\Scripts\python.exe experiments/image_classification_workshop.py --threads 2
```

程式：experiments/image_classification_workshop.py。
結果：experiments/output/image-classification-workshop/checks.json。
PyTorch 2.15.0+cpu，CPU，threads=2；程序 exit 0，所有檢查通過。

CPU 檢查使用程式生成的 RGB 張量，直接載入官方 notebook cell 9 的 Classifier：

- 輸入 (2,3,128,128)，卷積輸出 (2,256,8,8)，flatten 為 (2,16384)，logits 為 (2,11)。
- 4,634,891 個參數；第一層全連接 4,194,560 個，占 90.50%。
- 4 張訓練樣本、batch_size=2，執行兩次參數更新。第一層卷積權重最大改變量 0.0006004125。
- 裁切前梯度 norm 約 19.19、24.57；clip_grad_norm_=10。
- 3 張驗證樣本分成 [2,1]，以樣本數加權；eval 前後 BatchNorm buffers 相同。
- checkpoint 存入並讀回後，logits 最大差 0。
- 660 張資料的指標例子：484 張答對，正確 accuracy=73.33%；等權平均六個 batch 的 accuracy 得 65.83%。換 shuffle 後錯誤平均改為 70.76% 或 73.57%，樣本加權結果固定。
- pseudo-label 測例保留原索引 [0,2]，回傳標籤 [7,2]；原資料 dummy labels 是 [0,0,0]。第三張均勻機率的樣本被門檻排除。
- make_pseudo_dataset 檢查兩個 view 的樣本長度與路徑順序，處理後恢復模型原本 mode。
- evaluate 與 make_pseudo_dataset 都有 @torch.no_grad()。
- CSV 測例模板順序為 0002、0000、0001，輸出沿同一 ID 對應預測並保留前導零；缺少 ID 的情況明確報錯。

CSV 測例：experiments/output/image-classification-workshop/template-fixture.csv 與 prediction-fixture.csv。

## 交叉校閱

root 已全文閱讀 14 節、10 題、整份實驗程式與 checks.json。已完成修正：

- 表格 flatten shape 寫成 (B,16384)，避免把千分位誤讀為第三個軸。
- 補上實際類別資料夾與 Category 的關係，並說清楚自訂資料夾的索引回查。
- Dataset 範例前標明先執行 transform 定義。
- checkpoint 範例明列 train_one_epoch/evaluate 的附檔 import。
- 程式與結果保留 notebook 路徑及 cell index。
- 原幀、PDF 圖、來源差異與兩段 ASR 重讀全部完成。

講義 ready；影片與課表項各自在 sources/production/catalog-image-classification.json 記錄 complete。
